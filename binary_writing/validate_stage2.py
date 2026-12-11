"""Validation gates, native re-execution check, and manifest builder for Stage 2 Task A dataset."""

from __future__ import annotations

import hashlib
import math
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from binary_writing.byte_tokens import BYTES_END, BYTES_START, decode_bytes
from binary_writing.elf64 import parse_elf64
from binary_writing.task_a_compiler import CANONICAL_ENTRY, CANONICAL_VADDR, MAX_TASK_A_ELF_BYTES, run_elf_unit_tests
from binary_writing.task_a_procedural import (
    SEED_RANGE_STEP1B_TRAIN,
    SEED_RANGE_STEP1B_VAL,
    SEED_RANGE_STEP1C_EVAL,
    SEED_RANGE_STEP1C_FRESH,
    SEED_RANGE_STEP1C_RL,
)
from binary_writing.validate_stage1 import normalize_prompt_text, row_user_prompt_key

EXPECTED_STAGE2_RATIOS = {
    "task_a": 0.85,
    "general_replay": 0.15,
}


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def _check_uniform_messages(messages: Any, row_id: str, category: str) -> None:
    if not isinstance(messages, list) or len(messages) < 2:
        raise AssertionError(f"Row {row_id}: messages must have >= 2 turns")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise AssertionError(f"Row {row_id}: message[{idx}] must be dict")
        if "reasoning_content" not in msg:
            raise AssertionError(f"Row {row_id}: message[{idx}] missing uniform 'reasoning_content' key")
        role = msg.get("role")
        content = msg.get("content")
        rc = msg.get("reasoning_content")
        if role not in ("system", "user", "assistant"):
            raise AssertionError(f"Row {row_id}: invalid role {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise AssertionError(f"Row {row_id}: empty content at message[{idx}]")
        if rc is not None and not isinstance(rc, str):
            raise AssertionError(f"Row {row_id}: reasoning_content must be str or None")
        if role != "assistant" and rc is not None:
            raise AssertionError(f"Row {row_id}: non-assistant turn cannot carry reasoning_content")

    conv = [m for m in messages if m["role"] != "system"]
    if len(conv) < 2 or len(conv) % 2 != 0:
        raise AssertionError(f"Row {row_id}: non-system turns must be even and >= 2")
    for idx, m in enumerate(conv):
        expected = "user" if idx % 2 == 0 else "assistant"
        if m["role"] != expected:
            raise AssertionError(f"Row {row_id}: turn[{idx}] expected {expected}, got {m['role']}")

    last_rc = messages[-1]["reasoning_content"]
    if category == "task_a":
        if not isinstance(last_rc, str) or not last_rc.strip():
            raise AssertionError(f"Row {row_id}: task_a assistant turn must have non-empty reasoning_content")
    elif category == "general_replay":
        if any(m.get("reasoning_content") is not None for m in messages):
            raise AssertionError(f"Row {row_id}: general_replay turn must have reasoning_content=None")


def _verify_tokenizer_byte_parity(tokenizer: Any) -> None:
    sample = f"{BYTES_START}" + "".join(f"<b:{i:02x}>" for i in range(256)) + f"{BYTES_END}"
    ids = tokenizer.encode(sample, add_special_tokens=False)
    if len(ids) != 258:
        raise AssertionError(f"Expected 258 token IDs for all byte+delimiter tokens, got {len(ids)}")


def _render_and_validate_row(
    tokenizer: Any,
    row: dict[str, Any],
    max_tokens: int,
) -> int:
    row_id = str(row.get("id", "<missing>"))
    cat = row.get("category")
    rendered = tokenizer.apply_chat_template(
        row["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    if "<|think|>" not in rendered:
        raise AssertionError(f"Row {row_id}: rendered template missing '<|think|>'")
    if "<|turn>model\n" not in rendered:
        raise AssertionError(f"Row {row_id}: rendered template missing '<|turn>model\\n'")

    if cat == "task_a":
        if "<|channel>thought\n" not in rendered:
            raise AssertionError(f"Row {row_id}: task_a render missing '<|channel>thought\\n'")
        if f"\n<channel|>{BYTES_START}" not in rendered:
            raise AssertionError(f"Row {row_id}: task_a render missing '\\n<channel|><bytes_start>' boundary")
    elif cat == "general_replay":
        if "<|channel>thought" in rendered:
            raise AssertionError(f"Row {row_id}: general_replay render unexpectedly emitted thought channel")

    n_tok = len(tokenizer.encode(rendered, add_special_tokens=False))
    if n_tok > max_tokens:
        raise AssertionError(f"Row {row_id}: token_count={n_tok} exceeds max_tokens={max_tokens}")
    row["token_count"] = n_tok
    return n_tok


def _verify_one_reexec(item: tuple[str, str, bytes, list[dict[str, Any]]]) -> tuple[str, str, str]:
    split_name, row_id, elf_bytes, tests = item
    res = run_elf_unit_tests(elf_bytes, tests)
    return split_name, row_id, ("" if res["ok"] else res["error"])


def validate_stage2_dataset(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    target_train: int = 3530,
    target_val: int = 212,
    max_tokens: int = 3968,
    ratio_tolerance: float = 0.015,
    check_token_budget: bool = True,
    min_train_tokens: int = 4_000_000,
    max_train_tokens: int = 12_000_000,
    stage1_val_prompts: set[str] | None = None,
    verified_tasks_by_id: dict[str, dict[str, Any]] | None = None,
    verify_execution: bool = False,
    generated_with: list[str] | None = None,
) -> dict[str, Any]:
    """Validate all Stage 2 Task A quality, rendering, disjointness, seed-range, and execution gates."""
    if len(train_rows) != target_train:
        raise AssertionError(f"Expected {target_train} train rows, got {len(train_rows)}")
    if len(val_rows) != target_val:
        raise AssertionError(f"Expected {target_val} val rows, got {len(val_rows)}")

    _verify_tokenizer_byte_parity(tokenizer)

    s1_val_norm = {normalize_prompt_text(p) for p in (stage1_val_prompts or set())}
    reexec_jobs: list[tuple[str, str, bytes, list[dict[str, Any]]]] = []

    def _inspect_split(
        rows: list[dict[str, Any]],
        split_name: str,
    ) -> dict[str, Any]:
        prompts: set[str] = set()
        sources: set[str] = set()
        elf_hashes: set[str] = set()
        behavior_sigs: set[str] = set()
        cat_tokens: dict[str, list[int]] = {k: [] for k in EXPECTED_STAGE2_RATIOS}
        cat_counts: Counter = Counter()
        origin_counts: Counter = Counter()
        lang_counts: Counter = Counter()
        family_counts: Counter = Counter()
        elf_sizes: list[int] = []

        seed_lo, seed_hi = SEED_RANGE_STEP1B_TRAIN if split_name == "train" else SEED_RANGE_STEP1B_VAL

        for row in rows:
            row_id = str(row.get("id", "<missing>"))
            cat = row.get("category")
            if cat not in EXPECTED_STAGE2_RATIOS:
                raise AssertionError(f"{split_name} row {row_id}: unexpected category {cat!r}")
            cat_counts[cat] += 1

            _check_uniform_messages(row.get("messages"), row_id, cat)

            p_key = row_user_prompt_key(row)
            if p_key in prompts:
                raise AssertionError(f"{split_name}: duplicate normalized user prompt at {row_id}")
            if p_key in s1_val_norm:
                raise AssertionError(f"{split_name} row {row_id}: prompt overlaps Stage 1 validation")
            prompts.add(p_key)

            src = row.get("source_id")
            if not isinstance(src, str) or not src:
                raise AssertionError(f"{split_name} row {row_id}: missing source_id")
            if src in sources:
                raise AssertionError(f"{split_name}: duplicate source_id {src!r}")
            sources.add(src)

            if cat == "task_a":
                origin = str(row.get("origin") or "")
                lang = str(row.get("language") or "")
                fam = str(row.get("family") or "")
                origin_counts[origin] += 1
                lang_counts[lang] += 1
                family_counts[fam] += 1

                seed_idx = row.get("seed_idx")
                if origin == "procedural":
                    if not isinstance(seed_idx, int) or not (seed_lo <= seed_idx < seed_hi):
                        raise AssertionError(
                            f"{split_name} row {row_id}: procedural seed_idx={seed_idx} outside [{seed_lo}, {seed_hi})"
                        )
                    # Explicitly assert no overlap with reserved Step 1c ranges.
                    for r_name, (r_lo, r_hi) in (
                        ("STEP1C_EVAL", SEED_RANGE_STEP1C_EVAL),
                        ("STEP1C_RL", SEED_RANGE_STEP1C_RL),
                        ("STEP1C_FRESH", SEED_RANGE_STEP1C_FRESH),
                    ):
                        if r_lo <= seed_idx < r_hi:
                            raise AssertionError(f"{split_name} row {row_id}: seed_idx={seed_idx} leaks into {r_name}")

                assistant_txt = row["messages"][-1]["content"]
                elf_bytes = decode_bytes(assistant_txt, require_delimiters=True, strict=True)
                if elf_bytes is None:
                    raise AssertionError(f"{split_name} row {row_id}: invalid <bytes_start>...<bytes_end> block")
                if not (120 < len(elf_bytes) <= MAX_TASK_A_ELF_BYTES):
                    raise AssertionError(
                        f"{split_name} row {row_id}: ELF size {len(elf_bytes)} outside (120, {MAX_TASK_A_ELF_BYTES}]"
                    )
                try:
                    parsed = parse_elf64(elf_bytes, strict=True)
                except ValueError as exc:
                    raise AssertionError(f"{split_name} row {row_id}: invalid ELF64: {exc}") from exc
                if parsed["ehdr"]["e_entry"] != CANONICAL_ENTRY or parsed["phdrs"][0]["p_vaddr"] != CANONICAL_VADDR:
                    raise AssertionError(
                        f"{split_name} row {row_id}: non-canonical entry/vaddr "
                        f"(0x{parsed['ehdr']['e_entry']:x}, 0x{parsed['phdrs'][0]['p_vaddr']:x})"
                    )

                sha = hashlib.sha256(elf_bytes).hexdigest()
                if row.get("elf_sha256") and row["elf_sha256"] != sha:
                    raise AssertionError(f"{split_name} row {row_id}: elf_sha256 mismatch")
                elf_hashes.add(sha)
                elf_sizes.append(len(elf_bytes))

                bsig = row.get("behavior_sig")
                if bsig:
                    behavior_sigs.add(str(bsig))

                if verify_execution:
                    if verified_tasks_by_id is None or row_id not in verified_tasks_by_id:
                        raise AssertionError(f"{split_name} row {row_id}: missing verified task record for re-execution")
                    tests = verified_tasks_by_id[row_id]["tests"]
                    reexec_jobs.append((split_name, row_id, elf_bytes, tests))

            n_tok = _render_and_validate_row(tokenizer, row, max_tokens)
            cat_tokens[cat].append(n_tok)

        total_n = len(rows)
        for cat, expected_ratio in EXPECTED_STAGE2_RATIOS.items():
            actual_ratio = cat_counts[cat] / total_n
            if abs(actual_ratio - expected_ratio) > ratio_tolerance:
                raise AssertionError(
                    f"{split_name} category {cat} ratio {actual_ratio:.4f} outside +-{ratio_tolerance:.3f} of {expected_ratio:.4f}"
                )

        return {
            "prompts": prompts,
            "sources": sources,
            "elf_hashes": elf_hashes,
            "behavior_sigs": behavior_sigs,
            "cat_tokens": cat_tokens,
            "cat_counts": dict(cat_counts),
            "origin_counts": dict(origin_counts),
            "lang_counts": dict(lang_counts),
            "family_counts": dict(family_counts),
            "elf_sizes": sorted(elf_sizes),
        }

    tr_info = _inspect_split(train_rows, "train")
    va_info = _inspect_split(val_rows, "validation")

    reexec_checked = 0
    if verify_execution and reexec_jobs:
        print(f"[validate] Re-executing {len(reexec_jobs)} decoded ELF64 binaries natively (spawn pool)...", flush=True)
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as pool:
            for split_name, row_id, err in pool.map(_verify_one_reexec, reexec_jobs, chunksize=32):
                if err:
                    raise AssertionError(f"{split_name} row {row_id}: final re-execution failed: {err}")
                reexec_checked += 1
                if reexec_checked % 500 == 0 or reexec_checked == len(reexec_jobs):
                    print(f"[validate] Re-executed {reexec_checked}/{len(reexec_jobs)} binaries...", flush=True)

    prompt_overlap = tr_info["prompts"] & va_info["prompts"]
    if prompt_overlap:
        raise AssertionError(f"Train/val normalized prompt overlap: {len(prompt_overlap)}")

    source_overlap = tr_info["sources"] & va_info["sources"]
    if source_overlap:
        raise AssertionError(f"Train/val source_id overlap: {sorted(source_overlap)[:5]}")

    elf_overlap = tr_info["elf_hashes"] & va_info["elf_hashes"]
    if elf_overlap:
        raise AssertionError(f"Train/val ELF SHA-256 overlap: {len(elf_overlap)}")

    behavior_overlap = tr_info["behavior_sigs"] & va_info["behavior_sigs"]
    if behavior_overlap:
        raise AssertionError(f"Train/val behavioral signature overlap: {len(behavior_overlap)}")

    def _summarize_tokens(cat_toks: dict[str, list[int]]) -> tuple[int, dict[str, Any]]:
        total = 0
        per_cat: dict[str, Any] = {}
        for cat, vals in cat_toks.items():
            s = sorted(vals)
            cat_sum = sum(s)
            total += cat_sum
            per_cat[cat] = {
                "count": len(s),
                "total_tokens": cat_sum,
                "mean_tokens": round(cat_sum / len(s), 2) if s else 0.0,
                "p95_tokens": _percentile(s, 0.95),
                "max_tokens": s[-1] if s else 0,
            }
        return total, per_cat

    total_train_tokens, train_cat_stats = _summarize_tokens(tr_info["cat_tokens"])
    total_val_tokens, val_cat_stats = _summarize_tokens(va_info["cat_tokens"])

    if check_token_budget:
        if not (min_train_tokens <= total_train_tokens <= max_train_tokens):
            raise AssertionError(
                f"Total train tokens {total_train_tokens:,} outside [{min_train_tokens:,}, {max_train_tokens:,}]"
            )

    tr_sizes = tr_info["elf_sizes"]
    return {
        "gates_passed": True,
        "generated_with": generated_with or [],
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "total_train_tokens": total_train_tokens,
        "total_val_tokens": total_val_tokens,
        "train_category_counts": tr_info["cat_counts"],
        "val_category_counts": va_info["cat_counts"],
        "train_category_tokens": train_cat_stats,
        "val_category_tokens": val_cat_stats,
        "train_origin_counts": tr_info["origin_counts"],
        "val_origin_counts": va_info["origin_counts"],
        "train_language_counts": tr_info["lang_counts"],
        "val_language_counts": va_info["lang_counts"],
        "train_unique_families": len(tr_info["family_counts"]),
        "val_unique_families": len(va_info["family_counts"]),
        "train_elf_size_stats": {
            "min": tr_sizes[0] if tr_sizes else 0,
            "median": _percentile(tr_sizes, 0.50),
            "p95": _percentile(tr_sizes, 0.95),
            "max": tr_sizes[-1] if tr_sizes else 0,
        },
        "reexecution_verified_rows": reexec_checked,
        "prompt_overlap": len(prompt_overlap),
        "source_id_overlap": len(source_overlap),
        "elf_sha256_overlap": len(elf_overlap),
        "behavior_sig_overlap": len(behavior_overlap),
        "reserved_seed_ranges": {
            "step1b_train": list(SEED_RANGE_STEP1B_TRAIN),
            "step1b_val": list(SEED_RANGE_STEP1B_VAL),
            "step1c_eval": list(SEED_RANGE_STEP1C_EVAL),
            "step1c_rl": list(SEED_RANGE_STEP1C_RL),
            "step1c_fresh": list(SEED_RANGE_STEP1C_FRESH),
        },
    }
