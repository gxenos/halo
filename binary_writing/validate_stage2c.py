"""Validation gates, inline-byte consistency, Step 1c anti-contamination, and native re-execution for Stage 2c."""

from __future__ import annotations

import hashlib
import math
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from binary_writing.byte_tokens import decode_bytes
from binary_writing.elf64 import parse_elf64
from binary_writing.task_a_compiler import CANONICAL_ENTRY, CANONICAL_VADDR, run_elf_unit_tests
from binary_writing.task_a_cot import verify_cot_inline_bytes
from binary_writing.task_a_procedural import (
    SEED_RANGE_STEP1B_TRAIN,
    SEED_RANGE_STEP1B_VAL,
    SEED_RANGE_STEP1C_EVAL,
    SEED_RANGE_STEP1C_FRESH,
    SEED_RANGE_STEP1C_RL,
)
from binary_writing.task_a_procedural_stage2c import (
    SEED_RANGE_STAGE2C_TRAIN,
    SEED_RANGE_STAGE2C_VAL,
)
from binary_writing.validate_stage1 import normalize_prompt_text, row_user_prompt_key
from binary_writing.validate_stage2 import (
    _check_uniform_messages,
    _render_and_validate_row,
    _verify_one_reexec,
    _verify_tokenizer_byte_parity,
)


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def _extract_proc_param_pair(family: str, params_key: Any) -> tuple[str, str] | None:
    if not isinstance(params_key, str) or not params_key:
        return None
    raw_pk = params_key.split(":", 1)[1] if ":" in params_key else params_key
    return (family, raw_pk)


def validate_stage2c_dataset(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_tokens: int = 3968,
    max_elf_bytes: int = 400,
    min_replay_ratio: float = 0.115,
    max_replay_ratio: float = 0.165,
    check_token_budget: bool = True,
    min_train_tokens: int = 12_000_000,
    max_train_tokens: int = 35_000_000,
    stage1_val_prompts: set[str] | None = None,
    step1c_forbidden: dict[str, Any] | None = None,
    verified_tasks_by_id: dict[str, dict[str, Any]] | None = None,
    verify_execution: bool = False,
    generated_with: list[str] | None = None,
) -> dict[str, Any]:
    """Validate all Stage 2c inline-byte SFT quality, size, inline-byte, anti-contamination, and execution gates."""
    if not train_rows or not val_rows:
        raise AssertionError("train_rows and val_rows must be non-empty")

    _verify_tokenizer_byte_parity(tokenizer)

    s1_val_norm = {normalize_prompt_text(p) for p in (stage1_val_prompts or set())}
    s1c = step1c_forbidden or {}
    forb_ids = set(s1c.get("task_ids") or set())
    forb_shas = set(s1c.get("shas") or set())
    forb_bsigs = set(s1c.get("bsigs") or set())
    forb_specs = {normalize_prompt_text(s) for s in (s1c.get("specs") or set())}
    forb_prompts = {normalize_prompt_text(p) for p in (s1c.get("prompts") or set())}
    forb_pkeys = {(x[0], x[1]) for x in (s1c.get("param_keys") or [])}

    reexec_jobs: list[tuple[str, str, bytes, list[dict[str, Any]]]] = []
    inline_checked = 0

    def _inspect_split(rows: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
        nonlocal inline_checked
        ids: set[str] = set()
        prompts: set[str] = set()
        specs: set[str] = set()
        sources: set[str] = set()
        elf_hashes: set[str] = set()
        behavior_sigs: set[str] = set()
        pkeys: set[tuple[str, str]] = set()

        cat_tokens: dict[str, list[int]] = {"task_a": [], "general_replay": []}
        cat_counts: Counter = Counter()
        origin_counts: Counter = Counter()
        lang_counts: Counter = Counter()
        family_counts: Counter = Counter()
        elf_sizes: list[int] = []

        s1b_lo, s1b_hi = SEED_RANGE_STEP1B_TRAIN if split_name == "train" else SEED_RANGE_STEP1B_VAL
        s2c_lo, s2c_hi = SEED_RANGE_STAGE2C_TRAIN if split_name == "train" else SEED_RANGE_STAGE2C_VAL

        for row in rows:
            row_id = str(row.get("id", "<missing>"))
            if row_id in ids:
                raise AssertionError(f"{split_name}: duplicate id {row_id!r}")
            if row_id in forb_ids:
                raise AssertionError(f"{split_name} row {row_id}: id overlaps Step 1c eval/rl_train")
            ids.add(row_id)

            cat = row.get("category")
            if cat not in ("task_a", "general_replay"):
                raise AssertionError(f"{split_name} row {row_id}: unexpected category {cat!r}")
            cat_counts[cat] += 1

            _check_uniform_messages(row.get("messages"), row_id, cat)

            p_key = row_user_prompt_key(row)
            if p_key in prompts:
                raise AssertionError(f"{split_name}: duplicate normalized user prompt at {row_id}")
            if p_key in s1_val_norm:
                raise AssertionError(f"{split_name} row {row_id}: prompt overlaps Stage 1 validation")
            if p_key in forb_prompts:
                raise AssertionError(f"{split_name} row {row_id}: prompt overlaps Step 1c eval/rl_train")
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
                if origin in ("procedural", "procedural_s2c"):
                    if not isinstance(seed_idx, int):
                        raise AssertionError(f"{split_name} row {row_id}: missing int seed_idx for {origin}")
                    # Hard Step 1c seed-range exclusion.
                    for r_name, (r_lo, r_hi) in (
                        ("STEP1C_EVAL", SEED_RANGE_STEP1C_EVAL),
                        ("STEP1C_RL", SEED_RANGE_STEP1C_RL),
                        ("STEP1C_FRESH", SEED_RANGE_STEP1C_FRESH),
                    ):
                        if r_lo <= seed_idx < r_hi:
                            raise AssertionError(f"{split_name} row {row_id}: seed_idx={seed_idx} leaks into {r_name}")
                    if origin == "procedural" and not (s1b_lo <= seed_idx < s1b_hi):
                        raise AssertionError(
                            f"{split_name} row {row_id}: Step 1b seed_idx={seed_idx} outside [{s1b_lo}, {s1b_hi})"
                        )
                    if origin == "procedural_s2c" and not (s2c_lo <= seed_idx < s2c_hi):
                        raise AssertionError(
                            f"{split_name} row {row_id}: Stage 2c seed_idx={seed_idx} outside [{s2c_lo}, {s2c_hi})"
                        )

                assistant_msg = row["messages"][-1]
                assistant_txt = assistant_msg["content"]
                cot_txt = assistant_msg["reasoning_content"]

                elf_bytes = decode_bytes(assistant_txt, require_delimiters=True, strict=True)
                if elf_bytes is None:
                    raise AssertionError(f"{split_name} row {row_id}: invalid <bytes_start>...<bytes_end> block")
                if not (120 < len(elf_bytes) <= max_elf_bytes):
                    raise AssertionError(
                        f"{split_name} row {row_id}: ELF size {len(elf_bytes)} outside (120, {max_elf_bytes}]"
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

                # Inline-byte CoT exact bit-for-bit reconstruction gate.
                ok_inline, msg_inline = verify_cot_inline_bytes(cot_txt, elf_bytes, base_vaddr=CANONICAL_VADDR)
                if not ok_inline:
                    raise AssertionError(f"{split_name} row {row_id}: inline-byte CoT verification failed: {msg_inline}")
                inline_checked += 1

                sha = hashlib.sha256(elf_bytes).hexdigest()
                if row.get("elf_sha256") and row["elf_sha256"] != sha:
                    raise AssertionError(f"{split_name} row {row_id}: elf_sha256 mismatch")
                if sha in elf_hashes:
                    raise AssertionError(f"{split_name} row {row_id}: duplicate elf_sha256")
                if sha in forb_shas:
                    raise AssertionError(f"{split_name} row {row_id}: elf_sha256 overlaps Step 1c eval/rl_train")
                elf_hashes.add(sha)
                elf_sizes.append(len(elf_bytes))

                bsig = str(row.get("behavior_sig") or "")
                if not bsig:
                    raise AssertionError(f"{split_name} row {row_id}: missing behavior_sig")
                if bsig in behavior_sigs:
                    raise AssertionError(f"{split_name} row {row_id}: duplicate behavior_sig")
                if bsig in forb_bsigs:
                    raise AssertionError(f"{split_name} row {row_id}: behavior_sig overlaps Step 1c eval/rl_train")
                behavior_sigs.add(bsig)

                if verified_tasks_by_id is not None and row_id in verified_tasks_by_id:
                    trec = verified_tasks_by_id[row_id]
                    spec_norm = normalize_prompt_text(str(trec.get("spec") or ""))
                    if spec_norm in specs:
                        raise AssertionError(f"{split_name} row {row_id}: duplicate normalized spec")
                    if spec_norm in forb_specs:
                        raise AssertionError(f"{split_name} row {row_id}: spec overlaps Step 1c eval/rl_train")
                    specs.add(spec_norm)
                    if origin in ("procedural", "procedural_s2c"):
                        p_pair = _extract_proc_param_pair(fam, trec.get("params_key"))
                        if p_pair is not None:
                            if p_pair in pkeys:
                                raise AssertionError(f"{split_name} row {row_id}: duplicate params_key {p_pair}")
                            if p_pair in forb_pkeys:
                                raise AssertionError(f"{split_name} row {row_id}: params_key {p_pair} overlaps Step 1c")
                            pkeys.add(p_pair)
                    if verify_execution:
                        reexec_jobs.append((split_name, row_id, elf_bytes, trec["tests"]))
                elif verify_execution:
                    raise AssertionError(f"{split_name} row {row_id}: missing verified task record for re-execution")

            n_tok = _render_and_validate_row(tokenizer, row, max_tokens)
            cat_tokens[cat].append(n_tok)

        total_n = len(rows)
        rep_ratio = cat_counts["general_replay"] / total_n
        if not (min_replay_ratio <= rep_ratio <= max_replay_ratio):
            raise AssertionError(
                f"{split_name} general_replay ratio {rep_ratio:.4f} outside [{min_replay_ratio:.3f}, {max_replay_ratio:.3f}]"
            )

        return {
            "ids": ids,
            "prompts": prompts,
            "specs": specs,
            "sources": sources,
            "elf_hashes": elf_hashes,
            "behavior_sigs": behavior_sigs,
            "pkeys": pkeys,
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
        print(f"[validate_stage2c] Re-executing {len(reexec_jobs)} decoded ELF64 binaries natively...", flush=True)
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as pool:
            for split_name, row_id, err in pool.map(_verify_one_reexec, reexec_jobs, chunksize=32):
                if err:
                    raise AssertionError(f"{split_name} row {row_id}: final re-execution failed: {err}")
                reexec_checked += 1
                if reexec_checked % 1000 == 0 or reexec_checked == len(reexec_jobs):
                    print(f"[validate_stage2c] Re-executed {reexec_checked}/{len(reexec_jobs)} binaries...", flush=True)

    # Train <-> Validation disjointness gates.
    for name, ov in (
        ("id", tr_info["ids"] & va_info["ids"]),
        ("prompt", tr_info["prompts"] & va_info["prompts"]),
        ("spec", tr_info["specs"] & va_info["specs"]),
        ("source_id", tr_info["sources"] & va_info["sources"]),
        ("elf_sha256", tr_info["elf_hashes"] & va_info["elf_hashes"]),
        ("behavior_sig", tr_info["behavior_sigs"] & va_info["behavior_sigs"]),
        ("params_key", tr_info["pkeys"] & va_info["pkeys"]),
    ):
        if ov:
            raise AssertionError(f"Train/val {name} overlap: {len(ov)}")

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

    def _size_stats(vals: list[int]) -> dict[str, int]:
        return {
            "min": vals[0] if vals else 0,
            "median": _percentile(vals, 0.50),
            "p95": _percentile(vals, 0.95),
            "max": vals[-1] if vals else 0,
        }

    return {
        "gates_passed": True,
        "inline_byte_cot": True,
        "max_tokens_cap": max_tokens,
        "max_elf_bytes_cap": max_elf_bytes,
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
        "train_elf_size_stats": _size_stats(tr_info["elf_sizes"]),
        "val_elf_size_stats": _size_stats(va_info["elf_sizes"]),
        "inline_byte_verified_rows": inline_checked,
        "reexecution_verified_rows": reexec_checked,
        "train_val_overlaps": {
            "id": 0,
            "prompt": 0,
            "spec": 0,
            "source_id": 0,
            "elf_sha256": 0,
            "behavior_sig": 0,
            "params_key": 0,
        },
        "step1c_contamination_overlaps": {
            "task_id": 0,
            "elf_sha256": 0,
            "behavior_sig": 0,
            "spec": 0,
            "prompt": 0,
            "params_key": 0,
        },
        "reserved_seed_ranges": {
            "step1b_train": list(SEED_RANGE_STEP1B_TRAIN),
            "step1b_val": list(SEED_RANGE_STEP1B_VAL),
            "step1c_eval": list(SEED_RANGE_STEP1C_EVAL),
            "step1c_rl": list(SEED_RANGE_STEP1C_RL),
            "step1c_fresh": list(SEED_RANGE_STEP1C_FRESH),
            "stage2c_train": list(SEED_RANGE_STAGE2C_TRAIN),
            "stage2c_val": list(SEED_RANGE_STAGE2C_VAL),
        },
    }
