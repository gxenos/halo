"""Validation gates, public/hidden test splitting, native re-execution, and manifest for Step 1c."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from typing import Any

from binary_writing.elf64 import parse_elf64
from binary_writing.task_a_compiler import (
    CANONICAL_ENTRY,
    CANONICAL_VADDR,
    MAX_TASK_A_ELF_BYTES,
    decode_test_case,
    run_elf_unit_tests,
)
from binary_writing.task_a_cot import format_task_a_user_prompt
from binary_writing.task_a_procedural import (
    SEED_RANGE_STEP1B_TRAIN,
    SEED_RANGE_STEP1B_VAL,
    SEED_RANGE_STEP1C_EVAL,
    SEED_RANGE_STEP1C_FRESH,
    SEED_RANGE_STEP1C_RL,
)
from binary_writing.validate_stage1 import normalize_prompt_text


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def _normalize_test_case(test: dict[str, Any]) -> dict[str, Any]:
    """Convert any supported test dict into canonical {stdin_b64, stdout_b64, exit_code}."""
    stdin_b, stdout_b, rc = decode_test_case(test)
    return {
        "stdin_b64": base64.b64encode(stdin_b).decode("ascii"),
        "stdout_b64": base64.b64encode(stdout_b).decode("ascii"),
        "exit_code": int(rc),
    }


def _outcome_sig(test: dict[str, Any]) -> tuple[str, int]:
    return (str(test["stdout_b64"]), int(test["exit_code"]))


def split_public_hidden_tests(
    tests: list[dict[str, Any]],
    n_public: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split tests into (public_tests, hidden_tests, combined_ordered_tests) with >=2 distinct outcomes each."""
    norm = [_normalize_test_case(t) for t in tests]
    n = len(norm)
    k = 2 if n < 6 else min(n_public, n - 2)
    if k < 2 or (n - k) < 2:
        raise ValueError(f"Need at least 4 tests to split into public/hidden, got {n}")

    sigs = [_outcome_sig(t) for t in norm]
    if len(set(sigs)) < 2:
        raise ValueError("Cannot split tests: fewer than 2 distinct (stdout, exit_code) outcomes overall")

    # Fast greedy preference: include index 0, then add distinct outcomes, verifying hidden keeps >=2 outcomes.
    chosen: list[int] = [0]
    seen_pub = {sigs[0]}
    for idx in range(1, n):
        if len(chosen) >= k:
            break
        if sigs[idx] not in seen_pub:
            chosen.append(idx)
            seen_pub.add(sigs[idx])
    for idx in range(1, n):
        if len(chosen) >= k:
            break
        if idx not in chosen:
            chosen.append(idx)

    chosen_set = set(chosen)
    hidden_sigs = {sigs[i] for i in range(n) if i not in chosen_set}
    if len(seen_pub) < 2 or len(hidden_sigs) < 2:
        # Exhaustive search over k-subsets prioritizing index 0 when greedy left hidden single-outcome.
        found: tuple[int, ...] | None = None
        for comb in combinations(range(n), k):
            c_set = set(comb)
            pub_u = {sigs[i] for i in comb}
            hid_u = {sigs[i] for i in range(n) if i not in c_set}
            if len(pub_u) >= 2 and len(hid_u) >= 2:
                found = comb
                break
        if found is None:
            raise ValueError("Cannot split tests such that both public_tests and hidden_tests have >= 2 distinct outcomes")
        chosen = list(found)
        chosen_set = set(chosen)

    public_tests = [norm[i] for i in chosen]
    hidden_tests = [norm[i] for i in range(n) if i not in chosen_set]
    return public_tests, hidden_tests, public_tests + hidden_tests


def classify_difficulty(file_size: int, n_insns: int) -> str:
    """Bucket Task A complexity from canonical ELF size and instruction count."""
    if file_size <= 280 and n_insns <= 45:
        return "easy"
    if file_size > 550 or n_insns > 110:
        return "hard"
    return "medium"


def _extract_proc_param_pair(family: str, params_key: Any) -> tuple[str, str] | None:
    if not isinstance(params_key, str) or not params_key:
        return None
    raw_pk = params_key.split(":", 1)[1] if ":" in params_key else params_key
    return (family, raw_pk)


def build_step1c_row(
    task: dict[str, Any],
    *,
    split: str,
    prompt_idx: int,
) -> dict[str, Any]:
    """Build one Step 1c row compatible with both eval_stage2b.py and Halo GRPO trainers."""
    if split not in ("eval", "rl_train"):
        raise ValueError(f"Unsupported Step 1c dataset split {split!r}; expected 'eval' or 'rl_train'")

    prompt_text = format_task_a_user_prompt(task, prompt_idx=prompt_idx)
    public_tests, hidden_tests, ordered_tests = split_public_hidden_tests(task["tests"], n_public=3)
    file_size = int(task["file_size"])
    n_insns = len(task.get("insns") or [])

    return {
        "id": str(task["task_id"]),
        "split": split,
        "origin": str(task["origin"]),
        "family": str(task["family"]),
        "ood_family": bool(task.get("ood_family", False)),
        "language": str(task["language"]),
        "title": str(task.get("title") or ""),
        "spec": str(task["spec"]),
        "io_contract": str(task.get("io_contract") or ""),
        "seed_idx": task.get("seed_idx"),
        "params_key": task.get("params_key"),
        "file_size": file_size,
        "elf_sha256": str(task["elf_sha256"]),
        "behavior_sig": str(task["behavior_sig"]),
        "difficulty": classify_difficulty(file_size, n_insns),
        "prompt": prompt_text,
        "tests": ordered_tests,
        "public_tests": public_tests,
        "hidden_tests": hidden_tests,
        "answer": json.dumps(
            {
                "task_id": str(task["task_id"]),
                "ref_elf_size": file_size,
                "public_tests": public_tests,
                "hidden_tests": hidden_tests,
                "tests": ordered_tests,
            },
            ensure_ascii=False,
        ),
    }


def _verify_one_reexec(item: tuple[str, str, bytes, list[dict[str, Any]]]) -> tuple[str, str, str]:
    split_name, row_id, elf_bytes, tests = item
    res = run_elf_unit_tests(elf_bytes, tests)
    return split_name, row_id, ("" if res["ok"] else res["error"])


def validate_step1c_dataset(
    eval_rows: list[dict[str, Any]],
    rl_rows: list[dict[str, Any]],
    *,
    target_eval: int,
    target_rl: int,
    forbidden_shas: set[str] | None = None,
    forbidden_bsigs: set[str] | None = None,
    forbidden_specs: set[str] | None = None,
    forbidden_prompts: set[str] | None = None,
    forbidden_param_keys: set[tuple[str, str]] | None = None,
    forbidden_task_ids: set[str] | None = None,
    eval_seed_range: tuple[int, int] = SEED_RANGE_STEP1C_EVAL,
    rl_seed_range: tuple[int, int] = SEED_RANGE_STEP1C_RL,
    verified_tasks_by_id: dict[str, dict[str, Any]] | None = None,
    verify_execution: bool = False,
    generated_with: list[str] | None = None,
) -> dict[str, Any]:
    """Validate Step 1c eval and rl_train schema, seed bounds, anti-contamination, and native re-execution."""
    if len(eval_rows) != target_eval:
        raise AssertionError(f"Expected {target_eval} eval rows, got {len(eval_rows)}")
    if len(rl_rows) != target_rl:
        raise AssertionError(f"Expected {target_rl} rl_train rows, got {len(rl_rows)}")

    forb_shas = set(forbidden_shas or set())
    forb_bsigs = set(forbidden_bsigs or set())
    forb_specs = {normalize_prompt_text(s) for s in (forbidden_specs or set())}
    forb_prompts = {normalize_prompt_text(p) for p in (forbidden_prompts or set())}
    forb_pkeys = set(forbidden_param_keys or set())
    forb_ids = set(forbidden_task_ids or set())

    reexec_jobs: list[tuple[str, str, bytes, list[dict[str, Any]]]] = []

    def _inspect_split(rows: list[dict[str, Any]], expected_split: str, seed_range: tuple[int, int]) -> dict[str, Any]:
        ids: set[str] = set()
        shas: set[str] = set()
        bsigs: set[str] = set()
        specs: set[str] = set()
        prompts: set[str] = set()
        pkeys: set[tuple[str, str]] = set()

        origin_counts: Counter = Counter()
        ood_counts: Counter = Counter()
        lang_counts: Counter = Counter()
        diff_counts: Counter = Counter()
        family_counts: Counter = Counter()
        elf_sizes: list[int] = []
        test_counts: list[int] = []
        pub_counts: list[int] = []
        hid_counts: list[int] = []

        seed_lo, seed_hi = seed_range

        for row in rows:
            row_id = str(row.get("id") or "")
            if not row_id:
                raise AssertionError(f"{expected_split}: row missing 'id'")
            if row_id in ids:
                raise AssertionError(f"{expected_split}: duplicate id {row_id!r}")
            if row_id in forb_ids:
                raise AssertionError(f"{expected_split} row {row_id}: id collides with Step 1a/1b")
            ids.add(row_id)

            if row.get("split") != expected_split:
                raise AssertionError(f"{expected_split} row {row_id}: split={row.get('split')!r}")

            prompt = row.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise AssertionError(f"{expected_split} row {row_id}: empty prompt")
            prompt_norm = normalize_prompt_text(prompt)
            if prompt_norm in prompts:
                raise AssertionError(f"{expected_split} row {row_id}: duplicate normalized prompt")
            if prompt_norm in forb_prompts:
                raise AssertionError(f"{expected_split} row {row_id}: prompt overlaps Step 1a/1b")
            prompts.add(prompt_norm)

            spec = row.get("spec")
            if not isinstance(spec, str) or not spec.strip():
                raise AssertionError(f"{expected_split} row {row_id}: empty spec")
            spec_norm = normalize_prompt_text(spec)
            if spec_norm in specs:
                raise AssertionError(f"{expected_split} row {row_id}: duplicate normalized spec")
            if spec_norm in forb_specs:
                raise AssertionError(f"{expected_split} row {row_id}: spec overlaps Step 1a/1b")
            specs.add(spec_norm)

            sha = str(row.get("elf_sha256") or "")
            if not sha:
                raise AssertionError(f"{expected_split} row {row_id}: missing elf_sha256")
            if sha in shas:
                raise AssertionError(f"{expected_split} row {row_id}: duplicate elf_sha256")
            if sha in forb_shas:
                raise AssertionError(f"{expected_split} row {row_id}: elf_sha256 overlaps Step 1a/1b")
            shas.add(sha)

            bsig = str(row.get("behavior_sig") or "")
            if not bsig:
                raise AssertionError(f"{expected_split} row {row_id}: missing behavior_sig")
            if bsig in bsigs:
                raise AssertionError(f"{expected_split} row {row_id}: duplicate behavior_sig")
            if bsig in forb_bsigs:
                raise AssertionError(f"{expected_split} row {row_id}: behavior_sig overlaps Step 1a/1b")
            bsigs.add(bsig)

            file_size = int(row.get("file_size") or 0)
            if not (120 < file_size <= MAX_TASK_A_ELF_BYTES):
                raise AssertionError(
                    f"{expected_split} row {row_id}: file_size {file_size} outside (120, {MAX_TASK_A_ELF_BYTES}]"
                )
            elf_sizes.append(file_size)

            origin = str(row.get("origin") or "")
            family = str(row.get("family") or "")
            lang = str(row.get("language") or "")
            diff = str(row.get("difficulty") or "")
            origin_counts[origin] += 1
            ood_counts["ood" if row.get("ood_family") else "id"] += 1
            lang_counts[lang] += 1
            diff_counts[diff] += 1
            family_counts[family] += 1

            seed_idx = row.get("seed_idx")
            if origin == "procedural":
                if not isinstance(seed_idx, int) or not (seed_lo <= seed_idx < seed_hi):
                    raise AssertionError(
                        f"{expected_split} row {row_id}: seed_idx={seed_idx} outside [{seed_lo}, {seed_hi})"
                    )
                for r_name, (r_lo, r_hi) in (
                    ("STEP1B_TRAIN", SEED_RANGE_STEP1B_TRAIN),
                    ("STEP1B_VAL", SEED_RANGE_STEP1B_VAL),
                    ("STEP1C_FRESH", SEED_RANGE_STEP1C_FRESH),
                ):
                    if r_lo <= seed_idx < r_hi:
                        raise AssertionError(f"{expected_split} row {row_id}: seed_idx={seed_idx} leaks into {r_name}")
                p_pair = _extract_proc_param_pair(family, row.get("params_key"))
                if p_pair is None:
                    raise AssertionError(f"{expected_split} row {row_id}: procedural row missing params_key")
                if p_pair in pkeys:
                    raise AssertionError(f"{expected_split} row {row_id}: duplicate procedural params_key {p_pair}")
                if p_pair in forb_pkeys:
                    raise AssertionError(f"{expected_split} row {row_id}: params_key {p_pair} overlaps Step 1b")
                pkeys.add(p_pair)

            tests = row.get("tests") or []
            pub = row.get("public_tests") or []
            hid = row.get("hidden_tests") or []
            if not (10 <= len(tests) <= 20):
                raise AssertionError(f"{expected_split} row {row_id}: len(tests)={len(tests)} outside [10, 20]")
            if len(pub) < 2 or len(hid) < 6:
                raise AssertionError(
                    f"{expected_split} row {row_id}: invalid split len(public)={len(pub)}, len(hidden)={len(hid)}"
                )
            if len(pub) + len(hid) != len(tests):
                raise AssertionError(f"{expected_split} row {row_id}: public + hidden != tests")
            if len({_outcome_sig(t) for t in pub}) < 2:
                raise AssertionError(f"{expected_split} row {row_id}: public_tests has < 2 distinct outcomes")
            if len({_outcome_sig(t) for t in hid}) < 2:
                raise AssertionError(f"{expected_split} row {row_id}: hidden_tests has < 2 distinct outcomes")

            test_counts.append(len(tests))
            pub_counts.append(len(pub))
            hid_counts.append(len(hid))

            try:
                ans = json.loads(row.get("answer") or "")
            except (TypeError, json.JSONDecodeError) as exc:
                raise AssertionError(f"{expected_split} row {row_id}: invalid JSON in answer: {exc}") from exc
            if ans.get("task_id") != row_id or len(ans.get("hidden_tests") or []) != len(hid):
                raise AssertionError(f"{expected_split} row {row_id}: malformed answer payload")

            if verify_execution:
                if verified_tasks_by_id is None or row_id not in verified_tasks_by_id:
                    raise AssertionError(f"{expected_split} row {row_id}: missing verified task record for re-execution")
                elf_b64 = verified_tasks_by_id[row_id].get("elf_b64")
                if not elf_b64:
                    raise AssertionError(f"{expected_split} row {row_id}: missing elf_b64")
                elf_bytes = base64.b64decode(elf_b64)
                parsed = parse_elf64(elf_bytes, strict=True)
                if parsed["ehdr"]["e_entry"] != CANONICAL_ENTRY or parsed["phdrs"][0]["p_vaddr"] != CANONICAL_VADDR:
                    raise AssertionError(f"{expected_split} row {row_id}: non-canonical entry/vaddr")
                if hashlib.sha256(elf_bytes).hexdigest() != sha:
                    raise AssertionError(f"{expected_split} row {row_id}: elf_sha256 mismatch vs elf_b64")
                reexec_jobs.append((expected_split, row_id, elf_bytes, tests))

        return {
            "ids": ids,
            "shas": shas,
            "bsigs": bsigs,
            "specs": specs,
            "prompts": prompts,
            "pkeys": pkeys,
            "origin_counts": dict(origin_counts),
            "ood_counts": dict(ood_counts),
            "lang_counts": dict(lang_counts),
            "diff_counts": dict(diff_counts),
            "family_counts": dict(family_counts),
            "elf_sizes": sorted(elf_sizes),
            "test_counts": sorted(test_counts),
            "pub_counts": sorted(pub_counts),
            "hid_counts": sorted(hid_counts),
        }

    ev_info = _inspect_split(eval_rows, "eval", eval_seed_range)
    rl_info = _inspect_split(rl_rows, "rl_train", rl_seed_range)

    # Strict eval <-> rl_train cross-split disjointness gates.
    id_overlap = ev_info["ids"] & rl_info["ids"]
    sha_overlap = ev_info["shas"] & rl_info["shas"]
    bsig_overlap = ev_info["bsigs"] & rl_info["bsigs"]
    spec_overlap = ev_info["specs"] & rl_info["specs"]
    prompt_overlap = ev_info["prompts"] & rl_info["prompts"]
    pkey_overlap = ev_info["pkeys"] & rl_info["pkeys"]

    for name, overlap in (
        ("id", id_overlap),
        ("elf_sha256", sha_overlap),
        ("behavior_sig", bsig_overlap),
        ("spec", spec_overlap),
        ("prompt", prompt_overlap),
        ("params_key", pkey_overlap),
    ):
        if overlap:
            raise AssertionError(f"eval <-> rl_train {name} overlap: {len(overlap)} items")

    reexec_checked = 0
    if verify_execution and reexec_jobs:
        print(f"[validate_step1c] Re-executing {len(reexec_jobs)} ELF64 binaries natively (spawn pool)...", flush=True)
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as pool:
            for split_name, row_id, err in pool.map(_verify_one_reexec, reexec_jobs, chunksize=32):
                if err:
                    raise AssertionError(f"{split_name} row {row_id}: final re-execution failed: {err}")
                reexec_checked += 1
                if reexec_checked % 400 == 0 or reexec_checked == len(reexec_jobs):
                    print(f"[validate_step1c] Re-executed {reexec_checked}/{len(reexec_jobs)} binaries...", flush=True)

    def _size_stats(vals: list[int]) -> dict[str, int]:
        return {
            "min": vals[0] if vals else 0,
            "median": _percentile(vals, 0.50),
            "p95": _percentile(vals, 0.95),
            "max": vals[-1] if vals else 0,
        }

    return {
        "gates_passed": True,
        "generated_with": generated_with or [],
        "eval_rows": len(eval_rows),
        "rl_rows": len(rl_rows),
        "eval_origin_counts": ev_info["origin_counts"],
        "rl_origin_counts": rl_info["origin_counts"],
        "eval_ood_counts": ev_info["ood_counts"],
        "rl_ood_counts": rl_info["ood_counts"],
        "eval_language_counts": ev_info["lang_counts"],
        "rl_language_counts": rl_info["lang_counts"],
        "eval_difficulty_counts": ev_info["diff_counts"],
        "rl_difficulty_counts": rl_info["diff_counts"],
        "eval_unique_families": len(ev_info["family_counts"]),
        "rl_unique_families": len(rl_info["family_counts"]),
        "eval_elf_size_stats": _size_stats(ev_info["elf_sizes"]),
        "rl_elf_size_stats": _size_stats(rl_info["elf_sizes"]),
        "eval_test_count_range": [ev_info["test_counts"][0], ev_info["test_counts"][-1]] if ev_info["test_counts"] else [0, 0],
        "rl_test_count_range": [rl_info["test_counts"][0], rl_info["test_counts"][-1]] if rl_info["test_counts"] else [0, 0],
        "reexecution_verified_rows": reexec_checked,
        "cross_split_overlaps": {
            "id": 0,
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
        },
    }
