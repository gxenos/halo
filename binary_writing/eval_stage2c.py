"""SFT Go/No-Go evaluation helpers: held-out task scoring, inline-byte copy fidelity, and breakdown."""

from __future__ import annotations

import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from binary_writing.eval_stage2b import (
    _chat_completion_full,
    extract_byte_token_elf,
    grade_elf_candidate,
)
from binary_writing.task_a_cot import (
    _INLINE_BYTE_LINE_RE,
    extract_inline_bytes_from_cot,
)

_SECTION_PAYLOAD_PREFIXES = (
    ".text Forward-Pass Layout",
    ".rodata:",
    ".data:",
)
_SECTION_HEADER_PREFIX = "ELF64 Header Bytes"
_SECTION_STOP_PREFIXES = (
    ".text_end:",
    ".bss:",
    "ELF64 Header & Segment Layout",
    "Plan:",
    "Registers:",
)


def _positional_byte_accuracy(pred_b: bytes | None, ref_b: bytes | None) -> float | None:
    if pred_b is None or ref_b is None:
        return None
    max_len = max(len(pred_b), len(ref_b))
    if max_len == 0:
        return 1.0
    matches = sum(1 for a, b in zip(pred_b, ref_b) if a == b)
    return round(matches / max_len, 6)


def extract_inline_bytes_lenient(cot_text: str, *, base_vaddr: int = 0x400000) -> tuple[bytes | None, int]:
    """Leniently concatenate inline hex bytes from CoT (header rows then payload rows) ignoring offset gaps."""
    if not cot_text or not cot_text.strip():
        return None, 0

    section: str | None = None
    header_chunks: list[bytes] = []
    payload_chunks: list[bytes] = []
    inline_line_count = 0

    for line in cot_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(_SECTION_HEADER_PREFIX):
            section = "header"
            continue
        if any(stripped.startswith(p) for p in _SECTION_PAYLOAD_PREFIXES):
            section = "payload"
            continue
        if any(stripped.startswith(p) for p in _SECTION_STOP_PREFIXES):
            section = None
            continue

        m = _INLINE_BYTE_LINE_RE.match(line)
        if not m:
            continue

        raw = bytes.fromhex(m.group(2))
        inline_line_count += 1
        addr_val = int(m.group(1), 16)
        file_off = (addr_val - base_vaddr) if addr_val >= base_vaddr else addr_val

        if section == "header" or (section is None and file_off < 0x78):
            header_chunks.append(raw)
        else:
            payload_chunks.append(raw)

    if not header_chunks and not payload_chunks:
        return None, 0
    return b"".join(header_chunks) + b"".join(payload_chunks), inline_line_count


def compute_inline_copy_fidelity(
    reasoning: str,
    elf_bytes: bytes | None,
    *,
    base_vaddr: int = 0x400000,
) -> tuple[dict[str, Any], bytes | None]:
    """Measure how faithfully emitted <b:XX> output copies the inline hex bytes planned in CoT.

    Returns (metrics_dict, strict_cot_bytes_or_none).
    """
    strict_bytes: bytes | None = None
    strict_err = ""
    if reasoning and reasoning.strip():
        try:
            strict_bytes = extract_inline_bytes_from_cot(reasoning, base_vaddr=base_vaddr)
        except ValueError as exc:
            strict_err = str(exc)
    else:
        strict_err = "empty reasoning"

    lenient_bytes, inline_line_count = extract_inline_bytes_lenient(reasoning, base_vaddr=base_vaddr)

    strict_parsed = strict_bytes is not None
    lenient_parsed = lenient_bytes is not None

    strict_exact = strict_parsed and elf_bytes is not None and strict_bytes == elf_bytes
    strict_acc = _positional_byte_accuracy(elf_bytes, strict_bytes) if (strict_parsed and elf_bytes is not None) else None

    lenient_exact = lenient_parsed and elf_bytes is not None and lenient_bytes == elf_bytes
    lenient_acc = (
        _positional_byte_accuracy(elf_bytes, lenient_bytes) if (lenient_parsed and elf_bytes is not None) else None
    )

    metrics = {
        "cot_has_inline_hex": inline_line_count > 0,
        "cot_inline_line_count": inline_line_count,
        "strict_cot_parsed": strict_parsed,
        "strict_cot_len": len(strict_bytes) if strict_bytes is not None else 0,
        "strict_cot_error": strict_err,
        "strict_exact_copy": strict_exact,
        "strict_byte_acc": strict_acc,
        "lenient_cot_parsed": lenient_parsed,
        "lenient_cot_len": len(lenient_bytes) if lenient_bytes is not None else 0,
        "lenient_exact_copy": lenient_exact,
        "lenient_byte_acc": lenient_acc,
    }
    return metrics, strict_bytes


def grade_step1c_candidate(
    elf_bytes: bytes | None,
    tests: list[dict[str, Any]],
    hidden_tests: list[dict[str, Any]] | None = None,
    *,
    timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """Grade one candidate ELF64 binary on all tests (strict Pass@1) + hidden_tests (Step 3 RL parity)."""
    full_res = grade_elf_candidate(elf_bytes, tests, timeout_sec=timeout_sec)

    # Also compute Step 3 RL hidden-split metrics for apples-to-apples comparison.
    if not hidden_tests:
        hidden_res = full_res
    elif not full_res["valid_elf64"]:
        hidden_res = {
            "valid_elf64": False,
            "exec_clean": False,
            "passed": 0,
            "total": len(hidden_tests),
            "pass_all": False,
            "reward": 0.0,
        }
    elif full_res["pass_all"]:
        hidden_res = {
            "valid_elf64": True,
            "exec_clean": True,
            "passed": len(hidden_tests),
            "total": len(hidden_tests),
            "pass_all": True,
            "reward": full_res["reward"],
        }
    elif full_res["passed"] == 0 and not full_res["exec_clean"]:
        # Crashed immediately on every executed test -> check hidden directly only if needed;
        # grade_elf_candidate is fast (~5ms for SIGSEGV) so run it to be exact.
        hidden_res = grade_elf_candidate(elf_bytes, hidden_tests, timeout_sec=timeout_sec)
    else:
        hidden_res = grade_elf_candidate(elf_bytes, hidden_tests, timeout_sec=timeout_sec)

    return {
        **full_res,
        "hidden_exec_clean": bool(hidden_res["exec_clean"]),
        "hidden_passed": int(hidden_res["passed"]),
        "hidden_total": int(hidden_res["total"]),
        "hidden_pass_all": bool(hidden_res["pass_all"]),
        "hidden_reward": float(hidden_res["reward"]),
    }


def generate_stage2c_completions(
    base_url: str,
    model_name: str,
    eval_rows: list[dict[str, Any]],
    *,
    max_tokens: int = 5120,
    max_workers: int = 16,
    timeout: float = 300.0,
) -> list[dict[str, Any]]:
    """Run vLLM chat completions on Step 1c eval rows and extract output ELF + CoT copy fidelity."""

    def _run_one(idx: int, row: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = row["prompt"]
        resp = _chat_completion_full(
            base_url,
            model_name,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            timeout=timeout,
            retries=2,
        )
        content = resp["content"]
        reasoning = resp["reasoning"]
        usage = resp["usage"]
        comp_tokens = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)

        dec = extract_byte_token_elf(content, reasoning)
        elf_bytes = dec["elf_bytes"]
        valid_format = dec["valid_format"]
        fallback_in_reasoning = dec["fallback_in_reasoning"]
        elf_len = len(elf_bytes) if elf_bytes is not None else 0
        tok_per_byte = round(comp_tokens / elf_len, 4) if comp_tokens > 0 and elf_len > 0 else None

        copy_metrics, strict_cot_bytes = compute_inline_copy_fidelity(reasoning, elf_bytes)

        return idx, {
            "id": row["id"],
            "origin": row.get("origin"),
            "family": row.get("family"),
            "ood_family": bool(row.get("ood_family", False)),
            "difficulty": row.get("difficulty"),
            "language": row.get("language"),
            "gold_file_size": row.get("file_size"),
            "finish_reason": resp["finish_reason"],
            "truncated": resp["finish_reason"] == "length",
            "completion_tokens": comp_tokens,
            "prompt_tokens": prompt_tokens,
            "cot_present": bool(reasoning.strip()),
            "cot_chars": len(reasoning),
            "content_chars": len(content),
            "valid_format": valid_format,
            "fallback_in_reasoning": fallback_in_reasoning,
            "elf_bytes": elf_bytes,
            "strict_cot_bytes": strict_cot_bytes,
            "elf_size": elf_len,
            "tokens_per_byte": tok_per_byte,
            "copy_fidelity": copy_metrics,
            "content_head": content[:240],
            "reasoning_head": reasoning[:240],
        }

    indexed: list[tuple[int, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, idx, row) for idx, row in enumerate(eval_rows)]
        for fut in as_completed(futs):
            indexed.append(fut.result())

    indexed.sort(key=lambda x: x[0])
    return [rec for _, rec in indexed]


def _summarize_slice(
    rows: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]],
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}

    valid_fmt = sum(1 for gen, _, _ in rows if gen["valid_format"])
    valid_elf = sum(1 for _, gr, _ in rows if gr["valid_elf64"])
    exec_clean = sum(1 for _, gr, _ in rows if gr["exec_clean"])
    pass_cnt = sum(1 for _, gr, _ in rows if gr["pass_all"])
    cot_cnt = sum(1 for gen, _, _ in rows if gen["cot_present"])
    stop_cnt = sum(1 for gen, _, _ in rows if gen["finish_reason"] == "stop")
    trunc_cnt = sum(1 for gen, _, _ in rows if gen.get("truncated") or gen["finish_reason"] == "length")
    fb_cnt = sum(1 for gen, _, _ in rows if gen.get("fallback_in_reasoning"))

    # Hidden-split (Step 3 RL parity) metrics
    hid_pass_cnt = sum(1 for _, gr, _ in rows if gr.get("hidden_pass_all", gr["pass_all"]))
    hid_exec_clean = sum(1 for _, gr, _ in rows if gr.get("hidden_exec_clean", gr["exec_clean"]))
    hid_pass_fracs = [
        (gr["hidden_passed"] / gr["hidden_total"]) if gr.get("hidden_total", 0) > 0 else 0.0
        for _, gr, _ in rows
    ]
    hid_rewards = [float(gr.get("hidden_reward", gr["reward"])) for _, gr, _ in rows]

    # Full-suite metrics
    test_rates = [gr["passed"] / gr["total"] if gr["total"] > 0 else 0.0 for _, gr, _ in rows]
    rewards = [float(gr["reward"]) for _, gr, _ in rows]
    comp_toks = [gen["completion_tokens"] for gen, _, _ in rows if gen["completion_tokens"] > 0]
    cot_chars = [gen["cot_chars"] for gen, _, _ in rows]
    elf_sizes = [gr["file_size"] for _, gr, _ in rows if gr["valid_elf64"]]
    tok_per_byte = [
        gen["tokens_per_byte"]
        for gen, gr, _ in rows
        if gr["valid_elf64"] and gen.get("tokens_per_byte")
    ]

    # Inline-byte-to-output copy fidelity metrics
    cf_list = [gen.get("copy_fidelity") or {} for gen, _, _ in rows]
    has_inline_cnt = sum(1 for cf in cf_list if cf.get("cot_has_inline_hex"))
    strict_parsed_cnt = sum(1 for cf in cf_list if cf.get("strict_cot_parsed"))
    strict_exact_cnt = sum(1 for cf in cf_list if cf.get("strict_exact_copy"))
    strict_both_valid = [
        cf for (gen, _, _), cf in zip(rows, cf_list) if cf.get("strict_cot_parsed") and gen["valid_format"]
    ]
    strict_accs = [float(cf["strict_byte_acc"]) for cf in cf_list if cf.get("strict_byte_acc") is not None]

    lenient_parsed_cnt = sum(1 for cf in cf_list if cf.get("lenient_cot_parsed"))
    lenient_exact_cnt = sum(1 for cf in cf_list if cf.get("lenient_exact_copy"))
    lenient_both_valid = [
        cf for (gen, _, _), cf in zip(rows, cf_list) if cf.get("lenient_cot_parsed") and gen["valid_format"]
    ]
    lenient_accs = [float(cf["lenient_byte_acc"]) for cf in cf_list if cf.get("lenient_byte_acc") is not None]

    # Optional diagnostic: what Pass@1 did the strictly-reconstructed CoT inline bytes achieve?
    cot_grades_present = any(cgr is not None for _, _, cgr in rows)
    cot_pass_cnt = sum(1 for _, _, cgr in rows if cgr and cgr.get("pass_all"))
    cot_valid_elf_cnt = sum(1 for _, _, cgr in rows if cgr and cgr.get("valid_elf64"))
    cot_exec_clean_cnt = sum(1 for _, _, cgr in rows if cgr and cgr.get("exec_clean"))
    cot_pass_but_out_fail = sum(
        1 for _, gr, cgr in rows if cgr and cgr.get("pass_all") and not gr["pass_all"]
    )

    passes = [
        {
            "id": gen["id"],
            "origin": gen.get("origin"),
            "family": gen.get("family"),
            "ood_family": gen.get("ood_family"),
            "difficulty": gen.get("difficulty"),
            "elf_size": gr["file_size"],
            "completion_tokens": gen["completion_tokens"],
            "reward": gr["reward"],
        }
        for gen, gr, _ in rows
        if gr["pass_all"]
    ][:8]

    failures = [
        {
            "id": gen["id"],
            "origin": gen.get("origin"),
            "family": gen.get("family"),
            "ood_family": gen.get("ood_family"),
            "finish_reason": gen["finish_reason"],
            "valid_format": gen["valid_format"],
            "valid_elf64": gr["valid_elf64"],
            "passed": gr["passed"],
            "total": gr["total"],
            "strict_cot_parsed": (gen.get("copy_fidelity") or {}).get("strict_cot_parsed"),
            "strict_exact_copy": (gen.get("copy_fidelity") or {}).get("strict_exact_copy"),
            "error": gr["first_failure"] or gr["error"],
        }
        for gen, gr, _ in rows
        if not gr["pass_all"]
    ][:8]

    out: dict[str, Any] = {
        "count": n,
        "valid_format_rate": round(valid_fmt / n, 4),
        "valid_elf64_rate": round(valid_elf / n, 4),
        "exec_clean_rate": round(exec_clean / n, 4),
        "pass_count": pass_cnt,
        "pass_at_1": round(pass_cnt / n, 4),
        "mean_pass_frac": round(sum(test_rates) / n, 4),
        "mean_rl_reward": round(sum(rewards) / n, 4),
        "hidden_pass_count": hid_pass_cnt,
        "hidden_pass_at_1": round(hid_pass_cnt / n, 4),
        "hidden_exec_clean_rate": round(hid_exec_clean / n, 4),
        "hidden_mean_pass_frac": round(sum(hid_pass_fracs) / n, 4),
        "hidden_mean_rl_reward": round(sum(hid_rewards) / n, 4),
        "cot_present_rate": round(cot_cnt / n, 4),
        "mean_cot_chars": round(sum(cot_chars) / n, 1),
        "finish_stop_rate": round(stop_cnt / n, 4),
        "truncation_count": trunc_cnt,
        "truncation_rate": round(trunc_cnt / n, 4),
        "fallback_in_reasoning_count": fb_cnt,
        "mean_completion_tokens": round(sum(comp_toks) / len(comp_toks), 1) if comp_toks else 0.0,
        "mean_elf_bytes": round(sum(elf_sizes) / len(elf_sizes), 1) if elf_sizes else 0.0,
        "mean_tokens_per_byte": round(sum(tok_per_byte) / len(tok_per_byte), 3) if tok_per_byte else None,
        "cot_has_inline_hex_rate": round(has_inline_cnt / n, 4),
        "cot_strict_parse_rate": round(strict_parsed_cnt / n, 4),
        "cot_strict_exact_copy_rate": round(strict_exact_cnt / n, 4),
        "cot_strict_exact_copy_given_both_valid": (
            round(sum(1 for cf in strict_both_valid if cf.get("strict_exact_copy")) / len(strict_both_valid), 4)
            if strict_both_valid
            else None
        ),
        "cot_strict_mean_byte_acc": round(sum(strict_accs) / len(strict_accs), 4) if strict_accs else None,
        "cot_lenient_parse_rate": round(lenient_parsed_cnt / n, 4),
        "cot_lenient_exact_copy_rate": round(lenient_exact_cnt / n, 4),
        "cot_lenient_exact_copy_given_both_valid": (
            round(sum(1 for cf in lenient_both_valid if cf.get("lenient_exact_copy")) / len(lenient_both_valid), 4)
            if lenient_both_valid
            else None
        ),
        "cot_lenient_mean_byte_acc": round(sum(lenient_accs) / len(lenient_accs), 4) if lenient_accs else None,
        "sample_passes": passes,
        "sample_failures": failures,
    }
    if cot_grades_present:
        out["cot_reconstructed_valid_elf64_rate"] = round(cot_valid_elf_cnt / n, 4)
        out["cot_reconstructed_exec_clean_rate"] = round(cot_exec_clean_cnt / n, 4)
        out["cot_reconstructed_pass_count"] = cot_pass_cnt
        out["cot_reconstructed_pass_at_1"] = round(cot_pass_cnt / n, 4)
        out["cot_pass_but_output_fail_count"] = cot_pass_but_out_fail
    return out


def aggregate_stage2c_metrics(
    gen_records: list[dict[str, Any]],
    grade_by_id: dict[str, dict[str, Any]],
    cot_grade_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate Step 1c eval metrics overall and by origin, ID/OOD, origin×ID/OOD, difficulty, and language."""
    paired = [
        (gen, grade_by_id[gen["id"]], (cot_grade_by_id or {}).get(gen["id"]))
        for gen in gen_records
    ]

    by_origin: dict[str, list[Any]] = defaultdict(list)
    by_ood: dict[str, list[Any]] = defaultdict(list)
    by_origin_ood: dict[str, list[Any]] = defaultdict(list)
    by_difficulty: dict[str, list[Any]] = defaultdict(list)
    by_language: dict[str, list[Any]] = defaultdict(list)

    for item in paired:
        gen = item[0]
        origin = str(gen.get("origin") or "unknown")
        ood_tag = "ood" if gen.get("ood_family") else "id"
        by_origin[origin].append(item)
        by_ood[ood_tag].append(item)
        by_origin_ood[f"{origin}_{ood_tag}"].append(item)
        if gen.get("difficulty"):
            by_difficulty[str(gen["difficulty"])].append(item)
        if gen.get("language"):
            by_language[str(gen["language"])].append(item)

    return {
        "overall": _summarize_slice(paired),
        "by_origin": {k: _summarize_slice(v) for k, v in sorted(by_origin.items())},
        "by_ood": {k: _summarize_slice(v) for k, v in sorted(by_ood.items())},
        "by_origin_ood": {k: _summarize_slice(v) for k, v in sorted(by_origin_ood.items())},
        "by_difficulty": {k: _summarize_slice(v) for k, v in sorted(by_difficulty.items())},
        "by_language": {k: _summarize_slice(v) for k, v in sorted(by_language.items())},
    }


def summarize_stage2c_go_nogo(
    task_a_metrics: dict[str, Any],
    gsm8k_init: dict[str, Any],
    gsm8k_sft: dict[str, Any],
    *,
    checkpoint: str = "",
    label: str = "",
) -> dict[str, Any]:
    """Build the SFT Go/No-Go gate summary from held-out metrics and the GSM8K retention probe."""
    ov = task_a_metrics.get("overall", {})
    by_orig_ood = task_a_metrics.get("by_origin_ood", {})

    pass1 = float(ov.get("pass_at_1", 0.0))
    valid_elf64 = float(ov.get("valid_elf64_rate", 0.0))
    exec_clean = float(ov.get("exec_clean_rate", 0.0))
    cot_present = float(ov.get("cot_present_rate", 0.0))
    trunc_rate = float(ov.get("truncation_rate", 0.0))

    proc_ood_pass1 = float(by_orig_ood.get("procedural_ood", {}).get("pass_at_1", 0.0))
    proc_id_pass1 = float(by_orig_ood.get("procedural_id", {}).get("pass_at_1", 0.0))

    init_acc = float(gsm8k_init.get("accuracy", 0.0))
    sft_acc = float(gsm8k_sft.get("accuracy", 0.0))
    gsm8k_drop = round(init_acc - sft_acc, 4)

    gates = {
        "pass1_positive": {
            "actual": pass1,
            "threshold": "> 0.0",
            "passed": pass1 > 0.0,
        },
        "exec_clean_ge_50pct": {
            "actual": exec_clean,
            "threshold": ">= 0.50",
            "passed": exec_clean >= 0.50,
        },
        "valid_elf64_ge_80pct": {
            "actual": valid_elf64,
            "threshold": ">= 0.80",
            "passed": valid_elf64 >= 0.80,
        },
        "procedural_id_ge_50pct": {
            "actual": proc_id_pass1,
            "threshold": ">= 0.50",
            "passed": proc_id_pass1 >= 0.50,
        },
        "procedural_ood_positive": {
            "actual": proc_ood_pass1,
            "threshold": "> 0.0",
            "passed": proc_ood_pass1 > 0.0,
        },
        "cot_present_ge_90pct": {
            "actual": cot_present,
            "threshold": ">= 0.90",
            "passed": cot_present >= 0.90,
        },
        "gsm8k_drop_le_3pct": {
            "init_accuracy": init_acc,
            "sft_accuracy": sft_acc,
            "drop": gsm8k_drop,
            "threshold": "<= 0.03",
            "passed": gsm8k_drop <= 0.03,
        },
    }

    return {
        "label": label,
        "checkpoint": checkpoint,
        "all_gates_passed": all(g["passed"] for g in gates.values()),
        "gates": gates,
        "truncation_rate": trunc_rate,
        "stage2c_step1c_eval": task_a_metrics,
        "gsm8k_init": gsm8k_init,
        "gsm8k_sft": gsm8k_sft,
    }


def select_best_checkpoint_report(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the best checkpoint from evaluated Stage 2c candidates (e.g. epoch-1 vs epoch-2)."""
    if not reports:
        raise ValueError("No checkpoint reports provided")

    def _rank_key(rep: dict[str, Any]) -> tuple[int, float, float, float, float]:
        ov = rep.get("stage2c_step1c_eval", {}).get("overall", {})
        gsm_ok = 1 if rep.get("gates", {}).get("gsm8k_drop_le_3pct", {}).get("passed", True) else 0
        return (
            gsm_ok,
            float(ov.get("pass_at_1", 0.0)),
            float(ov.get("mean_rl_reward", 0.0)),
            float(ov.get("exec_clean_rate", 0.0)),
            float(ov.get("valid_elf64_rate", 0.0)),
        )

    return max(reports, key=_rank_key)
