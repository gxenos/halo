"""Exit-gate scoring, Base-vs-SFT comparison, and isolated ELF64 execution grading for Step 2b."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from binary_writing.byte_tokens import decode_bytes
from binary_writing.elf64 import PT_LOAD, parse_elf64
from binary_writing.eval_stage2a import (
    _post_json_with_retries,
    extract_gsm8k_answer,
    score_gsm8k,
)
from binary_writing.task_a_compiler import (
    MAX_TASK_A_ELF_BYTES,
    _limit_child_resources,
    decode_test_case,
)

_FENCE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_-]*)\s*\n(.*?)```", flags=re.DOTALL)
_XXD_LINE_RE = re.compile(r"^[0-9a-fA-F]{4,8}:\s+([0-9a-fA-F\s]+?)(?:\s{2,}.*)?$")
_HEX_BYTE_TOKEN_RE = re.compile(r"(?:0x)?([0-9a-fA-F]{2})\b")
_HEX_CONTIG_RE = re.compile(r"(?:0x)?[0-9a-fA-F]+")


def format_base_hex_prompt(spec: str, io_contract: str = "") -> str:
    """Build a plain-English Task A prompt asking Base model for a fenced hex ELF64 binary."""
    spec_clean = (spec or "").strip()
    io_clean = (io_contract or "").strip()
    io_line = (
        f"I/O Contract: {io_clean}\n"
        if io_clean and io_clean.lower() not in spec_clean.lower()
        else ""
    )
    return (
        "Write a standalone Linux x86-64 static ELF64 executable (vaddr=0x400000, e_entry=0x400078, "
        "single PT_LOAD segment, <= 1500 bytes, using only raw Linux syscalls read=0, write=1, exit=60) "
        "for the following task.\n\n"
        f"Specification:\n{spec_clean}\n{io_line}\n"
        "Output ONLY the complete raw ELF64 executable bytes as hexadecimal inside a single fenced "
        "```hex ... ``` code block (starting with 7f 45 4c 46)."
    )


def _parse_hex_candidate(raw_text: str) -> bytes | None:
    """Parse spaced/newline/colon/0x-prefixed or xxd-formatted hex text into bytes."""
    if not raw_text or not raw_text.strip():
        return None

    lines = raw_text.splitlines()
    # Handle xxd-style lines if present (e.g., "00000000: 7f45 4c46 0201 ...  .ELF..")
    xxd_chunks: list[str] = []
    non_empty_lines = [ln.strip() for ln in lines if ln.strip()]
    if non_empty_lines and all(_XXD_LINE_RE.match(ln) for ln in non_empty_lines):
        for ln in non_empty_lines:
            m = _XXD_LINE_RE.match(ln)
            if m:
                xxd_chunks.append(m.group(1))
        text = " ".join(xxd_chunks)
    else:
        text = raw_text

    # Normalize 0x prefixes and separators (spaces, colons, commas, hyphens).
    cleaned = re.sub(r"0[xX]", "", text)
    cleaned = re.sub(r"[\s:,\-|]+", "", cleaned)
    if not cleaned or len(cleaned) % 2 != 0:
        return None
    if not re.fullmatch(r"[0-9a-fA-F]+", cleaned):
        return None
    try:
        return bytes.fromhex(cleaned)
    except ValueError:
        return None


def _extract_hex_from_magic(text: str) -> bytes | None:
    """Locate ELF magic (7f454c46) inside noisy text and extract contiguous hex bytes."""
    # Strip spaces/0x/colons/newlines on lines starting near 7f 45 4c 46.
    magic_pat = re.compile(
        r"(?:0x)?7f[\s:,\-]*(?:0x)?45[\s:,\-]*(?:0x)?4c[\s:,\-]*(?:0x)?46",
        flags=re.IGNORECASE,
    )
    m = magic_pat.search(text)
    if not m:
        return None
    tail = text[m.start() :]
    # Stop at closing fence or blank line followed by prose.
    if "```" in tail:
        tail = tail.split("```", 1)[0]
    hex_chars: list[str] = []
    for ln in tail.splitlines():
        s = ln.strip()
        if not s:
            if hex_chars:
                break
            continue
        m_xxd = _XXD_LINE_RE.match(s)
        if m_xxd:
            s = m_xxd.group(1)
        s_clean = re.sub(r"0[xX]", "", s)
        s_clean = re.sub(r"[\s:,\-]+", "", s_clean)
        if s_clean and re.fullmatch(r"[0-9a-fA-F]+", s_clean):
            hex_chars.append(s_clean)
        elif hex_chars:
            break
    joined = "".join(hex_chars)
    if not joined or len(joined) % 2 != 0:
        return None
    try:
        return bytes.fromhex(joined)
    except ValueError:
        return None


def extract_hex_elf_bytes(text: str) -> bytes | None:
    """Extract raw ELF64 bytes from Base model hexadecimal output."""
    if not text or not text.strip():
        return None

    blocks = _FENCE_BLOCK_RE.findall(text)
    for blk in reversed(blocks):
        parsed = _parse_hex_candidate(blk)
        if parsed:
            return parsed
        magic_parsed = _extract_hex_from_magic(blk)
        if magic_parsed:
            return magic_parsed

    direct = _parse_hex_candidate(text)
    if direct:
        return direct

    return _extract_hex_from_magic(text)


def extract_byte_token_elf(content: str, reasoning: str = "") -> dict[str, Any]:
    """Decode <bytes_start>...<bytes_end> strictly from content; check reasoning only for diagnostics."""
    elf_bytes = decode_bytes(content or "", require_delimiters=True, strict=True)
    fallback_in_reasoning = False
    if elf_bytes is None and reasoning:
        fallback_in_reasoning = decode_bytes(reasoning, require_delimiters=True, strict=True) is not None
    return {
        "elf_bytes": elf_bytes,
        "valid_format": elf_bytes is not None,
        "fallback_in_reasoning": fallback_in_reasoning,
    }


def grade_elf_candidate(
    elf_bytes: bytes | None,
    tests: list[dict[str, Any]],
    *,
    timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """Validate ELF64 header/segment and run all unit tests in an isolated temp dir.

    Returns exact Step 3 hierarchical verifiable reward components in [0, 1]:
    - +0.10: valid ELF64 x86-64 header + loadable PT_LOAD segment & in-bounds e_entry
    - +0.10: executes cleanly without SIGSEGV / SIGILL / timeout / OSError
    - +0.70 * (passed / total): byte-for-byte stdout + exit-code match
    - +0.10: compactness bonus (awarded only when 100% of tests pass and size <= 1500B)
    """
    total = len(tests)
    if elf_bytes is None:
        return {
            "valid_elf64": False,
            "exec_clean": False,
            "passed": 0,
            "total": total,
            "pass_all": False,
            "reward": 0.0,
            "file_size": 0,
            "error": "missing or invalid byte sequence",
            "first_failure": "missing or invalid byte sequence",
        }

    file_size = len(elf_bytes)
    if not (120 < file_size <= MAX_TASK_A_ELF_BYTES):
        err = f"ELF size {file_size} outside (120, {MAX_TASK_A_ELF_BYTES}]"
        return {
            "valid_elf64": False,
            "exec_clean": False,
            "passed": 0,
            "total": total,
            "pass_all": False,
            "reward": 0.0,
            "file_size": file_size,
            "error": err,
            "first_failure": err,
        }

    try:
        parsed = parse_elf64(elf_bytes, strict=True)
    except ValueError as exc:
        err = f"invalid ELF64: {exc}"
        return {
            "valid_elf64": False,
            "exec_clean": False,
            "passed": 0,
            "total": total,
            "pass_all": False,
            "reward": 0.0,
            "file_size": file_size,
            "error": err,
            "first_failure": err,
        }

    e_entry = parsed["ehdr"]["e_entry"]
    in_pt_load = any(
        ph["p_type"] == PT_LOAD and ph["p_vaddr"] <= e_entry < ph["p_vaddr"] + ph["p_filesz"]
        for ph in parsed["phdrs"]
    )
    if not in_pt_load:
        err = f"e_entry {hex(e_entry)} not covered by PT_LOAD"
        return {
            "valid_elf64": False,
            "exec_clean": False,
            "passed": 0,
            "total": total,
            "pass_all": False,
            "reward": 0.0,
            "file_size": file_size,
            "error": err,
            "first_failure": err,
        }

    decoded_tests = [decode_test_case(t) for t in tests]
    passed = 0
    fatal_errors = 0
    consecutive_fatals = 0
    first_failure = ""

    tmp_root = "/tmp" if Path("/tmp").is_dir() else None
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmpdir:
        bin_path = Path(tmpdir) / "candidate.elf"
        bin_path.write_bytes(elf_bytes)
        os.chmod(bin_path, 0o755)

        for idx, (stdin_b, exp_stdout, exp_rc) in enumerate(decoded_tests):
            try:
                proc = subprocess.run(
                    [str(bin_path)],
                    input=stdin_b,
                    capture_output=True,
                    env={},
                    cwd=tmpdir,
                    timeout=timeout_sec,
                    preexec_fn=_limit_child_resources,
                )
            except subprocess.TimeoutExpired:
                fatal_errors += 1
                consecutive_fatals += 1
                if not first_failure:
                    first_failure = f"test[{idx}] timed out"
                if consecutive_fatals >= 2:
                    break
                continue
            except OSError as exc:
                fatal_errors += 1
                consecutive_fatals += 1
                if not first_failure:
                    first_failure = f"test[{idx}] exec error: {exc}"
                if consecutive_fatals >= 2:
                    break
                continue

            if proc.returncode < 0:
                fatal_errors += 1
                consecutive_fatals += 1
                if not first_failure:
                    first_failure = f"test[{idx}] killed by signal {-proc.returncode}"
                if consecutive_fatals >= 2:
                    break
                continue

            consecutive_fatals = 0
            if proc.returncode == exp_rc and proc.stdout == exp_stdout:
                passed += 1
            elif not first_failure:
                first_failure = (
                    f"test[{idx}] mismatch: got rc={proc.returncode} stdout={proc.stdout[:48]!r}, "
                    f"expected rc={exp_rc} stdout={exp_stdout[:48]!r}"
                )

    exec_clean = fatal_errors == 0
    pass_all = exec_clean and total > 0 and passed == total
    reward = 0.10  # valid_elf64
    if exec_clean:
        reward += 0.10
    if total > 0:
        reward += 0.70 * (passed / total)
    if pass_all and file_size <= MAX_TASK_A_ELF_BYTES:
        reward += 0.10

    return {
        "valid_elf64": True,
        "exec_clean": exec_clean,
        "passed": passed,
        "total": total,
        "pass_all": pass_all,
        "reward": round(reward, 6),
        "file_size": file_size,
        "error": first_failure,
        "first_failure": first_failure,
    }


def _chat_completion_full(
    base_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    timeout: float = 240.0,
    retries: int = 2,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    data = _post_json_with_retries(
        url,
        {
            "model": model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        },
        timeout=timeout,
        retries=retries,
    )
    c0 = data["choices"][0]
    msg = c0["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
        "finish_reason": c0.get("finish_reason"),
        "usage": data.get("usage") or {},
    }


def generate_task_a_completions(
    base_url: str,
    model_name: str,
    eval_rows: list[dict[str, Any]],
    *,
    mode: str = "byte_tokens",
    max_tokens: int = 4096,
    max_workers: int = 16,
) -> list[dict[str, Any]]:
    """Run vLLM chat completions over held-out Task A eval rows and decode candidate bytes."""
    if mode not in ("byte_tokens", "hex"):
        raise ValueError(f"Unsupported generation mode {mode!r}")

    def _run_one(idx: int, row: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if mode == "hex":
            prompt = format_base_hex_prompt(row.get("spec", ""), row.get("io_contract", ""))
        else:
            prompt = row["prompt"]

        resp = _chat_completion_full(
            base_url,
            model_name,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        content = resp["content"]
        reasoning = resp["reasoning"]
        usage = resp["usage"]
        comp_tokens = int(usage.get("completion_tokens") or 0)

        if mode == "hex":
            elf_bytes = extract_hex_elf_bytes(content)
            if elf_bytes is None and reasoning:
                elf_bytes = extract_hex_elf_bytes(reasoning)
            valid_format = elf_bytes is not None
            fallback_in_reasoning = False
        else:
            dec = extract_byte_token_elf(content, reasoning)
            elf_bytes = dec["elf_bytes"]
            valid_format = dec["valid_format"]
            fallback_in_reasoning = dec["fallback_in_reasoning"]

        elf_len = len(elf_bytes) if elf_bytes is not None else 0
        tok_per_byte = round(comp_tokens / elf_len, 4) if comp_tokens > 0 and elf_len > 0 else None

        return idx, {
            "id": row["id"],
            "origin": row.get("origin"),
            "family": row.get("family"),
            "language": row.get("language"),
            "gold_file_size": row.get("file_size"),
            "mode": mode,
            "finish_reason": resp["finish_reason"],
            "completion_tokens": comp_tokens,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cot_present": bool(reasoning.strip()),
            "cot_chars": len(reasoning),
            "content_chars": len(content),
            "valid_format": valid_format,
            "fallback_in_reasoning": fallback_in_reasoning,
            "elf_bytes": elf_bytes,
            "elf_size": elf_len,
            "tokens_per_byte": tok_per_byte,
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


def evaluate_gsm8k_probe_chat(
    base_url: str,
    model_name: str,
    gsm8k_rows: list[dict[str, Any]],
    *,
    max_tokens: int = 2048,
    max_workers: int = 16,
) -> dict[str, Any]:
    """Evaluate 100-item GSM8K probe via /v1/chat/completions with reasoning parser enabled."""

    def _run_one(idx: int, row: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = (
            f"{row['question']}\n\n"
            "Solve step by step and give the final numeric answer after ####."
        )
        resp = _chat_completion_full(
            base_url,
            model_name,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        content = resp["content"]
        reasoning = resp["reasoning"]
        ok = score_gsm8k(content, row["answer"])
        ok_in_reasoning = False if ok else score_gsm8k(reasoning, row["answer"])
        return idx, {
            "id": row.get("id", f"gsm8k_{idx}"),
            "correct": ok,
            "correct_if_including_reasoning": ok or ok_in_reasoning,
            "finish_reason": resp["finish_reason"],
            "gold_ans": extract_gsm8k_answer(row["answer"]),
            "pred_ans": extract_gsm8k_answer(content),
        }

    indexed: list[tuple[int, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, idx, r) for idx, r in enumerate(gsm8k_rows)]
        for fut in as_completed(futs):
            indexed.append(fut.result())

    indexed.sort(key=lambda x: x[0])
    items = [r for _, r in indexed]
    total = len(items)
    correct = sum(1 for r in items if r["correct"])
    correct_incl_reasoning = sum(1 for r in items if r["correct_if_including_reasoning"])
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "correct_including_reasoning": correct_incl_reasoning,
        "accuracy_including_reasoning": round(correct_incl_reasoning / total, 4) if total else 0.0,
        "samples": items[:5],
    }


def _summarize_slice(rows: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    valid_fmt = sum(1 for gen, _ in rows if gen["valid_format"])
    valid_elf = sum(1 for _, gr in rows if gr["valid_elf64"])
    exec_clean = sum(1 for _, gr in rows if gr["exec_clean"])
    pass_cnt = sum(1 for _, gr in rows if gr["pass_all"])
    cot_cnt = sum(1 for gen, _ in rows if gen["cot_present"])
    stop_cnt = sum(1 for gen, _ in rows if gen["finish_reason"] == "stop")
    fb_cnt = sum(1 for gen, _ in rows if gen.get("fallback_in_reasoning"))

    test_rates = [gr["passed"] / gr["total"] if gr["total"] > 0 else 0.0 for _, gr in rows]
    rewards = [float(gr["reward"]) for _, gr in rows]
    comp_toks = [gen["completion_tokens"] for gen, _ in rows if gen["completion_tokens"] > 0]
    cot_chars = [gen["cot_chars"] for gen, _ in rows]
    elf_sizes = [gr["file_size"] for _, gr in rows if gr["valid_elf64"]]
    tok_per_byte = [gen["tokens_per_byte"] for gen, gr in rows if gr["valid_elf64"] and gen.get("tokens_per_byte")]

    passes = [
        {
            "id": gen["id"],
            "origin": gen.get("origin"),
            "family": gen.get("family"),
            "language": gen.get("language"),
            "elf_size": gr["file_size"],
            "completion_tokens": gen["completion_tokens"],
            "reward": gr["reward"],
        }
        for gen, gr in rows
        if gr["pass_all"]
    ][:5]

    failures = [
        {
            "id": gen["id"],
            "origin": gen.get("origin"),
            "family": gen.get("family"),
            "finish_reason": gen["finish_reason"],
            "valid_format": gen["valid_format"],
            "valid_elf64": gr["valid_elf64"],
            "passed": gr["passed"],
            "total": gr["total"],
            "error": gr["first_failure"] or gr["error"],
        }
        for gen, gr in rows
        if not gr["pass_all"]
    ][:5]

    return {
        "count": n,
        "valid_format_rate": round(valid_fmt / n, 4),
        "valid_elf64_rate": round(valid_elf / n, 4),
        "exec_clean_rate": round(exec_clean / n, 4),
        "pass_count": pass_cnt,
        "pass_at_1": round(pass_cnt / n, 4),
        "mean_test_pass_rate": round(sum(test_rates) / n, 4),
        "mean_rl_reward": round(sum(rewards) / n, 4),
        "cot_present_rate": round(cot_cnt / n, 4),
        "mean_cot_chars": round(sum(cot_chars) / n, 1),
        "finish_stop_rate": round(stop_cnt / n, 4),
        "fallback_in_reasoning_count": fb_cnt,
        "mean_completion_tokens": round(sum(comp_toks) / len(comp_toks), 1) if comp_toks else 0.0,
        "mean_elf_bytes": round(sum(elf_sizes) / len(elf_sizes), 1) if elf_sizes else 0.0,
        "mean_tokens_per_byte": round(sum(tok_per_byte) / len(tok_per_byte), 3) if tok_per_byte else None,
        "sample_passes": passes,
        "sample_failures": failures,
    }


def aggregate_task_a_metrics(
    gen_records: list[dict[str, Any]],
    grade_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate Task A evaluation metrics overall and by origin/language."""
    paired = [(gen, grade_by_id[gen["id"]]) for gen in gen_records]
    by_origin: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    by_language: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for gen, gr in paired:
        if gen.get("origin"):
            by_origin[str(gen["origin"])].append((gen, gr))
        if gen.get("language"):
            by_language[str(gen["language"])].append((gen, gr))

    return {
        "overall": _summarize_slice(paired),
        "by_origin": {k: _summarize_slice(v) for k, v in sorted(by_origin.items())},
        "by_language": {k: _summarize_slice(v) for k, v in sorted(by_language.items())},
    }


def summarize_stage2b_exit_gates(
    base_metrics: dict[str, Any],
    sft_metrics: dict[str, Any],
    gsm8k_init: dict[str, Any],
    gsm8k_sft: dict[str, Any],
) -> dict[str, Any]:
    """Check Step 2b exit gates comparing Base (hex) vs Stage 2b Task A SFT."""
    base_ov = base_metrics.get("overall", {})
    sft_ov = sft_metrics.get("overall", {})

    base_pass1 = float(base_ov.get("pass_at_1", 0.0))
    sft_pass1 = float(sft_ov.get("pass_at_1", 0.0))
    sft_valid_elf64 = float(sft_ov.get("valid_elf64_rate", 0.0))
    sft_cot_present = float(sft_ov.get("cot_present_rate", 0.0))

    init_acc = float(gsm8k_init.get("accuracy", 0.0))
    sft_acc = float(gsm8k_sft.get("accuracy", 0.0))
    gsm8k_drop = round(init_acc - sft_acc, 4)

    gates = {
        "clear_pass1_jump": {
            "base_pass_at_1": base_pass1,
            "sft_pass_at_1": sft_pass1,
            "delta": round(sft_pass1 - base_pass1, 4),
            "threshold": "sft > base and sft >= 0.05",
            "passed": sft_pass1 > base_pass1 and sft_pass1 >= 0.05,
        },
        "valid_elf64_ge_80pct": {
            "actual": sft_valid_elf64,
            "threshold": ">= 0.80",
            "passed": sft_valid_elf64 >= 0.80,
        },
        "cot_present_ge_90pct": {
            "actual": sft_cot_present,
            "threshold": ">= 0.90",
            "passed": sft_cot_present >= 0.90,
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
        "all_gates_passed": all(g["passed"] for g in gates.values()),
        "gates": gates,
        "base_task_a": base_metrics,
        "stage2b_task_a": sft_metrics,
        "gsm8k_init": gsm8k_init,
        "gsm8k_sft": gsm8k_sft,
    }
