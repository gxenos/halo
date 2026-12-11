"""Exit-gate scoring and vLLM HTTP evaluation helpers for Step 2a (Stage 1 Byte-Bridge SFT)."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from binary_writing.byte_tokens import decode_bytes
from binary_writing.elf64 import ELF_MAGIC, MINIMAL_ELF64_HEADER_SIZE

_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*|\s*```")
_HEX_ONLY_RE = re.compile(r"^[0-9a-fA-F]+$")
_ELF_FIELD_RE = re.compile(
    r"(e_entry|vaddr|filesz|memsz|flags)\s*[=:]\s*([A-Za-z0-9_x]+)"
)


def _strip_code_fences(text: str) -> str:
    return _CODE_FENCE_RE.sub("", text).strip()


def _byte_accuracy(pred_b: bytes | None, gold_b: bytes | None) -> float:
    if not gold_b or pred_b is None:
        return 0.0
    max_len = max(len(gold_b), len(pred_b))
    matches = sum(1 for a, b in zip(pred_b, gold_b) if a == b)
    return matches / max_len if max_len > 0 else 1.0


def score_hex_to_bytes(pred_text: str, gold_text: str) -> dict[str, Any]:
    """Score Hex -> <b:XX> conversion using strict delimited byte decoding."""
    gold_bytes = decode_bytes(gold_text, require_delimiters=True, strict=True)
    pred_bytes = decode_bytes(pred_text, require_delimiters=True, strict=True)
    exact = gold_bytes is not None and pred_bytes is not None and pred_bytes == gold_bytes
    return {
        "exact": exact,
        "valid_format": pred_bytes is not None,
        "byte_acc": _byte_accuracy(pred_bytes, gold_bytes),
    }


def score_bytes_to_hex(pred_text: str, gold_text: str) -> dict[str, Any]:
    """Score <b:XX> -> Hex conversion (both decoded-byte equality and normalized string equality)."""
    gold_norm = " ".join(gold_text.strip().lower().split())
    pred_clean = _strip_code_fences(pred_text).lower()
    pred_norm = " ".join(pred_clean.split())

    gold_compact = gold_norm.replace(" ", "")
    pred_compact = re.sub(r"\s+", "", pred_clean)

    gold_b: bytes | None = None
    pred_b: bytes | None = None
    exact_bytes = False
    valid_format = False
    if _HEX_ONLY_RE.match(gold_compact) and _HEX_ONLY_RE.match(pred_compact) and len(pred_compact) % 2 == 0:
        try:
            gold_b = bytes.fromhex(gold_compact)
            pred_b = bytes.fromhex(pred_compact)
            valid_format = True
            exact_bytes = pred_b == gold_b
        except ValueError:
            pass

    return {
        "exact": exact_bytes,
        "exact_str": pred_norm == gold_norm,
        "valid_format": valid_format,
        "byte_acc": _byte_accuracy(pred_b, gold_b),
    }


def score_asm_to_bytes_short(pred_text: str, gold_text: str) -> dict[str, Any]:
    """Score short x86-64 NASM -> <b:XX> assembly with exact match and positional byte accuracy."""
    gold_bytes = decode_bytes(gold_text, require_delimiters=True, strict=True)
    pred_bytes = decode_bytes(pred_text, require_delimiters=True, strict=True)
    exact = gold_bytes is not None and pred_bytes is not None and pred_bytes == gold_bytes
    return {
        "exact": exact,
        "valid_format": pred_bytes is not None,
        "byte_acc": _byte_accuracy(pred_bytes, gold_bytes),
    }


def _normalize_asm_lines(text: str) -> list[str]:
    cleaned = _strip_code_fences(text)
    lines: list[str] = []
    for line in cleaned.splitlines():
        norm = " ".join(line.strip().lower().split())
        if norm:
            lines.append(norm)
    return lines


def score_bytes_to_asm(pred_text: str, gold_text: str) -> dict[str, Any]:
    """Score <b:XX> -> x86-64 Intel disassembly by normalized line comparison."""
    gold_lines = _normalize_asm_lines(gold_text)
    pred_lines = _normalize_asm_lines(pred_text)
    exact = bool(gold_lines) and pred_lines == gold_lines
    line_acc = 0.0
    if gold_lines:
        matches = sum(1 for a, b in zip(pred_lines, gold_lines) if a == b)
        line_acc = matches / max(len(gold_lines), len(pred_lines))
    return {
        "exact": exact,
        "line_acc": line_acc,
    }


def score_elf_header_build(pred_text: str, gold_text: str) -> dict[str, Any]:
    """Score ELF64 120-byte minimal header synthesis."""
    gold_bytes = decode_bytes(gold_text, require_delimiters=True, strict=True)
    pred_bytes = decode_bytes(pred_text, require_delimiters=True, strict=True)
    exact = gold_bytes is not None and pred_bytes is not None and pred_bytes == gold_bytes
    valid_magic = (
        pred_bytes is not None
        and len(pred_bytes) == MINIMAL_ELF64_HEADER_SIZE
        and pred_bytes[:4] == ELF_MAGIC
    )
    return {
        "exact": exact,
        "valid_format": pred_bytes is not None,
        "valid_magic_120b": valid_magic,
        "byte_acc": _byte_accuracy(pred_bytes, gold_bytes),
    }


def score_elf_header_parse(pred_text: str, gold_text: str) -> dict[str, Any]:
    """Score ELF64 header parse output by exact normalized match and key-field match."""
    gold_norm = "\n".join(" ".join(ln.split()) for ln in gold_text.strip().splitlines() if ln.strip())
    pred_norm = "\n".join(" ".join(ln.split()) for ln in _strip_code_fences(pred_text).splitlines() if ln.strip())

    gold_fields = dict(_ELF_FIELD_RE.findall(gold_norm))
    pred_fields = dict(_ELF_FIELD_RE.findall(pred_norm))
    key_fields_match = bool(gold_fields) and all(pred_fields.get(k) == v for k, v in gold_fields.items())
    return {
        "exact": pred_norm == gold_norm,
        "key_fields_match": key_fields_match,
    }


def _normalize_numeric_str(raw: str) -> str | None:
    s = raw.strip().replace(",", "").replace("$", "").rstrip(".")
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return s
    if val.is_integer():
        return str(int(val))
    return str(val).rstrip("0").rstrip(".")


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer from GSM8K gold or model prediction."""
    if not text:
        return None
    m = _HASH_ANS_RE.search(text)
    if m:
        tail = m.group(1)
        nums = _NUM_RE.findall(tail)
        if nums:
            return _normalize_numeric_str(nums[-1])
        return _normalize_numeric_str(tail)
    nums = _NUM_RE.findall(text)
    if nums:
        return _normalize_numeric_str(nums[-1])
    return None


def score_gsm8k(pred_text: str, gold_answer: str) -> bool:
    """Return True if extracted numeric answers match."""
    gold_val = extract_gsm8k_answer(gold_answer)
    pred_val = extract_gsm8k_answer(pred_text)
    return gold_val is not None and pred_val is not None and pred_val == gold_val


# ---------------------------------------------------------------------------
# vLLM HTTP evaluation runner
# ---------------------------------------------------------------------------

def format_gemma4_sft_prompt(messages: list[dict[str, str]]) -> str:
    """Render Gemma-4 exact SFT training prompt (without <|channel>thought<channel|>)."""
    parts = ["<bos>"]
    for m in messages:
        role = "model" if m["role"] == "assistant" else m["role"]
        parts.append(f"<|turn>{role}\n{m['content']}<turn|>\n")
    parts.append("<|turn>model\n")
    return "".join(parts)


def _post_json_with_retries(
    url: str,
    body: dict[str, Any],
    *,
    timeout: float = 180.0,
    retries: int = 2,
) -> dict[str, Any]:
    payload = json.dumps(body).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"vLLM request to {url} failed after {retries + 1} attempts: {last_err}")


def _chat_completion(
    base_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    timeout: float = 180.0,
    retries: int = 2,
) -> str:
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
    msg = data["choices"][0]["message"]
    return msg.get("content") or ""


def _raw_completion(
    base_url: str,
    model_name: str,
    prompt: str,
    *,
    max_tokens: int,
    timeout: float = 180.0,
    retries: int = 2,
) -> str:
    url = base_url.rstrip("/") + "/v1/completions"
    data = _post_json_with_retries(
        url,
        {
            "model": model_name,
            "prompt": prompt,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stop": ["<turn|>", "<eos>"],
            "skip_special_tokens": False,
        },
        timeout=timeout,
        retries=retries,
    )
    return data["choices"][0].get("text") or ""


def _run_batch(
    base_url: str,
    model_name: str,
    items: list[dict[str, Any]],
    *,
    max_tokens: int,
    max_workers: int = 16,
    use_raw_completion: bool = False,
) -> list[tuple[dict[str, Any], str]]:
    results: list[tuple[int, dict[str, Any], str]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        if use_raw_completion:
            fut_map = {
                pool.submit(
                    _raw_completion,
                    base_url,
                    model_name,
                    format_gemma4_sft_prompt(item["prompt_messages"]),
                    max_tokens=max_tokens,
                ): (idx, item)
                for idx, item in enumerate(items)
            }
        else:
            fut_map = {
                pool.submit(
                    _chat_completion,
                    base_url,
                    model_name,
                    item["prompt_messages"],
                    max_tokens=max_tokens,
                ): (idx, item)
                for idx, item in enumerate(items)
            }
        for fut in as_completed(fut_map):
            idx, item = fut_map[fut]
            pred = fut.result()
            results.append((idx, item, pred))
    results.sort(key=lambda x: x[0])
    return [(item, pred) for _, item, pred in results]


def evaluate_gsm8k_probe(
    base_url: str,
    model_name: str,
    gsm8k_rows: list[dict[str, Any]],
    *,
    max_workers: int = 16,
) -> dict[str, Any]:
    """Evaluate 100-item GSM8K probe on a running vLLM endpoint."""
    items = [
        {
            "id": r.get("id", f"gsm8k_{i}"),
            "question": r["question"],
            "gold": r["answer"],
            "prompt_messages": [
                {
                    "role": "user",
                    "content": (
                        f"{r['question']}\n\n"
                        "Solve step by step and give the final numeric answer after ####."
                    ),
                }
            ],
        }
        for i, r in enumerate(gsm8k_rows)
    ]
    preds = _run_batch(base_url, model_name, items, max_tokens=1024, max_workers=max_workers)
    correct = 0
    samples: list[dict[str, Any]] = []
    for item, pred_text in preds:
        ok = score_gsm8k(pred_text, item["gold"])
        if ok:
            correct += 1
        if len(samples) < 5:
            samples.append(
                {
                    "id": item["id"],
                    "correct": ok,
                    "gold_ans": extract_gsm8k_answer(item["gold"]),
                    "pred_ans": extract_gsm8k_answer(pred_text),
                }
            )
    total = len(items)
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "samples": samples,
    }


def evaluate_stage1_validation(
    base_url: str,
    model_name: str,
    val_rows: list[dict[str, Any]],
    *,
    max_parse_samples: int = 60,
    max_workers: int = 16,
) -> dict[str, Any]:
    """Evaluate held-out Stage 1 validation subsets via vLLM."""
    target_items: list[dict[str, Any]] = []
    parse_count = 0

    for r in val_rows:
        subcat = r.get("subcategory", "")
        cat = r.get("category", "")
        msgs = r["messages"]
        user_msgs = msgs[:-1]
        gold = msgs[-1]["content"]

        if cat == "hex_byte":
            group = "hex_to_bytes" if subcat.startswith("hex_to_bytes") else "bytes_to_hex"
        elif subcat == "asm_to_bytes_short":
            group = "asm_to_bytes_short"
        elif subcat == "bytes_to_asm":
            group = "bytes_to_asm"
        elif subcat == "elf_header_build":
            group = "elf_header_build"
        elif subcat == "elf_header_parse":
            if parse_count >= max_parse_samples:
                continue
            parse_count += 1
            group = "elf_header_parse"
        else:
            continue

        target_items.append(
            {
                "id": r["id"],
                "group": group,
                "subcategory": subcat,
                "prompt_messages": user_msgs,
                "gold": gold,
            }
        )

    preds = _run_batch(
        base_url,
        model_name,
        target_items,
        max_tokens=2048,
        max_workers=max_workers,
        use_raw_completion=True,
    )
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    failures_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hex_le_256_scores: list[dict[str, Any]] = []
    asm_le_40_scores: list[dict[str, Any]] = []

    for item, pred_text in preds:
        g = item["group"]
        gold_len_bytes = 0
        if g == "hex_to_bytes":
            sc = score_hex_to_bytes(pred_text, item["gold"])
            gold_b = decode_bytes(item["gold"], require_delimiters=True, strict=True)
            gold_len_bytes = len(gold_b) if gold_b is not None else 0
            if 0 < gold_len_bytes <= 256:
                hex_le_256_scores.append(sc)
        elif g == "bytes_to_hex":
            sc = score_bytes_to_hex(pred_text, item["gold"])
            gold_len_bytes = len(bytes.fromhex(re.sub(r"\s+", "", item["gold"])))
            if 0 < gold_len_bytes <= 256:
                hex_le_256_scores.append(sc)
        elif g == "asm_to_bytes_short":
            sc = score_asm_to_bytes_short(pred_text, item["gold"])
            gold_b = decode_bytes(item["gold"], require_delimiters=True, strict=True)
            gold_len_bytes = len(gold_b) if gold_b is not None else 0
            if 0 < gold_len_bytes <= 40:
                asm_le_40_scores.append(sc)
        elif g == "bytes_to_asm":
            sc = score_bytes_to_asm(pred_text, item["gold"])
        elif g == "elf_header_build":
            sc = score_elf_header_build(pred_text, item["gold"])
        else:
            sc = score_elf_header_parse(pred_text, item["gold"])
        by_group[g].append(sc)
        if not sc["exact"] and len(failures_by_group[g]) < 3:
            failures_by_group[g].append(
                {
                    "id": item["id"],
                    "gold_len": len(item["gold"]),
                    "pred_len": len(pred_text),
                    "pred_head": pred_text[:200],
                    "score": sc,
                }
            )

    summary: dict[str, Any] = {}
    for g, scores in sorted(by_group.items()):
        n = len(scores)
        entry: dict[str, Any] = {
            "count": n,
            "exact_count": sum(1 for s in scores if s["exact"]),
            "exact_rate": round(sum(1 for s in scores if s["exact"]) / n, 4) if n else 0.0,
        }
        for extra_k in ("valid_format", "exact_str", "valid_magic_120b", "key_fields_match"):
            if extra_k in scores[0]:
                entry[f"{extra_k}_rate"] = round(sum(1 for s in scores if s[extra_k]) / n, 4)
        for float_k in ("byte_acc", "line_acc"):
            if float_k in scores[0]:
                entry[f"mean_{float_k}"] = round(sum(s[float_k] for s in scores) / n, 4)
        if failures_by_group[g]:
            entry["failure_samples"] = failures_by_group[g]
        summary[g] = entry

    # Combined Hex <-> Byte metric across both directions
    hex_scores = by_group.get("hex_to_bytes", []) + by_group.get("bytes_to_hex", [])
    hex_n = len(hex_scores)
    summary["hex_byte_combined"] = {
        "count": hex_n,
        "exact_count": sum(1 for s in hex_scores if s["exact"]),
        "exact_rate": round(sum(1 for s in hex_scores if s["exact"]) / hex_n, 4) if hex_n else 0.0,
    }
    # Non-gating length-breakdown diagnostics
    summary["hex_byte_le_256b"] = {
        "count": len(hex_le_256_scores),
        "exact_count": sum(1 for s in hex_le_256_scores if s["exact"]),
        "exact_rate": round(
            sum(1 for s in hex_le_256_scores if s["exact"]) / len(hex_le_256_scores), 4
        )
        if hex_le_256_scores
        else 0.0,
    }
    summary["asm_short_le_40b"] = {
        "count": len(asm_le_40_scores),
        "exact_count": sum(1 for s in asm_le_40_scores if s["exact"]),
        "exact_rate": round(
            sum(1 for s in asm_le_40_scores if s["exact"]) / len(asm_le_40_scores), 4
        )
        if asm_le_40_scores
        else 0.0,
        "mean_byte_acc": round(
            sum(s["byte_acc"] for s in asm_le_40_scores) / len(asm_le_40_scores), 4
        )
        if asm_le_40_scores
        else 0.0,
    }
    return summary


def summarize_exit_gates(
    val_metrics: dict[str, Any],
    gsm8k_init: dict[str, Any],
    gsm8k_sft: dict[str, Any],
) -> dict[str, Any]:
    """Check the three Step 2a exit gates from PLAN.md."""
    hex_rate = val_metrics.get("hex_byte_combined", {}).get("exact_rate", 0.0)
    asm_short_rate = val_metrics.get("asm_to_bytes_short", {}).get("exact_rate", 0.0)
    init_acc = gsm8k_init.get("accuracy", 0.0)
    sft_acc = gsm8k_sft.get("accuracy", 0.0)
    gsm8k_drop = round(init_acc - sft_acc, 4)

    gates = {
        "hex_byte_gt_98pct": {
            "actual": hex_rate,
            "threshold": "> 0.98",
            "passed": hex_rate > 0.98,
        },
        "asm_short_gt_75pct": {
            "actual": asm_short_rate,
            "threshold": "> 0.75",
            "passed": asm_short_rate > 0.75,
        },
        "gsm8k_drop_le_2pct": {
            "init_accuracy": init_acc,
            "sft_accuracy": sft_acc,
            "drop": gsm8k_drop,
            "threshold": "<= 0.02",
            "passed": gsm8k_drop <= 0.02,
        },
    }
    all_passed = all(g["passed"] for g in gates.values())
    return {
        "all_gates_passed": all_passed,
        "gates": gates,
        "validation_metrics": val_metrics,
        "gsm8k_init": gsm8k_init,
        "gsm8k_sft": gsm8k_sft,
    }
