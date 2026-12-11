"""Official reproducible multi-seed evaluator for Halo Binary Writing (Task A: ELF64 from scratch).

Self-contained CLI designed to run from a clean checkout on the public Halo image
(`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) with ZERO tokens and ZERO extra pip installs,
downloading only public HuggingFace models and datasets.

Supports:
- Automatic prompt/decoder mode selection (`hex` for base `google/gemma-4-26B-A4B-it`,
  `byte_tokens` for `+258` byte-token checkpoints `gxenos/gemma4-26b-byte258-*`).
- Managed local `vllm serve` lifecycle (or connecting to an existing `--base-url`).
- Configurable multi-seed evaluation (default 3 seeds: 42,43,44) on
  `gxenos/halo-binary-step1c-eval-rl` (`eval`, 260 tasks).
- Native isolated Linux x86-64 ELF64 execution grading (pluggable for Modal network-blocked sandboxes).
- Full metrics: Pass@1 (overall, ID-family/OOD-family), Pass@K across seeds,
  valid_elf64, exec_clean, pass_frac, obj (hierarchical RL reward), binary-block token efficiency
  (tok/byte via vLLM `/tokenize`), inline-byte copy fidelity, GSM8K retention, optional fresh unseen
  procedural tasks (`SEED_RANGE_STEP1C_FRESH`), and optional 2-turn `objdump -d` disassembly feedback.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import multiprocessing
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

# Ensure repo root is importable when invoked directly as `python3 binary_writing/eval_official.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from binary_writing.byte_tokens import (  # noqa: E402
    BYTES_END,
    BYTES_START,
    encode_bytes,
    extract_byte_blocks,
)
from binary_writing.elf64 import (  # noqa: E402
    MINIMAL_ELF64_HEADER_SIZE,
    PF_R,
    PF_X,
    format_elf64_summary,
    parse_elf64,
    wrap_code_as_elf64,
)
from binary_writing.eval_stage2a import (  # noqa: E402
    _post_json_with_retries,
    extract_gsm8k_answer,
    score_gsm8k,
)
from binary_writing.eval_stage2b import (  # noqa: E402
    extract_byte_token_elf,
    extract_hex_elf_bytes,
    format_base_hex_prompt,
)
from binary_writing.eval_stage2c import (  # noqa: E402
    aggregate_stage2c_metrics,
    compute_inline_copy_fidelity,
    grade_step1c_candidate,
)
from binary_writing.task_a_compiler import (  # noqa: E402
    CANONICAL_VADDR,
    _limit_child_resources,
    decode_test_case,
)
from binary_writing.task_a_cot import format_task_a_user_prompt  # noqa: E402
from binary_writing.task_a_procedural import SEED_RANGE_STEP1C_FRESH  # noqa: E402
from binary_writing.task_a_procedural_step1c import generate_fresh_eval_tasks  # noqa: E402
from binary_writing.validate_step1c import split_public_hidden_tests  # noqa: E402

DEFAULT_EVAL_DATASET = "gxenos/halo-binary-step1c-eval-rl"
DEFAULT_EVAL_SPLIT = "eval"
DEFAULT_SEEDS = "42,43,44"
DEFAULT_TEMPLATE_REL = Path("jinja-templates/gemma4/gemma4-reasoning-effort.jinja")

_FENCE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_-]*)\s*\n(.*?)```", flags=re.DOTALL)
_ELF_MAGIC_HEX_RE = re.compile(
    r"(?:0x)?7f[\s:,\-]*(?:0x)?45[\s:,\-]*(?:0x)?4c[\s:,\-]*(?:0x)?46",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Mode detection & chat-template resolution
# ---------------------------------------------------------------------------


def _fetch_public_hf_json(repo_id: str, filename: str, revision: str | None = None) -> dict[str, Any] | None:
    rev = urllib.parse.quote(revision or "main", safe="")
    url = f"https://huggingface.co/{repo_id}/raw/{rev}/{filename}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "halo-eval-official/1.0"})
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def detect_eval_mode(model: str, revision: str | None = None, requested: str = "auto") -> str:
    """Auto-select 'byte_tokens' for +258 byte-token models and 'hex' for base Gemma 4 models."""
    req = (requested or "auto").strip().lower()
    if req in ("hex", "byte_tokens"):
        return req
    if req != "auto":
        raise ValueError(f"Unsupported --mode {requested!r}; expected 'auto', 'hex', or 'byte_tokens'")

    local = Path(model)
    if local.is_dir():
        added_path = local / "added_tokens.json"
        if added_path.is_file():
            try:
                added = json.loads(added_path.read_text(encoding="utf-8"))
                if BYTES_START in added and "<b:7f>" in added:
                    return "byte_tokens"
            except Exception:
                pass
        cfg_path = local / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                vocab = cfg.get("text_config", {}).get("vocab_size") or cfg.get("vocab_size")
                if isinstance(vocab, int) and vocab >= 262400:
                    return "byte_tokens"
                if isinstance(vocab, int) and vocab <= 262200:
                    return "hex"
            except Exception:
                pass

    low = model.lower()
    if "byte258" in low or "byte-258" in low:
        return "byte_tokens"

    # Remote public config inspection (zero tokens).
    cfg_remote = _fetch_public_hf_json(model, "config.json", revision=revision)
    if isinstance(cfg_remote, dict):
        vocab = cfg_remote.get("text_config", {}).get("vocab_size") or cfg_remote.get("vocab_size")
        if isinstance(vocab, int) and vocab >= 262400:
            return "byte_tokens"
        if isinstance(vocab, int) and vocab <= 262200:
            return "hex"

    return "hex"


def resolve_chat_template(
    model: str,
    mode: str,
    *,
    explicit_template: str | None = None,
    revision: str | None = None,
) -> str | None:
    """Resolve chat template path so Base Gemma 4 and fine-tuned models both enable thinking cleanly."""
    if explicit_template:
        return explicit_template

    default_tmpl = _REPO_ROOT / DEFAULT_TEMPLATE_REL
    if not default_tmpl.is_file():
        return None

    # Base Gemma 4 on HF Hub defaults enable_thinking=False unless using Halo's reasoning template.
    if mode == "hex":
        return str(default_tmpl)

    # Fine-tuned byte258 checkpoints export chat_template.jinja with <|think|>; check local dir if present.
    local = Path(model)
    if local.is_dir():
        jinja_path = local / "chat_template.jinja"
        if jinja_path.is_file():
            txt = jinja_path.read_text(encoding="utf-8", errors="replace")
            if "<|think|>" in txt and "<|channel>thought" in txt:
                return None
        tok_cfg = local / "tokenizer_config.json"
        if tok_cfg.is_file():
            try:
                tmpl = json.loads(tok_cfg.read_text(encoding="utf-8")).get("chat_template") or ""
                if isinstance(tmpl, str) and "<|think|>" in tmpl and "<|channel>thought" in tmpl:
                    return None
            except Exception:
                pass
        return str(default_tmpl)

    # For remote HF byte258 repos, check whether chat_template.jinja exists and has thinking markers.
    rev = urllib.parse.quote(revision or "main", safe="")
    try:
        req = urllib.request.Request(
            f"https://huggingface.co/{model}/raw/{rev}/chat_template.jinja",
            headers={"User-Agent": "halo-eval-official/1.0"},
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
            if "<|think|>" in txt and "<|channel>thought" in txt:
                return None
    except Exception:
        pass
    return str(default_tmpl)


# ---------------------------------------------------------------------------
# Zero-extra-dependency public dataset loaders
# ---------------------------------------------------------------------------


def _load_hf_rows_via_datasets_server(
    dataset: str,
    *,
    config: str = "default",
    split: str = "eval",
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Pure-stdlib fallback to fetch public HF dataset rows via HuggingFace Datasets Server API."""
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    while True:
        take = page_size if limit <= 0 else min(page_size, limit - len(rows))
        if take <= 0:
            break
        qs = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": take,
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        last_err: Exception | None = None
        data: dict[str, Any] | None = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "halo-eval-official/1.0"})
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        if data is None:
            raise RuntimeError(f"Failed fetching {url}: {last_err}")
        batch = data.get("rows") or []
        if not batch:
            break
        for item in batch:
            rows.append(dict(item["row"]))
        offset += len(batch)
        if len(batch) < take:
            break
    return rows


def _load_hf_rows_via_parquet(
    dataset: str,
    *,
    split: str,
    subdir_hint: str = "",
) -> list[dict[str, Any]]:
    """Fallback using huggingface_hub + pyarrow.parquet when `datasets` is not installed."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files(repo_id=dataset, repo_type="dataset")
    candidates = [
        f
        for f in files
        if f.endswith(".parquet")
        and (f"/{split}-" in f or f.startswith(f"{split}-") or f"/{split}." in f or f"{split}/" in f)
        and (not subdir_hint or subdir_hint in f)
    ]
    if not candidates:
        raise FileNotFoundError(f"No parquet files found for {dataset} split={split} hint={subdir_hint!r}")
    rows: list[dict[str, Any]] = []
    for rel in sorted(candidates):
        local_pq = hf_hub_download(repo_id=dataset, filename=rel, repo_type="dataset")
        tbl = pq.read_table(local_pq)
        rows.extend(tbl.to_pylist())
    return rows


def _normalize_eval_row(raw: dict[str, Any], idx: int) -> dict[str, Any]:
    row = dict(raw)
    if "id" not in row:
        row["id"] = str(row.get("task_id") or f"eval_{idx:04d}")
    # Support rows that only store tests inside JSON `answer`.
    if not row.get("tests") and row.get("answer"):
        ans = row["answer"]
        if isinstance(ans, str):
            try:
                ans = json.loads(ans)
            except json.JSONDecodeError:
                ans = {}
        if isinstance(ans, dict):
            if ans.get("tests"):
                row["tests"] = ans["tests"]
            if not row.get("public_tests") and ans.get("public_tests"):
                row["public_tests"] = ans["public_tests"]
            if not row.get("hidden_tests") and ans.get("hidden_tests"):
                row["hidden_tests"] = ans["hidden_tests"]
    if not row.get("prompt"):
        row["prompt"] = format_task_a_user_prompt(row, prompt_idx=idx)
    return row


def load_step1c_eval_rows(
    dataset: str = DEFAULT_EVAL_DATASET,
    *,
    split: str = DEFAULT_EVAL_SPLIT,
    max_samples: int = 0,
) -> list[dict[str, Any]]:
    """Load Step 1c eval rows from local JSONL, local HF dir, or public HF Hub without requiring tokens."""
    p = Path(dataset)
    raw_rows: list[dict[str, Any]] = []
    if p.is_file():
        raw_rows = [
            json.loads(ln)
            for ln in p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
    elif p.is_dir():
        jsonl_candidate = p / f"{split}.jsonl"
        if jsonl_candidate.is_file():
            raw_rows = [
                json.loads(ln)
                for ln in jsonl_candidate.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
        else:
            from datasets import load_from_disk

            ds_obj = load_from_disk(str(p))
            split_ds = ds_obj[split] if hasattr(ds_obj, "keys") and split in ds_obj else ds_obj
            raw_rows = [dict(r) for r in split_ds]
    else:
        loaded = False
        try:
            from datasets import load_dataset

            ds = load_dataset(dataset, split=split)
            raw_rows = [dict(r) for r in ds]
            loaded = True
        except Exception:
            pass
        if not loaded:
            try:
                raw_rows = _load_hf_rows_via_parquet(dataset, split=split)
                loaded = True
            except Exception:
                pass
        if not loaded:
            raw_rows = _load_hf_rows_via_datasets_server(dataset, config="default", split=split, limit=max_samples)

    if max_samples > 0:
        raw_rows = raw_rows[:max_samples]
    return [_normalize_eval_row(r, i) for i, r in enumerate(raw_rows)]


def load_gsm8k_rows(count: int = 100, *, gsm8k_jsonl: str | None = None) -> list[dict[str, Any]]:
    """Load deterministic GSM8K test[:count] probe rows without requiring HF tokens."""
    if count <= 0:
        return []
    if gsm8k_jsonl and Path(gsm8k_jsonl).is_file():
        rows = [
            json.loads(ln)
            for ln in Path(gsm8k_jsonl).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        return rows[:count]

    raw_rows: list[dict[str, Any]] = []
    loaded = False
    try:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="test")
        raw_rows = [dict(ds[i]) for i in range(min(count, len(ds)))]
        loaded = True
    except Exception:
        pass
    if not loaded:
        try:
            raw_rows = _load_hf_rows_via_parquet("openai/gsm8k", split="test", subdir_hint="main/")[:count]
            loaded = True
        except Exception:
            pass
    if not loaded:
        raw_rows = _load_hf_rows_via_datasets_server("openai/gsm8k", config="main", split="test", limit=count)

    return [
        {
            "id": str(r.get("id") or f"gsm8k_probe_{i:03d}"),
            "question": str(r["question"]),
            "answer": str(r["answer"]),
        }
        for i, r in enumerate(raw_rows[:count])
    ]


def build_fresh_procedural_rows(
    count: int,
    *,
    seed: int = SEED_RANGE_STEP1C_FRESH[0],
    eval_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generate fresh unseen OOD procedural tasks strictly in SEED_RANGE_STEP1C_FRESH [500000, 1000000)."""
    if count <= 0:
        return []

    forbidden_params: set[tuple[str, str]] = set()
    for row in eval_rows or []:
        fam = str(row.get("family") or "")
        pk = str(row.get("params_key") or "")
        if fam and pk:
            raw_pk = pk.split(":", 1)[1] if ":" in pk else pk
            forbidden_params.add((fam, raw_pk))

    raw_tasks = generate_fresh_eval_tasks(count, seed=seed, forbidden_param_keys=forbidden_params)
    out: list[dict[str, Any]] = []
    for idx, t in enumerate(raw_tasks):
        pub, hid, ordered = split_public_hidden_tests(t["tests"], n_public=3)
        out.append(
            {
                "id": str(t["task_id"]),
                "split": "fresh",
                "origin": "procedural",
                "family": str(t["family"]),
                "ood_family": True,
                "language": "nasm",
                "title": str(t.get("title") or ""),
                "spec": str(t["spec"]),
                "io_contract": str(t.get("io_contract") or ""),
                "seed_idx": t.get("seed_idx"),
                "params_key": t.get("params_key"),
                "difficulty": "ood_fresh",
                "prompt": format_task_a_user_prompt(t, prompt_idx=idx),
                "tests": ordered,
                "public_tests": pub,
                "hidden_tests": hid,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Binary-block extraction & exact token efficiency measurement
# ---------------------------------------------------------------------------


def extract_raw_binary_block(content: str, reasoning: str, mode: str) -> str | None:
    """Return the exact emitted binary block text (for /tokenize tok/byte measurement)."""
    if mode == "byte_tokens":
        blocks = extract_byte_blocks(content or "")
        if not blocks:
            return None
        return f"{BYTES_START}{blocks[-1]}{BYTES_END}"

    for src in (content or "", reasoning or ""):
        if not src.strip():
            continue
        fenced = _FENCE_BLOCK_RE.findall(src)
        for blk in reversed(fenced):
            if extract_hex_elf_bytes(blk) is not None:
                return blk.strip()
        m = _ELF_MAGIC_HEX_RE.search(src)
        if m:
            tail = src[m.start() :]
            if "```" in tail:
                tail = tail.split("```", 1)[0]
            if extract_hex_elf_bytes(tail) is not None:
                return tail.strip()
    return None


def tokenize_count_vllm(base_url: str, model_name: str, text: str, *, timeout: float = 30.0) -> int | None:
    """Count exact tokens via vLLM's `/tokenize` endpoint (zero local tokenizer download)."""
    if not text:
        return 0
    url = base_url.rstrip("/") + "/tokenize"
    try:
        resp = _post_json_with_retries(
            url,
            {
                "model": model_name,
                "prompt": text,
                "add_special_tokens": False,
            },
            timeout=timeout,
            retries=1,
        )
        if isinstance(resp.get("count"), int):
            return int(resp["count"])
        toks = resp.get("tokens")
        if isinstance(toks, list):
            return len(toks)
    except Exception:
        return None
    return None


def _build_reference_elf_corpus(n: int = 32) -> list[bytes]:
    """Build deterministic realistic minimal ELF64 binaries (136B-432B) to measure tokenizer tok/byte."""
    # Realistic x86-64 syscall / loop instruction snippets.
    snippets = [
        bytes.fromhex("31c04889e6ba0001000031ff0f054885c07e204989c44531ed"),
        bytes.fromhex("420fb6042b6bc00505110000004288042b49ffc54d39e57ce9"),
        bytes.fromhex("4c89e24889debf01000000b8010000000f05ebc04881c400010000"),
        bytes.fromhex("31ffb83c0000000f054831d249f7f74889d080c23088140448ffcb"),
        bytes.fromhex("c0c003345a4801c883f87f7704b07feb023c207302b020"),
    ]
    out: list[bytes] = []
    for i in range(n):
        body = bytearray()
        reps = 1 + (i % 6)
        for r in range(reps):
            chunk = bytearray(snippets[(i + r) % len(snippets)])
            # Vary immediates deterministically so all byte ranges appear.
            for j in range(0, len(chunk), 5):
                chunk[j] = (chunk[j] ^ ((i * 37 + r * 13 + j * 7) & 0xFF)) & 0xFF
            body.extend(chunk)
        body.extend(bytes.fromhex("31ffb83c0000000f05"))
        out.append(wrap_code_as_elf64(bytes(body), vaddr=CANONICAL_VADDR, p_flags=PF_R | PF_X))
    return out


def measure_reference_token_efficiency(
    base_url: str,
    model_name: str,
    mode: str,
) -> dict[str, Any]:
    """Measure exact model tokenizer tok/byte on a deterministic 32-binary ELF64 corpus."""
    corpus = _build_reference_elf_corpus(32)
    hex_ratios: list[float] = []
    byte_ratios_incl_delim: list[float] = []
    byte_ratios_payload: list[float] = []

    for elf in corpus:
        n_bytes = len(elf)
        spaced_hex = " ".join(f"{b:02x}" for b in elf)
        tok_hex = tokenize_count_vllm(base_url, model_name, spaced_hex)
        if tok_hex is not None and n_bytes > 0:
            hex_ratios.append(tok_hex / n_bytes)

        if mode == "byte_tokens":
            wrapped = encode_bytes(elf, wrap=True)
            bare = encode_bytes(elf, wrap=False)
            tok_wrapped = tokenize_count_vllm(base_url, model_name, wrapped)
            tok_bare = tokenize_count_vllm(base_url, model_name, bare)
            if tok_wrapped is not None and n_bytes > 0:
                byte_ratios_incl_delim.append(tok_wrapped / n_bytes)
            if tok_bare is not None and n_bytes > 0:
                byte_ratios_payload.append(tok_bare / n_bytes)

    hex_mean = round(sum(hex_ratios) / len(hex_ratios), 4) if hex_ratios else None
    bt_delim_mean = (
        round(sum(byte_ratios_incl_delim) / len(byte_ratios_incl_delim), 4)
        if byte_ratios_incl_delim
        else None
    )
    bt_payload_mean = (
        round(sum(byte_ratios_payload) / len(byte_ratios_payload), 4)
        if byte_ratios_payload
        else None
    )
    native_tok_per_byte = bt_payload_mean if mode == "byte_tokens" else hex_mean
    compression_ratio = (
        round(hex_mean / bt_payload_mean, 3)
        if (hex_mean is not None and bt_payload_mean is not None and bt_payload_mean > 0)
        else 1.0
    )
    return {
        "corpus_size": len(corpus),
        "mode": mode,
        "spaced_hex_tok_per_byte": hex_mean,
        "byte_tokens_payload_tok_per_byte": bt_payload_mean,
        "byte_tokens_with_delimiters_tok_per_byte": bt_delim_mean,
        "native_format_tok_per_byte": native_tok_per_byte,
        "compression_vs_hex": compression_ratio,
    }


# ---------------------------------------------------------------------------
# Seeded vLLM completion & isolated local grading
# ---------------------------------------------------------------------------


def _chat_completion_seeded(
    base_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    timeout: float = 300.0,
    retries: int = 2,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
    }
    if temperature > 0.0:
        body["top_p"] = float(top_p)
    data = _post_json_with_retries(url, body, timeout=timeout, retries=retries)
    c0 = data["choices"][0]
    msg = c0["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
        "finish_reason": c0.get("finish_reason"),
        "usage": data.get("usage") or {},
    }


def _decode_generation(
    content: str,
    reasoning: str,
    mode: str,
    *,
    base_url: str | None = None,
    model_name: str = "",
) -> dict[str, Any]:
    if mode == "hex":
        elf_bytes = extract_hex_elf_bytes(content)
        fallback_in_reasoning = False
        if elf_bytes is None and reasoning:
            elf_bytes = extract_hex_elf_bytes(reasoning)
            fallback_in_reasoning = elf_bytes is not None
        valid_format = elf_bytes is not None
    else:
        dec = extract_byte_token_elf(content, reasoning)
        elf_bytes = dec["elf_bytes"]
        valid_format = bool(dec["valid_format"])
        fallback_in_reasoning = bool(dec["fallback_in_reasoning"])

    elf_len = len(elf_bytes) if elf_bytes is not None else 0
    raw_block = extract_raw_binary_block(content, reasoning, mode) if valid_format else None
    binary_block_tokens: int | None = None
    binary_block_tok_per_byte: float | None = None
    binary_payload_tok_per_byte: float | None = None

    if valid_format and elf_len > 0:
        if mode == "byte_tokens":
            # Exact payload token count is 1.0 token/byte by construction; verify with /tokenize if available.
            binary_payload_tok_per_byte = 1.0
            if base_url and raw_block:
                tok_cnt = tokenize_count_vllm(base_url, model_name, raw_block)
                if tok_cnt is not None:
                    binary_block_tokens = tok_cnt
                    binary_block_tok_per_byte = round(tok_cnt / elf_len, 4)
            if binary_block_tokens is None:
                binary_block_tokens = elf_len + 2
                binary_block_tok_per_byte = round(binary_block_tokens / elf_len, 4)
        else:
            if base_url and raw_block:
                tok_cnt = tokenize_count_vllm(base_url, model_name, raw_block)
                if tok_cnt is not None:
                    binary_block_tokens = tok_cnt
                    binary_block_tok_per_byte = round(tok_cnt / elf_len, 4)
                    binary_payload_tok_per_byte = binary_block_tok_per_byte

    copy_metrics, strict_cot_bytes = compute_inline_copy_fidelity(reasoning, elf_bytes)
    return {
        "elf_bytes": elf_bytes,
        "valid_format": valid_format,
        "fallback_in_reasoning": fallback_in_reasoning,
        "elf_size": elf_len,
        "binary_block_tokens": binary_block_tokens,
        "binary_block_tok_per_byte": binary_block_tok_per_byte,
        "binary_payload_tok_per_byte": binary_payload_tok_per_byte,
        "copy_fidelity": copy_metrics,
        "strict_cot_bytes": strict_cot_bytes,
    }


def generate_eval_completions_seeded(
    base_url: str,
    model_name: str,
    eval_rows: list[dict[str, Any]],
    *,
    mode: str,
    seed: int,
    temperature: float = 0.2,
    top_p: float = 0.95,
    max_tokens: int = 5120,
    max_workers: int = 16,
    timeout: float = 300.0,
) -> list[dict[str, Any]]:
    """Run one seeded pass of vLLM completions across eval rows."""

    def _run_one(idx: int, row: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if mode == "hex":
            prompt = format_base_hex_prompt(row.get("spec", ""), row.get("io_contract", ""))
        else:
            prompt = row["prompt"]

        resp = _chat_completion_seeded(
            base_url,
            model_name,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            timeout=timeout,
            retries=2,
        )
        content = resp["content"]
        reasoning = resp["reasoning"]
        usage = resp["usage"]
        comp_tokens = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)

        dec = _decode_generation(content, reasoning, mode, base_url=base_url, model_name=model_name)
        elf_len = dec["elf_size"]
        tok_per_byte = round(comp_tokens / elf_len, 4) if comp_tokens > 0 and elf_len > 0 else None

        return idx, {
            "id": row["id"],
            "seed": seed,
            "mode": mode,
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
            "valid_format": dec["valid_format"],
            "fallback_in_reasoning": dec["fallback_in_reasoning"],
            "elf_bytes": dec["elf_bytes"],
            "strict_cot_bytes": dec["strict_cot_bytes"],
            "elf_size": elf_len,
            "tokens_per_byte": tok_per_byte,
            "binary_block_tokens": dec["binary_block_tokens"],
            "binary_block_tok_per_byte": dec["binary_block_tok_per_byte"],
            "binary_payload_tok_per_byte": dec["binary_payload_tok_per_byte"],
            "copy_fidelity": dec["copy_fidelity"],
            "content": content,
            "content_head": content[:240],
            "reasoning_head": reasoning[:240],
            "prompt": prompt,
        }

    indexed: list[tuple[int, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, idx, row) for idx, row in enumerate(eval_rows)]
        for fut in as_completed(futs):
            indexed.append(fut.result())

    indexed.sort(key=lambda x: x[0])
    return [rec for _, rec in indexed]


def _grade_one_worker(
    item: tuple[str, bytes | None, list[dict[str, Any]], list[dict[str, Any]] | None, float],
) -> tuple[str, dict[str, Any]]:
    task_id, elf_bytes, tests, hidden_tests, timeout_sec = item
    return task_id, grade_step1c_candidate(elf_bytes, tests, hidden_tests, timeout_sec=timeout_sec)


def grade_candidates_local(
    candidates: list[dict[str, Any]],
    *,
    workers: int = 8,
    timeout_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """Grade candidate ELF64 binaries natively inside isolated child processes with rlimits."""
    if not candidates:
        return []
    jobs = [
        (c["id"], c.get("elf_bytes"), c["tests"], c.get("hidden_tests"), timeout_sec)
        for c in candidates
    ]
    if workers <= 1 or len(jobs) <= 2:
        return [{"id": tid, **res} for tid, res in (_grade_one_worker(j) for j in jobs)]

    mp_ctx = multiprocessing.get_context("spawn")
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        for task_id, res in pool.map(_grade_one_worker, jobs, chunksize=8):
            results.append({"id": task_id, **res})
    return results


def evaluate_gsm8k_seeded(
    base_url: str,
    model_name: str,
    gsm8k_rows: list[dict[str, Any]],
    *,
    seed: int = 42,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    max_workers: int = 16,
) -> dict[str, Any]:
    """Evaluate GSM8K probe via /v1/chat/completions (greedy by default for standard parity)."""
    if not gsm8k_rows:
        return {"total": 0, "correct": 0, "accuracy": None, "skipped": True}

    def _run_one(idx: int, row: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = (
            f"{row['question']}\n\n"
            "Solve step by step and give the final numeric answer after ####."
        )
        resp = _chat_completion_seeded(
            base_url,
            model_name,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            timeout=240.0,
            retries=2,
        )
        content = resp["content"]
        reasoning = resp["reasoning"]
        ok = score_gsm8k(content, row["answer"])
        ok_in_reasoning = False if ok else score_gsm8k(reasoning, row["answer"])
        return idx, {
            "id": row.get("id", f"gsm8k_{idx:03d}"),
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
    correct_incl = sum(1 for r in items if r["correct_if_including_reasoning"])
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "correct_including_reasoning": correct_incl,
        "accuracy_including_reasoning": round(correct_incl / total, 4) if total else 0.0,
        "samples": items[:5],
    }


# ---------------------------------------------------------------------------
# Optional 2-turn `objdump -d` disassembly-feedback inference bonus
# ---------------------------------------------------------------------------


def _signal_name(sig: int) -> str:
    try:
        return signal.Signals(sig).name
    except ValueError:
        return f"SIG{sig}"


def disassemble_elf_bytes(elf_bytes: bytes | None, *, max_lines: int = 72) -> str:
    """Disassemble an ELF64 executable's .text bytes with `objdump -D` (Intel syntax)."""
    if not elf_bytes:
        return "(no binary emitted)"
    if len(elf_bytes) <= MINIMAL_ELF64_HEADER_SIZE:
        return f"(binary too small to contain instructions: {len(elf_bytes)} bytes)"

    vaddr = CANONICAL_VADDR
    entry = CANONICAL_VADDR + MINIMAL_ELF64_HEADER_SIZE
    code_off = MINIMAL_ELF64_HEADER_SIZE
    try:
        parsed = parse_elf64(elf_bytes, strict=False)
        entry = int(parsed["ehdr"]["e_entry"])
        for ph in parsed.get("phdrs") or []:
            if ph["p_vaddr"] <= entry < ph["p_vaddr"] + ph["p_filesz"]:
                vaddr = int(ph["p_vaddr"])
                code_off = int(ph["p_offset"] + (entry - vaddr))
                break
    except Exception:
        pass

    code_slice = elf_bytes[code_off:] if 0 <= code_off < len(elf_bytes) else elf_bytes[MINIMAL_ELF64_HEADER_SIZE:]
    if not code_slice:
        return "(empty code region)"

    objdump = shutil.which("objdump")
    if not objdump:
        hex_preview = " ".join(f"{b:02x}" for b in code_slice[:96])
        return f"(objdump unavailable; raw code bytes at {hex(entry)}: {hex_preview})"

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_path = Path(tmpdir) / "code.bin"
        raw_path.write_bytes(code_slice)
        try:
            proc = subprocess.run(
                [
                    objdump,
                    "-D",
                    "-b",
                    "binary",
                    "-m",
                    "i386:x86-64",
                    "-M",
                    "intel",
                    f"--adjust-vma={hex(entry)}",
                    str(raw_path),
                ],
                capture_output=True,
                text=True,
                timeout=10.0,
            )
        except Exception as exc:
            return f"(objdump failed: {exc})"

    lines: list[str] = []
    for ln in proc.stdout.splitlines():
        if re.match(r"^\s*[0-9a-fA-F]+:\s+", ln):
            lines.append(ln.strip())
    if not lines:
        return "(no instructions disassembled)"
    if len(lines) > max_lines:
        omitted = len(lines) - max_lines
        lines = lines[:max_lines] + [f"... ({omitted} more lines omitted)"]
    return "\n".join(lines)


def inspect_public_execution_with_disasm(
    elf_bytes: bytes | None,
    public_tests: list[dict[str, Any]],
    *,
    timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """Run candidate ELF on public sample tests ONLY and attach ELF summary + objdump disassembly."""
    total = len(public_tests)
    if elf_bytes is None:
        return {
            "valid_format": False,
            "valid_elf64": False,
            "exec_clean": False,
            "passed": 0,
            "total": total,
            "pass_all": False,
            "file_size": 0,
            "first_failure": "missing or invalid byte sequence",
            "cases": [],
            "disasm": "",
            "elf_summary": "",
        }

    file_size = len(elf_bytes)
    try:
        parsed = parse_elf64(elf_bytes, strict=True)
    except ValueError as exc:
        return {
            "valid_format": True,
            "valid_elf64": False,
            "exec_clean": False,
            "passed": 0,
            "total": total,
            "pass_all": False,
            "file_size": file_size,
            "first_failure": f"invalid ELF64: {exc}",
            "cases": [],
            "disasm": disassemble_elf_bytes(elf_bytes),
            "elf_summary": "",
        }

    decoded_tests = [decode_test_case(t) for t in public_tests]
    passed = 0
    fatal_errors = 0
    consecutive_fatals = 0
    first_failure = ""
    cases: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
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
                msg = f"test[{idx}] timed out"
                first_failure = first_failure or msg
                cases.append(
                    {
                        "idx": idx,
                        "ok": False,
                        "stdin": repr(stdin_b[:48]),
                        "signal": "TIMEOUT",
                        "got_rc": None,
                        "expected_rc": exp_rc,
                        "expected_stdout": repr(exp_stdout[:48]),
                    }
                )
                if consecutive_fatals >= 2:
                    break
                continue
            except OSError as exc:
                fatal_errors += 1
                consecutive_fatals += 1
                msg = f"test[{idx}] exec error: {exc}"
                first_failure = first_failure or msg
                cases.append(
                    {
                        "idx": idx,
                        "ok": False,
                        "stdin": repr(stdin_b[:48]),
                        "signal": "OSError",
                        "got_rc": None,
                        "expected_rc": exp_rc,
                        "expected_stdout": repr(exp_stdout[:48]),
                    }
                )
                if consecutive_fatals >= 2:
                    break
                continue

            if proc.returncode < 0:
                fatal_errors += 1
                consecutive_fatals += 1
                sig = -proc.returncode
                sig_str = f"{_signal_name(sig)} ({sig})"
                msg = f"test[{idx}] killed by {sig_str}"
                first_failure = first_failure or msg
                cases.append(
                    {
                        "idx": idx,
                        "ok": False,
                        "stdin": repr(stdin_b[:48]),
                        "signal": sig_str,
                        "got_rc": proc.returncode,
                        "expected_rc": exp_rc,
                        "expected_stdout": repr(exp_stdout[:48]),
                    }
                )
                if consecutive_fatals >= 2:
                    break
                continue

            consecutive_fatals = 0
            ok = proc.returncode == exp_rc and proc.stdout == exp_stdout
            if ok:
                passed += 1
            elif not first_failure:
                first_failure = (
                    f"test[{idx}] mismatch: got rc={proc.returncode} stdout={proc.stdout[:48]!r}, "
                    f"expected rc={exp_rc} stdout={exp_stdout[:48]!r}"
                )
            cases.append(
                {
                    "idx": idx,
                    "ok": ok,
                    "stdin": repr(stdin_b[:48]),
                    "signal": None,
                    "got_rc": proc.returncode,
                    "expected_rc": exp_rc,
                    "got_stdout": repr(proc.stdout[:48]),
                    "expected_stdout": repr(exp_stdout[:48]),
                }
            )

    exec_clean = fatal_errors == 0
    pass_all = exec_clean and total > 0 and passed == total
    return {
        "valid_format": True,
        "valid_elf64": True,
        "exec_clean": exec_clean,
        "passed": passed,
        "total": total,
        "pass_all": pass_all,
        "file_size": file_size,
        "e_entry": hex(parsed["ehdr"]["e_entry"]),
        "first_failure": first_failure,
        "cases": [c for c in cases if not c.get("ok")][:3],
        "disasm": "" if pass_all else disassemble_elf_bytes(elf_bytes),
        "elf_summary": "" if pass_all else format_elf64_summary(parsed),
    }


def format_disasm_feedback(pub_info: dict[str, Any], *, mode: str = "byte_tokens") -> str:
    """Format Turn 2 feedback containing public test failures + `objdump -d` disassembly."""
    out_instr = (
        "emit the complete revised ELF64 executable inside <bytes_start>...<bytes_end>."
        if mode == "byte_tokens"
        else "output ONLY the complete revised ELF64 executable inside a ```hex ... ``` code block."
    )
    if not pub_info.get("valid_format"):
        return (
            "Your previous response did not contain a valid ELF64 binary block. "
            f"Please {out_instr}"
        )

    summary = {
        "loaded": bool(pub_info.get("valid_elf64")),
        "elf_bytes": int(pub_info.get("file_size", 0)),
        "e_entry": pub_info.get("e_entry"),
        "exec_clean": bool(pub_info.get("exec_clean")),
        "public_passed": int(pub_info.get("passed", 0)),
        "public_total": int(pub_info.get("total", 0)),
        "first_failure": pub_info.get("first_failure", ""),
        "failed_cases": pub_info.get("cases") or [],
    }
    disasm = (pub_info.get("disasm") or "").strip()
    disasm_block = f"\n\nDisassembly of your previous binary (`objdump -d -M intel`):\n```asm\n{disasm}\n```" if disasm else ""
    return (
        "Public sample test execution result:\n"
        f"{json.dumps(summary, ensure_ascii=False)}"
        f"{disasm_block}\n\n"
        "Inspect the exact disassembled instructions, branch/RIP offsets, ELF header fields, "
        "and syscall/register behavior to fix the bug, then "
        f"{out_instr}"
    )


def _inspect_public_worker(
    item: tuple[str, bytes | None, list[dict[str, Any]], float],
) -> tuple[str, dict[str, Any]]:
    tid, elf_bytes, pub_tests, timeout_sec = item
    return tid, inspect_public_execution_with_disasm(elf_bytes, pub_tests, timeout_sec=timeout_sec)


def inspect_public_batch_local(
    candidates: list[dict[str, Any]],
    *,
    workers: int = 8,
    timeout_sec: float = 2.0,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    jobs = [(c["id"], c.get("elf_bytes"), c["public_tests"], timeout_sec) for c in candidates]
    if workers <= 1 or len(jobs) <= 2:
        return [{"id": tid, **res} for tid, res in (_inspect_public_worker(j) for j in jobs)]
    mp_ctx = multiprocessing.get_context("spawn")
    out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        for tid, res in pool.map(_inspect_public_worker, jobs, chunksize=8):
            out.append({"id": tid, **res})
    return out


def run_two_turn_disasm_eval(
    base_url: str,
    model_name: str,
    eval_rows: list[dict[str, Any]],
    turn1_gens: list[dict[str, Any]],
    turn1_grade_by_id: dict[str, dict[str, Any]],
    *,
    mode: str,
    seed: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    max_workers: int,
    grader_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    public_inspector_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Run zero-training Turn 2 revision with `objdump -d` + public-test feedback on failed Turn 1 items."""
    row_by_id = {r["id"]: r for r in eval_rows}
    pub_candidates = [
        {
            "id": g["id"],
            "elf_bytes": g["elf_bytes"],
            "public_tests": row_by_id[g["id"]].get("public_tests") or row_by_id[g["id"]]["tests"][:3],
        }
        for g in turn1_gens
    ]
    pub_results = public_inspector_fn(pub_candidates)
    pub_by_id = {r["id"]: r for r in pub_results}

    retry_gens = [g for g in turn1_gens if not pub_by_id[g["id"]].get("pass_all")]

    def _run_turn2_one(g: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        tid = g["id"]
        pub_info = pub_by_id[tid]
        feedback = format_disasm_feedback(pub_info, mode=mode)
        # Keep prior assistant message compact (only visible binary block, no Turn 1 CoT) so Turn 2 fits cleanly.
        prev_assistant = (g.get("content") or "").strip() or "(no valid binary output)"
        if len(prev_assistant) > 2048:
            prev_assistant = prev_assistant[:2048] + "...(truncated)"
        messages = [
            {"role": "user", "content": g["prompt"]},
            {"role": "assistant", "content": prev_assistant},
            {"role": "user", "content": feedback},
        ]
        turn2_max_tokens = min(max_tokens, 4096)
        resp = _chat_completion_seeded(
            base_url,
            model_name,
            messages,
            max_tokens=turn2_max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed + 1000,
            timeout=300.0,
            retries=2,
        )
        content = resp["content"]
        reasoning = resp["reasoning"]
        usage = resp["usage"]
        comp_tokens = int(usage.get("completion_tokens") or 0)
        dec = _decode_generation(content, reasoning, mode, base_url=base_url, model_name=model_name)
        elf_len = dec["elf_size"]
        return tid, {
            **g,
            "turn": 2,
            "finish_reason": resp["finish_reason"],
            "truncated": resp["finish_reason"] == "length",
            "completion_tokens": g["completion_tokens"] + comp_tokens,
            "turn2_completion_tokens": comp_tokens,
            "cot_present": bool(reasoning.strip()),
            "cot_chars": len(reasoning),
            "content_chars": len(content),
            "valid_format": dec["valid_format"],
            "fallback_in_reasoning": dec["fallback_in_reasoning"],
            "elf_bytes": dec["elf_bytes"],
            "strict_cot_bytes": dec["strict_cot_bytes"],
            "elf_size": elf_len,
            "tokens_per_byte": round(comp_tokens / elf_len, 4) if comp_tokens > 0 and elf_len > 0 else None,
            "binary_block_tokens": dec["binary_block_tokens"],
            "binary_block_tok_per_byte": dec["binary_block_tok_per_byte"],
            "binary_payload_tok_per_byte": dec["binary_payload_tok_per_byte"],
            "copy_fidelity": dec["copy_fidelity"],
            "content": content,
            "content_head": content[:240],
            "reasoning_head": reasoning[:240],
        }

    turn2_by_id: dict[str, dict[str, Any]] = {}
    if retry_gens:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_turn2_one, g) for g in retry_gens]
            for fut in as_completed(futs):
                tid, rec = fut.result()
                turn2_by_id[tid] = rec

    final_gens: list[dict[str, Any]] = []
    for g in turn1_gens:
        final_gens.append(turn2_by_id.get(g["id"], g))

    turn2_grade_candidates = [
        {
            "id": tid,
            "elf_bytes": rec["elf_bytes"],
            "tests": row_by_id[tid]["tests"],
            "hidden_tests": row_by_id[tid].get("hidden_tests"),
        }
        for tid, rec in turn2_by_id.items()
    ]
    turn2_grades = grader_fn(turn2_grade_candidates) if turn2_grade_candidates else []
    final_grade_by_id = dict(turn1_grade_by_id)
    for gr in turn2_grades:
        final_grade_by_id[gr["id"]] = gr

    t1_metrics = _enrich_slice_token_metrics(aggregate_stage2c_metrics(turn1_gens, turn1_grade_by_id), turn1_gens)
    t2_metrics = _enrich_slice_token_metrics(aggregate_stage2c_metrics(final_gens, final_grade_by_id), final_gens)

    recovered_ids = [
        g["id"]
        for g in turn1_gens
        if (not turn1_grade_by_id[g["id"]]["pass_all"]) and final_grade_by_id[g["id"]]["pass_all"]
    ]
    regressed_ids = [
        g["id"]
        for g in turn1_gens
        if turn1_grade_by_id[g["id"]]["pass_all"] and (not final_grade_by_id[g["id"]]["pass_all"])
    ]
    exec_recovered = sum(
        1
        for g in turn1_gens
        if (not turn1_grade_by_id[g["id"]]["exec_clean"]) and final_grade_by_id[g["id"]]["exec_clean"]
    )
    n = len(turn1_gens)
    return {
        "seed": seed,
        "count": n,
        "retried_count": len(retry_gens),
        "early_exit_count": n - len(retry_gens),
        "recovered_pass_count": len(recovered_ids),
        "recovered_pass_rate": round(len(recovered_ids) / n, 4) if n else 0.0,
        "recovered_ids": recovered_ids,
        "regressed_pass_count": len(regressed_ids),
        "recovered_exec_clean_count": exec_recovered,
        "turn1": t1_metrics,
        "turn2": t2_metrics,
    }


# ---------------------------------------------------------------------------
# Metric enrichment & multi-seed aggregation
# ---------------------------------------------------------------------------


def _enrich_slice_token_metrics(metrics: dict[str, Any], gen_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Attach emitted binary-block token efficiency metrics to aggregate_stage2c_metrics output."""
    blk_vals = [
        float(g["binary_block_tok_per_byte"])
        for g in gen_records
        if g.get("valid_format") and g.get("binary_block_tok_per_byte") is not None
    ]
    pay_vals = [
        float(g["binary_payload_tok_per_byte"])
        for g in gen_records
        if g.get("valid_format") and g.get("binary_payload_tok_per_byte") is not None
    ]
    ov = metrics.setdefault("overall", {})
    ov["emitted_binary_block_tok_per_byte"] = round(sum(blk_vals) / len(blk_vals), 4) if blk_vals else None
    ov["emitted_binary_payload_tok_per_byte"] = round(sum(pay_vals) / len(pay_vals), 4) if pay_vals else None
    ov["emitted_binary_tok_count"] = len(blk_vals)
    return metrics


def _mean_std(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"mean": None, "std": None, "min": None, "max": None, "values": []}
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "values": [round(v, 4) for v in vals],
    }


def aggregate_multiseed_reports(
    seed_reports: list[dict[str, Any]],
    per_seed_pass_by_id: dict[int, dict[str, bool]],
    row_meta_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-seed metrics into mean ± std and Pass@K (union across all seeds)."""
    if not seed_reports:
        return {}

    def _collect(getter: Callable[[dict[str, Any]], float | None]) -> dict[str, Any]:
        vals: list[float] = []
        for rep in seed_reports:
            v = getter(rep)
            if v is not None:
                vals.append(float(v))
        return _mean_std(vals)

    summary = {
        "num_seeds": len(seed_reports),
        "seeds": [int(r["seed"]) for r in seed_reports],
        "count": int(seed_reports[0]["metrics"]["overall"].get("count", 0)),
        "pass_at_1": _collect(lambda r: r["metrics"]["overall"].get("pass_at_1")),
        "procedural_pass_at_1": _collect(
            lambda r: r["metrics"].get("by_origin", {}).get("procedural", {}).get("pass_at_1")
        ),
        "procedural_id_pass_at_1": _collect(
            lambda r: r["metrics"].get("by_origin_ood", {}).get("procedural_id", {}).get("pass_at_1")
        ),
        "procedural_ood_pass_at_1": _collect(
            lambda r: r["metrics"].get("by_origin_ood", {}).get("procedural_ood", {}).get("pass_at_1")
        ),
        "id_pass_at_1": _collect(
            lambda r: r["metrics"].get("by_ood", {}).get("id", {}).get("pass_at_1")
        ),
        "ood_pass_at_1": _collect(
            lambda r: r["metrics"].get("by_ood", {}).get("ood", {}).get("pass_at_1")
        ),
        "valid_format_rate": _collect(lambda r: r["metrics"]["overall"].get("valid_format_rate")),
        "valid_elf64_rate": _collect(lambda r: r["metrics"]["overall"].get("valid_elf64_rate")),
        "exec_clean_rate": _collect(lambda r: r["metrics"]["overall"].get("exec_clean_rate")),
        "hidden_exec_clean_rate": _collect(lambda r: r["metrics"]["overall"].get("hidden_exec_clean_rate")),
        "mean_pass_frac": _collect(lambda r: r["metrics"]["overall"].get("mean_pass_frac")),
        "mean_rl_reward": _collect(lambda r: r["metrics"]["overall"].get("mean_rl_reward")),
        "truncation_rate": _collect(lambda r: r["metrics"]["overall"].get("truncation_rate")),
        "cot_present_rate": _collect(lambda r: r["metrics"]["overall"].get("cot_present_rate")),
        "cot_strict_parse_rate": _collect(lambda r: r["metrics"]["overall"].get("cot_strict_parse_rate")),
        "cot_strict_exact_copy_given_both_valid": _collect(
            lambda r: r["metrics"]["overall"].get("cot_strict_exact_copy_given_both_valid")
        ),
        "cot_strict_mean_byte_acc": _collect(lambda r: r["metrics"]["overall"].get("cot_strict_mean_byte_acc")),
        "emitted_binary_block_tok_per_byte": _collect(
            lambda r: r["metrics"]["overall"].get("emitted_binary_block_tok_per_byte")
        ),
        "emitted_binary_payload_tok_per_byte": _collect(
            lambda r: r["metrics"]["overall"].get("emitted_binary_payload_tok_per_byte")
        ),
        "mean_completion_tokens": _collect(lambda r: r["metrics"]["overall"].get("mean_completion_tokens")),
        "mean_elf_bytes": _collect(lambda r: r["metrics"]["overall"].get("mean_elf_bytes")),
    }

    # Pass@K (solved in at least 1 of the K seeds) overall and by slice.
    all_ids = list(row_meta_by_id.keys())
    k = len(seed_reports)
    union_solved = {
        tid
        for tid in all_ids
        if any(per_seed_pass_by_id[s].get(tid, False) for s in per_seed_pass_by_id)
    }

    def _slice_pass_at_k(ids: list[str]) -> dict[str, Any]:
        n = len(ids)
        c = sum(1 for tid in ids if tid in union_solved)
        return {"count": n, "solved": c, f"pass_at_{k}": round(c / n, 4) if n else 0.0}

    by_origin_ids: dict[str, list[str]] = defaultdict(list)
    by_origin_ood_ids: dict[str, list[str]] = defaultdict(list)
    for tid, meta in row_meta_by_id.items():
        orig = str(meta.get("origin") or "unknown")
        ood = "ood" if meta.get("ood_family") else "id"
        by_origin_ids[orig].append(tid)
        by_origin_ood_ids[f"{orig}_{ood}"].append(tid)

    pass_at_k_block = {
        "k": k,
        "overall": _slice_pass_at_k(all_ids),
        "by_origin": {key: _slice_pass_at_k(ids) for key, ids in sorted(by_origin_ids.items())},
        "by_origin_ood": {key: _slice_pass_at_k(ids) for key, ids in sorted(by_origin_ood_ids.items())},
    }
    summary["pass_at_k"] = pass_at_k_block
    if k > 1:
        summary[f"pass_at_{k}"] = pass_at_k_block
    return summary


# ---------------------------------------------------------------------------
# Managed vLLM server lifecycle
# ---------------------------------------------------------------------------


def _wait_port_free(host: str, port: int, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) != 0:
                return
        time.sleep(0.5)


def run_with_managed_vllm(
    model: str,
    fn: Callable[[str, str], Any],
    *,
    served_model_name: str,
    revision: str | None = None,
    chat_template: str | None = None,
    port: int = 8000,
    max_model_len: int = 8192,
    max_num_seqs: int = 32,
    moe_backend: str = "triton",
    log_path: Path | None = None,
) -> Any:
    """Launch local `vllm serve`, wait for `/health`, invoke `fn(base_url, served_model_name)`, and shut down."""
    cmd = [
        "vllm",
        "serve",
        model,
        "--served-model-name",
        served_model_name,
        "--moe-backend",
        moe_backend,
        "--reasoning-parser",
        "gemma4",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if revision:
        cmd.extend(["--revision", revision])
    if chat_template:
        cmd.extend(["--chat-template", chat_template])

    log_file_path = log_path or Path(tempfile.gettempdir()) / f"vllm_eval_official_{port}.log"
    log_file_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[eval_official] Launching vLLM: {' '.join(cmd)}", flush=True)
    log_file = log_file_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

    try:
        deadline = time.time() + 1500
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        healthy = True
                        break
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(2.0)

        if not healthy:
            log_file.flush()
            tail = log_file_path.read_text(encoding="utf-8", errors="replace")[-6000:]
            raise RuntimeError(f"vLLM failed to start for {model} (rc={proc.poll()}). Log tail:\n{tail}")

        print(f"[eval_official] vLLM healthy on 127.0.0.1:{port} for {model}", flush=True)
        return fn(f"http://127.0.0.1:{port}", served_model_name)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        log_file.close()
        _wait_port_free("127.0.0.1", port, timeout=30.0)


def _discover_served_model_name(base_url: str, fallback: str) -> str:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=10.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data") or []
        if models and models[0].get("id"):
            return str(models[0]["id"])
    except Exception:
        pass
    return fallback


# ---------------------------------------------------------------------------
# End-to-end orchestrator (reused by both CLI and Modal runner)
# ---------------------------------------------------------------------------


def evaluate_model_on_server(
    base_url: str,
    served_model_name: str,
    *,
    model_id: str,
    mode: str,
    eval_rows: list[dict[str, Any]],
    seeds: list[int],
    temperature: float = 0.2,
    top_p: float = 0.95,
    max_tokens: int = 5120,
    max_workers: int = 16,
    grade_workers: int = 8,
    gsm8k_rows: list[dict[str, Any]] | None = None,
    fresh_rows: list[dict[str, Any]] | None = None,
    disasm_turns: int = 1,
    preds_dir: Path | None = None,
    grader_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    public_inspector_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run complete multi-seed evaluation, token efficiency, GSM8K, fresh items, and optional 2-turn bonus."""
    t0 = time.time()
    grade_batch = grader_fn or (lambda cands: grade_candidates_local(cands, workers=grade_workers))
    inspect_pub = public_inspector_fn or (lambda cands: inspect_public_batch_local(cands, workers=grade_workers))

    tests_by_id = {r["id"]: r["tests"] for r in eval_rows}
    hidden_by_id = {r["id"]: r.get("hidden_tests") for r in eval_rows}
    meta_by_id = {
        r["id"]: {"origin": r.get("origin"), "ood_family": bool(r.get("ood_family", False))}
        for r in eval_rows
    }

    # 1. Measure exact tokenizer binary-block efficiency on deterministic 32-ELF corpus.
    token_efficiency = measure_reference_token_efficiency(base_url, served_model_name, mode)

    # 2. Multi-seed held-out Step 1c eval (260 tasks).
    seed_reports: list[dict[str, Any]] = []
    per_seed_pass_by_id: dict[int, dict[str, bool]] = {}
    first_seed_gens: list[dict[str, Any]] | None = None
    first_seed_grades: dict[str, dict[str, Any]] | None = None

    if preds_dir is not None:
        preds_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        t_seed = time.time()
        gens = generate_eval_completions_seeded(
            base_url,
            served_model_name,
            eval_rows,
            mode=mode,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            max_workers=max_workers,
        )
        grades = grade_batch(
            [
                {
                    "id": g["id"],
                    "elf_bytes": g["elf_bytes"],
                    "tests": tests_by_id[g["id"]],
                    "hidden_tests": hidden_by_id[g["id"]],
                }
                for g in gens
            ]
        )
        grade_by_id = {r["id"]: r for r in grades}

        # Diagnostic: grade strictly-reconstructed inline-byte CoT binaries when present.
        cot_cands = [
            {
                "id": g["id"],
                "elf_bytes": g["strict_cot_bytes"],
                "tests": tests_by_id[g["id"]],
                "hidden_tests": hidden_by_id[g["id"]],
            }
            for g in gens
            if g.get("strict_cot_bytes") is not None
        ]
        cot_grade_by_id: dict[str, dict[str, Any]] = {}
        if cot_cands:
            cot_grades = grade_batch(cot_cands)
            cot_grade_by_id = {r["id"]: r for r in cot_grades}

        metrics = _enrich_slice_token_metrics(
            aggregate_stage2c_metrics(gens, grade_by_id, cot_grade_by_id),
            gens,
        )
        elapsed_seed = round(time.time() - t_seed, 1)
        seed_reports.append({"seed": seed, "elapsed_sec": elapsed_seed, "metrics": metrics})
        per_seed_pass_by_id[seed] = {g["id"]: bool(grade_by_id[g["id"]]["pass_all"]) for g in gens}

        if first_seed_gens is None:
            first_seed_gens = gens
            first_seed_grades = grade_by_id

        if preds_dir is not None:
            pred_lines = []
            for g in gens:
                row_out = {
                    k: v
                    for k, v in g.items()
                    if k not in ("elf_bytes", "strict_cot_bytes", "content", "prompt")
                }
                row_out["grade"] = grade_by_id[g["id"]]
                if g["id"] in cot_grade_by_id:
                    row_out["cot_grade"] = cot_grade_by_id[g["id"]]
                pred_lines.append(json.dumps(row_out, ensure_ascii=False))
            (preds_dir / f"seed_{seed}.jsonl").write_text("\n".join(pred_lines) + "\n", encoding="utf-8")

        ov = metrics["overall"]
        by_oo = metrics["by_origin_ood"]
        print(
            f"[eval_official] {model_id} seed={seed}: "
            f"Pass@1={ov['pass_at_1']:.4f} ({ov['pass_count']}/{ov['count']}) | "
            f"proc_id={by_oo.get('procedural_id', {}).get('pass_at_1')} "
            f"proc_ood={by_oo.get('procedural_ood', {}).get('pass_at_1')} | "
            f"elf64={ov['valid_elf64_rate']:.4f} exec={ov['exec_clean_rate']:.4f} "
            f"pf={ov['mean_pass_frac']:.4f} obj={ov['mean_rl_reward']:.4f} "
            f"blk_tok/B={ov.get('emitted_binary_block_tok_per_byte')} "
            f"copy={ov.get('cot_strict_exact_copy_given_both_valid')} ({elapsed_seed}s)",
            flush=True,
        )

    multiseed_summary = aggregate_multiseed_reports(seed_reports, per_seed_pass_by_id, meta_by_id)

    # 3. Optional 2-turn `objdump -d` disassembly-feedback inference bonus on seed[0].
    disasm_bonus: dict[str, Any] | None = None
    if disasm_turns >= 2 and first_seed_gens is not None and first_seed_grades is not None:
        t_dis = time.time()
        disasm_bonus = run_two_turn_disasm_eval(
            base_url,
            served_model_name,
            eval_rows,
            first_seed_gens,
            first_seed_grades,
            mode=mode,
            seed=seeds[0],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            max_workers=max_workers,
            grader_fn=grade_batch,
            public_inspector_fn=inspect_pub,
        )
        disasm_bonus["elapsed_sec"] = round(time.time() - t_dis, 1)
        t1_ov = disasm_bonus["turn1"]["overall"]
        t2_ov = disasm_bonus["turn2"]["overall"]
        print(
            f"[eval_official] {model_id} 2-turn objdump bonus (seed={seeds[0]}): "
            f"T1 Pass@1={t1_ov['pass_at_1']:.4f} -> T2 Pass@1={t2_ov['pass_at_1']:.4f} "
            f"(+{disasm_bonus['recovered_pass_count']} recovered, "
            f"exec {t1_ov['exec_clean_rate']:.4f} -> {t2_ov['exec_clean_rate']:.4f}, "
            f"obj {t1_ov['mean_rl_reward']:.4f} -> {t2_ov['mean_rl_reward']:.4f}) "
            f"({disasm_bonus['elapsed_sec']}s)",
            flush=True,
        )

    # 4. Optional fresh unseen procedural items (SEED_RANGE_STEP1C_FRESH).
    fresh_summary: dict[str, Any] | None = None
    if fresh_rows:
        fresh_tests = {r["id"]: r["tests"] for r in fresh_rows}
        fresh_hidden = {r["id"]: r.get("hidden_tests") for r in fresh_rows}
        fresh_meta = {
            r["id"]: {"origin": r.get("origin"), "ood_family": True}
            for r in fresh_rows
        }
        fresh_seed_reports: list[dict[str, Any]] = []
        fresh_pass_by_id: dict[int, dict[str, bool]] = {}
        for seed in seeds:
            t_fr = time.time()
            fgens = generate_eval_completions_seeded(
                base_url,
                served_model_name,
                fresh_rows,
                mode=mode,
                seed=seed,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                max_workers=max_workers,
            )
            fgrades = grade_batch(
                [
                    {
                        "id": g["id"],
                        "elf_bytes": g["elf_bytes"],
                        "tests": fresh_tests[g["id"]],
                        "hidden_tests": fresh_hidden[g["id"]],
                    }
                    for g in fgens
                ]
            )
            fgrade_by_id = {r["id"]: r for r in fgrades}
            fmetrics = _enrich_slice_token_metrics(aggregate_stage2c_metrics(fgens, fgrade_by_id), fgens)
            fresh_seed_reports.append(
                {"seed": seed, "elapsed_sec": round(time.time() - t_fr, 1), "metrics": fmetrics}
            )
            fresh_pass_by_id[seed] = {g["id"]: bool(fgrade_by_id[g["id"]]["pass_all"]) for g in fgens}
        fresh_summary = {
            "count": len(fresh_rows),
            "seed_range": list(SEED_RANGE_STEP1C_FRESH),
            "summary": aggregate_multiseed_reports(fresh_seed_reports, fresh_pass_by_id, fresh_meta),
            "per_seed": fresh_seed_reports,
        }
        fov = fresh_summary["summary"]
        print(
            f"[eval_official] {model_id} fresh unseen OOD ({len(fresh_rows)} tasks, {len(seeds)} seeds): "
            f"Pass@1={fov['pass_at_1']['mean']}±{fov['pass_at_1']['std']} "
            f"elf64={fov['valid_elf64_rate']['mean']} exec={fov['exec_clean_rate']['mean']} "
            f"obj={fov['mean_rl_reward']['mean']}",
            flush=True,
        )

    # 5. GSM8K retention probe (greedy, matching Step 0 init baseline protocol).
    gsm8k_result = evaluate_gsm8k_seeded(
        base_url,
        served_model_name,
        gsm8k_rows or [],
        seed=seeds[0],
        temperature=0.0,
        max_tokens=2048,
        max_workers=max_workers,
    )
    if not gsm8k_result.get("skipped"):
        print(
            f"[eval_official] {model_id} GSM8K ({gsm8k_result['total']} items): "
            f"accuracy={gsm8k_result['accuracy']:.4f} ({gsm8k_result['correct']}/{gsm8k_result['total']})",
            flush=True,
        )

    return {
        "model": model_id,
        "mode": mode,
        "sampling": {
            "seeds": seeds,
            "temperature": temperature,
            "top_p": top_p if temperature > 0.0 else None,
            "max_tokens": max_tokens,
        },
        "eval_count": len(eval_rows),
        "token_efficiency": token_efficiency,
        "summary": multiseed_summary,
        "per_seed": seed_reports,
        "gsm8k": gsm8k_result,
        "fresh_unseen": fresh_summary,
        "disasm_2turn_bonus": disasm_bonus,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }


def _parse_seeds(raw: str) -> list[int]:
    seeds = [int(s.strip()) for s in raw.split(",") if s.strip()]
    if not seeds:
        raise ValueError(f"Expected at least one integer seed, got {raw!r}")
    return seeds


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Official reproducible multi-seed evaluator for Halo Binary Writing (Task A ELF64)."
    )
    parser.add_argument("--model", required=True, help="HF Hub model ID or local checkpoint directory.")
    parser.add_argument("--revision", default=None, help="Optional HF revision/tag (default: main).")
    parser.add_argument(
        "--mode",
        default="auto",
        choices=("auto", "hex", "byte_tokens"),
        help="Prompt/decoder mode (auto selects hex for base Gemma 4 and byte_tokens for byte258 checkpoints).",
    )
    parser.add_argument("--dataset", default=DEFAULT_EVAL_DATASET, help="HF dataset repo, local dir, or JSONL path.")
    parser.add_argument("--split", default=DEFAULT_EVAL_SPLIT, help="Dataset split name (default: eval).")
    parser.add_argument("--seeds", default=DEFAULT_SEEDS, help="Comma-separated evaluation seeds (default: 42,43,44).")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (default: 0.2; 0.0=greedy).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling (used when temperature > 0).")
    parser.add_argument("--max-tokens", type=int, default=5120, help="Max completion tokens per task (default: 5120).")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap on eval tasks (0 = all 260).")
    parser.add_argument("--max-workers", type=int, default=16, help="Concurrent vLLM HTTP requests.")
    parser.add_argument("--grade-workers", type=int, default=8, help="Local x86-64 ELF grading worker processes.")
    parser.add_argument("--gsm8k-count", type=int, default=100, help="GSM8K test items for retention probe (0=skip).")
    parser.add_argument("--gsm8k-jsonl", default=None, help="Optional local GSM8K JSONL path.")
    parser.add_argument("--fresh-count", type=int, default=0, help="Optional fresh unseen OOD procedural items to score.")
    parser.add_argument(
        "--fresh-seed",
        type=int,
        default=SEED_RANGE_STEP1C_FRESH[0],
        help="Start seed in SEED_RANGE_STEP1C_FRESH [500000, 1000000).",
    )
    parser.add_argument(
        "--disasm-turns",
        type=int,
        default=1,
        help="Set to 2 to run zero-training Turn 2 objdump -d disassembly-feedback bonus on seed[0].",
    )
    parser.add_argument("--base-url", default=None, help="Existing vLLM server base URL (if omitted, launches vLLM).")
    parser.add_argument("--served-model-name", default=None, help="Served model name for /v1/chat/completions.")
    parser.add_argument("--chat-template", default=None, help="Optional explicit Jinja chat template path.")
    parser.add_argument("--port", type=int, default=8000, help="Port for managed vLLM server.")
    parser.add_argument("--vllm-max-model-len", type=int, default=8192, help="vLLM --max-model-len.")
    parser.add_argument("--vllm-max-num-seqs", type=int, default=32, help="vLLM --max-num-seqs.")
    parser.add_argument("--vllm-moe-backend", default="triton", help="vLLM --moe-backend.")
    parser.add_argument(
        "--out",
        default="/tmp/eval_official_result.json",
        help="Output JSON summary path (defaults outside repo tree).",
    )
    parser.add_argument("--preds-dir", default=None, help="Optional directory for per-seed prediction JSONLs.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    seeds = _parse_seeds(args.seeds)
    mode = detect_eval_mode(args.model, revision=args.revision, requested=args.mode)
    chat_tmpl = resolve_chat_template(
        args.model,
        mode,
        explicit_template=args.chat_template,
        revision=args.revision,
    )

    print(
        f"[eval_official] model={args.model} revision={args.revision or 'main'} "
        f"mode={mode} seeds={seeds} temp={args.temperature} top_p={args.top_p} "
        f"max_tokens={args.max_tokens} chat_template={chat_tmpl or '(model built-in)'}",
        flush=True,
    )

    eval_rows = load_step1c_eval_rows(args.dataset, split=args.split, max_samples=args.max_samples)
    gsm8k_rows = load_gsm8k_rows(args.gsm8k_count, gsm8k_jsonl=args.gsm8k_jsonl)
    fresh_rows = (
        build_fresh_procedural_rows(args.fresh_count, seed=args.fresh_seed, eval_rows=eval_rows)
        if args.fresh_count > 0
        else []
    )
    preds_dir = Path(args.preds_dir) if args.preds_dir else None

    def _run(url: str, served_name: str) -> dict[str, Any]:
        return evaluate_model_on_server(
            url,
            served_name,
            model_id=f"{args.model}@{args.revision}" if args.revision else args.model,
            mode=mode,
            eval_rows=eval_rows,
            seeds=seeds,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            max_workers=args.max_workers,
            grade_workers=args.grade_workers,
            gsm8k_rows=gsm8k_rows,
            fresh_rows=fresh_rows,
            disasm_turns=args.disasm_turns,
            preds_dir=preds_dir,
        )

    if args.base_url:
        served = args.served_model_name or _discover_served_model_name(args.base_url, args.model)
        report = _run(args.base_url, served)
    else:
        served = args.served_model_name or args.model
        report = run_with_managed_vllm(
            args.model,
            _run,
            served_model_name=served,
            revision=args.revision,
            chat_template=chat_tmpl,
            port=args.port,
            max_model_len=args.vllm_max_model_len,
            max_num_seqs=args.vllm_max_num_seqs,
            moe_backend=args.vllm_moe_backend,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    te = report["token_efficiency"]
    k = len(seeds)
    pass_k_val = s["pass_at_k"]["overall"][f"pass_at_{k}"]
    headline = {
        "model": report["model"],
        "mode": report["mode"],
        "seeds": seeds,
        "temperature": args.temperature,
        "pass_at_1_mean": s["pass_at_1"]["mean"],
        "pass_at_1_std": s["pass_at_1"]["std"],
        f"pass_at_{k}": pass_k_val,
        "procedural_pass_at_1_mean": s["procedural_pass_at_1"]["mean"],
        "procedural_id_pass_at_1_mean": s["procedural_id_pass_at_1"]["mean"],
        "procedural_ood_pass_at_1_mean": s["procedural_ood_pass_at_1"]["mean"],
        "valid_elf64_mean": s["valid_elf64_rate"]["mean"],
        "exec_clean_mean": s["exec_clean_rate"]["mean"],
        "mean_pass_frac": s["mean_pass_frac"]["mean"],
        "mean_rl_reward": s["mean_rl_reward"]["mean"],
        "native_tok_per_byte": te.get("native_format_tok_per_byte"),
        "emitted_binary_block_tok_per_byte": s["emitted_binary_block_tok_per_byte"]["mean"],
        "copy_exact_given_valid": s["cot_strict_exact_copy_given_both_valid"]["mean"],
        "gsm8k_accuracy": report["gsm8k"].get("accuracy"),
        "out": str(out_path),
    }
    print("\nOFFICIAL_EVAL_SUMMARY " + json.dumps(headline, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
