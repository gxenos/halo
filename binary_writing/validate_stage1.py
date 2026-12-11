"""Validation gates and manifest builder for Stage 1 byte-bridge dataset."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

from binary_writing.byte_tokens import BYTES_END, BYTES_START, decode_bytes, extract_byte_blocks

_BYTE_TOKEN_RE = re.compile(r"<b:([0-9a-f]{2})>")
_BYTE_RUN_RE = re.compile(r"(?:<b:[0-9a-f]{2}>){16,}")
_WS_RE = re.compile(r"\s+")

EXPECTED_CATEGORY_RATIOS = {
    "hex_byte": 0.25,
    "asm_byte": 0.30,
    "elf64": 0.25,
    "general_replay": 0.20,
}


def normalize_prompt_text(text: str) -> str:
    """Normalize user prompt text for exact deduplication and train/val disjointness."""
    return _WS_RE.sub(" ", text.strip())


def row_user_prompt_key(row: dict[str, Any]) -> str:
    """Extract normalized concatenated user-turn text for a row."""
    user_parts = [
        m.get("content", "")
        for m in row.get("messages", [])
        if m.get("role") == "user"
    ]
    return normalize_prompt_text("\n---\n".join(user_parts))


def extract_payload_hashes(messages: list[dict[str, str]], *, min_bytes: int = 16) -> set[str]:
    """Return SHA-256 hashes of all byte-token payloads of length >= min_bytes in messages."""
    hashes: set[str] = set()
    for msg in messages:
        content = msg.get("content", "")
        for block in extract_byte_blocks(content):
            decoded = decode_bytes(f"{BYTES_START}{block}{BYTES_END}", require_delimiters=True, strict=True)
            if decoded is not None and len(decoded) >= min_bytes:
                hashes.add(hashlib.sha256(decoded).hexdigest())
        # Also catch unwrapped byte-token runs (e.g. raw continuation prompts).
        for run in _BYTE_RUN_RE.findall(content):
            raw = bytes(int(h, 16) for h in _BYTE_TOKEN_RE.findall(run))
            if len(raw) >= min_bytes:
                hashes.add(hashlib.sha256(raw).hexdigest())
    return hashes


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def _check_messages_structure(messages: Any, row_id: str) -> None:
    if not isinstance(messages, list) or len(messages) < 2:
        raise AssertionError(f"Row {row_id}: messages must have >= 2 turns, got {type(messages)}")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise AssertionError(f"Row {row_id}: message[{idx}] must be dict")
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("system", "user", "assistant"):
            raise AssertionError(f"Row {row_id}: invalid role {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise AssertionError(f"Row {row_id}: empty content at message[{idx}]")
    if messages[-1]["role"] != "assistant":
        raise AssertionError(f"Row {row_id}: final message must be assistant, got {messages[-1]['role']!r}")
    # Ensure non-system turns alternate user / assistant starting with user.
    conv = [m for m in messages if m["role"] != "system"]
    if len(conv) < 2 or len(conv) % 2 != 0:
        raise AssertionError(f"Row {row_id}: non-system turns must be even and >= 2, got {len(conv)}")
    for idx, m in enumerate(conv):
        expected = "user" if idx % 2 == 0 else "assistant"
        if m["role"] != expected:
            raise AssertionError(f"Row {row_id}: turn[{idx}] expected {expected}, got {m['role']}")


def _verify_byte_blocks_and_count(
    messages: list[dict[str, str]],
    row_id: str,
    prompt_counts: list[int],
    completion_counts: list[int],
) -> None:
    for msg in messages:
        content = msg["content"]
        role = msg["role"]
        # Validate every delimited block strictly.
        if BYTES_START in content or BYTES_END in content:
            start_n = content.count(BYTES_START)
            end_n = content.count(BYTES_END)
            if start_n != end_n:
                raise AssertionError(
                    f"Row {row_id}: unbalanced byte delimiters ({start_n} start vs {end_n} end)"
                )
            blocks = extract_byte_blocks(content)
            if len(blocks) != start_n:
                raise AssertionError(
                    f"Row {row_id}: nested or malformed byte blocks ({len(blocks)} parsed vs {start_n} starts)"
                )
            for blk in blocks:
                decoded = decode_bytes(f"{BYTES_START}{blk}{BYTES_END}", require_delimiters=True, strict=True)
                if decoded is None:
                    raise AssertionError(f"Row {row_id}: non-byte token inside <bytes_start>...<bytes_end>")

        if role == "user":
            for hx in _BYTE_TOKEN_RE.findall(content):
                prompt_counts[int(hx, 16)] += 1
        elif role == "assistant":
            for hx in _BYTE_TOKEN_RE.findall(content):
                completion_counts[int(hx, 16)] += 1


def _verify_tokenizer_byte_parity(tokenizer: Any) -> None:
    """Verify all 256 <b:xx> tokens + delimiters tokenize 1:1 with no splitting."""
    sample = f"{BYTES_START}" + "".join(f"<b:{i:02x}>" for i in range(256)) + f"{BYTES_END}"
    ids = tokenizer.encode(sample, add_special_tokens=False)
    if len(ids) != 258:
        raise AssertionError(f"Expected 258 token IDs for all byte+delimiter tokens, got {len(ids)}")


def _render_and_count_tokens(tokenizer: Any, row: dict[str, Any], max_tokens: int) -> int:
    rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
    if "<|turn>model\n" not in rendered:
        raise AssertionError(f"Row {row.get('id')}: rendered chat missing '<|turn>model\\n'")
    token_ids = tokenizer.encode(rendered, add_special_tokens=False)
    n_tok = len(token_ids)
    if n_tok > max_tokens:
        raise AssertionError(f"Row {row.get('id')}: token_count={n_tok} exceeds max_tokens={max_tokens}")
    return n_tok


def validate_stage1_dataset(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    min_byte_count: int = 500,
    target_train: int = 25000,
    target_val: int = 1000,
    max_tokens: int = 3968,
    check_token_budget: bool = True,
    min_train_tokens: int = 18_000_000,
    max_train_tokens: int = 35_000_000,
) -> dict[str, Any]:
    """Validate all Stage 1 dataset quality, coverage, disjointness, and token gates."""
    if len(train_rows) != target_train:
        raise AssertionError(f"Expected {target_train} train rows, got {len(train_rows)}")
    if len(val_rows) != target_val:
        raise AssertionError(f"Expected {target_val} val rows, got {len(val_rows)}")

    _verify_tokenizer_byte_parity(tokenizer)

    prompt_counts = [0] * 256
    completion_counts = [0] * 256

    def _inspect_split(
        rows: list[dict[str, Any]],
        split_name: str,
        count_bytes: bool,
    ) -> tuple[set[str], set[str], set[str], dict[str, list[int]], Counter]:
        prompts: set[str] = set()
        sources: set[str] = set()
        payload_hashes: set[str] = set()
        cat_tokens: dict[str, list[int]] = {k: [] for k in EXPECTED_CATEGORY_RATIOS}
        cat_counts: Counter = Counter()

        for row in rows:
            row_id = str(row.get("id", "<missing>"))
            cat = row.get("category")
            if cat not in EXPECTED_CATEGORY_RATIOS:
                raise AssertionError(f"{split_name} row {row_id}: unexpected category {cat!r}")
            cat_counts[cat] += 1

            _check_messages_structure(row.get("messages"), row_id)
            p_key = row_user_prompt_key(row)
            if p_key in prompts:
                raise AssertionError(f"{split_name}: duplicate normalized user prompt at {row_id}")
            prompts.add(p_key)

            src = row.get("source_id")
            if not isinstance(src, str) or not src:
                raise AssertionError(f"{split_name} row {row_id}: missing source_id")
            sources.add(src)

            p_counts_target = prompt_counts if count_bytes else [0] * 256
            c_counts_target = completion_counts if count_bytes else [0] * 256
            _verify_byte_blocks_and_count(row["messages"], row_id, p_counts_target, c_counts_target)

            payload_hashes.update(extract_payload_hashes(row["messages"], min_bytes=16))

            tok_count = row.get("token_count")
            if isinstance(tok_count, int) and tok_count > 0:
                if tok_count > max_tokens:
                    raise AssertionError(
                        f"{split_name} row {row_id}: token_count={tok_count} > max_tokens={max_tokens}"
                    )
                n_tok = tok_count
            else:
                n_tok = _render_and_count_tokens(tokenizer, row, max_tokens)
                row["token_count"] = n_tok
            cat_tokens[cat].append(n_tok)

        # Check category ratio tolerance (+-0.5% = 0.005).
        total_n = len(rows)
        for cat, expected_ratio in EXPECTED_CATEGORY_RATIOS.items():
            actual_ratio = cat_counts[cat] / total_n
            if abs(actual_ratio - expected_ratio) > 0.005:
                raise AssertionError(
                    f"{split_name} category {cat} ratio {actual_ratio:.4f} outside +-0.005 of {expected_ratio:.4f}"
                )

        # Spot-check / verify chat-template rendering on up to 500 rows per split even if pre-counted.
        step = max(1, len(rows) // 500)
        for row in rows[::step]:
            _render_and_count_tokens(tokenizer, row, max_tokens)

        return prompts, sources, payload_hashes, cat_tokens, cat_counts

    train_prompts, train_sources, train_payloads, train_cat_toks, train_cat_counts = _inspect_split(
        train_rows, "train", count_bytes=True
    )
    val_prompts, val_sources, val_payloads, val_cat_toks, val_cat_counts = _inspect_split(
        val_rows, "validation", count_bytes=False
    )

    # Disjointness gates
    prompt_overlap = train_prompts & val_prompts
    if prompt_overlap:
        raise AssertionError(f"Train/val normalized prompt overlap: {len(prompt_overlap)} collisions")

    source_overlap = train_sources & val_sources
    if source_overlap:
        raise AssertionError(
            f"Train/val source_id overlap ({len(source_overlap)}): {sorted(source_overlap)[:5]}"
        )

    payload_overlap = train_payloads & val_payloads
    if payload_overlap:
        raise AssertionError(
            f"Train/val raw byte payload (>=16B) overlap: {len(payload_overlap)} collisions"
        )

    # Byte coverage gates (all 256 byte values >= min_byte_count in BOTH prompt and completion)
    min_prompt_byte = min(prompt_counts)
    min_completion_byte = min(completion_counts)
    if min_prompt_byte < min_byte_count:
        low_p = [f"0x{i:02x}:{c}" for i, c in enumerate(prompt_counts) if c < min_byte_count][:10]
        raise AssertionError(
            f"Prompt byte coverage below {min_byte_count}: min={min_prompt_byte}, examples={low_p}"
        )
    if min_completion_byte < min_byte_count:
        low_c = [f"0x{i:02x}:{c}" for i, c in enumerate(completion_counts) if c < min_byte_count][:10]
        raise AssertionError(
            f"Completion byte coverage below {min_byte_count}: min={min_completion_byte}, examples={low_c}"
        )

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

    total_train_tokens, train_cat_stats = _summarize_tokens(train_cat_toks)
    total_val_tokens, val_cat_stats = _summarize_tokens(val_cat_toks)

    if check_token_budget:
        if not (min_train_tokens <= total_train_tokens <= max_train_tokens):
            raise AssertionError(
                f"Total train tokens {total_train_tokens:,} outside [{min_train_tokens:,}, {max_train_tokens:,}]"
            )

    return {
        "gates_passed": True,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "total_train_tokens": total_train_tokens,
        "total_val_tokens": total_val_tokens,
        "train_category_counts": dict(train_cat_counts),
        "val_category_counts": dict(val_cat_counts),
        "train_category_tokens": train_cat_stats,
        "val_category_tokens": val_cat_stats,
        "min_prompt_byte_count": min_prompt_byte,
        "max_prompt_byte_count": max(prompt_counts),
        "min_completion_byte_count": min_completion_byte,
        "max_completion_byte_count": max(completion_counts),
        "prompt_overlap": len(prompt_overlap),
        "source_id_overlap": len(source_overlap),
        "payload_overlap": len(payload_overlap),
    }
