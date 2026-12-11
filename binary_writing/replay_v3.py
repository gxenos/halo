"""General-capability replay rows for V3 SFT, from sources whose answers no proprietary model wrote."""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from binary_writing.validate_stage1 import normalize_prompt_text, row_user_prompt_key

# Share of the replay rows per source.
REPLAY_SHARES = {"oasst2": 0.45, "gsm8k": 0.25, "self_oss_instruct": 0.30}

_CALCULATOR_RE = re.compile(r"<<[^>]*>>")
_RESERVED_MARKUP = ("<|", "|>", "<bytes_", "<b:")


def oasst_conversations(rows: Iterable[dict[str, Any]]) -> Iterator[tuple[str, list[str]]]:
    """Yield (id, alternating turns) for each English human-written tree, following the top-ranked replies."""
    children: dict[str | None, list[dict[str, Any]]] = {}
    for row in rows:
        if row["lang"] == "en" and not row["synthetic"] and not row["deleted"] and row["review_result"]:
            children.setdefault(row["parent_id"], []).append(row)

    def best(message_id: str) -> dict[str, Any] | None:
        replies = [r for r in children.get(message_id, []) if r["rank"] is not None]
        return min(replies, key=lambda r: r["rank"], default=None)

    for root in children.get(None, []):
        turns, node = [root["text"]], root
        while len(turns) < 4 and (node := best(node["message_id"])):
            turns.append(node["text"])
        complete = turns[: len(turns) // 2 * 2]
        if complete:
            yield f"oasst2_{root['message_id']}", complete


def gsm8k_conversations(rows: Iterable[dict[str, Any]], split: str) -> Iterator[tuple[str, list[str]]]:
    """Yield (id, [question, answer]) with the calculator annotations removed."""
    for index, row in enumerate(rows):
        yield f"gsm8k_{split}_{index}", [row["question"], _CALCULATOR_RE.sub("", row["answer"])]


def instruct_conversations(rows: Iterable[dict[str, Any]]) -> Iterator[tuple[str, list[str]]]:
    for row in rows:
        yield f"self_oss_instruct_{row['id']}", [row["instruction"], row["response"]]


def replay_row(source: str, source_id: str, turns: list[str], split: str) -> dict[str, Any] | None:
    """One SFT row, or None when a turn is empty or holds control markup."""
    turns = [t.strip() for t in turns]
    if any(not t or any(mark in t for mark in _RESERVED_MARKUP) for t in turns):
        return None
    return {
        "id": f"v3_{split}_{source_id}",
        "category": "general_replay",
        "subcategory": source,
        "origin": "replay",
        "family": source,
        "language": "text",
        "source_id": source_id,
        "seed_idx": None,
        "elf_sha256": None,
        "behavior_sig": None,
        "file_size": None,
        "token_count": 0,
        "messages": [
            {"role": "assistant" if i % 2 else "user", "content": t, "reasoning_content": None}
            for i, t in enumerate(turns)
        ],
    }


def select_replay(
    sources: dict[str, Iterable[tuple[str, list[str]]]],
    target: int,
    *,
    split: str,
    seen_prompts: set[str],
    fits: Callable[[list[dict[str, Any]]], bool],
    seed: int,
) -> list[dict[str, Any]]:
    """Draw `target` rows in the REPLAY_SHARES mix, adding every chosen prompt to `seen_prompts`."""
    rows: list[dict[str, Any]] = []
    for source, share in REPLAY_SHARES.items():
        quota = round(target * share)
        pool = list(sources[source])
        random.Random(f"{seed}:{source}").shuffle(pool)
        kept = 0
        for source_id, turns in pool:
            if kept == quota:
                break
            row = replay_row(source, source_id, turns, split)
            if row is None:
                continue
            key = normalize_prompt_text(row_user_prompt_key(row))
            if key in seen_prompts or not fits(row["messages"]):
                continue
            seen_prompts.add(key)
            rows.append(row)
            kept += 1
        if kept < quota:
            raise RuntimeError(f"replay source {source} gave {kept} < {quota} {split} rows")
    return rows
