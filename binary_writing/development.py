"""Independent development problems. Never include these families in training or official scoring."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path
from typing import Any

from binary_writing.jsonl_io import read_jsonl
from binary_writing.task_a_procedural_v3 import (
    EVAL_ONLY_FAMILIES,
    RL_ONLY_FAMILIES,
    SFT_FAMILIES,
    generate_v3_tasks,
    interleave_by_family,
)
from binary_writing.task_a_v3_blocks import (
    PRINT_U64,
    draw_layout,
    explicit_tests,
    first_uint_program,
    map_program,
    set_reg,
    stream_program,
    stream_tests,
    uint_tests,
)
from binary_writing.validate_stage1 import normalize_prompt_text
from binary_writing.validate_step1c import build_step1c_row
from binary_writing.validate_v3 import code_template, spec_template

DEV_ROOT = Path("/mnt/halo/datasets/v4_dev")
DEV_SEEDS = (5_000_000, 5_200_000)
KNOWN_SEEDS = (5_200_000, 5_400_000)
PER_FAMILY = 24


def _decimal(n: int) -> tuple[bytes, int]:
    return f"{n}\n".encode(), 0


def _numbers(kind: str, rng: random.Random, variant: int) -> tuple:
    a, b = rng.randint(2, 31), rng.randint(2, 63)
    if kind == "tiered_bill":
        if a == b:
            b += 1
        rule = f"Charge {a} per unit for the first 10 units and {b} per additional unit. Print the bill for n units."
        body = f"""    mov rax, rbx
    cmp rax, 10
    jbe .small
    sub rax, 10
    imul rax, rax, {b}
    add rax, {10 * a}
    jmp .show
.small:
    imul rax, rax, {a}
"""

        def solve(n: int) -> int:
            return min(n, 10) * a + max(0, n - 10) * b
    elif kind == "shelf_space":
        a = rng.randint(2, 95)
        rule = f"Pack n items into shelves with {a} slots each. Print the number of unfilled slots on the last shelf (0 for no items)."
        body = f"""    mov rax, rbx
    xor edx, edx
    mov ecx, {a}
    div rcx
    xor eax, eax
    test edx, edx
    jz .show
    mov eax, ecx
    sub eax, edx
"""
        b = 0

        def solve(n: int) -> int:
            return (-n) % a
    elif kind == "stepped_area":
        rule = f"Row i has {a} + {b} * i tiles. Print the total for rows 1 through n, or zero for n=0."
        body = f"""    lea rax, [rbx + 1]
    imul rax, rbx
    shr rax, 1
    imul rax, rax, {b}
    imul rbx, rbx, {a}
    add rax, rbx
"""

        def solve(n: int) -> int:
            return sum(a + b * i for i in range(1, n + 1))
    else:
        rule = f"Starting at {b} on a circular dial with 101 positions numbered 0 to 100, move back {a} positions n times. Print the final position."
        body = f"""    imul rax, rbx, {a}
    add rax, {101 - b}
    xor edx, edx
    mov ecx, 101
    div rcx
    xor eax, eax
    test edx, edx
    jz .show
    mov eax, 101
    sub eax, edx
"""

        def solve(n: int) -> int:
            return (b - n * a) % 101

    spec = f"Read the first decimal digit run in the first 64 bytes of stdin as n (0 if absent, n <= 5000). {rule} Use decimal stdout with a newline and exit 0."
    source = first_uint_program("rbx", body + ".show:\n    call print_u64\n")
    return f"{a}-{b}", spec, "stdin -> decimal line, exit 0", source, uint_tests(rng, lambda n: _decimal(solve(n)))


def _streams(kind: str, rng: random.Random, variant: int) -> tuple:
    ly = draw_layout(rng)
    a, b = rng.randint(10, 110), rng.randint(140, 240)
    state = ly.d0
    if kind == "soft_limits":
        rule = (
            f"Move each byte below {a} up by one and each byte above {b} down by one. Leave all other bytes unchanged."
        )
        body = f"""    cmp eax, {a}
    jae .upper
    inc eax
    jmp .store
.upper:
    cmp eax, {b}
    jbe .store
    dec eax
.store:
"""
        source = map_program(ly, body)

        def oracle(data: bytes) -> tuple[bytes, int]:
            return bytes(x + (x < a) - (x > b) for x in data), 0
    elif kind == "stair_key":
        rule = f"At zero-based index i add {a} + i * {b} to the input byte and keep the result modulo 256."
        source = map_program(ly, f"    add eax, {state}\n    add {state}, {b}\n", init=set_reg(state, a))

        def oracle(data: bytes) -> tuple[bytes, int]:
            return bytes((x + a + i * b) % 256 for i, x in enumerate(data)), 0
    else:
        if kind == "outside_distance":
            rule = f"Sum each byte's distance to the nearest value in the inclusive interval [{a}, {b}], counting zero for bytes inside."
            body = f"""    cmp eax, {a}
    jae .upper
    sub {ly.s0}, rax
    add {ly.s0}, {a}
    jmp .next
.upper:
    cmp eax, {b}
    jbe .next
    sub eax, {b}
    add {ly.s0}, rax
"""

            def oracle(data: bytes) -> tuple[bytes, int]:
                return _decimal(sum(max(a - x, 0, x - b) for x in data))
        else:
            rule = f"Count adjacent pairs where the first byte is less than {a} and the second is greater than {b}."
            body = f"""    cmp eax, {b}
    jbe .remember
    cmp {ly.d1}, {a}
    jae .remember
    inc {ly.s0}
.remember:
    mov {ly.d1}, eax
"""

            def oracle(data: bytes) -> tuple[bytes, int]:
                return _decimal(sum(x < a and y > b for x, y in zip(data, data[1:], strict=False)))

        source = stream_program(
            ly,
            body,
            init=set_reg(state, 0) + set_reg(ly.d1, 255),
            finish=f"    mov rax, {ly.s0}\n    call print_u64\n",
            tail=PRINT_U64,
        )
    output = "the transformed bytes" if kind in ("soft_limits", "stair_key") else "the decimal result and a newline"
    spec = f"Read unsigned bytes from stdin to EOF. {rule} Write {output} to stdout and exit 0."
    tests = stream_tests(rng, oracle, [a - 1, b + 1, a, b])
    if kind == "adjacent_jump":
        pair = bytes([a - 1, b + 1])
        inputs = [b"", pair, bytes([a, b + 1]), bytes([a - 1, b]), pair * 5, b"\xff", b"\0"]
        inputs += [bytes(size - 1) + pair for size in (64, 128, 256)]
        inputs += [rng.randbytes(320) for _ in range(4)]
        tests = explicit_tests(oracle, inputs)
    return f"{a}-{b}", spec, f"stdin -> {output}, exit 0", source, tests


def _family(name: str, generator: Any) -> tuple:
    return name, lambda rng, variant: generator(name, rng, variant)


DEV_FAMILIES = (
    *(_family(k, _numbers) for k in ("tiered_bill", "shelf_space", "stepped_area", "reverse_dial")),
    *(_family(k, _streams) for k in ("soft_limits", "stair_key", "outside_distance", "adjacent_jump")),
)


def validate_split(rows: list[dict[str, Any]]) -> None:
    dev = dict(DEV_FAMILIES).keys()
    familiar = dict(SFT_FAMILIES).keys()
    if dev & dict(SFT_FAMILIES + RL_ONLY_FAMILIES + EVAL_ONLY_FAMILIES).keys():
        raise ValueError("development family collides with V3")
    counts = Counter(row["family"] for row in rows if row["ood_family"])
    if len(rows) != 240 or counts != Counter(dict.fromkeys(dev, PER_FAMILY)):
        raise ValueError(f"invalid development mix {counts}")
    for key in ("id", "params_key", "prompt", "elf_sha256", "behavior_sig"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"duplicate development {key}")
    for row in rows:
        lo, hi = DEV_SEEDS if row["ood_family"] else KNOWN_SEEDS
        if row["split"] != "dev" or not lo <= row["seed_idx"] < hi:
            raise ValueError("invalid development split or seed")
        if not row["ood_family"] and row["family"] not in familiar:
            raise ValueError("unexpected familiar family")


def load_development(digest: str, root: Path = DEV_ROOT) -> list[dict[str, Any]]:
    path = root / "dev.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("development dataset digest mismatch")
    rows = read_jsonl(path)
    validate_split(rows)
    return rows


def development_candidates(prior: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Allocate disjoint seed ranges and reserve every historical family/parameter pair."""
    used = {(t["family"], t["params_key"].split(":", 1)[1]) for t in prior}
    trained = {t["family"] for t in prior if t["split"] == "train"}
    familiar = [(k, fn) for k, fn in SFT_FAMILIES if k in trained]
    return [
        task
        for families, seeds, count, unseen in (
            (DEV_FAMILIES, DEV_SEEDS, 160, True),
            (familiar, KNOWN_SEEDS, 3, False),
        )
        for task in generate_v3_tasks(
            families, split="dev", seed_range=seeds, per_family=count, ood_family=unseen, used_params=used
        )
    ]


def select_development(prior: list[dict[str, Any]], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reject collisions with prior tasks and take a balanced, deterministic subset."""
    specs = {spec_template(t["spec"]) for t in prior}
    programs = {code_template(t["insns"]) for t in prior}
    seen: set[tuple[str, str]] = set()

    def keys(t: dict[str, Any]) -> set[tuple[str, str]]:
        return {(k, t[k]) for k in ("task_id", "params_key", "elf_sha256", "behavior_sig", "fingerprint")} | {
            ("spec", normalize_prompt_text(t["spec"]))
        }

    for task in prior:
        seen.update(keys(task))
    rows = []
    counts: Counter[str] = Counter()
    familiar = 0
    for task in interleave_by_family(candidates):
        if task["ood_family"]:
            if counts[task["family"]] >= PER_FAMILY:
                continue
            if spec_template(task["spec"]) in specs or code_template(task["insns"]) in programs:
                continue
        elif familiar >= 48:
            continue
        signature = keys(task)
        if seen & signature:
            continue
        seen.update(signature)
        row = build_step1c_row(task, split="eval", prompt_idx=len(rows))
        rows.append({**row, "split": "dev"})
        counts[task["family"]] += 1
        familiar += int(not task["ood_family"])
    validate_split(rows)
    return rows


def outcome_summary(rows: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Record ordered success bits for paired comparisons without moving predictions off Modal."""
    by_id = {p["id"]: p["grade"]["pass_all"] for p in predictions}
    if len(predictions) != len(rows) or set(by_id) != {r["id"] for r in rows}:
        raise ValueError("expected exactly one prediction per development task")
    families: Counter[str] = Counter()
    bits = []
    unseen = []
    for row in rows:
        bit = int(by_id[row["id"]])
        bits.append(str(bit))
        if row["ood_family"]:
            families[row["family"]] += bit
            unseen.append(str(bit))
    return {"all": "".join(bits), "unseen": "".join(unseen), "unseen_passes": dict(families)}
