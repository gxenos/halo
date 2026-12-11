"""V3 procedural Task A families in three disjoint tiers (SFT, RL-only, held-out eval) and their seeded generators."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from binary_writing.task_a_procedural import _NASM_EXIT_EDI, _NASM_EXIT_ZERO, _NASM_HEADER, PROCEDURAL_FAMILIES
from binary_writing.task_a_procedural_stage2c import STAGE2C_PROCEDURAL_FAMILIES
from binary_writing.task_a_procedural_step1c import STEP1C_PROCEDURAL_FAMILIES
from binary_writing.task_a_v3_blocks import (
    BYTE_OP_KINDS,
    PRINT_HEX,
    PRINT_U64,
    GenReturn,
    compact_program,
    draw_byte_ops,
    draw_byte_preds,
    draw_fold_steps,
    draw_layout,
    expand_program,
    explicit_tests,
    first_uint_program,
    fold_bytes,
    map_program,
    r32,
    set_reg,
    show_byte,
    stream_program,
    stream_tests,
    uint_list_tests,
    uint_stream_program,
    uint_tests,
)

# Disjoint from every earlier range, all of which end at 2_000_000.
SEED_RANGE_V3_SFT_TRAIN = (2_000_000, 2_900_000)
SEED_RANGE_V3_SFT_VAL = (2_900_000, 3_000_000)
SEED_RANGE_V3_EVAL = (3_000_000, 3_200_000)
SEED_RANGE_V3_RL = (3_200_000, 4_000_000)
SEED_RANGE_V3_FRESH = (4_000_000, 5_000_000)

# A family is out of new parameters after this many consecutive repeats.
_EXHAUSTED_AFTER = 120

_INTAKE = (
    "Read raw bytes from stdin until EOF.",
    "Consume stdin as a raw byte stream until EOF.",
    "Process every byte of stdin up to EOF.",
)
_TO_LINE = "print the result in decimal followed by '\\n', and exit 0."


def _plan(algorithm: str, registers: str) -> dict[str, str]:
    return {"algorithm_plan": algorithm, "register_map": registers}


def _decimal(value: int) -> bytes:
    return b"%d\n" % value


def _print_reg(reg: str) -> str:
    return f"    mov rax, {reg}\n    call print_u64\n"


# ---------------------------------------------------------------------------
# SFT families
# ---------------------------------------------------------------------------


def _gen_map_chain(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    ops = draw_byte_ops(rng, 3)
    steps = ", then ".join(op.desc for op in ops)
    spec = (
        f"{rng.choice(_INTAKE)} Transform each byte in this order: {steps}. Write every result to stdout and exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        out = bytearray()
        for b in data:
            for op in ops:
                b = op.fn(b)
            out.append(b)
        return bytes(out), 0

    return (
        "-".join(op.key for op in ops),
        spec,
        "stdin bytes -> transformed bytes, exit 0",
        map_program(ly, "".join(op.asm for op in ops)),
        stream_tests(rng, oracle),
        _plan(f"Read a chunk, rewrite each byte in place ({steps}), write the chunk, repeat to EOF.", ly.describe()),
    )


def _gen_three_way_map(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    p, q = draw_byte_preds(rng, 2)
    f, g, h = draw_byte_ops(rng, 3)
    spec = (
        f"{rng.choice(_INTAKE)} For each byte b: if b is {p.desc}, {f.desc}; otherwise, if b is {q.desc}, {g.desc}; "
        f"otherwise {h.desc}. Write every result to stdout and exit 0."
    )
    body = f"{p.asm('.second')}{f.asm}    jmp .store\n.second:\n{q.asm('.third')}{g.asm}    jmp .store\n.third:\n{h.asm}.store:\n"

    def oracle(data: bytes) -> tuple[bytes, int]:
        return bytes(f.fn(b) if p.fn(b) else g.fn(b) if q.fn(b) else h.fn(b) for b in data), 0

    return (
        f"{p.key}?{f.key}:{q.key}?{g.key}:{h.key}",
        spec,
        "stdin bytes -> transformed bytes, exit 0",
        map_program(ly, body),
        stream_tests(rng, oracle, (*p.focus, *q.focus)),
        _plan("Test the two conditions in order, apply the matching operation, store in place, write.", ly.describe()),
    )


def _gen_filter_pair(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    p, q = draw_byte_preds(rng, 2)
    (op,) = draw_byte_ops(rng, 1)
    mode = rng.choice(["and", "or", "andnot"])
    if mode == "and":
        desc, test = f"b is {p.desc} and b is {q.desc}", p.asm(".next") + q.asm(".next")
        keep: Callable[[int], bool] = lambda b: p.fn(b) and q.fn(b)  # noqa: E731
    elif mode == "or":
        desc = f"b is {p.desc} or b is {q.desc}"
        test = f"{p.asm('.other')}    jmp .keep\n.other:\n{q.asm('.next')}.keep:\n"
        keep = lambda b: p.fn(b) or q.fn(b)  # noqa: E731
    else:
        desc = f"b is {p.desc} and b is not {q.desc}"
        test = f"{p.asm('.next')}{q.asm('.keep')}    jmp .next\n.keep:\n"
        keep = lambda b: p.fn(b) and not q.fn(b)  # noqa: E731
    spec = (
        f"{rng.choice(_INTAKE)} Keep a byte b only if {desc}; drop all others. For each kept byte, {op.desc}. "
        "Write the kept bytes to stdout in order and exit 0."
    )
    return (
        f"{p.key}-{mode}-{q.key}:{op.key}",
        spec,
        "stdin bytes -> filtered bytes, exit 0",
        compact_program(ly, test + op.asm),
        stream_tests(rng, lambda data: (bytes(op.fn(b) for b in data if keep(b)), 0), (*p.focus, *q.focus)),
        _plan("Compact the kept bytes to the front of the chunk and write that prefix.", ly.describe(s2="kept count")),
    )


def _gen_conditional_reduce(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (p,) = draw_byte_preds(rng, 1)
    (op,) = draw_byte_ops(rng, 1)
    how = rng.choice(["sum", "xor", "max", "min"])
    start = 255 if how == "min" else rng.choice([0, 0, rng.randint(1, 200)])
    if how == "max":
        start = 0
    apply = {
        "sum": f"    add {ly.s0}, rax\n",
        "xor": f"    xor {ly.s0}, rax\n",
        "max": f"    cmp eax, {ly.d0}\n    cmova {ly.d0}, eax\n",
        "min": f"    cmp eax, {ly.d0}\n    cmovb {ly.d0}, eax\n",
    }[how]
    verb = {"sum": "Add", "xor": "XOR", "max": "Take the maximum of", "min": "Take the minimum of"}[how]
    tail = f"into an accumulator that starts at {start}" if how in ("sum", "xor") else f"and {start}"
    spec = f"{rng.choice(_INTAKE)} For each byte b that is {p.desc}, {op.desc}. {verb} all these results {tail}, {_TO_LINE}"

    def oracle(data: bytes) -> tuple[bytes, int]:
        acc = start
        for x in (op.fn(b) for b in data if p.fn(b)):
            acc = {"sum": acc + x, "xor": acc ^ x, "max": max(acc, x), "min": min(acc, x)}[how]
        return _decimal(acc), 0

    asm = stream_program(
        ly,
        f"{p.asm('.next')}{op.asm}    movzx eax, al\n{apply}",
        init=set_reg(ly.d0, start),
        finish=_print_reg(ly.s0),
        tail=PRINT_U64,
    )
    return (
        f"{p.key}:{op.key}:{how}{start}",
        spec,
        "stdin bytes -> decimal + \\n, exit 0",
        asm,
        stream_tests(rng, oracle, p.focus),
        _plan(
            f"Skip bytes that fail the test, transform the rest, fold them ({how}), print.", ly.describe(s0="result")
        ),
    )


def _gen_mix_fold32(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    steps = draw_fold_steps(rng, rng.choice([2, 3]))
    init = rng.randint(0, 99999)
    out = rng.choice(["dec", "hex", "low16"])
    report = {
        "dec": "print h in decimal followed by '\\n'",
        "hex": "print h as 8 lowercase hex digits followed by '\\n'",
        "low16": "print h modulo 65536 in decimal followed by '\\n'",
    }[out]
    spec = (
        f"{rng.choice(_INTAKE)} Keep an unsigned 32-bit state h that starts at {init}. For each byte b, "
        f"{', then '.join(s.desc for s in steps)} (all modulo 2^32). At EOF {report} and exit 0."
    )
    finish = {
        "dec": f"    mov eax, {ly.d0}\n    call print_u64\n",
        "hex": f"    mov eax, {ly.d0}\n    mov ecx, 8\n    call print_hex\n",
        "low16": f"    mov eax, {ly.d0}\n    and eax, 0xffff\n    call print_u64\n",
    }[out]

    def oracle(data: bytes) -> tuple[bytes, int]:
        h = fold_bytes(steps, init, data)
        return (b"%08x\n" % h if out == "hex" else _decimal(h & 0xFFFF if out == "low16" else h)), 0

    asm = stream_program(
        ly,
        "".join(s.asm(ly.d0) for s in steps),
        init=set_reg(ly.d0, init),
        finish=finish,
        tail=PRINT_HEX if out == "hex" else PRINT_U64,
    )
    return (
        f"{init}:{'-'.join(s.key for s in steps)}:{out}",
        spec,
        "stdin bytes -> 32-bit checksum line, exit 0",
        asm,
        stream_tests(rng, oracle),
        _plan("Update a 32-bit register for every byte and print it at EOF.", ly.describe(s0="h")),
    )


def _gen_exit_code_fold(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    steps = draw_fold_steps(rng, 2)
    init = rng.randint(0, 255)
    mask = rng.choice([255, 127, 63, 31, 15])
    spec = (
        f"{rng.choice(_INTAKE)} Keep an unsigned 32-bit state h that starts at {init}; for each byte b, "
        f"{steps[0].desc}, then {steps[1].desc} (modulo 2^32). Print nothing and exit with status h AND {mask}."
    )
    asm = stream_program(
        ly,
        "".join(s.asm(ly.d0) for s in steps),
        init=set_reg(ly.d0, init),
        finish=f"    mov edi, {ly.d0}\n    and edi, {mask}\n",
        exit_asm=_NASM_EXIT_EDI,
    )
    return (
        f"{init}:{steps[0].key}-{steps[1].key}:{mask}",
        spec,
        "stdin bytes -> no output, exit code = digest",
        asm,
        stream_tests(rng, lambda data: (b"", fold_bytes(steps, init, data) & mask)),
        _plan("Fold every byte into a 32-bit register, mask it into edi and exit.", ly.describe(s0="h")),
    )


def _gen_dual_counter(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    p, q = draw_byte_preds(rng, 2)
    out = rng.choice(["lines", "gap", "weighted"])
    v, w = rng.randint(2, 40), rng.randint(2, 40)
    report = {
        "lines": "Print x and then y in decimal, each followed by '\\n'",
        "gap": "Print |x - y| in decimal followed by '\\n'",
        "weighted": f"Print {v} * x + {w} * y in decimal followed by '\\n'",
    }[out]
    spec = (
        f"{rng.choice(_INTAKE)} Let x be the number of bytes b where b is {p.desc}, and y the number where b is {q.desc} "
        f"(one byte can count in both). {report} and exit 0."
    )
    finish = {
        "lines": _print_reg(ly.s0) + _print_reg(ly.s1),
        "gap": f"    mov rax, {ly.s0}\n    sub rax, {ly.s1}\n    jns .positive\n    neg rax\n.positive:\n    call print_u64\n",
        "weighted": f"    imul rax, {ly.s0}, {v}\n    imul rcx, {ly.s1}, {w}\n    add rax, rcx\n    call print_u64\n",
    }[out]

    def oracle(data: bytes) -> tuple[bytes, int]:
        x, y = sum(map(p.fn, data)), sum(map(q.fn, data))
        return {"lines": b"%d\n%d\n" % (x, y), "gap": _decimal(abs(x - y)), "weighted": _decimal(v * x + w * y)}[
            out
        ], 0

    body = f"{p.asm('.other')}    inc {ly.s0}\n.other:\n{q.asm('.next')}    inc {ly.s1}\n"
    asm = stream_program(ly, body, init=set_reg(ly.d0, 0) + set_reg(ly.d1, 0), finish=finish, tail=PRINT_U64)
    key = f"{p.key}:{q.key}:{out}" + (f"{v}_{w}" if out == "weighted" else "")
    return (
        key,
        spec,
        "stdin bytes -> decimal counts, exit 0",
        asm,
        stream_tests(rng, oracle, (*p.focus, *q.focus)),
        _plan(
            "Test each byte against both conditions, bump two counters, report at EOF.", ly.describe(s0="x", s1="y")
        ),
    )


def _gen_expand_pair(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    f, g = draw_byte_ops(rng, 2)
    spec = (
        f"{rng.choice(_INTAKE)} For every input byte write two output bytes: the first is the byte after you {f.desc}; "
        f"the second is the original byte after you {g.desc}. Exit 0."
    )
    body = (
        f"{f.asm}    mov {ly.out_cell}, al\n    inc {ly.s2}\n    movzx eax, {ly.cell}\n"
        f"{g.asm}    mov {ly.out_cell}, al\n    inc {ly.s2}\n"
    )
    return (
        f"{f.key}|{g.key}",
        spec,
        "stdin bytes -> two bytes per input byte, exit 0",
        expand_program(ly, body, per_byte=2),
        stream_tests(rng, lambda data: (bytes(x for b in data for x in (f.fn(b), g.fn(b))), 0)),
        _plan(
            "Fill an output area at twice the chunk size and write it after each chunk.",
            ly.describe(s2="output length"),
        ),
    )


def _gen_repeat_if(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (p,) = draw_byte_preds(rng, 1)
    many, few = rng.sample(range(1, 7), 2)
    spec = (
        f"{rng.choice(_INTAKE)} Write each byte to stdout {many} times if it is {p.desc}, "
        f"and {few} times otherwise, keeping the order. Exit 0."
    )
    body = (
        f"{p.asm('.few')}    mov ecx, {many}\n    jmp .emit\n.few:\n    mov ecx, {few}\n.emit:\n"
        f"    mov {ly.out_cell}, al\n    inc {ly.s2}\n    dec ecx\n    jnz .emit\n"
    )
    return (
        f"{p.key}:{many},{few}",
        spec,
        "stdin bytes -> repeated bytes, exit 0",
        expand_program(ly, body, per_byte=6),
        stream_tests(rng, lambda data: (b"".join(bytes([b]) * (many if p.fn(b) else few) for b in data), 0), p.focus),
        _plan(
            "Choose a repeat count in ecx for each byte and copy it that many times.", ly.describe(s2="output length")
        ),
    )


def _gen_decimal_list(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (op,) = draw_byte_ops(rng, 1)
    sep = rng.choice([10, 32, 44, 58, 59, 124, 47, 45])
    spec = (
        f"{rng.choice(_INTAKE)} For each byte, {op.desc}, then print the resulting value (0-255) in decimal without "
        f"leading zeros, followed by the separator {show_byte(sep)}. Exit 0."
    )
    body = f"""\
{op.asm}    movzx eax, al
    xor esi, esi
    mov ecx, 10
.split:
    xor edx, edx
    div ecx
    push rdx
    inc esi
    test eax, eax
    jnz .split
.join:
    pop rax
    add al, '0'
    mov {ly.out_cell}, al
    inc {ly.s2}
    dec esi
    jnz .join
    mov {ly.out_cell}, {sep}
    inc {ly.s2}
"""

    def oracle(data: bytes) -> tuple[bytes, int]:
        return b"".join(b"%d%c" % (op.fn(b), sep) for b in data), 0

    return (
        f"{op.key}:{sep}",
        spec,
        "stdin bytes -> separated decimal values, exit 0",
        expand_program(ly, body, per_byte=4),
        stream_tests(rng, oracle),
        _plan("Push the decimal digits of each value, pop them into the output area, add the separator.",
              ly.describe(s2="output length")),
    )  # fmt: skip


def _gen_bit_string(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (op,) = draw_byte_ops(rng, 1, [k for k in BYTE_OP_KINDS if k != "bitrev"])
    zero, one = rng.choice([(48, 49), (46, 35), (45, 43), (95, 88), (97, 98), (111, 120)])
    msb = rng.random() < 0.5
    order = "most significant bit first" if msb else "least significant bit first"
    spec = (
        f"{rng.choice(_INTAKE)} For each byte, {op.desc}, then write its 8 bits, {order}, using {show_byte(zero)} for a "
        f"0 bit and {show_byte(one)} for a 1 bit, followed by '\\n'. Exit 0."
    )
    body = f"""\
{op.asm}    mov ecx, 8
.bit:
    {"shl" if msb else "shr"} al, 1
    mov dl, {zero}
    jnc .emit
    mov dl, {one}
.emit:
    mov {ly.out_cell}, dl
    inc {ly.s2}
    dec ecx
    jnz .bit
    mov {ly.out_cell}, 10
    inc {ly.s2}
"""

    def oracle(data: bytes) -> tuple[bytes, int]:
        out = bytearray()
        for b in data:
            bits = f"{op.fn(b):08b}"
            out += bytes(one if c == "1" else zero for c in (bits if msb else bits[::-1])) + b"\n"
        return bytes(out), 0

    return (
        f"{op.key}:{zero},{one}:{'msb' if msb else 'lsb'}",
        spec,
        "stdin bytes -> one 8-character line per byte, exit 0",
        expand_program(ly, body, per_byte=9),
        stream_tests(rng, oracle),
        _plan("Shift each bit out through the carry flag and pick its character.", ly.describe(s2="output length")),
    )


def _gen_neighbor_combine(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    how = rng.choice(["max", "min", "avg", "and", "or", "absdiff"])
    iv = rng.randint(0, 255)
    (op,) = draw_byte_ops(rng, 1)
    desc = {
        "max": "the larger of p and b",
        "min": "the smaller of p and b",
        "avg": "floor((p + b) / 2)",
        "and": "p AND b",
        "or": "p OR b",
        "absdiff": "|p - b|",
    }[how]
    combine = {
        "max": f"    cmp eax, {ly.d0}\n    cmovb eax, {ly.d0}\n",
        "min": f"    cmp eax, {ly.d0}\n    cmova eax, {ly.d0}\n",
        "avg": f"    add eax, {ly.d0}\n    shr eax, 1\n",
        "and": f"    and eax, {ly.d0}\n",
        "or": f"    or eax, {ly.d0}\n",
        "absdiff": f"    sub eax, {ly.d0}\n    jns .positive\n    neg eax\n.positive:\n",
    }[how]
    fn = {
        "max": max,
        "min": min,
        "avg": lambda p, b: (p + b) >> 1,
        "and": lambda p, b: p & b,
        "or": lambda p, b: p | b,
        "absdiff": lambda p, b: abs(p - b),
    }[how]
    spec = (
        f"{rng.choice(_INTAKE)} Let p be the previous input byte ({iv} before the first one). For each byte b compute "
        f"{desc}, then {op.desc}, and write it to stdout. Exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        return bytes(op.fn(fn(p, b)) for p, b in zip(bytes([iv]) + data, data, strict=False)), 0

    body = f"    mov {ly.d1}, eax\n{combine}    mov {ly.d0}, {ly.d1}\n{op.asm}"
    return (
        f"{how}:{iv}:{op.key}",
        spec,
        "stdin bytes -> combined bytes, exit 0",
        map_program(ly, body, init=set_reg(ly.d0, iv)),
        stream_tests(rng, oracle),
        _plan(
            "Keep the previous input byte in a register across chunks.", ly.describe(s0="previous byte", s1="saved b")
        ),
    )


def _gen_repeating_key(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    key = bytes(rng.randint(1, 255) for _ in range(rng.randint(2, 8)))
    how = rng.choice(["xor", "add", "sub"])
    verb = {"xor": "XOR b with k", "add": "add k to b modulo 256", "sub": "subtract k from b modulo 256"}[how]
    spec = (
        f"{rng.choice(_INTAKE)} Apply the repeating {len(key)}-byte key {key.hex(' ')} (hex): the byte b at offset i is "
        f"paired with k = key[i mod {len(key)}]; {verb}. Write the result to stdout and exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        return bytes(
            {"xor": b ^ k, "add": b + k & 255, "sub": b - k & 255}[how]
            for b, k in ((b, key[i % len(key)]) for i, b in enumerate(data))
        ), 0

    body = f"""\
    lea rdx, [rel _rodata]
    {how} al, byte [rdx + {ly.s0}]
    inc {ly.d0}
    cmp {ly.d0}, {len(key)}
    jb .store
    xor {ly.d0}, {ly.d0}
.store:
"""
    tail = f"_rodata: db {', '.join(str(b) for b in key)}\n"
    return (
        f"{how}:{key.hex()}",
        spec,
        "stdin bytes -> keyed bytes, exit 0",
        map_program(ly, body, init=set_reg(ly.d0, 0), tail=tail),
        stream_tests(rng, oracle),
        _plan("Index the key in .rodata with a counter that wraps, across chunks.", ly.describe(s0="key index")),
    )


def _gen_mode_switch(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (p,) = draw_byte_preds(rng, 1)
    f, g = draw_byte_ops(rng, 2)
    toggle = rng.random() < 0.5
    rule = "flips between modes A and B" if toggle else "switches to mode B for good"
    spec = (
        f"{rng.choice(_INTAKE)} Start in mode A. Each byte that is {p.desc} {rule} before it is processed. "
        f"In mode A, {f.desc}; in mode B, {g.desc}. Write every result to stdout and exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        out, mode = bytearray(), 0
        for b in data:
            if p.fn(b):
                mode = mode ^ 1 if toggle else 1
            out.append(g.fn(b) if mode else f.fn(b))
        return bytes(out), 0

    change = f"    xor {ly.d0}, 1\n" if toggle else f"    mov {ly.d0}, 1\n"
    body = (
        f"{p.asm('.same')}{change}.same:\n    test {ly.d0}, {ly.d0}\n    jnz .mode_b\n"
        f"{f.asm}    jmp .store\n.mode_b:\n{g.asm}.store:\n"
    )
    return (
        f"{p.key}:{f.key}:{g.key}:{'toggle' if toggle else 'latch'}",
        spec,
        "stdin bytes -> mode-dependent bytes, exit 0",
        map_program(ly, body, init=set_reg(ly.d0, 0)),
        stream_tests(rng, oracle, p.focus),
        _plan("Update a mode flag, then branch on it.", ly.describe(s0="mode flag")),
    )


def _split_lines(data: bytes) -> list[bytes]:
    lines = data.split(b"\n")
    return lines if lines[-1] else lines[:-1]


_LINE_SAMPLES = (
    b"",
    b"\n",
    b"one line\n",
    b"no newline at end",
    b"a\nbb\nccc\ndddd\n",
    b"\n\nx\n\ny",
    b"The Quick Brown Fox 123\njumps, over.\n\n  lazy dog 45!\n",
    b"0\n00\n000\n",
    b"UPPER\nlower\nMiXeD 99\n",
)


def _line_tests(rng: random.Random, oracle: Callable[[bytes], tuple[bytes, int]], focus: Iterable[int]) -> list[dict]:
    from_focus = bytes(b for b in focus if b != 10) or b"az"
    pool = from_focus * 3 + b"abc XYZ 019.,"
    made = [b"\n".join(bytes(rng.choice(pool) for _ in range(rng.randint(0, 24))) for _ in range(6)) for _ in range(3)]
    inputs = [*_LINE_SAMPLES, *(m + rng.choice([b"", b"\n"]) for m in made), b"q" * 270 + b"\n" + from_focus + b"\n"]
    return explicit_tests(oracle, inputs)


def _gen_line_fold(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (p,) = draw_byte_preds(rng, 1)
    how = rng.choice(["count", "sum", "xor"])
    c = rng.randint(0, 50)
    what = {"count": "the number of", "sum": "the sum of the values of", "xor": "the XOR of the values of"}[how]
    plus = f" plus {c}" if c else ""
    spec = (
        "Read text from stdin until EOF as lines ended by '\\n' (a non-empty last line may lack it). For each line print "
        f"{what} its bytes b where b is {p.desc}{plus}, in decimal followed by '\\n'. Exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        out = b""
        for line in _split_lines(data):
            acc = 0
            for b in filter(p.fn, line):
                acc = {"count": acc + 1, "sum": acc + b, "xor": acc ^ b}[how]
            out += _decimal(acc + c)
        return out, 0

    update = {"count": f"    inc {ly.s0}\n", "sum": f"    add {ly.s0}, rax\n", "xor": f"    xor {ly.s0}, rax\n"}[how]
    body = (
        f"    cmp al, 10\n    je .eol\n    mov {ly.d1}, 1\n{p.asm('.next')}{update}    jmp .next\n"
        ".eol:\n    call end_line\n"
    )
    end_line = (
        f"end_line:\n    lea rax, [{ly.s0} + {c}]\n    call print_u64\n"
        f"    xor {ly.d0}, {ly.d0}\n    xor {ly.d1}, {ly.d1}\n    ret\n"
    )
    asm = stream_program(
        ly,
        body,
        init=set_reg(ly.d0, 0) + set_reg(ly.d1, 0),
        finish=f"    test {ly.d1}, {ly.d1}\n    jz .done\n    call end_line\n.done:\n",
        tail=end_line + PRINT_U64,
    )
    return (
        f"{p.key}:{how}{c}",
        spec,
        "stdin lines -> one decimal per line, exit 0",
        asm,
        _line_tests(rng, oracle, p.focus),
        _plan("Accumulate until a newline, print and reset; print a pending last line at EOF.",
              ly.describe(s0="line accumulator", s1="line has bytes")),
    )  # fmt: skip


def _gen_line_select(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (p,) = draw_byte_preds(rng, 1)
    how = rng.choice(["at_least", "at_most", "none"])
    k = rng.randint(1, 5)
    rule = {
        "at_least": f"at least {k} of its bytes are each",
        "at_most": f"at most {k} of its bytes are each",
        "none": "none of its bytes is",
    }[how]
    drop = {
        "at_least": f"cmp {ly.d1}, {k}\n    jb",
        "at_most": f"cmp {ly.d1}, {k}\n    ja",
        "none": f"test {ly.d1}, {ly.d1}\n    jnz",
    }[how]
    spec = (
        "Read text from stdin until EOF as lines ended by '\\n' (a non-empty last line may lack it; a line has at most "
        f"500 bytes). Print, followed by '\\n', exactly those lines in which {rule} {p.desc}. Exit 0."
    )

    def keep(line: bytes) -> bool:
        hits = sum(map(p.fn, line))
        return {"at_least": hits >= k, "at_most": hits <= k, "none": hits == 0}[how]

    def oracle(data: bytes) -> tuple[bytes, int]:
        return b"".join(line + b"\n" for line in _split_lines(data) if keep(line)), 0

    store = f"byte [{ly.buf} + {ly.s0} + {ly.chunk}]"
    body = (
        f"    cmp al, 10\n    je .eol\n    mov {store}, al\n    inc {ly.s0}\n{p.asm('.next')}    inc {ly.d1}\n"
        "    jmp .next\n.eol:\n    call end_line\n"
    )
    end_line = f"""\
end_line:
    {drop} .drop
    mov {store}, 10
    lea rdx, [{ly.s0} + 1]
    lea rsi, [{ly.buf} + {ly.chunk}]
    mov edi, 1
    mov eax, 1
    syscall
.drop:
    xor {ly.d0}, {ly.d0}
    xor {ly.d1}, {ly.d1}
    ret
"""
    asm = stream_program(
        ly,
        body,
        init=set_reg(ly.d0, 0) + set_reg(ly.d1, 0),
        finish=f"    test {ly.s0}, {ly.s0}\n    jz .done\n    call end_line\n.done:\n",
        tail=end_line,
        scratch=512,
    )
    return (
        f"{p.key}:{how}{k if how != 'none' else ''}",
        spec,
        "stdin lines -> selected lines, exit 0",
        asm,
        _line_tests(rng, oracle, p.focus),
        _plan("Copy each line to a line buffer while counting matches; on newline write it or drop it.",
              ly.describe(s0="line length", s1="match count")),
    )  # fmt: skip


def _gen_uint_map_lines(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    how = rng.choice(["scale", "xor", "quotient", "remainder", "square", "distance"])
    a, c = rng.randint(2, 60), rng.randint(1, 500)
    n = ly.s0
    desc, asm_f, fn, key = {
        "scale": (f"{a} * n + {c}", f"    imul rax, {n}, {a}\n    add rax, {c}\n", lambda x: a * x + c, f"{a},{c}"),
        "xor": (f"n XOR {c}", f"    mov rax, {n}\n    xor rax, {c}\n", lambda x: x ^ c, f"{c}"),
        "quotient": (
            f"floor(n / {a})",
            f"    mov rax, {n}\n    xor edx, edx\n    mov ecx, {a}\n    div rcx\n",
            lambda x: x // a,
            f"{a}",
        ),
        "remainder": (
            f"n mod {c + 1}",
            f"    mov rax, {n}\n    xor edx, edx\n    mov ecx, {c + 1}\n    div rcx\n    mov rax, rdx\n",
            lambda x: x % (c + 1),
            f"{c + 1}",
        ),
        "square": (
            f"n * n + {c}",
            f"    mov rax, {n}\n    imul rax, rax\n    add rax, {c}\n",
            lambda x: x * x + c,
            f"{c}",
        ),
        "distance": (
            f"|n - {c}|",
            f"    mov rax, {n}\n    sub rax, {c}\n    jns .positive\n    neg rax\n.positive:\n",
            lambda x: abs(x - c),
            f"{c}",
        ),
    }[how]
    spec = (
        "Read stdin until EOF and treat every maximal run of ASCII digits as an unsigned decimal integer n. For each "
        f"one, in order, print {desc} in decimal followed by '\\n'. Exit 0."
    )
    return (
        f"{how}:{key}",
        spec,
        "stdin integers -> one decimal per integer, exit 0",
        uint_stream_program(ly, f"{asm_f}    call print_u64\n", tail=PRINT_U64),
        uint_list_tests(rng, lambda numbers: (b"".join(_decimal(fn(x)) for x in numbers), 0)),
        _plan("Accumulate digits; at each non-digit that ends a number, compute and print.",
              ly.describe(s0="n", s1="inside a number")),
    )  # fmt: skip


def _gen_uint_filter_reduce(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    cond = rng.choice(["even", "odd", "above", "below", "multiple"])
    k, m = rng.randint(5, 400), rng.randint(3, 19)
    how = rng.choice(["sum", "count", "max", "xor"])
    n = ly.s0
    desc, test, accept, key = {
        "even": ("even", f"    test {ly.d0}, 1\n    jnz .skip\n", lambda x: x % 2 == 0, "even"),
        "odd": ("odd", f"    test {ly.d0}, 1\n    jz .skip\n", lambda x: x % 2 == 1, "odd"),
        "above": (f"greater than {k}", f"    cmp {n}, {k}\n    jbe .skip\n", lambda x: x > k, f"gt{k}"),
        "below": (f"less than {k}", f"    cmp {n}, {k}\n    jae .skip\n", lambda x: x < k, f"lt{k}"),
        "multiple": (
            f"divisible by {m}",
            f"    mov rax, {n}\n    xor edx, edx\n    mov ecx, {m}\n    div rcx\n    test edx, edx\n    jnz .skip\n",
            lambda x: x % m == 0,
            f"mult{m}",
        ),
    }[cond]
    apply = {
        "sum": f"    add {ly.s2}, {n}\n",
        "count": f"    inc {ly.s2}\n",
        "max": f"    cmp {n}, {ly.s2}\n    cmova {ly.s2}, {n}\n",
        "xor": f"    xor {ly.s2}, {n}\n",
    }[how]
    start = rng.choice([0, rng.randint(1, 99)])
    what = {"sum": "their sum", "count": "how many there are", "max": "the largest of them", "xor": "their XOR"}[how]
    begin = {
        "sum": f" plus {start}",
        "count": f" plus {start}",
        "max": f" or {start} if larger",
        "xor": f" XOR {start}",
    }[how]
    spec = (
        "Read stdin until EOF and treat every maximal run of ASCII digits as an unsigned decimal integer. Among those "
        f"that are {desc}, compute {what} (0 if there are none){begin if start else ''}; {_TO_LINE}"
    )

    def oracle(numbers: list[int]) -> tuple[bytes, int]:
        acc = start
        for x in filter(accept, numbers):
            acc = {"sum": acc + x, "count": acc + 1, "max": max(acc, x), "xor": acc ^ x}[how]
        return _decimal(acc), 0

    return (
        f"{key}:{how}{start}",
        spec,
        "stdin integers -> decimal + \\n, exit 0",
        uint_stream_program(
            ly, f"{test}{apply}.skip:\n", init=set_reg(ly.d2, start), finish=_print_reg(ly.s2), tail=PRINT_U64
        ),
        uint_list_tests(rng, oracle),
        _plan("Parse each number, skip it if the test fails, fold the rest, print at EOF.",
              ly.describe(s0="n", s1="inside a number", s2="result")),
    )  # fmt: skip


_FIRST_UINT = (
    "Read stdin (at most 64 bytes) and let n be the first maximal run of ASCII digits as an unsigned decimal integer "
    "(0 if there is none)."
)


def _gen_digit_algorithm(rng: random.Random, variant: int) -> GenReturn:
    v = rng.choice(["rbx", "r12", "r13"])
    base = rng.randint(2, 16)
    how = rng.choice(["sum", "squares", "count", "largest", "reverse"])
    d = rng.randrange(base)
    c = rng.randint(0, 99)
    desc = {
        "sum": "the sum of its digits",
        "squares": "the sum of the squares of its digits",
        "count": f"the number of its digits equal to {d}",
        "largest": "its largest digit",
        "reverse": "the value of its digits read in reverse order in the same base",
    }[how]
    step = {
        "sum": "    add r14, rdx\n",
        "squares": "    imul rdx, rdx\n    add r14, rdx\n",
        "count": f"    cmp edx, {d}\n    jne .miss\n    inc r14\n.miss:\n",
        "largest": "    cmp rdx, r14\n    cmova r14, rdx\n",
        "reverse": f"    imul r14, r14, {base}\n    add r14, rdx\n",
    }[how]
    spec = (
        f"{_FIRST_UINT} Write n in base {base} without leading zeros (0 is the single digit 0) and compute {desc}. "
        f"Add {c}, {_TO_LINE}"
    )

    def oracle(n: int) -> tuple[bytes, int]:
        digits, x = [], n
        while True:
            digits.append(x % base)
            x //= base
            if not x:
                break
        value = {
            "sum": sum(digits),
            "squares": sum(x * x for x in digits),
            "count": digits.count(d),
            "largest": max(digits),
            "reverse": sum(x * base**i for i, x in enumerate(reversed(digits))),
        }[how]
        return _decimal(value + c), 0

    body = (
        f"    xor r14d, r14d\n.again:\n    mov rax, {v}\n    xor edx, edx\n    mov ecx, {base}\n    div rcx\n"
        f"    mov {v}, rax\n{step}    test {v}, {v}\n    jnz .again\n    lea rax, [r14 + {c}]\n    call print_u64\n"
    )
    return (
        f"b{base}:{how}{d if how == 'count' else ''}+{c}",
        spec,
        "stdin integer -> decimal + \\n, exit 0",
        first_uint_program(v, body),
        uint_tests(rng, oracle),
        _plan(f"Divide by {base} until zero, using each remainder as a digit.", f"{v}=n, rdx=digit, r14=result."),
    )


def _gen_recurrence_print(rng: random.Random, variant: int) -> GenReturn:
    v = rng.choice(["rbx", "r12", "r13"])
    cap = rng.randint(6, 24)
    x0, p, q = rng.randint(0, 200), rng.randint(1, 40), rng.randint(0, 200)
    mask = rng.choice([255, 1023, 4095, 65535])
    spec = (
        f"{_FIRST_UINT} Let x be {x0}. Print the first min(n, {cap}) terms of the sequence that starts at x and "
        f"continues with x -> ({p} * x + {q}) AND {mask}, each in decimal followed by '\\n'. Exit 0."
    )

    def oracle(n: int) -> tuple[bytes, int]:
        out, x = b"", x0
        for _ in range(min(n, cap)):
            out += _decimal(x)
            x = p * x + q & mask
        return out, 0

    body = f"""\
    cmp {v}, {cap}
    jbe .sized
    mov {r32(v)}, {cap}
.sized:
{set_reg("r14d", x0)}.term:
    test {v}, {v}
    jz .out
    mov eax, r14d
    call print_u64
    imul r14d, r14d, {p}
    add r14d, {q}
    and r14d, {mask}
    dec {v}
    jmp .term
.out:
"""
    return (
        f"{x0},{p},{q},{mask},{cap}",
        spec,
        "stdin integer -> sequence lines, exit 0",
        first_uint_program(v, body),
        uint_tests(rng, oracle),
        _plan("Clamp n, then print and advance the sequence n times.", f"{v}=terms left, r14=x."),
    )


def _gen_shape_print(rng: random.Random, variant: int) -> GenReturn:
    v = rng.choice(["rbx", "r12", "r13"])
    cap, width, char = rng.randint(4, 12), rng.randint(1, 4), rng.choice(b"#*@+oxX=%&.")
    grow = rng.random() < 0.5
    edge = rng.choice([None, 124, 62, 47, 91])
    count = f"{width} * r" if grow else f"{width} * (m - r + 1)"
    lead = f"the byte {show_byte(edge)} followed by " if edge else ""
    spec = (
        f"{_FIRST_UINT} Let m = min(n, {cap}). For each row r = 1..m print {lead}{count} copies of {show_byte(char)} and "
        "then '\\n'. Exit 0."
    )

    def oracle(n: int) -> tuple[bytes, int]:
        m = min(n, cap)
        start = bytes([edge]) if edge else b""
        return b"".join(
            start + bytes([char]) * (width * (r if grow else m - r + 1)) + b"\n" for r in range(1, m + 1)
        ), 0

    size = "    mov ecx, r14d\n" if grow else f"    mov ecx, {r32(v)}\n    sub ecx, r14d\n    inc ecx\n"
    scale = f"    imul ecx, ecx, {width}\n" if width > 1 else ""
    border = f"    mov byte [rdi], {edge}\n    inc rdi\n" if edge else ""
    body = f"""\
    cmp {v}, {cap}
    jbe .sized
    mov {r32(v)}, {cap}
.sized:
    xor r14d, r14d
.row:
    cmp r14, {v}
    jae .out
    inc r14d
    mov rdi, rsp
{border}{size}{scale}    mov al, {char}
    rep stosb
    mov byte [rdi], 10
    lea rdx, [rdi + 1]
    sub rdx, rsp
    mov rsi, rsp
    mov edi, 1
    mov eax, 1
    syscall
    jmp .row
.out:
"""
    return (
        f"{'grow' if grow else 'shrink'}:{cap},{width},{char},{edge}",
        spec,
        "stdin integer -> character rows, exit 0",
        first_uint_program(v, body, tail=""),
        uint_tests(rng, oracle, top=40),
        _plan(
            "Build each row with rep stosb in the stack buffer and write it.", f"{v}=m, r14=row, rdi=cursor, rcx=run."
        ),
    )


def _gen_walk_machine(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    right, left, up, down = rng.sample(list(b"NSEWUDLRxyzw+-<>^v"), 4)
    a, b, c, d = (rng.randint(1, 9) for _ in range(4))
    far = rng.random() < 0.5
    result = "max(|x|, |y|)" if far else "|x| + |y|"
    spec = (
        f"{rng.choice(_INTAKE)} A point starts at x = y = 0. {show_byte(right)} adds {a} to x, {show_byte(left)} "
        f"subtracts {b} from x, {show_byte(up)} adds {c} to y, {show_byte(down)} subtracts {d} from y, and any other "
        f"byte does nothing. At EOF compute {result}, {_TO_LINE}"
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        x = a * data.count(right) - b * data.count(left)
        y = c * data.count(up) - d * data.count(down)
        return _decimal(max(abs(x), abs(y)) if far else abs(x) + abs(y)), 0

    body = f"""\
    cmp al, {right}
    jne .not_right
    add {ly.s0}, {a}
.not_right:
    cmp al, {left}
    jne .not_left
    sub {ly.s0}, {b}
.not_left:
    cmp al, {up}
    jne .not_up
    add {ly.s1}, {c}
.not_up:
    cmp al, {down}
    jne .next
    sub {ly.s1}, {d}
"""
    merge = "    cmp rax, rcx\n    cmovb rax, rcx\n" if far else "    add rax, rcx\n"
    finish = (
        f"    mov rax, {ly.s0}\n    neg rax\n    cmovs rax, {ly.s0}\n"
        f"    mov rcx, {ly.s1}\n    neg rcx\n    cmovs rcx, {ly.s1}\n{merge}    call print_u64\n"
    )
    asm = stream_program(ly, body, init=set_reg(ly.d0, 0) + set_reg(ly.d1, 0), finish=finish, tail=PRINT_U64)
    letters = [right, left, up, down]
    walks = [bytes(rng.choice(letters) for _ in range(size)) for size in (1, 2, 3, 5, 8, 20, 60, 300)]
    inputs = [b"", b"\n", b"????", bytes(letters), bytes([right]) * 7 + b"\n", *walks, b" ".join(walks[:4])]
    return (
        f"{bytes(letters).hex()}:{a}{b}{c}{d}:{'max' if far else 'sum'}",
        spec,
        "stdin commands -> decimal + \\n, exit 0",
        asm,
        explicit_tests(oracle, inputs),
        _plan("Compare each byte with the four commands, update x or y, take absolute values at EOF.",
              ly.describe(s0="x", s1="y")),
    )  # fmt: skip


def _gen_histogram_query(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    lo = rng.choice([0, 0, 32, 48, 65, 97, rng.randint(1, 120)])
    hi = rng.choice([256, 128, rng.randint(lo + 20, 256)])
    k = rng.randint(1, 4)
    how = rng.choice(["at_least", "exactly", "odd", "highest", "mode"])
    scope = f"byte values v with {lo} <= v < {hi}"
    desc = {
        "at_least": f"how many {scope} occur at least {k} times",
        "exactly": f"how many {scope} occur exactly {k} times",
        "odd": f"how many {scope} occur an odd number of times",
        "highest": f"the highest occurrence count among {scope}",
        "mode": f"the smallest of the {scope} that occurs most often (0 if none of them occurs)",
    }[how]
    step = {
        "at_least": f"    cmp edx, {k}\n    jb .miss\n    inc eax\n.miss:\n",
        "exactly": f"    cmp edx, {k}\n    jne .miss\n    inc eax\n.miss:\n",
        "odd": "    and edx, 1\n    add eax, edx\n",
        "highest": "    cmp edx, eax\n    cmova eax, edx\n",
        "mode": "    cmp edx, esi\n    jbe .miss\n    mov esi, edx\n    mov eax, ecx\n.miss:\n",
    }[how]
    spec = f"{rng.choice(_INTAKE)} Compute {desc}; {_TO_LINE}"

    def oracle(data: bytes) -> tuple[bytes, int]:
        counts = [data.count(bytes([x])) for x in range(256)]
        window = counts[lo:hi]
        return _decimal(
            {
                "at_least": sum(x >= k for x in window),
                "exactly": sum(x == k for x in window),
                "odd": sum(x & 1 for x in window),
                "highest": max(window),
                "mode": lo + window.index(max(window)) if max(window) else 0,
            }[how]
        ), 0

    table = f"{ly.buf} + {ly.chunk}"
    start = "    xor eax, eax\n" + ("    xor esi, esi\n" if how == "mode" else "")
    finish = (
        f"{start}{set_reg('ecx', lo)}.scan:\n    mov edx, dword [{table} + rcx*4]\n{step}"
        f"    inc ecx\n    cmp ecx, {hi}\n    jb .scan\n    call print_u64\n"
    )
    asm = stream_program(
        ly,
        f"    inc dword [{table} + rax*4]\n",
        init=f"    lea rdi, [{table}]\n    xor eax, eax\n    mov ecx, 128\n    rep stosq\n",
        finish=finish,
        tail=PRINT_U64,
        scratch=1024,
    )
    return (
        f"{how}{k if how in ('at_least', 'exactly') else ''}:{lo}-{hi}",
        spec,
        "stdin bytes -> decimal + \\n, exit 0",
        asm,
        stream_tests(rng, oracle, range(max(lo, 33), min(hi, 100), 7)),
        _plan("Zero a 256-entry dword table, count every byte, then scan the table at EOF.", ly.describe()),
    )


def _gen_run_tokens(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (p,) = draw_byte_preds(rng, 1)
    how = rng.choice(["count", "longest", "squares"])
    k = rng.randint(1, 5)
    desc = {
        "count": f"how many of these runs have at least {k} bytes",
        "longest": "the length of the longest run (0 if there is none)",
        "squares": "the sum of the squares of the run lengths",
    }[how]

    def close(label: str) -> str:
        return {
            "count": f"    cmp {ly.d0}, {k}\n    jb {label}\n    inc {ly.s1}\n{label}:\n",
            "longest": f"    cmp {ly.s0}, {ly.s1}\n    cmova {ly.s1}, {ly.s0}\n",
            "squares": f"    imul {ly.s0}, {ly.s0}\n    add {ly.s1}, {ly.s0}\n",
        }[how]

    spec = (
        f"{rng.choice(_INTAKE)} Consider every maximal run of consecutive bytes that are each {p.desc}. Compute {desc}; "
        f"{_TO_LINE}"
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        marks = "".join("x" if p.fn(b) else " " for b in data)
        runs = [len(r) for r in marks.split()]
        return _decimal(
            {"count": sum(r >= k for r in runs), "longest": max(runs, default=0), "squares": sum(r * r for r in runs)}[
                how
            ]
        ), 0

    body = f"{p.asm('.gap')}    inc {ly.s0}\n    jmp .next\n.gap:\n{close('.short')}    xor {ly.d0}, {ly.d0}\n"
    asm = stream_program(
        ly,
        body,
        init=set_reg(ly.d0, 0) + set_reg(ly.d1, 0),
        finish=close(".last") + _print_reg(ly.s1),
        tail=PRINT_U64,
    )
    return (
        f"{p.key}:{how}{k if how == 'count' else ''}",
        spec,
        "stdin bytes -> decimal + \\n, exit 0",
        asm,
        stream_tests(rng, oracle, p.focus),
        _plan("Extend the current run on a match; on a miss and at EOF account for it.",
              ly.describe(s0="run length", s1="result")),
    )  # fmt: skip


def _gen_checksum_trailer(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (op,) = draw_byte_ops(rng, 1)
    steps = draw_fold_steps(rng, rng.choice([1, 2]))
    init = rng.randint(0, 9999)
    spec = (
        f"{rng.choice(_INTAKE)} Keep an unsigned 32-bit h that starts at {init}; for each input byte b, "
        f"{', then '.join(s.desc for s in steps)} (modulo 2^32). Also, for each byte, {op.desc} and write it to stdout. "
        "After the last byte print h in decimal followed by '\\n' and exit 0."
    )
    body = "".join(s.asm(ly.d0) for s in steps) + op.asm

    def oracle(data: bytes) -> tuple[bytes, int]:
        return bytes(map(op.fn, data)) + _decimal(fold_bytes(steps, init, data)), 0

    return (
        f"{init}:{'-'.join(s.key for s in steps)}:{op.key}",
        spec,
        "stdin bytes -> transformed bytes then checksum line, exit 0",
        map_program(
            ly,
            body,
            init=set_reg(ly.d0, init),
            finish=f"    mov eax, {ly.d0}\n    call print_u64\n",
            tail=PRINT_U64,
        ),
        stream_tests(rng, oracle),
        _plan(
            "Fold the original byte, transform and store it, write each chunk, print h at EOF.", ly.describe(s0="h")
        ),
    )


_WORDS = "alpha beta gamma delta left right north south open shut red green warm cold yes no big small".split()


def _gen_first_byte_message(rng: random.Random, variant: int) -> GenReturn:
    p, q = draw_byte_preds(rng, 2)
    words = rng.sample(_WORDS, 4)
    status = rng.randint(0, 99)
    spec = (
        f"Look at the first byte b of stdin. If b is {p.desc}, print '{words[0]}'; otherwise, if b is {q.desc}, print "
        f"'{words[1]}'; otherwise print '{words[2]}'. If stdin is empty print '{words[3]}'. End the output with '\\n' "
        f"and exit with status {status}."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        pick = 3 if not data else 0 if p.fn(data[0]) else 1 if q.fn(data[0]) else 2
        return f"{words[pick]}\n".encode(), status

    def say(pick: int) -> str:
        return f"    lea rsi, [rel msg{pick}]\n    mov edx, {len(words[pick]) + 1}\n"

    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 16
    xor eax, eax
    xor edi, edi
    mov rsi, rsp
    mov edx, 1
    syscall
    test rax, rax
    jle .empty
    movzx eax, byte [rsp]
{p.asm(".second")}{say(0)}    jmp .print
.second:
{q.asm(".third")}{say(1)}    jmp .print
.third:
{say(2)}    jmp .print
.empty:
{say(3)}.print:
    mov edi, 1
    mov eax, 1
    syscall
    mov edi, {status}
"""
        + _NASM_EXIT_EDI
        + "_rodata:\n"
        + "".join(f'msg{pick}: db "{word}", 10\n' for pick, word in enumerate(words))
    )
    firsts = dict.fromkeys([*p.focus, *q.focus, 65, 97, 48, 32, 10, 0, 255, 128])
    inputs = [b"", *(bytes([b & 255]) + b"tail\n" for b in firsts)][:16]
    return (
        f"{p.key}:{q.key}:{'-'.join(words)}:{status}",
        spec,
        f"first stdin byte -> one word + \\n, exit {status}",
        asm,
        explicit_tests(oracle, inputs),
        _plan(
            "Read one byte, branch to select a message in .rodata, write it.",
            "al=first byte, rsi=message, edx=length.",
        ),
    )


def _gen_index_of(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (p,) = draw_byte_preds(rng, 1)
    last = rng.random() < 0.5
    c = rng.randint(0, 30)
    spec = (
        f"{rng.choice(_INTAKE)} Find the 0-based offset of the {'last' if last else 'first'} byte that is {p.desc}, or the "
        f"total number of bytes if there is none. Add {c}, {_TO_LINE}"
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        hits = [i for i, b in enumerate(data) if p.fn(b)]
        return _decimal((hits[-1 if last else 0] if hits else len(data)) + c), 0

    first_only = "" if last else f"    test {ly.s1}, {ly.s1}\n    jns .miss\n"
    body = f"{p.asm('.miss')}{first_only}    mov {ly.s1}, {ly.s0}\n.miss:\n    inc {ly.s0}\n"
    finish = (
        f"    test {ly.s1}, {ly.s1}\n    jns .found\n    mov {ly.s1}, {ly.s0}\n.found:\n"
        f"    lea rax, [{ly.s1} + {c}]\n    call print_u64\n"
    )
    asm = stream_program(ly, body, init=set_reg(ly.d0, 0) + f"    mov {ly.s1}, -1\n", finish=finish, tail=PRINT_U64)
    return (
        f"{p.key}:{'last' if last else 'first'}+{c}",
        spec,
        "stdin bytes -> decimal offset + \\n, exit 0",
        asm,
        stream_tests(rng, oracle, p.focus),
        _plan(
            "Count offsets across chunks and remember the matching one.", ly.describe(s0="offset", s1="match or -1")
        ),
    )


# ---------------------------------------------------------------------------
# RL-only families: never in SFT, never in eval
# ---------------------------------------------------------------------------


def _gen_run_position(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    k, base = rng.randint(2, 10), rng.randint(48, 100)
    spec = (
        f"{rng.choice(_INTAKE)} Replace each byte with the byte {base} + (r mod {k}), where r counts how many bytes "
        "directly before it are equal to it without interruption. Write the result to stdout and exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        out, prev, r = bytearray(), -1, 0
        for b in data:
            r = r + 1 if b == prev else 0
            prev = b
            out.append(base + r % k)
        return bytes(out), 0

    body = f"""\
    cmp eax, {ly.d0}
    je .same
    mov {ly.d0}, eax
    xor {ly.d1}, {ly.d1}
.same:
    lea eax, [{ly.s1} + {base}]
    inc {ly.d1}
    cmp {ly.d1}, {k}
    jb .store
    xor {ly.d1}, {ly.d1}
.store:
"""
    tests = stream_tests(rng, oracle, (65, 65, 65, 66))
    return (
        f"{k},{base}",
        spec,
        "stdin bytes -> run-position bytes, exit 0",
        map_program(ly, body, init=set_reg(ly.d0, 256) + set_reg(ly.d1, 0)),
        tests,
        _plan("Compare with the previous byte and keep a wrapping run counter.", ly.describe(s0="previous", s1="r")),
    )


def _gen_uint_pair_reduce(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    how = rng.choice(["product", "distance", "xor"])
    c = rng.randint(0, 200)
    desc = {"product": "x * y", "distance": "|x - y|", "xor": "x XOR y"}[how]
    asm_f = {
        "product": f"    imul rax, {ly.s0}\n",
        "distance": f"    sub rax, {ly.s0}\n    jns .positive\n    neg rax\n.positive:\n",
        "xor": f"    xor rax, {ly.s0}\n",
    }[how]
    fn = {"product": lambda x, y: x * y, "distance": lambda x, y: abs(x - y), "xor": lambda x, y: x ^ y}[how]
    spec = (
        "Read stdin until EOF and treat every maximal run of ASCII digits as an unsigned decimal integer. Take them in "
        f"consecutive pairs (x, y), ignoring an unpaired last one, and add {desc} + {c} over all pairs; {_TO_LINE}"
    )

    def oracle(numbers: list[int]) -> tuple[bytes, int]:
        pairs = zip(numbers[::2], numbers[1::2], strict=False)
        return _decimal(sum(fn(x, y) + c for x, y in pairs)), 0

    on_number = f"""\
    xor r9d, 1
    jz .second
    mov r8, {ly.s0}
    jmp .fin
.second:
    mov rax, r8
{asm_f}    lea {ly.s2}, [{ly.s2} + rax + {c}]
.fin:
"""
    return (
        f"{how}{c}",
        spec,
        "stdin integers -> decimal + \\n, exit 0",
        uint_stream_program(
            ly, on_number, init=set_reg("r9d", 0) + set_reg(ly.d2, 0), finish=_print_reg(ly.s2), tail=PRINT_U64
        ),
        uint_list_tests(rng, oracle),
        _plan("Hold every first number in r8 and fold when the second arrives.", ly.describe(s0="n", s2="sum")),
    )


def _gen_class_map(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    letter, digit, space, other = rng.sample(list(b"ABCDLNOSWXYZ01245789.-#_*+"), 4)
    spec = (
        f"{rng.choice(_INTAKE)} Replace every ASCII letter with {show_byte(letter)}, every ASCII digit with "
        f"{show_byte(digit)}, every space or '\\n' with {show_byte(space)}, and any other byte with {show_byte(other)}. "
        "Write the result to stdout and exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        return bytes(
            letter if 65 <= b <= 90 or 97 <= b <= 122 else digit if 48 <= b <= 57 else space if b in b" \n" else other
            for b in data
        ), 0

    body = f"""\
    mov ecx, eax
    or cl, 32
    sub cl, 'a'
    cmp cl, 26
    jae .not_letter
    mov al, {letter}
    jmp .store
.not_letter:
    mov ecx, eax
    sub cl, '0'
    cmp cl, 10
    jae .not_digit
    mov al, {digit}
    jmp .store
.not_digit:
    cmp al, ' '
    je .space
    cmp al, 10
    je .space
    mov al, {other}
    jmp .store
.space:
    mov al, {space}
.store:
"""
    tests = stream_tests(rng, oracle, b"aZ09 \n@[`{/:")
    key = bytes([letter, digit, space, other]).hex()
    return (
        key,
        spec,
        "stdin bytes -> class codes, exit 0",
        map_program(ly, body),
        tests,
        _plan("Classify each byte with range checks and store the class code.", ly.describe()),
    )


def _gen_line_spread(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    how = rng.choice(["sub", "add", "xor"])
    c = rng.randint(0, 200)
    word = {"sub": "minus", "add": "plus", "xor": "XOR"}[how]
    spec = (
        "Read text from stdin until EOF as lines ended by '\\n' (a non-empty last line may lack it). For each line print "
        f"its largest byte {word} its smallest byte (0 for an empty line), plus {c}, in decimal followed by '\\n'. Exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        out = b""
        for line in _split_lines(data):
            hi, lo = (max(line), min(line)) if line else (0, 0)
            out += _decimal({"sub": hi - lo, "add": hi + lo, "xor": hi ^ lo}[how] + c)
        return out, 0

    body = f"""\
    cmp al, 10
    je .eol
    cmp eax, {ly.d0}
    cmova {ly.d0}, eax
    cmp eax, {ly.d1}
    cmovb {ly.d1}, eax
    mov {ly.d2}, 1
    jmp .next
.eol:
    call end_line
"""
    reset = set_reg(ly.d0, 0) + set_reg(ly.d1, 255) + set_reg(ly.d2, 0)
    end_line = (
        f"end_line:\n    xor eax, eax\n    test {ly.d2}, {ly.d2}\n    jz .show\n    mov eax, {ly.d0}\n"
        f"    {how} eax, {ly.d1}\n.show:\n    add eax, {c}\n    call print_u64\n{reset}    ret\n"
    )
    asm = stream_program(
        ly,
        body,
        init=reset,
        finish=f"    test {ly.d2}, {ly.d2}\n    jz .done\n    call end_line\n.done:\n",
        tail=end_line + PRINT_U64,
    )
    return (
        f"{how}{c}",
        spec,
        "stdin lines -> one decimal per line, exit 0",
        asm,
        _line_tests(rng, oracle, b"az09"),
        _plan("Track the largest and smallest byte of the line.", ly.describe(s0="max", s1="min", s2="non-empty")),
    )


def _gen_letter_balance(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    u, w = rng.randint(1, 30), rng.randint(1, 30)
    spec = (
        f"{rng.choice(_INTAKE)} A score starts at 0; every ASCII uppercase letter adds {u} to it and every ASCII "
        f"lowercase letter subtracts {w}. At EOF take the absolute value of the score, {_TO_LINE}"
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        return _decimal(abs(sum(u if 65 <= b <= 90 else -w if 97 <= b <= 122 else 0 for b in data))), 0

    body = f"""\
    mov ecx, eax
    sub cl, 'A'
    cmp cl, 26
    jae .not_upper
    add {ly.s0}, {u}
    jmp .next
.not_upper:
    sub al, 'a'
    cmp al, 26
    jae .next
    sub {ly.s0}, {w}
"""
    finish = f"    mov rax, {ly.s0}\n    neg rax\n    cmovs rax, {ly.s0}\n    call print_u64\n"
    asm = stream_program(ly, body, init=set_reg(ly.d0, 0), finish=finish, tail=PRINT_U64)
    return (
        f"{u},{w}",
        spec,
        "stdin bytes -> decimal + \\n, exit 0",
        asm,
        stream_tests(rng, oracle, b"aZzA@[`{"),
        _plan("Add or subtract by letter case, print the absolute score.", ly.describe(s0="score")),
    )


def _gen_masked_popcount(rng: random.Random, variant: int) -> GenReturn:
    v = rng.choice(["rbx", "r12", "r13"])
    mask, a, c = rng.randint(7, 8191), rng.randint(1, 50), rng.randint(0, 200)
    spec = f"{_FIRST_UINT} Count the 1 bits of n AND {mask}, multiply the count by {a}, add {c}, {_TO_LINE}"
    body = (
        f"    mov rax, {v}\n    and eax, {mask}\n    popcnt eax, eax\n    imul eax, eax, {a}\n    add eax, {c}\n"
        "    call print_u64\n"
    )
    return (
        f"{mask},{a},{c}",
        spec,
        "stdin integer -> decimal + \\n, exit 0",
        first_uint_program(v, body),
        uint_tests(rng, lambda n: (_decimal((n & mask).bit_count() * a + c), 0)),
        _plan("Mask, popcnt, scale and print.", f"{v}=n, eax=result."),
    )


def _gen_capped_count_exit(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (p,) = draw_byte_preds(rng, 1)
    cap = rng.randint(3, 250)
    spec = (
        f"{rng.choice(_INTAKE)} Count the bytes b where b is {p.desc}. Print nothing and exit with that count as the status, "
        f"or with {cap} if the count is larger."
    )
    finish = f"    mov edi, {cap}\n    cmp {ly.s0}, rdi\n    cmovb edi, {ly.d0}\n"
    asm = stream_program(
        ly, f"{p.asm('.next')}    inc {ly.s0}\n", init=set_reg(ly.d0, 0), finish=finish, exit_asm=_NASM_EXIT_EDI
    )
    return (
        f"{p.key}:{cap}",
        spec,
        "stdin bytes -> no output, exit code = capped count",
        asm,
        stream_tests(rng, lambda data: (b"", min(cap, sum(map(p.fn, data)))), p.focus),
        _plan("Count matches and clamp the count into edi.", ly.describe(s0="count")),
    )


def _gen_nibble_mix_hex(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    how = rng.choice(["add", "xor", "sub"])
    k = rng.randint(0, 15)
    upper = rng.random() < 0.5
    word = {"add": "plus", "xor": "XOR", "sub": "minus"}[how]
    spec = (
        f"{rng.choice(_INTAKE)} Replace each byte with one {'uppercase' if upper else 'lowercase'} hex digit: its low "
        f"nibble {word} its high nibble, plus {k}, modulo 16. Write the digits to stdout and exit 0."
    )
    alphabet = b"0123456789ABCDEF" if upper else b"0123456789abcdef"

    def oracle(data: bytes) -> tuple[bytes, int]:
        mix = {
            "add": lambda b: (b & 15) + (b >> 4),
            "xor": lambda b: (b & 15) ^ b >> 4,
            "sub": lambda b: (b & 15) - (b >> 4),
        }
        return bytes(alphabet[mix[how](b) + k & 15] for b in data), 0

    body = f"""\
    mov ecx, eax
    shr cl, 4
    and al, 15
    {how} al, cl
    add al, {k}
    and al, 15
    cmp al, 10
    jb .decimal
    add al, {7 if upper else 39}
.decimal:
    add al, '0'
"""
    return (
        f"{how}{k}{'U' if upper else 'l'}",
        spec,
        "stdin bytes -> hex digits, exit 0",
        map_program(ly, body),
        stream_tests(rng, oracle),
        _plan("Combine the nibbles and convert to a hex digit.", ly.describe()),
    )


# ---------------------------------------------------------------------------
# Held-out eval families: never in SFT, never in RL
# ---------------------------------------------------------------------------


def _gen_range_mirror(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    lo = rng.randint(20, 120)
    hi = rng.randint(lo + 8, 220)
    spec = (
        f"{rng.choice(_INTAKE)} Reflect every byte b with {lo} <= b <= {hi} inside that interval, so that {lo} and {hi} "
        f"trade places and in general b becomes {lo + hi} - b. Copy all other bytes. Write to stdout and exit 0."
    )
    body = f"    cmp al, {lo}\n    jb .store\n    cmp al, {hi}\n    ja .store\n    neg al\n    add al, {lo + hi & 255}\n.store:\n"
    return (
        f"{lo},{hi}",
        spec,
        "stdin bytes -> reflected bytes, exit 0",
        map_program(ly, body),
        stream_tests(
            rng, lambda data: (bytes(lo + hi - b if lo <= b <= hi else b for b in data), 0), (lo - 1, lo, hi, hi + 1)
        ),
        _plan("Range-check and reflect in place.", ly.describe()),
    )


def _gen_bit_pair_swap(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    i, j = sorted(rng.sample(range(8), 2))
    k = rng.randint(0, 255)
    also = f" and then flip the bits of 0x{k:02x}" if k else ""
    spec = (
        f"{rng.choice(_INTAKE)} In every byte exchange bit {i} with bit {j} (bit 0 is the least significant){also}. "
        "Write the result to stdout and exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        def swap(b: int) -> int:
            x = (b >> i ^ b >> j) & 1
            return b ^ (x << i | x << j) ^ k

        return bytes(map(swap, data)), 0

    body = (
        f"    mov ecx, eax\n    shr cl, {j - i}\n    xor cl, al\n    and cl, {1 << i}\n    xor al, cl\n"
        f"    shl cl, {j - i}\n    xor al, cl\n" + (f"    xor al, {k}\n" if k else "")
    )
    return (
        f"{i},{j},{k}",
        spec,
        "stdin bytes -> bit-swapped bytes, exit 0",
        map_program(ly, body),
        stream_tests(rng, oracle),
        _plan("Swap two bits with a masked XOR.", ly.describe()),
    )


def _gen_be_word_sum(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    init = rng.randint(0, 65535)
    spec = (
        f"{rng.choice(_INTAKE)} Interpret stdin as consecutive big-endian 16-bit words, padding an odd final byte with a "
        f"zero low byte. Add all words to {init} modulo 65536, {_TO_LINE}"
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        padded = data + b"\0" * (len(data) % 2)
        words = (padded[x] << 8 | padded[x + 1] for x in range(0, len(padded), 2))
        return _decimal((init + sum(words)) % 65536), 0

    body = f"    mov ecx, {ly.d1}\n    shl eax, cl\n    add {ly.d0}, eax\n    xor {ly.d1}, 8\n"
    finish = f"    mov eax, {ly.d0}\n    and eax, 0xffff\n"
    asm = stream_program(
        ly, body, init=set_reg(ly.d0, init) + set_reg(ly.d1, 8), finish=f"{finish}    call print_u64\n", tail=PRINT_U64
    )
    return (
        f"{init}",
        spec,
        "stdin bytes -> decimal + \\n, exit 0",
        asm,
        stream_tests(rng, oracle),
        _plan("Alternate the shift between 8 and 0.", ly.describe(s0="sum", s1="shift")),
    )


def _gen_longest_gap(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    char, c = rng.randint(32, 126), rng.randint(0, 40)
    spec = (
        f"{rng.choice(_INTAKE)} Among all pairs of successive occurrences of the byte {show_byte(char)}, find the largest "
        f"number of other bytes strictly between them (0 if it occurs fewer than twice). Add {c}, {_TO_LINE}"
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        at = [x for x, b in enumerate(data) if b == char]
        return _decimal(max((y - x - 1 for x, y in zip(at, at[1:], strict=False)), default=0) + c), 0

    body = f"""\
    cmp al, {char}
    je .hit
    test {ly.s0}, {ly.s0}
    js .next
    inc {ly.s0}
    jmp .next
.hit:
    cmp {ly.s0}, {ly.s1}
    cmovg {ly.s1}, {ly.s0}
    xor {ly.d0}, {ly.d0}
"""
    asm = stream_program(
        ly,
        body,
        init=f"    mov {ly.s0}, -1\n" + set_reg(ly.d1, 0),
        finish=f"    lea rax, [{ly.s1} + {c}]\n    call print_u64\n",
        tail=PRINT_U64,
    )
    pattern = bytes([char])
    made = [pattern.join(b"#" * rng.randint(0, 40) for _ in range(5)) for _ in range(3)]
    inputs = [b"", pattern, pattern * 2, b"??", pattern + b"???" + pattern, *made, pattern + b"~" * 300 + pattern]
    inputs += [b"plain text\n", bytes(range(256)), pattern * 3 + b"\n" + pattern]
    return (
        f"{char},{c}",
        spec,
        "stdin bytes -> decimal + \\n, exit 0",
        asm,
        explicit_tests(oracle, inputs),
        _plan("Count bytes since the last occurrence.", ly.describe(s0="gap or -1", s1="largest")),
    )


def _gen_multiples_sum(rng: random.Random, variant: int) -> GenReturn:
    v = rng.choice(["rbx", "r12", "r13"])
    a, b = rng.sample(range(2, 30), 2)
    spec = (
        f"{_FIRST_UINT} Let m = min(n, 3000). Add up every positive integer below m that is a multiple of {a} or of {b}; "
        f"{_TO_LINE}"
    )

    def oracle(n: int) -> tuple[bytes, int]:
        return _decimal(sum(x for x in range(1, min(n, 3000)) if x % a == 0 or x % b == 0)), 0

    body = f"""\
    cmp {v}, 3000
    jbe .sized
    mov {r32(v)}, 3000
.sized:
    xor r14d, r14d
    xor r15d, r15d
.again:
    inc r15d
    cmp r15, {v}
    jae .out
    mov eax, r15d
    xor edx, edx
    mov ecx, {a}
    div ecx
    test edx, edx
    jz .hit
    mov eax, r15d
    xor edx, edx
    mov ecx, {b}
    div ecx
    test edx, edx
    jnz .again
.hit:
    add r14, r15
    jmp .again
.out:
    mov rax, r14
    call print_u64
"""
    return (
        f"{a},{b}",
        spec,
        "stdin integer -> decimal + \\n, exit 0",
        first_uint_program(v, body),
        uint_tests(rng, oracle),
        _plan("Test every candidate below m.", f"{v}=m, r15=candidate, r14=sum."),
    )


def _gen_int_log_base(rng: random.Random, variant: int) -> GenReturn:
    v = rng.choice(["rbx", "r12", "r13"])
    a, w, c = rng.randint(2, 12), rng.randint(1, 40), rng.randint(0, 100)
    spec = f"{_FIRST_UINT} Let k be the largest integer with {a}^k <= n (k = 0 when n is 0). Compute {w} * k + {c}, {_TO_LINE}"

    def oracle(n: int) -> tuple[bytes, int]:
        k = 0
        while a ** (k + 1) <= n:
            k += 1
        return _decimal(w * k + c), 0

    body = f"""\
    xor r14d, r14d
    mov r15d, {a}
.again:
    cmp r15, {v}
    ja .out
    inc r14d
    imul r15, r15, {a}
    jmp .again
.out:
    imul rax, r14, {w}
    add rax, {c}
    call print_u64
"""
    return (
        f"{a},{w},{c}",
        spec,
        "stdin integer -> decimal + \\n, exit 0",
        first_uint_program(v, body),
        uint_tests(rng, oracle),
        _plan("Multiply a power until it exceeds n.", f"{v}=n, r15=power, r14=k."),
    )


def _gen_uint_pair_spread(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    a, b = rng.randint(1, 60), rng.randint(1, 60)
    spec = (
        "Read stdin until EOF and let x and y be the first two maximal runs of ASCII digits as unsigned decimal integers "
        f"(a missing one is 0; ignore later ones). Compute {a} * |x - y| + {b} * min(x, y), {_TO_LINE}"
    )

    def oracle(numbers: list[int]) -> tuple[bytes, int]:
        x, y = (*numbers, 0, 0)[:2]
        return _decimal(a * abs(x - y) + b * min(x, y)), 0

    on_number = f"""\
    inc r8d
    cmp r8d, 1
    jne .later
    mov r9, {ly.s0}
.later:
    cmp r8d, 2
    jne .fin
    mov r10, {ly.s0}
.fin:
"""
    finish = f"""\
    mov rcx, r10
    mov rax, r9
    sub rax, r10
    jns .ordered
    neg rax
    mov rcx, r9
.ordered:
    imul rax, rax, {a}
    imul rcx, rcx, {b}
    add rax, rcx
    call print_u64
"""
    init = set_reg("r8d", 0) + set_reg("r9d", 0) + set_reg("r10d", 0)
    return (
        f"{a},{b}",
        spec,
        "stdin integers -> decimal + \\n, exit 0",
        uint_stream_program(ly, on_number, init=init, finish=finish, tail=PRINT_U64),
        uint_list_tests(rng, oracle),
        _plan("Keep the first two numbers.", ly.describe(s0="n")),
    )


def _gen_class_weight_score(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    vowel, digit, other = rng.sample(range(1, 60), 3)
    spec = (
        f"{rng.choice(_INTAKE)} Each ASCII vowel (a, e, i, o, u in either case) scores {vowel}, each ASCII digit scores "
        f"{digit}, and any other byte scores {other}. Add up the scores, {_TO_LINE}"
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        return _decimal(sum(vowel if b in b"aeiouAEIOU" else digit if 48 <= b <= 57 else other for b in data)), 0

    checks = "".join(f"    cmp cl, '{c}'\n    je .vowel\n" for c in "aeiou")
    body = f"""\
    mov ecx, eax
    or cl, 32
{checks}    sub al, '0'
    cmp al, 10
    jae .other
    add {ly.s0}, {digit}
    jmp .next
.vowel:
    add {ly.s0}, {vowel}
    jmp .next
.other:
    add {ly.s0}, {other}
"""
    asm = stream_program(ly, body, init=set_reg(ly.d0, 0), finish=_print_reg(ly.s0), tail=PRINT_U64)
    return (
        f"{vowel},{digit},{other}",
        spec,
        "stdin bytes -> decimal + \\n, exit 0",
        asm,
        stream_tests(rng, oracle, b"aeIOu0459xyz"),
        _plan("Classify each byte and add its weight.", ly.describe(s0="score")),
    )


def _gen_bracket_wrap(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    (p,) = draw_byte_preds(rng, 1, ["digit", "upper", "lower", "either", "equal"])
    left, right = rng.sample(list(b"[](){}<>|/*_~!"), 2)
    spec = (
        f"{rng.choice(_INTAKE)} Surround each byte that is {p.desc} with {show_byte(left)} before it and "
        f"{show_byte(right)} after it; copy all other bytes as they are. Write to stdout and exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        return b"".join(bytes([left, b, right]) if p.fn(b) else bytes([b]) for b in data), 0

    def put(source: str) -> str:
        return f"    mov {ly.out_cell}, {source}\n    inc {ly.s2}\n"

    body = f"{p.asm('.plain')}{put(str(left))}{put('al')}{put(str(right))}    jmp .next\n.plain:\n{put('al')}"
    return (
        f"{p.key}:{left},{right}",
        spec,
        "stdin bytes -> bracketed bytes, exit 0",
        expand_program(ly, body, per_byte=3),
        stream_tests(rng, oracle, p.focus),
        _plan("Emit one or three bytes.", ly.describe(s2="output length")),
    )


def _gen_unary_run_decode(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    char, w = rng.choice([c for c in range(33, 127) if c not in b"'\\"]), rng.randint(1, 40)
    times = f"{w} times its length" if w > 1 else "its length"
    spec = (
        f"{rng.choice(_INTAKE)} For every maximal run of the byte {show_byte(char)}, in order, print {times} in decimal "
        "followed by '\\n'; all other bytes only separate runs. Exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        return b"".join(_decimal(w * len(m)) for m in re.findall(re.escape(bytes([char])) + b"+", data)), 0

    body = f"    cmp al, {char}\n    jne .gap\n    inc {ly.s0}\n    jmp .next\n.gap:\n    call end_run\n"
    end_run = (
        f"end_run:\n    test {ly.s0}, {ly.s0}\n    jz .none\n    imul rax, {ly.s0}, {w}\n    call print_u64\n"
        f"    xor {ly.d0}, {ly.d0}\n.none:\n    ret\n"
    )
    asm = stream_program(ly, body, init=set_reg(ly.d0, 0), finish="    call end_run\n", tail=end_run + PRINT_U64)
    mark = bytes([char])
    made = [b" ".join(mark * rng.randint(0, 9) for _ in range(6)) for _ in range(4)]
    inputs = [b"", mark, b"\n", mark * 5, b" " + mark + b" " + mark * 2 + b"\n", *made, mark * 260 + b" " + mark * 2]
    inputs += [bytes(range(32, 127)), b"Hello, World!\n"]
    return (
        f"{char},{w}",
        spec,
        "stdin bytes -> one decimal per run, exit 0",
        asm,
        explicit_tests(oracle, inputs),
        _plan("Count a run, print it when it ends.", ly.describe(s0="run length")),
    )


def _gen_running_extreme(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    high = rng.random() < 0.5
    k = rng.randint(0, 255)
    then = f", XOR it with 0x{k:02x}" if k else ""
    spec = (
        f"{rng.choice(_INTAKE)} For each byte compute the {'largest' if high else 'smallest'} byte seen so far, that byte "
        f"included{then}, and write it to stdout. Exit 0."
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        best = max if high else min
        return bytes(best(data[: x + 1]) ^ k for x in range(len(data))), 0

    body = (
        f"    cmp eax, {ly.d0}\n    {'cmova' if high else 'cmovb'} {ly.d0}, eax\n    mov eax, {ly.d0}\n"
        + (f"    xor al, {k}\n" if k else "")
    )  # fmt: skip
    return (
        f"{'max' if high else 'min'}{k}",
        spec,
        "stdin bytes -> running extreme, exit 0",
        map_program(ly, body, init=set_reg(ly.d0, 0 if high else 255)),
        stream_tests(rng, oracle),
        _plan("Keep the extreme in a register.", ly.describe(s0="extreme")),
    )


def _gen_threshold_crossings(rng: random.Random, variant: int) -> GenReturn:
    ly = draw_layout(rng)
    t, w = rng.randint(34, 120), rng.randint(1, 30)
    times = f"{w} times the number" if w > 1 else "the number"
    spec = (
        f"{rng.choice(_INTAKE)} Compute {times} of adjacent byte pairs in which exactly one of the two bytes is at least "
        f"{t}; {_TO_LINE}"
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        return _decimal(w * sum((x >= t) != (y >= t) for x, y in zip(data, data[1:], strict=False))), 0

    body = f"""\
    xor ecx, ecx
    cmp al, {t}
    setae cl
    cmp {ly.d0}, 2
    je .first
    cmp ecx, {ly.d0}
    je .first
    inc {ly.s1}
.first:
    mov {ly.d0}, ecx
"""
    asm = stream_program(
        ly,
        body,
        init=set_reg(ly.d0, 2) + set_reg(ly.d1, 0),
        finish=f"    imul rax, {ly.s1}, {w}\n    call print_u64\n",
        tail=PRINT_U64,
    )
    return (
        f"{t},{w}",
        spec,
        "stdin bytes -> decimal + \\n, exit 0",
        asm,
        stream_tests(rng, oracle, (t - 1, t, t + 1)),
        _plan("Remember which side the last byte was on.", ly.describe(s0="last side", s1="crossings")),
    )


def _gen_modpow(rng: random.Random, variant: int) -> GenReturn:
    v = rng.choice(["rbx", "r12", "r13"])
    a, m = rng.randint(2, 250), rng.randint(100, 65521)
    spec = f"{_FIRST_UINT} Let e = min(n, 6000). Compute {a} to the power e modulo {m}, {_TO_LINE}"
    body = f"""\
    cmp {v}, 6000
    jbe .sized
    mov {r32(v)}, 6000
.sized:
    mov r14d, 1
.again:
    test {v}, {v}
    jz .out
    imul eax, r14d, {a}
    xor edx, edx
    mov ecx, {m}
    div ecx
    mov r14d, edx
    dec {v}
    jmp .again
.out:
    mov rax, r14
    call print_u64
"""
    return (
        f"{a},{m}",
        spec,
        "stdin integer -> decimal + \\n, exit 0",
        first_uint_program(v, body),
        uint_tests(rng, lambda n: (_decimal(pow(a, min(n, 6000), m)), 0)),
        _plan("Multiply and reduce e times.", f"{v}=e, r14=power."),
    )


def _gen_tail_bytes(rng: random.Random, variant: int) -> GenReturn:
    k = rng.randint(2, 200)
    spec = (
        f"Stdin holds at most 512 bytes. Read all of it, then write only its last {k} bytes to stdout (all of them if "
        "there are fewer) and exit 0."
    )
    asm = (
        _NASM_HEADER
        + """\
    sub rsp, 512
    xor ebx, ebx
.fill:
    mov edx, 512
    sub edx, ebx
    jz .full
    lea rsi, [rsp + rbx]
    xor edi, edi
    xor eax, eax
    syscall
    test rax, rax
    jle .full
    add rbx, rax
    jmp .fill
.full:
"""
        + f"    mov edx, {k}\n    cmp rbx, rdx\n    cmovb rdx, rbx\n    lea rsi, [rsp + rbx]\n    sub rsi, rdx\n"
        + "    mov edi, 1\n    mov eax, 1\n    syscall\n"
        + _NASM_EXIT_ZERO
    )
    return (
        f"{k}",
        spec,
        "stdin bytes -> last bytes, exit 0",
        asm,
        stream_tests(rng, lambda data: (data[-k:], 0)),
        _plan("Fill a buffer to EOF, then write its tail.", "rbx=total bytes, rdx=tail length, rsi=tail start."),
    )


SFT_FAMILIES_V3: tuple[tuple[str, Callable[..., tuple]], ...] = (
    ("map_chain", _gen_map_chain),
    ("three_way_map", _gen_three_way_map),
    ("filter_pair", _gen_filter_pair),
    ("conditional_reduce", _gen_conditional_reduce),
    ("mix_fold32", _gen_mix_fold32),
    ("exit_code_fold", _gen_exit_code_fold),
    ("dual_counter", _gen_dual_counter),
    ("expand_pair", _gen_expand_pair),
    ("repeat_if", _gen_repeat_if),
    ("decimal_list", _gen_decimal_list),
    ("bit_string", _gen_bit_string),
    ("neighbor_combine", _gen_neighbor_combine),
    ("repeating_key", _gen_repeating_key),
    ("mode_switch", _gen_mode_switch),
    ("line_fold", _gen_line_fold),
    ("line_select", _gen_line_select),
    ("uint_map_lines", _gen_uint_map_lines),
    ("uint_filter_reduce", _gen_uint_filter_reduce),
    ("digit_algorithm", _gen_digit_algorithm),
    ("recurrence_print", _gen_recurrence_print),
    ("shape_print", _gen_shape_print),
    ("walk_machine", _gen_walk_machine),
    ("histogram_query", _gen_histogram_query),
    ("run_tokens", _gen_run_tokens),
    ("checksum_trailer", _gen_checksum_trailer),
    ("first_byte_message", _gen_first_byte_message),
    ("index_of", _gen_index_of),
)

RL_ONLY_FAMILIES: tuple[tuple[str, Callable[..., tuple]], ...] = (
    ("run_position", _gen_run_position),
    ("uint_pair_reduce", _gen_uint_pair_reduce),
    ("class_map", _gen_class_map),
    ("line_spread", _gen_line_spread),
    ("letter_balance", _gen_letter_balance),
    ("masked_popcount", _gen_masked_popcount),
    ("capped_count_exit", _gen_capped_count_exit),
    ("nibble_mix_hex", _gen_nibble_mix_hex),
)

# Step 1c families that cannot be held out: the first two are special cases of SFT families, and the third never fits
# the V3 size limit.
_NOT_HELD_OUT = frozenset({"rot_xor_stream", "count_byte_range", "two_uint_affine_mod"})

EVAL_ONLY_FAMILIES: tuple[tuple[str, Callable[..., tuple]], ...] = (
    *((name, fn) for name, fn in STEP1C_PROCEDURAL_FAMILIES if name not in _NOT_HELD_OUT),
    ("range_mirror", _gen_range_mirror),
    ("bit_pair_swap", _gen_bit_pair_swap),
    ("be_word_sum", _gen_be_word_sum),
    ("longest_gap", _gen_longest_gap),
    ("multiples_sum", _gen_multiples_sum),
    ("int_log_base", _gen_int_log_base),
    ("uint_pair_spread", _gen_uint_pair_spread),
    ("class_weight_score", _gen_class_weight_score),
    ("bracket_wrap", _gen_bracket_wrap),
    ("unary_run_decode", _gen_unary_run_decode),
    ("running_extreme", _gen_running_extreme),
    ("threshold_crossings", _gen_threshold_crossings),
    ("modpow", _gen_modpow),
    ("tail_bytes", _gen_tail_bytes),
)

SFT_FAMILIES: tuple[tuple[str, Callable[..., tuple]], ...] = (
    *PROCEDURAL_FAMILIES,
    *STAGE2C_PROCEDURAL_FAMILIES,
    *SFT_FAMILIES_V3,
)


def family_capacity(generator: Callable[..., tuple], *, draws: int = 200) -> int:
    """Number of distinct parameterizations among `draws` samples."""
    return len({generator(random.Random(draw * 7919 + 5), draw)[0] for draw in range(draws)})


def has_informative_tests(tests: list[dict[str, Any]]) -> bool:
    """Whether a program with one fixed outcome would fail at least 30% of `tests`."""
    ((_, most),) = Counter((t["stdout_b64"], t["exit_code"]) for t in tests).most_common(1)
    return most <= 0.7 * len(tests)


def generate_v3_tasks(
    families: Iterable[tuple[str, Callable[..., tuple]]],
    *,
    split: str,
    seed_range: tuple[int, int],
    per_family: int,
    ood_family: bool,
    used_params: set[tuple[str, str]],
    origin: str = "procedural",
) -> list[dict[str, Any]]:
    """Generate up to `per_family` new tasks of each family, adding every (family, params) pair to `used_params`.

    Each family draws from its own slice of `seed_range`; one that runs out of new, informatively tested parameters
    stops early.
    """
    families = list(families)
    lo, hi = seed_range
    slice_size = (hi - lo) // len(families)
    tasks: list[dict[str, Any]] = []
    for index, (name, generator) in enumerate(families):
        made = repeats = 0
        for seed in range(lo + index * slice_size, lo + (index + 1) * slice_size):
            if made >= per_family or repeats >= _EXHAUSTED_AFTER:
                break
            rng = random.Random(seed * 104729 + 43)
            params, spec, io_contract, source, tests, *plan = generator(rng, seed)
            if (name, params) in used_params or not has_informative_tests(tests):
                repeats += 1
                continue
            repeats = 0
            made += 1
            used_params.add((name, params))
            tasks.append(
                {
                    "task_id": f"v3_{split}_{seed:07d}",
                    "split": split,
                    "origin": origin,
                    "family": name,
                    "ood_family": ood_family,
                    "seed_idx": seed,
                    "params_key": f"{name}:{params}",
                    "title": f"{name} ({params})",
                    "spec": spec,
                    "io_contract": io_contract,
                    "language": "nasm",
                    "source": source,
                    "tests": tests,
                    **({"cot_plan": plan[0]} if plan else {}),
                }
            )
    return tasks


def interleave_by_family(tasks: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reorder `tasks` so that every prefix spreads over as many families as possible."""
    seen: Counter[str] = Counter()
    ranked = []
    for task in tasks:
        ranked.append((seen[task["family"]], task))
        seen[task["family"]] += 1
    return [task for _, task in sorted(ranked, key=lambda pair: pair[0])]


def generate_fresh_v3_tasks(
    count: int, *, seed: int = SEED_RANGE_V3_FRESH[0], forbidden_param_keys: set[tuple[str, str]] | None = None
) -> list[dict[str, Any]]:
    """Generate `count` unseen held-out-family tasks from `seed` on, all inside SEED_RANGE_V3_FRESH."""
    lo, hi = SEED_RANGE_V3_FRESH
    if not lo <= seed < hi:
        raise ValueError(f"fresh seed {seed} outside SEED_RANGE_V3_FRESH [{lo}, {hi})")
    per_family = -(-count // len(EVAL_ONLY_FAMILIES))
    tasks = generate_v3_tasks(
        EVAL_ONLY_FAMILIES,
        split="fresh",
        seed_range=(seed, hi),
        per_family=per_family,
        ood_family=True,
        used_params=set(forbidden_param_keys or ()),
    )
    fresh = interleave_by_family(tasks)[:count]
    if len(fresh) < count:
        raise RuntimeError(f"generated {len(fresh)} < {count} fresh tasks; pass another seed")
    return fresh


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fresh held-out Task A items as JSONL.")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=SEED_RANGE_V3_FRESH[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = generate_fresh_v3_tasks(args.count, seed=args.seed)
    args.out.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")


if __name__ == "__main__":
    main()
