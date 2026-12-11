"""10 high-cardinality OOD procedural Task A (x86-64 ELF64) NASM generators + Step 1c fresh CLI."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Callable

from binary_writing.task_a_procedural import (
    PROCEDURAL_FAMILIES,
    SEED_RANGE_STEP1C_EVAL,
    SEED_RANGE_STEP1C_FRESH,
    SEED_RANGE_STEP1C_RL,
    _NASM_EXIT_ZERO,
    _NASM_HEADER,
    _NASM_PRINT_U64_NL,
    _make_tests,
    _read_all_stdin_chunked_loop,
    _stream_inputs,
)

# Four unsaturated Step 1b procedural families with enough parameter space for Step 1c ID slices.
_UNSATURATED_STEP1B_FAMILY_NAMES = (
    "byte_filter",
    "byte_replace",
    "count_matching_bytes",
    "parse_uint_linear_mod",
)
_UNSATURATED_STEP1B_FAMILIES: list[tuple[str, Callable[[random.Random, int], tuple[str, str, str, str, list[dict]]]]] = [
    (name, fn) for name, fn in PROCEDURAL_FAMILIES if name in _UNSATURATED_STEP1B_FAMILY_NAMES
]


def _chunk_stream_xform_asm(body_asm: str, *, pre_loop_asm: str = "") -> str:
    """Wrap a per-byte [rbx+r13] chunk transform in a 256B read/write loop."""
    return (
        _NASM_HEADER
        + pre_loop_asm
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
.xform:
{body_asm}
    inc r13
    cmp r13, r12
    jl .xform
    mov rdx, r12
    mov rsi, rbx
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 256
"""
        + _NASM_EXIT_ZERO
    )


def _chunk_aggregate_u64_asm(body_asm: str, *, pre_loop_asm: str, finish_asm: str) -> str:
    """Wrap a per-byte [rbx+r13] accumulator in a 256B read loop and print a uint64 result."""
    return (
        _NASM_HEADER
        + pre_loop_asm
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
.acc:
{body_asm}
    inc r13
    cmp r13, r12
    jl .acc
    jmp .r_read
.done:
    add rsp, 256
{finish_asm}
    call print_u64_nl
"""
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_U64_NL
    )


def _distinct_outcomes(tests: list[dict[str, Any]]) -> int:
    return len({(t["stdout_b64"], t["exit_code"]) for t in tests})


# ---------------------------------------------------------------------------
# 10 High-Cardinality OOD Procedural Families for Step 1c
# ---------------------------------------------------------------------------


def _gen_affine_byte_stream(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    a = rng.randrange(3, 252, 2)
    c = rng.randint(0, 255)
    params_key = f"a={a},c={c}"
    spec = (
        f"Read raw bytes from stdin until EOF, map each byte b to ({a} * b + {c}) mod 256, "
        "write the transformed bytes to stdout, and exit with code 0."
    )
    if variant % 2 == 1:
        spec = (
            f"Stream stdin byte-by-byte through the affine bijection y = ({a}*x + {c}) & 0xff, "
            "emit every transformed byte to stdout, and exit 0."
        )
    asm = _chunk_stream_xform_asm(
        f"""\
    movzx eax, byte [rbx + r13]
    imul eax, eax, {a}
    add eax, {c}
    mov byte [rbx + r13], al"""
    )
    oracle = lambda data: (bytes(((a * b + c) & 0xFF) for b in data), 0)
    return params_key, spec, "stdin bytes -> affine mod-256 bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_rot_xor_stream(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    direction = rng.choice(["rol", "ror"])
    rot = rng.randint(1, 7)
    key = rng.randint(1, 255)
    order = rng.choice(["rot_then_xor", "xor_then_rot"])
    params_key = f"dir={direction},rot={rot},key={key},order={order}"
    dir_word = "left" if direction == "rol" else "right"

    if order == "rot_then_xor":
        op_desc = f"rotate each byte {dir_word} by {rot} bits (8-bit rotation), then XOR with 0x{key:02x} ({key})"
        body = f"""\
    mov al, byte [rbx + r13]
    {direction} al, {rot}
    xor al, {key}
    mov byte [rbx + r13], al"""
    else:
        op_desc = f"XOR each byte with 0x{key:02x} ({key}), then rotate the result {dir_word} by {rot} bits (8-bit rotation)"
        body = f"""\
    mov al, byte [rbx + r13]
    xor al, {key}
    {direction} al, {rot}
    mov byte [rbx + r13], al"""

    spec = f"Read bytes from stdin until EOF, {op_desc}, write the output bytes to stdout, and exit 0."
    asm = _chunk_stream_xform_asm(body)

    def _rot8(x: int) -> int:
        if direction == "rol":
            return ((x << rot) | (x >> (8 - rot))) & 0xFF
        return ((x >> rot) | (x << (8 - rot))) & 0xFF

    def oracle(data: bytes) -> tuple[bytes, int]:
        if order == "rot_then_xor":
            return bytes(_rot8(b) ^ key for b in data), 0
        return bytes(_rot8(b ^ key) for b in data), 0

    return params_key, spec, "stdin bytes -> rotated+XORed bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_running_state_cipher(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    iv = rng.randint(0, 255)
    step = rng.randint(1, 255)
    mode = rng.choice(["xor", "add"])
    params_key = f"iv={iv},step={step},mode={mode}"
    combine = "XOR each byte b with state" if mode == "xor" else "compute (b + state) mod 256 for each byte b"
    spec = (
        f"Initialize an 8-bit state register s = {iv} (0x{iv:02x}). For each byte b read from stdin "
        f"in stream order, {combine}, write the resulting byte to stdout, and update s = (s + {step}) mod 256. "
        "Exit with status 0 at EOF."
    )
    combine_op = "xor eax, r14d" if mode == "xor" else "add eax, r14d"
    asm = _chunk_stream_xform_asm(
        f"""\
    movzx eax, byte [rbx + r13]
    {combine_op}
    mov byte [rbx + r13], al
    add r14d, {step}
    and r14d, 0xff""",
        pre_loop_asm=f"    mov r14d, {iv}\n",
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        s = iv
        out = bytearray()
        for b in data:
            out.append((b ^ s) if mode == "xor" else ((b + s) & 0xFF))
            s = (s + step) & 0xFF
        return bytes(out), 0

    return params_key, spec, "stdin bytes -> running-state stream bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_byte_clamp_range(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    lo = rng.randint(1, 220)
    hi = rng.randint(lo + 6, 254)
    params_key = f"lo={lo},hi={hi}"
    spec = (
        f"Read raw unsigned bytes from stdin until EOF, clamp every byte b into the inclusive range "
        f"[{lo}, {hi}] (bytes < {lo} become {lo}, bytes > {hi} become {hi}), write all clamped bytes to stdout, "
        "and exit 0."
    )
    asm = _chunk_stream_xform_asm(
        f"""\
    mov al, byte [rbx + r13]
    cmp al, {lo}
    jae .chk_hi
    mov al, {lo}
    jmp .store
.chk_hi:
    cmp al, {hi}
    jbe .store
    mov al, {hi}
.store:
    mov byte [rbx + r13], al"""
    )
    oracle = lambda data: (bytes(min(hi, max(lo, b)) for b in data), 0)
    inputs = _stream_inputs(rng)[:-1] + [
        bytes([0, max(0, lo - 1), lo, (lo + hi) // 2, hi, min(255, hi + 1), 255]) * 3,
    ]
    return params_key, spec, "stdin bytes -> clamped bytes, exit 0", asm, _make_tests(oracle, inputs)


def _gen_two_byte_swap(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    a, b, c, d = sorted(rng.sample(range(33, 127), 4))
    if variant % 2 == 1:
        b, c = c, b
    params_key = f"a={a},b={b},c={c},d={d}"

    def _desc_ch(val: int) -> str:
        ch = chr(val)
        return f"0x{val:02x} ('{ch}')" if ch not in ("'", "\\") else f"0x{val:02x} (ASCII {val})"

    spec = (
        f"Read bytes from stdin until EOF and perform two independent bidirectional byte swaps: "
        f"swap {_desc_ch(a)} <-> {_desc_ch(b)} and swap {_desc_ch(c)} <-> {_desc_ch(d)}. "
        "Leave all other bytes unchanged, write the result to stdout, and exit 0."
    )
    asm = _chunk_stream_xform_asm(
        f"""\
    mov al, byte [rbx + r13]
    cmp al, {a}
    jne .chk_b
    mov al, {b}
    jmp .store
.chk_b:
    cmp al, {b}
    jne .chk_c
    mov al, {a}
    jmp .store
.chk_c:
    cmp al, {c}
    jne .chk_d
    mov al, {d}
    jmp .store
.chk_d:
    cmp al, {d}
    jne .store
    mov al, {c}
.store:
    mov byte [rbx + r13], al"""
    )
    trans = {a: b, b: a, c: d, d: c}
    oracle = lambda data: (bytes(trans.get(x, x) for x in data), 0)
    inputs = [
        b"",
        bytes([a]),
        bytes([b, c, d]),
        bytes([a, b, c, d, 10]),
        bytes([a, a, b, 32, c, d, d, 10]),
        b"Hello, World!\n" + bytes([a, b, c, d]) + b"\n",
        bytes(range(32, 127)) + b"\n",
        bytes([a, 65, b, 66, c, 67, d, 10]) * 5,
        b"\x00\x01\xff" + bytes([a, b, c, d]),
        bytes(rng.choice([a, b, c, d, 65, 66, 10]) for _ in range(90)),
        b"Z" * 255 + bytes([a, c, b, d]) + b"Y" * 40,
        bytes(rng.randrange(32, 127) for _ in range(140)) + b"\n",
    ]
    return params_key, spec, "stdin bytes -> swapped bytes, exit 0", asm, _make_tests(oracle, inputs)


def _gen_poly_rolling_hash_mod(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    modulus = rng.randint(17, 65521)
    base = rng.randint(3, 251)
    init = rng.randint(0, modulus - 1)
    params_key = f"init={init},base={base},mod={modulus}"
    spec = (
        f"Compute a polynomial rolling hash over all raw stdin bytes: start with h = {init}, "
        f"and for each byte b in stream order update h = (h * {base} + b) mod {modulus}. "
        "At EOF, print the final unsigned decimal value of h followed by '\\n' and exit 0."
    )
    asm = _chunk_aggregate_u64_asm(
        f"""\
    movzx ecx, byte [rbx + r13]
    imul rax, r14, {base}
    add rax, rcx
    xor edx, edx
    div r15
    mov r14, rdx""",
        pre_loop_asm=f"    mov r14d, {init}\n    mov r15d, {modulus}\n",
        finish_asm="    mov rax, r14",
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        h = init
        for b in data:
            h = (h * base + b) % modulus
        return f"{h}\n".encode(), 0

    return params_key, spec, "stdin bytes -> decimal rolling hash + \\n, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_count_byte_range(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mode = rng.choice(["range", "mask"])
    if mode == "range":
        lo = rng.randint(0, 220)
        hi = rng.randint(lo + 3, 254)
        params_key = f"mode=range,lo={lo},hi={hi}"
        spec = (
            f"Read all raw bytes from stdin until EOF, count how many bytes b satisfy {lo} <= b <= {hi} "
            "(unsigned inclusive range), print the decimal count followed by '\\n', and exit 0."
        )
        body = f"""\
    mov al, byte [rbx + r13]
    cmp al, {lo}
    jb .skip
    cmp al, {hi}
    ja .skip
    inc r14
.skip:"""
        pred = lambda b: lo <= b <= hi
        edge = bytes([max(0, lo - 1), lo, (lo + hi) // 2, hi, min(255, hi + 1)]) * 4
    else:
        mask = rng.randint(1, 255)
        val = rng.randint(0, 255) & mask
        params_key = f"mode=mask,mask={mask},val={val}"
        spec = (
            f"Read all raw bytes from stdin until EOF, count how many bytes b satisfy "
            f"(b & 0x{mask:02x}) == 0x{val:02x}, print the decimal count followed by '\\n', and exit 0."
        )
        body = f"""\
    mov al, byte [rbx + r13]
    and al, {mask}
    cmp al, {val}
    jne .skip
    inc r14
.skip:"""
        pred = lambda b: (b & mask) == val
        edge = bytes([(val ^ 0xFF) & 0xFF, val, val | (mask ^ 0xFF), 0, 255]) * 4

    asm = _chunk_aggregate_u64_asm(
        body,
        pre_loop_asm="    xor r14d, r14d\n",
        finish_asm="    mov rax, r14",
    )
    oracle = lambda data: (f"{sum(1 for b in data if pred(b))}\n".encode(), 0)
    inputs = _stream_inputs(rng)[:-1] + [edge]
    return params_key, spec, "stdin bytes -> decimal matching byte count + \\n, exit 0", asm, _make_tests(oracle, inputs)


def _gen_stride_select_or_drop(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    k = rng.randint(2, 15)
    rem = rng.randint(0, k - 1)
    mode = rng.choice(["keep", "drop"])
    xor_mask = rng.randint(0, 31)
    params_key = f"k={k},rem={rem},mode={mode},mask={xor_mask}"

    action = (
        f"keep ONLY bytes whose 0-based stream index i satisfies i mod {k} == {rem}"
        if mode == "keep"
        else f"drop bytes whose 0-based stream index i satisfies i mod {k} == {rem} and keep all other bytes"
    )
    mask_clause = f", then XOR each emitted byte with {xor_mask} (0x{xor_mask:02x})" if xor_mask > 0 else ""
    spec = (
        f"Read raw bytes from stdin until EOF, {action}{mask_clause}, write the resulting byte stream to stdout, "
        "and exit 0."
    )

    branch_instr = "jne .next_pos" if mode == "keep" else "je .next_pos"
    xor_line = f"    xor al, {xor_mask}\n" if xor_mask > 0 else ""
    asm = (
        _NASM_HEADER
        + "    xor r14d, r14d\n"
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
    xor r15d, r15d
.sloop:
    mov al, byte [rbx + r13]
    cmp r14d, {rem}
    {branch_instr}
{xor_line}    mov byte [rbx + r15], al
    inc r15
.next_pos:
    inc r14d
    cmp r14d, {k}
    jl .no_wrap
    xor r14d, r14d
.no_wrap:
    inc r13
    cmp r13, r12
    jl .sloop
    test r15, r15
    jz .r_read
    mov rdx, r15
    mov rsi, rbx
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 256
"""
        + _NASM_EXIT_ZERO
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        out = bytearray()
        for idx, b in enumerate(data):
            cond = (idx % k) == rem
            if (mode == "keep" and cond) or (mode == "drop" and not cond):
                out.append(b ^ xor_mask)
        return bytes(out), 0

    return params_key, spec, "stdin bytes -> stride-filtered bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_two_uint_affine_mod(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    a = rng.randint(1, 31)
    b = rng.randint(1, 31)
    c = rng.randint(0, 99)
    modulus = rng.randint(11, 9997)
    params_key = f"a={a},b={b},c={c},mod={modulus}"
    spec = (
        "Read stdin until EOF and extract the first two contiguous runs of ASCII decimal digits ('0'-'9') "
        "as unsigned integers x and y (missing integers default to 0; any third or later numbers are ignored). "
        f"Compute ({a} * x + {b} * y + {c}) mod {modulus}, print the decimal result followed by '\\n', and exit 0."
    )
    asm = (
        _NASM_HEADER
        + """\
    xor r14d, r14d
    xor r15d, r15d
    xor ebp, ebp
"""
        + _read_all_stdin_chunked_loop(".r", ".done")
        + """\
.ploop:
    movzx eax, byte [rbx + r13]
    sub eax, '0'
    cmp eax, 9
    ja .not_digit
    cmp ebp, 0
    je .start_first
    cmp ebp, 1
    je .acc_first
    cmp ebp, 2
    je .start_second
    cmp ebp, 3
    je .acc_second
    jmp .next_ch
.start_first:
    mov ebp, 1
.acc_first:
    imul r14, r14, 10
    add r14, rax
    jmp .next_ch
.start_second:
    mov ebp, 3
.acc_second:
    imul r15, r15, 10
    add r15, rax
    jmp .next_ch
.not_digit:
    cmp ebp, 1
    jne .chk_s3
    mov ebp, 2
    jmp .next_ch
.chk_s3:
    cmp ebp, 3
    jne .next_ch
    mov ebp, 4
.next_ch:
    inc r13
    cmp r13, r12
    jl .ploop
    jmp .r_read
.done:
    add rsp, 256
"""
        + f"""\
    imul rax, r14, {a}
    imul rcx, r15, {b}
    add rax, rcx
    add rax, {c}
    xor edx, edx
    mov r8d, {modulus}
    div r8
    mov rax, rdx
    call print_u64_nl
"""
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_U64_NL
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        matches = list(re.finditer(rb"[0-9]+", data))
        x = int(matches[0].group(0)) if len(matches) >= 1 else 0
        y = int(matches[1].group(0)) if len(matches) >= 2 else 0
        res = (a * x + b * y + c) % modulus
        return f"{res}\n".encode(), 0

    inputs = [
        b"",
        b"no digits here\n",
        b"0 0\n",
        b"7\n",
        b"  42 , 99  \n",
        b"x=123 y=456 z=789\n",
        b"10000\n20000\n",
        f"{rng.randint(1, 50000)} {rng.randint(1, 50000)}\n".encode(),
        f"hdr:{rng.randint(10, 999)}/{rng.randint(10, 999)}/end".encode(),
        b"00005   00017   999\n",
        b"a" * 254 + b"12345 " + b"b" * 20 + b"67890\n",
        b" ".join(str(rng.randint(1, 900)).encode() for _ in range(8)) + b"\n",
    ]
    return params_key, spec, "stdin 2 uints -> decimal (a*x+b*y+c)%M + \\n, exit 0", asm, _make_tests(oracle, inputs)


def _gen_bigram_count(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    c1 = rng.randint(33, 126)
    c2 = rng.randint(33, 126)
    params_key = f"c1={c1},c2={c2}"

    def _fmt(val: int) -> str:
        ch = chr(val)
        return f"0x{val:02x} ('{ch}')" if ch not in ("'", "\\") else f"0x{val:02x} (ASCII {val})"

    spec = (
        f"Read raw bytes from stdin until EOF and count all overlapping 2-byte occurrences (positions i >= 0 "
        f"where byte[i] == {_fmt(c1)} and byte[i+1] == {_fmt(c2)}). "
        "Print the unsigned decimal count followed by '\\n' and exit 0."
    )
    asm = _chunk_aggregate_u64_asm(
        f"""\
    movzx eax, byte [rbx + r13]
    cmp r14d, {c1}
    jne .upd
    cmp eax, {c2}
    jne .upd
    inc r15
.upd:
    mov r14d, eax""",
        pre_loop_asm="    mov r14d, 0x100\n    xor r15d, r15d\n",
        finish_asm="    mov rax, r15",
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        cnt = sum(1 for i in range(len(data) - 1) if data[i] == c1 and data[i + 1] == c2)
        return f"{cnt}\n".encode(), 0

    pair = bytes([c1, c2])
    inputs = [
        b"",
        bytes([c1]),
        bytes([c2]),
        pair,
        pair * 3,
        bytes([c1, c1, c2, c2, c1, c2]),
        b"hello world\n" + pair + b" end\n",
        b"A" * 255 + pair + b"B" * 25,  # spans 256B read chunk boundary!
        bytes([c1, 32, c2, c1, c2, c1, c2, 10]),
        bytes(rng.choice([c1, c2, 65, 66, 10]) for _ in range(120)),
        (pair + b"x") * 15,
        bytes(range(32, 127)) + pair * 2 + b"\n",
    ]
    return params_key, spec, "stdin bytes -> decimal bigram count + \\n, exit 0", asm, _make_tests(oracle, inputs)


STEP1C_PROCEDURAL_FAMILIES: list[tuple[str, Callable[[random.Random, int], tuple[str, str, str, str, list[dict]]]]] = [
    ("affine_byte_stream", _gen_affine_byte_stream),
    ("rot_xor_stream", _gen_rot_xor_stream),
    ("running_state_cipher", _gen_running_state_cipher),
    ("byte_clamp_range", _gen_byte_clamp_range),
    ("two_byte_swap", _gen_two_byte_swap),
    ("poly_rolling_hash_mod", _gen_poly_rolling_hash_mod),
    ("count_byte_range", _gen_count_byte_range),
    ("stride_select_or_drop", _gen_stride_select_or_drop),
    ("two_uint_affine_mod", _gen_two_uint_affine_mod),
    ("bigram_count", _gen_bigram_count),
]


def _draw_from_pool(
    pool: list[tuple[str, Callable[[random.Random, int], tuple[str, str, str, str, list[dict]]]]],
    *,
    split: str,
    count: int,
    lo: int,
    hi: int,
    seed_cursor: int,
    ood_flag: bool,
    seen_params: set[tuple[str, str]],
    require_all_families: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Generate `count` unique parameterized procedural tasks in [lo, hi) starting at `seed_cursor`."""
    if count == 0:
        return [], seed_cursor

    tasks: list[dict[str, Any]] = []
    n_fam = len(pool)
    attempts = 0
    max_attempts = max(count * 40, 2000)

    while len(tasks) < count and attempts < max_attempts:
        seed_idx = lo + seed_cursor
        if seed_idx >= hi:
            raise RuntimeError(f"Exhausted procedural seed range [{lo}, {hi}) for split={split}")

        fam_name, gen_fn = pool[attempts % n_fam]
        attempts += 1
        seed_cursor += 1

        rng = random.Random(seed_idx * 104729 + 17)
        params_key, spec, io_contract, asm, tests = gen_fn(rng, attempts)
        p_pair = (fam_name, params_key)
        if p_pair in seen_params:
            continue
        if _distinct_outcomes(tests) < 2:
            continue
        seen_params.add(p_pair)

        tasks.append(
            {
                "task_id": f"proc_s1c_{split}_{seed_idx:06d}",
                "split": split,
                "origin": "procedural",
                "family": fam_name,
                "ood_family": ood_flag,
                "seed_idx": seed_idx,
                "params_key": f"{fam_name}:{params_key}",
                "title": f"{fam_name} ({params_key})",
                "spec": spec,
                "io_contract": io_contract,
                "language": "nasm",
                "source": asm,
                "tests": tests,
            }
        )

    if len(tasks) < count:
        raise RuntimeError(
            f"Generated {len(tasks)} < {count} procedural tasks for split={split} (ood={ood_flag})"
        )
    if require_all_families:
        present = {t["family"] for t in tasks}
        missing = [name for name, _ in pool if name not in present]
        if missing:
            raise RuntimeError(f"Missing families in split={split}: {missing}")
    return tasks, seed_cursor


def generate_step1c_procedural_tasks(
    split: str,
    count: int,
    *,
    ood_fraction: float = 0.70,
    seed_offset: int = 0,
    forbidden_param_keys: set[tuple[str, str]] | None = None,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    """Generate Step 1c procedural tasks strictly inside the split's reserved seed range."""
    if split == "eval":
        lo, hi = SEED_RANGE_STEP1C_EVAL
    elif split == "rl":
        lo, hi = SEED_RANGE_STEP1C_RL
    elif split == "fresh":
        lo, hi = SEED_RANGE_STEP1C_FRESH
        ood_fraction = 1.0
    else:
        raise ValueError(f"Unsupported Step 1c split {split!r}; expected 'eval', 'rl', or 'fresh'")

    if not (0.0 <= ood_fraction <= 1.0):
        raise ValueError(f"ood_fraction must be in [0, 1], got {ood_fraction}")

    seen_params: set[tuple[str, str]] = set(forbidden_param_keys or set())
    n_ood = round(count * ood_fraction)
    n_id = count - n_ood

    ood_tasks, cursor = _draw_from_pool(
        STEP1C_PROCEDURAL_FAMILIES,
        split=split,
        count=n_ood,
        lo=lo,
        hi=hi,
        seed_cursor=seed_offset,
        ood_flag=True,
        seen_params=seen_params,
        require_all_families=smoke and n_ood >= len(STEP1C_PROCEDURAL_FAMILIES),
    )
    id_tasks, _ = _draw_from_pool(
        _UNSATURATED_STEP1B_FAMILIES,
        split=split,
        count=n_id,
        lo=lo,
        hi=hi,
        seed_cursor=cursor,
        ood_flag=False,
        seen_params=seen_params,
        require_all_families=False,
    )
    return ood_tasks + id_tasks


def generate_fresh_eval_tasks(
    count: int,
    *,
    seed: int = SEED_RANGE_STEP1C_FRESH[0],
    forbidden_param_keys: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Generate fresh unseen Task A procedural items in SEED_RANGE_STEP1C_FRESH for contamination audits."""
    lo, hi = SEED_RANGE_STEP1C_FRESH
    if not (lo <= seed < hi):
        raise ValueError(f"Fresh seed {seed} outside SEED_RANGE_STEP1C_FRESH [{lo}, {hi})")
    return generate_step1c_procedural_tasks(
        "fresh",
        count,
        ood_fraction=1.0,
        seed_offset=seed - lo,
        forbidden_param_keys=forbidden_param_keys,
        smoke=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fresh unseen Step 1c Task A items (JSONL).")
    parser.add_argument("--count", type=int, default=20, help="Number of fresh tasks to generate.")
    parser.add_argument("--seed", type=int, default=SEED_RANGE_STEP1C_FRESH[0], help="Start seed in [500000, 1000000).")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSONL path (defaults to stdout).")
    args = parser.parse_args()

    tasks = generate_fresh_eval_tasks(args.count, seed=args.seed)
    lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + ("\n" if tasks else "")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(lines, encoding="utf-8")
    else:
        print(lines, end="")


if __name__ == "__main__":
    main()
