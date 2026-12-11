"""32 high-cardinality compositional & algorithmic NASM Task A generators for Stage 2c (seeds [1_000_000, 2_000_000))."""

from __future__ import annotations

import random
import re
from typing import Any, Callable

from binary_writing.task_a_procedural import (
    _NASM_EXIT_EDI,
    _NASM_EXIT_ZERO,
    _NASM_HEADER,
    _NASM_PRINT_HEX_NL,
    _NASM_PRINT_U64_NL,
    _make_tests,
    _read_all_stdin_chunked_loop,
    _stream_inputs,
    _text_inputs,
)

# Strictly non-overlapping with Step 1b [0, 100_000) and Step 1c [100_000, 1_000_000).
SEED_RANGE_STAGE2C_TRAIN = (1_000_000, 1_900_000)
SEED_RANGE_STAGE2C_VAL = (1_900_000, 2_000_000)

GenReturn = tuple[str, str, str, str, list[dict[str, Any]], dict[str, str]]
GenFn = Callable[[random.Random, int], GenReturn]


def _fmt_ch(val: int) -> str:
    ch = chr(val)
    if 33 <= val <= 126 and ch not in ("'", "\\", '"'):
        return f"0x{val:02x} ('{ch}')"
    if val == 32:
        return "0x20 (space)"
    if val == 9:
        return "0x09 (tab)"
    if val == 10:
        return "0x0a ('\\n')"
    return f"0x{val:02x} ({val})"


def _chunk_xform_asm(body_asm: str, *, pre_loop_asm: str = "") -> str:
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


def _chunk_agg_u64_asm(body_asm: str, *, pre_loop_asm: str, finish_asm: str) -> str:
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


def _uint_inputs(rng: random.Random, *, max_val: int = 100000) -> list[bytes]:
    return [
        b"",
        b"0\n",
        b"1\n",
        b"7\n",
        b"42\n",
        b"  12345  \n",
        b"val=999 end\n",
        f"{rng.randint(2, min(50, max_val))}\n".encode(),
        f"{rng.randint(10, min(500, max_val))}\n".encode(),
        f"prefix {rng.randint(100, max_val)} extra 99\n".encode(),
        f"000{rng.randint(1, min(999, max_val))}\n".encode(),
        b"no digits here\n",
    ]


def _multi_uint_inputs(rng: random.Random) -> list[bytes]:
    return [
        b"",
        b"none\n",
        b"0\n",
        b"5\n",
        b"1 2 3 4 5\n",
        b"10,20,30,40\n",
        b"  100   25   7  \n",
        b"a=12 b=34 c=56 d=78\n",
        f"{rng.randint(1, 500)} {rng.randint(1, 500)} {rng.randint(1, 500)}\n".encode(),
        b"\n".join(str(rng.randint(0, 999)).encode() for _ in range(12)) + b"\n",
        b"x" * 253 + b"123 456 789\n",
        b" ".join(str(rng.randint(1, 2000)).encode() for _ in range(16)) + b"\n",
    ]


# ---------------------------------------------------------------------------
# 1. Compositional 2-Stage Byte Pipeline
# ---------------------------------------------------------------------------

def _gen_compose_byte_pipeline(rng: random.Random, variant: int) -> GenReturn:
    ops = ["xor", "add", "sub", "not", "swap_nib", "and_mask", "or_mask"]
    op1 = rng.choice(ops)
    op2_choices = [o for o in ops if o != op1 and not ({op1, o} == {"add", "sub"})]
    op2 = rng.choice(op2_choices)

    def _mk_op(op: str) -> tuple[str, str, str, Callable[[int], int]]:
        if op == "xor":
            k = rng.randint(1, 254)
            return f"xor({k})", f"XOR with 0x{k:02x} ({k})", f"    xor al, {k}", lambda b, k=k: b ^ k
        if op == "add":
            k = rng.randint(1, 250)
            return f"add({k})", f"add {k} mod 256", f"    add al, {k}", lambda b, k=k: (b + k) & 0xFF
        if op == "sub":
            k = rng.randint(1, 250)
            return f"sub({k})", f"subtract {k} mod 256", f"    sub al, {k}", lambda b, k=k: (b - k) & 0xFF
        if op == "not":
            return "not", "bitwise-NOT (~b & 0xff)", "    not al", lambda b: (~b) & 0xFF
        if op == "swap_nib":
            return "swap_nib", "swap high and low 4-bit nibbles", "    rol al, 4", lambda b: ((b << 4) | (b >> 4)) & 0xFF
        if op == "and_mask":
            m = rng.choice([0x7F, 0xFE, 0xFC, 0xF0, 0x0F, 0xDF, 0xEF, 0x3F, 0x55, 0xAA, 0x7E, 0xBD])
            return f"and({m})", f"bitwise-AND with 0x{m:02x}", f"    and al, {m}", lambda b, m=m: b & m
        m = rng.choice([0x01, 0x03, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x05, 0x12])
        return f"or({m})", f"bitwise-OR with 0x{m:02x}", f"    or al, {m}", lambda b, m=m: b | m

    k1, d1, a1, f1 = _mk_op(op1)
    k2, d2, a2, f2 = _mk_op(op2)
    params_key = f"{k1}->{k2}"
    spec = (
        f"Read raw bytes from stdin until EOF. For each byte, first {d1}, then {d2}. "
        "Write all transformed bytes to stdout and exit 0."
    )
    asm = _chunk_xform_asm(f"    mov al, byte [rbx + r13]\n{a1}\n{a2}\n    mov byte [rbx + r13], al")
    oracle = lambda data: (bytes(f2(f1(b)) for b in data), 0)
    plan = {
        "algorithm_plan": (
            f"Stream stdin in 256-byte stack chunks via read(0). For each byte in the chunk, load into al, "
            f"{d1}, then {d2}, store back in place, write the chunk via write(1), and exit 0 on EOF."
        ),
        "register_map": "rbx=256B stack buffer at rsp, r12=bytes read, r13=loop index, al=current byte.",
    }
    return params_key, spec, "stdin bytes -> 2-stage transformed bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 2. Conditional Per-Byte Transform
# ---------------------------------------------------------------------------

def _gen_cond_byte_transform(rng: random.Random, variant: int) -> GenReturn:
    pred_kind = rng.choice(["lt", "ge", "even", "odd", "digit", "lower", "upper", "bit_set"])
    thresh = rng.randint(40, 180)
    bit_mask = 1 << rng.randint(0, 7)
    op_kind = rng.choice(["xor", "add", "const"])
    k1 = rng.randint(1, 127)
    const_val = rng.randint(33, 126)

    if pred_kind == "lt":
        pk_p = f"lt({thresh})"
        p_desc = f"unsigned value < {thresh}"
        p_asm = f"    cmp al, {thresh}\n    jae .else_br"
        p_fn = lambda b: b < thresh
    elif pred_kind == "ge":
        pk_p = f"ge({thresh})"
        p_desc = f"unsigned value >= {thresh}"
        p_asm = f"    cmp al, {thresh}\n    jb .else_br"
        p_fn = lambda b: b >= thresh
    elif pred_kind == "even":
        pk_p = "even"
        p_desc = "is even ((b & 1) == 0)"
        p_asm = "    test al, 1\n    jnz .else_br"
        p_fn = lambda b: (b & 1) == 0
    elif pred_kind == "odd":
        pk_p = "odd"
        p_desc = "is odd ((b & 1) == 1)"
        p_asm = "    test al, 1\n    jz .else_br"
        p_fn = lambda b: (b & 1) == 1
    elif pred_kind == "digit":
        pk_p = "digit"
        p_desc = "is an ASCII digit ('0'-'9')"
        p_asm = "    cmp al, '0'\n    jb .else_br\n    cmp al, '9'\n    ja .else_br"
        p_fn = lambda b: 48 <= b <= 57
    elif pred_kind == "lower":
        pk_p = "lower"
        p_desc = "is an ASCII lowercase letter ('a'-'z')"
        p_asm = "    cmp al, 'a'\n    jb .else_br\n    cmp al, 'z'\n    ja .else_br"
        p_fn = lambda b: 97 <= b <= 122
    elif pred_kind == "upper":
        pk_p = "upper"
        p_desc = "is an ASCII uppercase letter ('A'-'Z')"
        p_asm = "    cmp al, 'A'\n    jb .else_br\n    cmp al, 'Z'\n    ja .else_br"
        p_fn = lambda b: 65 <= b <= 90
    else:
        pk_p = f"bit(0x{bit_mask:02x})"
        p_desc = f"has bit mask 0x{bit_mask:02x} set ((b & 0x{bit_mask:02x}) != 0)"
        p_asm = f"    test al, {bit_mask}\n    jz .else_br"
        p_fn = lambda b: (b & bit_mask) != 0

    if op_kind == "xor":
        pk_o = f"xor({k1})"
        o_desc = f"XOR it with 0x{k1:02x} ({k1})"
        o_asm = f"    xor al, {k1}"
        o_fn = lambda b: b ^ k1
    elif op_kind == "add":
        pk_o = f"add({k1})"
        o_desc = f"add {k1} mod 256"
        o_asm = f"    add al, {k1}"
        o_fn = lambda b: (b + k1) & 0xFF
    else:
        pk_o = f"set({const_val})"
        o_desc = f"replace it with {_fmt_ch(const_val)}"
        o_asm = f"    mov al, {const_val}"
        o_fn = lambda b: const_val

    has_else = rng.choice([False, True])
    k2 = rng.randint(1, 63)
    if has_else:
        params_key = f"{pk_p}:{pk_o}:else_xor({k2})"
        else_desc = f"otherwise XOR it with 0x{k2:02x} ({k2})"
        body = (
            f"    mov al, byte [rbx + r13]\n{p_asm}\n{o_asm}\n    jmp .store\n"
            f".else_br:\n    xor al, {k2}\n.store:\n    mov byte [rbx + r13], al"
        )
        oracle = lambda data: (bytes((o_fn(b) if p_fn(b) else (b ^ k2)) for b in data), 0)
    else:
        params_key = f"{pk_p}:{pk_o}:keep"
        else_desc = "otherwise leave the byte unchanged"
        body = (
            f"    mov al, byte [rbx + r13]\n{p_asm}\n{o_asm}\n    mov byte [rbx + r13], al\n.else_br:"
        )
        oracle = lambda data: (bytes((o_fn(b) if p_fn(b) else b) for b in data), 0)

    spec = (
        f"Read raw bytes from stdin until EOF. For each byte b: if b {p_desc}, {o_desc}; "
        f"{else_desc}. Write all output bytes to stdout and exit 0."
    )
    asm = _chunk_xform_asm(body)
    plan = {
        "algorithm_plan": (
            f"Read 256-byte chunks from stdin into stack buffer. For each byte, test if b {p_desc}; "
            f"branch to apply {o_desc} or the else branch ({else_desc}), write chunk to stdout, and exit 0 at EOF."
        ),
        "register_map": "rbx=256B stack buffer, r12=bytes read, r13=chunk index, al=current byte.",
    }
    return params_key, spec, "stdin bytes -> conditionally transformed bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 3. Filter + Transform Dual-Buffer Stream
# ---------------------------------------------------------------------------

def _gen_filter_then_transform(rng: random.Random, variant: int) -> GenReturn:
    f_kind = rng.choice(["ne", "lt", "ge", "bit0", "bit1", "alnum"])
    t_kind = rng.choice(["xor", "add", "upper", "lower"])
    param_b = rng.randint(32, 160)
    mask = 1 << rng.randint(0, 6)
    k = rng.randint(1, 127)

    if f_kind == "ne":
        drop_b = rng.choice([0, 9, 10, 32, 44, 46, 58, 59, 65, 97, 120])
        pk_f = f"ne({drop_b})"
        f_desc = f"keep bytes != {_fmt_ch(drop_b)}"
        f_asm = f"    cmp al, {drop_b}\n    je .skip"
        f_fn = lambda b, d=drop_b: b != d
    elif f_kind == "lt":
        pk_f = f"lt({param_b})"
        f_desc = f"keep unsigned bytes < {param_b}"
        f_asm = f"    cmp al, {param_b}\n    jae .skip"
        f_fn = lambda b: b < param_b
    elif f_kind == "ge":
        pk_f = f"ge({param_b})"
        f_desc = f"keep unsigned bytes >= {param_b}"
        f_asm = f"    cmp al, {param_b}\n    jb .skip"
        f_fn = lambda b: b >= param_b
    elif f_kind == "bit0":
        pk_f = f"bit0(0x{mask:02x})"
        f_desc = f"keep bytes with (b & 0x{mask:02x}) == 0"
        f_asm = f"    test al, {mask}\n    jnz .skip"
        f_fn = lambda b: (b & mask) == 0
    elif f_kind == "bit1":
        pk_f = f"bit1(0x{mask:02x})"
        f_desc = f"keep bytes with (b & 0x{mask:02x}) != 0"
        f_asm = f"    test al, {mask}\n    jz .skip"
        f_fn = lambda b: (b & mask) != 0
    else:
        pk_f = "alnum"
        f_desc = "keep only ASCII alphanumeric bytes ('0'-'9', 'A'-'Z', 'a'-'z')"
        f_asm = (
            "    cmp al, '0'\n    jb .skip\n    cmp al, '9'\n    jbe .ok\n"
            "    cmp al, 'A'\n    jb .skip\n    cmp al, 'Z'\n    jbe .ok\n"
            "    cmp al, 'a'\n    jb .skip\n    cmp al, 'z'\n    ja .skip\n.ok:"
        )
        f_fn = lambda b: (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122)

    if t_kind == "xor":
        pk_t = f"xor({k})"
        t_desc = f"XOR each kept byte with 0x{k:02x} ({k})"
        t_asm = f"    xor al, {k}"
        t_fn = lambda b: b ^ k
    elif t_kind == "add":
        pk_t = f"add({k})"
        t_desc = f"add {k} mod 256 to each kept byte"
        t_asm = f"    add al, {k}"
        t_fn = lambda b: (b + k) & 0xFF
    elif t_kind == "upper":
        pk_t = "upper"
        t_desc = "convert kept ASCII lowercase letters ('a'-'z') to uppercase"
        t_asm = "    cmp al, 'a'\n    jb .emit\n    cmp al, 'z'\n    ja .emit\n    sub al, 32\n.emit:"
        t_fn = lambda b: (b - 32) if (97 <= b <= 122) else b
    else:
        pk_t = "lower"
        t_desc = "convert kept ASCII uppercase letters ('A'-'Z') to lowercase"
        t_asm = "    cmp al, 'A'\n    jb .emit\n    cmp al, 'Z'\n    ja .emit\n    add al, 32\n.emit:"
        t_fn = lambda b: (b + 32) if (65 <= b <= 90) else b

    params_key = f"{pk_f}+{pk_t}"
    spec = f"Read stdin to EOF, {f_desc} (dropping others), and {t_desc}. Write results to stdout and exit 0."
    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 512
    mov rbx, rsp
    lea r15, [rsp + 256]
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 256
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
    xor r14d, r14d
.floop:
    mov al, byte [rbx + r13]
{f_asm}
{t_asm}
    mov byte [r15 + r14], al
    inc r14
.skip:
    inc r13
    cmp r13, r12
    jl .floop
    test r14, r14
    jz .r_read
    mov rdx, r14
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 512
"""
        + _NASM_EXIT_ZERO
    )
    oracle = lambda data: (bytes(t_fn(b) for b in data if f_fn(b)), 0)
    plan = {
        "algorithm_plan": (
            f"Allocate 512B on stack (256B input + 256B output). Read chunks via read(0); for each byte, "
            f"{f_desc}, {t_desc}, append to output buffer, flush nonempty output via write(1), and exit 0 on EOF."
        ),
        "register_map": "rbx=input buf [rsp], r15=output buf [rsp+256], r12=read len, r13=in idx, r14=out len, al=byte.",
    }
    return params_key, spec, "stdin bytes -> filtered+transformed bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 4. Byte Escaping / Doubling / 1-to-2 Expansion
# ---------------------------------------------------------------------------

def _gen_byte_escape_stuffing(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["double", "escape_pair"])
    target = rng.choice([10, 32, 34, 39, 44, 58, 92, 65, 97, 48, 0, 255])
    if mode == "double":
        params_key = f"double:{target}"
        spec = (
            f"Read raw bytes from stdin until EOF and duplicate every occurrence of byte {_fmt_ch(target)} "
            "(emitting it twice in a row), while copying all other bytes once. Exit 0."
        )
        emit_match = f"    mov byte [r15 + r14], {target}\n    inc r14\n    mov byte [r15 + r14], {target}\n    inc r14"
        oracle = lambda data: (b"".join((bytes([target, target]) if b == target else bytes([b])) for b in data), 0)
        desc = f"emit {_fmt_ch(target)} twice"
    else:
        esc = rng.choice([92, 37, 126, 94, 33, 64])
        repl = rng.randint(48, 122)
        if repl == target:
            repl = 110
        params_key = f"esc:{target}->{esc},{repl}"
        spec = (
            f"Read raw bytes from stdin until EOF. Replace every occurrence of byte {_fmt_ch(target)} "
            f"with the 2-byte sequence [{_fmt_ch(esc)}, {_fmt_ch(repl)}]; copy all other bytes unchanged to stdout. Exit 0."
        )
        emit_match = f"    mov byte [r15 + r14], {esc}\n    inc r14\n    mov byte [r15 + r14], {repl}\n    inc r14"
        oracle = lambda data: (b"".join((bytes([esc, repl]) if b == target else bytes([b])) for b in data), 0)
        desc = f"emit ({esc}, {repl})"

    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 384
    mov rbx, rsp
    lea r15, [rsp + 128]
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 128
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
    xor r14d, r14d
.eloop:
    mov al, byte [rbx + r13]
    cmp al, {target}
    jne .plain
{emit_match}
    jmp .next
.plain:
    mov byte [r15 + r14], al
    inc r14
.next:
    inc r13
    cmp r13, r12
    jl .eloop
    mov rdx, r14
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 384
"""
        + _NASM_EXIT_ZERO
    )
    inputs = _stream_inputs(rng)[:-1] + [bytes([target]) * 140 + b"abc" + bytes([target])]
    plan = {
        "algorithm_plan": (
            f"Read up to 128 bytes per chunk into stack input buffer and stage into a 256-byte output buffer "
            f"(safe for 2x expansion). When byte == {target}, {desc}; else copy byte. Write staged bytes and loop until EOF."
        ),
        "register_map": "rbx=128B in buf [rsp], r15=256B out buf [rsp+128], r12=in len, r13=in idx, r14=out len.",
    }
    return params_key, spec, "stdin bytes -> byte-stuffed/expanded stdout, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 5. Stateful Line Prefix / Truncation / Comment Stripper
# ---------------------------------------------------------------------------

def _gen_line_prefix_or_trunc(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["head_k", "skip_k", "strip_after"])
    if mode == "head_k":
        k = rng.randint(1, 16)
        params_key = f"head_k={k}"
        spec = (
            f"Read stdin until EOF and truncate every '\\n'-terminated line to at most its first {k} bytes "
            "(keeping the '\\n' byte itself; any trailing bytes after the last '\\n' are also capped at "
            f"{k} bytes). Write to stdout and exit 0."
        )
        body = f"""\
    cmp al, 10
    jne .not_nl
    xor r14d, r14d
    jmp .emit
.not_nl:
    cmp r14d, {k}
    jae .skip
    inc r14d
.emit:
    mov byte [r15 + rbp], al
    inc rbp"""

        def oracle(data: bytes) -> tuple[bytes, int]:
            out = bytearray()
            col = 0
            for b in data:
                if b == 10:
                    col = 0
                    out.append(10)
                elif col < k:
                    col += 1
                    out.append(b)
            return bytes(out), 0

        desc = f"track column count in r14d, emit up to {k} non-newline bytes per line, reset on '\\n'"
    elif mode == "skip_k":
        k = rng.randint(1, 12)
        params_key = f"skip_k={k}"
        spec = (
            f"Read stdin until EOF and drop the first {k} non-newline bytes of every line, preserving '\\n' "
            "and all remaining bytes of each line. Write to stdout and exit 0."
        )
        body = f"""\
    cmp al, 10
    jne .not_nl
    xor r14d, r14d
    jmp .emit
.not_nl:
    cmp r14d, {k}
    jae .emit
    inc r14d
    jmp .skip
.emit:
    mov byte [r15 + rbp], al
    inc rbp"""

        def oracle(data: bytes) -> tuple[bytes, int]:
            out = bytearray()
            col = 0
            for b in data:
                if b == 10:
                    col = 0
                    out.append(10)
                elif col < k:
                    col += 1
                else:
                    out.append(b)
            return bytes(out), 0

        desc = f"count skipped prefix bytes per line in r14d up to {k}, then emit remaining bytes until '\\n'"
    else:
        c = rng.choice([35, 59, 37, 47, 33, 64])  # #, ;, %, /, !, @
        params_key = f"strip_after={c}"
        spec = (
            f"Read stdin until EOF. On each line, whenever byte {_fmt_ch(c)} appears, discard it and all "
            "subsequent bytes on that line up to (but NOT including) '\\n'. Preserve '\\n' and all other bytes. Exit 0."
        )
        body = f"""\
    cmp al, 10
    jne .not_nl
    xor r14d, r14d
    jmp .emit
.not_nl:
    test r14d, r14d
    jnz .skip
    cmp al, {c}
    jne .emit
    mov r14d, 1
    jmp .skip
.emit:
    mov byte [r15 + rbp], al
    inc rbp"""

        def oracle(data: bytes) -> tuple[bytes, int]:
            out = bytearray()
            in_c = False
            for b in data:
                if b == 10:
                    in_c = False
                    out.append(10)
                elif not in_c:
                    if b == c:
                        in_c = True
                    else:
                        out.append(b)
            return bytes(out), 0

        desc = f"set comment flag r14d=1 on byte {c} and reset r14d=0 on '\\n'"

    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 512
    mov rbx, rsp
    lea r15, [rsp + 256]
    xor r14d, r14d
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 256
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
    xor ebp, ebp
.loop:
    mov al, byte [rbx + r13]
{body}
.skip:
    inc r13
    cmp r13, r12
    jl .loop
    test rbp, rbp
    jz .r_read
    mov rdx, rbp
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 512
"""
        + _NASM_EXIT_ZERO
    )
    inputs = _text_inputs(rng)
    if mode == "strip_after":
        cc = bytes([c])
        inputs[2] = b"hello " + cc + b" secret\nnext " + cc + b" hide\nplain\n"
        inputs[4] = cc + b"full comment\nkeep" + cc + b"drop"
    plan = {
        "algorithm_plan": f"Stream 256-byte chunks using input/output stack buffers; {desc}. Flush non-empty output per chunk and exit 0.",
        "register_map": "rbx=in buf [rsp], r15=out buf [rsp+256], r14d=line state, r12=in len, r13=in idx, rbp=out len.",
    }
    return params_key, spec, "stdin lines -> filtered stdout lines, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 6. Delimiter-Triggered Stateful Transform
# ---------------------------------------------------------------------------

def _gen_delim_title_or_toggle(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["title_after", "toggle_xor"])
    delim = rng.choice([32, 10, 45, 95, 47, 44, 58])
    if mode == "title_after":
        params_key = f"title:d={delim}"
        spec = (
            f"Read stdin until EOF. Maintain a start-of-word flag initialized to 1. For each byte b: "
            f"if b == {_fmt_ch(delim)}, set flag=1 and emit b; otherwise, if flag==1 and b is lowercase ASCII ('a'-'z'), "
            "convert b to uppercase ('A'-'Z'), then set flag=0 and emit b. Exit 0."
        )
        body = f"""\
    mov al, byte [rbx + r13]
    cmp al, {delim}
    jne .not_d
    mov r14d, 1
    jmp .next
.not_d:
    test r14d, r14d
    jz .next
    xor r14d, r14d
    cmp al, 'a'
    jb .next
    cmp al, 'z'
    ja .next
    sub al, 32
    mov byte [rbx + r13], al
.next:"""
        pre = "    mov r14d, 1\n"

        def oracle(data: bytes) -> tuple[bytes, int]:
            out = bytearray()
            flag = 1
            for b in data:
                if b == delim:
                    flag = 1
                    out.append(b)
                else:
                    if flag and 97 <= b <= 122:
                        out.append(b - 32)
                    else:
                        out.append(b)
                    flag = 0
            return bytes(out), 0

        desc = f"hold word-start flag in r14d (init 1); set on byte {delim}, capitalize next lowercase letter and clear"
    else:
        mask = rng.randint(1, 127)
        params_key = f"toggle:d={delim},k={mask}"
        spec = (
            f"Read stdin until EOF with a 1-bit toggle state initialized to 0. Whenever byte {_fmt_ch(delim)} "
            f"is read, flip the toggle state (0 <-> 1) and emit {_fmt_ch(delim)} unchanged. For all other bytes, "
            f"XOR the byte with 0x{mask:02x} ({mask}) when toggle==1, or emit unchanged when toggle==0. Exit 0."
        )
        body = f"""\
    mov al, byte [rbx + r13]
    cmp al, {delim}
    jne .not_d
    xor r14d, 1
    jmp .next
.not_d:
    test r14d, r14d
    jz .next
    xor al, {mask}
    mov byte [rbx + r13], al
.next:"""
        pre = "    xor r14d, r14d\n"

        def oracle(data: bytes) -> tuple[bytes, int]:
            out = bytearray()
            t = 0
            for b in data:
                if b == delim:
                    t ^= 1
                    out.append(b)
                else:
                    out.append(b ^ mask if t else b)
            return bytes(out), 0

        desc = f"hold toggle bit in r14d (init 0); flip on byte {delim} and XOR other bytes with {mask} while r14d==1"

    asm = _chunk_xform_asm(body, pre_loop_asm=pre)
    inputs = _text_inputs(rng)
    inputs[3] = b"hello" + bytes([delim]) + b"world" + bytes([delim]) + b"test" + bytes([delim]) + b"end\n"
    plan = {
        "algorithm_plan": f"Stream 256-byte chunks in place; {desc}. Write each transformed chunk to stdout and exit 0.",
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14d=state flag, al=current byte.",
    }
    return params_key, spec, "stdin -> delimiter-stateful stdout, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 7. .rodata Framed Byte Stream (RIP-relative .rodata + stream)
# ---------------------------------------------------------------------------

def _gen_rodata_frame_stream(rng: random.Random, variant: int) -> GenReturn:
    prefixes = [b"HDR:", b"[[", b"OUT=", b">>>", b"BEGIN|", b"<DATA>", b"MSG:", b"##"]
    suffixes = [b":END\n", b"]]\n", b";\n", b"<<<\n", b"|DONE\n", b"</DATA>\n", b"!\n", b"##\n"]
    pfx = rng.choice(prefixes)
    sfx = rng.choice(suffixes)
    op = rng.choice(["copy", "upper", "lower", "xor"])
    xk = rng.randint(1, 63)

    if op == "copy":
        pk_o = "copy"
        o_desc = "copied unchanged"
        xform_asm = ""
        o_fn = lambda data: data
    elif op == "upper":
        pk_o = "upper"
        o_desc = "with lowercase ASCII letters ('a'-'z') converted to uppercase"
        xform_asm = """\
.xform:
    mov al, byte [rbx + r13]
    cmp al, 'a'
    jb .nx
    cmp al, 'z'
    ja .nx
    sub al, 32
    mov byte [rbx + r13], al
.nx:
    inc r13
    cmp r13, r12
    jl .xform
"""
        o_fn = lambda data: bytes((b - 32) if 97 <= b <= 122 else b for b in data)
    elif op == "lower":
        pk_o = "lower"
        o_desc = "with uppercase ASCII letters ('A'-'Z') converted to lowercase"
        xform_asm = """\
.xform:
    mov al, byte [rbx + r13]
    cmp al, 'A'
    jb .nx
    cmp al, 'Z'
    ja .nx
    add al, 32
    mov byte [rbx + r13], al
.nx:
    inc r13
    cmp r13, r12
    jl .xform
"""
        o_fn = lambda data: bytes((b + 32) if 65 <= b <= 90 else b for b in data)
    else:
        pk_o = f"xor({xk})"
        o_desc = f"with each byte XORed with 0x{xk:02x} ({xk})"
        xform_asm = f"""\
.xform:
    xor byte [rbx + r13], {xk}
    inc r13
    cmp r13, r12
    jl .xform
"""
        o_fn = lambda data: bytes(b ^ xk for b in data)

    params_key = f"pfx={pfx.decode()},sfx={sfx.strip().decode()},op={pk_o}"
    pfx_hex = ", ".join(f"0x{b:02x}" for b in pfx)
    sfx_hex = ", ".join(f"0x{b:02x}" for b in sfx)
    spec = (
        f"Write the exact ASCII prefix {pfx.decode()!r} to stdout, then stream all bytes from stdin to stdout "
        f"{o_desc}, then write the exact suffix {sfx.decode()!r} to stdout, and exit 0."
    )
    asm = (
        _NASM_HEADER
        + f"""\
    lea rsi, [rel pfx_str]
    mov edx, {len(pfx)}
    mov edi, 1
    mov eax, 1
    syscall
    sub rsp, 256
    mov rbx, rsp
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 256
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
{xform_asm}    mov rdx, r12
    mov rsi, rbx
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 256
    lea rsi, [rel sfx_str]
    mov edx, {len(sfx)}
    mov edi, 1
    mov eax, 1
    syscall
"""
        + _NASM_EXIT_ZERO
        + f"__rodata_start:\npfx_str: db {pfx_hex}\nsfx_str: db {sfx_hex}\n"
    )
    oracle = lambda data: (pfx + o_fn(data) + sfx, 0)
    plan = {
        "algorithm_plan": (
            f"Write {len(pfx)}-byte .rodata prefix via RIP-relative lea + write(1), stream 256B stdin chunks "
            f"({o_desc}) to stdout, then write {len(sfx)}-byte .rodata suffix and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=chunk idx, rsi=buf/rodata ptr.",
    }
    return params_key, spec, "stdin -> prefix + transformed stdin + suffix, exit 0", asm, _make_tests(oracle, _stream_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 8. Stream Boolean Predicate -> YES/NO (.rodata) + Exit Code
# ---------------------------------------------------------------------------

def _gen_stream_predicate_yesno(rng: random.Random, variant: int) -> GenReturn:
    pred = rng.choice(["len_ge", "len_mod", "contains", "all_le", "xor_eq", "sum_mod"])
    use_rc = rng.choice([True, False])
    yes_s, no_s = rng.choice([(b"YES\n", b"NO\n"), (b"OK\n", b"ERR\n"), (b"1\n", b"0\n")])
    rc_false = 1 if use_rc else 0

    if pred == "len_ge":
        n_min = rng.randint(2, 40)
        pk = f"len_ge({n_min})"
        p_desc = f"total stdin byte length >= {n_min}"
        pre = "    xor r14d, r14d\n"
        body = "    add r14, r12"
        per_byte = False
        check_asm = f"    cmp r14, {n_min}\n    jae .is_yes"
        fn = lambda data: len(data) >= n_min
    elif pred == "len_mod":
        m = rng.randint(2, 13)
        rem = rng.randint(0, m - 1)
        pk = f"len_mod({m},{rem})"
        p_desc = f"(total stdin byte length mod {m}) == {rem}"
        pre = "    xor r14d, r14d\n"
        body = "    add r14, r12"
        per_byte = False
        check_asm = f"    mov rax, r14\n    xor edx, edx\n    mov ecx, {m}\n    div rcx\n    cmp rdx, {rem}\n    je .is_yes"
        fn = lambda data: (len(data) % m) == rem
    elif pred == "contains":
        target = rng.randint(33, 122)
        pk = f"contains({target})"
        p_desc = f"stdin contains at least one byte equal to {_fmt_ch(target)}"
        pre = "    xor r14d, r14d\n"
        body = f"    cmp byte [rbx + r13], {target}\n    jne .nx\n    mov r14d, 1\n.nx:"
        per_byte = True
        check_asm = "    test r14d, r14d\n    jnz .is_yes"
        fn = lambda data: target in data
    elif pred == "all_le":
        hi = rng.randint(60, 127)
        pk = f"all_le({hi})"
        p_desc = f"every byte in stdin is <= {hi} (vacuously true for empty input)"
        pre = "    mov r14d, 1\n"
        body = f"    cmp byte [rbx + r13], {hi}\n    jbe .nx\n    xor r14d, r14d\n.nx:"
        per_byte = True
        check_asm = "    test r14d, r14d\n    jnz .is_yes"
        fn = lambda data: all(b <= hi for b in data)
    elif pred == "xor_eq":
        target = rng.randint(0, 7)
        pk = f"xor_low3({target})"
        p_desc = f"((XOR of all stdin bytes) & 7) == {target}"
        pre = "    xor r14d, r14d\n"
        body = "    movzx eax, byte [rbx + r13]\n    xor r14d, eax"
        per_byte = True
        check_asm = f"    and r14d, 7\n    cmp r14d, {target}\n    je .is_yes"
        fn = lambda data: (eval_xor(data) & 7) == target
    else:
        m = rng.randint(2, 11)
        rem = rng.randint(0, m - 1)
        pk = f"sum_mod({m},{rem})"
        p_desc = f"((sum of all unsigned stdin bytes) mod {m}) == {rem}"
        pre = "    xor r14d, r14d\n"
        body = "    movzx eax, byte [rbx + r13]\n    add r14, rax"
        per_byte = True
        check_asm = f"    mov rax, r14\n    xor edx, edx\n    mov ecx, {m}\n    div rcx\n    cmp rdx, {rem}\n    je .is_yes"
        fn = lambda data: (sum(data) % m) == rem

    params_key = f"{pk}:lbl={yes_s.strip().decode()}:rc={rc_false}"
    rc_desc = "exit 0 on match and exit 1 otherwise" if use_rc else "exit 0 in both cases"
    spec = (
        f"Read all bytes from stdin until EOF and check whether {p_desc}. "
        f"If true, write {yes_s.decode()!r} to stdout; otherwise write {no_s.decode()!r}. {rc_desc.capitalize()}."
    )
    if per_byte:
        loop_core = f"""\
.acc:
{body}
    inc r13
    cmp r13, r12
    jl .acc
    jmp .r_read"""
    else:
        loop_core = f"""\
{body}
    jmp .r_read"""

    yes_hex = ", ".join(f"0x{b:02x}" for b in yes_s)
    no_hex = ", ".join(f"0x{b:02x}" for b in no_s)
    asm = (
        _NASM_HEADER
        + pre
        + _read_all_stdin_chunked_loop(".r", ".done")
        + loop_core
        + f"""
.done:
    add rsp, 256
{check_asm}
    lea rsi, [rel no_str]
    mov edx, {len(no_s)}
    mov edi, 1
    mov eax, 1
    syscall
    mov edi, {rc_false}
    jmp .exit_now
.is_yes:
    lea rsi, [rel yes_str]
    mov edx, {len(yes_s)}
    mov edi, 1
    mov eax, 1
    syscall
    xor edi, edi
.exit_now:
"""
        + _NASM_EXIT_EDI
        + f"__rodata_start:\nyes_str: db {yes_hex}\nno_str: db {no_hex}\n"
    )
    oracle = lambda data: (yes_s, 0) if fn(data) else (no_s, rc_false)
    inputs = _stream_inputs(rng)
    if pred == "contains":
        inputs[1] = bytes([target])
        inputs[2] = bytes([target ^ 1]) * 5
    elif pred == "xor_eq":
        inputs[1] = bytes([target])
        inputs[2] = bytes([target ^ 1])
    plan = {
        "algorithm_plan": (
            f"Stream stdin in 256B chunks updating r14 to test whether {p_desc}. At EOF, branch to emit "
            f".rodata {yes_s.decode()!r} or {no_s.decode()!r} via RIP-relative lea + write(1), and {rc_desc}."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14=predicate state/acc, edi=exit status.",
    }
    return params_key, spec, f"stdin -> {yes_s.strip().decode()}/{no_s.strip().decode()}, {rc_desc}", asm, _make_tests(oracle, inputs), plan


def eval_xor(data: bytes) -> int:
    x = 0
    for b in data:
        x ^= b
    return x


# ---------------------------------------------------------------------------
# 9. Exit-Code Digest (Compact No-Stdout Exit Status)
# ---------------------------------------------------------------------------

def _gen_exit_code_digest(rng: random.Random, variant: int) -> GenReturn:
    rule = rng.choice(["len_mod", "sum_mod", "xor_mod", "cnt_byte_mod"])
    mod = rng.randint(5, 251)
    off = rng.randint(0, mod - 1)
    target = rng.randint(32, 122)

    if rule == "len_mod":
        params_key = f"len:m={mod},off={off}"
        spec = (
            f"Read all bytes from stdin until EOF, produce NO stdout output, and exit with status code "
            f"((total_bytes + {off}) mod {mod})."
        )
        body = "    add r14, r12\n    jmp .r_read"
        fn = lambda data: (len(data) + off) % mod
    elif rule == "sum_mod":
        params_key = f"sum:m={mod},off={off}"
        spec = (
            f"Read all bytes from stdin until EOF, produce NO stdout output, and exit with status code "
            f"((sum_of_unsigned_bytes + {off}) mod {mod})."
        )
        body = ".acc:\n    movzx eax, byte [rbx + r13]\n    add r14, rax\n    inc r13\n    cmp r13, r12\n    jl .acc\n    jmp .r_read"
        fn = lambda data: (sum(data) + off) % mod
    elif rule == "xor_mod":
        params_key = f"xor:m={mod},off={off}"
        spec = (
            f"Read all bytes from stdin until EOF, compute the 8-bit XOR of all bytes x (0 for empty stdin), "
            f"produce NO stdout, and exit with status code ((x + {off}) mod {mod})."
        )
        body = ".acc:\n    movzx eax, byte [rbx + r13]\n    xor r14d, eax\n    inc r13\n    cmp r13, r12\n    jl .acc\n    jmp .r_read"
        fn = lambda data: (eval_xor(data) + off) % mod
    else:
        params_key = f"cnt({target}):m={mod},off={off}"
        spec = (
            f"Count occurrences of byte {_fmt_ch(target)} in stdin, produce NO stdout, and exit with status code "
            f"((count + {off}) mod {mod})."
        )
        body = f".acc:\n    cmp byte [rbx + r13], {target}\n    jne .nx\n    inc r14\n.nx:\n    inc r13\n    cmp r13, r12\n    jl .acc\n    jmp .r_read"
        fn = lambda data: (data.count(target) + off) % mod

    asm = (
        _NASM_HEADER
        + "    xor r14d, r14d\n"
        + _read_all_stdin_chunked_loop(".r", ".done")
        + body
        + f"""
.done:
    add rsp, 256
    lea rax, [r14 + {off}]
    xor edx, edx
    mov ecx, {mod}
    div rcx
    mov rdi, rdx
"""
        + _NASM_EXIT_EDI
    )
    oracle = lambda data: (b"", fn(data))
    inputs = _stream_inputs(rng)
    if rule == "cnt_byte_mod":
        inputs[1] = bytes([target]) * 3
        inputs[2] = bytes([target]) * 7 + b"xyz"
    plan = {
        "algorithm_plan": (
            f"Stream stdin in 256B chunks accumulating metric ({rule}) in r14. At EOF, compute "
            f"(r14 + {off}) mod {mod} via div rcx and pass remainder in rdi to sys_exit(60) with no stdout."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14=accumulator, rdi=exit status.",
    }
    return params_key, spec, f"stdin -> empty stdout, exit code in [0, {mod - 1}]", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 10. Adjacent-Byte Delta / Differential / Prefix Stream
# ---------------------------------------------------------------------------

def _gen_delta_diff_stream(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["delta_enc", "delta_dec", "xor_diff", "xor_prefix"])
    iv = rng.randint(0, 255)
    params_key = f"mode={mode},iv={iv}"

    if mode == "delta_enc":
        spec = (
            f"Delta-encode raw stdin bytes with initial previous byte prev = {iv} (0x{iv:02x}): "
            "for each input byte b, emit (b - prev) mod 256 to stdout, then update prev = b. Exit 0."
        )
        body = """\
    mov al, byte [rbx + r13]
    mov edx, eax
    sub al, r14b
    mov byte [rbx + r13], al
    mov r14d, edx"""

        def oracle(data: bytes) -> tuple[bytes, int]:
            p = iv
            out = bytearray()
            for b in data:
                out.append((b - p) & 0xFF)
                p = b
            return bytes(out), 0
    elif mode == "delta_dec":
        spec = (
            f"Delta-decode raw stdin bytes with initial accumulator s = {iv} (0x{iv:02x}): "
            "for each input byte b, update s = (s + b) mod 256 and emit s to stdout. Exit 0."
        )
        body = """\
    add r14b, byte [rbx + r13]
    mov byte [rbx + r13], r14b"""

        def oracle(data: bytes) -> tuple[bytes, int]:
            s = iv
            out = bytearray()
            for b in data:
                s = (s + b) & 0xFF
                out.append(s)
            return bytes(out), 0
    elif mode == "xor_diff":
        spec = (
            f"Differential-XOR encode raw stdin bytes with initial previous byte prev = {iv} (0x{iv:02x}): "
            "for each input byte b, emit (b XOR prev) to stdout, then set prev = b. Exit 0."
        )
        body = """\
    mov al, byte [rbx + r13]
    mov edx, eax
    xor al, r14b
    mov byte [rbx + r13], al
    mov r14d, edx"""

        def oracle(data: bytes) -> tuple[bytes, int]:
            p = iv
            out = bytearray()
            for b in data:
                out.append(b ^ p)
                p = b
            return bytes(out), 0
    else:
        spec = (
            f"Compute running prefix-XOR over raw stdin bytes with initial state s = {iv} (0x{iv:02x}): "
            "for each input byte b, update s = s XOR b and emit s to stdout. Exit 0."
        )
        body = """\
    xor r14b, byte [rbx + r13]
    mov byte [rbx + r13], r14b"""

        def oracle(data: bytes) -> tuple[bytes, int]:
            s = iv
            out = bytearray()
            for b in data:
                s ^= b
                out.append(s)
            return bytes(out), 0

    asm = _chunk_xform_asm(body, pre_loop_asm=f"    mov r14d, {iv}\n")
    plan = {
        "algorithm_plan": (
            f"Initialize 8-bit stream state r14b={iv}. Read 256B chunks, transform each byte in place using "
            f"{mode}, write each chunk via write(1), and exit 0 at EOF."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14b=running state/prev byte.",
    }
    return params_key, spec, f"stdin bytes -> {mode} bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 11. Weighted / Parameterized Checksum (u64 decimal)
# ---------------------------------------------------------------------------

def _gen_weighted_checksum_u64(rng: random.Random, variant: int) -> GenReturn:
    kind = rng.choice(["sum_xor", "sum_sq_mod", "weighted_pos", "sum_add_mod"])
    mod = rng.randint(31, 65521)
    k = rng.randint(1, 255)
    init = rng.randint(0, 999)

    if kind == "sum_xor":
        params_key = f"sum_xor:k={k},init={init},mod={mod}"
        spec = (
            f"Initialize acc = {init}. For each raw unsigned byte b from stdin, add (b XOR {k}) to acc. "
            f"At EOF, print (acc mod {mod}) in decimal followed by '\\n' and exit 0."
        )
        pre = f"    mov r14d, {init}\n"
        body = f"    movzx eax, byte [rbx + r13]\n    xor eax, {k}\n    add r14, rax"
        fin = f"    mov rax, r14\n    xor edx, edx\n    mov ecx, {mod}\n    div rcx\n    mov rax, rdx"
        fn = lambda data: (init + sum(b ^ k for b in data)) % mod
    elif kind == "sum_sq_mod":
        params_key = f"sum_sq:init={init},mod={mod}"
        spec = (
            f"Compute ({init} + sum(b * b for each unsigned byte b in stdin)) mod {mod}. "
            "Print the decimal result followed by '\\n' and exit 0."
        )
        pre = f"    mov r14d, {init}\n"
        body = "    movzx eax, byte [rbx + r13]\n    imul eax, eax\n    add r14, rax"
        fin = f"    mov rax, r14\n    xor edx, edx\n    mov ecx, {mod}\n    div rcx\n    mov rax, rdx"
        fn = lambda data: (init + sum(b * b for b in data)) % mod
    elif kind == "weighted_pos":
        params_key = f"wpos:mod={mod}"
        spec = (
            f"Compute the 1-indexed position-weighted checksum sum((i + 1) * b[i] for 0-based index i) mod {mod} "
            "over all raw stdin bytes. Print the decimal result followed by '\\n' and exit 0."
        )
        pre = "    xor r14d, r14d\n    xor r15d, r15d\n"
        body = "    inc r15\n    movzx eax, byte [rbx + r13]\n    imul rax, r15\n    add r14, rax"
        fin = f"    mov rax, r14\n    xor edx, edx\n    mov ecx, {mod}\n    div rcx\n    mov rax, rdx"
        fn = lambda data: sum((i + 1) * b for i, b in enumerate(data)) % mod
    else:
        params_key = f"sum_add:k={k},init={init},mod={mod}"
        spec = (
            f"Initialize acc = {init}. For each raw byte b from stdin, add ((b + {k}) & 0xff) to acc. "
            f"At EOF, print (acc mod {mod}) in decimal followed by '\\n' and exit 0."
        )
        pre = f"    mov r14d, {init}\n"
        body = f"    movzx eax, byte [rbx + r13]\n    add eax, {k}\n    and eax, 0xff\n    add r14, rax"
        fin = f"    mov rax, r14\n    xor edx, edx\n    mov ecx, {mod}\n    div rcx\n    mov rax, rdx"
        fn = lambda data: (init + sum(((b + k) & 0xFF) for b in data)) % mod

    asm = _chunk_agg_u64_asm(body, pre_loop_asm=pre, finish_asm=fin)
    oracle = lambda data: (f"{fn(data)}\n".encode(), 0)
    plan = {
        "algorithm_plan": (
            f"Accumulate checksum ({kind}) in r14 across 256B read chunks, reduce modulo {mod} via div rcx "
            "at EOF, format decimal + '\\n' with print_u64_nl, and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14=checksum acc, r15=position counter (if used).",
    }
    return params_key, spec, "stdin bytes -> decimal checksum + \\n, exit 0", asm, _make_tests(oracle, _stream_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 12. Byte Run-Length Statistics
# ---------------------------------------------------------------------------

def _gen_run_stats_u64(rng: random.Random, variant: int) -> GenReturn:
    metric = rng.choice(["num_runs", "transitions", "max_run", "max_target_run"])
    target = rng.choice([32, 48, 65, 97, 10, 42, 45, 0])

    if metric == "num_runs":
        params_key = "metric=num_runs"
        spec = (
            "Count the number of maximal contiguous runs of identical bytes in stdin (0 for empty stdin; "
            "e.g. 'aaabbc' has 3 runs). Print the decimal count followed by '\\n' and exit 0."
        )
        pre = "    mov r14d, 0x100\n    xor r15d, r15d\n"
        body = "    movzx eax, byte [rbx + r13]\n    cmp eax, r14d\n    je .same\n    inc r15\n    mov r14d, eax\n.same:"
        fin = "    mov rax, r15"

        def fn(data: bytes) -> int:
            runs, prev = 0, -1
            for b in data:
                if b != prev:
                    runs += 1
                    prev = b
            return runs
    elif metric == "transitions":
        params_key = "metric=transitions"
        spec = (
            "Count adjacent byte transitions (positions i >= 0 where byte[i] != byte[i+1]) in stdin "
            "(0 for empty or 1-byte stdin). Print the decimal count followed by '\\n' and exit 0."
        )
        pre = "    mov r14d, 0x100\n    xor r15d, r15d\n"
        body = (
            "    movzx eax, byte [rbx + r13]\n    cmp r14d, 0x100\n    je .first\n"
            "    cmp eax, r14d\n    je .first\n    inc r15\n.first:\n    mov r14d, eax"
        )
        fin = "    mov rax, r15"
        fn = lambda data: sum(1 for i in range(len(data) - 1) if data[i] != data[i + 1])
    elif metric == "max_run":
        params_key = "metric=max_run"
        spec = (
            "Find the length of the longest contiguous run of identical bytes in stdin (0 for empty stdin). "
            "Print the decimal length followed by '\\n' and exit 0."
        )
        pre = "    mov r14d, 0x100\n    xor r15d, r15d\n    xor ebp, ebp\n"
        body = (
            "    movzx eax, byte [rbx + r13]\n    cmp eax, r14d\n    je .inc_cur\n"
            "    mov r14d, eax\n    mov ebp, 1\n    jmp .chk_max\n.inc_cur:\n    inc rbp\n"
            ".chk_max:\n    cmp rbp, r15\n    jbe .nx\n    mov r15, rbp\n.nx:"
        )
        fin = "    mov rax, r15"

        def fn(data: bytes) -> int:
            best = cur = 0
            prev = -1
            for b in data:
                if b == prev:
                    cur += 1
                else:
                    prev = b
                    cur = 1
                if cur > best:
                    best = cur
            return best
    else:
        params_key = f"metric=max_target_run,c={target}"
        spec = (
            f"Find the length of the longest contiguous run of byte {_fmt_ch(target)} in stdin "
            "(0 if absent). Print the decimal length followed by '\\n' and exit 0."
        )
        pre = "    xor r14d, r14d\n    xor r15d, r15d\n"
        body = (
            f"    cmp byte [rbx + r13], {target}\n    jne .reset\n    inc r14\n"
            "    cmp r14, r15\n    jbe .nx\n    mov r15, r14\n    jmp .nx\n.reset:\n    xor r14d, r14d\n.nx:"
        )
        fin = "    mov rax, r15"

        def fn(data: bytes) -> int:
            best = cur = 0
            for b in data:
                if b == target:
                    cur += 1
                    if cur > best:
                        best = cur
                else:
                    cur = 0
            return best

    asm = _chunk_agg_u64_asm(body, pre_loop_asm=pre, finish_asm=fin)
    oracle = lambda data: (f"{fn(data)}\n".encode(), 0)
    inputs = _stream_inputs(rng)
    inputs[4] = bytes([target]) * 5 + b"xx" + bytes([target]) * 9 + b"y"
    plan = {
        "algorithm_plan": (
            f"Stream stdin in 256B chunks tracking run state ({metric}) across chunk boundaries. "
            "At EOF, print the final u64 metric in decimal + '\\n' via print_u64_nl and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14=prev/cur run, r15=best/count, rbp=cur len.",
    }
    return params_key, spec, "stdin bytes -> decimal run metric + \\n, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 13. Per-Byte Nibble / Bit Extract Stream
# ---------------------------------------------------------------------------

def _gen_nibble_extract_stream(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["hi_hex", "lo_hex", "popcnt_digit", "shift_mask_add"])
    upper = rng.choice([True, False])
    alpha_base = ord("A") - 10 if upper else ord("a") - 10

    if mode in ("hi_hex", "lo_hex"):
        which = "high" if mode == "hi_hex" else "low"
        case_s = "uppercase ('0'-'9', 'A'-'F')" if upper else "lowercase ('0'-'9', 'a'-'f')"
        params_key = f"{mode}:upper={int(upper)}"
        spec = (
            f"For each raw byte b read from stdin, extract its {which} 4-bit nibble "
            f"({'b >> 4' if mode == 'hi_hex' else 'b & 0x0f'}) and emit it as a single {case_s} ASCII hex digit "
            "to stdout. Exit 0."
        )
        extr = "    shr al, 4" if mode == "hi_hex" else "    and al, 0x0f"
        body = f"""\
    mov al, byte [rbx + r13]
{extr}
    cmp al, 10
    jb .dig
    add al, {alpha_base}
    jmp .st
.dig:
    add al, '0'
.st:
    mov byte [rbx + r13], al"""
        hex_tbl = "0123456789ABCDEF" if upper else "0123456789abcdef"
        oracle = lambda data: (
            bytes(ord(hex_tbl[(b >> 4) if mode == "hi_hex" else (b & 0xF)]) for b in data),
            0,
        )
    elif mode == "popcnt_digit":
        params_key = "popcnt_digit"
        spec = (
            "For each raw byte b read from stdin, count the number of set 1-bits in b (0..8) "
            "and emit that count as a single ASCII digit ('0'-'8') to stdout. Exit 0."
        )
        body = """\
    movzx eax, byte [rbx + r13]
    xor ecx, ecx
.plp:
    test eax, eax
    jz .pdone
    mov edx, eax
    and edx, 1
    add ecx, edx
    shr eax, 1
    jmp .plp
.pdone:
    add cl, '0'
    mov byte [rbx + r13], cl"""
        oracle = lambda data: (bytes(ord("0") + bin(b).count("1") for b in data), 0)
    else:
        shift = rng.randint(1, 5)
        mask = rng.choice([0x07, 0x0F, 0x1F, 0x03])
        base = rng.choice([48, 65, 97])
        params_key = f"sh={shift},m={mask},base={base}"
        spec = (
            f"For each raw byte b from stdin, compute (((b >> {shift}) & 0x{mask:02x}) + {base}) mod 256 "
            "and write the resulting byte to stdout. Exit 0."
        )
        body = f"""\
    mov al, byte [rbx + r13]
    shr al, {shift}
    and al, {mask}
    add al, {base}
    mov byte [rbx + r13], al"""
        oracle = lambda data: (bytes((((b >> shift) & mask) + base) & 0xFF for b in data), 0)

    asm = _chunk_xform_asm(body)
    plan = {
        "algorithm_plan": (
            f"Read 256B chunks from stdin, transform each byte in place using {mode}, write chunk via write(1), and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, al/eax=byte, cl/ecx=bit count.",
    }
    return params_key, spec, "stdin bytes -> extracted nibble/bit bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 14. Streaming Line Metrics
# ---------------------------------------------------------------------------

def _gen_line_metric_u64(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["nonempty", "len_ge", "starts_with", "contains_char"])
    k = rng.randint(2, 16)
    ch = rng.choice([65, 97, 48, 35, 32, 108, 102, 111, 120])

    if mode == "nonempty":
        params_key = "mode=nonempty"
        spec = (
            "Count the number of non-empty lines in stdin (a line is delimited by '\\n', or by EOF if trailing "
            "non-empty bytes exist without a final '\\n'). Print the decimal count followed by '\\n' and exit 0."
        )
        pre = "    xor r14d, r14d\n    xor r15d, r15d\n"
        body = "    cmp byte [rbx + r13], 10\n    jne .not_nl\n    test r14d, r14d\n    jz .nx\n    inc r15\n    xor r14d, r14d\n    jmp .nx\n.not_nl:\n    mov r14d, 1\n.nx:"
        fin = "    test r14d, r14d\n    jz .no_tail\n    inc r15\n.no_tail:\n    mov rax, r15"

        def fn(data: bytes) -> int:
            cnt = 0
            cur = 0
            for b in data:
                if b == 10:
                    if cur > 0:
                        cnt += 1
                    cur = 0
                else:
                    cur = 1
            return cnt + (1 if cur > 0 else 0)
    elif mode == "len_ge":
        params_key = f"mode=len_ge,k={k}"
        spec = (
            f"Count how many lines in stdin (split on '\\n', including any non-empty trailing line without '\\n') "
            f"have length >= {k} bytes (excluding '\\n'). Print the decimal count followed by '\\n' and exit 0."
        )
        pre = "    xor r14d, r14d\n    xor r15d, r15d\n"
        body = f"    cmp byte [rbx + r13], 10\n    jne .not_nl\n    cmp r14, {k}\n    jb .clr\n    inc r15\n.clr:\n    xor r14d, r14d\n    jmp .nx\n.not_nl:\n    inc r14\n.nx:"
        fin = f"    cmp r14, {k}\n    jb .no_tail\n    inc r15\n.no_tail:\n    mov rax, r15"

        def fn(data: bytes) -> int:
            cnt = cur = 0
            for b in data:
                if b == 10:
                    if cur >= k:
                        cnt += 1
                    cur = 0
                else:
                    cur += 1
            return cnt + (1 if cur >= k else 0)
    elif mode == "starts_with":
        params_key = f"mode=starts_with,c={ch}"
        spec = (
            f"Count how many lines in stdin start with byte {_fmt_ch(ch)} (line starts at byte 0 and immediately "
            "after each '\\n'). Print the decimal count followed by '\\n' and exit 0."
        )
        pre = "    mov r14d, 1\n    xor r15d, r15d\n"
        body = (
            f"    mov al, byte [rbx + r13]\n    cmp al, 10\n    jne .not_nl\n    mov r14d, 1\n    jmp .nx\n"
            f".not_nl:\n    test r14d, r14d\n    jz .nx\n    xor r14d, r14d\n    cmp al, {ch}\n    jne .nx\n    inc r15\n.nx:"
        )
        fin = "    mov rax, r15"

        def fn(data: bytes) -> int:
            cnt = 0
            sol = True
            for b in data:
                if b == 10:
                    sol = True
                elif sol:
                    if b == ch:
                        cnt += 1
                    sol = False
            return cnt
    else:
        params_key = f"mode=contains,c={ch}"
        spec = (
            f"Count how many lines in stdin contain at least one occurrence of byte {_fmt_ch(ch)} "
            "(split on '\\n', including any trailing line without '\\n'). Print decimal count + '\\n' and exit 0."
        )
        pre = "    xor r14d, r14d\n    xor r15d, r15d\n"
        body = (
            f"    mov al, byte [rbx + r13]\n    cmp al, 10\n    jne .not_nl\n    add r15, r14\n    xor r14d, r14d\n    jmp .nx\n"
            f".not_nl:\n    cmp al, {ch}\n    jne .nx\n    mov r14d, 1\n.nx:"
        )
        fin = "    add r15, r14\n    mov rax, r15"

        def fn(data: bytes) -> int:
            cnt = seen = 0
            for b in data:
                if b == 10:
                    cnt += seen
                    seen = 0
                elif b == ch:
                    seen = 1
            return cnt + seen

    asm = _chunk_agg_u64_asm(body, pre_loop_asm=pre, finish_asm=fin)
    oracle = lambda data: (f"{fn(data)}\n".encode(), 0)
    inputs = _text_inputs(rng)
    cc = bytes([ch])
    inputs[2] = cc + b"first\nno\n" + cc + b"second\nmid" + cc + b"line"
    plan = {
        "algorithm_plan": (
            f"Stream stdin in 256B chunks tracking per-line state in r14 and matching line count in r15 ({mode}). "
            "Handle any trailing non-newline line at EOF, print r15 via print_u64_nl, and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14=per-line state, r15=line count.",
    }
    return params_key, spec, "stdin lines -> decimal count + \\n, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 15. First / Last Byte Position Search
# ---------------------------------------------------------------------------

def _gen_byte_position_search(rng: random.Random, variant: int) -> GenReturn:
    which = rng.choice(["first", "last"])
    target = rng.choice([10, 32, 44, 48, 58, 65, 97, 101, 111, 120, 42, 35])
    params_key = f"which={which},c={target}"
    spec = (
        f"Read raw bytes from stdin until EOF and find the 0-based byte index of the {which} occurrence of "
        f"{_fmt_ch(target)}. If found, print the decimal index followed by '\\n'; if not found, print '-1\\n'. Exit 0."
    )
    if which == "first":
        body = (
            f"    cmp byte [rbx + r13], {target}\n    jne .nx\n    cmp r15, -1\n    jne .nx\n    mov r15, r14\n.nx:\n    inc r14"
        )
    else:
        body = f"    cmp byte [rbx + r13], {target}\n    jne .nx\n    mov r15, r14\n.nx:\n    inc r14"

    asm = (
        _NASM_HEADER
        + "    xor r14d, r14d\n    mov r15, -1\n"
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
.acc:
{body}
    inc r13
    cmp r13, r12
    jl .acc
    jmp .r_read
.done:
    add rsp, 256
    cmp r15, -1
    jne .found
    lea rsi, [rel neg1_str]
    mov edx, 3
    mov edi, 1
    mov eax, 1
    syscall
    jmp .exit0
.found:
    mov rax, r15
    call print_u64_nl
.exit0:
"""
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_U64_NL
        + "__rodata_start:\nneg1_str: db '-', '1', 10\n"
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        idx = data.find(target) if which == "first" else data.rfind(target)
        return f"{idx}\n".encode(), 0

    inputs = _stream_inputs(rng)
    inputs[1] = b"zzz"
    inputs[2] = bytes([target])
    inputs[3] = b"ab" + bytes([target]) + b"cd" + bytes([target]) + b"ef"
    plan = {
        "algorithm_plan": (
            f"Scan stdin in 256B chunks tracking stream offset in r14 and {which} match index in r15 (init -1). "
            "At EOF, write .rodata '-1\\n' if r15==-1 else print r15 via print_u64_nl, and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=chunk idx, r14=global offset, r15=found index (-1 if none).",
    }
    return params_key, spec, "stdin bytes -> 0-based decimal index or -1 + \\n, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 16. Single Unsigned Int Polynomial / Digit Ops
# ---------------------------------------------------------------------------

def _gen_parse_uint_quad_or_digits(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["quad_mod", "digit_sum", "rev_digits", "div_plus_mod", "xor_mod"])
    parse_prefix = (
        _NASM_HEADER
        + "    xor r14d, r14d\n    xor r15d, r15d\n"
        + _read_all_stdin_chunked_loop(".r", ".done")
        + """\
.ploop:
    movzx eax, byte [rbx + r13]
    sub eax, '0'
    cmp eax, 9
    ja .not_dig
    cmp r15d, 2
    je .nx
    mov r15d, 1
    imul r14, r14, 10
    add r14, rax
    jmp .nx
.not_dig:
    cmp r15d, 1
    jne .nx
    mov r15d, 2
.nx:
    inc r13
    cmp r13, r12
    jl .ploop
    jmp .r_read
.done:
    add rsp, 256
"""
    )

    if mode == "quad_mod":
        a = rng.randint(1, 19)
        b = rng.randint(0, 31)
        c = rng.randint(0, 97)
        m = rng.randint(17, 9973)
        params_key = f"quad:a={a},b={b},c={c},m={m}"
        spec = (
            "Read stdin and parse the first contiguous run of ASCII decimal digits as unsigned integer n (0 if absent). "
            f"Compute ({a}*n*n + {b}*n + {c}) mod {m}, print the decimal result followed by '\\n', and exit 0."
        )
        fin = f"""\
    mov rax, r14
    xor edx, edx
    mov r8d, {m}
    div r8
    mov r14, rdx
    imul rax, r14, {a}
    imul rax, r14
    imul rcx, r14, {b}
    add rax, rcx
    add rax, {c}
    xor edx, edx
    div r8
    mov rax, rdx"""
        fn = lambda n: (a * n * n + b * n + c) % m
    elif mode == "digit_sum":
        scale = rng.randint(1, 9)
        off = rng.randint(0, 20)
        params_key = f"dsum:s={scale},off={off}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), compute the sum of its base-10 digits "
            f"dsum(n), and print ({scale} * dsum(n) + {off}) in decimal followed by '\\n'. Exit 0."
        )
        fin = f"""\
    mov rax, r14
    xor r15d, r15d
    mov ecx, 10
.dlp:
    test rax, rax
    jz .ddone
    xor edx, edx
    div rcx
    add r15, rdx
    jmp .dlp
.ddone:
    imul rax, r15, {scale}
    add rax, {off}"""
        fn = lambda n: scale * sum(int(ch) for ch in str(n)) + off
    elif mode == "rev_digits":
        add_k = rng.randint(0, 50)
        params_key = f"rev:add={add_k}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), reverse its base-10 digits "
            f"to get rev(n) (e.g. 120 -> 21, 0 -> 0), and print (rev(n) + {add_k}) in decimal followed by '\\n'. Exit 0."
        )
        fin = f"""\
    mov rax, r14
    xor r15d, r15d
    mov ecx, 10
.rlp:
    test rax, rax
    jz .rdone
    xor edx, edx
    div rcx
    imul r15, r15, 10
    add r15, rdx
    jmp .rlp
.rdone:
    lea rax, [r15 + {add_k}]"""
        fn = lambda n: int(str(n)[::-1]) + add_k
    elif mode == "div_plus_mod":
        d = rng.randint(3, 97)
        params_key = f"divmod:d={d}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), compute (n // "
            f"{d}) + (n mod {d}), print the decimal result followed by '\\n', and exit 0."
        )
        fin = f"""\
    mov rax, r14
    xor edx, edx
    mov ecx, {d}
    div rcx
    add rax, rdx"""
        fn = lambda n: (n // d) + (n % d)
    else:
        mask = rng.randint(1, 4095)
        m = rng.randint(13, 9973)
        params_key = f"xormod:k={mask},m={m}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), compute ((n XOR "
            f"0x{mask:x}) mod {m}), print the decimal result followed by '\\n', and exit 0."
        )
        fin = f"""\
    mov rax, r14
    xor rax, {mask}
    xor edx, edx
    mov ecx, {m}
    div rcx
    mov rax, rdx"""
        fn = lambda n: (n ^ mask) % m

    asm = parse_prefix + fin + "\n    call print_u64_nl\n" + _NASM_EXIT_ZERO + _NASM_PRINT_U64_NL

    def oracle(data: bytes) -> tuple[bytes, int]:
        m_re = re.search(rb"[0-9]+", data)
        n = int(m_re.group(0)) if m_re else 0
        return f"{fn(n)}\n".encode(), 0

    plan = {
        "algorithm_plan": (
            f"Stream stdin in 256B chunks parsing the first contiguous decimal digit run into r14 (r15d tracks state 0/1/2). "
            f"At EOF, evaluate {mode}, print via print_u64_nl, and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14=parsed uint n, r15d=parser state/acc.",
    }
    return params_key, spec, "stdin uint -> decimal result + \\n, exit 0", asm, _make_tests(oracle, _uint_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 17. Base Conversion (Decimal <-> Hex / Binary)
# ---------------------------------------------------------------------------

def _gen_base_convert_uint(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["dec_to_hex_fixed", "parse_hex_mod", "parse_bin_mod"])
    if mode == "dec_to_hex_fixed":
        digits = rng.choice([2, 4, 8])
        add_k = rng.randint(0, 255)
        params_key = f"dec2hex:d={digits},add={add_k}"
        mask = (1 << (4 * digits)) - 1
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), compute "
            f"v = (n + {add_k}) & 0x{mask:x}, and print v as exactly {digits} zero-padded lowercase hex digits "
            "followed by '\\n'. Exit 0."
        )
        asm = (
            _NASM_HEADER
            + "    xor r14d, r14d\n    xor r15d, r15d\n"
            + _read_all_stdin_chunked_loop(".r", ".done")
            + """\
.plp:
    movzx eax, byte [rbx + r13]
    sub eax, '0'
    cmp eax, 9
    ja .nd
    cmp r15d, 2
    je .nx
    mov r15d, 1
    imul r14, r14, 10
    add r14, rax
    jmp .nx
.nd:
    cmp r15d, 1
    jne .nx
    mov r15d, 2
.nx:
    inc r13
    cmp r13, r12
    jl .plp
    jmp .r_read
.done:
    add rsp, 256
"""
            + f"""\
    lea rax, [r14 + {add_k}]
    mov r12d, {digits}
    call print_hex_nl
"""
            + _NASM_EXIT_ZERO
            + _NASM_PRINT_HEX_NL
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            m_re = re.search(rb"[0-9]+", data)
            n = int(m_re.group(0)) if m_re else 0
            v = (n + add_k) & mask
            return f"{v:0{digits}x}\n".encode(), 0

        inputs = _uint_inputs(rng)
    elif mode == "parse_hex_mod":
        a = rng.randint(1, 15)
        b = rng.randint(0, 99)
        m = rng.randint(17, 9973)
        params_key = f"hex2dec:a={a},b={b},m={m}"
        spec = (
            "Read stdin and parse all ASCII hexadecimal digits ('0'-'9', 'a'-'f', 'A'-'F') in order as a single "
            f"unsigned 64-bit integer x (ignoring non-hex bytes; 0 if none). Compute ({a}*x + {b}) mod {m}, "
            "print in decimal followed by '\\n', and exit 0."
        )
        asm = _chunk_agg_u64_asm(
            """\
    movzx eax, byte [rbx + r13]
    cmp al, '0'
    jb .nx
    cmp al, '9'
    ja .chk_u
    sub eax, '0'
    jmp .acc_h
.chk_u:
    cmp al, 'A'
    jb .nx
    cmp al, 'F'
    ja .chk_l
    sub eax, ('A' - 10)
    jmp .acc_h
.chk_l:
    cmp al, 'a'
    jb .nx
    cmp al, 'f'
    ja .nx
    sub eax, ('a' - 10)
.acc_h:
    shl r14, 4
    or r14, rax
.nx:""",
            pre_loop_asm="    xor r14d, r14d\n",
            finish_asm=f"    imul rax, r14, {a}\n    add rax, {b}\n    xor edx, edx\n    mov ecx, {m}\n    div rcx\n    mov rax, rdx",
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            val = 0
            for ch in data:
                if 48 <= ch <= 57:
                    val = ((val << 4) | (ch - 48)) & 0xFFFFFFFFFFFFFFFF
                elif 65 <= ch <= 70:
                    val = ((val << 4) | (ch - 55)) & 0xFFFFFFFFFFFFFFFF
                elif 97 <= ch <= 102:
                    val = ((val << 4) | (ch - 87)) & 0xFFFFFFFFFFFFFFFF
            return f"{(a * val + b) % m}\n".encode(), 0

        inputs = [
            b"", b"0\n", b"f\n", b"FF\n", b"1a2B\n", b"0xdeadbeef\n",
            b"no hex here! zzz\n", f"{rng.randint(1, 65535):x}\n".encode(),
            f"{rng.randint(1, 999999):X}\n".encode(), b"cafe babe\n",
            b"12345678\n", b"000a0b\n",
        ]
    else:
        a = rng.randint(1, 19)
        b = rng.randint(0, 99)
        m = rng.randint(17, 9973)
        params_key = f"bin2dec:a={a},b={b},m={m}"
        spec = (
            "Read stdin and parse all ASCII binary digits ('0' and '1') in order as a single unsigned 64-bit integer x "
            f"(ignoring all other bytes; 0 if none). Compute ({a}*x + {b}) mod {m}, print in decimal + '\\n', and exit 0."
        )
        asm = _chunk_agg_u64_asm(
            """\
    movzx eax, byte [rbx + r13]
    sub eax, '0'
    cmp eax, 1
    ja .nx
    shl r14, 1
    or r14, rax
.nx:""",
            pre_loop_asm="    xor r14d, r14d\n",
            finish_asm=f"    imul rax, r14, {a}\n    add rax, {b}\n    xor edx, edx\n    mov ecx, {m}\n    div rcx\n    mov rax, rdx",
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            val = 0
            for ch in data:
                if ch in (48, 49):
                    val = ((val << 1) | (ch - 48)) & 0xFFFFFFFFFFFFFFFF
            return f"{(a * val + b) % m}\n".encode(), 0

        inputs = [
            b"", b"0\n", b"1\n", b"10101\n", b"11111111\n", b"0b10110011\n",
            b"none\n", f"{rng.randint(1, 4095):b}\n".encode(),
            f"{rng.randint(1, 65535):b}\n".encode(), b"1 0 1 1 0\n",
            b"00001001\n", b"110101010101\n",
        ]

    plan = {
        "algorithm_plan": f"Stream stdin in 256B chunks performing base conversion ({mode}), format output via helper, and exit 0.",
        "register_map": "rbx=256B stack buf, r12=read len/hex digits, r13=idx, r14=accumulated value.",
    }
    return params_key, spec, "stdin number -> base-converted output + \\n, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 18. Multi-Integer Stream Reducer
# ---------------------------------------------------------------------------

def _gen_multi_uint_stream_reduce(rng: random.Random, variant: int) -> GenReturn:
    op = rng.choice(["sum_mod", "xor_all", "max_val", "count_ge", "count_even"])
    mod = rng.randint(17, 9973)
    thresh = rng.randint(5, 250)

    if op == "sum_mod":
        params_key = f"sum_mod:m={mod}"
        spec = (
            "Extract all contiguous ASCII decimal unsigned integers from stdin (0 if none), compute their sum "
            f"modulo {mod}, print the decimal result followed by '\\n', and exit 0."
        )
        flush_code = "    add r15, r14"
        pre = "    xor r14d, r14d\n    xor r15d, r15d\n    xor ebp, ebp\n"
        fin = f"    mov rax, r15\n    xor edx, edx\n    mov ecx, {mod}\n    div rcx\n    mov rax, rdx"
        fn = lambda nums: sum(nums) % mod
    elif op == "xor_all":
        params_key = "xor_all"
        spec = (
            "Extract all contiguous ASCII decimal unsigned integers from stdin, compute the bitwise XOR of all "
            "extracted integers (0 if none), print the decimal result followed by '\\n', and exit 0."
        )
        flush_code = "    xor r15, r14"
        pre = "    xor r14d, r14d\n    xor r15d, r15d\n    xor ebp, ebp\n"
        fin = "    mov rax, r15"

        def fn(nums: list[int]) -> int:
            x = 0
            for v in nums:
                x ^= v
            return x
    elif op == "max_val":
        params_key = "max_val"
        spec = (
            "Extract all contiguous ASCII decimal unsigned integers from stdin and print the maximum value "
            "(0 if stdin contains no digits) followed by '\\n'. Exit 0."
        )
        flush_code = "    cmp r14, r15\n    jbe .fl_end\n    mov r15, r14\n.fl_end:"
        pre = "    xor r14d, r14d\n    xor r15d, r15d\n    xor ebp, ebp\n"
        fin = "    mov rax, r15"
        fn = lambda nums: max(nums) if nums else 0
    elif op == "count_ge":
        params_key = f"count_ge:t={thresh}"
        spec = (
            f"Extract all contiguous ASCII decimal unsigned integers from stdin and count how many are >= {thresh}. "
            "Print the decimal count followed by '\\n' and exit 0."
        )
        flush_code = f"    cmp r14, {thresh}\n    jb .fl_end\n    inc r15\n.fl_end:"
        pre = "    xor r14d, r14d\n    xor r15d, r15d\n    xor ebp, ebp\n"
        fin = "    mov rax, r15"
        fn = lambda nums: sum(1 for v in nums if v >= thresh)
    else:
        rem = rng.choice([0, 1])
        parity = "even" if rem == 0 else "odd"
        params_key = f"count_parity:{parity}"
        spec = (
            f"Extract all contiguous ASCII decimal unsigned integers from stdin and count how many are {parity}. "
            "Print the decimal count followed by '\\n' and exit 0."
        )
        branch = "jnz .fl_end" if rem == 0 else "jz .fl_end"
        flush_code = f"    test r14b, 1\n    {branch}\n    inc r15\n.fl_end:"
        pre = "    xor r14d, r14d\n    xor r15d, r15d\n    xor ebp, ebp\n"
        fin = "    mov rax, r15"
        fn = lambda nums: sum(1 for v in nums if (v & 1) == rem)

    asm = (
        _NASM_HEADER
        + pre
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
.plp:
    movzx eax, byte [rbx + r13]
    sub eax, '0'
    cmp eax, 9
    ja .nd
    mov ebp, 1
    imul r14, r14, 10
    add r14, rax
    jmp .nx
.nd:
    test ebp, ebp
    jz .nx
    call flush_num
.nx:
    inc r13
    cmp r13, r12
    jl .plp
    jmp .r_read
.done:
    add rsp, 256
    test ebp, ebp
    jz .no_tail
    call flush_num
.no_tail:
{fin}
    call print_u64_nl
"""
        + _NASM_EXIT_ZERO
        + f"flush_num:\n{flush_code}\n    xor r14d, r14d\n    xor ebp, ebp\n    ret\n"
        + _NASM_PRINT_U64_NL
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        nums = [int(m.group(0)) for m in re.finditer(rb"[0-9]+", data)]
        return f"{fn(nums)}\n".encode(), 0

    plan = {
        "algorithm_plan": (
            f"Stream 256B chunks extracting every decimal integer into r14 (ebp=in_num flag). On any non-digit "
            f"(and at EOF if ebp==1), call flush_num to fold r14 into r15 ({op}), then print result via print_u64_nl."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14=cur int, r15=reduced acc, ebp=in_num flag.",
    }
    return params_key, spec, "stdin ints -> reduced decimal + \\n, exit 0", asm, _make_tests(oracle, _multi_uint_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 19. Small Integer Recurrence / Modular Arithmetic
# ---------------------------------------------------------------------------

def _gen_small_recurrence_uint(rng: random.Random, variant: int) -> GenReturn:
    kind = rng.choice(["lin_rec", "fib_mod", "pow_mod", "fact_mod"])
    mod = rng.randint(17, 9973)
    parse_prefix = (
        _NASM_HEADER
        + "    xor r14d, r14d\n    xor r15d, r15d\n"
        + _read_all_stdin_chunked_loop(".r", ".done")
        + """\
.plp:
    movzx eax, byte [rbx + r13]
    sub eax, '0'
    cmp eax, 9
    ja .nd
    cmp r15d, 2
    je .nx
    mov r15d, 1
    imul r14, r14, 10
    add r14, rax
    jmp .nx
.nd:
    cmp r15d, 1
    jne .nx
    mov r15d, 2
.nx:
    inc r13
    cmp r13, r12
    jl .plp
    jmp .r_read
.done:
    add rsp, 256
    cmp r14, 60
    jbe .n_ok
    mov r14d, 60
.n_ok:
"""
    )

    if kind == "lin_rec":
        x0 = rng.randint(0, mod - 1)
        a = rng.randint(2, 23)
        b = rng.randint(1, 97)
        params_key = f"lin:x0={x0},a={a},b={b},m={mod}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), clamp n = min(n, 60), "
            f"and compute x_n where x_0 = {x0} and x_{{i+1}} = ({a} * x_i + {b}) mod {mod}. "
            "Print x_n in decimal followed by '\\n' and exit 0."
        )
        body = f"""\
    mov rax, {x0}
    mov r8d, {mod}
.lp:
    test r14, r14
    jz .out
    imul rax, rax, {a}
    add rax, {b}
    xor edx, edx
    div r8
    mov rax, rdx
    dec r14
    jmp .lp
.out:"""

        def fn(n: int) -> int:
            n = min(n, 60)
            x = x0
            for _ in range(n):
                x = (a * x + b) % mod
            return x
    elif kind == "fib_mod":
        f0 = rng.randint(0, 9)
        f1 = rng.randint(1, 9)
        params_key = f"fib:f0={f0},f1={f1},m={mod}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), clamp n = min(n, 60), "
            f"and compute F_n mod {mod} where F_0 = {f0}, F_1 = {f1}, F_i = (F_{{i-1}} + F_{{i-2}}) mod {mod}. "
            "Print the decimal result followed by '\\n' and exit 0."
        )
        body = f"""\
    mov rax, {f0}
    mov r9, {f1}
    mov r8d, {mod}
.lp:
    test r14, r14
    jz .out
    lea rcx, [rax + r9]
    cmp rcx, r8
    jb .no_sub
    sub rcx, r8
.no_sub:
    mov rax, r9
    mov r9, rcx
    dec r14
    jmp .lp
.out:
    xor edx, edx
    div r8
    mov rax, rdx"""

        def fn(n: int) -> int:
            n = min(n, 60)
            a0, a1 = f0, f1
            for _ in range(n):
                a0, a1 = a1, (a0 + a1) % mod
            return a0 % mod
    elif kind == "pow_mod":
        base = rng.randint(2, 31)
        params_key = f"pow:base={base},m={mod}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), clamp n = min(n, 60), "
            f"and compute ({base}^n) mod {mod}. Print the decimal result followed by '\\n' and exit 0."
        )
        body = f"""\
    mov eax, 1
    mov r8d, {mod}
.lp:
    test r14, r14
    jz .out
    imul rax, rax, {base}
    xor edx, edx
    div r8
    mov rax, rdx
    dec r14
    jmp .lp
.out:"""
        fn = lambda n: pow(base, min(n, 60), mod)
    else:
        params_key = f"fact:m={mod}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), clamp n = min(n, 60), "
            f"and compute (n! mod {mod}) (with 0! = 1). Print the decimal result followed by '\\n' and exit 0."
        )
        body = f"""\
    mov eax, 1
    mov ecx, 1
    mov r8d, {mod}
.lp:
    cmp rcx, r14
    ja .out
    imul rax, rcx
    xor edx, edx
    div r8
    mov rax, rdx
    inc rcx
    jmp .lp
.out:"""

        def fn(n: int) -> int:
            n = min(n, 60)
            r = 1
            for i in range(1, n + 1):
                r = (r * i) % mod
            return r

    asm = parse_prefix + body + "\n    call print_u64_nl\n" + _NASM_EXIT_ZERO + _NASM_PRINT_U64_NL

    def oracle(data: bytes) -> tuple[bytes, int]:
        m_re = re.search(rb"[0-9]+", data)
        n = int(m_re.group(0)) if m_re else 0
        return f"{fn(n)}\n".encode(), 0

    inputs = [
        b"", b"0\n", b"1\n", b"2\n", b"3\n", b"5\n", b"10\n", b"25\n",
        f"{rng.randint(6, 45)}\n".encode(), b"60\n", b"999\n", b"n=17 ok\n",
    ]
    plan = {
        "algorithm_plan": (
            f"Parse first unsigned decimal integer into r14, clamp to 60, iterate {kind} modulo {mod} in rax, "
            "print via print_u64_nl, and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r14=clamped n, rax=recurrence value, r8d=modulus.",
    }
    return params_key, spec, "stdin n -> recurrence mod M + \\n, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 20. Two-Unsigned-Int Math / Bitwise / GCD
# ---------------------------------------------------------------------------

def _gen_two_uint_math_ops(rng: random.Random, variant: int) -> GenReturn:
    op = rng.choice(["gcd_plus", "abs_diff_scale", "min_max_mix", "bit_xor_add", "safe_div_add"])
    k = rng.randint(0, 99)
    a = rng.randint(1, 15)
    b = rng.randint(1, 15)

    parse_two = (
        _NASM_HEADER
        + "    xor r14d, r14d\n    xor r15d, r15d\n    xor ebp, ebp\n"
        + _read_all_stdin_chunked_loop(".r", ".done")
        + """\
.plp:
    movzx eax, byte [rbx + r13]
    sub eax, '0'
    cmp eax, 9
    ja .nd
    cmp ebp, 0
    je .s0
    cmp ebp, 1
    je .a0
    cmp ebp, 2
    je .s1
    cmp ebp, 3
    je .a1
    jmp .nx
.s0:
    mov ebp, 1
.a0:
    imul r14, r14, 10
    add r14, rax
    jmp .nx
.s1:
    mov ebp, 3
.a1:
    imul r15, r15, 10
    add r15, rax
    jmp .nx
.nd:
    cmp ebp, 1
    jne .c3
    mov ebp, 2
    jmp .nx
.c3:
    cmp ebp, 3
    jne .nx
    mov ebp, 4
.nx:
    inc r13
    cmp r13, r12
    jl .plp
    jmp .r_read
.done:
    add rsp, 256
"""
    )

    if op == "gcd_plus":
        params_key = f"gcd:k={k}"
        spec = (
            "Parse the first two unsigned decimal integers x and y from stdin (defaulting missing values to 0). "
            f"Compute gcd(x, y) + {k} (with gcd(a, 0) = a), print in decimal followed by '\\n', and exit 0."
        )
        fin = f"""\
    mov rax, r14
    mov rcx, r15
.glp:
    test rcx, rcx
    jz .gdone
    xor edx, edx
    div rcx
    mov rax, rcx
    mov rcx, rdx
    jmp .glp
.gdone:
    add rax, {k}"""
        import math
        fn = lambda x, y: math.gcd(x, y) + k
    elif op == "abs_diff_scale":
        params_key = f"absdiff:a={a},k={k}"
        spec = (
            "Parse the first two unsigned decimal integers x and y from stdin (default 0). "
            f"Compute {a} * |x - y| + {k}, print in decimal followed by '\\n', and exit 0."
        )
        fin = f"""\
    mov rax, r14
    sub rax, r15
    jae .pos
    neg rax
.pos:
    imul rax, rax, {a}
    add rax, {k}"""
        fn = lambda x, y: a * abs(x - y) + k
    elif op == "min_max_mix":
        params_key = f"minmax:a={a},b={b}"
        spec = (
            "Parse the first two unsigned decimal integers x and y from stdin (default 0). "
            f"Compute ({a} * min(x, y) + {b} * max(x, y)), print in decimal followed by '\\n', and exit 0."
        )
        fin = f"""\
    cmp r14, r15
    jbe .ord
    xchg r14, r15
.ord:
    imul rax, r14, {a}
    imul rcx, r15, {b}
    add rax, rcx"""
        fn = lambda x, y: a * min(x, y) + b * max(x, y)
    elif op == "bit_xor_add":
        params_key = f"xoradd:k={k}"
        spec = (
            "Parse the first two unsigned decimal integers x and y from stdin (default 0). "
            f"Compute ((x XOR y) + {k}), print in decimal followed by '\\n', and exit 0."
        )
        fin = f"    mov rax, r14\n    xor rax, r15\n    add rax, {k}"
        fn = lambda x, y: (x ^ y) + k
    else:
        params_key = f"safediv:k={k}"
        spec = (
            "Parse the first two unsigned decimal integers x and y from stdin (default 0). "
            f"If y == 0, print {k}; otherwise print (x // y) + (x mod y) + {k} in decimal followed by '\\n'. Exit 0."
        )
        fin = f"""\
    test r15, r15
    jz .zero_div
    mov rax, r14
    xor edx, edx
    div r15
    add rax, rdx
    add rax, {k}
    jmp .pout
.zero_div:
    mov eax, {k}
.pout:"""
        fn = lambda x, y: k if y == 0 else ((x // y) + (x % y) + k)

    asm = parse_two + fin + "\n    call print_u64_nl\n" + _NASM_EXIT_ZERO + _NASM_PRINT_U64_NL

    def oracle(data: bytes) -> tuple[bytes, int]:
        ms = list(re.finditer(rb"[0-9]+", data))
        x = int(ms[0].group(0)) if len(ms) >= 1 else 0
        y = int(ms[1].group(0)) if len(ms) >= 2 else 0
        return f"{fn(x, y)}\n".encode(), 0

    inputs = [
        b"", b"0 0\n", b"12 0\n", b"0 18\n", b"48 18\n", b"100 35\n",
        b"17, 99\n", f"{rng.randint(1, 5000)} {rng.randint(1, 5000)}\n".encode(),
        f"{rng.randint(10, 999)} {rng.randint(10, 999)} 9999\n".encode(),
        b"x=77 y=77\n", b"a" * 255 + b"84 36\n", b"1000 333\n",
    ]
    plan = {
        "algorithm_plan": (
            f"Stream stdin extracting the first two decimal integers into r14 and r15 (ebp state 0..4). "
            f"Compute {op}, print decimal + '\\n' via print_u64_nl, and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r14=x, r15=y, ebp=parser state (0..4), rax=result.",
    }
    return params_key, spec, "stdin 2 uints -> decimal result + \\n, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 21. Small Stack Buffer Reverse / Rotate / Tail / Palindrome
# ---------------------------------------------------------------------------

def _gen_stack_buf_reverse_rot(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["reverse", "rot_left", "tail_k", "palindrome"])
    k = rng.randint(1, 12)
    read_256 = """\
    sub rsp, 256
    mov rbx, rsp
    xor r12d, r12d
.r_read:
    mov rdx, 256
    sub rdx, r12
    jle .done
    lea rsi, [rbx + r12]
    xor eax, eax
    xor edi, edi
    syscall
    test rax, rax
    jle .done
    add r12, rax
    jmp .r_read
.done:
"""

    if mode == "reverse":
        xk = rng.choice([0, rng.randint(1, 63)])
        params_key = f"reverse:xor={xk}"
        xor_desc = f" and XOR each byte with 0x{xk:02x} ({xk})" if xk else ""
        spec = (
            f"Read up to 256 bytes from stdin until EOF, reverse the byte sequence{xor_desc}, "
            "write the result to stdout, and exit 0."
        )
        xor_line = f"    xor al, {xk}\n    xor dl, {xk}\n" if xk else ""
        asm = (
            _NASM_HEADER
            + read_256
            + f"""\
    test r12, r12
    jz .out
    xor r13d, r13d
    lea r14, [r12 - 1]
.swp:
    cmp r13, r14
    jg .wout
    mov al, byte [rbx + r13]
    mov dl, byte [rbx + r14]
{xor_line}    mov byte [rbx + r13], dl
    mov byte [rbx + r14], al
    inc r13
    dec r14
    jmp .swp
.wout:
    mov rdx, r12
    mov rsi, rbx
    mov edi, 1
    mov eax, 1
    syscall
.out:
    add rsp, 256
"""
            + _NASM_EXIT_ZERO
        )
        oracle = lambda data: (bytes((b ^ xk) for b in reversed(data[:256])), 0)
    elif mode == "rot_left":
        params_key = f"rot_left:k={k}"
        spec = (
            f"Read up to 256 bytes from stdin (length n). If n > 0, cyclically rotate the buffer left by "
            f"r = ({k} mod n) bytes (emitting bytes [r..n-1] followed by [0..r-1]) to stdout, and exit 0."
        )
        asm = (
            _NASM_HEADER
            + read_256
            + f"""\
    test r12, r12
    jz .out
    mov eax, {k}
    xor edx, edx
    div r12
    mov r14, rdx
    mov rdx, r12
    sub rdx, r14
    lea rsi, [rbx + r14]
    mov edi, 1
    mov eax, 1
    syscall
    test r14, r14
    jz .out
    mov rdx, r14
    mov rsi, rbx
    mov edi, 1
    mov eax, 1
    syscall
.out:
    add rsp, 256
"""
            + _NASM_EXIT_ZERO
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            d = data[:256]
            if not d:
                return b"", 0
            r = k % len(d)
            return d[r:] + d[:r], 0
    elif mode == "tail_k":
        params_key = f"tail:k={k}"
        spec = (
            f"Read up to 256 bytes from stdin until EOF and write only the last {k} bytes (or all bytes if "
            f"fewer than {k} were read) to stdout. Exit 0."
        )
        asm = (
            _NASM_HEADER
            + read_256
            + f"""\
    test r12, r12
    jz .out
    mov r14, r12
    cmp r14, {k}
    jbe .emit
    mov r14d, {k}
.emit:
    mov rsi, rbx
    add rsi, r12
    sub rsi, r14
    mov rdx, r14
    mov edi, 1
    mov eax, 1
    syscall
.out:
    add rsp, 256
"""
            + _NASM_EXIT_ZERO
        )
        oracle = lambda data: (data[:256][-k:], 0)
    else:
        strip_nl = rng.choice([True, False])
        params_key = f"palin:strip_nl={int(strip_nl)}"
        strip_desc = " (ignoring a single trailing '\\n' if present)" if strip_nl else ""
        spec = (
            f"Read up to 256 bytes from stdin{strip_desc} and check whether the byte sequence is a palindrome. "
            "Print 'YES\\n' and exit 0 if so; otherwise print 'NO\\n' and exit 1."
        )
        strip_asm = (
            "    test r12, r12\n    jz .chk\n    cmp byte [rbx + r12 - 1], 10\n    jne .chk\n    dec r12\n.chk:"
            if strip_nl
            else ""
        )
        asm = (
            _NASM_HEADER
            + read_256
            + strip_asm
            + """\
    xor r13d, r13d
    lea r14, [r12 - 1]
.plp:
    cmp r13, r14
    jge .yes
    mov al, byte [rbx + r13]
    cmp al, byte [rbx + r14]
    jne .no
    inc r13
    dec r14
    jmp .plp
.no:
    add rsp, 256
    lea rsi, [rel no_s]
    mov edx, 3
    mov edi, 1
    mov eax, 1
    syscall
    mov edi, 1
    jmp .ex
.yes:
    add rsp, 256
    lea rsi, [rel yes_s]
    mov edx, 4
    mov edi, 1
    mov eax, 1
    syscall
    xor edi, edi
.ex:
"""
            + _NASM_EXIT_EDI
            + "__rodata_start:\nyes_s: db 'Y','E','S',10\nno_s: db 'N','O',10\n"
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            d = data[:256]
            if strip_nl and d.endswith(b"\n"):
                d = d[:-1]
            return (b"YES\n", 0) if d == d[::-1] else (b"NO\n", 1)

    inputs = [
        b"", b"a", b"ab", b"aba", b"abba\n", b"racecar\n", b"hello\n",
        b"0123456789\n", b"xyzzyx", b"abcdef0123456789" * 4,
        bytes(rng.randrange(33, 126) for _ in range(40)),
        b"A" * 100 + b"B" * 50 + b"A" * 100,
    ]
    plan = {
        "algorithm_plan": (
            f"Read up to 256 bytes into a stack buffer (looping read(0) until EOF or 256B full), "
            f"apply {mode} using r12=len and index registers r13/r14, emit output, and exit."
        ),
        "register_map": "rbx=256B stack buf, r12=total bytes read, r13=left idx, r14=right idx/offset.",
    }
    return params_key, spec, f"stdin (<=256B) -> {mode} result", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 22. Tiny Single-Byte Command Accumulator VM
# ---------------------------------------------------------------------------

def _gen_tiny_accum_vm(rng: random.Random, variant: int) -> GenReturn:
    init = rng.randint(0, 50)
    d_add = rng.randint(1, 25)
    d_sub = rng.randint(1, 25)
    d_mul = rng.randint(2, 7)
    d_xor = rng.randint(1, 63)
    mod = rng.randint(17, 9973)
    ch_set = rng.choice([("+", "-", "*", "^", "r"), ("a", "s", "m", "x", "z"), ("I", "D", "M", "X", "R")])
    c_add, c_sub, c_mul, c_xor, c_rst = ch_set
    params_key = f"ops={''.join(ch_set)},i={init},+{d_add},-{d_sub},*{d_mul},^{d_xor},m={mod}"

    spec = (
        f"Execute a tiny accumulator bytecode interpreter over stdin with unsigned 64-bit register acc = {init}. "
        f"For each byte read from stdin: '{c_add}' -> acc = (acc + {d_add}) mod {mod}; "
        f"'{c_sub}' -> acc = (acc + {mod} - {d_sub}) mod {mod}; "
        f"'{c_mul}' -> acc = (acc * {d_mul}) mod {mod}; "
        f"'{c_xor}' -> acc = (acc XOR {d_xor}) mod {mod}; "
        f"'{c_rst}' -> acc = {init}; ignore all other bytes. "
        "At EOF, print acc in decimal followed by '\\n' and exit 0."
    )
    asm = _chunk_agg_u64_asm(
        f"""\
    mov al, byte [rbx + r13]
    cmp al, '{c_add}'
    jne .c_sub
    add r14, {d_add}
    jmp .mod
.c_sub:
    cmp al, '{c_sub}'
    jne .c_mul
    add r14, {mod - d_sub}
    jmp .mod
.c_mul:
    cmp al, '{c_mul}'
    jne .c_xor
    imul r14, r14, {d_mul}
    jmp .mod
.c_xor:
    cmp al, '{c_xor}'
    jne .c_rst
    xor r14, {d_xor}
    jmp .mod
.c_rst:
    cmp al, '{c_rst}'
    jne .nx
    mov r14d, {init}
    jmp .nx
.mod:
    mov rax, r14
    xor edx, edx
    div r15
    mov r14, rdx
.nx:""",
        pre_loop_asm=f"    mov r14d, {init % mod}\n    mov r15d, {mod}\n",
        finish_asm="    mov rax, r14",
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        acc = init % mod
        for b in data:
            ch = chr(b)
            if ch == c_add:
                acc = (acc + d_add) % mod
            elif ch == c_sub:
                acc = (acc + mod - d_sub) % mod
            elif ch == c_mul:
                acc = (acc * d_mul) % mod
            elif ch == c_xor:
                acc = (acc ^ d_xor) % mod
            elif ch == c_rst:
                acc = init % mod
        return f"{acc}\n".encode(), 0

    ops_b = [c.encode() for c in ch_set]
    inputs = [
        b"",
        ops_b[0] * 3,
        ops_b[1] * 2,
        ops_b[0] + ops_b[2] + ops_b[3],
        ops_b[0] * 4 + ops_b[4] + ops_b[1],
        b"noise " + ops_b[0] + b" " + ops_b[2] + b"\n",
        b"".join(rng.choice(ops_b) for _ in range(15)),
        b"".join(rng.choice(ops_b + [b" ", b"\n"]) for _ in range(40)),
        b"".join(rng.choice(ops_b) for _ in range(80)),
        ops_b[2] * 6 + ops_b[3] * 3,
        ops_b[4] + ops_b[0] * 2 + ops_b[2] + ops_b[1],
        b"".join(rng.choice(ops_b) for _ in range(280)),
    ]
    plan = {
        "algorithm_plan": (
            f"Initialize acc r14={init % mod} and modulus r15={mod}. Stream 256B chunks dispatching each "
            f"command byte ({''.join(ch_set)}) via compare chain and reducing modulo r15. Print r14 at EOF."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14=VM accumulator, r15=modulus.",
    }
    return params_key, spec, "stdin VM ops -> final decimal acc + \\n, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 23. .rodata Lookup Table Transform (Digit Perm / 4-bit S-Box)
# ---------------------------------------------------------------------------

def _gen_rodata_lut_transform(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["digit_perm", "nibble_sbox"])
    if mode == "digit_perm":
        digits = list("0123456789")
        rng.shuffle(digits)
        if digits == list("0123456789"):
            digits[0], digits[1] = digits[1], digits[0]
        tbl_str = "".join(digits)
        tbl_bytes = tbl_str.encode("ascii")
        params_key = f"dperm:{tbl_str}"
        spec = (
            f"Read stdin until EOF and substitute every ASCII digit '0'-'9' using the 10-character lookup table "
            f"{tbl_str!r} (digit d maps to table[d]). Copy all non-digit bytes unchanged to stdout and exit 0."
        )
        body = """\
    movzx eax, byte [rbx + r13]
    sub eax, '0'
    cmp eax, 9
    ja .nx
    mov al, byte [r15 + rax]
    mov byte [rbx + r13], al
.nx:"""
        pre = "    lea r15, [rel lut_tbl]\n"
        oracle = lambda data: (
            bytes((tbl_bytes[b - 48] if 48 <= b <= 57 else b) for b in data),
            0,
        )
    else:
        sbox = list(range(16))
        rng.shuffle(sbox)
        if sbox == list(range(16)):
            sbox[0], sbox[1] = sbox[1], sbox[0]
        tbl_bytes = bytes(sbox)
        sbox_hex = "".join(f"{x:x}" for x in sbox)
        params_key = f"sbox:{sbox_hex}"
        spec = (
            f"Apply the 4-bit S-box [{', '.join(str(x) for x in sbox)}] independently to both the high nibble and "
            "low nibble of every byte read from stdin (out = (S[b >> 4] << 4) | S[b & 0xf]). Write all transformed "
            "bytes to stdout and exit 0."
        )
        body = """\
    movzx eax, byte [rbx + r13]
    mov edx, eax
    shr eax, 4
    and edx, 0x0f
    mov al, byte [r15 + rax]
    shl al, 4
    or al, byte [r15 + rdx]
    mov byte [rbx + r13], al"""
        pre = "    lea r15, [rel lut_tbl]\n"
        oracle = lambda data: (bytes(((sbox[b >> 4] << 4) | sbox[b & 0xF]) for b in data), 0)

    tbl_hex = ", ".join(f"0x{b:02x}" for b in tbl_bytes)
    asm = _chunk_xform_asm(body, pre_loop_asm=pre) + f"__rodata_start:\nlut_tbl: db {tbl_hex}\n"
    plan = {
        "algorithm_plan": (
            f"Load .rodata lookup table address into r15 via RIP-relative lea. Stream 256B chunks transforming "
            f"each byte via indexed table lookup ({mode}), write each chunk to stdout, and exit 0."
        ),
        "register_map": "r15=.rodata lut_tbl ptr, rbx=256B stack buf, r12=read len, r13=idx, eax/edx=table indices.",
    }
    return params_key, spec, f"stdin bytes -> .rodata LUT ({mode}) bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 24. Delimiter-Separated Field Extractor (per-line cut -d D -f K)
# ---------------------------------------------------------------------------

def _gen_delim_field_select(rng: random.Random, variant: int) -> GenReturn:
    delim = rng.choice([44, 58, 59, 124, 9, 32])  # , : ; | \t space
    field_idx = rng.randint(0, 3)
    params_key = f"d={delim},f={field_idx}"
    spec = (
        f"Read stdin until EOF and for each line (delimited by '\\n'), extract ONLY the 0-based field {field_idx} "
        f"separated by delimiter {_fmt_ch(delim)}, preserving '\\n' at the end of each line (if a line has fewer "
        f"than {field_idx + 1} fields, emit an empty line). Write to stdout and exit 0."
    )
    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 512
    mov rbx, rsp
    lea r15, [rsp + 256]
    xor r14d, r14d
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 256
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
    xor ebp, ebp
.floop:
    mov al, byte [rbx + r13]
    cmp al, 10
    jne .not_nl
    xor r14d, r14d
    jmp .emit
.not_nl:
    cmp al, {delim}
    jne .not_d
    inc r14d
    jmp .skip
.not_d:
    cmp r14d, {field_idx}
    jne .skip
.emit:
    mov byte [r15 + rbp], al
    inc rbp
.skip:
    inc r13
    cmp r13, r12
    jl .floop
    test rbp, rbp
    jz .r_read
    mov rdx, rbp
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 512
"""
        + _NASM_EXIT_ZERO
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        out = bytearray()
        col = 0
        for b in data:
            if b == 10:
                col = 0
                out.append(10)
            elif b == delim:
                col += 1
            elif col == field_idx:
                out.append(b)
        return bytes(out), 0

    d = bytes([delim])
    inputs = [
        b"",
        b"\n",
        b"a" + d + b"b" + d + b"c" + d + b"d\n",
        b"one" + d + b"two\n" + b"x" + d + b"y" + d + b"z" + d + b"w\n",
        b"onlyone\n",
        d * 4 + b"\n",
        b"f0" + d + b"f1" + d + b"f2" + d + b"f3" + d + b"f4\n",
        b"no_nl_0" + d + b"no_nl_1" + d + b"no_nl_2" + d + b"no_nl_3",
        b"".join((f"a{i}".encode() + d + f"b{i}".encode() + d + f"c{i}".encode() + d + f"d{i}\n".encode()) for i in range(15)),
        b"alpha" + d + b"" + d + b"gamma" + d + b"delta\n",
        b"x" * 120 + d + b"y" * 120 + d + b"z" * 40 + d + b"w\n",
        b"".join((f"{rng.randint(1,99)}".encode() + d + f"{rng.randint(1,99)}".encode() + d + f"{rng.randint(1,99)}".encode() + d + f"{rng.randint(1,99)}\n".encode()) for _ in range(8)),
    ]
    plan = {
        "algorithm_plan": (
            f"Stream 256B chunks using dual stack buffers, tracking current 0-based field index in r14d. "
            f"Reset r14d on '\\n' (always emitted), increment on delimiter {delim}, and emit bytes when r14d=={field_idx}."
        ),
        "register_map": "rbx=in buf [rsp], r15=out buf [rsp+256], r14d=field idx, r12=in len, r13=in idx, rbp=out len.",
    }
    return params_key, spec, f"stdin lines -> field {field_idx} per line, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 25. Tiny RPN Single-Digit Stack Calculator
# ---------------------------------------------------------------------------

def _gen_rpn_tiny_stack_calc(rng: random.Random, variant: int) -> GenReturn:
    mod = rng.randint(17, 9973)
    off = rng.randint(0, 50)
    params_key = f"m={mod},off={off}"
    spec = (
        f"Evaluate a tiny Reverse Polish Notation (RPN) expression from stdin modulo {mod} with a 32-slot integer stack. "
        "For each byte: ASCII digit '0'-'9' pushes its value (0..9) if depth < 32; '+' pops b then a and pushes (a + b) mod "
        f"{mod}; '-' pops b then a and pushes (a + {mod} - b) mod {mod}; '*' pops b then a and pushes (a * b) mod {mod} "
        "(ignore ops when depth < 2 and ignore all other bytes). At EOF, let top be the top of stack (0 if empty), "
        f"print ((top + {off}) mod {mod}) in decimal followed by '\\n', and exit 0."
    )
    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 512
    mov rbx, rsp
    lea r15, [rsp + 256]
    xor r14d, r14d
    mov ebp, {mod}
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 256
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
.loop:
    movzx eax, byte [rbx + r13]
    cmp al, '0'
    jb .chk_op
    cmp al, '9'
    ja .chk_op
    cmp r14d, 32
    jae .nx
    sub eax, '0'
    mov qword [r15 + r14 * 8], rax
    inc r14
    jmp .nx
.chk_op:
    cmp r14d, 2
    jb .nx
    cmp al, '+'
    je .do_add
    cmp al, '-'
    je .do_sub
    cmp al, '*'
    jne .nx
    mov rax, qword [r15 + r14 * 8 - 16]
    imul rax, qword [r15 + r14 * 8 - 8]
    jmp .store_op
.do_add:
    mov rax, qword [r15 + r14 * 8 - 16]
    add rax, qword [r15 + r14 * 8 - 8]
    jmp .store_op
.do_sub:
    mov rax, qword [r15 + r14 * 8 - 16]
    add rax, rbp
    sub rax, qword [r15 + r14 * 8 - 8]
.store_op:
    xor edx, edx
    div rbp
    dec r14
    mov qword [r15 + r14 * 8 - 8], rdx
.nx:
    inc r13
    cmp r13, r12
    jl .loop
    jmp .r_read
.done:
    xor eax, eax
    test r14, r14
    jz .fin
    mov rax, qword [r15 + r14 * 8 - 8]
.fin:
    add rax, {off}
    xor edx, edx
    div rbp
    mov rax, rdx
    add rsp, 512
    call print_u64_nl
"""
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_U64_NL
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        st: list[int] = []
        for b in data:
            if 48 <= b <= 57:
                if len(st) < 32:
                    st.append(b - 48)
            elif len(st) >= 2:
                if b == ord("+"):
                    y, x = st.pop(), st.pop()
                    st.append((x + y) % mod)
                elif b == ord("-"):
                    y, x = st.pop(), st.pop()
                    st.append((x + mod - y) % mod)
                elif b == ord("*"):
                    y, x = st.pop(), st.pop()
                    st.append((x * y) % mod)
        top = st[-1] if st else 0
        return f"{(top + off) % mod}\n".encode(), 0

    inputs = [
        b"", b"+\n", b"5\n", b"3 4 +\n", b"9 2 -\n", b"2 9 -\n",
        b"3 4 + 5 *\n", b"8 2 3 * + 4 -\n", b"9 9 * 9 * 9 *\n",
        b"1 2 3 4 + + +\n", b"7 3 - 6 * 2 +\n",
        b" ".join(rng.choice([b"2", b"3", b"5", b"7", b"+", b"-", b"*"]) for _ in range(30)) + b"\n",
    ]
    plan = {
        "algorithm_plan": (
            f"Allocate 512B stack frame (256B read buf + 32-qword RPN stack). Stream chunks pushing '0'-'9' and "
            f"applying +, -, * modulo {mod} via div rbp. At EOF add {off} mod {mod}, print via print_u64_nl, and exit 0."
        ),
        "register_map": "rbx=read buf [rsp], r15=RPN stack [rsp+256], r14=stack depth, rbp=modulus, r12=read len, r13=idx.",
    }
    return params_key, spec, "stdin RPN -> decimal result + \\n, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 26. Bracket / Delimiter Nesting Depth, Balance, or Strip
# ---------------------------------------------------------------------------

def _gen_bracket_depth_or_balance(rng: random.Random, variant: int) -> GenReturn:
    op_ch, cl_ch = rng.choice([("(", ")"), ("[", "]"), ("{", "}"), ("<", ">")])
    op_b, cl_b = ord(op_ch), ord(cl_ch)
    mode = rng.choice(["max_depth", "balanced", "strip_inside"])
    scale = rng.randint(1, 7)

    if mode == "max_depth":
        params_key = f"depth:{op_ch}{cl_ch}:s={scale}"
        spec = (
            f"Scan stdin tracking nesting depth of '{op_ch}' and '{cl_ch}' (start depth=0; increment on '{op_ch}'; "
            f"decrement on '{cl_ch}' only when depth > 0). Let max_d be the maximum depth reached, "
            f"print ({scale} * max_d) in decimal followed by '\\n', and exit 0."
        )
        asm = _chunk_agg_u64_asm(
            f"""\
    mov al, byte [rbx + r13]
    cmp al, {op_b}
    jne .chk_cl
    inc r14
    cmp r14, r15
    jbe .nx
    mov r15, r14
    jmp .nx
.chk_cl:
    cmp al, {cl_b}
    jne .nx
    test r14, r14
    jz .nx
    dec r14
.nx:""",
            pre_loop_asm="    xor r14d, r14d\n    xor r15d, r15d\n",
            finish_asm=f"    imul rax, r15, {scale}",
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            d = md = 0
            for b in data:
                if b == op_b:
                    d += 1
                    if d > md:
                        md = d
                elif b == cl_b and d > 0:
                    d -= 1
            return f"{scale * md}\n".encode(), 0
    elif mode == "balanced":
        params_key = f"bal:{op_ch}{cl_ch}"
        spec = (
            f"Check whether all '{op_ch}' and '{cl_ch}' characters in stdin are properly balanced "
            "(depth never drops below 0 and ends at 0; ignore all other bytes). "
            "Print 'YES\\n' and exit 0 if balanced; otherwise print 'NO\\n' and exit 1."
        )
        asm = (
            _NASM_HEADER
            + "    xor r14d, r14d\n    xor r15d, r15d\n"
            + _read_all_stdin_chunked_loop(".r", ".done")
            + f"""\
.blp:
    mov al, byte [rbx + r13]
    cmp al, {op_b}
    jne .chk_cl
    inc r14
    jmp .nx
.chk_cl:
    cmp al, {cl_b}
    jne .nx
    test r14, r14
    jnz .dec_d
    mov r15d, 1
    jmp .nx
.dec_d:
    dec r14
.nx:
    inc r13
    cmp r13, r12
    jl .blp
    jmp .r_read
.done:
    add rsp, 256
    or r14, r15
    jz .is_yes
    lea rsi, [rel no_s]
    mov edx, 3
    mov edi, 1
    mov eax, 1
    syscall
    mov edi, 1
    jmp .ex
.is_yes:
    lea rsi, [rel yes_s]
    mov edx, 4
    mov edi, 1
    mov eax, 1
    syscall
    xor edi, edi
.ex:
"""
            + _NASM_EXIT_EDI
            + "__rodata_start:\nyes_s: db 'Y','E','S',10\nno_s: db 'N','O',10\n"
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            d = 0
            ok = True
            for b in data:
                if b == op_b:
                    d += 1
                elif b == cl_b:
                    if d == 0:
                        ok = False
                    else:
                        d -= 1
            return (b"YES\n", 0) if (ok and d == 0) else (b"NO\n", 1)
    else:
        params_key = f"strip:{op_ch}{cl_ch}"
        spec = (
            f"Stream stdin to stdout removing '{op_ch}', '{cl_ch}', and all bytes nested inside '{op_ch}...{cl_ch}' "
            "(tracking nesting depth >= 0; unmatched closing delimiters at depth 0 are also dropped). Exit 0."
        )
        asm = (
            _NASM_HEADER
            + f"""\
    sub rsp, 512
    mov rbx, rsp
    lea r15, [rsp + 256]
    xor r14d, r14d
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 256
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
    xor ebp, ebp
.slp:
    mov al, byte [rbx + r13]
    cmp al, {op_b}
    jne .chk_cl
    inc r14
    jmp .nx
.chk_cl:
    cmp al, {cl_b}
    jne .chk_emit
    test r14, r14
    jz .nx
    dec r14
    jmp .nx
.chk_emit:
    test r14, r14
    jnz .nx
    mov byte [r15 + rbp], al
    inc rbp
.nx:
    inc r13
    cmp r13, r12
    jl .slp
    test rbp, rbp
    jz .r_read
    mov rdx, rbp
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 512
"""
            + _NASM_EXIT_ZERO
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            d = 0
            out = bytearray()
            for b in data:
                if b == op_b:
                    d += 1
                elif b == cl_b:
                    if d > 0:
                        d -= 1
                elif d == 0:
                    out.append(b)
            return bytes(out), 0

    o, c = op_ch.encode(), cl_ch.encode()
    inputs = [
        b"", b"plain text\n", o + c, c + o, o + o + c + c, o + o + c,
        b"hi " + o + b"drop" + c + b" there\n",
        b"a" + o + b"x" + o + b"y" + c + b"z" + c + b"b\n",
        o * 5 + c * 5, o + c + o + c + c,
        b"keep " + o + b"nested" + c + b" end" + c + b"!\n",
        (o + b"1" + c + b"2") * 30,
    ]
    plan = {
        "algorithm_plan": (
            f"Stream 256B stdin chunks tracking '{op_ch}'/'{cl_ch}' nesting depth in r14 ({mode}), "
            "emit final result to stdout, and exit."
        ),
        "register_map": "rbx=read buf [rsp], r12=read len, r13=idx, r14=nesting depth, r15=max/err/out buf.",
    }
    return params_key, spec, f"stdin -> bracket {mode} output", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 27. Gray Code & Bit-Level Integer Ops
# ---------------------------------------------------------------------------

def _gen_gray_and_bit_ops_uint(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["gray_enc", "gray_dec", "bit_len", "ctz", "popcnt_u64"])
    a = rng.randint(1, 13)
    b = rng.randint(0, 97)
    mod = rng.randint(31, 9973)

    parse_u64 = (
        _NASM_HEADER
        + "    xor r14d, r14d\n    xor r15d, r15d\n"
        + _read_all_stdin_chunked_loop(".r", ".done")
        + """\
.plp:
    movzx eax, byte [rbx + r13]
    sub eax, '0'
    cmp eax, 9
    ja .nd
    cmp r15d, 2
    je .nx
    mov r15d, 1
    imul r14, r14, 10
    add r14, rax
    jmp .nx
.nd:
    cmp r15d, 1
    jne .nx
    mov r15d, 2
.nx:
    inc r13
    cmp r13, r12
    jl .plp
    jmp .r_read
.done:
    add rsp, 256
"""
    )

    if mode == "gray_enc":
        params_key = f"gray_enc:b={b},m={mod}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), compute its binary reflected "
            f"Gray code g = n XOR (n >> 1), and print ((g + {b}) mod {mod}) in decimal followed by '\\n'. Exit 0."
        )
        fin = f"""\
    mov rax, r14
    shr rax, 1
    xor rax, r14
    add rax, {b}
    xor edx, edx
    mov ecx, {mod}
    div rcx
    mov rax, rdx"""
        fn = lambda n: ((n ^ (n >> 1)) + b) % mod
    elif mode == "gray_dec":
        params_key = f"gray_dec:b={b},m={mod}"
        spec = (
            "Parse the first unsigned decimal integer g from stdin (0 if absent), decode Gray code g back to "
            f"binary integer n (XOR-folding g >> k for k >= 0), and print ((n + {b}) mod {mod}) in decimal + '\\n'. Exit 0."
        )
        fin = f"""\
    xor eax, eax
.glp:
    test r14, r14
    jz .gdn
    xor rax, r14
    shr r14, 1
    jmp .glp
.gdn:
    add rax, {b}
    xor edx, edx
    mov ecx, {mod}
    div rcx
    mov rax, rdx"""

        def fn(g: int) -> int:
            n = 0
            while g:
                n ^= g
                g >>= 1
            return (n + b) % mod
    elif mode == "bit_len":
        params_key = f"bit_len:a={a},b={b}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), compute bit_len(n) "
            f"(0 if n == 0, else floor(log2(n)) + 1), and print ({a} * bit_len(n) + {b}) in decimal + '\\n'. Exit 0."
        )
        fin = f"""\
    xor ecx, ecx
.blp:
    test r14, r14
    jz .bdn
    inc ecx
    shr r14, 1
    jmp .blp
.bdn:
    imul rax, rcx, {a}
    add rax, {b}"""
        fn = lambda n: a * n.bit_length() + b
    elif mode == "ctz":
        params_key = f"ctz:a={a},b={b}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), count trailing zero bits ctz(n) "
            f"(define ctz(0) = 0), and print ({a} * ctz(n) + {b}) in decimal followed by '\\n'. Exit 0."
        )
        fin = f"""\
    xor ecx, ecx
    test r14, r14
    jz .cdn
.clp:
    test r14b, 1
    jnz .cdn
    inc ecx
    shr r14, 1
    jmp .clp
.cdn:
    imul rax, rcx, {a}
    add rax, {b}"""

        def fn(n: int) -> int:
            if n == 0:
                return b
            c = 0
            while (n & 1) == 0:
                c += 1
                n >>= 1
            return a * c + b
    else:
        params_key = f"popcnt:a={a},b={b}"
        spec = (
            "Parse the first unsigned decimal integer n from stdin (0 if absent), count set 1-bits popcnt(n), "
            f"and print ({a} * popcnt(n) + {b}) in decimal followed by '\\n'. Exit 0."
        )
        fin = f"""\
    xor ecx, ecx
.ploop:
    test r14, r14
    jz .pdn
    mov rdx, r14
    and rdx, 1
    add rcx, rdx
    shr r14, 1
    jmp .ploop
.pdn:
    imul rax, rcx, {a}
    add rax, {b}"""
        fn = lambda n: a * bin(n).count("1") + b

    asm = parse_u64 + fin + "\n    call print_u64_nl\n" + _NASM_EXIT_ZERO + _NASM_PRINT_U64_NL

    def oracle(data: bytes) -> tuple[bytes, int]:
        m_re = re.search(rb"[0-9]+", data)
        n = int(m_re.group(0)) if m_re else 0
        return f"{fn(n)}\n".encode(), 0

    inputs = _uint_inputs(rng)
    inputs[4] = b"64\n"
    inputs[5] = b"256\n"
    plan = {
        "algorithm_plan": (
            f"Parse first unsigned decimal integer from stdin into r14, compute {mode} via bit shifts/loops, "
            "print decimal result via print_u64_nl, and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r14=parsed uint n, rcx/rax=bit result, r15d=parser state.",
    }
    return params_key, spec, f"stdin uint -> {mode} decimal + \\n, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 28. Bitwise CRC-8 Checksum (Tableless MSB-First)
# ---------------------------------------------------------------------------

def _gen_crc8_tableless_stream(rng: random.Random, variant: int) -> GenReturn:
    poly = rng.choice([0x07, 0x31, 0x9B, 0xD5, 0x1D, 0x2F, 0xA7, 0x8D, 0x39, 0x65])
    iv = rng.randint(0, 255)
    as_hex = rng.choice([True, False])
    params_key = f"poly=0x{poly:02x},iv=0x{iv:02x},hex={int(as_hex)}"
    fmt_desc = "2 zero-padded lowercase hex digits" if as_hex else "an unsigned decimal integer"
    spec = (
        f"Compute an 8-bit MSB-first CRC-8 over all raw stdin bytes with polynomial 0x{poly:02x} and initial value "
        f"crc = 0x{iv:02x} (for each byte b: crc ^= b; repeat 8 times: if crc & 0x80 then crc = ((crc << 1) ^ 0x{poly:02x}) & 0xff "
        f"else crc = (crc << 1) & 0xff). Print the final crc as {fmt_desc} followed by '\\n' and exit 0."
    )
    core = (
        _NASM_HEADER
        + f"    mov r14d, {iv}\n"
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
.acc:
    xor r14b, byte [rbx + r13]
    mov ecx, 8
.blp:
    shl r14b, 1
    jnc .no_p
    xor r14b, {poly}
.no_p:
    dec ecx
    jnz .blp
    inc r13
    cmp r13, r12
    jl .acc
    jmp .r_read
.done:
    add rsp, 256
    movzx eax, r14b
"""
    )
    if as_hex:
        asm = core + "    mov r12d, 2\n    call print_hex_nl\n" + _NASM_EXIT_ZERO + _NASM_PRINT_HEX_NL
    else:
        asm = core + "    call print_u64_nl\n" + _NASM_EXIT_ZERO + _NASM_PRINT_U64_NL

    def oracle(data: bytes) -> tuple[bytes, int]:
        crc = iv
        for b in data:
            crc ^= b
            for _ in range(8):
                if crc & 0x80:
                    crc = ((crc << 1) ^ poly) & 0xFF
                else:
                    crc = (crc << 1) & 0xFF
        s = f"{crc:02x}\n" if as_hex else f"{crc}\n"
        return s.encode(), 0

    plan = {
        "algorithm_plan": (
            f"Initialize r14b=0x{iv:02x}. For each byte in 256B stdin chunks, XOR into r14b and run an 8-bit "
            f"shl/jnc/xor loop with poly 0x{poly:02x}. Print final 8-bit CRC ({'hex' if as_hex else 'decimal'}) and exit 0."
        ),
        "register_map": "rbx=256B stack buf, r12=read len/hex width, r13=idx, r14b=crc8 state, ecx=bit counter.",
    }
    return params_key, spec, "stdin bytes -> CRC-8 + \\n, exit 0", asm, _make_tests(oracle, _stream_inputs(rng)), plan


# ---------------------------------------------------------------------------
# 29. Alternating Weighted Digit Checksum / Check-Digit
# ---------------------------------------------------------------------------

def _gen_weighted_digit_check(rng: random.Random, variant: int) -> GenReturn:
    w0 = rng.randint(1, 9)
    w1 = rng.randint(1, 9)
    if w1 == w0:
        w1 = (w0 % 9) + 1
    mod = rng.choice([7, 10, 11, 13, 17, 23, 37, 97])
    init = rng.randint(0, mod - 1)
    params_key = f"w0={w0},w1={w1},init={init},m={mod}"
    spec = (
        f"Scan stdin for ASCII decimal digits ('0'-'9'), ignoring all non-digit bytes. Initialize acc = {init}. "
        f"For the k-th digit d (0-based), add d * {w0} if k is even or d * {w1} if k is odd. "
        f"At EOF, print (acc mod {mod}) in decimal followed by '\\n' and exit 0."
    )
    asm = _chunk_agg_u64_asm(
        f"""\
    movzx eax, byte [rbx + r13]
    sub eax, '0'
    cmp eax, 9
    ja .nx
    test r15d, 1
    jnz .odd
    imul eax, eax, {w0}
    jmp .add_w
.odd:
    imul eax, eax, {w1}
.add_w:
    add r14, rax
    inc r15
.nx:""",
        pre_loop_asm=f"    mov r14d, {init}\n    xor r15d, r15d\n",
        finish_asm=f"    mov rax, r14\n    xor edx, edx\n    mov ecx, {mod}\n    div rcx\n    mov rax, rdx",
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        acc = init
        k = 0
        for b in data:
            if 48 <= b <= 57:
                d = b - 48
                acc += d * (w0 if (k & 1) == 0 else w1)
                k += 1
        return f"{acc % mod}\n".encode(), 0

    inputs = [
        b"", b"no digits\n", b"0\n", b"5\n", b"12\n", b"9876543210\n",
        b"ISBN 0-306-40615-2\n", b"4111-1111-1111-1111\n",
        f"{rng.randint(1000, 99999999)}\n".encode(),
        f"id:{rng.randint(10,99)}-{rng.randint(100,999)}-{rng.randint(1000,9999)}\n".encode(),
        b"0" * 40 + b"7\n",
        b"".join(str(rng.randint(0, 9)).encode() for _ in range(90)) + b"\n",
    ]
    plan = {
        "algorithm_plan": (
            f"Stream 256B chunks filtering ASCII digits '0'-'9'. Multiply each digit by {w0} (even index) or {w1} "
            f"(odd index) using digit counter r15, accumulate in r14 (init {init}), reduce mod {mod}, and print."
        ),
        "register_map": "rbx=256B stack buf, r12=read len, r13=idx, r14=weighted sum, r15=digit index.",
    }
    return params_key, spec, "stdin digits -> alternating weighted check digit + \\n, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 30. URL / Byte Percent-Encoder (%XX Uppercase Hex)
# ---------------------------------------------------------------------------

def _gen_url_percent_encode(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["non_alnum", "ctrl_and_space", "target_and_pct"])
    target = rng.choice([32, 35, 38, 43, 47, 58, 61, 63, 10])
    upper = rng.choice([True, False])
    tbl_s = b"0123456789ABCDEF" if upper else b"0123456789abcdef"
    case_w = "uppercase" if upper else "lowercase"

    if mode == "non_alnum":
        params_key = f"non_alnum:u={int(upper)}"
        spec = (
            f"Read raw bytes from stdin until EOF. Copy ASCII alphanumeric bytes ('0'-'9', 'A'-'Z', 'a'-'z') unchanged; "
            f"percent-encode every other byte b as '%XX' using 2 {case_w} hex digits. Write to stdout and exit 0."
        )
        pred_asm = """\
    cmp al, '0'
    jb .enc
    cmp al, '9'
    jbe .plain
    cmp al, 'A'
    jb .enc
    cmp al, 'Z'
    jbe .plain
    cmp al, 'a'
    jb .enc
    cmp al, 'z'
    jbe .plain"""
        pred_plain = lambda b: (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122)
    elif mode == "ctrl_and_space":
        params_key = f"ctrl_sp:u={int(upper)}"
        spec = (
            "Read raw bytes from stdin until EOF. Percent-encode every byte b with b <= 0x20 or b >= 0x7f or b == '%' "
            f"as '%XX' ({case_w} hex); copy all other bytes unchanged to stdout and exit 0."
        )
        pred_asm = """\
    cmp al, 0x20
    jbe .enc
    cmp al, 0x7f
    jae .enc
    cmp al, '%'
    jne .plain"""
        pred_plain = lambda b: (0x20 < b < 0x7F) and b != ord("%")
    else:
        params_key = f"tgt={target}:u={int(upper)}"
        spec = (
            f"Read raw bytes from stdin until EOF. Percent-encode every occurrence of {_fmt_ch(target)} and '%' (0x25) "
            f"as '%XX' ({case_w} hex); copy all other bytes unchanged to stdout and exit 0."
        )
        pred_asm = f"""\
    cmp al, {target}
    je .enc
    cmp al, '%'
    jne .plain"""
        pred_plain = lambda b: b != target and b != ord("%")

    tbl_hex = ", ".join(f"0x{b:02x}" for b in tbl_s)
    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 256
    mov rbx, rsp
    lea r15, [rsp + 64]
    lea rbp, [rel hex_tbl]
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 64
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
    xor r14d, r14d
.elp:
    movzx eax, byte [rbx + r13]
{pred_asm}
.enc:
    mov byte [r15 + r14], '%'
    mov edx, eax
    shr edx, 4
    mov dl, byte [rbp + rdx]
    mov byte [r15 + r14 + 1], dl
    and eax, 0x0f
    mov al, byte [rbp + rax]
    mov byte [r15 + r14 + 2], al
    add r14, 3
    jmp .nx
.plain:
    mov byte [r15 + r14], al
    inc r14
.nx:
    inc r13
    cmp r13, r12
    jl .elp
    mov rdx, r14
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 256
"""
        + _NASM_EXIT_ZERO
        + f"__rodata_start:\nhex_tbl: db {tbl_hex}\n"
    )

    def oracle(data: bytes) -> tuple[bytes, int]:
        out = bytearray()
        for b in data:
            if pred_plain(b):
                out.append(b)
            else:
                out.append(ord("%"))
                out.append(tbl_s[b >> 4])
                out.append(tbl_s[b & 0xF])
        return bytes(out), 0

    inputs = _stream_inputs(rng)
    inputs[3] = b"a%b" + bytes([target]) + b"c 100%\n"
    plan = {
        "algorithm_plan": (
            f"Read 64B stdin chunks into [rsp] and expand into 192B output buffer [rsp+64] (safe for 3x '%XX'). "
            f"Look up hex digits in .rodata hex_tbl via rbp ({mode}), write staged output, and exit 0."
        ),
        "register_map": "rbx=64B in buf [rsp], r15=192B out buf [rsp+64], rbp=.rodata hex_tbl, r12=in len, r13=in idx, r14=out len.",
    }
    return params_key, spec, "stdin bytes -> percent-encoded stdout, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 31. Key=Value / INI Single-Key Lookup
# ---------------------------------------------------------------------------

def _gen_kv_ini_value_extract(rng: random.Random, variant: int) -> GenReturn:
    kch = rng.choice(list("abcdefghijklmnopqrstuvwxyzABCDEFGHKMPSTX"))
    sep = rng.choice(["=", ":"])
    kb, sb = ord(kch), ord(sep)
    params_key = f"k={kch},sep={sep}"
    spec = (
        f"Read line-oriented key{sep}value records from stdin (delimited by '\\n'). Find the FIRST line that begins "
        f"with the exact 2-byte prefix '{kch}{sep}', write its value (all bytes after '{kch}{sep}' up to '\\n' or EOF) "
        "followed by '\\n' to stdout, and exit 0. If no line matches, write 'NONE\\n' and exit 1."
    )
    # State r14d: 0=start_of_line, 1=matched_key, 2=emitting_val, 3=skip_line, 4=done_emitting.
    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 512
    mov rbx, rsp
    lea r15, [rsp + 256]
    xor r14d, r14d
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 256
    syscall
    test rax, rax
    jle .eof
    mov r12, rax
    xor r13d, r13d
    xor ebp, ebp
.klp:
    mov al, byte [rbx + r13]
    cmp r14d, 4
    je .nx
    cmp r14d, 2
    je .in_val
    cmp r14d, 3
    je .in_skip
    cmp r14d, 1
    je .chk_sep
    cmp al, 10
    je .nx
    cmp al, {kb}
    jne .go_skip
    mov r14d, 1
    jmp .nx
.chk_sep:
    cmp al, {sb}
    jne .sep_fail
    mov r14d, 2
    jmp .nx
.sep_fail:
    cmp al, 10
    jne .go_skip
    xor r14d, r14d
    jmp .nx
.in_val:
    cmp al, 10
    jne .emit_v
    mov byte [r15 + rbp], 10
    inc rbp
    mov r14d, 4
    jmp .nx
.emit_v:
    mov byte [r15 + rbp], al
    inc rbp
    jmp .nx
.in_skip:
    cmp al, 10
    jne .nx
    xor r14d, r14d
    jmp .nx
.go_skip:
    mov r14d, 3
.nx:
    inc r13
    cmp r13, r12
    jl .klp
    test rbp, rbp
    jz .r_read
    mov rdx, rbp
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.eof:
    add rsp, 512
    cmp r14d, 4
    je .ok_exit
    cmp r14d, 2
    jne .not_found
    lea rsi, [rel nl_s]
    mov edx, 1
    mov edi, 1
    mov eax, 1
    syscall
.ok_exit:
    xor edi, edi
    jmp .ex
.not_found:
    lea rsi, [rel none_s]
    mov edx, 5
    mov edi, 1
    mov eax, 1
    syscall
    mov edi, 1
.ex:
"""
        + _NASM_EXIT_EDI
        + "__rodata_start:\nnone_s: db 'N','O','N','E',10\nnl_s: db 10\n"
    )

    pfx = f"{kch}{sep}".encode()

    def oracle(data: bytes) -> tuple[bytes, int]:
        for line in data.split(b"\n"):
            if line.startswith(pfx):
                return line[2:] + b"\n", 0
        return b"NONE\n", 1

    alt = (chr(kb + 1) if kch not in ("z", "Z") else "q").encode()
    s = sep.encode()
    inputs = [
        b"",
        b"\n",
        pfx + b"hello\n",
        pfx + b"\n",
        alt + s + b"1\n" + pfx + b"42\n" + pfx + b"99\n",
        alt + s + b"miss\nother\n",
        pfx + b"no_trailing_nl",
        f"{kch}x{sep}wrong\n".encode() + pfx + b"right\n",
        b"\n\n" + alt + s + b"a\n" + pfx + b"val_with_" + s + b"_inside\n",
        b"z" * 255 + b"\n" + pfx + b"after_chunk\n",
        b"no_match_line_1\nno_match_line_2\n",
        pfx + b"1234567890abcdef\n",
    ]
    plan = {
        "algorithm_plan": (
            f"Run a 5-state streaming FSM in r14d (0=SOL, 1=saw '{kch}', 2=emitting value after '{sep}', 3=skip line, 4=done). "
            "Emit matched value + '\\n' and exit 0; if EOF without match, emit .rodata 'NONE\\n' and exit 1."
        ),
        "register_map": "rbx=in buf [rsp], r15=out buf [rsp+256], r14d=FSM state, r12=in len, r13=in idx, rbp=out len.",
    }
    return params_key, spec, f"stdin kv lines -> value of '{kch}' or NONE", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# 32. Line Wrap / Leading-Whitespace Strip / Line Prefix Tag
# ---------------------------------------------------------------------------

def _gen_line_wrap_or_prefix(rng: random.Random, variant: int) -> GenReturn:
    mode = rng.choice(["wrap_w", "strip_lead", "prefix_tag"])
    if mode == "wrap_w":
        w = rng.randint(4, 32)
        params_key = f"wrap:w={w}"
        spec = (
            f"Read raw bytes from stdin until EOF and insert a newline byte ('\\n') immediately after every "
            f"{w} input bytes emitted (so every full block of {w} input bytes is followed by '\\n'). Write to stdout and exit 0."
        )
        asm = (
            _NASM_HEADER
            + f"""\
    sub rsp, 384
    mov rbx, rsp
    lea r15, [rsp + 128]
    xor r14d, r14d
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 128
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
    xor ebp, ebp
.wlp:
    mov al, byte [rbx + r13]
    mov byte [r15 + rbp], al
    inc rbp
    inc r14d
    cmp r14d, {w}
    jb .nx
    xor r14d, r14d
    mov byte [r15 + rbp], 10
    inc rbp
.nx:
    inc r13
    cmp r13, r12
    jl .wlp
    mov rdx, rbp
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 384
"""
            + _NASM_EXIT_ZERO
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            out = bytearray()
            col = 0
            for b in data:
                out.append(b)
                col += 1
                if col == w:
                    out.append(10)
                    col = 0
            return bytes(out), 0

        inputs = _stream_inputs(rng)
    elif mode == "strip_lead":
        strip_ch = rng.choice([32, 9, 48, 45, 42])  # space, tab, '0', '-', '*'
        params_key = f"strip_lead:c={strip_ch}"
        spec = (
            f"Read stdin until EOF and strip all leading occurrences of byte {_fmt_ch(strip_ch)} at the beginning "
            "of every '\\n'-delimited line, keeping all remaining bytes and '\\n' unchanged. Exit 0."
        )
        asm = (
            _NASM_HEADER
            + f"""\
    sub rsp, 512
    mov rbx, rsp
    lea r15, [rsp + 256]
    mov r14d, 1
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 256
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
    xor ebp, ebp
.slp:
    mov al, byte [rbx + r13]
    cmp al, 10
    jne .not_nl
    mov r14d, 1
    jmp .emit
.not_nl:
    test r14d, r14d
    jz .emit
    cmp al, {strip_ch}
    je .nx
    xor r14d, r14d
.emit:
    mov byte [r15 + rbp], al
    inc rbp
.nx:
    inc r13
    cmp r13, r12
    jl .slp
    test rbp, rbp
    jz .r_read
    mov rdx, rbp
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 512
"""
            + _NASM_EXIT_ZERO
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            out = bytearray()
            lead = True
            for b in data:
                if b == 10:
                    lead = True
                    out.append(10)
                elif lead and b == strip_ch:
                    continue
                else:
                    lead = False
                    out.append(b)
            return bytes(out), 0

        sc = bytes([strip_ch])
        inputs = _text_inputs(rng)
        inputs[2] = sc * 4 + b"hello\n" + sc * 2 + b"world" + sc * 2 + b"\n" + sc * 3 + b"\n"
    else:
        tag = rng.choice([b"> ", b"| ", b"- ", b"# ", b": ", b"* ", b"+ "])
        t0, t1 = tag[0], tag[1]
        params_key = f"pfx_tag:{tag.decode()}"
        spec = (
            f"Read stdin until EOF and prepend the 2-byte prefix {tag.decode()!r} immediately before the first byte "
            "of every line (at byte 0 of non-empty input and immediately after any '\\n' that is followed by another byte). "
            "Write to stdout and exit 0."
        )
        asm = (
            _NASM_HEADER
            + f"""\
    sub rsp, 384
    mov rbx, rsp
    lea r15, [rsp + 128]
    mov r14d, 1
.r_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 80
    syscall
    test rax, rax
    jle .done
    mov r12, rax
    xor r13d, r13d
    xor ebp, ebp
.plp:
    mov al, byte [rbx + r13]
    test r14d, r14d
    jz .emit
    mov byte [r15 + rbp], {t0}
    mov byte [r15 + rbp + 1], {t1}
    add rbp, 2
    xor r14d, r14d
.emit:
    mov byte [r15 + rbp], al
    inc rbp
    cmp al, 10
    jne .nx
    mov r14d, 1
.nx:
    inc r13
    cmp r13, r12
    jl .plp
    mov rdx, rbp
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 384
"""
            + _NASM_EXIT_ZERO
        )

        def oracle(data: bytes) -> tuple[bytes, int]:
            out = bytearray()
            sol = True
            for b in data:
                if sol:
                    out.extend(tag)
                    sol = False
                out.append(b)
                if b == 10:
                    sol = True
            return bytes(out), 0

        inputs = _text_inputs(rng)

    plan = {
        "algorithm_plan": (
            f"Stream stdin chunks into a staging output stack buffer tracking line/column state in r14d ({mode}), "
            "flush via write(1), and exit 0 at EOF."
        ),
        "register_map": "rbx=in buf [rsp], r15=out buf, r14d=col/SOL state, r12=in len, r13=in idx, rbp=out len.",
    }
    return params_key, spec, f"stdin -> {mode} formatted stdout, exit 0", asm, _make_tests(oracle, inputs), plan


# ---------------------------------------------------------------------------
# Registry & Generator Entrypoint
# ---------------------------------------------------------------------------

STAGE2C_PROCEDURAL_FAMILIES: list[tuple[str, GenFn]] = [
    ("compose_byte_pipeline", _gen_compose_byte_pipeline),
    ("cond_byte_transform", _gen_cond_byte_transform),
    ("filter_then_transform", _gen_filter_then_transform),
    ("byte_escape_stuffing", _gen_byte_escape_stuffing),
    ("line_prefix_or_trunc", _gen_line_prefix_or_trunc),
    ("delim_title_or_toggle", _gen_delim_title_or_toggle),
    ("rodata_frame_stream", _gen_rodata_frame_stream),
    ("stream_predicate_yesno", _gen_stream_predicate_yesno),
    ("exit_code_digest", _gen_exit_code_digest),
    ("delta_diff_stream", _gen_delta_diff_stream),
    ("weighted_checksum_u64", _gen_weighted_checksum_u64),
    ("run_stats_u64", _gen_run_stats_u64),
    ("nibble_extract_stream", _gen_nibble_extract_stream),
    ("line_metric_u64", _gen_line_metric_u64),
    ("byte_position_search", _gen_byte_position_search),
    ("parse_uint_quad_or_digits", _gen_parse_uint_quad_or_digits),
    ("base_convert_uint", _gen_base_convert_uint),
    ("multi_uint_stream_reduce", _gen_multi_uint_stream_reduce),
    ("small_recurrence_uint", _gen_small_recurrence_uint),
    ("two_uint_math_ops", _gen_two_uint_math_ops),
    ("stack_buf_reverse_rot", _gen_stack_buf_reverse_rot),
    ("tiny_accum_vm", _gen_tiny_accum_vm),
    ("rodata_lut_transform", _gen_rodata_lut_transform),
    ("delim_field_select", _gen_delim_field_select),
    ("rpn_tiny_stack_calc", _gen_rpn_tiny_stack_calc),
    ("bracket_depth_or_balance", _gen_bracket_depth_or_balance),
    ("gray_and_bit_ops_uint", _gen_gray_and_bit_ops_uint),
    ("crc8_tableless_stream", _gen_crc8_tableless_stream),
    ("weighted_digit_check", _gen_weighted_digit_check),
    ("url_percent_encode", _gen_url_percent_encode),
    ("kv_ini_value_extract", _gen_kv_ini_value_extract),
    ("line_wrap_or_prefix", _gen_line_wrap_or_prefix),
]

# Cap low-cardinality families so high-cardinality compositional families carry the bulk of 4,500-6,000 rows cleanly.
_STAGE2C_VAL_FAMILY_CAP: dict[str, int] = {
    "run_stats_u64": 3,
    "byte_position_search": 3,
    "delim_field_select": 3,
    "line_prefix_or_trunc": 4,
    "byte_escape_stuffing": 4,
    "stack_buf_reverse_rot": 4,
    "line_metric_u64": 4,
}


def _distinct_outcomes(tests: list[dict[str, Any]]) -> int:
    return len({(t["stdout_b64"], t["exit_code"]) for t in tests})


def generate_stage2c_procedural_tasks(
    split: str,
    count: int,
    *,
    seed_offset: int = 0,
    forbidden_param_keys: set[tuple[str, str]] | None = None,
    require_all_families: bool = False,
) -> list[dict[str, Any]]:
    """Generate unique compositional NASM tasks strictly in [1_000_000, 2_000_000)."""
    if split == "train":
        lo, hi = SEED_RANGE_STAGE2C_TRAIN
    elif split == "val":
        lo, hi = SEED_RANGE_STAGE2C_VAL
    else:
        raise ValueError(f"Unsupported Stage 2c split {split!r}; expected 'train' or 'val'")

    seen_params: set[tuple[str, str]] = set(forbidden_param_keys or set())
    fam_counts: dict[str, int] = {}
    tasks: list[dict[str, Any]] = []
    n_fam = len(STAGE2C_PROCEDURAL_FAMILIES)
    idx = 0
    max_attempts = max(count * 40, 4000)

    while len(tasks) < count and idx < max_attempts:
        seed_idx = lo + seed_offset + idx
        if seed_idx >= hi:
            raise RuntimeError(f"Exhausted Stage 2c seed range [{lo}, {hi}) for split={split}")

        fam_name, gen_fn = STAGE2C_PROCEDURAL_FAMILIES[idx % n_fam]
        idx += 1

        if split == "val":
            cap = _STAGE2C_VAL_FAMILY_CAP.get(fam_name, 9999)
            if fam_counts.get(fam_name, 0) >= cap:
                continue

        rng = random.Random(seed_idx * 104729 + 31)
        params_key, spec, io_contract, asm, tests, cot_plan = gen_fn(rng, idx)
        p_pair = (fam_name, params_key)
        if p_pair in seen_params:
            continue
        if _distinct_outcomes(tests) < 2:
            continue

        seen_params.add(p_pair)
        fam_counts[fam_name] = fam_counts.get(fam_name, 0) + 1

        tasks.append(
            {
                "task_id": f"proc_s2c_{split}_{seed_idx:07d}",
                "split": split,
                "origin": "procedural_s2c",
                "family": fam_name,
                "seed_idx": seed_idx,
                "params_key": f"{fam_name}:{params_key}",
                "title": f"{fam_name} ({params_key})",
                "spec": spec,
                "io_contract": io_contract,
                "language": "nasm",
                "source": asm,
                "tests": tests,
                "cot_plan": cot_plan,
            }
        )

    if len(tasks) < count:
        raise RuntimeError(f"Generated {len(tasks)} < {count} Stage 2c procedural tasks for split={split}")
    if require_all_families:
        present = {t["family"] for t in tasks}
        missing = [name for name, _ in STAGE2C_PROCEDURAL_FAMILIES if name not in present]
        if missing:
            raise RuntimeError(f"Missing Stage 2c families in split={split}: {missing}")
    return tasks
