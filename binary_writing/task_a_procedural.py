"""28 parameterized procedural Task A (x86-64 ELF64) NASM generators + exact Python oracles."""

from __future__ import annotations

import base64
import random
import zlib
from typing import Any, Callable

from binary_writing.task_a_compiler import CANONICAL_ENTRY

# Strictly partitioned procedural seed ranges so Step 1b and Step 1c never collide.
SEED_RANGE_STEP1B_TRAIN = (0, 80_000)
SEED_RANGE_STEP1B_VAL = (80_000, 100_000)
SEED_RANGE_STEP1C_EVAL = (100_000, 200_000)
SEED_RANGE_STEP1C_RL = (200_000, 500_000)
SEED_RANGE_STEP1C_FRESH = (500_000, 1_000_000)

# Shared NASM helpers (preserve rbx/r12-r15 across Linux syscalls).
_NASM_HEADER = f"BITS 64\nORG 0x{CANONICAL_ENTRY:x}\n_start:\n"

_NASM_EXIT_ZERO = """\
    xor edi, edi
    mov eax, 60
    syscall
"""

_NASM_EXIT_EDI = """\
    mov eax, 60
    syscall
"""

# Prints unsigned 64-bit integer in RAX as decimal + '\n' to stdout, then jumps to exit_0 or falls through.
# Clobbers rax, rbx, rcx, rdx, rsi, rdi, r11. Uses stack scratch buffer.
_NASM_PRINT_U64_NL = """\
print_u64_nl:
    sub rsp, 32
    lea rbx, [rsp + 31]
    mov byte [rbx], 10
    mov rcx, 10
    test rax, rax
    jnz .conv_loop
    dec rbx
    mov byte [rbx], '0'
    jmp .emit
.conv_loop:
    xor edx, edx
    div rcx
    add dl, '0'
    dec rbx
    mov byte [rbx], dl
    test rax, rax
    jnz .conv_loop
.emit:
    lea rdx, [rsp + 32]
    sub rdx, rbx
    mov rsi, rbx
    mov edi, 1
    mov eax, 1
    syscall
    add rsp, 32
    ret
"""

# Prints RAX (low 32 bits) as `digits` lowercase hex chars + '\n'.
# Expects R15B/CL? Uses R12D as digit count (e.g. 2, 4, 8). Clobbers rax, rbx, rcx, rdx, rsi, rdi, r11.
_NASM_PRINT_HEX_NL = """\
print_hex_nl:
    sub rsp, 16
    mov byte [rsp + r12], 10
    mov rcx, r12
.hloop:
    dec rcx
    mov edx, eax
    and edx, 0x0f
    cmp dl, 10
    jl .is_dig
    add dl, ('a' - 10)
    jmp .store
.is_dig:
    add dl, '0'
.store:
    mov byte [rsp + rcx], dl
    shr eax, 4
    test rcx, rcx
    jnz .hloop
    mov rsi, rsp
    lea rdx, [r12 + 1]
    mov edi, 1
    mov eax, 1
    syscall
    add rsp, 16
    ret
"""


def _read_all_stdin_chunked_loop(body_label: str, done_label: str) -> str:
    """Emit a 256B stack buffer read loop storing n in r12 and buf ptr in rbx (preserved)."""
    return f"""\
    sub rsp, 256
    mov rbx, rsp
{body_label}_read:
    xor eax, eax
    xor edi, edi
    mov rsi, rbx
    mov edx, 256
    syscall
    test rax, rax
    jle {done_label}
    mov r12, rax
    xor r13d, r13d
"""


def _write_buf_and_loop(buf_reg: str, len_reg: str, loop_label: str) -> str:
    return f"""\
    mov rdx, {len_reg}
    test rdx, rdx
    jz {loop_label}
    mov rsi, {buf_reg}
    mov edi, 1
    mov eax, 1
    syscall
    jmp {loop_label}
"""


def _make_tests(oracle_fn: Callable[[bytes], tuple[bytes, int]], inputs: list[bytes]) -> list[dict[str, Any]]:
    tests = []
    for inp in inputs:
        out_b, rc = oracle_fn(inp)
        tests.append(
            {
                "stdin_b64": base64.b64encode(inp).decode("ascii"),
                "stdout_b64": base64.b64encode(out_b).decode("ascii"),
                "exit_code": int(rc),
            }
        )
    return tests


def _stream_inputs(rng: random.Random) -> list[bytes]:
    return [
        b"",
        b"a",
        b"Z",
        b"0",
        b"\n",
        b"Hello, World!\n",
        b"AbCdEfGhIjKlMnOpQrStUvWxYz0123456789!@#\n",
        b"   leading and trailing   \t\nsecond line\n",
        bytes(range(32, 127)) + b"\n",
        bytes([0, 1, 127, 128, 254, 255]) * 4,
        bytes(rng.randrange(256) for _ in range(137)),
        b"A" * 300 + b"\n" + b"b" * 75,
    ]


def _text_inputs(rng: random.Random) -> list[bytes]:
    return [
        b"",
        b"\n",
        b"hello\n",
        b"one two three\nfour five\n",
        b"   spaced   out   words  \n\t\nend",
        b"a\nb\nc\nd\ne\nf\n",
        b"UPPER lower 12345 AEIOUaeiou!\n",
        b"NoNewlineAtEnd 999",
        b"x" * 150 + b"\n" + b"y" * 40 + b"\n",
        b"alpha,beta,gamma\n1,2,3\nfoo,,baz\n",
        b"".join(f"line{i} val{i*7}\n".encode() for i in range(18)),
        b"".join(chr(rng.randint(32, 122)).encode() for _ in range(95)) + b"\n",
    ]


# ---------------------------------------------------------------------------
# Group 1: Byte / Stream Transforms (7 families)
# ---------------------------------------------------------------------------

def _gen_xor_stream(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    key = rng.randint(1, 254)
    params_key = f"key={key}"
    spec = (
        f"Read raw bytes from stdin until EOF, XOR each byte with 0x{key:02x} ({key}), "
        "write the transformed bytes to stdout, and exit with status 0."
    )
    if variant % 2 == 0:
        spec = (
            f"Implement a byte-stream filter that reads all bytes from fd 0, XOR-masks every byte "
            f"with constant {key} (0x{key:02x}), writes the result to fd 1, and returns exit code 0."
        )
    asm = (
        _NASM_HEADER
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
.xform:
    xor byte [rbx + r13], {key}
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
    oracle = lambda b: (bytes(x ^ key for x in b), 0)
    return params_key, spec, "stdin bytes -> stdout XORed bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_add_sub_mod_stream(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    op = rng.choice(["add", "sub"])
    key = rng.randint(1, 127)
    params_key = f"op={op},key={key}"
    verb = "add" if op == "add" else "subtract"
    prep = "to" if op == "add" else "from"
    spec = (
        f"Read bytes from stdin until EOF, {verb} {key} {prep} each byte modulo 256, "
        "write the resulting byte stream to stdout, and exit with code 0."
    )
    asm = (
        _NASM_HEADER
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
.xform:
    {op} byte [rbx + r13], {key}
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
    oracle = (
        (lambda b: (bytes((x + key) & 0xFF for x in b), 0))
        if op == "add"
        else (lambda b: (bytes((x - key) & 0xFF for x in b), 0))
    )
    return params_key, spec, "stdin bytes -> stdout mod-256 shifted bytes, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_caesar_alpha(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    shift = rng.randint(1, 25)
    both_cases = rng.choice([True, False])
    params_key = f"shift={shift},both={int(both_cases)}"
    scope = "both uppercase ('A'-'Z') and lowercase ('a'-'z') ASCII letters" if both_cases else "lowercase ASCII letters ('a'-'z')"
    spec = (
        f"Read stdin to EOF and apply a Caesar cipher of +{shift} to {scope}, wrapping modulo 26. "
        "Copy all other bytes unchanged to stdout and exit 0."
    )
    upper_block = ""
    if both_cases:
        upper_block = f"""\
    cmp al, 'A'
    jb .next
    cmp al, 'Z'
    ja .check_low
    sub al, 'A'
    add al, {shift}
    cmp al, 26
    jb .u_ok
    sub al, 26
.u_ok:
    add al, 'A'
    mov byte [rbx + r13], al
    jmp .next
"""
    asm = (
        _NASM_HEADER
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
.xform:
    mov al, byte [rbx + r13]
{upper_block}
.check_low:
    cmp al, 'a'
    jb .next
    cmp al, 'z'
    ja .next
    sub al, 'a'
    add al, {shift}
    cmp al, 26
    jb .l_ok
    sub al, 26
.l_ok:
    add al, 'a'
    mov byte [rbx + r13], al
.next:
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

    def oracle(b: bytes) -> tuple[bytes, int]:
        out = bytearray()
        for ch in b:
            if both_cases and 65 <= ch <= 90:
                out.append(65 + (ch - 65 + shift) % 26)
            elif 97 <= ch <= 122:
                out.append(97 + (ch - 97 + shift) % 26)
            else:
                out.append(ch)
        return bytes(out), 0

    return params_key, spec, "stdin -> Caesar-shifted stdout, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_case_transform(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mode = rng.choice(["upper", "lower", "swap"])
    params_key = f"mode={mode}"
    desc = {
        "upper": "convert all ASCII lowercase letters ('a'-'z') to uppercase ('A'-'Z')",
        "lower": "convert all ASCII uppercase letters ('A'-'Z') to lowercase ('a'-'z')",
        "swap": "swap the case of every ASCII letter ('a'-'z' <-> 'A'-'Z')",
    }[mode]
    spec = f"Read all bytes from stdin, {desc} while keeping every non-letter byte identical, write to stdout, and exit 0."

    if mode == "upper":
        logic = """\
    cmp al, 'a'
    jb .next
    cmp al, 'z'
    ja .next
    sub al, 32
    mov byte [rbx + r13], al
"""
    elif mode == "lower":
        logic = """\
    cmp al, 'A'
    jb .next
    cmp al, 'Z'
    ja .next
    add al, 32
    mov byte [rbx + r13], al
"""
    else:
        logic = """\
    cmp al, 'A'
    jb .next
    cmp al, 'Z'
    ja .chk_l
    add al, 32
    mov byte [rbx + r13], al
    jmp .next
.chk_l:
    cmp al, 'a'
    jb .next
    cmp al, 'z'
    ja .next
    sub al, 32
    mov byte [rbx + r13], al
"""
    asm = (
        _NASM_HEADER
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
.xform:
    mov al, byte [rbx + r13]
{logic}
.next:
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

    def oracle(b: bytes) -> tuple[bytes, int]:
        out = bytearray()
        for ch in b:
            if mode in ("upper", "swap") and 97 <= ch <= 122:
                out.append(ch - 32)
            elif mode in ("lower", "swap") and 65 <= ch <= 90:
                out.append(ch + 32)
            else:
                out.append(ch)
        return bytes(out), 0

    return params_key, spec, "stdin -> case-transformed stdout, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_byte_filter(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    kind = rng.choice(["digits", "alpha", "printable", "drop_byte", "in_range"])
    drop_b = rng.choice([0, 10, 32, 44, 65, 97, 120])
    lo_b = rng.randint(48, 75)
    hi_b = rng.randint(lo_b + 8, 122)

    if kind == "digits":
        params_key = "kind=digits"
        spec = "Filter stdin to emit only ASCII decimal digits ('0'-'9') to stdout, discarding all other bytes. Exit 0."
        pred_asm = """\
    cmp al, '0'
    jb .skip
    cmp al, '9'
    ja .skip
"""
        pred_py = lambda c: 48 <= c <= 57
    elif kind == "alpha":
        params_key = "kind=alpha"
        spec = "Read stdin and write only ASCII letters ('A'-'Z' and 'a'-'z') to stdout, dropping all other bytes. Exit 0."
        pred_asm = """\
    cmp al, 'A'
    jb .skip
    cmp al, 'Z'
    jbe .keep
    cmp al, 'a'
    jb .skip
    cmp al, 'z'
    ja .skip
"""
        pred_py = lambda c: (65 <= c <= 90) or (97 <= c <= 122)
    elif kind == "printable":
        params_key = "kind=printable"
        spec = "Read stdin and emit only printable ASCII bytes (0x20..0x7e inclusive) to stdout, dropping control and high bytes. Exit 0."
        pred_asm = """\
    cmp al, 0x20
    jb .skip
    cmp al, 0x7e
    ja .skip
"""
        pred_py = lambda c: 0x20 <= c <= 0x7E
    elif kind == "drop_byte":
        params_key = f"kind=drop_byte,b={drop_b}"
        spec = f"Read stdin to EOF and copy all bytes to stdout except byte value 0x{drop_b:02x} ({drop_b}), which must be removed. Exit 0."
        pred_asm = f"""\
    cmp al, {drop_b}
    je .skip
"""
        pred_py = lambda c: c != drop_b
    else:
        params_key = f"kind=in_range,lo={lo_b},hi={hi_b}"
        spec = f"Filter stdin to keep only bytes in the inclusive unsigned range [0x{lo_b:02x}, 0x{hi_b:02x}] ({lo_b}..{hi_b}), writing them in order to stdout. Exit 0."
        pred_asm = f"""\
    cmp al, {lo_b}
    jb .skip
    cmp al, {hi_b}
    ja .skip
"""
        pred_py = lambda c: lo_b <= c <= hi_b

    # Use r14 as write-cursor inside rbx+256 output staging buffer (sub rsp, 512).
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
{pred_asm}
.keep:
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
    oracle = lambda b: (bytes(c for c in b if pred_py(c)), 0)
    return params_key, spec, "stdin -> filtered stdout, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_byte_replace(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    pairs = [(32, 95), (10, 32), (97, 65), (44, 59), (48, 42), (9, 32), (101, 51), (58, 45)]
    src_b, dst_b = rng.choice(pairs)
    if variant % 3 == 1:
        src_b = rng.randint(33, 120)
        dst_b = (src_b + rng.randint(1, 20)) % 95 + 32
        if dst_b == src_b:
            dst_b = 42
    params_key = f"src={src_b},dst={dst_b}"
    spec = (
        f"Read stdin until EOF, replace every byte equal to 0x{src_b:02x} ({src_b}) with "
        f"0x{dst_b:02x} ({dst_b}), write all bytes to stdout, and exit 0."
    )
    asm = (
        _NASM_HEADER
        + _read_all_stdin_chunked_loop(".r", ".done")
        + f"""\
.xform:
    cmp byte [rbx + r13], {src_b}
    jne .next
    mov byte [rbx + r13], {dst_b}
.next:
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
    oracle = lambda b: (bytes(dst_b if x == src_b else x for x in b), 0)
    inputs = _stream_inputs(rng)
    inputs[-1] = bytes([src_b]) * 3 + b"test" + bytes([src_b, dst_b])
    return params_key, spec, "stdin -> byte-replaced stdout, exit 0", asm, _make_tests(oracle, inputs)


def _gen_dedup_adjacent_or_rle(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mode = rng.choice(["dedup_adj", "dedup_space"])
    params_key = f"mode={mode}"
    if mode == "dedup_adj":
        spec = (
            "Squeeze consecutive identical bytes across stdin (like `tr -s` for all byte values): "
            "emit each byte only if it differs from the immediately preceding byte. Exit 0."
        )
        # r14d holds prev_byte (-1 initially).
        asm = (
            _NASM_HEADER
            + """\
    sub rsp, 512
    mov rbx, rsp
    lea r15, [rsp + 256]
    mov r14d, -1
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
    movzx eax, byte [rbx + r13]
    cmp eax, r14d
    je .skip
    mov r14d, eax
    mov byte [r15 + rbp], al
    inc rbp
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

        def oracle(b: bytes) -> tuple[bytes, int]:
            out = bytearray()
            prev = -1
            for x in b:
                if x != prev:
                    out.append(x)
                    prev = x
            return bytes(out), 0
    else:
        spec = (
            "Collapse runs of consecutive ASCII space bytes (0x20) in stdin into a single space (0x20), "
            "preserving all other bytes, write to stdout, and exit 0."
        )
        asm = (
            _NASM_HEADER
            + """\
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
    cmp al, 0x20
    jne .not_sp
    test r14d, r14d
    jnz .skip
    mov r14d, 1
    jmp .keep
.not_sp:
    xor r14d, r14d
.keep:
    mov byte [r15 + rbp], al
    inc rbp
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

        def oracle(b: bytes) -> tuple[bytes, int]:
            out = bytearray()
            in_sp = False
            for x in b:
                if x == 0x20:
                    if not in_sp:
                        out.append(x)
                        in_sp = True
                else:
                    in_sp = False
                    out.append(x)
            return bytes(out), 0

    return params_key, spec, "stdin -> deduplicated stdout, exit 0", asm, _make_tests(oracle, _text_inputs(rng))


# ---------------------------------------------------------------------------
# Group 2: wc-Style Counters & Parsers (6 families)
# ---------------------------------------------------------------------------

def _gen_count_matching_bytes(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    cat = rng.choice(["newlines", "digits", "vowels", "spaces", "uppercase", "target", "target"])
    target = rng.randint(0, 255)

    if cat == "newlines":
        params_key = "cat=newlines"
        spec = "Count the number of newline bytes ('\\n', 0x0a) in stdin and print the count in decimal followed by a newline. Exit 0."
        chk = "    cmp al, 10\n    jne .next\n    inc r14\n"
        oracle_cnt = lambda b: b.count(10)
    elif cat == "digits":
        params_key = "cat=digits"
        spec = "Count the number of ASCII decimal digit characters ('0'-'9') in stdin and print the decimal total followed by '\\n'. Exit 0."
        chk = "    cmp al, '0'\n    jb .next\n    cmp al, '9'\n    ja .next\n    inc r14\n"
        oracle_cnt = lambda b: sum(48 <= x <= 57 for x in b)
    elif cat == "vowels":
        params_key = "cat=vowels"
        spec = "Count ASCII vowels (A, E, I, O, U, a, e, i, o, u) in stdin and print the decimal count followed by '\\n'. Exit 0."
        chk = """\
    or al, 0x20
    cmp al, 'a'
    je .hit
    cmp al, 'e'
    je .hit
    cmp al, 'i'
    je .hit
    cmp al, 'o'
    je .hit
    cmp al, 'u'
    jne .next
.hit:
    inc r14
"""
        oracle_cnt = lambda b: sum(x in b"AEIOUaeiou" for x in b)
    elif cat == "spaces":
        params_key = "cat=spaces"
        spec = "Count ASCII space bytes (0x20) in stdin and print the count as a decimal integer followed by '\\n'. Exit 0."
        chk = "    cmp al, 0x20\n    jne .next\n    inc r14\n"
        oracle_cnt = lambda b: b.count(32)
    elif cat == "uppercase":
        params_key = "cat=uppercase"
        spec = "Count ASCII uppercase letters ('A'-'Z') in stdin and print the decimal count followed by '\\n'. Exit 0."
        chk = "    cmp al, 'A'\n    jb .next\n    cmp al, 'Z'\n    ja .next\n    inc r14\n"
        oracle_cnt = lambda b: sum(65 <= x <= 90 for x in b)
    else:
        params_key = f"cat=target,byte={target}"
        spec = f"Count occurrences of byte 0x{target:02x} ({target}) in stdin and print the decimal count followed by '\\n'. Exit 0."
        chk = f"    cmp al, {target}\n    jne .next\n    inc r14\n"
        oracle_cnt = lambda b: b.count(target)

    asm = (
        _NASM_HEADER
        + """\
    xor r14d, r14d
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
.cnt:
    mov al, byte [rbx + r13]
"""
        + chk
        + """\
.next:
    inc r13
    cmp r13, r12
    jl .cnt
    jmp .r_read
.done:
    add rsp, 256
    mov rax, r14
    call print_u64_nl
"""
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_U64_NL
    )
    oracle = lambda b: (f"{oracle_cnt(b)}\n".encode(), 0)
    inputs = _text_inputs(rng)
    if cat == "target":
        inputs[1] = bytes([target]) * 3 + b"\n" + bytes([target ^ 1])
    return params_key, spec, "stdin -> decimal count + \\n, exit 0", asm, _make_tests(oracle, inputs)


def _gen_wc_metric(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    metric = rng.choice(["lines", "words", "bytes"])
    params_key = f"metric={metric}"
    if metric == "bytes":
        spec = "Implement `wc -c`: read stdin to EOF, count total bytes, print the decimal count followed by '\\n', and exit 0."
        asm = (
            _NASM_HEADER
            + """\
    xor r14d, r14d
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
    add r14, rax
    jmp .r_read
.done:
    add rsp, 256
    mov rax, r14
    call print_u64_nl
"""
            + _NASM_EXIT_ZERO
            + _NASM_PRINT_U64_NL
        )
        oracle = lambda b: (f"{len(b)}\n".encode(), 0)
    elif metric == "lines":
        spec = "Implement `wc -l`: count '\\n' bytes in stdin and print the decimal count followed by '\\n'. Exit 0."
        asm = (
            _NASM_HEADER
            + """\
    xor r14d, r14d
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
.lp:
    cmp byte [rbx + r13], 10
    jne .nx
    inc r14
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
    mov rax, r14
    call print_u64_nl
"""
            + _NASM_EXIT_ZERO
            + _NASM_PRINT_U64_NL
        )
        oracle = lambda b: (f"{b.count(10)}\n".encode(), 0)
    else:
        spec = (
            "Implement `wc -w`: count whitespace-delimited words in stdin (where whitespace is space ' ', "
            "tab '\\t', newline '\\n', carriage return '\\r', vertical tab 0x0b, or form feed 0x0c) and print "
            "the decimal count followed by '\\n'. Exit 0."
        )
        asm = (
            _NASM_HEADER
            + """\
    xor r14d, r14d
    xor r15d, r15d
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
.lp:
    mov al, byte [rbx + r13]
    cmp al, ' '
    je .is_ws
    cmp al, 9
    jb .non_ws
    cmp al, 13
    jbe .is_ws
.non_ws:
    test r15d, r15d
    jnz .nx
    inc r14
    mov r15d, 1
    jmp .nx
.is_ws:
    xor r15d, r15d
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
    mov rax, r14
    call print_u64_nl
"""
            + _NASM_EXIT_ZERO
            + _NASM_PRINT_U64_NL
        )

        def oracle(b: bytes) -> tuple[bytes, int]:
            ws = {32, 9, 10, 11, 12, 13}
            cnt = 0
            in_w = False
            for x in b:
                if x in ws:
                    in_w = False
                elif not in_w:
                    cnt += 1
                    in_w = True
            return f"{cnt}\n".encode(), 0

    return params_key, spec, "stdin -> decimal wc metric + \\n, exit 0", asm, _make_tests(oracle, _text_inputs(rng))


def _gen_min_max_byte(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mode = rng.choice(["min", "max"])
    params_key = f"mode={mode}"
    spec = (
        f"Find the {mode}imum unsigned byte value (0..255) across all bytes read from stdin "
        "(or 0 if stdin is empty), print it in decimal followed by '\\n', and exit 0."
    )
    init_val = 255 if mode == "min" else 0
    cmp_jmp = "jae .nx" if mode == "min" else "jbe .nx"
    asm = (
        _NASM_HEADER
        + f"""\
    mov r14d, {init_val}
    xor r15d, r15d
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
.lp:
    movzx eax, byte [rbx + r13]
    mov r15d, 1
    cmp eax, r14d
    {cmp_jmp}
    mov r14d, eax
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
    test r15d, r15d
    jnz .have
    xor r14d, r14d
.have:
    mov eax, r14d
    call print_u64_nl
"""
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_U64_NL
    )

    def oracle(b: bytes) -> tuple[bytes, int]:
        if not b:
            return b"0\n", 0
        val = min(b) if mode == "min" else max(b)
        return f"{val}\n".encode(), 0

    return params_key, spec, "stdin -> decimal min/max byte + \\n, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_parse_uint_linear_mod(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    a = rng.randint(2, 29)
    b = rng.randint(1, 97)
    m = rng.choice([7, 13, 31, 64, 97, 100, 127, 251, 997, 1000])
    params_key = f"a={a},b={b},m={m}"
    spec = (
        f"Parse an unsigned decimal integer n from stdin (skipping leading whitespace), compute "
        f"({a} * n + {b}) mod {m}, print the result in decimal followed by '\\n', and exit 0."
    )
    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 128
    xor eax, eax
    xor edi, edi
    mov rsi, rsp
    mov edx, 128
    syscall
    mov r12, rax
    xor r13d, r13d
    xor r14d, r14d
.skip_ws:
    cmp r13, r12
    jge .compute
    mov al, byte [rsp + r13]
    cmp al, ' '
    je .ws_next
    cmp al, 9
    jb .parse
    cmp al, 13
    ja .parse
.ws_next:
    inc r13
    jmp .skip_ws
.parse:
    cmp r13, r12
    jge .compute
    movzx eax, byte [rsp + r13]
    sub al, '0'
    cmp al, 9
    ja .compute
    imul r14, r14, 10
    add r14, rax
    inc r13
    jmp .parse
.compute:
    add rsp, 128
    imul rax, r14, {a}
    add rax, {b}
    xor edx, edx
    mov rcx, {m}
    div rcx
    mov rax, rdx
    call print_u64_nl
"""
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_U64_NL
    )
    inputs = [b"", b"0\n", b"1\n", b"  42\n", b"7\n", b"123\n", b"9999\n", b"100000\n", b"  0081  trailing\n", b"19", b"512\n", b"65535\n"]

    def oracle(raw: bytes) -> tuple[bytes, int]:
        s = raw.decode("latin1").lstrip()
        digits = ""
        for ch in s:
            if ch.isdigit():
                digits += ch
            else:
                break
        n = int(digits) if digits else 0
        return f"{(a * n + b) % m}\n".encode(), 0

    return params_key, spec, "stdin uint -> decimal (a*n+b)%m + \\n, exit 0", asm, _make_tests(oracle, inputs)


def _gen_sum_uint_lines(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mod_val = rng.choice([0, 97, 100, 256, 997, 1000, 4096, 65521, 65536, 1_000_000_007])
    params_key = f"mod={mod_val}"
    if mod_val == 0:
        spec = "Parse all non-negative decimal integers in stdin (separated by non-digit bytes), sum them (64-bit unsigned), and print the sum followed by '\\n'. Exit 0."
        mod_asm = ""
        oracle_mod = lambda s: s & ((1 << 64) - 1)
    else:
        spec = f"Parse all non-negative decimal integers in stdin, sum them, and print (sum mod {mod_val}) in decimal followed by '\\n'. Exit 0."
        mod_asm = f"    xor edx, edx\n    mov rcx, {mod_val}\n    div rcx\n    mov rax, rdx\n"
        oracle_mod = lambda s: s % mod_val

    asm = (
        _NASM_HEADER
        + """\
    xor r14d, r14d
    xor r15d, r15d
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
.lp:
    movzx eax, byte [rbx + r13]
    sub al, '0'
    cmp al, 9
    ja .sep
    imul r15, r15, 10
    add r15, rax
    jmp .nx
.sep:
    add r14, r15
    xor r15d, r15d
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add r14, r15
    add rsp, 256
    mov rax, r14
"""
        + mod_asm
        + "    call print_u64_nl\n"
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_U64_NL
    )

    def oracle(b: bytes) -> tuple[bytes, int]:
        total = 0
        cur = 0
        for x in b:
            if 48 <= x <= 57:
                cur = cur * 10 + (x - 48)
            else:
                total += cur
                cur = 0
        total += cur
        return f"{oracle_mod(total)}\n".encode(), 0

    inputs = [
        b"",
        b"0\n",
        b"42\n",
        b"1 2 3 4 5\n",
        b"10\n20\n30\n",
        b"100,200,300",
        b"  7   89   1234  \n  56 ",
        b"no digits here!\n",
        b"999 1001 50000 123456\n",
        b"1+" * 30 + b"1",
        b"123456789 987654321\n",
        b"\n".join(str(rng.randint(0, 5000)).encode() for _ in range(25)) + b"\n",
    ]
    return params_key, spec, "stdin uints -> decimal sum + \\n, exit 0", asm, _make_tests(oracle, inputs)


def _gen_max_line_length_or_long_lines(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mode = rng.choice(["max_len", "count_ge"])
    min_len = rng.randint(4, 20)
    params_key = f"mode={mode},min_len={min_len}" if mode == "count_ge" else "mode=max_len"
    if mode == "max_len":
        spec = "Read stdin line by line (split on '\\n') and print the maximum line length (excluding '\\n') in decimal followed by '\\n'. Exit 0."
        asm = (
            _NASM_HEADER
            + """\
    xor r14d, r14d
    xor r15d, r15d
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
.lp:
    cmp byte [rbx + r13], 10
    je .eol
    inc r15
    jmp .nx
.eol:
    cmp r15, r14
    jbe .rst
    mov r14, r15
.rst:
    xor r15d, r15d
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    cmp r15, r14
    jbe .out
    mov r14, r15
.out:
    add rsp, 256
    mov rax, r14
    call print_u64_nl
"""
            + _NASM_EXIT_ZERO
            + _NASM_PRINT_U64_NL
        )

        def oracle(b: bytes) -> tuple[bytes, int]:
            best = 0
            cur = 0
            for x in b:
                if x == 10:
                    best = max(best, cur)
                    cur = 0
                else:
                    cur += 1
            best = max(best, cur)
            return f"{best}\n".encode(), 0
    else:
        spec = (
            f"Count how many non-empty lines in stdin (split on '\\n', including a final unterminated line if non-empty) "
            f"have length >= {min_len} characters (excluding '\\n'). Print the count followed by '\\n' and exit 0."
        )
        asm = (
            _NASM_HEADER
            + f"""\
    xor r14d, r14d
    xor r15d, r15d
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
.lp:
    cmp byte [rbx + r13], 10
    je .eol
    inc r15
    jmp .nx
.eol:
    cmp r15, {min_len}
    jb .rst
    inc r14
.rst:
    xor r15d, r15d
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    cmp r15, {min_len}
    jb .out
    inc r14
.out:
    add rsp, 256
    mov rax, r14
    call print_u64_nl
"""
            + _NASM_EXIT_ZERO
            + _NASM_PRINT_U64_NL
        )

        def oracle(b: bytes) -> tuple[bytes, int]:
            cnt = 0
            cur = 0
            for x in b:
                if x == 10:
                    if cur >= min_len:
                        cnt += 1
                    cur = 0
                else:
                    cur += 1
            if cur >= min_len:
                cnt += 1
            return f"{cnt}\n".encode(), 0

    return params_key, spec, "stdin lines -> decimal metric + \\n, exit 0", asm, _make_tests(oracle, _text_inputs(rng))


# ---------------------------------------------------------------------------
# Group 3: Integer Arithmetic & Bitwise (6 families)
# ---------------------------------------------------------------------------

def _parse_first_uint(b: bytes) -> int:
    s = b.decode("latin1").lstrip()
    d = ""
    for ch in s:
        if ch.isdigit():
            d += ch
        else:
            break
    return int(d) if d else 0


_READ_ONE_UINT_ASM = """\
    sub rsp, 128
    xor eax, eax
    xor edi, edi
    mov rsi, rsp
    mov edx, 128
    syscall
    mov r12, rax
    xor r13d, r13d
    xor r14d, r14d
.ws:
    cmp r13, r12
    jge .parsed
    mov al, byte [rsp + r13]
    cmp al, ' '
    je .ws_nx
    cmp al, 9
    jb .dig
    cmp al, 13
    ja .dig
.ws_nx:
    inc r13
    jmp .ws
.dig:
    cmp r13, r12
    jge .parsed
    movzx eax, byte [rsp + r13]
    sub al, '0'
    cmp al, 9
    ja .parsed
    imul r14, r14, 10
    add r14, rax
    inc r13
    jmp .dig
.parsed:
    add rsp, 128
"""


def _gen_stdin_uint_algo(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    algo = rng.choice(["collatz", "fib_mod", "fib_mod", "digit_sum", "popcount", "reverse_digits"])
    mod_m = rng.choice([7, 13, 31, 61, 97, 127, 251, 997, 1000, 10007, 65521, 1_000_000_007])
    params_key = f"algo={algo},mod={mod_m}" if algo == "fib_mod" else f"algo={algo}"

    if algo == "collatz":
        spec = "Read unsigned integer n from stdin. Compute the number of Collatz steps (n->n/2 if even, 3n+1 if odd) to reach 1 (0 if n <= 1). Print decimal + '\\n', exit 0."
        body = """\
    xor eax, eax
    cmp r14, 1
    jbe .out
.c_loop:
    inc rax
    test r14, 1
    jnz .odd
    shr r14, 1
    jmp .chk
.odd:
    imul r14, r14, 3
    inc r14
.chk:
    cmp r14, 1
    ja .c_loop
.out:
    call print_u64_nl
"""
        def oracle(b: bytes) -> tuple[bytes, int]:
            n = _parse_first_uint(b)
            steps = 0
            while n > 1:
                n = n // 2 if n % 2 == 0 else 3 * n + 1
                steps += 1
            return f"{steps}\n".encode(), 0
    elif algo == "fib_mod":
        spec = f"Read unsigned integer n from stdin and print F(n) mod {mod_m} (F(0)=0, F(1)=1) in decimal followed by '\\n'. Exit 0."
        body = f"""\
    xor eax, eax
    mov rbx, 1
    mov rcx, r14
    mov r8, {mod_m}
    test rcx, rcx
    jz .out
.floop:
    lea r9, [rax + rbx]
    mov rax, r9
    xor edx, edx
    div r8
    mov rax, rbx
    mov rbx, rdx
    dec rcx
    jnz .floop
.out:
    xor edx, edx
    div r8
    mov rax, rdx
    call print_u64_nl
"""
        def oracle(b: bytes) -> tuple[bytes, int]:
            n = _parse_first_uint(b)
            a, b_v = 0, 1
            for _ in range(n):
                a, b_v = b_v, (a + b_v) % mod_m
            return f"{a % mod_m}\n".encode(), 0
    elif algo == "digit_sum":
        spec = "Read unsigned decimal integer n from stdin and print the sum of its base-10 digits followed by '\\n'. Exit 0."
        body = """\
    mov rax, r14
    xor r15d, r15d
    mov rcx, 10
.dloop:
    test rax, rax
    jz .out
    xor edx, edx
    div rcx
    add r15, rdx
    jmp .dloop
.out:
    mov rax, r15
    call print_u64_nl
"""
        def oracle(b: bytes) -> tuple[bytes, int]:
            n = _parse_first_uint(b)
            return f"{sum(int(c) for c in str(n))}\n".encode(), 0
    elif algo == "popcount":
        spec = "Read unsigned 64-bit integer n from stdin and print its population count (number of 1 bits in binary) followed by '\\n'. Exit 0."
        body = """\
    xor eax, eax
.ploop:
    test r14, r14
    jz .out
    mov rcx, r14
    and rcx, 1
    add rax, rcx
    shr r14, 1
    jmp .ploop
.out:
    call print_u64_nl
"""
        def oracle(b: bytes) -> tuple[bytes, int]:
            return f"{_parse_first_uint(b).bit_count()}\n".encode(), 0
    else:
        spec = "Read unsigned decimal integer n from stdin and print the decimal integer formed by reversing its base-10 digits (without leading zeros) followed by '\\n'. Exit 0."
        body = """\
    mov rax, r14
    xor r15d, r15d
    mov rcx, 10
.rloop:
    test rax, rax
    jz .out
    xor edx, edx
    div rcx
    imul r15, r15, 10
    add r15, rdx
    jmp .rloop
.out:
    mov rax, r15
    call print_u64_nl
"""
        def oracle(b: bytes) -> tuple[bytes, int]:
            n = _parse_first_uint(b)
            return f"{int(str(n)[::-1])}\n".encode(), 0

    asm = _NASM_HEADER + _READ_ONE_UINT_ASM + body + _NASM_EXIT_ZERO + _NASM_PRINT_U64_NL
    inputs = [b"0\n", b"1\n", b"2\n", b"7\n", b"12\n", b"19\n", b"27\n", b"100\n", b"255\n", b"1024\n", b"12340\n", b"98765\n"]
    return params_key, spec, "stdin uint -> decimal integer + \\n, exit 0", asm, _make_tests(oracle, inputs)


def _gen_two_uints_op(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    op = rng.choice(["add", "abs_diff", "mul", "div", "mod", "gcd", "xor", "max"])
    params_key = f"op={op}"
    desc_map = {
        "add": "their sum a + b",
        "abs_diff": "their absolute difference |a - b|",
        "mul": "their 64-bit unsigned product a * b",
        "div": "the integer quotient a / b (or 0 if b == 0)",
        "mod": "the remainder a % b (or 0 if b == 0)",
        "gcd": "their greatest common divisor gcd(a, b)",
        "xor": "their bitwise XOR (a ^ b)",
        "max": "max(a, b)",
    }
    spec = f"Read two whitespace-separated non-negative integers a and b from stdin, print {desc_map[op]} in decimal followed by '\\n', and exit 0."

    parse_two = """\
    sub rsp, 128
    xor eax, eax
    xor edi, edi
    mov rsi, rsp
    mov edx, 128
    syscall
    mov r12, rax
    xor r13d, r13d
    xor r14d, r14d
    xor r15d, r15d
.ws1:
    cmp r13, r12
    jge .done_p
    mov al, byte [rsp + r13]
    cmp al, '0'
    jb .ws1_nx
    cmp al, '9'
    jbe .dig1
.ws1_nx:
    inc r13
    jmp .ws1
.dig1:
    cmp r13, r12
    jge .done_p
    movzx eax, byte [rsp + r13]
    sub al, '0'
    cmp al, 9
    ja .ws2
    imul r14, r14, 10
    add r14, rax
    inc r13
    jmp .dig1
.ws2:
    cmp r13, r12
    jge .done_p
    mov al, byte [rsp + r13]
    cmp al, '0'
    jb .ws2_nx
    cmp al, '9'
    jbe .dig2
.ws2_nx:
    inc r13
    jmp .ws2
.dig2:
    cmp r13, r12
    jge .done_p
    movzx eax, byte [rsp + r13]
    sub al, '0'
    cmp al, 9
    ja .done_p
    imul r15, r15, 10
    add r15, rax
    inc r13
    jmp .dig2
.done_p:
    add rsp, 128
"""
    if op == "add":
        op_asm = "    lea rax, [r14 + r15]\n"
        op_fn = lambda a, b: (a + b) & ((1 << 64) - 1)
    elif op == "abs_diff":
        op_asm = "    mov rax, r14\n    sub rax, r15\n    jnb .ok\n    neg rax\n.ok:\n"
        op_fn = lambda a, b: abs(a - b)
    elif op == "mul":
        op_asm = "    mov rax, r14\n    imul rax, r15\n"
        op_fn = lambda a, b: (a * b) & ((1 << 64) - 1)
    elif op == "div":
        op_asm = "    xor eax, eax\n    test r15, r15\n    jz .ok\n    mov rax, r14\n    xor edx, edx\n    div r15\n.ok:\n"
        op_fn = lambda a, b: a // b if b else 0
    elif op == "mod":
        op_asm = "    xor eax, eax\n    test r15, r15\n    jz .ok\n    mov rax, r14\n    xor edx, edx\n    div r15\n    mov rax, rdx\n.ok:\n"
        op_fn = lambda a, b: a % b if b else 0
    elif op == "gcd":
        op_asm = """\
    mov rax, r14
    mov rbx, r15
.gloop:
    test rbx, rbx
    jz .ok
    xor edx, edx
    div rbx
    mov rax, rbx
    mov rbx, rdx
    jmp .gloop
.ok:
"""
        import math
        op_fn = math.gcd
    elif op == "xor":
        op_asm = "    mov rax, r14\n    xor rax, r15\n"
        op_fn = lambda a, b: a ^ b
    else:
        op_asm = "    mov rax, r14\n    cmp rax, r15\n    jae .ok\n    mov rax, r15\n.ok:\n"
        op_fn = max

    asm = _NASM_HEADER + parse_two + op_asm + "    call print_u64_nl\n" + _NASM_EXIT_ZERO + _NASM_PRINT_U64_NL

    def oracle(raw: bytes) -> tuple[bytes, int]:
        import re
        nums = [int(m) for m in re.findall(r"\d+", raw.decode("latin1"))]
        a = nums[0] if len(nums) >= 1 else 0
        b = nums[1] if len(nums) >= 2 else 0
        return f"{op_fn(a, b)}\n".encode(), 0

    inputs = [
        b"0 0\n",
        b"10 0\n",
        b"0 25\n",
        b"12 8\n",
        b"8 12\n",
        b"100 37\n",
        b"48 18\n",
        b"1071 462\n",
        b"999 1000\n",
        b"65536 256\n",
        b"12345 6789\n",
        b"  777\t888 \n",
    ]
    return params_key, spec, "stdin two uints -> decimal result + \\n, exit 0", asm, _make_tests(oracle, inputs)


def _gen_stream_popcount(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mode = rng.choice(["ones", "zeros"])
    params_key = f"mode={mode}"
    bit_desc = "1-bits (set bits)" if mode == "ones" else "0-bits (clear bits)"
    spec = f"Read all bytes from stdin and print the total number of {bit_desc} across the entire stream in decimal followed by '\\n'. Exit 0."
    xor_flip = "" if mode == "ones" else "    not al\n"
    asm = (
        _NASM_HEADER
        + """\
    xor r14d, r14d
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
.lp:
    movzx eax, byte [rbx + r13]
"""
        + xor_flip
        + """\
    mov ecx, 8
.bloop:
    mov edx, eax
    and edx, 1
    add r14, rdx
    shr eax, 1
    dec ecx
    jnz .bloop
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
    mov rax, r14
    call print_u64_nl
"""
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_U64_NL
    )

    def oracle(b: bytes) -> tuple[bytes, int]:
        ones = sum(x.bit_count() for x in b)
        val = ones if mode == "ones" else len(b) * 8 - ones
        return f"{val}\n".encode(), 0

    return params_key, spec, "stdin -> decimal bit count + \\n, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_bit_ops_stream(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    op = rng.choice(["bit_reverse", "nibble_swap", "rotl"])
    rot_k = rng.randint(1, 7)
    params_key = f"op={op},k={rot_k}" if op == "rotl" else f"op={op}"
    if op == "bit_reverse":
        spec = "Reverse the 8 bits of every byte read from stdin (MSB<->LSB), write the transformed bytes to stdout, and exit 0."
        op_asm = """\
    mov al, byte [rbx + r13]
    xor edx, edx
    mov ecx, 8
.brev:
    shl dl, 1
    mov r8b, al
    and r8b, 1
    or dl, r8b
    shr al, 1
    dec ecx
    jnz .brev
    mov byte [rbx + r13], dl
"""
        op_py = lambda x: int(f"{x:08b}"[::-1], 2)
    elif op == "nibble_swap":
        spec = "Swap the high and low 4-bit nibbles of every byte in stdin (`((b & 0x0f) << 4) | (b >> 4)`), write to stdout, and exit 0."
        op_asm = "    rol byte [rbx + r13], 4\n"
        op_py = lambda x: ((x & 0x0F) << 4) | (x >> 4)
    else:
        spec = f"Rotate every byte of stdin left by {rot_k} bits within 8 bits, write to stdout, and exit 0."
        op_asm = f"    rol byte [rbx + r13], {rot_k}\n"
        op_py = lambda x: ((x << rot_k) | (x >> (8 - rot_k))) & 0xFF

    asm = (
        _NASM_HEADER
        + _read_all_stdin_chunked_loop(".r", ".done")
        + ".xform:\n"
        + op_asm
        + """\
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
    oracle = lambda b: (bytes(op_py(x) for x in b), 0)
    return params_key, spec, "stdin -> bit-transformed stdout, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_hex_encode_stream(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    upper = rng.choice([False, True])
    params_key = f"upper={int(upper)}"
    letter_base = "'A' - 10" if upper else "'a' - 10"
    case_name = "uppercase" if upper else "lowercase"
    spec = f"Read raw bytes from stdin and write each byte as two {case_name} ASCII hex digits to stdout (no spaces). Exit 0."

    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 768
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
.lp:
    movzx eax, byte [rbx + r13]
    mov edx, eax
    shr edx, 4
    cmp dl, 10
    jl .hi_d
    add dl, ({letter_base})
    jmp .hi_s
.hi_d:
    add dl, '0'
.hi_s:
    mov byte [r15 + r14], dl
    and eax, 0x0f
    cmp al, 10
    jl .lo_d
    add al, ({letter_base})
    jmp .lo_s
.lo_d:
    add al, '0'
.lo_s:
    mov byte [r15 + r14 + 1], al
    add r14, 2
    inc r13
    cmp r13, r12
    jl .lp
    mov rdx, r14
    mov rsi, r15
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 768
"""
        + _NASM_EXIT_ZERO
    )
    oracle = lambda b: (b.hex().upper().encode() if upper else b.hex().encode(), 0)
    return params_key, spec, "stdin bytes -> hex stdout, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_hex_decode_stream(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    params_key = f"v={variant % 2}"
    spec = (
        "Read ASCII hexadecimal digits (0-9, a-f, A-F) from stdin, ignoring whitespace/non-hex characters, "
        "pack every pair of hex digits into a raw byte (high nibble first), write the decoded bytes to stdout, and exit 0."
    )
    # r14d = has_hi (0/1), r15d = hi_nibble
    asm = (
        _NASM_HEADER
        + """\
    sub rsp, 512
    mov rbx, rsp
    lea rbp, [rsp + 256]
    xor r14d, r14d
    xor r15d, r15d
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
    xor r8d, r8d
.lp:
    mov al, byte [rbx + r13]
    cmp al, '0'
    jb .nx
    cmp al, '9'
    ja .chk_u
    sub al, '0'
    jmp .have_nib
.chk_u:
    cmp al, 'A'
    jb .nx
    cmp al, 'F'
    ja .chk_l
    sub al, ('A' - 10)
    jmp .have_nib
.chk_l:
    cmp al, 'a'
    jb .nx
    cmp al, 'f'
    ja .nx
    sub al, ('a' - 10)
.have_nib:
    movzx eax, al
    test r14d, r14d
    jnz .emit_byte
    mov r15d, eax
    mov r14d, 1
    jmp .nx
.emit_byte:
    shl r15d, 4
    or r15d, eax
    mov byte [rbp + r8], r15b
    inc r8
    xor r14d, r14d
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    test r8, r8
    jz .r_read
    mov rdx, r8
    mov rsi, rbp
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    add rsp, 512
"""
        + _NASM_EXIT_ZERO
    )

    def oracle(b: bytes) -> tuple[bytes, int]:
        nibs = []
        for x in b:
            if 48 <= x <= 57:
                nibs.append(x - 48)
            elif 65 <= x <= 70:
                nibs.append(x - 55)
            elif 97 <= x <= 102:
                nibs.append(x - 87)
        out = bytes((nibs[i] << 4) | nibs[i + 1] for i in range(0, len(nibs) - 1, 2))
        return out, 0

    inputs = [
        b"",
        b"00\n",
        b"7f454c46",
        b"48 65 6c 6c 6f 0a\n",
        b"DEADBEEF\nCAFEBABE\n",
        b"0123456789abcdefABCDEF\n",
        b"  ff  00  80  7f \t\n",
        b"a\n",  # odd nibble ignored
        b"414243\n444546",
        b"0a0b0c0d" * 20,
        b"  --  78 79 7a  -- \n",
        bytes(rng.randrange(256) for _ in range(40)).hex().encode(),
    ]
    return params_key, spec, "stdin hex -> raw decoded bytes stdout, exit 0", asm, _make_tests(oracle, inputs)


# ---------------------------------------------------------------------------
# Group 4: Checksums & Hashes (5 families)
# ---------------------------------------------------------------------------

def _gen_fnv1a_32(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mode = rng.choice(["hex_stdout", "exit_code"])
    offset_basis = rng.choice([0x811C9DC5, 0x050C5D1F, 0x12345678, 0xCAFEBABE, 0xDEADBEEF, 0x01234567, 0x9E3779B9])
    params_key = f"mode={mode},offset=0x{offset_basis:08x}"
    if mode == "hex_stdout":
        spec = f"Compute the 32-bit FNV-1a hash of stdin (offset=0x{offset_basis:08x}, prime=0x01000193), print it as 8 lowercase hex digits + '\\n', and exit 0."
        tail = "    mov eax, r14d\n    mov r12d, 8\n    call print_hex_nl\n" + _NASM_EXIT_ZERO + _NASM_PRINT_HEX_NL
        oracle = lambda b: (_fnv1a(b, offset_basis), 0)
    else:
        spec = f"Compute the 32-bit FNV-1a hash of stdin (offset=0x{offset_basis:08x}, prime=0x01000193) and exit with status (hash & 0x7f) with empty stdout."
        tail = "    mov edi, r14d\n    and edi, 0x7f\n" + _NASM_EXIT_EDI
        oracle = lambda b: (b"", _fnv1a_int(b, offset_basis) & 0x7F)

    asm = (
        _NASM_HEADER
        + f"""\
    mov r14d, 0x{offset_basis:08x}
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
.lp:
    movzx eax, byte [rbx + r13]
    xor r14d, eax
    imul r14d, r14d, 16777619
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
"""
        + tail
    )
    return params_key, spec, "stdin -> FNV-1a hash, exit 0 or masked", asm, _make_tests(oracle, _stream_inputs(rng))


def _fnv1a_int(b: bytes, offset_basis: int) -> int:
    h = offset_basis
    for x in b:
        h = ((h ^ x) * 0x01000193) & 0xFFFFFFFF
    return h


def _fnv1a(b: bytes, offset_basis: int) -> bytes:
    return f"{_fnv1a_int(b, offset_basis):08x}\n".encode()


def _gen_djb2_hash(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mode = rng.choice(["hex_stdout", "exit_code"])
    init_h = rng.choice([5381, 0x15051, 9973, 131, 65599, 31337, 424242])
    params_key = f"mode={mode},init={init_h}"
    if mode == "hex_stdout":
        spec = f"Compute 32-bit DJB2 hash (h0={init_h}, h = (h * 33 + byte) mod 2^32) over stdin, print 8 lowercase hex digits + '\\n', exit 0."
        tail = "    mov eax, r14d\n    mov r12d, 8\n    call print_hex_nl\n" + _NASM_EXIT_ZERO + _NASM_PRINT_HEX_NL
        oracle = lambda b: (f"{_djb2_int(b, init_h):08x}\n".encode(), 0)
    else:
        spec = f"Compute 32-bit DJB2 hash (h0={init_h}, h = (h * 33 + byte) mod 2^32) over stdin and exit with status (h & 0x7f)."
        tail = "    mov edi, r14d\n    and edi, 0x7f\n" + _NASM_EXIT_EDI
        oracle = lambda b: (b"", _djb2_int(b, init_h) & 0x7F)

    asm = (
        _NASM_HEADER
        + f"""\
    mov r14d, {init_h}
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
.lp:
    movzx eax, byte [rbx + r13]
    imul r14d, r14d, 33
    add r14d, eax
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
"""
        + tail
    )
    return params_key, spec, "stdin -> DJB2 hash", asm, _make_tests(oracle, _stream_inputs(rng))


def _djb2_int(b: bytes, init_h: int) -> int:
    h = init_h & 0xFFFFFFFF
    for x in b:
        h = (h * 33 + x) & 0xFFFFFFFF
    return h


def _gen_adler32(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    params_key = f"v={variant % 2}"
    spec = "Compute standard Adler-32 checksum (a=1, b=0, mod 65521, result=(b<<16)|a) of stdin and print 8 lowercase hex digits + '\\n'. Exit 0."
    asm = (
        _NASM_HEADER
        + """\
    mov r14d, 1
    xor r15d, r15d
    sub rsp, 256
    mov rbx, rsp
    mov ebp, 65521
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
.lp:
    movzx eax, byte [rbx + r13]
    add r14d, eax
    cmp r14d, ebp
    jb .a_ok
    sub r14d, ebp
.a_ok:
    add r15d, r14d
    cmp r15d, ebp
    jb .b_ok
    sub r15d, ebp
.b_ok:
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
    shl r15d, 16
    or r15d, r14d
    mov eax, r15d
    mov r12d, 8
    call print_hex_nl
"""
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_HEX_NL
    )
    oracle = lambda b: (f"{zlib.adler32(b) & 0xFFFFFFFF:08x}\n".encode(), 0)
    return params_key, spec, "stdin -> 8-hex Adler-32 + \\n, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_crc8_or_crc32(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    kind = rng.choice(["crc8", "crc32"])
    poly8 = rng.choice([0x07, 0x31, 0x9B])
    params_key = f"kind={kind},poly=0x{poly8:02x}" if kind == "crc8" else "kind=crc32"

    if kind == "crc8":
        spec = f"Compute MSB-first CRC-8 (init=0x00, poly=0x{poly8:02x}) of stdin and print 2 lowercase hex digits + '\\n'. Exit 0."
        asm = (
            _NASM_HEADER
            + f"""\
    xor r14d, r14d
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
.lp:
    movzx eax, byte [rbx + r13]
    xor r14d, eax
    mov ecx, 8
.blp:
    test r14d, 0x80
    jz .no_x
    shl r14d, 1
    xor r14d, {poly8}
    jmp .bnx
.no_x:
    shl r14d, 1
.bnx:
    and r14d, 0xff
    dec ecx
    jnz .blp
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
    mov eax, r14d
    mov r12d, 2
    call print_hex_nl
"""
            + _NASM_EXIT_ZERO
            + _NASM_PRINT_HEX_NL
        )

        def oracle(b: bytes) -> tuple[bytes, int]:
            crc = 0
            for x in b:
                crc ^= x
                for _ in range(8):
                    crc = ((crc << 1) ^ poly8) & 0xFF if (crc & 0x80) else ((crc << 1) & 0xFF)
            return f"{crc:02x}\n".encode(), 0
    else:
        spec = "Compute standard IEEE CRC-32 (init=0xffffffff, reflected poly=0xedb88320, final xor 0xffffffff) of stdin and print 8 lowercase hex digits + '\\n'. Exit 0."
        asm = (
            _NASM_HEADER
            + """\
    mov r14d, 0xffffffff
    mov ebp, 0xedb88320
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
.lp:
    movzx eax, byte [rbx + r13]
    xor r14d, eax
    mov ecx, 8
.blp:
    test r14d, 1
    jz .no_x
    shr r14d, 1
    xor r14d, ebp
    jmp .bnx
.no_x:
    shr r14d, 1
.bnx:
    dec ecx
    jnz .blp
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
    xor r14d, 0xffffffff
    mov eax, r14d
    mov r12d, 8
    call print_hex_nl
"""
            + _NASM_EXIT_ZERO
            + _NASM_PRINT_HEX_NL
        )
        oracle = lambda b: (f"{zlib.crc32(b) & 0xFFFFFFFF:08x}\n".encode(), 0)

    return params_key, spec, "stdin -> hex CRC + \\n, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


def _gen_fletcher16_or_xor_add(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    kind = rng.choice(["fletcher16", "xor_add"])
    params_key = f"kind={kind}"
    if kind == "fletcher16":
        spec = "Compute Fletcher-16 checksum (sum1 = (sum1 + b) % 255, sum2 = (sum2 + sum1) % 255, result = (sum2 << 8) | sum1) of stdin, print 4 lowercase hex digits + '\\n', exit 0."
        asm = (
            _NASM_HEADER
            + """\
    xor r14d, r14d
    xor r15d, r15d
    sub rsp, 256
    mov rbx, rsp
    mov ebp, 255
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
.lp:
    movzx eax, byte [rbx + r13]
    add eax, r14d
    xor edx, edx
    div ebp
    mov r14d, edx
    mov eax, r15d
    add eax, r14d
    xor edx, edx
    div ebp
    mov r15d, edx
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
    shl r15d, 8
    or r15d, r14d
    mov eax, r15d
    mov r12d, 4
    call print_hex_nl
"""
            + _NASM_EXIT_ZERO
            + _NASM_PRINT_HEX_NL
        )

        def oracle(b: bytes) -> tuple[bytes, int]:
            s1, s2 = 0, 0
            for x in b:
                s1 = (s1 + x) % 255
                s2 = (s2 + s1) % 255
            return f"{((s2 << 8) | s1):04x}\n".encode(), 0
    else:
        spec = "Compute a 16-bit digest over stdin where high byte is XOR of all bytes and low byte is (sum of all bytes) & 0xff. Print 4 lowercase hex digits + '\\n', exit 0."
        asm = (
            _NASM_HEADER
            + """\
    xor r14d, r14d
    xor r15d, r15d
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
.lp:
    movzx eax, byte [rbx + r13]
    xor r14d, eax
    add r15d, eax
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
    and r14d, 0xff
    and r15d, 0xff
    shl r14d, 8
    or r14d, r15d
    mov eax, r14d
    mov r12d, 4
    call print_hex_nl
"""
            + _NASM_EXIT_ZERO
            + _NASM_PRINT_HEX_NL
        )

        def oracle(b: bytes) -> tuple[bytes, int]:
            xr, sm = 0, 0
            for x in b:
                xr ^= x
                sm = (sm + x) & 0xFF
            return f"{((xr << 8) | sm):04x}\n".encode(), 0

    return params_key, spec, "stdin -> 4-hex digest + \\n, exit 0", asm, _make_tests(oracle, _stream_inputs(rng))


# ---------------------------------------------------------------------------
# Group 5: Mini State Machines & Protocols (4 families)
# ---------------------------------------------------------------------------

def _gen_balanced_parens_or_brackets(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mode = rng.choice(["parens", "brackets"])
    params_key = f"mode={mode}"
    if mode == "parens":
        spec = "Check whether parentheses '(' and ')' in stdin are balanced (ignoring all other bytes). Print 'YES\\n' and exit 0 if balanced, or 'NO\\n' and exit 1 otherwise."
        asm = (
            _NASM_HEADER
            + """\
    xor r14d, r14d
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
.lp:
    mov al, byte [rbx + r13]
    cmp al, '('
    jne .chk_c
    inc r14d
    jmp .nx
.chk_c:
    cmp al, ')'
    jne .nx
    dec r14d
    js .fail
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    test r14d, r14d
    jnz .fail
    add rsp, 256
    mov eax, 1
    mov edi, 1
    lea rsi, [rel yes_msg]
    mov edx, 4
    syscall
    xor edi, edi
    mov eax, 60
    syscall
.fail:
    add rsp, 256
    mov eax, 1
    mov edi, 1
    lea rsi, [rel no_msg]
    mov edx, 3
    syscall
    mov edi, 1
    mov eax, 60
    syscall
__rodata_start:
yes_msg: db "YES", 10
no_msg: db "NO", 10
"""
        )

        def oracle(b: bytes) -> tuple[bytes, int]:
            d = 0
            for x in b:
                if x == 40:
                    d += 1
                elif x == 41:
                    d -= 1
                    if d < 0:
                        return b"NO\n", 1
            return (b"YES\n", 0) if d == 0 else (b"NO\n", 1)
    else:
        spec = "Check whether brackets '()', '[]', and '{}' in stdin are properly balanced (ignoring non-bracket bytes; max depth 128). Print 'YES\\n' (exit 0) if balanced, else 'NO\\n' (exit 1)."
        # Allocate 256B read buf + 128B bracket stack -> 384B total. rbp = stack base, r14 = depth.
        asm = (
            _NASM_HEADER
            + """\
    sub rsp, 384
    mov rbx, rsp
    lea rbp, [rsp + 256]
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
.lp:
    mov al, byte [rbx + r13]
    cmp al, '('
    je .push_p
    cmp al, '['
    je .push_b
    cmp al, '{'
    je .push_c
    cmp al, ')'
    je .pop_chk
    cmp al, ']'
    je .pop_chk
    cmp al, '}'
    je .pop_chk
    jmp .nx
.push_p:
    mov dl, ')'
    jmp .do_push
.push_b:
    mov dl, ']'
    jmp .do_push
.push_c:
    mov dl, '}'
.do_push:
    cmp r14d, 128
    jae .fail
    mov byte [rbp + r14], dl
    inc r14d
    jmp .nx
.pop_chk:
    test r14d, r14d
    jz .fail
    dec r14d
    cmp byte [rbp + r14], al
    jne .fail
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    test r14d, r14d
    jnz .fail
    add rsp, 384
    mov eax, 1
    mov edi, 1
    lea rsi, [rel yes_msg]
    mov edx, 4
    syscall
    xor edi, edi
    mov eax, 60
    syscall
.fail:
    add rsp, 384
    mov eax, 1
    mov edi, 1
    lea rsi, [rel no_msg]
    mov edx, 3
    syscall
    mov edi, 1
    mov eax, 60
    syscall
__rodata_start:
yes_msg: db "YES", 10
no_msg: db "NO", 10
"""
        )

        def oracle(b: bytes) -> tuple[bytes, int]:
            stk: list[int] = []
            pair = {40: 41, 91: 93, 123: 125}
            for x in b:
                if x in pair:
                    stk.append(pair[x])
                elif x in (41, 93, 125):
                    if not stk or stk.pop() != x:
                        return b"NO\n", 1
            return (b"YES\n", 0) if not stk else (b"NO\n", 1)

    inputs = [
        b"",
        b"()\n",
        b"(())()\n",
        b"(\n",
        b")\n",
        b"()(\n",
        b"abc(123[45]{6})xyz\n",
        b"([)]\n",
        b"{[()]()}\n",
        b"(((((())))))\n",
        b"a" * 80 + b"(x)" + b"b" * 200,
        b"[]{}()]\n",
    ]
    return params_key, spec, "stdin -> YES/NO + \\n, exit 0/1", asm, _make_tests(oracle, inputs)


def _gen_pattern_matcher_dfa(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    patterns = [
        b"ab", b"OK", b"foo", b"xyz", b"ELF", b"aba", b"101", b"aa",
        b"bc", b"hi", b"no", b"yes", b"bar", b"baz", b"00", b"11",
        b"cat", b"dog", b"sum", b"eof", b"::", b"//", b"->", b"==",
    ]
    pat = rng.choice(patterns)
    pat_str = pat.decode("ascii")
    params_key = f"pat={pat_str}"
    spec = (
        f"Count non-overlapping occurrences of the exact ASCII substring {pat_str!r} in stdin "
        "using a streaming matcher, print the decimal count followed by '\\n', and exit 0."
    )
    # Build deterministic KMP prefix-transition table of size len(pat) * 256?
    # Simpler & compact (<500B): compute KMP fail transitions via small embedded table for ASCII/general bytes!
    # Even cleaner: store pat bytes in rodata (len <= 3) and match streaming KMP failure loop on state `r15` (0..len(pat)-1)!
    # Wait: KMP failure transitions for 2-3 char patterns have at most 3 states! Let's compute exact state transitions on-the-fly with a small 256-entry? No, explicit state checks in registers are tiny (~40 bytes)!
    m = len(pat)
    # Compute KMP pi table in Python for pat.
    pi = [0] * m
    for i in range(1, m):
        j = pi[i - 1]
        while j > 0 and pat[i] != pat[j]:
            j = pi[j - 1]
        if pat[i] == pat[j]:
            j += 1
        pi[i] = j

    # Generate tiny deterministic state machine in NASM for current state r15d in [0..m-1].
    st_blocks = []
    for s in range(m):
        fallback = f"mov r15d, {pi[s - 1]}\n    jmp .chk_state" if s > 0 else "jmp .nx"
        st_blocks.append(
            f".st_{s}:\n"
            f"    cmp al, {pat[s]}\n"
            f"    jne .miss_{s}\n"
            + (
                "    inc r14\n    xor r15d, r15d\n    jmp .nx\n"
                if s == m - 1
                else f"    mov r15d, {s + 1}\n    jmp .nx\n"
            )
            + f".miss_{s}:\n"
            + f"    {fallback}\n"
        )
    dispatch = "\n".join(f"    cmp r15d, {s}\n    je .st_{s}" for s in range(m))

    asm = (
        _NASM_HEADER
        + """\
    xor r14d, r14d
    xor r15d, r15d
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
.lp:
    mov al, byte [rbx + r13]
.chk_state:
"""
        + dispatch
        + "\n"
        + "".join(st_blocks)
        + """\
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    jmp .r_read
.done:
    add rsp, 256
    mov rax, r14
    call print_u64_nl
"""
        + _NASM_EXIT_ZERO
        + _NASM_PRINT_U64_NL
    )

    def oracle(b: bytes) -> tuple[bytes, int]:
        return f"{b.count(pat)}\n".encode(), 0

    inputs = [
        b"",
        pat,
        pat * 4,
        b"x" + pat + b"y" + pat[:1] + pat + b"\n",
        b"aaaaaaa\n",
        b"ababababa\n",
        b"1010101\n",
        b"OK not OK ok OKOK\n",
        b"foo bar foofoo fofoo\n",
        b"ELF\x7fELFxyzELF\n",
        b"A" * 255 + pat + b"B" * 20,
        b"".join(rng.choice([b"a", b"b", pat, b"x", b"\n"]) for _ in range(40)),
    ]
    return params_key, spec, "stdin -> non-overlapping match count + \\n, exit 0", asm, _make_tests(oracle, inputs)


def _gen_whitespace_or_comment_strip(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    mode = rng.choice(["strip_ws", "strip_hash_comments"])
    params_key = f"mode={mode}"
    if mode == "strip_ws":
        spec = "Remove all ASCII whitespace bytes (' ', '\\t', '\\r', '\\n') from stdin, write remaining bytes to stdout, and exit 0."
        asm = (
            _NASM_HEADER
            + """\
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
.lp:
    mov al, byte [rbx + r13]
    cmp al, ' '
    je .skip
    cmp al, 9
    je .skip
    cmp al, 10
    je .skip
    cmp al, 13
    je .skip
    mov byte [r15 + r14], al
    inc r14
.skip:
    inc r13
    cmp r13, r12
    jl .lp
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
        oracle = lambda b: (bytes(x for x in b if x not in (32, 9, 10, 13)), 0)
    else:
        spec = (
            "Strip `#` line comments from stdin: whenever `#` is encountered outside a comment, discard `#` and all "
            "subsequent bytes up to (but not including) the next `'\\n'`. Write remaining bytes to stdout and exit 0."
        )
        asm = (
            _NASM_HEADER
            + """\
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
.lp:
    mov al, byte [rbx + r13]
    test r14d, r14d
    jz .not_c
    cmp al, 10
    jne .skip
    xor r14d, r14d
    jmp .keep
.not_c:
    cmp al, '#'
    jne .keep
    mov r14d, 1
    jmp .skip
.keep:
    mov byte [r15 + rbp], al
    inc rbp
.skip:
    inc r13
    cmp r13, r12
    jl .lp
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

        def oracle(b: bytes) -> tuple[bytes, int]:
            out = bytearray()
            in_c = False
            for x in b:
                if in_c:
                    if x == 10:
                        in_c = False
                        out.append(x)
                else:
                    if x == 35:
                        in_c = True
                    else:
                        out.append(x)
            return bytes(out), 0

    inputs = _text_inputs(rng) + [
        b"# full comment line\nkeep=1 # trailing comment\n# eof without nl",
        b"a # c1\nb # c2\n",
    ]
    return params_key, spec, "stdin -> stripped stdout, exit 0", asm, _make_tests(oracle, inputs[:12])


def _gen_csv_field_or_line_reverse(rng: random.Random, variant: int) -> tuple[str, str, str, str, list[dict]]:
    col = rng.randint(0, 3)
    sep = rng.choice([ord(","), ord(":"), ord("\t")])
    sep_name = {ord(","): "comma ','", ord(":"): "colon ':'", ord("\t"): "tab '\\t'"}[sep]
    params_key = f"col={col},sep={sep}"
    spec = (
        f"For each line in stdin (delimited by '\\n', or final line if non-empty), extract the 0-indexed {sep_name} "
        f"field {col} (empty string if fewer fields exist) and print it followed by '\\n'. Exit 0."
    )
    # r14d = cur_col, r15d = line_has_bytes
    asm = (
        _NASM_HEADER
        + f"""\
    sub rsp, 512
    mov rbx, rsp
    lea rbp, [rsp + 256]
    xor r14d, r14d
    xor r15d, r15d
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
    xor r8d, r8d
.lp:
    mov al, byte [rbx + r13]
    cmp al, 10
    je .eol
    mov r15d, 1
    cmp al, {sep}
    je .is_sep
    cmp r14d, {col}
    jne .nx
    mov byte [rbp + r8], al
    inc r8
    jmp .nx
.is_sep:
    inc r14d
    jmp .nx
.eol:
    mov byte [rbp + r8], 10
    inc r8
    xor r14d, r14d
    xor r15d, r15d
.nx:
    inc r13
    cmp r13, r12
    jl .lp
    test r8, r8
    jz .r_read
    mov rdx, r8
    mov rsi, rbp
    mov edi, 1
    mov eax, 1
    syscall
    jmp .r_read
.done:
    test r15d, r15d
    jz .exit0
    mov byte [rbp], 10
    mov edx, 1
    mov rsi, rbp
    mov edi, 1
    mov eax, 1
    syscall
.exit0:
    add rsp, 512
"""
        + _NASM_EXIT_ZERO
    )

    def oracle(b: bytes) -> tuple[bytes, int]:
        if not b:
            return b"", 0
        out = bytearray()
        lines = b.split(b"\n")
        if b.endswith(b"\n"):
            lines = lines[:-1]
        for ln in lines:
            fields = ln.split(bytes([sep]))
            if col < len(fields):
                out.extend(fields[col])
            out.append(10)
        return bytes(out), 0

    s_ch = chr(sep)
    inputs = [
        b"",
        b"\n",
        f"a{s_ch}b{s_ch}c{s_ch}d\n".encode(),
        f"only_one\n1{s_ch}2\nx{s_ch}y{s_ch}z{s_ch}w{s_ch}q\n".encode(),
        f"{s_ch}{s_ch}{s_ch}\n".encode(),
        f"no_nl_0{s_ch}no_nl_1{s_ch}no_nl_2{s_ch}no_nl_3".encode(),
        b"".join(f"r{i}c0{s_ch}r{i}c1{s_ch}r{i}c2{s_ch}r{i}c3\n".encode() for i in range(22)),
        f"alpha{s_ch}beta\ngamma{s_ch}delta{s_ch}eps\n".encode(),
        b"short\n",
        f"0{s_ch}10{s_ch}20{s_ch}30{s_ch}40\n".encode(),
        b"x" * 280 + b"\n",
        f"f0{s_ch}f1{s_ch}f2{s_ch}f3\n".encode() * 6,
    ]
    return params_key, spec, "stdin delimited lines -> extracted column + \\n, exit 0", asm, _make_tests(oracle, inputs)


# ---------------------------------------------------------------------------
# Registry of all 28 Procedural Families
# ---------------------------------------------------------------------------

PROCEDURAL_FAMILIES: list[tuple[str, Callable[[random.Random, int], tuple[str, str, str, str, list[dict]]]]] = [
    ("xor_stream", _gen_xor_stream),
    ("add_sub_mod_stream", _gen_add_sub_mod_stream),
    ("caesar_alpha", _gen_caesar_alpha),
    ("case_transform", _gen_case_transform),
    ("byte_filter", _gen_byte_filter),
    ("byte_replace", _gen_byte_replace),
    ("dedup_adjacent_or_rle", _gen_dedup_adjacent_or_rle),
    ("count_matching_bytes", _gen_count_matching_bytes),
    ("wc_metric", _gen_wc_metric),
    ("min_max_byte", _gen_min_max_byte),
    ("parse_uint_linear_mod", _gen_parse_uint_linear_mod),
    ("sum_uint_lines", _gen_sum_uint_lines),
    ("max_line_length_or_long_lines", _gen_max_line_length_or_long_lines),
    ("stdin_uint_algo", _gen_stdin_uint_algo),
    ("two_uints_op", _gen_two_uints_op),
    ("stream_popcount", _gen_stream_popcount),
    ("bit_ops_stream", _gen_bit_ops_stream),
    ("hex_encode_stream", _gen_hex_encode_stream),
    ("hex_decode_stream", _gen_hex_decode_stream),
    ("fnv1a_32", _gen_fnv1a_32),
    ("djb2_hash", _gen_djb2_hash),
    ("adler32", _gen_adler32),
    ("crc8_or_crc32", _gen_crc8_or_crc32),
    ("fletcher16_or_xor_add", _gen_fletcher16_or_xor_add),
    ("balanced_parens_or_brackets", _gen_balanced_parens_or_brackets),
    ("pattern_matcher_dfa", _gen_pattern_matcher_dfa),
    ("whitespace_or_comment_strip", _gen_whitespace_or_comment_strip),
    ("csv_field_or_line_reverse", _gen_csv_field_or_line_reverse),
]


_VAL_FAMILY_CAP: dict[str, int] = {
    "case_transform": 1,
    "dedup_adjacent_or_rle": 1,
    "wc_metric": 1,
    "min_max_byte": 1,
    "stream_popcount": 1,
    "hex_encode_stream": 1,
    "hex_decode_stream": 0,
    "adler32": 0,
    "fletcher16_or_xor_add": 1,
    "balanced_parens_or_brackets": 1,
    "whitespace_or_comment_strip": 1,
    "crc8_or_crc32": 1,
    "two_uints_op": 2,
    "stdin_uint_algo": 2,
    "bit_ops_stream": 2,
    "fnv1a_32": 2,
    "djb2_hash": 2,
}


def generate_procedural_tasks(
    split: str,
    count: int,
    *,
    smoke: bool = False,
    seed_offset: int = 0,
    forbidden_param_keys: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Generate parameterized procedural Task A candidate dicts strictly inside split's seed range."""
    if split == "train":
        lo, hi = SEED_RANGE_STEP1B_TRAIN
    elif split == "val":
        lo, hi = SEED_RANGE_STEP1B_VAL
    else:
        raise ValueError(f"Unsupported Step 1b split {split!r}; expected 'train' or 'val'")

    seen_params: set[tuple[str, str]] = set(forbidden_param_keys or set())
    val_fam_counts: dict[str, int] = {}
    tasks: list[dict[str, Any]] = []
    n_fam = len(PROCEDURAL_FAMILIES)
    idx = 0
    max_attempts = max(count * 32, 1000)

    while len(tasks) < count and idx < max_attempts:
        seed_idx = lo + seed_offset + idx
        if seed_idx >= hi:
            raise RuntimeError(f"Exhausted procedural seed range [{lo}, {hi}) for split={split}")

        fam_name, gen_fn = PROCEDURAL_FAMILIES[idx % n_fam]
        idx += 1

        if split == "val":
            cap = _VAL_FAMILY_CAP.get(fam_name, 9999)
            if val_fam_counts.get(fam_name, 0) >= cap:
                continue

        rng = random.Random(seed_idx * 104729 + 17)
        params_key, spec, io_contract, asm, tests = gen_fn(rng, idx)

        # Smoke validation still checks uniqueness across non-singleton param families.
        p_pair = (fam_name, params_key)
        if p_pair in seen_params and not smoke:
            continue
        if p_pair in seen_params and smoke and len(tasks) >= n_fam:
            continue
        seen_params.add(p_pair)
        val_fam_counts[fam_name] = val_fam_counts.get(fam_name, 0) + 1

        tasks.append(
            {
                "task_id": f"proc_{split}_{seed_idx:06d}",
                "split": split,
                "origin": "procedural",
                "family": fam_name,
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
        raise RuntimeError(f"Generated {len(tasks)} < {count} procedural tasks for split={split}")
    return tasks
