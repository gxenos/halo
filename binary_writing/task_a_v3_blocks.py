"""NASM building blocks the V3 procedural families compose: register layouts, byte operations, predicates, skeletons."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from binary_writing.task_a_procedural import _NASM_EXIT_ZERO, _NASM_HEADER, _make_tests, _stream_inputs

GenReturn = tuple[str, str, str, str, list[dict[str, Any]], dict[str, str]]

# buf, n, i, s0, s1, s2: every one survives a syscall and the print helper below.
_LAYOUT_REGISTERS = (
    ("rbx", "r12", "r13", "r14", "r15", "rbp"),
    ("r12", "rbx", "rbp", "r14", "r15", "r13"),
    ("rbp", "r14", "rbx", "r12", "r13", "r15"),
)

# Prints RAX in decimal plus a newline. Clobbers rax, rcx, rdx, rsi, rdi, r11.
PRINT_U64 = """\
print_u64:
    sub rsp, 24
    lea rsi, [rsp + 23]
    mov byte [rsi], 10
    mov edi, 10
.digit:
    xor edx, edx
    div rdi
    add dl, '0'
    dec rsi
    mov byte [rsi], dl
    test rax, rax
    jnz .digit
    lea rdx, [rsp + 24]
    sub rdx, rsi
    mov edi, 1
    mov eax, 1
    syscall
    add rsp, 24
    ret
"""

# Prints the low ECX hex digits of EAX plus a newline. Clobbers rax, rcx, rdx, rsi, rdi, r11.
PRINT_HEX = """\
print_hex:
    sub rsp, 16
    mov byte [rsp + rcx], 10
    lea edi, [rcx + 1]
.digit:
    mov edx, eax
    and edx, 15
    cmp edx, 10
    jb .store
    add edx, 39
.store:
    add edx, 48
    dec ecx
    mov byte [rsp + rcx], dl
    shr eax, 4
    test ecx, ecx
    jnz .digit
    mov edx, edi
    mov rsi, rsp
    mov edi, 1
    mov eax, 1
    syscall
    add rsp, 16
    ret
"""


def r32(reg: str) -> str:
    """The 32-bit name of a 64-bit register."""
    return f"{reg}d" if reg[1:].isdigit() else f"e{reg[1:]}"


@dataclass(frozen=True)
class Layout:
    """Register assignment and read-chunk size of one streaming program."""

    buf: str
    n: str
    i: str
    s0: str
    s1: str
    s2: str
    chunk: int

    @property
    def d0(self) -> str:
        return r32(self.s0)

    @property
    def d1(self) -> str:
        return r32(self.s1)

    @property
    def d2(self) -> str:
        return r32(self.s2)

    @property
    def cell(self) -> str:
        return f"byte [{self.buf} + {self.i}]"

    @property
    def out_cell(self) -> str:
        """The next byte of the output area that starts right after the read chunk."""
        return f"byte [{self.buf} + {self.s2} + {self.chunk}]"

    def describe(self, *, s0: str = "", s1: str = "", s2: str = "") -> str:
        roles = [
            f"{self.buf}={self.chunk}B stdin buffer",
            f"{self.n}=bytes read",
            f"{self.i}=index",
            "al=current byte",
        ]
        roles += [f"{reg}={role}" for reg, role in ((self.s0, s0), (self.s1, s1), (self.s2, s2)) if role]
        return ", ".join(roles) + "."


@dataclass(frozen=True)
class ByteOp:
    """One transform of the byte in AL; may clobber ecx and edx."""

    key: str
    desc: str
    asm: str
    fn: Callable[[int], int]


@dataclass(frozen=True)
class BytePred:
    """One test of the byte in AL; jumps to the `{no}` label when it fails, may clobber ecx, edx and esi."""

    key: str
    desc: str
    template: str
    fn: Callable[[int], bool]
    focus: tuple[int, ...]

    def asm(self, no: str) -> str:
        return self.template.replace("{no}", no)


@dataclass(frozen=True)
class FoldStep:
    """One update of the 32-bit state `{s}` by the zero-extended byte in EAX; may clobber ecx."""

    key: str
    desc: str
    template: str
    fn: Callable[[int, int], int]

    def asm(self, state32: str) -> str:
        return self.template.replace("{s}", state32)


def draw_layout(rng: random.Random) -> Layout:
    return Layout(*rng.choice(_LAYOUT_REGISTERS), chunk=rng.choice([64, 128, 256]))


def show_byte(value: int) -> str:
    char = chr(value)
    return f"0x{value:02x} ('{char}')" if 33 <= value <= 126 and char not in "'\\\"" else f"0x{value:02x} ({value})"


def _reverse_bits(b: int) -> int:
    return int(f"{b:08b}"[::-1], 2)


def build_byte_op(kind: str, rng: random.Random, label: str) -> ByteOp:
    """Build one parameterized byte operation; `label` keeps the local labels of two operations apart."""
    k = rng.randint(1, 254)
    n = rng.randint(1, 4)
    if kind == "xor":
        return ByteOp(f"xor{k}", f"XOR it with 0x{k:02x}", f"    xor al, {k}\n", lambda b: b ^ k)
    if kind == "add":
        return ByteOp(f"add{k}", f"add {k} modulo 256", f"    add al, {k}\n", lambda b: (b + k) & 255)
    if kind == "sub":
        return ByteOp(f"sub{k}", f"subtract {k} modulo 256", f"    sub al, {k}\n", lambda b: (b - k) & 255)
    if kind == "and":
        return ByteOp(f"and{k}", f"AND it with 0x{k:02x}", f"    and al, {k}\n", lambda b: b & k)
    if kind == "or":
        return ByteOp(f"or{k}", f"OR it with 0x{k:02x}", f"    or al, {k}\n", lambda b: b | k)
    if kind == "not":
        return ByteOp("not", "invert all 8 bits", "    not al\n", lambda b: b ^ 255)
    if kind == "neg":
        return ByteOp("neg", "negate it modulo 256", "    neg al\n", lambda b: -b & 255)
    if kind == "nibbles":
        return ByteOp("nibbles", "swap its two nibbles", "    rol al, 4\n", lambda b: (b << 4 | b >> 4) & 255)
    if kind == "shl":
        return ByteOp(
            f"shl{n}", f"shift it left by {n} (dropping overflow)", f"    shl al, {n}\n", lambda b: b << n & 255
        )
    if kind == "shr":
        return ByteOp(f"shr{n}", f"shift it right by {n} (logical)", f"    shr al, {n}\n", lambda b: b >> n)
    if kind == "fold_shr":
        asm = f"    mov ecx, eax\n    shr cl, {n}\n    xor al, cl\n"
        return ByteOp(f"foldshr{n}", f"XOR it with itself shifted right by {n}", asm, lambda b: b ^ b >> n)
    if kind == "bitrev":
        loop = f".rev_{label}"
        asm = (
            f"    mov ecx, 8\n{loop}:\n    shr al, 1\n    adc dl, dl\n    dec ecx\n    jnz {loop}\n    mov eax, edx\n"
        )
        return ByteOp("bitrev", "reverse the order of its 8 bits", asm, _reverse_bits)
    if kind in ("upper", "lower"):
        first, delta, verb = (97, "sub", "uppercase") if kind == "upper" else (65, "add", "lowercase")
        skip = f".case_{label}"
        asm = f"    mov ecx, eax\n    sub cl, {first}\n    cmp cl, 26\n    jae {skip}\n    {delta} al, 32\n{skip}:\n"
        step = -32 if kind == "upper" else 32
        return ByteOp(
            kind,
            f"{verb} it if it is an ASCII letter",
            asm,
            lambda b: b + step if first <= b < first + 26 else b,
        )
    raise ValueError(f"unknown byte operation {kind!r}")


BYTE_OP_KINDS = (
    "xor", "add", "sub", "and", "or", "not", "neg", "nibbles", "shl", "shr", "fold_shr", "bitrev", "upper", "lower",
)  # fmt: skip


def draw_byte_ops(rng: random.Random, count: int, kinds: Iterable[str] = BYTE_OP_KINDS) -> list[ByteOp]:
    """Draw `count` operations of distinct kinds."""
    return [build_byte_op(kind, rng, f"{pos}") for pos, kind in enumerate(rng.sample(list(kinds), count))]


_CLASS_RANGES = {
    "digit": (48, 10, "an ASCII digit"),
    "upper": (65, 26, "an ASCII uppercase letter"),
    "lower": (97, 26, "an ASCII lowercase letter"),
    "punct": (33, 15, "a byte from 0x21 to 0x2f"),
    "control": (0, 32, "a control byte (below 0x20)"),
}


def build_byte_pred(kind: str, rng: random.Random, label: str) -> BytePred:
    """Build one parameterized byte predicate; `label` keeps the local labels of two predicates apart."""
    t = rng.randint(40, 200)
    char = rng.choice([32, 44, 46, 48, 49, 65, 69, 97, 101, 108, 111, 10, 0])
    mask = 1 << rng.randint(0, 6)
    if kind in _CLASS_RANGES:
        first, size, desc = _CLASS_RANGES[kind]
        asm = f"    mov ecx, eax\n    sub cl, {first}\n    cmp cl, {size}\n    jae {{no}}\n"
        edges = (max(0, first - 1), first, first + size - 1, first + size)
        return BytePred(kind, desc, asm, lambda b: first <= b < first + size, edges)
    if kind == "below":
        return BytePred(
            f"below{t}", f"less than {t}", f"    cmp al, {t}\n    jae {{no}}\n", lambda b: b < t, (t - 1, t)
        )
    if kind == "at_least":
        return BytePred(
            f"atleast{t}", f"at least {t}", f"    cmp al, {t}\n    jb {{no}}\n", lambda b: b >= t, (t - 1, t)
        )
    if kind == "equal":
        return BytePred(
            f"eq{char}",
            f"equal to {show_byte(char)}",
            f"    cmp al, {char}\n    jne {{no}}\n",
            lambda b: b == char,
            (char, char ^ 1),
        )
    if kind == "differs":
        return BytePred(
            f"ne{char}",
            f"different from {show_byte(char)}",
            f"    cmp al, {char}\n    je {{no}}\n",
            lambda b: b != char,
            (char, char ^ 1),
        )
    if kind == "either":
        other = rng.choice([c for c in (9, 33, 45, 47, 58, 66, 98, 116, 122, 255) if c != char])
        yes = f".either_{label}"
        return BytePred(
            f"either{char}_{other}",
            f"equal to {show_byte(char)} or {show_byte(other)}",
            f"    cmp al, {char}\n    je {yes}\n    cmp al, {other}\n    jne {{no}}\n{yes}:\n",
            lambda b: b in (char, other),
            (char, other),
        )
    if kind == "bit_set":
        return BytePred(
            f"set{mask}",
            f"a byte with bit 0x{mask:02x} set",
            f"    test al, {mask}\n    jz {{no}}\n",
            lambda b: bool(b & mask),
            (mask, 255 ^ mask),
        )
    if kind == "bit_clear":
        return BytePred(
            f"clear{mask}",
            f"a byte with bit 0x{mask:02x} clear",
            f"    test al, {mask}\n    jnz {{no}}\n",
            lambda b: not b & mask,
            (mask, 255 ^ mask),
        )
    if kind == "even_parity":
        return BytePred(
            "evenparity",
            "a byte with an even number of 1 bits",
            "    test al, al\n    jnp {no}\n",
            lambda b: b.bit_count() % 2 == 0,
            (0, 1, 3, 7),
        )
    if kind == "modulus":
        m = rng.randint(3, 11)
        r = rng.randrange(m)
        asm = (
            "    movzx eax, al\n    mov esi, eax\n"
            f"    xor edx, edx\n    mov ecx, {m}\n    div ecx\n    mov eax, esi\n    cmp edx, {r}\n    jne {{no}}\n"
        )
        return BytePred(
            f"mod{m}_{r}", f"congruent to {r} modulo {m}", asm, lambda b: b % m == r, (r, r + m, r + 2 * m, r + 1)
        )
    if kind == "twin_nibbles":
        asm = "    mov ecx, eax\n    rol cl, 4\n    cmp cl, al\n    jne {no}\n"
        return BytePred(
            "twin", "a byte whose two nibbles are equal", asm, lambda b: b >> 4 == b & 15, (0x11, 0x33, 0x34)
        )
    raise ValueError(f"unknown byte predicate {kind!r}")


BYTE_PRED_KINDS = (
    *_CLASS_RANGES, "below", "at_least", "equal", "differs", "either", "bit_set", "bit_clear", "even_parity", "modulus",
    "twin_nibbles",
)  # fmt: skip


def draw_byte_preds(rng: random.Random, count: int, kinds: Iterable[str] = BYTE_PRED_KINDS) -> list[BytePred]:
    """Draw `count` predicates of distinct kinds."""
    return [build_byte_pred(kind, rng, f"{pos}") for pos, kind in enumerate(rng.sample(list(kinds), count))]


_U32 = 0xFFFFFFFF


def _rol32(x: int, k: int) -> int:
    return (x << k | x >> (32 - k)) & _U32


def draw_fold_steps(rng: random.Random, count: int) -> list[FoldStep]:
    """Draw distinct 32-bit state updates; the first one always consumes the byte."""
    k = rng.randint(1, 15)
    c = rng.randint(1, 9999)
    absorb = [
        FoldStep("add", "add b to h", "    add {s}, eax\n", lambda h, b: (h + b) & _U32),
        FoldStep("xor", "XOR b into h", "    xor {s}, eax\n", lambda h, b: h ^ b),
        FoldStep("sub", "subtract b from h", "    sub {s}, eax\n", lambda h, b: (h - b) & _U32),
    ]
    stir = [
        FoldStep(f"rol{k}", f"rotate h left by {k}", f"    rol {{s}}, {k}\n", lambda h, b: _rol32(h, k)),
        FoldStep(
            f"shladd{k}",
            f"add (h << {k}) to h",
            f"    mov ecx, {{s}}\n    shl ecx, {k}\n    add {{s}}, ecx\n",
            lambda h, b: (h + (h << k)) & _U32,
        ),
        FoldStep(
            f"shrxor{k}",
            f"XOR (h >> {k}) into h",
            f"    mov ecx, {{s}}\n    shr ecx, {k}\n    xor {{s}}, ecx\n",
            lambda h, b: h ^ h >> k,
        ),
        FoldStep(f"addc{c}", f"add {c} to h", f"    add {{s}}, {c}\n", lambda h, b: (h + c) & _U32),
        FoldStep("not", "invert all bits of h", "    not {s}\n", lambda h, b: h ^ _U32),
    ]
    return [rng.choice(absorb), *rng.sample(stir, count - 1)]


def fold_bytes(steps: list[FoldStep], init: int, data: bytes) -> int:
    h = init
    for b in data:
        for step in steps:
            h = step.fn(h, b)
    return h


def set_reg(reg32: str, value: int) -> str:
    return f"    mov {reg32}, {value}\n" if value else f"    xor {reg32}, {reg32}\n"


def write_stdout(pointer: str, length: str) -> str:
    """write(1, pointer, length) where `pointer` is a register or a `lea` operand in brackets."""
    load = f"    lea rsi, {pointer}\n" if pointer.startswith("[") else f"    mov rsi, {pointer}\n"
    return f"    mov rdx, {length}\n{load}    mov edi, 1\n    mov eax, 1\n    syscall\n"


def stream_program(
    layout: Layout,
    body: str,
    *,
    init: str = "",
    chunk_init: str = "",
    flush: str = "",
    finish: str = "",
    exit_asm: str = _NASM_EXIT_ZERO,
    tail: str = "",
    scratch: int = 0,
) -> str:
    """Read stdin in chunks and run `body` per byte (AL holds it); `body` may jump to .next.

    `init` runs after the stack frame exists, `flush` after each chunk, `finish` once at EOF, and `tail` holds
    subroutines and read-only data.
    """
    ly = layout
    return (
        _NASM_HEADER
        + f"    sub rsp, {ly.chunk + scratch}\n    mov {ly.buf}, rsp\n{init}"
        + f"""\
.read:
    xor eax, eax
    xor edi, edi
    mov rsi, {ly.buf}
    mov edx, {ly.chunk}
    syscall
    test rax, rax
    jle .eof
    mov {ly.n}, rax
    xor {r32(ly.i)}, {r32(ly.i)}
{chunk_init}.byte:
    movzx eax, {ly.cell}
{body}.next:
    inc {ly.i}
    cmp {ly.i}, {ly.n}
    jb .byte
{flush}    jmp .read
.eof:
{finish}"""
        + exit_asm
        + tail
    )


def map_program(layout: Layout, body: str, *, init: str = "", finish: str = "", tail: str = "") -> str:
    """Rewrite each byte in place: `body` leaves the new byte in AL and falls through."""
    return stream_program(
        layout,
        f"{body}    mov {layout.cell}, al\n",
        init=init,
        flush=write_stdout(layout.buf, layout.n),
        finish=finish,
        tail=tail,
    )


def compact_program(layout: Layout, body: str, *, init: str = "") -> str:
    """Keep a subset of the bytes: `body` jumps to .next to drop one, else leaves the output byte in AL."""
    return stream_program(
        layout,
        f"{body}    mov byte [{layout.buf} + {layout.s2}], al\n    inc {layout.s2}\n",
        init=init,
        chunk_init=set_reg(layout.d2, 0),
        flush=write_stdout(layout.buf, layout.s2),
    )


def expand_program(layout: Layout, body: str, *, per_byte: int, init: str = "", tail: str = "") -> str:
    """Emit up to `per_byte` bytes for each input byte: `body` stores to `layout.out_cell` and bumps `layout.s2`."""
    return stream_program(
        layout,
        body,
        init=init,
        chunk_init=set_reg(layout.d2, 0),
        flush=write_stdout(f"[{layout.buf} + {layout.chunk}]", layout.s2),
        scratch=layout.chunk * per_byte,
        tail=tail,
    )


def uint_stream_program(layout: Layout, on_number: str, *, init: str = "", finish: str = "", tail: str = "") -> str:
    """Call `on_number` (value in `layout.s0`, free to use s2 and the scratch registers) for every decimal run."""
    ly = layout
    body = f"""\
    sub eax, '0'
    cmp eax, 9
    ja .sep
    imul {ly.s0}, {ly.s0}, 10
    add {ly.s0}, rax
    mov {ly.d1}, 1
    jmp .next
.sep:
    test {ly.d1}, {ly.d1}
    jz .next
    call on_number
"""
    end = f"    test {ly.d1}, {ly.d1}\n    jz .done\n    call on_number\n.done:\n{finish}"
    number = f"on_number:\n{on_number}    xor {ly.d0}, {ly.d0}\n    xor {ly.d1}, {ly.d1}\n    ret\n"
    start = set_reg(ly.d0, 0) + set_reg(ly.d1, 0)
    return stream_program(ly, body, init=start + init, finish=end, tail=number + tail)


def first_uint_program(value_reg: str, body: str, *, exit_asm: str = _NASM_EXIT_ZERO, tail: str = PRINT_U64) -> str:
    """Read at most 64 bytes, leave the first decimal run (0 if none) in `value_reg`, then run `body`."""
    v = value_reg
    return (
        _NASM_HEADER
        + f"""\
    sub rsp, 64
    xor eax, eax
    xor edi, edi
    mov rsi, rsp
    mov edx, 64
    syscall
    xor {r32(v)}, {r32(v)}
    lea rcx, [rsp + rax]
.skip:
    cmp rsi, rcx
    jae .parsed
    movzx eax, byte [rsi]
    inc rsi
    sub eax, '0'
    cmp eax, 9
    ja .skip
.digit:
    imul {v}, {v}, 10
    add {v}, rax
    cmp rsi, rcx
    jae .parsed
    movzx eax, byte [rsi]
    inc rsi
    sub eax, '0'
    cmp eax, 9
    jbe .digit
.parsed:
{body}"""
        + exit_asm
        + tail
    )


def stream_tests(
    rng: random.Random, oracle: Callable[[bytes], tuple[bytes, int]], focus: Iterable[int] = ()
) -> list[dict[str, Any]]:
    """Twelve generic stdin streams plus two that concentrate on the byte values the task discriminates."""
    pool = [b & 255 for b in focus] or [65, 97, 48]
    mixed = bytes(rng.choice([*pool, *pool, 32, 66, 200]) for _ in range(90))
    return _make_tests(oracle, [*_stream_inputs(rng), bytes(pool), mixed])


def explicit_tests(oracle: Callable[[bytes], tuple[bytes, int]], inputs: Iterable[bytes]) -> list[dict[str, Any]]:
    """Unit tests for the distinct members of `inputs`."""
    return _make_tests(oracle, list(dict.fromkeys(inputs)))


def uint_tests(
    rng: random.Random, oracle: Callable[[int], tuple[bytes, int]], *, top: int = 5000
) -> list[dict[str, Any]]:
    """Single-number inputs (first decimal run of at most 64 bytes) for `oracle(n)`."""
    picks = [0, 1, 2, 7, 10, 16, 99, top, *(rng.randint(3, top) for _ in range(4))]
    inputs = [b"", b"no digits\n", *(f"{n}\n".encode() for n in picks), f"  n={picks[-1]} x 77\n".encode()]
    values = [0, 0, *picks, picks[-1]]
    by_input = dict(zip(inputs, values, strict=True))
    return _make_tests(lambda data: oracle(by_input[data]), list(by_input))


def uint_list_tests(
    rng: random.Random, oracle: Callable[[list[int]], tuple[bytes, int]], *, top: int = 900
) -> list[dict[str, Any]]:
    """Inputs holding any number of decimal runs for `oracle(numbers)`."""
    lists = [[], [0], [5], [1, 2, 3, 4, 5], [top, 1, top], [10, 10, 10]]
    lists += [[rng.randint(0, top) for _ in range(size)] for size in (2, 3, 6, 9, 14, 24)]
    seps = [" ", "\n", ", ", " x ", "\t"]
    by_input = {b"none\n": [], b"a7b08c\n": [7, 8]}
    for numbers in lists:
        sep = rng.choice(seps)
        by_input[(sep.join(map(str, numbers)) + rng.choice(["", "\n"])).encode()] = numbers
    return _make_tests(lambda data: oracle(by_input[data]), list(by_input))
