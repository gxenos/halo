"""Generate compositional tasks with stable register assignments and variable operation order."""

from __future__ import annotations

import random
from functools import partial

from binary_writing.task_a_procedural_v3 import generate_v3_tasks
from binary_writing.task_a_v3_blocks import (
    PRINT_U64,
    Layout,
    first_uint_program,
    map_program,
    stream_program,
    stream_tests,
    uint_tests,
)


def _chain(rng: random.Random, width: int):
    ops = rng.sample(["add", "xor", "mul", "lower", "upper", "divide", "mod"], rng.randint(2, 4))
    steps = []
    for op in ops:
        k = rng.randint(2, 12 if op in ("mul", "divide") else 120)
        choices = {
            "add": (f"x + {k}", f"add {k}", f"add eax, {k}", lambda x, n=k: x + n),
            "xor": (f"x XOR {k}", f"bitwise XOR with {k}", f"xor eax, {k}", lambda x, n=k: x ^ n),
            "mul": (f"x * {k}", f"multiply by {k}", f"imul eax, eax, {k}", lambda x, n=k: x * n),
            "lower": (
                f"max(x, {k})", f"raise values below {k} to {k}",
                f"mov ecx, {k}\n    cmp eax, ecx\n    cmovb eax, ecx", lambda x, n=k: max(x, n),
            ),
            "upper": (
                f"min(x, {k})", f"cap at {k}",
                f"mov ecx, {k}\n    cmp eax, ecx\n    cmova eax, ecx", lambda x, n=k: min(x, n),
            ),
            "divide": (
                f"floor(x / {k})", f"divide by {k} rounding down",
                f"xor edx, edx\n    mov ecx, {k}\n    div ecx", lambda x, n=k: x // n,
            ),
            "mod": (
                f"(x % {k})", f"take the remainder modulo {k}",
                f"xor edx, edx\n    mov ecx, {k}\n    div ecx\n    mov eax, edx", lambda x, n=k: x % n,
            ),
        }
        steps.append(choices[op])
    formula = "x"
    for expr, *_ in steps:
        formula = expr.replace("x", "(" + formula + ")") if "max" not in expr else expr.replace("(x,", f"({formula},")
    wording = ", then ".join(s[1] for s in steps)
    body = "".join(f"    {s[2]}\n" for s in steps)

    def apply(x):
        for step in steps:
            x = step[3](x)
        return x % (1 << width)

    return formula, wording, body, apply


def _generate(kind: str, rng: random.Random, variant: int):
    scalar = kind == "expression"
    formula, wording, body, apply = _chain(rng, 32)
    rule = f"compute {formula}" if variant % 2 else wording
    key = formula
    layout = Layout("rbx", "r12", "r13", "r14", "r15", "rbp", 128)
    if scalar:
        spec = (
            "Take x as the first unsigned decimal run in the first 64 stdin bytes (0 if absent, at most 5000). "
            f"Starting with x, {rule}. Print the result in decimal followed by a newline. Exit 0."
        )
        source = first_uint_program("rbx", "    mov eax, ebx\n" + body + "    call print_u64\n")
        tests = uint_tests(rng, lambda n: (f"{apply(n)}\n".encode(), 0))
        action = "Parse x, then " + wording + ". Print decimal."
        io = "stdin to decimal line"
    else:
        spec = f"Read stdin to EOF. For each unsigned byte x, {rule}. "
        action = "For each input byte, " + wording + ". "
        io = "raw stdin to raw stdout"
        if kind == "transform":
            suffix = "Write the low byte of each result in input order."
            source = map_program(layout, body)
            tests = stream_tests(rng, lambda data: (bytes(apply(x) & 255 for x in data), 0))
        else:
            start = rng.randint(1, 120)
            key += f"-{start}"
            init = f"    mov r14d, {start}\n"
            body += "    add r14d, eax\n"
            suffix = f"Keep a running sum of these results starting at {start}, wrapping at 32 bits. "
            if kind == "accumulate":
                io = "raw stdin to decimal line"
                suffix += "Print the final sum in decimal followed by a newline."
                source = stream_program(
                    layout, body, init=init, finish="    mov eax, r14d\n    call print_u64\n", tail=PRINT_U64
                )

                def oracle(data):
                    return f"{(start + sum(map(apply, data))) % (1 << 32)}\n".encode(), 0
            else:
                suffix += "Write the low byte of the updated sum after each input byte."
                source = map_program(layout, body + "    mov eax, r14d\n", init=init)

                def oracle(data):
                    total = start
                    output = bytearray()
                    for value in data:
                        total += apply(value)
                        output.append(total & 255)
                    return bytes(output), 0
            tests = stream_tests(rng, oracle)
        spec += suffix + " Exit 0."
        action += suffix
    plan = {
        "algorithm_plan": action,
        "register_map": "eax=current value, ecx=constant, edx=remainder. " + (
            "rbx=parsed number." if scalar else "rbx=buffer, r12=length, r13=index, r14d=sum when needed."
        ),
    }
    return key, spec, io, source, tests, plan


FAMILIES = tuple(
    ("chain_" + kind, partial(_generate, kind)) for kind in ("expression", "transform", "accumulate", "prefix")
)


def candidates():
    return generate_v3_tasks(
        FAMILIES, split="v5_train", seed_range=(8_000_000, 9_000_000), per_family=3200,
        ood_family=False, used_params=set(), origin="procedural_v5",
    )
