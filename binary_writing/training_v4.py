"""Deterministic training-only compositions with Python oracles, independent of development generators."""

from __future__ import annotations

import random
from typing import Any

from binary_writing.task_a_procedural_v3 import SFT_FAMILIES, generate_v3_tasks, interleave_by_family
from binary_writing.task_a_v3_blocks import (
    PRINT_U64,
    compact_program,
    draw_byte_ops,
    draw_byte_preds,
    draw_fold_steps,
    draw_layout,
    first_uint_program,
    fold_bytes,
    map_program,
    set_reg,
    stream_program,
    stream_tests,
    uint_tests,
)
from binary_writing.validate_stage1 import normalize_prompt_text
from binary_writing.validate_v3 import code_template, spec_template


def _mapped(rng: random.Random, variant: int) -> tuple:
    layout = draw_layout(rng)
    left, right = draw_byte_ops(rng, 2)
    (test,) = draw_byte_preds(rng, 1)
    if variant % 2:
        rule = f"If the byte is {test.desc}, {left.desc}. Otherwise {right.desc}."
        asm = test.asm(".other") + left.asm + "    jmp .store\n.other:\n" + right.asm + ".store:\n"
        source = map_program(layout, asm)

        def oracle(data: bytes):
            return bytes(left.fn(x) if test.fn(x) else right.fn(x) for x in data), 0
    else:
        rule = f"First {left.desc}. If the result is {test.desc}, {right.desc} and emit it. Otherwise discard it."
        asm = left.asm + "    movzx eax, al\n" + test.asm(".next") + right.asm
        source = compact_program(layout, asm)

        def oracle(data: bytes):
            return bytes(right.fn(y) for y in map(left.fn, data) if test.fn(y)), 0

    spec = f"Handle each unsigned byte from stdin independently through EOF. {rule} Write results in order to stdout. Exit 0."
    return (
        f"{variant % 2}-{test.key}-{left.key}-{right.key}",
        spec,
        "raw stdin to raw stdout",
        source,
        stream_tests(rng, oracle, test.focus),
    )


def _filtered_fold(rng: random.Random, variant: int) -> tuple:
    layout = draw_layout(rng)
    (test,) = draw_byte_preds(rng, 1)
    steps = draw_fold_steps(rng, 2)
    initial = rng.randrange(1, 10000)
    actions = ", then ".join(step.desc for step in steps)
    spec = (
        f"Set unsigned 32-bit h to {initial}. For every unsigned byte b from stdin to EOF, if b is {test.desc}, "
        f"{actions}. Wrap all arithmetic at 32 bits. Print the final h in decimal with a newline and exit 0."
    )
    body = test.asm(".next") + "    movzx eax, al\n" + "".join(step.asm(layout.d0) for step in steps)
    source = stream_program(
        layout,
        body,
        init=set_reg(layout.d0, initial),
        finish=f"    mov rax, {layout.s0}\n    call print_u64\n",
        tail=PRINT_U64,
    )

    def oracle(data: bytes):
        result = fold_bytes(steps, initial, bytes(filter(test.fn, data)))
        return f"{result}\n".encode(), 0

    return (
        f"{initial}-{test.key}-{steps[0].key}-{steps[1].key}",
        spec,
        "raw stdin to decimal line",
        source,
        stream_tests(rng, oracle, test.focus),
    )


def _arithmetic(rng: random.Random, variant: int) -> tuple:
    a, b, d = rng.randint(2, 99), rng.randint(1, 500), rng.randint(3, 91)
    mode = variant % 4
    expressions = (
        (f"floor(({a} * n + {b}) / {d})", lambda n: (a * n + b) // d),
        (f"({a} * n + {b}) modulo {d}", lambda n: (a * n + b) % d),
        (f"{a} * floor(n / {d}) + {b}", lambda n: a * (n // d) + b),
        (f"{a} * (n modulo {d}) + {b}", lambda n: a * (n % d) + b),
    )
    expr, fn = expressions[mode]
    calc = f"    imul rax, rax, {a}\n    add rax, {b}\n"
    divide = f"    xor edx, edx\n    mov ecx, {d}\n    div rcx\n"
    if mode % 2:
        divide += "    mov eax, edx\n"
    body = "    mov rax, rbx\n" + (calc + divide if mode < 2 else divide + calc) + "    call print_u64\n"
    spec = (
        f"Find the first unsigned decimal number n (at most 5000) in the first 64 stdin bytes, using zero if missing. "
        f"Compute {expr} and write it as decimal followed by a newline to stdout. Exit 0."
    )
    tests = uint_tests(rng, lambda n: (f"{fn(n)}\n".encode(), 0))
    return f"{mode}-{a}-{b}-{d}", spec, "stdin to decimal line", first_uint_program("rbx", body), tests


COMPOSITIONS = (("branch_transform", _mapped), ("predicate_fold", _filtered_fold), ("quotient_affine", _arithmetic))


def candidates(reserved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    used = {(t["family"], t["params_key"].split(":", 1)[1]) for t in reserved}
    return [
        task
        for families, seeds, limit in (
            (COMPOSITIONS, (6_000_000, 6_300_000), 1300),
            (SFT_FAMILIES, (6_300_000, 7_300_000), 90),
        )
        for task in generate_v3_tasks(
            families,
            split="v4_train",
            seed_range=seeds,
            per_family=limit,
            ood_family=False,
            used_params=used,
            origin="procedural_v4",
        )
    ]


def distinct_training_tasks(reserved: list[dict[str, Any]], verified: list[dict[str, Any]], families=COMPOSITIONS):
    """Reject duplicate behavior and held-out templates, then alternate new and familiar families."""
    held = [t for t in reserved if t["split"] in ("eval", "dev")]
    train_names = dict(SFT_FAMILIES + families).keys()
    unseen = [t for t in held if t["family"] not in train_names]
    specs = {spec_template(t["spec"]) for t in unseen}
    code = {code_template(t["insns"]) for t in unseen}

    def signatures(t):
        return {(name, t[name]) for name in ("params_key", "elf_sha256", "behavior_sig", "fingerprint")} | {
            ("spec", normalize_prompt_text(t["spec"]))
        }

    seen = set()
    for task in reserved:
        seen.update(signatures(task))
    new = [t for t in verified if t["family"] in dict(families)]
    old = [t for t in verified if t["family"] in dict(SFT_FAMILIES)]
    groups = [iter(interleave_by_family(group)) for group in (new, old)]
    while groups:
        for group in groups.copy():
            task = next(group, None)
            if task is None:
                groups.remove(group)
                continue
            keys = signatures(task)
            if keys & seen or spec_template(task["spec"]) in specs or code_template(task["insns"]) in code:
                continue
            seen.update(keys)
            yield task
