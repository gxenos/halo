"""Compositional curriculum with independent arithmetic and streaming oracles."""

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
    uint_list_tests,
    uint_stream_program,
    uint_tests,
)

_LAYOUT = Layout("rbx", "r12", "r13", "r14", "r15", "rbp", 128)


def _decimal(value):
    return f"{value}\n".encode(), 0


def _scalar(kind, rng, hard):
    a, b, c = rng.randint(2, 61), rng.randint(3, 113), rng.randint(2, 97)
    intro = rng.choice((
        "Take n as the first unsigned decimal number in the first 64 stdin bytes (0 if absent, n <= 5000).",
        "In the first 64 bytes of standard input, find the first run of digits n, at most 5000. Default to zero.",
    ))
    if kind == "select":
        # Separate linear branches, optionally followed by a remainder.
        d = rng.randint(2, 59)
        rule = rng.choice((
            f"If n is below {b}, compute {a} * n. Otherwise compute {d} * n + {c}.",
            f"A shipment of n parts costs {a} per part when n < {b}. Larger shipments including n = {b} cost "
            f"{d} per part plus a flat {c}. Find the total charge.",
        ))
        body = f"""    imul eax, ebx, {a}
    imul ecx, ebx, {d}
    add ecx, {c}
    cmp ebx, {b}
    cmovae eax, ecx
"""
        plan = f"Select {a}*n for n < {b}, else {d}*n+{c}."
        if hard:
            rule += f" Output only the remainder after division by {b + 3}."
            body += f"    xor edx, edx\n    mov ecx, {b + 3}\n    div ecx\n    mov eax, edx\n"
            plan += f" Reduce modulo {b + 3}."

        def solve(n):
            value = a * n if n < b else d * n + c
            return value % (b + 3) if hard else value

    elif kind == "blocks":
        # Separate quotient and remainder contributions.
        rule = rng.choice((
            f"Split n into full groups of {b} and singles. Award {a} per group and {c} per single.",
            f"Compute {a} * floor(n / {b}) + {c} * (n modulo {b}).",
        ))
        body = f"""    mov eax, ebx
    xor edx, edx
    mov ecx, {b}
    div ecx
    imul eax, eax, {a}
    imul edx, edx, {c}
    add eax, edx
"""
        plan = f"Divide n by {b}. Weight quotient by {a}, remainder by {c}, then sum."
        if hard:
            rule += f" Add a bonus of {a} when there are no singles, including for zero."
            body += f"    lea ecx, [rax + {a}]\n    test edx, edx\n    cmovz eax, ecx\n"
            plan += f" Add {a} if the remainder is zero."

        def solve(n):
            q, r = divmod(n, b)
            return a * q + c * r + (a if hard and not r else 0)

    else:
        # A bounded second loop changes the reduction for the advanced stage.
        width = rng.randint(2, 6) if hard else 1
        rule = f"For i from 1 through n, sum (({a} * i + {c}) modulo {b}) over all i."
        inner = f"    imul eax, ebx, {a}\n    add eax, {c}\n"
        if hard:
            rule = (f"Sum (({a} * i + {c} + j) modulo {b}) over the grid "
                    f"1 <= i <= n and 1 <= j <= {width}.")
            inner = f"    mov esi, {width}\n.col:\n" + inner + "    add eax, esi\n"
        body = "    xor edi, edi\n    test ebx, ebx\n    jz .done\n.row:\n" + inner
        body += f"    xor edx, edx\n    mov ecx, {b}\n    div ecx\n    add edi, edx\n"
        if hard:
            body += "    dec esi\n    jnz .col\n"
        body += "    dec ebx\n    jnz .row\n.done:\n    mov eax, edi\n"
        plan = rule + " Accumulate in edi, counting down. Use zero for an empty range."

        def solve(n):
            columns = range(1, width + 1) if hard else (0,)
            return sum((a * i + c + j) % b for i in range(1, n + 1) for j in columns)

    spec = f"{intro} {rule} Print the result to stdout in decimal with a newline and exit 0."
    source = first_uint_program("rbx", body + "    call print_u64\n")
    tests = uint_tests(rng, lambda n: _decimal(solve(n)))
    return spec, "stdin to decimal line", source, tests, plan, "rbx=n, eax=result, ecx and edx=scratch."


def _stream(kind, rng, hard):
    a, b, c = rng.randint(2, 99), rng.randint(10, 118), rng.randint(2, 97)
    finish = "    mov rax, r14\n    call print_u64\n"
    init = f"    mov r14d, {a}\n"
    io = "raw stdin to decimal line"
    intro = "Read unsigned bytes from stdin until EOF."
    ending = "Print the final value in decimal followed by a newline to stdout."
    regs = "rbx=buffer, r12=length, r13=index, eax=byte, r14=state."
    if kind == "sequence":
        rule = f"Start h at {a}. For each byte x, emit the low byte of x XOR h. "
        body = "    xor eax, r14d\n"
        if hard:
            rule += f"After emitting, increase h by {b} plus the emitted byte."
            body += f"    movzx ecx, al\n    add r14d, ecx\n    add r14d, {b}\n"
        else:
            rule += f"After emitting, multiply h by {c} and add {b}."
            body += f"    imul r14d, r14d, {c}\n    add r14d, {b}\n"
        source = map_program(_LAYOUT, body, init=init)
        io, ending = "raw stdin to raw stdout", "Write bytes to stdout in order."

        def oracle(data):
            h, out = a, bytearray()
            for x in data:
                out.append(x ^ h)
                h = ((h + out[-1] if hard else h * c) + b) & 255
            return bytes(out), 0

    elif kind == "counter":
        rule = f"Start total at {a}. For each byte x below {b}, add {c} to total."
        body = f"    cmp eax, {b}\n    jae .next\n    add r14, {c}\n"
        if hard:
            rule += " Also add the number of earlier qualifying bytes each time a byte qualifies."
            init += "    xor r15d, r15d\n"
            body += "    add r14, r15\n    inc r15\n"
            regs += " r15=prior count."
        source = stream_program(_LAYOUT, body, init=init, finish=finish, tail=PRINT_U64)

        def oracle(data):
            count = sum(x < b for x in data)
            return _decimal(a + c * count + (count * (count - 1) // 2 if hard else 0))

    elif kind == "weighted":
        rule = f"For each byte x, output {a} added to x if x is less than {b}, otherwise x XOR {c}."
        body = f"""    lea ecx, [rax + {a}]
    cmp eax, {b}
    jb .keep
    mov ecx, eax
    xor ecx, {c}
.keep:
    mov eax, ecx
"""
        if hard:
            rule += f" Before output, multiply the selected result by {b} and add the previous input byte (initially 0)."
            body = "    mov edx, eax\n" + body + f"    imul eax, eax, {b}\n    add eax, r14d\n    mov r14d, edx\n"
        source = map_program(_LAYOUT, body, init="    xor r14d, r14d\n" if hard else "")
        io, ending = "raw stdin to raw stdout", "Write the low bytes in order to stdout."

        def oracle(data):
            mapped = [x + a if x < b else x ^ c for x in data]
            if hard:
                mapped = [v * b + (data[i - 1] if i else 0) for i, v in enumerate(mapped)]
            return bytes(v & 255 for v in mapped), 0

    else:
        intro = "Read all unsigned decimal runs from stdin until EOF, each at most 900."
        rule = f"Start at {a}. For every number x, add {c} times x."
        body = f"    imul eax, r14d, {c}\n    add rbp, rax\n"
        if hard:
            rule += f" Ignore numbers smaller than {b}."
            body = f"    cmp r14d, {b}\n    jb .skip\n" + body + ".skip:\n"
        source = uint_stream_program(
            _LAYOUT, body, init=f"    mov ebp, {a}\n", finish="    mov rax, rbp\n    call print_u64\n", tail=PRINT_U64
        )
        regs = "rbx=buffer, r14=current number, r15d=in digits, rbp=total."
        io = "decimal runs to decimal line"

        def oracle(numbers):
            return _decimal(a + c * sum(v for v in numbers if not hard or v >= b))

    tests = uint_list_tests(rng, oracle) if kind == "numbers" else stream_tests(rng, oracle, [b - 1, b, b + 1])
    return f"{intro} {rule} {ending} Exit 0.", io, source, tests, rule, regs


def _make(kind: str, hard: bool, rng: random.Random, variant: int):
    builder = _scalar if kind in ("select", "blocks", "range") else _stream
    spec, io, source, tests, plan, regs = builder(kind, rng, hard)
    return plan, spec, io, source, tests, {"algorithm_plan": plan, "register_map": regs}


def families(hard):
    return tuple(
        (f"curriculum_{int(hard)}_{kind}", partial(_make, kind, hard))
        for kind in ("select", "blocks", "range", "sequence", "counter", "weighted", "numbers")
    )


def candidates(hard):
    lo = 10000000 + 1000000 * int(hard)
    return generate_v3_tasks(
        families(hard), split="v6_train", seed_range=(lo, lo + 1000000), per_family=1550,
        ood_family=False, used_params=set(), origin="procedural_v6",
    )


def screening(report: dict, expected_digest: str) -> dict:
    """Summarize a fixed development screen without exposing individual predictions."""
    if report["development_sha256"] != expected_digest or len(report["models"]) != 1:
        raise ValueError("unexpected screening comparison")
    model = report["models"][0]
    if report["seeds"] != [42] or report["fresh_count"] or report["temperature"] != 0.2:
        raise ValueError("expected single seed development protocol")
    pair = model["paired"]["42"]
    all_bits, unseen_bits = pair["all"], pair["unseen"]
    if len(all_bits) != 240 or len(unseen_bits) != 192 or set(all_bits + unseen_bits) - {"0", "1"}:
        raise ValueError("incomplete development set")
    unseen = unseen_bits.count("1")
    solved = all_bits.count("1")
    familiar = solved - unseen
    math = round(model["gsm8k_accuracy"] * 100)
    if not 0 <= familiar <= 48 or unseen != sum(pair["unseen_passes"].values()):
        raise ValueError("inconsistent scores")
    return {
        "model": model["model"],
        "unfamiliar": unseen,
        "familiar": familiar,
        "overall": solved,
        "gsm8k": math,
        "eligible_for_confirmation": unseen >= 10 and familiar >= 38 and math >= 89,
    }


def select_parent(scores):
    """Use only the supervised screens to choose the policy for fresh on-policy samples."""
    return max(scores, key=lambda s: (s["unfamiliar"], s["overall"], s["gsm8k"]))


def retention_mix(v5, basic, advanced):
    """Use only previously trained examples. Keep enough V6 programs to rehearse both stages."""
    rng = random.Random(6033)
    expression = [r for r in v5 if r["family"] == "chain_expression"]
    chains = [r for r in v5 if r["family"].startswith("chain_") and r["family"] != "chain_expression"]
    familiar = [r for r in v5 if r["category"] == "task_a" and not r["family"].startswith("chain_")]
    replay = [r for r in v5 if r["category"] == "general_replay" and r["family"] in {"gsm8k", "oasst2"}]
    rows = (
        expression + rng.sample(chains, 3000 - len(expression)) + rng.sample(familiar, 1200) + rng.sample(replay, 700)
        + rng.sample([r for r in basic if r["family"].startswith("curriculum_0_")], 600)
        + rng.sample([r for r in advanced if r["family"].startswith("curriculum_1_")], 1000)
    )
    if len(expression) != 2553 or len({r["id"] for r in rows}) != 6500:
        raise ValueError("unexpected training rows in replay")
    rng.shuffle(rows)
    return rows
