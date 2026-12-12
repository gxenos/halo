"""Frozen diagnostic of five-operation expressions. No generated model outputs enter training."""

import hashlib
import itertools
import json
import operator
import random
from pathlib import Path

from binary_writing.jsonl_io import read_jsonl
from binary_writing.task_a_v3_blocks import first_uint_program, uint_tests
from binary_writing.validate_step1c import build_step1c_row

ROOT = Path("/mnt/halo/datasets/transfer_pairs")
VIEWS = ("english", "formula", "steps")


def _task(index, ops, values):
    words, steps = [], []
    expr = "x"
    code = "    mov eax, ebx\n"
    funcs = []
    for op, k in zip(ops, values, strict=True):
        phrase, symbol, fn, asm = {
            "add": ("increase it by", "+", operator.add, f"add eax, {k}"),
            "xor": ("take its bitwise XOR with", "XOR", operator.xor, f"xor eax, {k}"),
            "mul": ("multiply it by", "*", operator.mul, f"imul eax, eax, {k}"),
            "mod": ("take its remainder modulo", "%", operator.mod,
                    f"xor edx, edx\n    mov ecx, {k}\n    div ecx\n    mov eax, edx"),
            "div": ("take its floor quotient by", "//", operator.floordiv,
                    f"xor edx, edx\n    mov ecx, {k}\n    div ecx"),
            "max": ("raise it if needed to at least", "max", max,
                    f"mov ecx, {k}\n    cmp eax, ecx\n    cmovb eax, ecx"),
        }[op]
        words.append(f"{phrase} {k}")
        steps.append(f"x = max(x, {k})" if op == "max" else f"x = x {symbol} {k}")
        funcs.append((fn, k))
        expr = f"max({expr}, {k})" if op == "max" else f"({expr} {symbol} {k})"
        code += "    " + asm + "\n"

    def solve(x):
        for fn, value in funcs:
            x = fn(x, value)
        return f"{x}\n".encode(), 0

    rules = ("Starting with x, " + ", then ".join(words), "Compute " + expr,
             "Execute in order. " + ". ".join(steps) + ". Return x")
    specs = [f"Read the first unsigned decimal run x (at most 5000) in the first 64 stdin bytes, or 0 if absent. "
             f"{rule}. Write the result as decimal and a newline to stdout. Exit 0." for rule in rules]
    task = dict(task_id=f"pair_{index}", split="diagnostic", origin="procedural", family="five_operations",
                ood_family=True, seed_idx=9000000 + index, params_key="five_operations:" + expr,
                title="Expression", spec=specs[0], io_contract="stdin to decimal line", language="nasm",
                source=first_uint_program("rbx", code + "    call print_u64\n"),
                tests=uint_tests(random.Random(9000000 + index // 2), solve))
    return task, specs


def generate():
    rng = random.Random(90123)
    orders = list(itertools.permutations(("add", "mul", "xor", "max", "mod", "div"), 5))
    rng.shuffle(orders)
    for i, order in enumerate(orders):
        missing, = sorted(set(("add", "mul", "xor", "max", "mod", "div")) - set(order))
        for _ in range(50):
            j = rng.randrange(5)
            other = order[:j] + (missing,) + order[j + 1:]
            values = [rng.randint(2, 9) if "div" in (a, b) else rng.randint(13, 97) for a, b in zip(order, other)]
            pair = [_task(i * 2 + side, seq, values) for side, seq in enumerate((order, other))]
            outputs = [[t["stdout_b64"] for t in task["tests"]] for task, _ in pair]
            if min(map(lambda row: len(set(row)), outputs)) >= 4 and sum(a != b for a, b in zip(*outputs)) >= 6:
                yield (order, other), pair
                break


def select(groups, verified, prior):
    seen = {t[k] for t in prior for k in ("elf_sha256", "behavior_sig", "fingerprint") if t.get(k)}
    by_id = {t["task_id"]: t for t in verified}
    orders, rows = set(), []
    for seqs, pair in groups:
        if orders.intersection(seqs) or any(t["task_id"] not in by_id for t, _ in pair):
            continue
        tasks = [by_id[t["task_id"]] for t, _ in pair]
        keys = {t[k] for t in tasks for k in ("elf_sha256", "behavior_sig", "fingerprint")}
        if len(keys) != 6 or keys & seen:
            continue
        index = len(rows) // 6
        block = []
        for view, label in enumerate(VIEWS):
            for side, (task, (_, specs)) in enumerate(zip(tasks, pair)):
                row = build_step1c_row(dict(task, spec=specs[view]), split="eval", prompt_idx=index)
                row.update(id=f"{index}_{label}_{side}", split="diagnostic", family=label)
                block.append(row)
        rows.extend(block)
        orders.update(seqs)
        seen.update(keys)
        if len(rows) == 1200:
            return rows
    raise ValueError(f"Only {len(rows) // 6} pairs survived")


def load_pairs(digest):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    matches = [name for name in ("screen", "confirm") if manifest[name] == digest]
    if len(matches) != 1:
        raise ValueError("unrecognized pair digest")
    path = ROOT / f"{matches[0]}.jsonl"
    start = 100 if matches[0] == "confirm" else 0
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("pair digest mismatch")
    rows = read_jsonl(path)
    if [r["id"] for r in rows] != [f"{i}_{v}_{s}" for i in range(start, start + 100) for v in VIEWS for s in range(2)]:
        raise ValueError("unexpected diagnostic order")
    return rows


def summarize(bits):
    """The two sides are adjacent. Each group contains three presentations of the same pair."""
    if len(bits) != 600 or set(bits) - {"0", "1"}:
        raise ValueError("expected 100 pairs in three views")
    results = {}
    for offset, view in enumerate(VIEWS):
        pairs = [bits[i:i + 2] for i in range(2 * offset, 600, 6)]
        results[view] = {
            "solves": sum(pair.count("1") for pair in pairs),
            "both": pairs.count("11"),
            "one": pairs.count("10") + pairs.count("01"),
            "complete": "".join("1" if pair == "11" else "0" for pair in pairs),
        }
    for view in VIEWS[1:]:
        changes = list(zip(results["english"]["complete"], results[view]["complete"], strict=True))
        results[view]["gains"] = changes.count(("0", "1"))
        results[view]["losses"] = changes.count(("1", "0"))
    return results
