"""Cross-check rendered expression semantics and the frozen split boundaries."""

import ast
import operator
import random
import unittest
from collections import Counter

from binary_writing.development import DEV_FAMILIES
from binary_writing.task_a_procedural_v3 import EVAL_ONLY_FAMILIES, RL_ONLY_FAMILIES, SFT_FAMILIES, generate_v3_tasks
from binary_writing.training_v4 import COMPOSITIONS
from binary_writing.training_v5 import FAMILIES, _chain


def _evaluate(node, x):
    if isinstance(node, ast.Name):
        assert node.id == "x"
        return x
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Call):
        func = {"floor": int, "min": min, "max": max}[node.func.id]
        return func(*(_evaluate(arg, x) for arg in node.args))
    op = {ast.Add: operator.add, ast.Mult: operator.mul, ast.Div: operator.truediv,
          ast.Mod: operator.mod, ast.BitXor: operator.xor}[type(node.op)]
    return op(_evaluate(node.left, x), _evaluate(node.right, x))


class TransferTest(unittest.TestCase):
    def test_formula_matches_oracle(self):
        for seed in range(500):
            formula, _, _, oracle = _chain(random.Random(seed), 32)
            code = ast.parse(formula.replace("XOR", "^"), mode="eval").body
            for value in (0, 1, 123, 255, 5000):
                self.assertEqual(_evaluate(code, value), oracle(value), formula)

    def test_new_families(self):
        previous = SFT_FAMILIES + COMPOSITIONS + DEV_FAMILIES + EVAL_ONLY_FAMILIES + RL_ONLY_FAMILIES
        self.assertTrue(set(dict(previous)).isdisjoint(dict(FAMILIES)))
        tasks = generate_v3_tasks(
            FAMILIES, split="v5_train", seed_range=(8000000, 9000000), per_family=50,
            ood_family=False, used_params=set(),
        )
        self.assertEqual(Counter(t["family"] for t in tasks), Counter(dict.fromkeys(dict(FAMILIES), 50)))
        for task in tasks:
            self.assertGreaterEqual(len({t["stdout_b64"] for t in task["tests"]}), 2)
