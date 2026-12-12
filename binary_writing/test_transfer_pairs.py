"""Contract tests for the paired composition diagnostic."""

import unittest

from binary_writing.transfer_pairs import generate, summarize


class PairsTest(unittest.TestCase):
    def test_orders_and_inputs(self):
        used = set()
        for orders, pair in generate():
            if used.intersection(orders):
                continue
            used.update(orders)
            self.assertEqual(sum(a != b for a, b in zip(*orders)), 1)
            left, right = (task["tests"] for task, _ in pair)
            self.assertEqual([x["stdin_b64"] for x in left], [x["stdin_b64"] for x in right])
            self.assertGreaterEqual(sum(a["stdout_b64"] != b["stdout_b64"] for a, b in zip(left, right)), 6)
        self.assertGreaterEqual(len(used), 400)

    def test_exact_pairs(self):
        result = summarize("111001" + "011111" * 99)
        self.assertEqual(result["english"]["both"], 1)
        self.assertEqual(result["formula"]["solves"], 199)
        self.assertEqual(result["steps"]["gains"], 99)
        self.assertEqual(result["steps"]["losses"], 1)
        with self.assertRaises(ValueError):
            summarize("11")
