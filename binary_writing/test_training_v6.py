"""V6 generator and screening invariants."""

import unittest
from collections import Counter

from binary_writing.development import DEV_FAMILIES
from binary_writing.task_a_procedural_v3 import EVAL_ONLY_FAMILIES, RL_ONLY_FAMILIES, SFT_FAMILIES, generate_v3_tasks
from binary_writing.training_v6 import families, retention_mix, screening, select_parent


class CurriculumTest(unittest.TestCase):
    def test_curriculum(self):
        names = set(dict(SFT_FAMILIES + EVAL_ONLY_FAMILIES + RL_ONLY_FAMILIES + DEV_FAMILIES))
        for advanced in (False, True):
            tier = families(advanced)
            self.assertTrue(names.isdisjoint(dict(tier)))
            names.update(dict(tier))
            tasks = generate_v3_tasks(
                tier, split="v6_train", seed_range=(10000000, 11000000), per_family=10,
                ood_family=False, used_params=set(),
            )
            self.assertEqual(Counter(t["family"] for t in tasks), Counter(dict.fromkeys(dict(tier), 10)))
            for task in tasks:
                self.assertGreaterEqual(len({t["stdout_b64"] for t in task["tests"]}), 2)

    def test_thresholds(self):
        def score(seen, unseen, math):
            bits = ("1" * unseen).ljust(192, "0")
            pair = {"unseen": bits, "all": bits + ("1" * seen).ljust(48, "0"), "unseen_passes": {"x": unseen}}
            model = {"model": "test", "paired": {"42": pair}, "gsm8k_accuracy": math / 100}
            report = {"development_sha256": "test", "seeds": [42], "fresh_count": 0, "temperature": 0.2,
                      "models": [model]}
            return screening(report, "test")

        passing = score(38, 10, 89)
        self.assertTrue(passing["eligible_for_confirmation"])
        for row in [score(37, 10, 89), score(38, 9, 89), score(38, 10, 88)]:
            self.assertFalse(row["eligible_for_confirmation"])
        self.assertEqual(select_parent([passing, score(48, 9, 100)]), passing)

    def test_retention_uses_distinct_replay_ids(self):
        def rows(family, count, category="task_a"):
            return [{"id": f"{family}_{n}", "family": family, "category": category} for n in range(count)]

        v5 = rows("chain_expression", 2553) + rows("chain_prefix", 447)
        v5 += rows("known", 1200) + rows("gsm8k", 700, "general_replay")
        v5 += rows("self_oss_instruct", 80, "general_replay")
        basic = rows("curriculum_0_range", 600)
        advanced = rows("curriculum_1_blocks", 1000)
        mix = retention_mix(v5, basic, advanced)
        self.assertEqual(len(mix), 6500)
        self.assertNotIn("self_oss_instruct", {r["family"] for r in mix})
        self.assertEqual(mix, retention_mix(v5, basic, advanced))
