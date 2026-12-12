"""Composition coverage and exclusion checks, without fetching a dataset."""

import unittest
from collections import Counter

from binary_writing.development import DEV_FAMILIES, KNOWN_SEEDS
from binary_writing.task_a_procedural_v3 import EVAL_ONLY_FAMILIES, RL_ONLY_FAMILIES, SFT_FAMILIES, generate_v3_tasks
from binary_writing.training_v4 import COMPOSITIONS, distinct_training_tasks


class TrainingTests(unittest.TestCase):
    def test_compositions_have_separate_names_and_nonconstant_tests(self):
        names = set(dict(COMPOSITIONS))
        self.assertFalse(names & set(dict(SFT_FAMILIES + EVAL_ONLY_FAMILIES + RL_ONLY_FAMILIES + DEV_FAMILIES)))
        self.assertGreaterEqual(6000000, KNOWN_SEEDS[1])
        tasks = generate_v3_tasks(
            COMPOSITIONS,
            split="v4_train",
            seed_range=(6000000, 6300000),
            per_family=16,
            ood_family=False,
            used_params=set(),
        )
        self.assertEqual(Counter(t["family"] for t in tasks), Counter(dict.fromkeys(names, 16)))
        for task in tasks:
            self.assertGreaterEqual(len({t["stdout_b64"] for t in task["tests"]}), 2)

    def test_no_development_leaks(self):
        dev = {
            "split": "dev",
            "family": DEV_FAMILIES[0][0],
            "spec": "prior 5",
            "params_key": "prior:5",
            "elf_sha256": "hash",
            "behavior_sig": "signature",
            "fingerprint": "probe",
            "insns": [[0, "ff", "prior"]],
        }
        train = {
            "split": "v4_train",
            "family": COMPOSITIONS[0][0],
            "spec": "new 7",
            "params_key": "new:7",
            "elf_sha256": "new_hash",
            "behavior_sig": "new_signature",
            "fingerprint": "new_probe",
            "insns": [[0, "ff", "new"]],
        }
        self.assertEqual(list(distinct_training_tasks([dev], [train, train])), [train])
        for key in ("params_key", "elf_sha256", "behavior_sig", "fingerprint", "insns", "family"):
            self.assertFalse(list(distinct_training_tasks([dev], [{**train, key: dev[key]}])), key)
        self.assertFalse(list(distinct_training_tasks([dev], [{**train, "spec": "prior 9"}])))
