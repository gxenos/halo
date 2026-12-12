"""Offline checks for development-only data, without reading any production dataset."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if importlib.util.find_spec("modal") is not None:
    from binary_writing import modal_eval_official as runner

from binary_writing.development import (
    DEV_FAMILIES,
    DEV_SEEDS,
    KNOWN_SEEDS,
    development_candidates,
    load_development,
    outcome_summary,
    select_development,
    validate_split,
)
from binary_writing.eval_official import load_eval_rows, load_gsm8k_rows
from binary_writing.task_a_compiler import compile_and_verify_task
from binary_writing.task_a_procedural_v3 import SFT_FAMILIES


def _prior():
    return [{"family": name, "params_key": name + ":prior", "split": "train"} for name, _ in SFT_FAMILIES]


def _verified():
    # Simulate the compiler metadata only for exercising the split logic on non-Linux hosts.
    rows = []
    for task in development_candidates(_prior()):
        key = task["task_id"]
        rows.append(dict(task, file_size=240, insns=[], fingerprint=key, behavior_sig=key, elf_sha256=key))
    return rows


class DevelopmentTests(unittest.TestCase):
    def test_unicode_separators_are_data(self):
        row = {"prompt": "one\u2028two\u2029three\x85four", "question": "α", "answer": "42"}
        text = json.dumps(row, ensure_ascii=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.jsonl"
            path.write_text(text + "\n  \n" + text, encoding="utf-8")
            for src in (tmp, str(path)):
                self.assertEqual([r["prompt"] for r in load_eval_rows(src)], [row["prompt"]] * 2)
            self.assertEqual(load_gsm8k_rows(2, gsm8k_jsonl=str(path)), [row, row])

    def test_split_is_deterministic_balanced_and_digest_bound(self):
        tasks = _verified()
        rows = select_development([], tasks)
        self.assertEqual(rows, select_development([], _verified()))
        self.assertEqual(Counter(t["ood_family"] for t in rows), {True: 192, False: 48})
        self.assertEqual(len(set(dict(DEV_FAMILIES))), 8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dev.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(load_development(digest, Path(tmp)), rows)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_development("0" * 64, Path(tmp))
        for change in ({"split": "eval"}, {"seed_idx": 4000000}, {"prompt": rows[-1]["prompt"]}):
            with self.assertRaises(ValueError):
                validate_split([{**rows[0], **change}, *rows[1:]])

    def test_scores_are_paired_in_frozen_order(self):
        rows = [{"id": "a", "family": "x", "ood_family": True}, {"id": "b", "ood_family": False}]
        preds = [{"id": "b", "grade": {"pass_all": False}}, {"id": "a", "grade": {"pass_all": True}}]
        self.assertEqual(outcome_summary(rows, preds), {"all": "10", "unseen": "1", "unseen_passes": {"x": 1}})
        with self.assertRaises(ValueError):
            outcome_summary(rows, [preds[0]] * 2)

    def test_overlap_exclusion_and_shortage(self):
        tasks = _verified()
        prior = dict(tasks[0], spec="unrelated", insns=[[0, "ff", "unique"]])
        rows = select_development([prior], tasks)
        self.assertNotIn(prior["task_id"], {r["id"] for r in rows})
        with self.assertRaisesRegex(ValueError, "invalid development mix"):
            select_development([], [t for t in tasks if t["family"] != "adjacent_jump"])
        self.assertLessEqual(DEV_SEEDS[1], KNOWN_SEEDS[0])

    @unittest.skipUnless(
        platform.system() == "Linux" and platform.machine() == "x86_64" and shutil.which("nasm"), "Linux NASM"
    )
    def test_oracles_against_native_reference(self):
        for task in development_candidates(_prior()):
            if task["ood_family"]:
                result = compile_and_verify_task(task)
                self.assertTrue(result["ok"], (task["params_key"], result.get("error")))

    @unittest.skipUnless(importlib.util.find_spec("modal"), "requires Modal CLI")
    def test_development_never_defaults_to_official_or_fresh(self):
        with patch.object(runner.eval_single_model_official, "spawn") as spawn:
            with self.assertRaises(ValueError):
                runner.main(dev_sha256="a" * 64)
            spawn.assert_not_called()
