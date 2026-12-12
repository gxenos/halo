"""Unit tests for the V3 families, replay selection and tier gates; the assembler-backed ones need nasm on Linux."""

from __future__ import annotations

import base64
import copy
import platform
import shutil
import unittest

from binary_writing.grpo_v3 import build_group, summarize_rollouts
from binary_writing.replay_v3 import REPLAY_SHARES, oasst_conversations, replay_row, select_replay
from binary_writing.task_a_compiler import compile_and_verify_task
from binary_writing.task_a_procedural_v3 import (
    EVAL_ONLY_FAMILIES,
    RL_ONLY_FAMILIES,
    SEED_RANGE_V3_EVAL,
    SEED_RANGE_V3_FRESH,
    SEED_RANGE_V3_RL,
    SEED_RANGE_V3_SFT_TRAIN,
    SEED_RANGE_V3_SFT_VAL,
    SFT_FAMILIES,
    generate_fresh_v3_tasks,
    generate_v3_tasks,
    has_informative_tests,
    interleave_by_family,
)
from binary_writing.validate_v3 import behavior_fingerprint, code_template, spec_template, validate_tiers

CAN_ASSEMBLE = platform.system() == "Linux" and platform.machine() == "x86_64" and shutil.which("nasm") is not None


def _task(task_id: str, family: str, *, ood: bool, spec: str, asm: str, fingerprint: str) -> dict:
    return {
        "task_id": task_id,
        "family": family,
        "ood_family": ood,
        "spec": spec,
        "insns": [[0x400078, "", asm]],
        "fingerprint": fingerprint,
    }


def _tiers() -> tuple[list[dict], list[dict], list[dict]]:
    held_out, rl_only, sft = EVAL_ONLY_FAMILIES[0][0], RL_ONLY_FAMILIES[0][0], SFT_FAMILIES[0][0]
    return (
        [
            _task("e1", held_out, ood=True, spec="Add 3 to y.", asm="add eax,0x3", fingerprint="a"),
            _task("e2", sft, ood=False, spec="XOR with 5.", asm="xor al,0x5", fingerprint="b"),
        ],
        [_task("r1", rl_only, ood=True, spec="Run 7.", asm="inc r12", fingerprint="c")],
        [_task("s1", sft, ood=False, spec="XOR with 9.", asm="xor al,0x9", fingerprint="d")],
    )


class FamilyTest(unittest.TestCase):
    def test_tiers_are_disjoint_and_seed_ranges_do_not_overlap(self) -> None:
        names = [name for tier in (SFT_FAMILIES, RL_ONLY_FAMILIES, EVAL_ONLY_FAMILIES) for name, _ in tier]
        self.assertEqual(len(names), len(set(names)))
        ranges = sorted(
            [(0, 2_000_000), SEED_RANGE_V3_SFT_TRAIN, SEED_RANGE_V3_SFT_VAL, SEED_RANGE_V3_EVAL, SEED_RANGE_V3_RL,
             SEED_RANGE_V3_FRESH]
        )  # fmt: skip
        for (_, end), (start, _) in zip(ranges, ranges[1:], strict=False):
            self.assertLessEqual(end, start)

    def test_generation_is_deterministic_and_never_repeats_parameters(self) -> None:
        def make(used: set) -> list[dict]:
            return generate_v3_tasks(
                SFT_FAMILIES, split="x", seed_range=SEED_RANGE_V3_RL, per_family=2, ood_family=False, used_params=used
            )

        used: set[tuple[str, str]] = set()
        first = make(used)
        self.assertEqual(first, make(set()))
        second = make(used)
        self.assertFalse({t["params_key"] for t in first} & {t["params_key"] for t in second})
        self.assertEqual({t["family"] for t in first}, {name for name, _ in SFT_FAMILIES})
        for task in first:
            self.assertTrue(10 <= len(task["tests"]) <= 20, task["family"])

    def test_fresh_tasks_are_held_out_and_spread_over_families(self) -> None:
        tasks = generate_fresh_v3_tasks(len(EVAL_ONLY_FAMILIES))
        self.assertEqual({t["family"] for t in tasks}, {name for name, _ in EVAL_ONLY_FAMILIES})
        for task in tasks:
            self.assertTrue(SEED_RANGE_V3_FRESH[0] <= task["seed_idx"] < SEED_RANGE_V3_FRESH[1])
        with self.assertRaises(ValueError):
            generate_fresh_v3_tasks(4, seed=SEED_RANGE_V3_EVAL[0])

    def test_a_mostly_constant_suite_is_not_informative(self) -> None:
        def suite(same: int, other: int) -> list[dict]:
            return [{"stdout_b64": "", "exit_code": 0}] * same + [{"stdout_b64": "", "exit_code": 1}] * other

        self.assertFalse(has_informative_tests(suite(9, 1)))
        self.assertTrue(has_informative_tests(suite(6, 4)))

    def test_interleave_spreads_families_over_every_prefix(self) -> None:
        tasks = [{"family": f, "n": n} for f in "ab" for n in range(3)]
        self.assertEqual([t["family"] for t in interleave_by_family(tasks)], ["a", "b"] * 3)

    @unittest.skipUnless(CAN_ASSEMBLE, "needs nasm on x86-64 Linux")
    def test_every_v3_family_assembles_and_passes_its_tests(self) -> None:
        families = [*SFT_FAMILIES[-27:], *RL_ONLY_FAMILIES, *EVAL_ONLY_FAMILIES]
        tasks = generate_v3_tasks(
            families, split="x", seed_range=SEED_RANGE_V3_FRESH, per_family=2, ood_family=False, used_params=set()
        )
        for task in tasks:
            result = compile_and_verify_task(task)
            self.assertTrue(result["ok"], f"{task['params_key']}: {result.get('error')}")

    @unittest.skipUnless(CAN_ASSEMBLE, "needs nasm on x86-64 Linux")
    def test_fingerprint_ignores_the_encoding_and_sees_the_behavior(self) -> None:
        def fingerprint(body: str) -> str:
            source = f"BITS 64\nORG 0x400078\n_start:\n{body}    mov eax, 60\n    syscall\n"
            tests = [{"stdin": str(i), "stdout": "", "exit_code": 7} for i in range(10)]
            task = {"task_id": "t", "split": "x", "origin": "x", "family": "x", "spec": "x", "source": source}
            # Equal outcomes need a constant stdin to pass the degenerate-suite check.
            result = compile_and_verify_task({**task, "tests": [{**t, "stdin": ""} for t in tests]})
            self.assertTrue(result["ok"], result.get("error"))
            return behavior_fingerprint(base64.b64decode(result["elf_b64"]))

        self.assertEqual(fingerprint("    mov edi, 7\n"), fingerprint("    mov edi, 3\n    add edi, 4\n"))


class TierGateTest(unittest.TestCase):
    def test_clean_tiers_pass(self) -> None:
        report = validate_tiers(*_tiers())
        self.assertEqual(report["eval_ood_fraction"], 0.5)

    def test_each_kind_of_leak_is_refused(self) -> None:
        def broken(tier: int, **changes: object) -> tuple:
            tiers = copy.deepcopy(_tiers())
            tiers[tier][0].update(changes)
            return tiers

        leaks = {
            "held-out family in SFT": broken(2, family=EVAL_ONLY_FAMILIES[1][0]),
            "held-out family in RL": broken(1, family=EVAL_ONLY_FAMILIES[1][0]),
            "RL-only family in SFT": broken(2, family=RL_ONLY_FAMILIES[0][0]),
            "wrong OOD label": broken(0, ood_family=False),
            "spec wording": broken(2, spec="Add 99 to y."),
            "instruction sequence": broken(1, insns=[[0, "", "add eax,0x63"]]),
            "behavior in SFT": broken(2, fingerprint="a"),
            "behavior in RL": broken(1, fingerprint="b"),
        }
        for what, tiers in leaks.items():
            with self.subTest(what), self.assertRaises(AssertionError):
                validate_tiers(*tiers)

    def test_templates_mask_constants_only(self) -> None:
        same = code_template([[0, "", "add r12,0x5"]]), code_template([[0, "", "add r12,0x7f"]])
        self.assertEqual(*same)
        self.assertNotEqual(same[0], code_template([[0, "", "add r13,0x5"]]))
        self.assertEqual(spec_template("Add 3 to 'x'."), spec_template("Add 41 to 'y'."))


class ReplayTest(unittest.TestCase):
    def test_oasst_follows_top_ranked_human_english_replies(self) -> None:
        base = {"lang": "en", "synthetic": False, "deleted": False, "review_result": True, "rank": None}
        rows = [
            {**base, "message_id": "q", "parent_id": None, "text": "Q"},
            {**base, "message_id": "b", "parent_id": "q", "text": "worse", "rank": 1},
            {**base, "message_id": "a", "parent_id": "q", "text": "best", "rank": 0},
            {**base, "message_id": "s", "parent_id": None, "text": "made", "synthetic": True},
            {**base, "message_id": "f", "parent_id": None, "text": "Frage", "lang": "de"},
            {**base, "message_id": "lone", "parent_id": None, "text": "unanswered"},
        ]
        self.assertEqual(list(oasst_conversations(rows)), [("oasst2_q", ["Q", "best"])])

    def test_replay_rows_refuse_control_markup(self) -> None:
        self.assertIsNone(replay_row("x", "1", ["say <bytes_start>", "ok"], "train"))
        self.assertIsNone(replay_row("x", "1", ["q", " "], "train"))

    def test_selection_hits_the_mix_and_skips_seen_prompts(self) -> None:
        sources = {s: [(f"{s}_{i}", [f"{s} question {i}", "a"]) for i in range(60)] for s in REPLAY_SHARES}
        seen = {f"gsm8k question {i}" for i in range(20)}
        rows = select_replay(sources, 100, split="train", seen_prompts=seen, fits=lambda m: True, seed=1)
        self.assertEqual(len(rows), 100)
        asked = {r["messages"][0]["content"] for r in rows}
        self.assertFalse(asked & {f"gsm8k question {i}" for i in range(20)})
        with self.assertRaises(RuntimeError):
            select_replay(sources, 400, split="train", seen_prompts=set(), fits=lambda m: True, seed=1)


class GrpoGroupTest(unittest.TestCase):
    def _samples(self, rewards: list[float], *, finish: str = "stop") -> list[dict]:
        return [
            {"content": "c", "reasoning": "r", "finish_reason": finish, "reward": r, "pass_all": r == 1.0}
            for r in rewards
        ]

    def test_group_keeps_finished_samples_with_a_reward_spread(self) -> None:
        cut = self._samples([0.0], finish="length")
        group = build_group("p", self._samples([1.0, 0.2, 0.2, 0.9]) + cut)
        assert group is not None
        self.assertEqual(group["rewards"], [1.0, 0.2, 0.2, 0.9])
        self.assertEqual(len(group["completions"]), 4)
        self.assertEqual(group["completions"][0][0]["reasoning_content"], "r")

    def test_tied_or_mostly_cut_groups_are_dropped(self) -> None:
        self.assertIsNone(build_group("p", self._samples([0.2] * 8)))
        self.assertIsNone(build_group("p", self._samples([1.0, 0.1]) + self._samples([0.0] * 6, finish="length")))

    def test_require_pass_drops_groups_that_only_rank_failures(self) -> None:
        failures = self._samples([0.1, 0.2, 0.15, 0.0])
        self.assertIsNotNone(build_group("p", failures))
        self.assertIsNone(build_group("p", failures, require_pass=True))
        cut_pass = self._samples([1.0], finish="length")
        self.assertIsNone(build_group("p", failures + cut_pass, require_pass=True))
        group = build_group("p", failures + self._samples([1.0]), require_pass=True)
        assert group is not None
        self.assertEqual(group["rewards"], [0.1, 0.2, 0.15, 0.0, 1.0])

    def test_summary_separates_the_tiers(self) -> None:
        rows = [
            {"ood_family": False, "samples": self._samples([1.0, 1.0])},
            {"ood_family": True, "samples": self._samples([1.0, 0.0])},
            {"ood_family": True, "samples": self._samples([0.0, 0.0])},
        ]
        summary = summarize_rollouts(rows)
        self.assertEqual(summary["all"]["pass_rate"], 0.5)
        self.assertEqual(summary["sft_families"]["all_solved"], 1)
        self.assertEqual(summary["rl_only_families"]["none_solved"], 1)


if __name__ == "__main__":
    unittest.main()
