"""Offline unit tests for Step 1c procedural families, test splitting, and anti-contamination gates."""

from __future__ import annotations

import base64
import copy
import hashlib
import random
import unittest

from binary_writing.elf64 import PF_R, PF_X, wrap_code_as_elf64
from binary_writing.task_a_compiler import CANONICAL_ENTRY, CANONICAL_VADDR
from binary_writing.task_a_procedural import (
    SEED_RANGE_STEP1B_TRAIN,
    SEED_RANGE_STEP1C_EVAL,
    SEED_RANGE_STEP1C_FRESH,
    SEED_RANGE_STEP1C_RL,
    generate_procedural_tasks,
)
from binary_writing.task_a_procedural_step1c import (
    STEP1C_PROCEDURAL_FAMILIES,
    generate_fresh_eval_tasks,
    generate_step1c_procedural_tasks,
)
from binary_writing.validate_step1c import (
    build_step1c_row,
    split_public_hidden_tests,
    validate_step1c_dataset,
)


def _make_valid_step1c_fixture(n_eval: int = 4, n_rl: int = 6):
    def _mk_row(split: str, idx: int, seed_base: int) -> dict:
        exit_c = (idx + seed_base) % 120 + 1
        code = bytes([0xBF, exit_c, 0x00, 0x00, 0x00, 0xB8, 0x3C, 0x00, 0x00, 0x00, 0x0F, 0x05])
        elf = wrap_code_as_elf64(code, vaddr=CANONICAL_VADDR, p_flags=PF_R | PF_X)
        sha = hashlib.sha256(elf).hexdigest()
        tests = [
            {
                "stdin_b64": base64.b64encode(f"in_{split}_{idx}_{j}".encode()).decode("ascii"),
                "stdout_b64": base64.b64encode(f"out_{j % 3}".encode()).decode("ascii"),
                "exit_code": j % 2,
            }
            for j in range(10)
        ]
        task = {
            "task_id": f"proc_s1c_{split}_{seed_base + idx:06d}",
            "split": split,
            "origin": "procedural",
            "family": "affine_byte_stream",
            "ood_family": True,
            "seed_idx": seed_base + idx,
            "params_key": f"affine_byte_stream:a={2 * idx + 3},c={seed_base + idx}",
            "title": f"affine_byte_stream ({split} {idx})",
            "spec": f"Exit cleanly with status {exit_c} for {split} item {idx}.",
            "io_contract": f"empty -> exit {exit_c}",
            "language": "nasm",
            "file_size": len(elf),
            "elf_sha256": sha,
            "behavior_sig": f"sig_{split}_{seed_base}_{idx}",
            "insns": [
                [CANONICAL_ENTRY, "bf" + f"{exit_c:02x}" + "000000", f"mov edi, {exit_c}"],
                [CANONICAL_ENTRY + 5, "b83c000000", "mov eax, 60"],
                [CANONICAL_ENTRY + 10, "0f05", "syscall"],
            ],
            "tests": tests,
        }
        return build_step1c_row(task, split=split, prompt_idx=idx)

    eval_rows = [_mk_row("eval", i, SEED_RANGE_STEP1C_EVAL[0]) for i in range(n_eval)]
    rl_rows = [_mk_row("rl_train", i, SEED_RANGE_STEP1C_RL[0]) for i in range(n_rl)]
    return eval_rows, rl_rows


class Step1cTest(unittest.TestCase):
    def test_all_10_step1c_procedural_families_and_splitting(self) -> None:
        self.assertEqual(len(STEP1C_PROCEDURAL_FAMILIES), 10)

        for idx, (fam_name, gen_fn) in enumerate(STEP1C_PROCEDURAL_FAMILIES):
            rng = random.Random(100_000 + idx * 31)
            params_key, spec, io_contract, asm, tests = gen_fn(rng, idx)
            self.assertTrue(params_key, msg=fam_name)
            self.assertTrue(spec, msg=fam_name)
            self.assertTrue(io_contract, msg=fam_name)
            self.assertIn("BITS 64", asm, msg=fam_name)
            self.assertIn("ORG 0x400078", asm, msg=fam_name)
            self.assertIn("_start:", asm, msg=fam_name)
            self.assertGreaterEqual(len(tests), 10, msg=fam_name)
            self.assertLessEqual(len(tests), 14, msg=fam_name)

            pub, hid, combined = split_public_hidden_tests(tests)
            self.assertEqual(len(pub), 3, msg=fam_name)
            self.assertEqual(len(pub) + len(hid), len(combined), msg=fam_name)
            self.assertGreaterEqual(len({(t["stdout_b64"], t["exit_code"]) for t in pub}), 2, msg=fam_name)
            self.assertGreaterEqual(len({(t["stdout_b64"], t["exit_code"]) for t in hid}), 2, msg=fam_name)

    def test_high_cardinality_disjoint_generation_with_step1b_forbidden(self) -> None:
        # Simulate Step 1b procedural forbidden keys from train/val.
        s1b_train = generate_procedural_tasks("train", 120)
        s1b_val = generate_procedural_tasks("val", 20)
        forbidden = {
            (t["family"], t["params_key"].split(":", 1)[1])
            for t in s1b_train + s1b_val
        }

        eval_tasks = generate_step1c_procedural_tasks(
            "eval", 100, ood_fraction=0.70, forbidden_param_keys=forbidden, smoke=False
        )
        self.assertEqual(len(eval_tasks), 100)
        eval_keys = {(t["family"], t["params_key"].split(":", 1)[1]) for t in eval_tasks}
        self.assertEqual(len(eval_keys), 100)
        self.assertFalse(eval_keys & forbidden)
        for t in eval_tasks:
            self.assertTrue(SEED_RANGE_STEP1C_EVAL[0] <= t["seed_idx"] < SEED_RANGE_STEP1C_EVAL[1])

        forbidden_plus_eval = forbidden | eval_keys
        rl_tasks = generate_step1c_procedural_tasks(
            "rl", 650, ood_fraction=0.85, forbidden_param_keys=forbidden_plus_eval, smoke=False
        )
        self.assertEqual(len(rl_tasks), 650)
        rl_keys = {(t["family"], t["params_key"].split(":", 1)[1]) for t in rl_tasks}
        self.assertEqual(len(rl_keys), 650)
        self.assertFalse(rl_keys & forbidden_plus_eval)
        for t in rl_tasks:
            self.assertTrue(SEED_RANGE_STEP1C_RL[0] <= t["seed_idx"] < SEED_RANGE_STEP1C_RL[1])

        forbidden_all = forbidden_plus_eval | rl_keys
        fresh_tasks = generate_fresh_eval_tasks(100, forbidden_param_keys=forbidden_all)
        self.assertEqual(len(fresh_tasks), 100)
        fresh_keys = {(t["family"], t["params_key"].split(":", 1)[1]) for t in fresh_tasks}
        self.assertEqual(len(fresh_keys), 100)
        self.assertFalse(fresh_keys & forbidden_all)
        for t in fresh_tasks:
            self.assertTrue(SEED_RANGE_STEP1C_FRESH[0] <= t["seed_idx"] < SEED_RANGE_STEP1C_FRESH[1])
            self.assertTrue(t["ood_family"])

    def test_split_public_hidden_tests_rejects_degenerate_suite(self) -> None:
        degenerate = [
            {
                "stdin_b64": base64.b64encode(f"in{i}".encode()).decode("ascii"),
                "stdout_b64": base64.b64encode(b"constant").decode("ascii"),
                "exit_code": 0,
            }
            for i in range(10)
        ]
        with self.assertRaises(ValueError):
            split_public_hidden_tests(degenerate)

    def test_validate_step1c_dataset_and_leakage_gates(self) -> None:
        eval_rows, rl_rows = _make_valid_step1c_fixture()
        manifest = validate_step1c_dataset(
            eval_rows,
            rl_rows,
            target_eval=4,
            target_rl=6,
            verify_execution=False,
            generated_with=["test-harness"],
        )
        self.assertTrue(manifest["gates_passed"])
        self.assertEqual(manifest["eval_rows"], 4)
        self.assertEqual(manifest["rl_rows"], 6)

        # 1. Step 1b SHA leakage
        with self.assertRaises(AssertionError):
            validate_step1c_dataset(
                eval_rows,
                rl_rows,
                target_eval=4,
                target_rl=6,
                forbidden_shas={eval_rows[0]["elf_sha256"]},
            )

        # 2. Step 1b behavior_sig / spec / prompt / params_key leakage
        with self.assertRaises(AssertionError):
            validate_step1c_dataset(
                eval_rows,
                rl_rows,
                target_eval=4,
                target_rl=6,
                forbidden_bsigs={rl_rows[0]["behavior_sig"]},
            )
        with self.assertRaises(AssertionError):
            validate_step1c_dataset(
                eval_rows,
                rl_rows,
                target_eval=4,
                target_rl=6,
                forbidden_specs={eval_rows[1]["spec"]},
            )
        with self.assertRaises(AssertionError):
            validate_step1c_dataset(
                eval_rows,
                rl_rows,
                target_eval=4,
                target_rl=6,
                forbidden_prompts={rl_rows[1]["prompt"]},
            )
        raw_pk = eval_rows[0]["params_key"].split(":", 1)[1]
        with self.assertRaises(AssertionError):
            validate_step1c_dataset(
                eval_rows,
                rl_rows,
                target_eval=4,
                target_rl=6,
                forbidden_param_keys={(eval_rows[0]["family"], raw_pk)},
            )

        # 3. eval <-> rl_train overlap
        bad_rl = copy.deepcopy(rl_rows)
        bad_rl[0]["elf_sha256"] = eval_rows[0]["elf_sha256"]
        with self.assertRaises(AssertionError):
            validate_step1c_dataset(eval_rows, bad_rl, target_eval=4, target_rl=6)

        # 4. Seed range violation (Step 1b / Fresh / eval->rl leak)
        bad_seed_eval = copy.deepcopy(eval_rows)
        bad_seed_eval[0]["seed_idx"] = SEED_RANGE_STEP1B_TRAIN[0] + 1
        with self.assertRaises(AssertionError):
            validate_step1c_dataset(bad_seed_eval, rl_rows, target_eval=4, target_rl=6)

        bad_seed_rl = copy.deepcopy(rl_rows)
        bad_seed_rl[0]["seed_idx"] = SEED_RANGE_STEP1C_EVAL[0] + 5
        with self.assertRaises(AssertionError):
            validate_step1c_dataset(eval_rows, bad_seed_rl, target_eval=4, target_rl=6)

        # 5. Corrupted answer JSON & malformed public/hidden split
        bad_ans = copy.deepcopy(eval_rows)
        bad_ans[0]["answer"] = "{not-json"
        with self.assertRaises(AssertionError):
            validate_step1c_dataset(bad_ans, rl_rows, target_eval=4, target_rl=6)

        bad_split = copy.deepcopy(rl_rows)
        bad_split[0]["public_tests"] = [bad_split[0]["public_tests"][0]]
        with self.assertRaises(AssertionError):
            validate_step1c_dataset(eval_rows, bad_split, target_eval=4, target_rl=6)


if __name__ == "__main__":
    unittest.main()
