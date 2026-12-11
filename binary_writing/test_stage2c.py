"""Offline unit tests for Stage 2c 24 procedural families and Stage 2c validation/contamination gates."""

from __future__ import annotations

import base64
import copy
import hashlib
import unittest

from binary_writing.elf64 import PF_R, PF_X, wrap_code_as_elf64
from binary_writing.task_a_compiler import CANONICAL_ENTRY, CANONICAL_VADDR, decode_test_case
from binary_writing.task_a_cot import build_task_a_sft_row
from binary_writing.task_a_procedural import (
    PROCEDURAL_FAMILIES,
    SEED_RANGE_STEP1C_EVAL,
    SEED_RANGE_STEP1C_RL,
)
from binary_writing.task_a_procedural_stage2c import (
    SEED_RANGE_STAGE2C_TRAIN,
    SEED_RANGE_STAGE2C_VAL,
    STAGE2C_PROCEDURAL_FAMILIES,
    generate_stage2c_procedural_tasks,
)
from binary_writing.task_a_procedural_step1c import STEP1C_PROCEDURAL_FAMILIES
from binary_writing.test_step1b import _MockGemma4ThinkingTokenizer
from binary_writing.validate_stage2c import validate_stage2c_dataset


def _make_stage2c_fixture(n_task_tr: int = 17, n_rep_tr: int = 3, n_task_va: int = 17, n_rep_va: int = 3):
    tasks_by_id: dict[str, dict] = {}

    def _mk_task(split: str, idx: int, seed_base: int) -> dict:
        exit_c = (idx + 1) if split == "train" else (idx + 60)
        code = bytes([0xBF, exit_c, 0x00, 0x00, 0x00, 0xB8, 0x3C, 0x00, 0x00, 0x00, 0x0F, 0x05])
        elf = wrap_code_as_elf64(code, vaddr=CANONICAL_VADDR, p_flags=PF_R | PF_X)
        sha = hashlib.sha256(elf).hexdigest()
        tid = f"proc_s2c_{split}_{seed_base + idx:07d}"
        t = {
            "task_id": tid,
            "split": split,
            "origin": "procedural_s2c",
            "family": "compose_byte_pipeline",
            "seed_idx": seed_base + idx,
            "params_key": f"compose_byte_pipeline:exit={exit_c}",
            "language": "nasm",
            "spec": f"Exit cleanly with status {exit_c} for stage2c {split} item {idx}.",
            "io_contract": f"empty -> exit {exit_c}",
            "vaddr": CANONICAL_VADDR,
            "entry": CANONICAL_ENTRY,
            "p_flags": PF_R | PF_X,
            "file_size": len(elf),
            "code_size": len(code),
            "rodata_b64": "",
            "data_b64": "",
            "bss_size": 0,
            "elf_b64": base64.b64encode(elf).decode("ascii"),
            "elf_sha256": sha,
            "behavior_sig": f"s2c_sig_{split}_{seed_base}_{idx}",
            "insns": [
                [0x400078, "bf" + f"{exit_c:02x}" + "000000", f"mov edi, {exit_c}"],
                [0x40007D, "b83c000000", "mov eax, 60"],
                [0x400082, "0f05", "syscall"],
            ],
            "tests": [],
        }
        tasks_by_id[tid] = t
        return t

    def _mk_replay(split: str, idx: int) -> dict:
        return {
            "id": f"s2c_rep_{split}_{idx}",
            "category": "general_replay",
            "subcategory": "gsm8k",
            "origin": "replay",
            "family": "gsm8k",
            "language": "text",
            "source_id": f"s2c_rep_src_{split}_{idx}",
            "seed_idx": None,
            "elf_sha256": None,
            "behavior_sig": None,
            "file_size": None,
            "token_count": 0,
            "messages": [
                {"role": "user", "content": f"Compute 20 + {idx} for {split}?", "reasoning_content": None},
                {"role": "assistant", "content": f"#### {20 + idx}", "reasoning_content": None},
            ],
        }

    plan = {"algorithm_plan": "Load exit code into edi and invoke sys_exit(60).", "register_map": "edi=code, eax=60"}
    tr_rows = [
        build_task_a_sft_row(_mk_task("train", i, SEED_RANGE_STAGE2C_TRAIN[0] + 10), plan, prompt_idx=i)
        for i in range(n_task_tr)
    ]
    tr_rows += [_mk_replay("train", i) for i in range(n_rep_tr)]
    va_rows = [
        build_task_a_sft_row(_mk_task("val", i, SEED_RANGE_STAGE2C_VAL[0] + 10), plan, prompt_idx=i)
        for i in range(n_task_va)
    ]
    va_rows += [_mk_replay("val", i) for i in range(n_rep_va)]
    return tr_rows, va_rows, tasks_by_id


class TestStage2c(unittest.TestCase):
    def test_32_stage2c_families_disjoint_from_1b_and_1c(self) -> None:
        self.assertEqual(len(STAGE2C_PROCEDURAL_FAMILIES), 32)
        s1b = {f for f, _ in PROCEDURAL_FAMILIES}
        s1c = {f for f, _ in STEP1C_PROCEDURAL_FAMILIES}
        s2c = {f for f, _ in STAGE2C_PROCEDURAL_FAMILIES}
        self.assertFalse(s2c & s1b)
        self.assertFalse(s2c & s1c)

        val_tasks = generate_stage2c_procedural_tasks("val", 64, require_all_families=True)
        used_params = {(t["family"], t["params_key"].split(":", 1)[1]) for t in val_tasks}
        tr_tasks = generate_stage2c_procedural_tasks("train", 128, forbidden_param_keys=used_params, require_all_families=True)

        for t in val_tasks:
            self.assertTrue(SEED_RANGE_STAGE2C_VAL[0] <= t["seed_idx"] < SEED_RANGE_STAGE2C_VAL[1])
            self.assertEqual(t["language"], "nasm")
            self.assertIn("BITS 64", t["source"])
            self.assertIn("ORG 0x400078", t["source"])
            self.assertTrue(t["cot_plan"]["algorithm_plan"])
            self.assertTrue(t["cot_plan"]["register_map"])
            decoded = [decode_test_case(x) for x in t["tests"]]
            self.assertGreaterEqual(len({(o, rc) for _, o, rc in decoded}), 2)

        for t in tr_tasks:
            self.assertTrue(SEED_RANGE_STAGE2C_TRAIN[0] <= t["seed_idx"] < SEED_RANGE_STAGE2C_TRAIN[1])
            self.assertFalse(SEED_RANGE_STEP1C_EVAL[0] <= t["seed_idx"] < SEED_RANGE_STEP1C_EVAL[1])
            self.assertFalse(SEED_RANGE_STEP1C_RL[0] <= t["seed_idx"] < SEED_RANGE_STEP1C_RL[1])

    def test_validate_stage2c_inline_and_contamination_gates(self) -> None:
        tok = _MockGemma4ThinkingTokenizer()
        tr, va, by_id = _make_stage2c_fixture()
        manifest = validate_stage2c_dataset(
            tr,
            va,
            tok,
            max_tokens=3968,
            max_elf_bytes=400,
            check_token_budget=False,
            verified_tasks_by_id=by_id,
            generated_with=["procedural_s2c"],
        )
        self.assertTrue(manifest["gates_passed"])
        self.assertEqual(manifest["inline_byte_verified_rows"], 34)

        # Corrupted inline byte in CoT must fail.
        bad_cot = copy.deepcopy(tr)
        bad_cot[0]["messages"][-1]["reasoning_content"] = bad_cot[0]["messages"][-1]["reasoning_content"].replace(
            "0f 05", "0f 06", 1
        )
        with self.assertRaises(AssertionError):
            validate_stage2c_dataset(bad_cot, va, tok, check_token_budget=False, verified_tasks_by_id=by_id)

        # Contamination against Step 1c on task_id, sha, bsig, spec, or prompt must fail.
        t0 = by_id[tr[0]["id"]]
        for key, val in (
            ("task_ids", [tr[0]["id"]]),
            ("shas", [tr[0]["elf_sha256"]]),
            ("bsigs", [tr[0]["behavior_sig"]]),
            ("specs", [t0["spec"]]),
            ("prompts", [tr[0]["messages"][0]["content"]]),
        ):
            with self.assertRaises(AssertionError, msg=f"Failed to reject Step 1c overlap on {key}"):
                validate_stage2c_dataset(
                    tr,
                    va,
                    tok,
                    check_token_budget=False,
                    step1c_forbidden={key: val},
                    verified_tasks_by_id=by_id,
                )

        # Seed leak into Step 1c RL range must fail.
        leak = copy.deepcopy(tr)
        leak[0]["seed_idx"] = SEED_RANGE_STEP1C_RL[0] + 1
        with self.assertRaises(AssertionError):
            validate_stage2c_dataset(leak, va, tok, check_token_budget=False, verified_tasks_by_id=by_id)
