"""Offline unit tests for Stage 2c inline-byte copy fidelity, Step 1c eval aggregation, and checkpoint selection."""

from __future__ import annotations

import base64
import subprocess
import unittest
from unittest.mock import patch

from binary_writing.elf64 import PF_R, PF_X, wrap_code_as_elf64
from binary_writing.eval_stage2c import (
    aggregate_stage2c_metrics,
    compute_inline_copy_fidelity,
    grade_step1c_candidate,
    select_best_checkpoint_report,
    summarize_stage2c_go_nogo,
)
from binary_writing.task_a_compiler import CANONICAL_ENTRY, CANONICAL_VADDR
from binary_writing.task_a_cot import build_task_a_cot_text


def _sample_task_and_cot() -> tuple[bytes, str]:
    code = bytes([0xBF, 0x2A, 0x00, 0x00, 0x00, 0xB8, 0x3C, 0x00, 0x00, 0x00, 0x0F, 0x05])
    elf = wrap_code_as_elf64(code, vaddr=CANONICAL_VADDR, p_flags=PF_R | PF_X)
    task = {
        "task_id": "test_s2c_eval_01",
        "vaddr": CANONICAL_VADDR,
        "entry": CANONICAL_ENTRY,
        "p_flags": PF_R | PF_X,
        "file_size": len(elf),
        "code_size": len(code),
        "rodata_b64": "",
        "data_b64": "",
        "bss_size": 0,
        "elf_b64": base64.b64encode(elf).decode("ascii"),
        "insns": [
            [0x400078, "bf2a000000", "mov edi, 42"],
            [0x40007D, "b83c000000", "mov eax, 60"],
            [0x400082, "0f05", "syscall"],
        ],
    }
    cot = build_task_a_cot_text(
        task,
        {"algorithm_plan": "Exit with 42.", "register_map": "edi=42, eax=60"},
        compact=False,
        inline_bytes=True,
    )
    return elf, cot


def _b64_test(stdin_b: bytes, stdout_b: bytes, rc: int = 0) -> dict:
    return {
        "stdin_b64": base64.b64encode(stdin_b).decode("ascii"),
        "stdout_b64": base64.b64encode(stdout_b).decode("ascii"),
        "exit_code": rc,
    }


class TestStage2cSftEval(unittest.TestCase):
    def test_inline_copy_fidelity_exact_and_one_byte_error(self) -> None:
        elf, cot = _sample_task_and_cot()

        metrics, strict_bytes = compute_inline_copy_fidelity(cot, elf)
        self.assertTrue(metrics["cot_has_inline_hex"])
        self.assertTrue(metrics["strict_cot_parsed"])
        self.assertTrue(metrics["strict_exact_copy"])
        self.assertEqual(metrics["strict_byte_acc"], 1.0)
        self.assertTrue(metrics["lenient_exact_copy"])
        self.assertEqual(strict_bytes, elf)

        # Flip 1 byte in emitted ELF -> strict parse still succeeds, exact copy False, byte_acc = (N-1)/N
        corrupted = bytearray(elf)
        corrupted[-1] ^= 0xFF
        metrics_bad, _ = compute_inline_copy_fidelity(cot, bytes(corrupted))
        self.assertTrue(metrics_bad["strict_cot_parsed"])
        self.assertFalse(metrics_bad["strict_exact_copy"])
        self.assertAlmostEqual(metrics_bad["strict_byte_acc"], (len(elf) - 1) / len(elf), places=5)

        # Corrupt an offset in CoT -> strict parse fails, lenient still recovers exact bytes
        bad_offset_cot = cot.replace("082: syscall", "083: syscall")
        metrics_off, strict_none = compute_inline_copy_fidelity(bad_offset_cot, elf)
        self.assertFalse(metrics_off["strict_cot_parsed"])
        self.assertIsNone(strict_none)
        self.assertTrue(metrics_off["lenient_cot_parsed"])
        self.assertTrue(metrics_off["lenient_exact_copy"])
        self.assertEqual(metrics_off["lenient_byte_acc"], 1.0)

    def test_grade_step1c_candidate_all_and_hidden(self) -> None:
        elf, _ = _sample_task_and_cot()
        pub = [_b64_test(b"", b"", 42)]
        hid = [_b64_test(b"x", b"", 42), _b64_test(b"y", b"", 42)]
        all_tests = pub + hid

        with patch("binary_writing.eval_stage2b.subprocess.run") as mock_run:
            mock_run.side_effect = [
                subprocess.CompletedProcess([], 42, stdout=b"", stderr=b""),
                subprocess.CompletedProcess([], 42, stdout=b"", stderr=b""),
                subprocess.CompletedProcess([], 42, stdout=b"", stderr=b""),
            ]
            res = grade_step1c_candidate(elf, all_tests, hid)
        self.assertTrue(res["pass_all"])
        self.assertTrue(res["hidden_pass_all"])
        self.assertEqual(res["hidden_passed"], 2)
        self.assertAlmostEqual(res["reward"], 1.0)
        self.assertAlmostEqual(res["hidden_reward"], 1.0)

    def test_aggregate_and_checkpoint_selection(self) -> None:
        elf, cot = _sample_task_and_cot()
        cf_ok, _ = compute_inline_copy_fidelity(cot, elf)
        cf_miss, _ = compute_inline_copy_fidelity("", None)

        gens = [
            {
                "id": "p_id",
                "origin": "procedural",
                "family": "f1",
                "ood_family": False,
                "difficulty": "easy",
                "language": "nasm",
                "finish_reason": "stop",
                "truncated": False,
                "completion_tokens": 600,
                "cot_present": True,
                "cot_chars": 800,
                "valid_format": True,
                "fallback_in_reasoning": False,
                "tokens_per_byte": 4.5,
                "copy_fidelity": cf_ok,
            },
            {
                "id": "p_ood",
                "origin": "procedural",
                "family": "f2",
                "ood_family": True,
                "difficulty": "medium",
                "language": "nasm",
                "finish_reason": "stop",
                "truncated": False,
                "completion_tokens": 900,
                "cot_present": True,
                "cot_chars": 1100,
                "valid_format": True,
                "fallback_in_reasoning": False,
                "tokens_per_byte": 5.0,
                "copy_fidelity": cf_ok,
            },
            {
                "id": "p_ood_2",
                "origin": "procedural",
                "family": "c1",
                "ood_family": True,
                "difficulty": "hard",
                "language": "nasm",
                "finish_reason": "length",
                "truncated": True,
                "completion_tokens": 5120,
                "cot_present": True,
                "cot_chars": 4000,
                "valid_format": False,
                "fallback_in_reasoning": False,
                "tokens_per_byte": None,
                "copy_fidelity": cf_miss,
            },
            {
                "id": "p_id_2",
                "origin": "procedural",
                "family": "c2",
                "ood_family": False,
                "difficulty": "medium",
                "language": "nasm",
                "finish_reason": "stop",
                "truncated": False,
                "completion_tokens": 800,
                "cot_present": True,
                "cot_chars": 950,
                "valid_format": True,
                "fallback_in_reasoning": False,
                "tokens_per_byte": 4.0,
                "copy_fidelity": cf_ok,
            },
        ]
        grades = {
            "p_id": {
                "valid_elf64": True,
                "exec_clean": True,
                "passed": 10,
                "total": 10,
                "pass_all": True,
                "reward": 1.0,
                "file_size": 132,
                "error": "",
                "first_failure": "",
                "hidden_exec_clean": True,
                "hidden_passed": 7,
                "hidden_total": 7,
                "hidden_pass_all": True,
                "hidden_reward": 1.0,
            },
            "p_ood": {
                "valid_elf64": True,
                "exec_clean": True,
                "passed": 10,
                "total": 10,
                "pass_all": True,
                "reward": 1.0,
                "file_size": 180,
                "error": "",
                "first_failure": "",
                "hidden_exec_clean": True,
                "hidden_passed": 7,
                "hidden_total": 7,
                "hidden_pass_all": True,
                "hidden_reward": 1.0,
            },
            "p_ood_2": {
                "valid_elf64": False,
                "exec_clean": False,
                "passed": 0,
                "total": 10,
                "pass_all": False,
                "reward": 0.0,
                "file_size": 0,
                "error": "missing",
                "first_failure": "missing",
                "hidden_exec_clean": False,
                "hidden_passed": 0,
                "hidden_total": 7,
                "hidden_pass_all": False,
                "hidden_reward": 0.0,
            },
            "p_id_2": {
                "valid_elf64": True,
                "exec_clean": True,
                "passed": 10,
                "total": 10,
                "pass_all": True,
                "reward": 1.0,
                "file_size": 200,
                "error": "",
                "first_failure": "",
                "hidden_exec_clean": True,
                "hidden_passed": 7,
                "hidden_total": 7,
                "hidden_pass_all": True,
                "hidden_reward": 1.0,
            },
        }
        m = aggregate_stage2c_metrics(gens, grades, grades)
        self.assertEqual(m["overall"]["pass_count"], 3)
        self.assertEqual(m["overall"]["truncation_count"], 1)
        self.assertEqual(m["overall"]["cot_strict_exact_copy_given_both_valid"], 1.0)
        self.assertEqual(m["by_origin_ood"]["procedural_id"]["pass_at_1"], 1.0)
        self.assertEqual(m["by_origin_ood"]["procedural_ood"]["pass_at_1"], 0.5)

        rep1 = summarize_stage2c_go_nogo(
            m, {"accuracy": 0.94}, {"accuracy": 0.92}, checkpoint="/ckpt-1", label="ep1"
        )
        rep2 = summarize_stage2c_go_nogo(
            m, {"accuracy": 0.94}, {"accuracy": 0.85}, checkpoint="/ckpt-2", label="ep2"
        )
        # rep1 passes GSM8K gate while rep2 drops 9% -> select_best_checkpoint_report prefers rep1
        best = select_best_checkpoint_report([rep1, rep2])
        self.assertEqual(best["label"], "ep1")


if __name__ == "__main__":
    unittest.main()
