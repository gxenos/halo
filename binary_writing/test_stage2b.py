"""Unit tests for Step 2b hex/byte decoding, ELF64 grading, and exit-gate checks."""

from __future__ import annotations

import base64
import subprocess
import unittest
from unittest.mock import patch

from binary_writing.byte_tokens import encode_bytes
from binary_writing.elf64 import build_minimal_elf64_header
from binary_writing.eval_stage2b import (
    aggregate_task_a_metrics,
    extract_byte_token_elf,
    extract_hex_elf_bytes,
    format_base_hex_prompt,
    grade_elf_candidate,
    summarize_stage2b_exit_gates,
)


def _make_sample_elf(code: bytes = b"\xb8\x3c\x00\x00\x00\x31\xff\x0f\x05") -> bytes:
    hdr = build_minimal_elf64_header(entry=0x400078, filesz=120 + len(code))
    return hdr + code


def _b64_test(stdin_b: bytes, stdout_b: bytes, rc: int = 0) -> dict:
    return {
        "stdin_b64": base64.b64encode(stdin_b).decode("ascii"),
        "stdout_b64": base64.b64encode(stdout_b).decode("ascii"),
        "exit_code": rc,
    }


class TestStage2bEval(unittest.TestCase):
    def test_format_base_hex_prompt(self) -> None:
        p = format_base_hex_prompt("Exit with 42.", "stdin ignored, exit 42")
        self.assertIn("0x400000", p)
        self.assertIn("```hex", p)
        self.assertIn("I/O Contract:", p)

    def test_extract_hex_elf_bytes(self) -> None:
        sample = _make_sample_elf()
        hex_spaced = " ".join(f"{b:02x}" for b in sample)
        self.assertEqual(extract_hex_elf_bytes(f"Here is the binary:\n```hex\n{hex_spaced}\n```"), sample)

        hex_0x = ", ".join(f"0x{b:02x}" for b in sample)
        self.assertEqual(extract_hex_elf_bytes(f"Output:\n{hex_0x}\nDone."), sample)

        # xxd style
        lines = []
        for off in range(0, len(sample), 16):
            chunk = sample[off : off + 16]
            pairs = " ".join(chunk[i : i + 2].hex() for i in range(0, len(chunk), 2))
            lines.append(f"{off:08x}: {pairs:<40}  .ELF")
        self.assertEqual(extract_hex_elf_bytes("\n".join(lines)), sample)

        self.assertIsNone(extract_hex_elf_bytes(""))
        self.assertIsNone(extract_hex_elf_bytes("not valid hex at all"))
        self.assertIsNone(extract_hex_elf_bytes("7f454c4"))  # odd nibble length

    def test_extract_byte_token_elf(self) -> None:
        sample = _make_sample_elf()
        toks = encode_bytes(sample, wrap=True)
        res = extract_byte_token_elf(toks, "Plan: exit 0")
        self.assertTrue(res["valid_format"])
        self.assertEqual(res["elf_bytes"], sample)
        self.assertFalse(res["fallback_in_reasoning"])

        # Missing delimiters in content, valid block only in reasoning -> strict invalid_format + diagnostic flag
        res_fb = extract_byte_token_elf("no bytes here", toks)
        self.assertFalse(res_fb["valid_format"])
        self.assertIsNone(res_fb["elf_bytes"])
        self.assertTrue(res_fb["fallback_in_reasoning"])

    def test_grade_elf_candidate_invalid_and_oversize(self) -> None:
        tests = [_b64_test(b"", b"", 0), _b64_test(b"a", b"a", 0)]
        r_none = grade_elf_candidate(None, tests)
        self.assertFalse(r_none["valid_elf64"])
        self.assertEqual(r_none["reward"], 0.0)

        r_bad = grade_elf_candidate(b"NOT_AN_ELF" * 20, tests)
        self.assertFalse(r_bad["valid_elf64"])
        self.assertEqual(r_bad["reward"], 0.0)

        r_big = grade_elf_candidate(_make_sample_elf(b"\x90" * 1450), tests)
        self.assertFalse(r_big["valid_elf64"])
        self.assertEqual(r_big["reward"], 0.0)

    def test_grade_elf_candidate_rewards_with_mocked_exec(self) -> None:
        sample = _make_sample_elf()
        tests = [
            _b64_test(b"", b"ok\n", 0),
            _b64_test(b"hi", b"hi\n", 0),
        ]

        # 2/2 pass -> 0.10 + 0.10 + 0.70 + 0.10 = 1.0
        with patch("binary_writing.eval_stage2b.subprocess.run") as mock_run:
            mock_run.side_effect = [
                subprocess.CompletedProcess([], 0, stdout=b"ok\n", stderr=b""),
                subprocess.CompletedProcess([], 0, stdout=b"hi\n", stderr=b""),
            ]
            r_full = grade_elf_candidate(sample, tests)
        self.assertTrue(r_full["valid_elf64"])
        self.assertTrue(r_full["exec_clean"])
        self.assertTrue(r_full["pass_all"])
        self.assertEqual(r_full["passed"], 2)
        self.assertAlmostEqual(r_full["reward"], 1.0)

        # 1/2 pass -> runs all tests, no compactness bonus: 0.10 + 0.10 + 0.35 = 0.55
        with patch("binary_writing.eval_stage2b.subprocess.run") as mock_run:
            mock_run.side_effect = [
                subprocess.CompletedProcess([], 1, stdout=b"wrong", stderr=b""),
                subprocess.CompletedProcess([], 0, stdout=b"hi\n", stderr=b""),
            ]
            r_half = grade_elf_candidate(sample, tests)
        self.assertTrue(r_half["valid_elf64"])
        self.assertTrue(r_half["exec_clean"])
        self.assertFalse(r_half["pass_all"])
        self.assertEqual(r_half["passed"], 1)
        self.assertAlmostEqual(r_half["reward"], 0.55)

        # Signal kill -> exec_clean False, no exec bonus
        with patch("binary_writing.eval_stage2b.subprocess.run") as mock_run:
            mock_run.side_effect = [
                subprocess.CompletedProcess([], -11, stdout=b"", stderr=b""),
                subprocess.CompletedProcess([], 0, stdout=b"hi\n", stderr=b""),
            ]
            r_sig = grade_elf_candidate(sample, tests)
        self.assertTrue(r_sig["valid_elf64"])
        self.assertFalse(r_sig["exec_clean"])
        self.assertFalse(r_sig["pass_all"])
        self.assertAlmostEqual(r_sig["reward"], 0.45)

    def test_aggregate_and_exit_gates(self) -> None:
        base_gen = [
            {
                "id": "t1",
                "origin": "procedural",
                "family": "echo",
                "language": "nasm",
                "finish_reason": "stop",
                "completion_tokens": 500,
                "cot_present": False,
                "cot_chars": 0,
                "valid_format": False,
                "fallback_in_reasoning": False,
                "tokens_per_byte": None,
            }
        ]
        base_grade = {
            "t1": {
                "valid_elf64": False,
                "exec_clean": False,
                "passed": 0,
                "total": 10,
                "pass_all": False,
                "reward": 0.0,
                "file_size": 0,
                "error": "invalid",
                "first_failure": "invalid",
            }
        }
        sft_gen = [
            {
                "id": "t1",
                "origin": "procedural",
                "family": "echo",
                "language": "nasm",
                "finish_reason": "stop",
                "completion_tokens": 600,
                "cot_present": True,
                "cot_chars": 900,
                "valid_format": True,
                "fallback_in_reasoning": False,
                "tokens_per_byte": 3.0,
            }
        ]
        sft_grade = {
            "t1": {
                "valid_elf64": True,
                "exec_clean": True,
                "passed": 10,
                "total": 10,
                "pass_all": True,
                "reward": 1.0,
                "file_size": 200,
                "error": "",
                "first_failure": "",
            }
        }
        base_m = aggregate_task_a_metrics(base_gen, base_grade)
        sft_m = aggregate_task_a_metrics(sft_gen, sft_grade)
        rep = summarize_stage2b_exit_gates(base_m, sft_m, {"accuracy": 0.97}, {"accuracy": 0.95})
        self.assertTrue(rep["all_gates_passed"])

        # Boundary fail: GSM8K drop 0.04 > 0.03
        rep_bad_gsm = summarize_stage2b_exit_gates(base_m, sft_m, {"accuracy": 0.97}, {"accuracy": 0.93})
        self.assertFalse(rep_bad_gsm["all_gates_passed"])
        self.assertFalse(rep_bad_gsm["gates"]["gsm8k_drop_le_3pct"]["passed"])

        # Boundary fail: valid_elf64 0.79 < 0.80
        sft_m_low_elf = {
            "overall": {
                "pass_at_1": 0.25,
                "valid_elf64_rate": 0.79,
                "cot_present_rate": 0.95,
            }
        }
        self.assertFalse(
            summarize_stage2b_exit_gates(base_m, sft_m_low_elf, {"accuracy": 0.97}, {"accuracy": 0.97})[
                "all_gates_passed"
            ]
        )


if __name__ == "__main__":
    unittest.main()
