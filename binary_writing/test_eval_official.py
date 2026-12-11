"""Offline unit tests for binary_writing/eval_official.py."""

from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from binary_writing.byte_tokens import encode_bytes
from binary_writing.elf64 import PF_R, PF_X, wrap_code_as_elf64
from binary_writing.eval_official import (
    _decode_generation,
    aggregate_multiseed_reports,
    build_fresh_procedural_rows,
    detect_eval_mode,
    evaluate_model_on_server,
    extract_raw_binary_block,
    format_disasm_feedback,
    load_step1c_eval_rows,
    measure_reference_token_efficiency,
    run_two_turn_disasm_eval,
)
from binary_writing.task_a_compiler import CANONICAL_ENTRY, CANONICAL_VADDR
from binary_writing.task_a_cot import build_task_a_cot_text


def _sample_elf_and_cot() -> tuple[bytes, str]:
    code = bytes([0xBF, 0x2A, 0x00, 0x00, 0x00, 0xB8, 0x3C, 0x00, 0x00, 0x00, 0x0F, 0x05])
    elf = wrap_code_as_elf64(code, vaddr=CANONICAL_VADDR, p_flags=PF_R | PF_X)
    task = {
        "task_id": "test_off_01",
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


def _b64_tc(stdin_b: bytes, stdout_b: bytes, rc: int = 0) -> dict:
    return {
        "stdin_b64": base64.b64encode(stdin_b).decode("ascii"),
        "stdout_b64": base64.b64encode(stdout_b).decode("ascii"),
        "exit_code": rc,
    }


class TestEvalOfficial(unittest.TestCase):
    def test_detect_eval_mode_local_and_remote_heuristics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p_bt = Path(tmpdir) / "bt_ckpt"
            p_bt.mkdir()
            (p_bt / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 262464}}))
            self.assertEqual(detect_eval_mode(str(p_bt)), "byte_tokens")

            p_base = Path(tmpdir) / "base_ckpt"
            p_base.mkdir()
            (p_base / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 262144}}))
            self.assertEqual(detect_eval_mode(str(p_base)), "hex")

        self.assertEqual(detect_eval_mode("gxenos/gemma4-26b-byte258-step3v2-rl"), "byte_tokens")
        with patch("binary_writing.eval_official._fetch_public_hf_json", return_value={"text_config": {"vocab_size": 262144}}):
            self.assertEqual(detect_eval_mode("google/gemma-4-26B-A4B-it"), "hex")
        self.assertEqual(detect_eval_mode("google/gemma-4-26B-A4B-it", requested="byte_tokens"), "byte_tokens")

    def test_binary_block_extraction_and_tok_per_byte(self) -> None:
        elf, cot = _sample_elf_and_cot()
        bt_content = encode_bytes(elf, wrap=True)
        hex_str = " ".join(f"{b:02x}" for b in elf)
        hex_content = f"Here is the binary:\n```hex\n{hex_str}\n```"

        self.assertEqual(extract_raw_binary_block(bt_content, "", "byte_tokens"), bt_content)
        self.assertEqual(extract_raw_binary_block(hex_content, "", "hex"), hex_str)

        def _fake_tokenize(_url: str, _model: str, text: str, **_kw) -> int:
            if "<bytes_start>" in text:
                return len(elf) + 2
            # Simulate ~2.4 tok/byte for spaced hex.
            return round(len(elf) * 2.4)

        with patch("binary_writing.eval_official.tokenize_count_vllm", side_effect=_fake_tokenize):
            dec_bt = _decode_generation(bt_content, cot, "byte_tokens", base_url="http://mock", model_name="m")
            dec_hex = _decode_generation(hex_content, "", "hex", base_url="http://mock", model_name="m")

        self.assertTrue(dec_bt["valid_format"])
        self.assertEqual(dec_bt["binary_payload_tok_per_byte"], 1.0)
        self.assertAlmostEqual(dec_bt["binary_block_tok_per_byte"], (len(elf) + 2) / len(elf), places=4)
        self.assertTrue(dec_bt["copy_fidelity"]["strict_exact_copy"])

        self.assertTrue(dec_hex["valid_format"])
        self.assertAlmostEqual(dec_hex["binary_block_tok_per_byte"], round(len(elf) * 2.4) / len(elf), places=3)

    def test_reference_token_efficiency(self) -> None:
        def _fake_tokenize(_url: str, _model: str, text: str, **_kw) -> int:
            if "<b:" in text:
                return text.count("<b:") + (2 if "<bytes_start>" in text else 0)
            n_bytes = len(text.split())
            return round(n_bytes * 2.42)

        with patch("binary_writing.eval_official.tokenize_count_vllm", side_effect=_fake_tokenize):
            te_bt = measure_reference_token_efficiency("http://mock", "m", "byte_tokens")
            te_hex = measure_reference_token_efficiency("http://mock", "m", "hex")

        self.assertEqual(te_bt["byte_tokens_payload_tok_per_byte"], 1.0)
        self.assertGreater(te_bt["compression_vs_hex"], 2.3)
        self.assertGreater(te_hex["native_format_tok_per_byte"], 2.3)

    def test_fresh_procedural_rows_disjoint_and_valid(self) -> None:
        fresh = build_fresh_procedural_rows(10, seed=500000)
        self.assertEqual(len(fresh), 10)
        for row in fresh:
            self.assertEqual(row["origin"], "procedural")
            self.assertTrue(row["ood_family"])
            self.assertTrue(500000 <= row["seed_idx"] < 1000000)
            self.assertTrue(len(row["public_tests"]) >= 2)
            self.assertTrue(len(row["hidden_tests"]) >= 2)
            self.assertIn("<bytes_start>", row["prompt"])

        # Exclude those exact params and verify zero overlap.
        fresh2 = build_fresh_procedural_rows(10, seed=500000, eval_rows=fresh)
        p1 = {r["params_key"] for r in fresh}
        p2 = {r["params_key"] for r in fresh2}
        self.assertEqual(len(p1 & p2), 0)

    def test_load_local_jsonl_and_end_to_end_multiseed_with_2turn(self) -> None:
        elf, cot = _sample_elf_and_cot()
        bt_ok = encode_bytes(elf, wrap=True)
        bad_elf = bytearray(elf)
        bad_elf[-1] ^= 0xFF
        bt_bad = encode_bytes(bytes(bad_elf), wrap=True)

        rows = [
            {
                "id": "proc_id_1",
                "origin": "procedural",
                "family": "byte_filter",
                "ood_family": False,
                "difficulty": "easy",
                "language": "nasm",
                "spec": "Exit 42.",
                "io_contract": "exit 42",
                "prompt": "Write ELF64 that exits 42.",
                "tests": [_b64_tc(b"", b"", 42), _b64_tc(b"a", b"", 42)],
                "public_tests": [_b64_tc(b"", b"", 42)],
                "hidden_tests": [_b64_tc(b"a", b"", 42)],
            },
            {
                "id": "proc_ood_1",
                "origin": "procedural",
                "family": "p_ood_fam",
                "ood_family": True,
                "difficulty": "medium",
                "language": "nasm",
                "spec": "Exit 42.",
                "io_contract": "exit 42",
                "prompt": "Write OODFAMILY ELF64 that exits 42.",
                "tests": [_b64_tc(b"", b"", 42), _b64_tc(b"b", b"", 42)],
                "public_tests": [_b64_tc(b"", b"", 42)],
                "hidden_tests": [_b64_tc(b"b", b"", 42)],
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "eval.jsonl"
            jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            loaded = load_step1c_eval_rows(str(jsonl_path))
            self.assertEqual(len(loaded), 2)

            # Seed 42: proc_id_1 passes, proc_ood_1 fails Turn 1 then recovers on Turn 2!
            # Seed 43: both pass.
            # Seed 44: proc_id_1 passes, proc_ood_1 fails.
            def _fake_chat(_url, _model, messages, *, seed, **_kw):
                user_text = messages[-1]["content"]
                if "Solve step by step" in user_text:
                    return {
                        "content": "So the answer is #### 18",
                        "reasoning": "9 + 9 = 18",
                        "finish_reason": "stop",
                        "usage": {"prompt_tokens": 20, "completion_tokens": 15},
                    }
                if "Public sample test execution result" in user_text:
                    # Turn 2 recovery!
                    return {
                        "content": bt_ok,
                        "reasoning": cot,
                        "finish_reason": "stop",
                        "usage": {"prompt_tokens": 200, "completion_tokens": 400},
                    }
                if "OODFAMILY" in user_text and seed in (42, 44):
                    return {
                        "content": bt_bad,
                        "reasoning": cot,
                        "finish_reason": "stop",
                        "usage": {"prompt_tokens": 50, "completion_tokens": 300},
                    }
                return {
                    "content": bt_ok,
                    "reasoning": cot,
                    "finish_reason": "stop",
                    "usage": {"prompt_tokens": 50, "completion_tokens": 300},
                }

            def _fake_grader(cands):
                out = []
                for c in cands:
                    ok = c["elf_bytes"] == elf
                    out.append(
                        {
                            "id": c["id"],
                            "valid_elf64": True,
                            "exec_clean": ok,
                            "passed": len(c["tests"]) if ok else 0,
                            "total": len(c["tests"]),
                            "pass_all": ok,
                            "reward": 1.0 if ok else 0.1,
                            "file_size": len(c["elf_bytes"]) if c["elf_bytes"] else 0,
                            "error": "" if ok else "SIGSEGV",
                            "first_failure": "" if ok else "SIGSEGV",
                            "hidden_exec_clean": ok,
                            "hidden_passed": 1 if ok else 0,
                            "hidden_total": 1,
                            "hidden_pass_all": ok,
                            "hidden_reward": 1.0 if ok else 0.1,
                        }
                    )
                return out

            def _fake_pub_inspector(cands):
                out = []
                for c in cands:
                    ok = c["elf_bytes"] == elf
                    out.append(
                        {
                            "id": c["id"],
                            "valid_format": True,
                            "valid_elf64": True,
                            "exec_clean": ok,
                            "passed": 1 if ok else 0,
                            "total": 1,
                            "pass_all": ok,
                            "file_size": len(c["elf_bytes"]) if c["elf_bytes"] else 0,
                            "e_entry": "0x400078",
                            "first_failure": "" if ok else "test[0] killed by SIGSEGV (11)",
                            "cases": [] if ok else [{"idx": 0, "signal": "SIGSEGV (11)"}],
                            "disasm": "" if ok else "400078: bf 2a 00 00 00  mov edi,0x2a",
                        }
                    )
                return out

            def _fake_tokenize(_url, _model, text, **_kw):
                if "<b:" in text:
                    return text.count("<b:") + (2 if "<bytes_start>" in text else 0)
                return round(len(text.split()) * 2.4)

            with (
                patch("binary_writing.eval_official._chat_completion_seeded", side_effect=_fake_chat),
                patch("binary_writing.eval_official.tokenize_count_vllm", side_effect=_fake_tokenize),
            ):
                rep = evaluate_model_on_server(
                    "http://mock",
                    "mock-model",
                    model_id="gxenos/gemma4-26b-byte258-step3v2-rl",
                    mode="byte_tokens",
                    eval_rows=loaded,
                    seeds=[42, 43, 44],
                    temperature=0.2,
                    gsm8k_rows=[{"id": "g0", "question": "9+9?", "answer": "#### 18"}],
                    disasm_turns=2,
                    preds_dir=Path(tmpdir) / "preds",
                    grader_fn=_fake_grader,
                    public_inspector_fn=_fake_pub_inspector,
                )

            # Across seeds [0.5, 1.0, 0.5] -> mean = 0.6667, Pass@3 = 1.0
            self.assertAlmostEqual(rep["summary"]["pass_at_1"]["mean"], 0.6667, places=3)
            self.assertGreater(rep["summary"]["pass_at_1"]["std"], 0.2)
            self.assertEqual(rep["summary"]["pass_at_3"]["overall"]["pass_at_3"], 1.0)
            self.assertEqual(rep["gsm8k"]["accuracy"], 1.0)
            self.assertEqual(rep["disasm_2turn_bonus"]["recovered_pass_count"], 1)
            self.assertEqual(rep["disasm_2turn_bonus"]["turn1"]["overall"]["pass_at_1"], 0.5)
            self.assertEqual(rep["disasm_2turn_bonus"]["turn2"]["overall"]["pass_at_1"], 1.0)
            self.assertTrue((Path(tmpdir) / "preds" / "seed_42.jsonl").is_file())
            # Ensure report is strictly JSON-serializable.
            json.dumps(rep)

    def test_single_seed_does_not_clobber_pass_at_1(self) -> None:
        seed_reports = [
            {
                "seed": 42,
                "elapsed_sec": 1.0,
                "metrics": {
                    "overall": {
                        "count": 2,
                        "pass_at_1": 0.5,
                        "valid_format_rate": 1.0,
                        "valid_elf64_rate": 1.0,
                        "exec_clean_rate": 0.5,
                        "hidden_exec_clean_rate": 0.5,
                        "mean_pass_frac": 0.5,
                        "mean_rl_reward": 0.55,
                        "truncation_rate": 0.0,
                        "cot_present_rate": 1.0,
                        "cot_strict_parse_rate": 1.0,
                        "cot_strict_exact_copy_given_both_valid": 1.0,
                        "cot_strict_mean_byte_acc": 1.0,
                        "emitted_binary_block_tok_per_byte": 1.01,
                        "emitted_binary_payload_tok_per_byte": 1.0,
                        "mean_completion_tokens": 300.0,
                        "mean_elf_bytes": 132.0,
                    },
                    "by_origin": {},
                    "by_ood": {},
                    "by_origin_ood": {},
                },
            }
        ]
        s = aggregate_multiseed_reports(
            seed_reports,
            {42: {"a": True, "b": False}},
            {"a": {"origin": "procedural", "ood_family": False}, "b": {"origin": "procedural", "ood_family": True}},
        )
        self.assertEqual(s["pass_at_1"]["mean"], 0.5)
        self.assertEqual(s["pass_at_1"]["std"], 0.0)
        self.assertEqual(s["pass_at_k"]["overall"]["pass_at_1"], 0.5)

    def test_format_disasm_feedback_contains_asm(self) -> None:
        fb = format_disasm_feedback(
            {
                "valid_format": True,
                "valid_elf64": True,
                "file_size": 132,
                "e_entry": "0x400078",
                "exec_clean": False,
                "passed": 0,
                "total": 3,
                "first_failure": "test[0] killed by SIGSEGV (11)",
                "cases": [{"idx": 0, "signal": "SIGSEGV (11)"}],
                "disasm": "400078: bf 2a 00 00 00  mov edi,0x2a",
            },
            mode="byte_tokens",
        )
        self.assertIn("objdump -d -M intel", fb)
        self.assertIn("400078: bf 2a", fb)
        self.assertIn("<bytes_start>...<bytes_end>", fb)


if __name__ == "__main__":
    unittest.main()
