"""Unit tests for Step 2a exit-gate scoring and boundary conditions."""

from __future__ import annotations

import unittest

from binary_writing.byte_tokens import encode_bytes
from binary_writing.elf64 import build_minimal_elf64_header
from binary_writing.eval_stage2a import (
    extract_gsm8k_answer,
    format_gemma4_sft_prompt,
    score_asm_to_bytes_short,
    score_bytes_to_asm,
    score_bytes_to_hex,
    score_elf_header_build,
    score_elf_header_parse,
    score_gsm8k,
    score_hex_to_bytes,
    summarize_exit_gates,
)


class TestStage2aEval(unittest.TestCase):
    def test_hex_byte_scoring(self) -> None:
        raw = b"\x7fELF\x02\x01\x01\x00"
        gold_toks = encode_bytes(raw)
        ok_h2b = score_hex_to_bytes(gold_toks, gold_toks)
        self.assertTrue(ok_h2b["exact"])
        self.assertEqual(ok_h2b["byte_acc"], 1.0)
        self.assertTrue(score_hex_to_bytes(f"Here:\n{gold_toks}", gold_toks)["exact"])
        self.assertFalse(score_hex_to_bytes("<b:7f><b:45>", gold_toks)["valid_format"])
        half_h2b = score_hex_to_bytes(encode_bytes(b"\x7fELF"), gold_toks)
        self.assertFalse(half_h2b["exact"])
        self.assertEqual(half_h2b["byte_acc"], 0.5)

        gold_hex = "7f 45 4c 46 02 01 01 00"
        ok_b2h = score_bytes_to_hex("7f 45 4c 46 02 01 01 00", gold_hex)
        self.assertTrue(ok_b2h["exact"])
        self.assertEqual(ok_b2h["byte_acc"], 1.0)
        self.assertTrue(score_bytes_to_hex("```\n7F454C4602010100\n```", gold_hex)["exact"])
        self.assertFalse(score_bytes_to_hex("7f 45 4c 46", gold_hex)["exact"])
        self.assertFalse(score_bytes_to_hex("not hex!", gold_hex)["valid_format"])

    def test_format_gemma4_sft_prompt(self) -> None:
        rendered = format_gemma4_sft_prompt([{"role": "user", "content": "hello"}])
        self.assertEqual(rendered, "<bos><|turn>user\nhello<turn|>\n<|turn>model\n")
        self.assertNotIn("<|channel>thought", rendered)

    def test_asm_and_elf_scoring(self) -> None:
        gold = encode_bytes(b"\x48\x89\xf8\xc3")
        res_ok = score_asm_to_bytes_short(gold, gold)
        self.assertTrue(res_ok["exact"])
        self.assertEqual(res_ok["byte_acc"], 1.0)

        res_half = score_asm_to_bytes_short(encode_bytes(b"\x48\x89\x00\x00"), gold)
        self.assertFalse(res_half["exact"])
        self.assertEqual(res_half["byte_acc"], 0.5)

        gold_asm = "0x400078: mov rax, rdi\n0x40007b: ret"
        pred_asm = "```asm\n0x400078:  MOV  rax, rdi\n0x40007b: ret\n```"
        self.assertTrue(score_bytes_to_asm(pred_asm, gold_asm)["exact"])

        hdr = build_minimal_elf64_header(entry=0x400078, filesz=200)
        hdr_toks = encode_bytes(hdr)
        h_res = score_elf_header_build(hdr_toks, hdr_toks)
        self.assertTrue(h_res["exact"])
        self.assertTrue(h_res["valid_magic_120b"])

        parse_gold = "ELF64 Header:\n  e_entry: 0x400078\n  [0] PT_LOAD flags=R_X (0x5) vaddr=0x400000 filesz=0xc8 (200)"
        self.assertTrue(score_elf_header_parse(parse_gold, parse_gold)["exact"])
        self.assertTrue(score_elf_header_parse(parse_gold, parse_gold)["key_fields_match"])

    def test_gsm8k_extraction_and_scoring(self) -> None:
        self.assertEqual(extract_gsm8k_answer("Step 1... #### 1,234"), "1234")
        self.assertEqual(extract_gsm8k_answer("Total cost is $42.00."), "42")
        self.assertEqual(extract_gsm8k_answer("Final answer: -17"), "-17")
        self.assertTrue(score_gsm8k("Therefore the answer is $1,234.0.", "Reasoning\n#### 1234"))
        self.assertFalse(score_gsm8k("#### 99", "#### 100"))

    def test_exit_gate_thresholds(self) -> None:
        val_ok = {
            "hex_byte_combined": {"exact_rate": 0.988},
            "asm_to_bytes_short": {"exact_rate": 0.81},
        }
        init_ok = {"accuracy": 0.78}
        sft_ok = {"accuracy": 0.76}
        rep_ok = summarize_exit_gates(val_ok, init_ok, sft_ok)
        self.assertTrue(rep_ok["all_gates_passed"])

        # Boundary fail: hex_byte == 0.98 (strictly > 0.98 required)
        val_bad_hex = {
            "hex_byte_combined": {"exact_rate": 0.98},
            "asm_to_bytes_short": {"exact_rate": 0.81},
        }
        self.assertFalse(summarize_exit_gates(val_bad_hex, init_ok, sft_ok)["all_gates_passed"])

        # Boundary fail: gsm8k drop 0.03 > 0.02
        sft_bad_gsm = {"accuracy": 0.75}
        rep_bad_gsm = summarize_exit_gates(val_ok, init_ok, sft_bad_gsm)
        self.assertFalse(rep_bad_gsm["all_gates_passed"])
        self.assertFalse(rep_bad_gsm["gates"]["gsm8k_drop_le_2pct"]["passed"])


if __name__ == "__main__":
    unittest.main()
