"""Unit tests for ELF64 parser/builder, hex helpers, and Stage 1 validation gates."""

from __future__ import annotations

import copy
import unittest

from binary_writing.byte_tokens import BYTES_END, BYTES_START, encode_bytes
from binary_writing.elf64 import (
    MINIMAL_ELF64_HEADER_SIZE,
    PF_R,
    PF_W,
    PF_X,
    build_minimal_elf64_header,
    format_elf64_summary,
    parse_elf64,
    wrap_code_as_elf64,
)
from binary_writing.task_a_compiler import parse_objdump_disassembly
from binary_writing.validate_stage1 import validate_stage1_dataset


class _MockByteTokenizer:
    """Minimal mock tokenizer supporting Gemma-4 turn markers and +258 byte tokens."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = []
        for m in messages:
            role = "model" if m["role"] == "assistant" else m["role"]
            parts.append(f"<|turn>{role}\n{m['content']}<turn|>\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Count <bytes_start>, <bytes_end>, and <b:xx> as single tokens; split other chars by chunks.
        import re

        toks: list[int] = []
        pos = 0
        pat = re.compile(r"<bytes_start>|<bytes_end>|<b:[0-9a-f]{2}>")
        for m in pat.finditer(text):
            if m.start() > pos:
                chunk = text[pos : m.start()]
                toks.extend([1] * max(1, len(chunk) // 4))
            toks.append(2)
            pos = m.end()
        if pos < len(text):
            chunk = text[pos:]
            toks.extend([1] * max(1, len(chunk) // 4))
        return toks


def _make_valid_fixture(n_train: int = 20, n_val: int = 4):
    """Create a synthetic fixture with exact 25/30/25/20 category balance and >=1 coverage of 0..255."""
    all_256 = bytes(range(256))
    cats = (
        ["hex_byte"] * 5
        + ["asm_byte"] * 6
        + ["elf64"] * 5
        + ["general_replay"] * 4
    )
    assert len(cats) == 20

    def _make_rows(split: str, count: int, offset: int):
        rows = []
        for i in range(count):
            cat = cats[i % len(cats)] if count == 20 else ["hex_byte", "asm_byte", "elf64", "general_replay"][i % 4]
            payload = bytes(((i + offset + j) % 256) for j in range(32))
            if i == 0 and split == "train":
                # Ensure all 256 bytes appear in both prompt and completion.
                u = f"Roundtrip {split} {i} {encode_bytes(all_256)}"
                a = f"Done {split} {i} {encode_bytes(all_256)}"
            elif cat in ("hex_byte", "asm_byte", "elf64"):
                u = f"Task {split} {cat} {i} {encode_bytes(payload)}"
                a = f"Out {split} {cat} {i} {encode_bytes(payload[::-1])}"
            else:
                u = f"Question {split} {i}"
                a = f"Answer {split} {i}"
            rows.append(
                {
                    "id": f"{split}_{i}",
                    "category": cat,
                    "subcategory": cat,
                    "source_id": f"src_{split}_{i}",
                    "token_count": 0,
                    "messages": [
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": a},
                    ],
                }
            )
        return rows

    return _make_rows("train", n_train, 0), _make_rows("val", n_val, 100)


class TestElf64AndStage1(unittest.TestCase):
    def test_build_wrap_parse_and_summary(self) -> None:
        # mov edi, 42; mov eax, 60; syscall
        code = bytes.fromhex("bf2a000000b83c0000000f05")
        elf = wrap_code_as_elf64(code, vaddr=0x400000, p_flags=PF_R | PF_X, extra_bss=64)
        self.assertEqual(len(elf), MINIMAL_ELF64_HEADER_SIZE + len(code))
        parsed = parse_elf64(elf, strict=True)
        self.assertTrue(parsed["valid_executable"])
        self.assertEqual(parsed["ehdr"]["e_entry"], 0x400078)
        self.assertEqual(parsed["phdrs"][0]["p_filesz"], len(elf))
        self.assertEqual(parsed["phdrs"][0]["p_memsz"], len(elf) + 64)
        summary = format_elf64_summary(parsed)
        self.assertIn("EM_X86_64", summary)
        self.assertIn("0x400078", summary)
        self.assertIn("R_X", summary)

    def test_parse_elf64_rejects_invalid_binaries(self) -> None:
        code = b"\xb8\x3c\x00\x00\x00\x0f\x05"
        elf = bytearray(wrap_code_as_elf64(code))

        # Bad magic
        bad_magic = bytearray(elf)
        bad_magic[0:4] = b"NOPE"
        with self.assertRaises(ValueError):
            parse_elf64(bytes(bad_magic))

        # 32-bit class
        bad_class = bytearray(elf)
        bad_class[4] = 1
        with self.assertRaises(ValueError):
            parse_elf64(bytes(bad_class))

        # Wrong e_machine
        bad_mach = bytearray(elf)
        bad_mach[18:20] = (40).to_bytes(2, "little")
        with self.assertRaises(ValueError):
            parse_elf64(bytes(bad_mach))

        # Non-executable PT_LOAD
        non_exec_hdr = build_minimal_elf64_header(
            entry=0x400078,
            filesz=120 + len(code),
            p_flags=PF_R | PF_W,
        )
        with self.assertRaises(ValueError):
            parse_elf64(non_exec_hdr + code)

        # Out-of-bounds entry
        oob = bytearray(elf)
        oob[24:32] = (0x900000).to_bytes(8, "little")
        with self.assertRaises(ValueError):
            parse_elf64(bytes(oob))

    def test_parse_objdump_disassembly(self) -> None:
        sample_objdump = """
        400078:       bf 2a 00 00 00          mov    edi,0x2a
        40007d:       b8 3c 00 00 00          mov    eax,0x3c
        400082:       0f 05                   syscall
        """
        insns = parse_objdump_disassembly(sample_objdump)
        self.assertEqual(len(insns), 3)
        self.assertEqual(insns[0], (0x400078, b"\xbf\x2a\x00\x00\x00", "mov edi,0x2a"))
        self.assertEqual(insns[2], (0x400082, b"\x0f\x05", "syscall"))

    def test_validate_stage1_gates(self) -> None:
        tok = _MockByteTokenizer()
        train, val = _make_valid_fixture(n_train=20, n_val=20)
        manifest = validate_stage1_dataset(
            train,
            val,
            tok,
            min_byte_count=1,
            target_train=20,
            target_val=20,
            max_tokens=3968,
            check_token_budget=False,
        )
        self.assertTrue(manifest["gates_passed"])
        self.assertEqual(manifest["prompt_overlap"], 0)
        self.assertEqual(manifest["source_id_overlap"], 0)
        self.assertEqual(manifest["payload_overlap"], 0)
        self.assertGreaterEqual(manifest["min_prompt_byte_count"], 1)
        self.assertGreaterEqual(manifest["min_completion_byte_count"], 1)

        # Gate 1: Fail byte coverage threshold
        with self.assertRaises(AssertionError):
            validate_stage1_dataset(
                copy.deepcopy(train),
                copy.deepcopy(val),
                tok,
                min_byte_count=5,
                target_train=20,
                target_val=20,
                check_token_budget=False,
            )

        # Gate 2: Fail train/val prompt overlap
        bad_tr = copy.deepcopy(train)
        bad_va = copy.deepcopy(val)
        bad_tr[19]["messages"][0]["content"] = bad_va[3]["messages"][0]["content"]
        with self.assertRaises(AssertionError):
            validate_stage1_dataset(
                bad_tr,
                bad_va,
                tok,
                min_byte_count=1,
                target_train=20,
                target_val=20,
                check_token_budget=False,
            )

        # Gate 3: Fail source_id overlap
        bad_tr2 = copy.deepcopy(train)
        bad_va2 = copy.deepcopy(val)
        bad_tr2[19]["source_id"] = bad_va2[0]["source_id"]
        with self.assertRaises(AssertionError):
            validate_stage1_dataset(
                bad_tr2,
                bad_va2,
                tok,
                min_byte_count=1,
                target_train=20,
                target_val=20,
                check_token_budget=False,
            )

        # Gate 4: Fail byte payload (>=16B) overlap
        bad_tr3 = copy.deepcopy(train)
        bad_va3 = copy.deepcopy(val)
        shared_payload = encode_bytes(b"A" * 24)
        bad_tr3[1]["messages"][0]["content"] = f"Check {shared_payload}"
        bad_va3[0]["messages"][0]["content"] = f"Other {shared_payload}"
        with self.assertRaises(AssertionError):
            validate_stage1_dataset(
                bad_tr3,
                bad_va3,
                tok,
                min_byte_count=1,
                target_train=20,
                target_val=20,
                check_token_budget=False,
            )

        # Gate 5: Fail malformed <bytes_start>...<bytes_end> block
        bad_tr4 = copy.deepcopy(train)
        bad_tr4[1]["messages"][1]["content"] = f"{BYTES_START}<b:7f>bad_tok{BYTES_END}"
        with self.assertRaises(AssertionError):
            validate_stage1_dataset(
                bad_tr4,
                copy.deepcopy(val),
                tok,
                min_byte_count=1,
                target_train=20,
                target_val=20,
                check_token_budget=False,
            )


if __name__ == "__main__":
    unittest.main()
