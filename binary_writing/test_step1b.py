"""Offline unit tests for Step 1b Task A compiler helpers, 28 procedural families, CoT builder, and Stage 2 gates."""

from __future__ import annotations

import base64
import copy
import hashlib
import re
import unittest

from binary_writing.byte_tokens import encode_bytes
from binary_writing.elf64 import PF_R, PF_W, PF_X, wrap_code_as_elf64
from binary_writing.task_a_compiler import (
    CANONICAL_ENTRY,
    CANONICAL_VADDR,
    _inject_c_preamble_and_section,
    check_c_source_safe,
    check_safe_syscalls,
    decode_test_case,
    parse_nasm_code_boundary,
    parse_objdump_disassembly,
)
from binary_writing.task_a_cot import (
    annotate_instruction,
    build_ground_truth_layout,
    build_task_a_cot_text,
    build_task_a_sft_row,
    extract_inline_bytes_from_cot,
    repair_task_insns,
    verify_cot_inline_bytes,
)
from binary_writing.task_a_procedural import (
    PROCEDURAL_FAMILIES,
    SEED_RANGE_STEP1B_TRAIN,
    SEED_RANGE_STEP1B_VAL,
    SEED_RANGE_STEP1C_EVAL,
    generate_procedural_tasks,
)
from binary_writing.validate_stage2 import validate_stage2_dataset


class _MockGemma4ThinkingTokenizer:
    """Mock tokenizer reproducing gemma4-reasoning-effort.jinja thinking-channel rendering."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = ["<bos><|turn>system\n<|think|>\n<turn|>\n"]
        for m in messages:
            role = "model" if m["role"] == "assistant" else m["role"]
            rc = m.get("reasoning_content")
            think_blk = f"<|channel>thought\n{rc}\n<channel|>" if rc else ""
            parts.append(f"<|turn>{role}\n{think_blk}{m['content']}<turn|>\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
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


def _make_valid_stage2_fixture(n_task_tr: int = 17, n_rep_tr: int = 3, n_task_va: int = 17, n_rep_va: int = 3):
    def _mk_task(split: str, idx: int, seed_base: int) -> dict:
        # Distinct machine code per item so elf_sha256 and behavior_sig are distinct.
        exit_c = (idx + seed_base) % 120 + 1
        code = bytes([0xBF, exit_c, 0x00, 0x00, 0x00, 0xB8, 0x3C, 0x00, 0x00, 0x00, 0x0F, 0x05])
        elf = wrap_code_as_elf64(code, vaddr=CANONICAL_VADDR, p_flags=PF_R | PF_X)
        sha = hashlib.sha256(elf).hexdigest()
        return {
            "task_id": f"proc_{split}_{seed_base + idx:06d}",
            "split": split,
            "origin": "procedural",
            "family": "test_fam",
            "seed_idx": seed_base + idx,
            "language": "nasm",
            "spec": f"Exit cleanly with status {exit_c} for {split} item {idx}.",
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
            "behavior_sig": f"sig_{split}_{seed_base}_{idx}",
            "insns": [
                [0x400078, "bf" + f"{exit_c:02x}" + "000000", f"mov edi, {exit_c}"],
                [0x40007D, "b83c000000", "mov eax, 60"],
                [0x400082, "0f05", "syscall"],
            ],
        }

    def _mk_replay(split: str, idx: int) -> dict:
        return {
            "id": f"rep_{split}_{idx}",
            "category": "general_replay",
            "subcategory": "gsm8k",
            "origin": "replay",
            "family": "gsm8k",
            "language": "text",
            "source_id": f"rep_src_{split}_{idx}",
            "seed_idx": None,
            "elf_sha256": None,
            "behavior_sig": None,
            "file_size": None,
            "token_count": 0,
            "messages": [
                {"role": "user", "content": f"Compute 10 + {idx} for {split}?", "reasoning_content": None},
                {"role": "assistant", "content": f"#### {10 + idx}", "reasoning_content": None},
            ],
        }

    plan = {"algorithm_plan": "Load exit code into edi and invoke sys_exit(60).", "register_map": "edi=code, eax=60"}
    tr_rows = [build_task_a_sft_row(_mk_task("train", i, 100), plan, prompt_idx=i) for i in range(n_task_tr)]
    tr_rows += [_mk_replay("train", i) for i in range(n_rep_tr)]
    va_rows = [build_task_a_sft_row(_mk_task("val", i, 80100), plan, prompt_idx=i) for i in range(n_task_va)]
    va_rows += [_mk_replay("val", i) for i in range(n_rep_va)]
    return tr_rows, va_rows


class TestStep1b(unittest.TestCase):
    def test_28_procedural_families_structure_and_disjoint_seeds(self) -> None:
        self.assertEqual(len(PROCEDURAL_FAMILIES), 28)
        val_tasks = generate_procedural_tasks("val", 56, smoke=False)
        used_params = {(t["family"], t["params_key"].split(":", 1)[1]) for t in val_tasks}
        train_tasks = generate_procedural_tasks("train", 84, smoke=False, forbidden_param_keys=used_params)

        self.assertEqual({t["family"] for t in train_tasks}, {f for f, _ in PROCEDURAL_FAMILIES})
        for t in val_tasks:
            self.assertTrue(SEED_RANGE_STEP1B_VAL[0] <= t["seed_idx"] < SEED_RANGE_STEP1B_VAL[1])
            self.assertEqual(len(t["tests"]), 12)
            self.assertIn("BITS 64", t["source"])
            self.assertIn("ORG 0x400078", t["source"])
            decoded = [decode_test_case(x) for x in t["tests"]]
            self.assertGreaterEqual(len({(o, rc) for _, o, rc in decoded}), 2)

        for t in train_tasks:
            self.assertTrue(SEED_RANGE_STEP1B_TRAIN[0] <= t["seed_idx"] < SEED_RANGE_STEP1B_TRAIN[1])
            self.assertFalse(SEED_RANGE_STEP1C_EVAL[0] <= t["seed_idx"] < SEED_RANGE_STEP1C_EVAL[1])

    def test_compiler_helpers_c_injection_nasm_boundary_and_syscalls(self) -> None:
        raw_c = "void _start(void) { u8 b[8]; i64 n = sys_read(0, b, 8); sys_write(1, b, (u64)n); sys_exit(0); }"
        injected = _inject_c_preamble_and_section(raw_c)
        self.assertIn('.section(".text._start")', injected.replace("section(", ".section("))
        self.assertIn('__attribute__((section(".text._start"))) void _start(', injected)
        self.assertIn("static inline i64 sys_read(", injected)

        lst = """\
     1                                  BITS 64
     2                                  ORG 0x400078
     3                                  _start:
     4 00000000 B801000000                  mov eax, 1
     5 00000005 488D35[04000000]            lea rsi, [rel msg]
     6 0000000C 0F05                        syscall
     7                                  __rodata_start:
     8 0000000E 48656C6C6F0A                msg: db "Hello", 10
"""
        self.assertEqual(parse_nasm_code_boundary(lst, 20), 0x0E)

        ok, msg = check_safe_syscalls(
            b"\x7fELF",
            [(0x400078, b"\x6a\x3c", "push 0x3c"), (0x40007A, b"\x58", "pop rax"), (0x40007B, b"\x0f\x05", "syscall")],
        )
        self.assertTrue(ok, msg)

        bad_ok, _ = check_safe_syscalls(
            b"\x7fELF",
            [(0x400078, b"\xb8\x3b\x00\x00\x00", "mov eax, 59"), (0x40007D, b"\x0f\x05", "syscall")],
        )
        self.assertFalse(bad_ok)

        bad_path_ok, _ = check_safe_syscalls(
            b"\x7fELF/bin/sh",
            [(0x400078, b"\xb8\x3c\x00\x00\x00", "mov eax, 60"), (0x40007D, b"\x0f\x05", "syscall")],
        )
        self.assertFalse(bad_path_ok)

        # Trusted C wrappers allow gcc -Os register-hoisted syscall loads, while still blocking /bin/sh.
        c_ok, c_msg = check_c_source_safe(raw_c)
        self.assertTrue(c_ok, c_msg)
        for bad_c in (
            "#include <stdio.h>\nvoid _start(void) {}",
            'void _start(void) { __asm__ volatile("syscall"); }',
            'void _start(void) { asm("nop"); }',
        ):
            self.assertFalse(check_c_source_safe(bad_c)[0])

        hoisted_ok, hoisted_msg = check_safe_syscalls(
            b"\x7fELF",
            [(0x400078, b"\x89\xe8", "mov eax, ebp"), (0x40007A, b"\x0f\x05", "syscall")],
            source=injected,
            trusted_c_wrappers=True,
        )
        self.assertTrue(hoisted_ok, hoisted_msg)
        self.assertFalse(
            check_safe_syscalls(
                b"\x7fELF/bin/sh",
                [(0x400078, b"\x89\xe8", "mov eax, ebp"), (0x40007A, b"\x0f\x05", "syscall")],
                source=injected,
                trusted_c_wrappers=True,
            )[0]
        )

    def test_cot_branch_and_rip_math(self) -> None:
        line_rel8 = annotate_instruction(0x400090, 2, "je 0x4000a2")
        self.assertIn("rel8: 0x4000a2 - 0x400092 = +16 (0x10)", line_rel8)

        line_back = annotate_instruction(0x4000A0, 2, "jnz 0x40008e")
        self.assertIn("rel8: 0x40008e - 0x4000a2 = -20 (0xec)", line_back)

        line_rip = annotate_instruction(0x400080, 7, "lea rsi, [rip+0x2a]")
        self.assertIn("rip+0x2a -> 0x4000b1", line_rip)

        task = {
            "task_id": "t_0",
            "vaddr": CANONICAL_VADDR,
            "entry": CANONICAL_ENTRY,
            "file_size": 140,
            "p_flags": PF_R | PF_W | PF_X,
            "code_size": 16,
            "rodata_b64": base64.b64encode(b"OK\n").decode("ascii"),
            "data_b64": "",
            "bss_size": 32,
            "insns": [
                [0x400078, "31ff", "xor edi, edi"],
                [0x40007A, "488d3507000000", "lea rsi, [rip+0x7]"],
                [0x400081, "b83c000000", "mov eax, 60"],
                [0x400086, "0f05", "syscall"],
            ],
        }
        full_layout = build_ground_truth_layout(task, compact=False)
        self.assertIn("p_filesz=0x8c (140B = 120B + 20B; le64: 8c 00 00 00 00 00 00 00)", full_layout)
        self.assertIn("p_memsz=0xac (172B;", full_layout)
        self.assertIn(".rodata: 0x400088..0x40008b (3B)", full_layout)
        self.assertIn(".bss: 0x40008b..0x4000ab (32B zero-init)", full_layout)

        compact_layout = build_ground_truth_layout(task, compact=True)
        self.assertIn("rip+0x7 -> 0x400088", compact_layout)

    def test_inline_byte_cot_exact_elf_reconstruction_and_continuation_fix(self) -> None:
        # 1. objdump continuation-line parser merges >7B x86-64 instructions cleanly.
        wrapped_dis = (
            "  400078:\t48 81 ec 00 02 00 00 \tsub    rsp,0x200\n"
            "  40007f:\t48 89 e3             \tmov    rbx,rsp\n"
            "  400082:\t4c 8d bc 24 00 01 00 \tlea    r15,[rsp+0x100]\n"
            "  400089:\t00 \n"
            "  40008a:\t0f 05                \tsyscall\n"
        )
        parsed_insns = parse_objdump_disassembly(wrapped_dis)
        self.assertEqual(len(parsed_insns), 4)
        self.assertEqual(parsed_insns[2][0], 0x400082)
        self.assertEqual(parsed_insns[2][1], bytes.fromhex("4c8dbc2400010000"))

        # 2. Full binary with .text (including >7B truncated legacy insn + rel8 + rel32 + RIP) + .rodata + .data + .bss.
        code_parts = [
            (0x400078, bytes.fromhex("4c8dbc2400010000"), "lea r15, [rsp+0x100]"),  # 8B
            (0x400080, bytes.fromhex("488d3515000000"), "lea rsi, [rip+0x15]"),  # 7B -> 0x40009c
            (0x400087, bytes.fromhex("75ef"), "jne 0x400078"),  # 2B -> rel8 -17 (0xef)
            (0x400089, bytes.fromhex("e807000000"), "call 0x400095"),  # 5B -> rel32 +7
            (0x40008E, bytes.fromhex("b83c000000"), "mov eax, 60"),  # 5B
            (0x400093, bytes.fromhex("0f05"), "syscall"),  # 2B
            (0x400095, bytes.fromhex("31ff"), "xor edi, edi"),  # 2B
            (0x400097, bytes.fromhex("c3"), "ret"),  # 1B -> end 0x400098
        ]
        code_bytes = b"".join(raw for _, raw, _ in code_parts)
        rodata_bytes = b"Hello, inline!\n"
        data_bytes = b"\x01\x02\x03\x04\x05\x06\x07\x08"
        payload = code_bytes + rodata_bytes + data_bytes
        elf_bytes = wrap_code_as_elf64(payload, vaddr=CANONICAL_VADDR, p_flags=PF_R | PF_W | PF_X, extra_bss=64)

        # Deliberately truncate the first 8B instruction to 7B to verify repair_task_insns recovers it from elf_b64.
        legacy_insns = [
            [addr, (raw[:7] if i == 0 else raw).hex(), asm]
            for i, (addr, raw, asm) in enumerate(code_parts)
        ]
        task = {
            "task_id": "inline_test_0",
            "origin": "procedural",
            "family": "test_inline",
            "language": "nasm",
            "seed_idx": 1_000_001,
            "spec": "Inline-byte roundtrip test.",
            "io_contract": "empty -> exit 0",
            "vaddr": CANONICAL_VADDR,
            "entry": CANONICAL_ENTRY,
            "p_flags": PF_R | PF_W | PF_X,
            "file_size": len(elf_bytes),
            "code_size": len(code_bytes),
            "rodata_b64": base64.b64encode(rodata_bytes).decode("ascii"),
            "data_b64": base64.b64encode(data_bytes).decode("ascii"),
            "bss_size": 64,
            "elf_b64": base64.b64encode(elf_bytes).decode("ascii"),
            "elf_sha256": hashlib.sha256(elf_bytes).hexdigest(),
            "behavior_sig": "sig_inline_0",
            "insns": legacy_insns,
        }

        repaired = repair_task_insns(task)
        self.assertEqual(repaired[0][1], "4c8dbc2400010000")

        plan = {"algorithm_plan": "Test inline byte layout.", "register_map": "rsi=msg, r15=buf"}
        cot = build_task_a_cot_text(task, plan, compact=False, inline_bytes=True)
        self.assertIn("078: lea r15, [rsp+0x100] ; 8B | 4c 8d bc 24 00 01 00 00", cot)
        self.assertIn("080: lea rsi, [rip+0x15] ; 7B rip+0x15=+9c | 48 8d 35 15 00 00 00", cot)
        self.assertIn("087: jne 0x400078 ; 2B rel8=78-89=-17(ef) | 75 ef", cot)
        self.assertIn("089: call 0x400095 ; 5B rel32=95-8e=+7(07 00 00 00) | e8 07 00 00 00", cot)
        self.assertIn("ELF64 Header Bytes (0x400000..0x400078, 120B):", cot)
        self.assertIn("098: | 48 65 6c 6c 6f 2c 20 69 6e 6c 69 6e 65 21 0a", cot)
        self.assertIn("0a7: | 01 02 03 04 05 06 07 08", cot)

        reconstructed = extract_inline_bytes_from_cot(cot)
        self.assertEqual(reconstructed, elf_bytes)
        ok, msg = verify_cot_inline_bytes(cot, elf_bytes)
        self.assertTrue(ok, msg)

        row = build_task_a_sft_row(task, plan, prompt_idx=0, compact=False, inline_bytes=True)
        ok_row, msg_row = verify_cot_inline_bytes(row["messages"][-1]["reasoning_content"], elf_bytes)
        self.assertTrue(ok_row, msg_row)

        # Flipping a single byte in the CoT must fail verification.
        bad_cot = cot.replace("75 ef", "75 ee", 1)
        bad_ok, _ = verify_cot_inline_bytes(bad_cot, elf_bytes)
        self.assertFalse(bad_ok)

    def test_decode_test_case_hex_and_text(self) -> None:
        hex_case = {"encoding": "hex", "stdin": "00ff", "stdout": "55aa", "exit_code": 0}
        self.assertEqual(decode_test_case(hex_case), (b"\x00\xff", b"\x55\xaa", 0))
        text_case = {"encoding": "text", "stdin": "ab", "stdout": "cd", "exit_code": 3}
        self.assertEqual(decode_test_case(text_case), (b"ab", b"cd", 3))

    def test_validate_stage2_gates_and_failures(self) -> None:
        tok = _MockGemma4ThinkingTokenizer()
        tr, va = _make_valid_stage2_fixture()
        manifest = validate_stage2_dataset(
            tr,
            va,
            tok,
            target_train=20,
            target_val=20,
            max_tokens=3968,
            check_token_budget=False,
            generated_with=["test-harness"],
        )
        self.assertTrue(manifest["gates_passed"])
        self.assertEqual(manifest["prompt_overlap"], 0)
        self.assertEqual(manifest["elf_sha256_overlap"], 0)

        # Missing reasoning_content on task_a fails.
        bad_rc = copy.deepcopy(tr)
        bad_rc[0]["messages"][-1]["reasoning_content"] = ""
        with self.assertRaises(AssertionError):
            validate_stage2_dataset(bad_rc, va, tok, target_train=20, target_val=20, check_token_budget=False)

        # Non-canonical entry fails.
        bad_elf_tr = copy.deepcopy(tr)
        bad_elf = wrap_code_as_elf64(b"\xb8\x3c\x00\x00\x00\x0f\x05", vaddr=0x500000)
        bad_elf_tr[0]["messages"][-1]["content"] = encode_bytes(bad_elf, wrap=True)
        bad_elf_tr[0]["elf_sha256"] = hashlib.sha256(bad_elf).hexdigest()
        with self.assertRaises(AssertionError):
            validate_stage2_dataset(bad_elf_tr, va, tok, target_train=20, target_val=20, check_token_budget=False)

        # Stage 1 val overlap fails.
        s1_prompt = tr[0]["messages"][0]["content"]
        with self.assertRaises(AssertionError):
            validate_stage2_dataset(
                tr, va, tok, target_train=20, target_val=20, check_token_budget=False, stage1_val_prompts={s1_prompt}
            )

        # Leaked Step 1c seed fails.
        leak_tr = copy.deepcopy(tr)
        leak_tr[0]["seed_idx"] = SEED_RANGE_STEP1C_EVAL[0] + 5
        with self.assertRaises(AssertionError):
            validate_stage2_dataset(leak_tr, va, tok, target_train=20, target_val=20, check_token_budget=False)

        # Train/val binary hash overlap fails.
        dup_tr = copy.deepcopy(tr)
        dup_tr[0]["messages"][-1]["content"] = va[0]["messages"][-1]["content"]
        dup_tr[0]["elf_sha256"] = va[0]["elf_sha256"]
        with self.assertRaises(AssertionError):
            validate_stage2_dataset(dup_tr, va, tok, target_train=20, target_val=20, check_token_budget=False)
