"""Zero-hallucination forward-pass inline-byte CoT construction and Task A SFT row builder."""

from __future__ import annotations

import base64
import hashlib
import re
import struct
from typing import Any

from binary_writing.byte_tokens import encode_bytes
from binary_writing.elf64 import (
    MINIMAL_ELF64_HEADER_SIZE,
    build_minimal_elf64_header,
    format_p_flags,
    parse_elf64,
)

_BRANCH_TARGET_RE = re.compile(
    r"^(j[a-z]{1,3}|call|loop|loope|loopne|loopz|loopnz)\s+(?:0x)?([0-9a-fA-F]+)$",
    re.IGNORECASE,
)
_RIP_REL_RE = re.compile(r"\[rip\s*([+-])\s*0x([0-9a-fA-F]+)\]", re.IGNORECASE)
_INLINE_BYTE_LINE_RE = re.compile(
    r"^\s*(?:0x)?([0-9a-fA-F]+):.*\|\s+([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*$"
)

_HDR_ROW_OFFSETS: tuple[tuple[int, int], ...] = (
    (0x00, 16),
    (0x10, 16),
    (0x20, 16),
    (0x30, 16),
    (0x40, 16),
    (0x50, 16),
    (0x60, 16),
    (0x70, 8),
)

_USER_PROMPT_TEMPLATES: tuple[str, ...] = (
    (
        "Write a standalone Linux x86-64 static ELF64 executable (vaddr=0x400000, e_entry=0x400078, "
        "using only raw Linux syscalls read=0, write=1, exit=60) for the following task.\n\n"
        "Specification:\n{spec}\n{io_line}\n"
        "Emit the complete compiled ELF64 binary as a byte-token block (<bytes_start>...<bytes_end>)."
    ),
    (
        "Synthesize a minimal x86-64 Linux ELF64 executable from scratch (single PT_LOAD at 0x400000, "
        "120-byte header, entry 0x400078, no libc) that satisfies:\n\n"
        "{spec}\n{io_line}\n"
        "Output the exact ELF64 bytes wrapped in <bytes_start>...<bytes_end>."
    ),
    (
        "Build a freestanding static x86-64 ELF64 binary (load address 0x400000, entry 0x400078, "
        "raw kernel syscalls only) implementing this behavior:\n\n"
        "{spec}\n{io_line}\n"
        "Return the complete executable encoded as <bytes_start>...<bytes_end>."
    ),
    (
        "Target: Linux x86-64 static ELF64 (vaddr=0x400000, e_entry=0x400078, <= 1500 bytes, raw syscalls).\n"
        "Task: {spec}\n{io_line}\n"
        "Produce the complete binary byte sequence inside <bytes_start>...<bytes_end>."
    ),
)


def _le32_hex(val: int) -> str:
    return " ".join(f"{b:02x}" for b in struct.pack("<I", val & 0xFFFFFFFF))


def _le64_hex(val: int) -> str:
    return " ".join(f"{b:02x}" for b in struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF))


def _bytes_to_spaced_hex(data: bytes) -> str:
    return " ".join(f"{b:02x}" for b in data)


def _hex_str_to_spaced(raw_hex: str) -> str:
    cleaned = raw_hex.replace(" ", "").lower()
    if len(cleaned) % 2 != 0:
        raise ValueError(f"Odd-length hex string: {raw_hex!r}")
    return " ".join(cleaned[i : i + 2] for i in range(0, len(cleaned), 2))


def format_task_a_user_prompt(task: dict[str, Any], prompt_idx: int | None = None) -> str:
    """Render a deterministic, varied plain-English Task A user prompt."""
    if prompt_idx is None:
        h = int(hashlib.sha256(str(task.get("task_id", "")).encode("utf-8")).hexdigest()[:8], 16)
        tmpl = _USER_PROMPT_TEMPLATES[h % len(_USER_PROMPT_TEMPLATES)]
    else:
        tmpl = _USER_PROMPT_TEMPLATES[prompt_idx % len(_USER_PROMPT_TEMPLATES)]

    spec = (task.get("spec") or "").strip()
    io_contract = (task.get("io_contract") or "").strip()
    io_line = f"I/O Contract: {io_contract}\n" if io_contract and io_contract.lower() not in spec.lower() else ""
    return tmpl.format(spec=spec, io_line=io_line)


def repair_task_insns(task: dict[str, Any]) -> list[tuple[int, str, str]]:
    """Return exact (addr, raw_hex, asm) tuples, recovering wrapped >7B objdump bytes from elf_b64 if present."""
    raw_insns = task.get("insns") or []
    if not raw_insns:
        return []

    elf_b64 = task.get("elf_b64")
    if not elf_b64:
        return [
            (int(addr), str(raw_hex).replace(" ", "").lower(), str(asm))
            for addr, raw_hex, asm in raw_insns
        ]

    elf_bytes = base64.b64decode(elf_b64)
    vaddr = int(task["vaddr"])
    entry = int(task["entry"])
    code_size = int(task["code_size"])
    text_end = entry + code_size

    repaired: list[tuple[int, str, str]] = []
    n = len(raw_insns)
    for i, (addr_raw, raw_hex_in, asm) in enumerate(raw_insns):
        addr = int(addr_raw)
        next_addr = int(raw_insns[i + 1][0]) if (i + 1) < n else text_end
        start_off = addr - vaddr
        end_off = next_addr - vaddr
        if start_off < 0 or end_off < start_off or end_off > len(elf_bytes):
            raise ValueError(
                f"Instruction range [0x{addr:x}, 0x{next_addr:x}) out of bounds for ELF len={len(elf_bytes)}"
            )
        true_bytes = elf_bytes[start_off:end_off]
        prefix_bytes = bytes.fromhex(str(raw_hex_in).replace(" ", ""))
        if not true_bytes.startswith(prefix_bytes):
            raise ValueError(
                f"Instruction bytes mismatch at 0x{addr:x}: recorded {prefix_bytes.hex()} "
                f"is not a prefix of ELF slice {true_bytes.hex()}"
            )
        repaired.append((addr, true_bytes.hex(), str(asm)))
    return repaired


def annotate_instruction(
    addr: int,
    n_bytes: int,
    asm: str,
    *,
    raw_hex: str | None = None,
    inline_bytes: bool = False,
    base_vaddr: int = 0x400000,
    terse: bool = False,
) -> str:
    """Format one instruction line with deterministic branch displacement, RIP-relative math, and optional inline bytes."""
    next_pc = addr + n_bytes
    notes: list[str] = []

    m_br = _BRANCH_TARGET_RE.match(asm.strip())
    if m_br:
        target = int(m_br.group(2), 16)
        disp = target - next_pc
        if inline_bytes and raw_hex is not None:
            t_off = target - base_vaddr
            n_off = next_pc - base_vaddr
            if n_bytes == 2 or (-128 <= disp <= 127 and n_bytes <= 3):
                notes.append(f"rel8={t_off:x}-{n_off:x}={disp:+d}({disp & 0xff:02x})")
            else:
                notes.append(f"rel32={t_off:x}-{n_off:x}={disp:+d}({_le32_hex(disp)})")
        elif terse:
            notes.append(f"rel={disp:+d}")
        elif n_bytes == 2 or (-128 <= disp <= 127 and n_bytes <= 3):
            notes.append(f"rel8: 0x{target:x} - 0x{next_pc:x} = {disp:+d} (0x{disp & 0xff:02x})")
        else:
            notes.append(f"rel32: 0x{target:x} - 0x{next_pc:x} = {disp:+d} ({_le32_hex(disp)})")

    for sign, hex_off in _RIP_REL_RE.findall(asm):
        off_val = int(hex_off, 16)
        target = next_pc + off_val if sign == "+" else next_pc - off_val
        if inline_bytes and raw_hex is not None:
            notes.append(f"rip{sign}0x{off_val:x}=+{target - base_vaddr:x}")
        else:
            notes.append(f"rip{sign}0x{off_val:x} -> 0x{target:x}")

    if inline_bytes and raw_hex is not None:
        hex_spaced = _hex_str_to_spaced(raw_hex)
        off = addr - base_vaddr
        note_s = f" {'; '.join(notes)}" if notes else ""
        return f"{off:03x}: {asm} ; {n_bytes}B{note_s} | {hex_spaced}"
    suffix = f" ; {'; '.join(notes)}" if notes else ""
    if terse:
        return f"0x{addr:x}: {asm}{suffix}"
    return f"0x{addr:x} ({n_bytes}B): {asm}{suffix}"


def _is_key_insn(asm: str) -> bool:
    low = asm.strip().lower()
    if low == "syscall" or low.startswith("ret"):
        return True
    if _BRANCH_TARGET_RE.match(low) or _RIP_REL_RE.search(low):
        return True
    return False


def _format_hex_section_lines(data: bytes, start_off: int) -> list[str]:
    """Emit contiguous 16-byte-per-line inline spaced-hex rows starting at file offset start_off."""
    out: list[str] = []
    for off in range(0, len(data), 16):
        chunk = data[off : off + 16]
        out.append(f"{start_off + off:03x}: | {_bytes_to_spaced_hex(chunk)}")
    return out


def _format_elf_header_byte_lines(header_bytes: bytes) -> list[str]:
    """Emit exact 120-byte ELF64 header bytes aligned to 16B/8B EHDR/PHDR rows."""
    if len(header_bytes) != MINIMAL_ELF64_HEADER_SIZE:
        raise ValueError(f"Expected {MINIMAL_ELF64_HEADER_SIZE} header bytes, got {len(header_bytes)}")
    out: list[str] = []
    for off, width in _HDR_ROW_OFFSETS:
        chunk = header_bytes[off : off + width]
        out.append(f"{off:03x}: | {_bytes_to_spaced_hex(chunk)}")
    return out


def build_ground_truth_layout(
    task: dict[str, Any],
    *,
    compact: bool = False,
    inline_bytes: bool = True,
) -> str:
    """Build exact deterministic ELF64 header, offset-tracked .text, and section layout.

    When inline_bytes=True and compact=False (default), uses token-efficient 3-hex file
    offsets (base=0x400000) with causal left-to-right ordering:
      .text (mnemonic -> len -> rel8/rel32/RIP math -> exact spaced hex bytes)
      -> .rodata / .data (exact spaced hex bytes) -> .bss
      -> ELF64 Header & Segment Layout (p_filesz/p_memsz computed causally)
      -> ELF64 Header Bytes (120B right above <bytes_start>).
    """
    vaddr = int(task["vaddr"])
    entry = int(task["entry"])
    file_size = int(task["file_size"])
    p_flags = int(task["p_flags"])
    code_size = int(task["code_size"])
    bss_size = int(task.get("bss_size", 0))
    rodata_b = base64.b64decode(task.get("rodata_b64", ""))
    data_b = base64.b64decode(task.get("data_b64", ""))

    payload_size = file_size - MINIMAL_ELF64_HEADER_SIZE
    memsz = file_size + bss_size
    flags_str = format_p_flags(p_flags)
    insns = repair_task_insns(task)

    if inline_bytes and not compact:
        if task.get("elf_b64"):
            elf_bytes = base64.b64decode(task["elf_b64"])
            header_bytes = elf_bytes[:MINIMAL_ELF64_HEADER_SIZE]
        else:
            header_bytes = build_minimal_elf64_header(
                entry=entry,
                filesz=file_size,
                memsz=memsz,
                vaddr=vaddr,
                p_flags=p_flags,
            )

        lines: list[str] = [f".text Forward-Pass Layout (base=0x{vaddr:x}, entry=+0x{entry - vaddr:03x}):"]
        for addr, raw_hex, asm in insns:
            n_bytes = len(raw_hex) // 2
            lines.append(
                annotate_instruction(
                    addr,
                    n_bytes,
                    asm,
                    raw_hex=raw_hex,
                    inline_bytes=True,
                    base_vaddr=vaddr,
                )
            )
        lines.append(f".text_end: +0x{entry - vaddr + code_size:x} ({code_size}B)")

        rodata_vaddr = entry + code_size
        if rodata_b:
            preview = "".join(chr(b) if 32 <= b < 127 else "." for b in rodata_b[:40])
            lines.append(
                f".rodata: 0x{rodata_vaddr:x}..0x{rodata_vaddr + len(rodata_b):x} ({len(rodata_b)}B) preview={preview!r}"
            )
            lines.extend(_format_hex_section_lines(rodata_b, rodata_vaddr - vaddr))

        data_vaddr = rodata_vaddr + len(rodata_b)
        if data_b:
            lines.append(f".data: 0x{data_vaddr:x}..0x{data_vaddr + len(data_b):x} ({len(data_b)}B)")
            lines.extend(_format_hex_section_lines(data_b, data_vaddr - vaddr))

        if bss_size > 0:
            bss_vaddr = data_vaddr + len(data_b)
            lines.append(f".bss: 0x{bss_vaddr:x}..0x{bss_vaddr + bss_size:x} ({bss_size}B zero-init)")

        lines.append(
            f"ELF64 Header & Segment Layout (120B): vaddr=0x{vaddr:x}, e_entry=0x{entry:x}, "
            f"p_flags=0x{p_flags:x} ({flags_str}), "
            f"p_filesz=0x{file_size:x} ({file_size}B = 120B + {payload_size}B; le64: {_le64_hex(file_size)}), "
            f"p_memsz=0x{memsz:x} ({memsz}B; le64: {_le64_hex(memsz)})"
        )
        lines.append(f"ELF64 Header Bytes (0x{vaddr:x}..0x{entry:x}, {MINIMAL_ELF64_HEADER_SIZE}B):")
        lines.extend(_format_elf_header_byte_lines(header_bytes))
        return "\n".join(lines)

    # Legacy hex-less or compact layout mode.
    lines = [
        "ELF64 Header & Segment Layout (120B = 0x78):",
        f"  vaddr=0x{vaddr:x}, e_entry=0x{entry:x} (le64: {_le64_hex(entry)}), e_phoff=0x40, e_phnum=1 (PT_LOAD)",
        f"  p_flags=0x{p_flags:x} ({flags_str}; le32: {_le32_hex(p_flags)}), p_align=0x1000",
        f"  p_filesz=0x{file_size:x} ({file_size}B = 120B + {payload_size}B; le64: {_le64_hex(file_size)})",
        f"  p_memsz=0x{memsz:x} ({memsz}B; le64: {_le64_hex(memsz)})",
        f".text Forward-Pass Layout (0x{entry:x}..0x{entry + code_size:x}, {code_size}B):",
    ]

    if not compact:
        for addr, raw_hex, asm in insns:
            n_bytes = len(raw_hex) // 2
            lines.append("  " + annotate_instruction(addr, n_bytes, asm, inline_bytes=False))
    else:
        run_start: int | None = None
        run_bytes = 0
        run_insns = 0
        run_asms: list[str] = []

        def _flush_run() -> None:
            nonlocal run_start, run_bytes, run_insns, run_asms
            if run_start is not None:
                preview = "; ".join(run_asms[:3]) + ("; ..." if len(run_asms) > 3 else "")
                lines.append(
                    f"  0x{run_start:x}..0x{run_start + run_bytes:x} ({run_bytes}B, {run_insns} insns): {preview}"
                )
                run_start = None
                run_bytes = 0
                run_insns = 0
                run_asms = []

        for addr, raw_hex, asm in insns:
            nb = len(raw_hex) // 2
            if _is_key_insn(asm):
                _flush_run()
                lines.append("  " + annotate_instruction(addr, nb, asm, terse=True))
            else:
                if run_start is None:
                    run_start = addr
                run_bytes += nb
                run_insns += 1
                run_asms.append(asm)
        _flush_run()

    rodata_vaddr = entry + code_size
    if rodata_b:
        preview = "".join(chr(b) if 32 <= b < 127 else "." for b in rodata_b[:40])
        lines.append(
            f".rodata: 0x{rodata_vaddr:x}..0x{rodata_vaddr + len(rodata_b):x} ({len(rodata_b)}B) preview={preview!r}"
        )
    data_vaddr = rodata_vaddr + len(rodata_b)
    if data_b:
        lines.append(f".data: 0x{data_vaddr:x}..0x{data_vaddr + len(data_b):x} ({len(data_b)}B)")
    if bss_size > 0:
        bss_vaddr = data_vaddr + len(data_b)
        lines.append(f".bss: 0x{bss_vaddr:x}..0x{bss_vaddr + bss_size:x} ({bss_size}B zero-init)")

    return "\n".join(lines)


def extract_inline_bytes_from_cot(cot_text: str, *, base_vaddr: int = 0x400000) -> bytes:
    """Parse inline hex byte rows from a CoT layout and reconstruct the exact contiguous binary."""
    in_byte_section = False
    segments: list[tuple[int, bytes]] = []

    for line in cot_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if (
            stripped.startswith(".text Forward-Pass Layout")
            or stripped.startswith(".rodata:")
            or stripped.startswith(".data:")
            or stripped.startswith("ELF64 Header Bytes")
        ):
            in_byte_section = True
            continue
        if (
            stripped.startswith(".text_end:")
            or stripped.startswith(".bss:")
            or stripped.startswith("ELF64 Header & Segment Layout")
            or stripped.startswith("Plan:")
            or stripped.startswith("Registers:")
        ):
            in_byte_section = False
            continue
        if not in_byte_section:
            continue

        m = _INLINE_BYTE_LINE_RE.match(line)
        if not m:
            raise ValueError(f"Unparseable inline-byte line in CoT: {line!r}")
        addr_val = int(m.group(1), 16)
        # Support both relative file offsets (0x000..0xffff) and absolute vaddrs (>= base_vaddr).
        file_off = (addr_val - base_vaddr) if addr_val >= base_vaddr else addr_val
        raw = bytes.fromhex(m.group(2))
        segments.append((file_off, raw))

    if not segments:
        raise ValueError("No inline-byte lines found in CoT")

    segments.sort(key=lambda pair: pair[0])
    out = bytearray()
    expected_off = 0
    for file_off, raw in segments:
        if file_off != expected_off:
            raise ValueError(
                f"Non-contiguous inline-byte offset: expected 0x{expected_off:x}, got 0x{file_off:x}"
            )
        out.extend(raw)
        expected_off += len(raw)
    return bytes(out)


def verify_cot_inline_bytes(
    cot_text: str,
    elf_bytes: bytes,
    *,
    base_vaddr: int = 0x400000,
) -> tuple[bool, str]:
    """Verify inline-byte CoT reconstructs elf_bytes identically and header p_filesz matches."""
    try:
        reconstructed = extract_inline_bytes_from_cot(cot_text, base_vaddr=base_vaddr)
    except ValueError as exc:
        return False, str(exc)

    if reconstructed != elf_bytes:
        min_len = min(len(reconstructed), len(elf_bytes))
        diff_idx = next((i for i in range(min_len) if reconstructed[i] != elf_bytes[i]), min_len)
        return (
            False,
            f"reconstructed ELF differs from target at byte {diff_idx} "
            f"(len_cot={len(reconstructed)}, len_elf={len(elf_bytes)})",
        )

    try:
        parsed = parse_elf64(reconstructed, strict=True)
    except ValueError as exc:
        return False, f"reconstructed ELF failed strict parse_elf64: {exc}"

    p_filesz = parsed["phdrs"][0]["p_filesz"]
    if p_filesz != len(elf_bytes):
        return False, f"header p_filesz={p_filesz} != len(elf_bytes)={len(elf_bytes)}"

    expected_filesz_tag = f"p_filesz=0x{len(elf_bytes):x} ({len(elf_bytes)}B"
    if expected_filesz_tag not in cot_text:
        return False, f"CoT summary missing {expected_filesz_tag!r}"

    return True, "ok"


def build_deterministic_cot_plan(task: dict[str, Any]) -> dict[str, str]:
    """Derive an algorithm plan and register map from a verified task's spec and disassembly."""
    insns = task.get("insns") or []
    spec = " ".join(str(task.get("spec") or "").split())
    ro_len = len(base64.b64decode(task.get("rodata_b64", "")))
    code_size = int(task.get("code_size", 0))

    stack_bytes = 0
    has_rip = False
    has_call = False
    back_jumps = 0
    regs_seen: list[str] = []
    reg_order = ("rbx", "rbp", "r12", "r13", "r14", "r15", "r8", "r9", "r10", "rsi", "rdi", "rdx", "rcx")
    joined_asms = []
    for addr, _, asm in insns:
        a = str(asm).strip()
        joined_asms.append(a.lower())
        m_sub = re.match(r"sub\s+rsp\s*,\s*(0x[0-9a-f]+|\d+)", a, re.IGNORECASE)
        if m_sub and stack_bytes == 0:
            raw_v = m_sub.group(1)
            stack_bytes = int(raw_v, 16) if raw_v.lower().startswith("0x") else int(raw_v, 10)
        if "[rip" in a.lower():
            has_rip = True
        if a.lower().startswith("call "):
            has_call = True
        m_j = re.match(r"j[a-z]{1,3}\s+(?:0x)?([0-9a-f]+)$", a, re.IGNORECASE)
        if m_j and int(m_j.group(1), 16) <= int(addr):
            back_jumps += 1

    blob = "\n".join(joined_asms)
    for r in reg_order:
        if re.search(rf"\b{r}(?:d|w|b)?\b", blob):
            regs_seen.append(r)

    details: list[str] = []
    if stack_bytes > 0:
        details.append(f"allocate a {stack_bytes}B stack frame")
    if back_jumps > 0:
        details.append(f"process stdin via {back_jumps} loop back-edge(s) using read(0)/write(1)")
    else:
        details.append("handle I/O directly with raw Linux syscalls read(0)/write(1)")
    if has_rip and ro_len > 0:
        details.append(f"address {ro_len}B of trailing .rodata via RIP-relative offsets")
    if has_call:
        details.append("factor formatting/helper logic into an internal call")
    details.append(f"terminate cleanly via exit(60) ({code_size}B .text)")

    algo = f"{spec} Implementation: " + ", ".join(details) + "."
    reg_parts = ["rax=syscall_nr/ret"]
    if stack_bytes > 0:
        reg_parts.append(f"[rsp..rsp+{stack_bytes - 1}]=stack_buf")
    preserved = [r for r in regs_seen if r in ("rbx", "rbp", "r12", "r13", "r14", "r15")]
    if preserved:
        reg_parts.append(f"callee-saved state={','.join(preserved)}")
    scratch = [r for r in regs_seen if r in ("rdi", "rsi", "rdx", "rcx", "r8", "r9", "r10")]
    if scratch:
        reg_parts.append(f"syscall/scratch={','.join(scratch)}")
    return {"algorithm_plan": algo, "register_map": "; ".join(reg_parts) + "."}


def build_task_a_cot_text(
    task: dict[str, Any],
    cot_plan: dict[str, str],
    *,
    compact: bool = False,
    inline_bytes: bool = True,
) -> str:
    """Assemble concise plan + register map + deterministic forward-pass ELF64/ASM layout."""
    algo = (cot_plan.get("algorithm_plan") or "").strip()
    reg_map = (cot_plan.get("register_map") or "").strip()
    layout = build_ground_truth_layout(task, compact=compact, inline_bytes=inline_bytes)
    parts = [
        f"Plan: {algo}",
        f"Registers: {reg_map}",
        layout,
    ]
    return "\n\n".join(p for p in parts if p)


def build_task_a_sft_row(
    task: dict[str, Any],
    cot_plan: dict[str, str],
    *,
    prompt_idx: int | None = None,
    compact: bool = False,
    inline_bytes: bool = True,
) -> dict[str, Any]:
    """Assemble one complete Task A SFT training/validation row with native Gemma 4 CoT."""
    elf_bytes = base64.b64decode(task["elf_b64"])
    user_prompt = format_task_a_user_prompt(task, prompt_idx=prompt_idx)
    cot_text = build_task_a_cot_text(task, cot_plan, compact=compact, inline_bytes=inline_bytes)
    if inline_bytes and not compact:
        ok, reason = verify_cot_inline_bytes(cot_text, elf_bytes, base_vaddr=int(task["vaddr"]))
        if not ok:
            raise ValueError(f"Inline-byte CoT mismatch for {task.get('task_id')}: {reason}")
    byte_block = encode_bytes(elf_bytes, wrap=True)

    return {
        "id": task["task_id"],
        "category": "task_a",
        "subcategory": f"{task['origin']}_{task['language']}",
        "origin": task["origin"],
        "family": task["family"],
        "language": task["language"],
        "source_id": task["task_id"],
        "seed_idx": task.get("seed_idx"),
        "elf_sha256": task["elf_sha256"],
        "behavior_sig": task["behavior_sig"],
        "file_size": task["file_size"],
        "token_count": 0,
        "messages": [
            {"role": "user", "content": user_prompt, "reasoning_content": None},
            {"role": "assistant", "content": byte_block, "reasoning_content": cot_text},
        ],
    }
