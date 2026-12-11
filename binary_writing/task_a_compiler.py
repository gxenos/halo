"""Canonical ELF64 compilation, static syscall checks, Linux x86-64 test runner, and disassembly."""

from __future__ import annotations

import base64
import hashlib
import re
import resource
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from binary_writing.elf64 import (
    MINIMAL_ELF64_HEADER_SIZE,
    PF_R,
    PF_W,
    PF_X,
    format_elf64_summary,
    parse_elf64,
    wrap_code_as_elf64,
)

CANONICAL_VADDR = 0x400000
CANONICAL_ENTRY = CANONICAL_VADDR + MINIMAL_ELF64_HEADER_SIZE  # 0x400078
MAX_TASK_A_ELF_BYTES = 1500
MAX_BSS_BYTES = 65536

# Allowed Linux x86-64 syscall numbers: read(0), write(1), exit(60), exit_group(231).
ALLOWED_SYSCALLS = frozenset({0, 1, 60, 231})
FORBIDDEN_SYSCALLS = frozenset({2, 41, 42, 56, 57, 58, 59, 62, 87, 90, 101, 257, 322})

MINIMAL_TASK_A_LINKER_SCRIPT = """\
ENTRY(_start)
SECTIONS
{
  . = 0x400078;
  __text_start = .;
  .text : { KEEP(*(.text._start)) *(.text*) }
  __text_end = .;
  .rodata : { *(.rodata*) }
  __rodata_end = .;
  .data : { *(.data*) }
  __data_end = .;
  __bss_start = .;
  .bss : { *(.bss*) *(COMMON) }
  __bss_end = .;
  /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) *(.gnu*) *(.plt*) *(.got*) *(.interp) }
}
"""

_C_FREESTANDING_PREAMBLE = """\
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long u64;
typedef int i32;
typedef long i64;

static inline i64 sys_read(int fd, void *buf, u64 count) {
    i64 ret;
    __asm__ volatile("syscall" : "=a"(ret) : "a"(0), "D"(fd), "S"(buf), "d"(count) : "rcx", "r11", "memory");
    return ret;
}

static inline i64 sys_write(int fd, const void *buf, u64 count) {
    i64 ret;
    __asm__ volatile("syscall" : "=a"(ret) : "a"(1), "D"(fd), "S"(buf), "d"(count) : "rcx", "r11", "memory");
    return ret;
}

__attribute__((noreturn))
static inline void sys_exit(int code) {
    __asm__ volatile("syscall" :: "a"(60), "D"(code) : "rcx", "r11", "memory");
    __builtin_unreachable();
}

__attribute__((noreturn))
static inline void sys_exit_group(int code) {
    __asm__ volatile("syscall" :: "a"(231), "D"(code) : "rcx", "r11", "memory");
    __builtin_unreachable();
}
"""

_LST_OFFSET_LINE_RE = re.compile(r"^\s*\d+\s+([0-9a-fA-F]+)\s+(.*)$")
_LST_NOOFFSET_LINE_RE = re.compile(r"^\s*\d+\s{2,}(.+)$")
_RODATA_LABEL_RE = re.compile(r"^(?:__rodata_start|_rodata|rodata_start)\s*:")
_DATA_DIRECTIVE_RE = re.compile(
    r"^\s*(?:[A-Za-z_.$][\w.$]*:\s*)?(?:d[bwdqt]|res[bwdqt]|times\s+\d+\s+d[bwdqt])\b",
    re.IGNORECASE,
)
_OBJDUMP_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2}\s+)+)\s*(.*)$")
_HEX_COL_RE = re.compile(r"^[0-9a-fA-F\[\]()<>-]+$")
_MOV_IMM_RAX_RE = re.compile(r"^(?:mov|movabs)\s+(?:e|r)ax\s*,\s*(0x[0-9a-fA-F]+|\d+)$", re.IGNORECASE)
_MOV_AL_IMM_RE = re.compile(r"^mov\s+al\s*,\s*(0x[0-9a-fA-F]+|\d+)$", re.IGNORECASE)
_PUSH_IMM_RE = re.compile(r"^push\s+(0x[0-9a-fA-F]+|\d+)$", re.IGNORECASE)
_POP_RAX_RE = re.compile(r"^pop\s+(?:r|e)ax$", re.IGNORECASE)
_XOR_ZERO_RAX_RE = re.compile(r"^(?:xor|sub)\s+(?:e|r)ax\s*,\s*(?:e|r)ax$", re.IGNORECASE)
_START_DECL_RE = re.compile(r"(void\s+_start\s*\()")
_NASM_REL_WRITE_RE = re.compile(
    r"(?:mov|add|sub|xor|or|and|inc|dec|xchg)\s+(?:byte|word|dword|qword)?\s*\[rel\s+[^\]]+\]\s*,|\b(?:inc|dec)\s+(?:byte|word|dword|qword)?\s*\[rel\s+",
    re.IGNORECASE,
)


def parse_objdump_disassembly(stdout: str) -> list[tuple[int, bytes, str]]:
    """Parse `objdump -d/-D -M intel` output into (addr, raw_bytes, instruction)."""
    insns: list[tuple[int, bytes, str]] = []
    for line in stdout.splitlines():
        m = _OBJDUMP_LINE_RE.match(line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        raw = bytes.fromhex(m.group(2).strip())
        asm = " ".join(m.group(3).split())
        if not asm:
            # objdump wraps >7-byte x86-64 instructions onto continuation lines with no mnemonic.
            if insns and addr == insns[-1][0] + len(insns[-1][1]):
                prev_addr, prev_raw, prev_asm = insns[-1]
                insns[-1] = (prev_addr, prev_raw + raw, prev_asm)
            continue
        if asm.startswith("(bad)") or asm == "...":
            continue
        # Drop objdump's `# 400090 <...>` annotations and `<symbol+off>` targets.
        if " # " in asm:
            asm = asm.split(" # ", 1)[0].strip()
        if " <" in asm and asm.endswith(">"):
            asm = re.sub(r"\s+<[^>]+>$", "", asm)
        insns.append((addr, raw, asm))
    return insns


def _inject_c_preamble_and_section(source: str) -> str:
    """Ensure freestanding syscall helpers and .text._start placement on C source."""
    out = source
    has_read_def = bool(re.search(r"\b(?:i64|long|int|ssize_t)\s+sys_read\s*\(", out))
    has_write_def = bool(re.search(r"\b(?:i64|long|int|ssize_t)\s+sys_write\s*\(", out))
    has_exit_def = bool(re.search(r"\bvoid\s+sys_exit\s*\(", out))
    has_exit_group_def = bool(re.search(r"\bvoid\s+sys_exit_group\s*\(", out))

    preamble_parts: list[str] = []
    if "typedef unsigned char u8;" not in out and "typedef uint8_t u8;" not in out and not (
        has_read_def and has_write_def and has_exit_def
    ):
        preamble_parts.append(
            "typedef unsigned char u8;\ntypedef unsigned short u16;\n"
            "typedef unsigned int u32;\ntypedef unsigned long u64;\n"
            "typedef int i32;\ntypedef long i64;"
        )
    if not has_read_def:
        preamble_parts.append(
            'static inline i64 sys_read(int fd, void *buf, u64 count) {\n'
            '    i64 ret;\n'
            '    __asm__ volatile("syscall" : "=a"(ret) : "a"(0), "D"(fd), "S"(buf), "d"(count) : "rcx", "r11", "memory");\n'
            '    return ret;\n}'
        )
    if not has_write_def:
        preamble_parts.append(
            'static inline i64 sys_write(int fd, const void *buf, u64 count) {\n'
            '    i64 ret;\n'
            '    __asm__ volatile("syscall" : "=a"(ret) : "a"(1), "D"(fd), "S"(buf), "d"(count) : "rcx", "r11", "memory");\n'
            '    return ret;\n}'
        )
    if not has_exit_def:
        preamble_parts.append(
            '__attribute__((noreturn))\nstatic inline void sys_exit(int code) {\n'
            '    __asm__ volatile("syscall" :: "a"(60), "D"(code) : "rcx", "r11", "memory");\n'
            '    __builtin_unreachable();\n}'
        )
    if not has_exit_group_def:
        preamble_parts.append(
            '__attribute__((noreturn))\nstatic inline void sys_exit_group(int code) {\n'
            '    __asm__ volatile("syscall" :: "a"(231), "D"(code) : "rcx", "r11", "memory");\n'
            '    __builtin_unreachable();\n}'
        )
    if preamble_parts:
        out = "\n".join(preamble_parts) + "\n\n" + out

    if ".text._start" not in out:
        out = _START_DECL_RE.sub(r'__attribute__((section(".text._start"))) \1', out, count=1)
    return out


def parse_nasm_code_boundary(listing_text: str, total_size: int) -> int:
    """Determine exact executable code_size before trailing .rodata bytes from a NASM listing."""
    last_code_end = 0
    first_trailing_data: int | None = None
    saw_rodata_label = False

    for line in listing_text.splitlines():
        m = _LST_OFFSET_LINE_RE.match(line)
        if not m:
            m_no = _LST_NOOFFSET_LINE_RE.match(line)
            if m_no and _RODATA_LABEL_RE.match(m_no.group(1).strip()):
                saw_rodata_label = True
            continue

        offset = int(m.group(1), 16)
        if saw_rodata_label:
            return min(offset, total_size)

        rest = m.group(2).strip()
        if not rest:
            continue
        parts = rest.split(None, 1)
        if _HEX_COL_RE.match(parts[0]):
            if len(parts) == 1:
                # Hex-byte continuation line (e.g. long `db` wrapping across lines).
                continue
            src_part = parts[1].strip()
        else:
            src_part = rest

        if _RODATA_LABEL_RE.match(src_part):
            return min(offset, total_size)

        code_only = src_part.split(";", 1)[0].strip()
        if not code_only or code_only.lower().startswith(("bits ", "org ", "section ", "global ", "equ ", "%")):
            continue

        if _DATA_DIRECTIVE_RE.match(code_only):
            if first_trailing_data is None:
                first_trailing_data = offset
        elif not code_only.endswith(":"):
            first_trailing_data = None
            last_code_end = max(last_code_end, offset)

    if first_trailing_data is not None and first_trailing_data >= last_code_end:
        return min(first_trailing_data, total_size)
    return total_size


def _parse_int_literal(token: str) -> int | None:
    tok = token.strip().lower()
    try:
        return int(tok, 16) if tok.startswith("0x") else int(tok, 10)
    except ValueError:
        return None


def _resolve_rax_before_syscall(insns: list[tuple[int, bytes, str]], syscall_idx: int) -> int | None:
    """Resolve constant rax/eax syscall number immediately preceding a syscall instruction."""
    saw_pop_rax = False
    al_val: int | None = None
    for back in range(syscall_idx - 1, max(-1, syscall_idx - 12), -1):
        asm_prev = insns[back][2].strip()
        low = asm_prev.lower()

        if saw_pop_rax:
            m_push = _PUSH_IMM_RE.match(asm_prev)
            if m_push:
                return _parse_int_literal(m_push.group(1))
            if low.startswith(("push ", "pop ", "ret", "jmp", "call", "syscall")):
                return None
            continue

        if _XOR_ZERO_RAX_RE.match(asm_prev):
            return al_val if al_val is not None else 0
        m_mov = _MOV_IMM_RAX_RE.match(asm_prev)
        if m_mov:
            return _parse_int_literal(m_mov.group(1))
        m_al = _MOV_AL_IMM_RE.match(asm_prev)
        if m_al and al_val is None:
            al_val = _parse_int_literal(m_al.group(1))
            continue
        if _POP_RAX_RE.match(asm_prev):
            saw_pop_rax = True
            continue
        if low.startswith(("ret", "jmp", "call", "syscall")):
            break
    return None


_FORBIDDEN_C_PATTERNS = (
    r"\b__asm__\b",
    r"\b__asm\b",
    r"\basm\b",
    r"#\s*include\b",
    r"\bexecve\b",
    r"\bexecveat\b",
    r"\bfork\b",
    r"\bvfork\b",
    r"\bclone\b",
    r"\bsocket\b",
    r"\bconnect\b",
    r"\bptrace\b",
    r"\bopenat\b",
    r"\bsystem\b",
    r"\bpopen\b",
)


def check_c_source_safe(raw_c_source: str) -> tuple[bool, str]:
    """Validate raw freestanding C source before injecting trusted syscall wrappers."""
    for pat in _FORBIDDEN_C_PATTERNS:
        m = re.search(pat, raw_c_source)
        if m:
            return False, f"forbidden C construct {m.group(0)!r} in source"
    return True, "ok"


def check_safe_syscalls(
    elf_bytes: bytes,
    insns: list[tuple[int, bytes, str]],
    source: str = "",
    *,
    trusted_c_wrappers: bool = False,
) -> tuple[bool, str]:
    """Verify binary contains only safe read/write/exit syscalls and no forbidden paths."""
    if b"/bin/sh" in elf_bytes or b"/etc/" in elf_bytes:
        return False, "forbidden path literal (/bin/sh or /etc/) found in binary"

    if source:
        for pat in ("execve", "fork", "vfork", "clone", "socket", "ptrace", "openat"):
            if re.search(rf"\b{pat}\b", source):
                return False, f"forbidden syscall keyword {pat!r} in source"

    syscall_indices = [i for i, (_, _, asm) in enumerate(insns) if asm.strip().lower() == "syscall"]
    if not syscall_indices:
        return False, "no syscall instruction found in disassembled .text"

    if trusted_c_wrappers:
        return True, "ok"

    for idx in syscall_indices:
        resolved_rax = _resolve_rax_before_syscall(insns, idx)
        if resolved_rax is not None:
            if resolved_rax in FORBIDDEN_SYSCALLS or resolved_rax not in ALLOWED_SYSCALLS:
                return False, f"disallowed syscall rax={resolved_rax} before syscall at 0x{insns[idx][0]:x}"
        else:
            for back in range(idx - 1, max(-1, idx - 6), -1):
                for num in FORBIDDEN_SYSCALLS:
                    if re.search(rf"\b(?:{num}|0x{num:x})\b", insns[back][2], re.IGNORECASE):
                        return False, f"suspicious immediate {num} near syscall at 0x{insns[idx][0]:x}"
            return False, f"unverifiable syscall number before syscall at 0x{insns[idx][0]:x}"

    return True, "ok"


def _readelf_hl(elf_path: Path) -> str:
    proc = subprocess.run(["readelf", "-hl", str(elf_path)], capture_output=True, text=True)
    return proc.stdout if proc.returncode == 0 else ""


def compile_nasm_task(nasm_source: str, *, max_bytes: int = MAX_TASK_A_ELF_BYTES) -> dict[str, Any]:
    """Assemble NASM x86-64 source into a canonical static ELF64 at vaddr=0x400000, entry=0x400078."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        asm_path = tmp / "prog.asm"
        bin_path = tmp / "prog.bin"
        lst_path = tmp / "prog.lst"
        elf_path = tmp / "prog.elf"
        asm_path.write_text(nasm_source, encoding="utf-8")

        proc = subprocess.run(
            ["nasm", "-f", "bin", "-l", str(lst_path), str(asm_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": f"nasm failed: {proc.stderr.strip()[:400]}"}

        payload = bin_path.read_bytes()
        if not payload:
            return {"ok": False, "error": "nasm produced empty binary"}

        total_size = MINIMAL_ELF64_HEADER_SIZE + len(payload)
        if total_size > max_bytes:
            return {"ok": False, "error": f"elf size {total_size} exceeds limit {max_bytes}"}

        p_flags = (PF_R | PF_W | PF_X) if _NASM_REL_WRITE_RE.search(nasm_source) else (PF_R | PF_X)
        elf_bytes = wrap_code_as_elf64(payload, vaddr=CANONICAL_VADDR, p_flags=p_flags)
        try:
            parsed = parse_elf64(elf_bytes, strict=True)
        except ValueError as exc:
            return {"ok": False, "error": f"elf64 parse error: {exc}"}

        if parsed["ehdr"]["e_entry"] != CANONICAL_ENTRY:
            return {"ok": False, "error": f"unexpected entry 0x{parsed['ehdr']['e_entry']:x}"}

        lst_text = lst_path.read_text(encoding="utf-8", errors="replace") if lst_path.is_file() else ""
        code_size = parse_nasm_code_boundary(lst_text, len(payload))
        code_only_path = tmp / "code_only.bin"
        code_only_path.write_bytes(payload[:code_size])

        dis_proc = subprocess.run(
            [
                "objdump",
                "-D",
                "-b",
                "binary",
                "-m",
                "i386:x86-64",
                "-M",
                "intel",
                "--insn-width=16",
                f"--adjust-vma=0x{CANONICAL_ENTRY:x}",
                str(code_only_path),
            ],
            capture_output=True,
            text=True,
        )
        if dis_proc.returncode != 0:
            return {"ok": False, "error": f"objdump failed: {dis_proc.stderr.strip()[:300]}"}
        insns = parse_objdump_disassembly(dis_proc.stdout)
        if not insns:
            return {"ok": False, "error": "objdump produced 0 instructions"}

        safe_ok, safe_msg = check_safe_syscalls(elf_bytes, insns, source=nasm_source)
        if not safe_ok:
            return {"ok": False, "error": safe_msg}

        elf_path.write_bytes(elf_bytes)
        readelf_out = _readelf_hl(elf_path)
        rodata_bytes = payload[code_size:]

        return {
            "ok": True,
            "language": "nasm",
            "elf_bytes": elf_bytes,
            "elf_b64": base64.b64encode(elf_bytes).decode("ascii"),
            "elf_sha256": hashlib.sha256(elf_bytes).hexdigest(),
            "file_size": len(elf_bytes),
            "vaddr": CANONICAL_VADDR,
            "entry": CANONICAL_ENTRY,
            "p_flags": p_flags,
            "code_size": code_size,
            "rodata_bytes": rodata_bytes,
            "data_bytes": b"",
            "bss_size": 0,
            "insns": insns,
            "parsed": parsed,
            "elf_summary": format_elf64_summary(parsed),
            "readelf": readelf_out,
        }


def compile_c_task(c_source: str, *, max_bytes: int = MAX_TASK_A_ELF_BYTES) -> dict[str, Any]:
    """Compile freestanding C into a canonical static ELF64 at vaddr=0x400000, entry=0x400078."""
    c_safe_ok, c_safe_msg = check_c_source_safe(c_source)
    if not c_safe_ok:
        return {"ok": False, "error": c_safe_msg}
    prepared = _inject_c_preamble_and_section(c_source)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        c_path = tmp / "prog.c"
        ld_path = tmp / "minimal.ld"
        linked_path = tmp / "linked.elf"
        payload_path = tmp / "payload.bin"
        final_elf_path = tmp / "final.elf"

        c_path.write_text(prepared, encoding="utf-8")
        ld_path.write_text(MINIMAL_TASK_A_LINKER_SCRIPT, encoding="utf-8")

        proc = subprocess.run(
            [
                "gcc",
                "-Os",
                "-nostdlib",
                "-static",
                "-no-pie",
                "-fno-pie",
                "-fno-asynchronous-unwind-tables",
                "-fno-ident",
                "-fno-stack-protector",
                "-fno-builtin",
                "-fno-tree-loop-distribute-patterns",
                "-Wl,--build-id=none",
                "-Wl,-n",
                "-T",
                str(ld_path),
                str(c_path),
                "-o",
                str(linked_path),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": f"gcc failed: {proc.stderr.strip()[:400]}"}

        nm_proc = subprocess.run(["nm", "-n", str(linked_path)], capture_output=True, text=True)
        if nm_proc.returncode != 0:
            return {"ok": False, "error": f"nm failed: {nm_proc.stderr.strip()[:300]}"}
        symbols: dict[str, int] = {}
        for line in nm_proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                try:
                    symbols[parts[-1]] = int(parts[0], 16)
                except ValueError:
                    continue

        if symbols.get("_start") != CANONICAL_ENTRY:
            return {
                "ok": False,
                "error": f"_start address 0x{symbols.get('_start', 0):x} != expected 0x{CANONICAL_ENTRY:x}",
            }

        text_start = symbols.get("__text_start", CANONICAL_ENTRY)
        text_end = symbols.get("__text_end", text_start)
        rodata_end = symbols.get("__rodata_end", text_end)
        data_end = symbols.get("__data_end", rodata_end)
        bss_start = symbols.get("__bss_start", data_end)
        bss_end = symbols.get("__bss_end", bss_start)

        code_size = max(0, text_end - text_start)
        rodata_size = max(0, rodata_end - text_end)
        data_size = max(0, data_end - rodata_end)
        bss_size = max(0, bss_end - bss_start)
        if bss_size > MAX_BSS_BYTES:
            return {"ok": False, "error": f"bss_size {bss_size} exceeds {MAX_BSS_BYTES}"}

        objcopy_proc = subprocess.run(
            [
                "objcopy",
                "-O",
                "binary",
                "--only-section=.text",
                "--only-section=.rodata",
                "--only-section=.data",
                str(linked_path),
                str(payload_path),
            ],
            capture_output=True,
            text=True,
        )
        if objcopy_proc.returncode != 0:
            return {"ok": False, "error": f"objcopy failed: {objcopy_proc.stderr.strip()[:300]}"}

        payload = payload_path.read_bytes()
        if not payload or code_size == 0:
            return {"ok": False, "error": "empty extracted .text payload"}

        total_size = MINIMAL_ELF64_HEADER_SIZE + len(payload)
        if total_size > max_bytes:
            return {"ok": False, "error": f"elf size {total_size} exceeds limit {max_bytes}"}

        p_flags = (PF_R | PF_W | PF_X) if (data_size > 0 or bss_size > 0) else (PF_R | PF_X)
        elf_bytes = wrap_code_as_elf64(
            payload,
            vaddr=CANONICAL_VADDR,
            p_flags=p_flags,
            extra_bss=bss_size,
        )
        try:
            parsed = parse_elf64(elf_bytes, strict=True)
        except ValueError as exc:
            return {"ok": False, "error": f"elf64 parse error: {exc}"}

        dis_proc = subprocess.run(
            ["objdump", "-d", "-M", "intel", "--insn-width=16", "-j", ".text", str(linked_path)],
            capture_output=True,
            text=True,
        )
        if dis_proc.returncode != 0:
            return {"ok": False, "error": f"objdump failed: {dis_proc.stderr.strip()[:300]}"}
        insns = parse_objdump_disassembly(dis_proc.stdout)
        if not insns:
            return {"ok": False, "error": "objdump produced 0 instructions"}

        safe_ok, safe_msg = check_safe_syscalls(
            elf_bytes,
            insns,
            source=prepared,
            trusted_c_wrappers=True,
        )
        if not safe_ok:
            return {"ok": False, "error": safe_msg}

        final_elf_path.write_bytes(elf_bytes)
        readelf_out = _readelf_hl(final_elf_path)
        rodata_bytes = payload[code_size : code_size + rodata_size]
        data_bytes = payload[code_size + rodata_size : code_size + rodata_size + data_size]

        return {
            "ok": True,
            "language": "c",
            "elf_bytes": elf_bytes,
            "elf_b64": base64.b64encode(elf_bytes).decode("ascii"),
            "elf_sha256": hashlib.sha256(elf_bytes).hexdigest(),
            "file_size": len(elf_bytes),
            "vaddr": CANONICAL_VADDR,
            "entry": CANONICAL_ENTRY,
            "p_flags": p_flags,
            "code_size": code_size,
            "rodata_bytes": rodata_bytes,
            "data_bytes": data_bytes,
            "bss_size": bss_size,
            "insns": insns,
            "parsed": parsed,
            "elf_summary": format_elf64_summary(parsed),
            "readelf": readelf_out,
        }


def decode_test_case(test: dict[str, Any]) -> tuple[bytes, bytes, int]:
    """Normalize a test dict (b64 or text/hex) into (stdin_bytes, expected_stdout_bytes, exit_code)."""
    if "stdin_b64" in test and "stdout_b64" in test:
        stdin_b = base64.b64decode(test["stdin_b64"])
        stdout_b = base64.b64decode(test["stdout_b64"])
    else:
        enc = test.get("encoding", "text")
        if enc == "hex":
            stdin_b = bytes.fromhex((test.get("stdin") or "").replace(" ", ""))
            stdout_b = bytes.fromhex((test.get("stdout") or "").replace(" ", ""))
        else:
            stdin_b = (test.get("stdin") or "").encode("utf-8")
            stdout_b = (test.get("stdout") or "").encode("utf-8")
    exit_code = int(test.get("exit_code", 0))
    return stdin_b, stdout_b, exit_code


def _limit_child_resources() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))


def run_elf_unit_tests(
    elf_bytes: bytes,
    tests: list[dict[str, Any]],
    *,
    min_tests: int = 10,
    max_tests: int = 20,
    timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """Execute a compiled ELF64 binary in a resource-limited subprocess against unit tests."""
    if not (min_tests <= len(tests) <= max_tests):
        return {"ok": False, "passed": 0, "total": len(tests), "error": f"test count {len(tests)} outside [{min_tests}, {max_tests}]"}

    decoded: list[tuple[bytes, bytes, int]] = []
    try:
        for t in tests:
            decoded.append(decode_test_case(t))
    except Exception as exc:
        return {"ok": False, "passed": 0, "total": len(tests), "error": f"invalid test encoding: {exc}"}

    # Require non-degenerate test suite when tests vary stdin.
    distinct_stdin = len({s for s, _, _ in decoded})
    distinct_outcomes = len({(out, rc) for _, out, rc in decoded})
    if distinct_stdin > 1 and distinct_outcomes < 2:
        return {"ok": False, "passed": 0, "total": len(tests), "error": "degenerate test suite: all outputs identical"}

    passed = 0
    tmp_root = "/tmp" if Path("/tmp").is_dir() else None
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmpdir:
        tmp = Path(tmpdir)
        bin_path = tmp / "candidate.elf"
        bin_path.write_bytes(elf_bytes)
        bin_path.chmod(0o755)

        for idx, (stdin_b, exp_stdout, exp_rc) in enumerate(decoded):
            try:
                proc = subprocess.run(
                    [str(bin_path)],
                    input=stdin_b,
                    capture_output=True,
                    env={},
                    cwd=tmpdir,
                    timeout=timeout_sec,
                    preexec_fn=_limit_child_resources,
                )
            except subprocess.TimeoutExpired:
                return {"ok": False, "passed": passed, "total": len(decoded), "error": f"test[{idx}] timed out"}
            except OSError as exc:
                return {"ok": False, "passed": passed, "total": len(decoded), "error": f"test[{idx}] exec error: {exc}"}

            if proc.returncode < 0:
                return {"ok": False, "passed": passed, "total": len(decoded), "error": f"test[{idx}] killed by signal {-proc.returncode}"}
            if proc.returncode != exp_rc or proc.stdout != exp_stdout:
                return {
                    "ok": False,
                    "passed": passed,
                    "total": len(decoded),
                    "error": (
                        f"test[{idx}] mismatch: got rc={proc.returncode} stdout={proc.stdout[:64]!r}, "
                        f"expected rc={exp_rc} stdout={exp_stdout[:64]!r}"
                    ),
                }
            passed += 1

    return {"ok": True, "passed": passed, "total": len(decoded), "error": ""}


def compile_and_verify_task(task: dict[str, Any]) -> dict[str, Any]:
    """Compile a candidate Task A program and verify 100% of its unit tests natively."""
    lang = task.get("language", "nasm")
    source = task.get("source", "")
    tests = task.get("tests", [])

    if not source or not isinstance(source, str):
        return {"ok": False, "task_id": task.get("task_id"), "error": "empty source"}

    if lang == "nasm":
        comp = compile_nasm_task(source)
    elif lang == "c":
        comp = compile_c_task(source)
    else:
        return {"ok": False, "task_id": task.get("task_id"), "error": f"unsupported language {lang!r}"}

    if not comp.get("ok"):
        return {"ok": False, "task_id": task.get("task_id"), "error": comp.get("error", "compile error")}

    run_res = run_elf_unit_tests(comp["elf_bytes"], tests)
    if not run_res["ok"]:
        return {"ok": False, "task_id": task.get("task_id"), "error": run_res["error"]}

    norm_tests = []
    sig_parts: list[bytes] = []
    for i, t in enumerate(tests):
        si, so, rc = decode_test_case(t)
        norm_tests.append(
            {
                "stdin_b64": base64.b64encode(si).decode("ascii"),
                "stdout_b64": base64.b64encode(so).decode("ascii"),
                "exit_code": rc,
            }
        )
        sig_parts.append(f"{i}:{len(si)}:".encode() + si + b"->" + so + f":{rc}|".encode())

    behavior_sig = hashlib.sha256(b"".join(sig_parts)).hexdigest()

    # Serialize for transport cleanly (bytes -> b64 / hex / list).
    insns_json = [[addr, raw.hex(), asm] for addr, raw, asm in comp["insns"]]

    return {
        "ok": True,
        "task_id": task["task_id"],
        "split": task["split"],
        "origin": task["origin"],
        "family": task["family"],
        "seed_idx": task.get("seed_idx"),
        "params_key": task.get("params_key", ""),
        "title": task.get("title", ""),
        "spec": task["spec"],
        "io_contract": task.get("io_contract", ""),
        "language": lang,
        "source": source,
        "tests": norm_tests,
        "elf_b64": comp["elf_b64"],
        "elf_sha256": comp["elf_sha256"],
        "behavior_sig": behavior_sig,
        "file_size": comp["file_size"],
        "vaddr": comp["vaddr"],
        "entry": comp["entry"],
        "p_flags": comp["p_flags"],
        "code_size": comp["code_size"],
        "rodata_b64": base64.b64encode(comp["rodata_bytes"]).decode("ascii"),
        "data_b64": base64.b64encode(comp["data_bytes"]).decode("ascii"),
        "bss_size": comp["bss_size"],
        "insns": insns_json,
        "elf_summary": comp["elf_summary"],
        "readelf": comp["readelf"],
    }
