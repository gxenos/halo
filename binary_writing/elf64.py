"""Pure-Python ELF64 x86-64 parser, minimal header builder, wrapper, and formatter."""

from __future__ import annotations

import struct
from typing import Any

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EV_CURRENT = 1
ET_EXEC = 2
ET_DYN = 3
EM_X86_64 = 62

PT_NULL = 0
PT_LOAD = 1
PT_DYNAMIC = 2
PT_INTERP = 3
PT_NOTE = 4
PT_PHDR = 6

PF_X = 0x1
PF_W = 0x2
PF_R = 0x4

EHDR_SIZE = 64
PHDR_SIZE = 56
MINIMAL_ELF64_HEADER_SIZE = EHDR_SIZE + PHDR_SIZE  # 120 bytes (0x78)

_EHDR_STRUCT = struct.Struct("<16sHHIQQQIHHHHHH")
_PHDR_STRUCT = struct.Struct("<IIQQQQQQ")

_E_TYPE_NAMES = {
    0: "ET_NONE",
    1: "ET_REL",
    2: "ET_EXEC",
    3: "ET_DYN",
    4: "ET_CORE",
}

_PT_TYPE_NAMES = {
    0: "PT_NULL",
    1: "PT_LOAD",
    2: "PT_DYNAMIC",
    3: "PT_INTERP",
    4: "PT_NOTE",
    5: "PT_SHLIB",
    6: "PT_PHDR",
    7: "PT_TLS",
    0x6474E550: "PT_GNU_EH_FRAME",
    0x6474E551: "PT_GNU_STACK",
    0x6474E552: "PT_GNU_RELRO",
}


def format_p_flags(p_flags: int) -> str:
    """Format segment permission bits as canonical 3-char string (e.g. 'R_X', 'RWX')."""
    r = "R" if (p_flags & PF_R) else "_"
    w = "W" if (p_flags & PF_W) else "_"
    x = "X" if (p_flags & PF_X) else "_"
    return f"{r}{w}{x}"


def parse_elf64(data: bytes, *, strict: bool = True) -> dict[str, Any]:
    """Parse and validate a little-endian x86-64 ELF64 binary.

    When strict=True (default), raises ValueError if the binary is not a valid
    little-endian ELF64 x86-64 executable with at least one PT_LOAD segment
    covering e_entry in an executable (PF_X) file-backed range.
    """
    errors: list[str] = []
    if len(data) < EHDR_SIZE:
        raise ValueError(f"Binary too small for ELF64 header: {len(data)} < {EHDR_SIZE}")

    (
        e_ident,
        e_type,
        e_machine,
        e_version,
        e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = _EHDR_STRUCT.unpack_from(data, 0)

    if e_ident[:4] != ELF_MAGIC:
        errors.append(f"Invalid ELF magic: {e_ident[:4]!r}")
    ei_class = e_ident[4]
    ei_data = e_ident[5]
    ei_version = e_ident[6]
    ei_osabi = e_ident[7]
    ei_abiversion = e_ident[8]

    if ei_class != ELFCLASS64:
        errors.append(f"Expected EI_CLASS=2 (ELF64), got {ei_class}")
    if ei_data != ELFDATA2LSB:
        errors.append(f"Expected EI_DATA=1 (LSB), got {ei_data}")
    if ei_version != EV_CURRENT:
        errors.append(f"Expected EI_VERSION=1, got {ei_version}")
    if e_machine != EM_X86_64:
        errors.append(f"Expected e_machine=62 (EM_X86_64), got {e_machine}")
    if e_type not in (ET_EXEC, ET_DYN):
        errors.append(f"Expected executable e_type (ET_EXEC=2 or ET_DYN=3), got {e_type}")
    if e_ehsize != EHDR_SIZE:
        errors.append(f"Expected e_ehsize={EHDR_SIZE}, got {e_ehsize}")
    if e_phnum == 0:
        errors.append("No program headers (e_phnum == 0)")
    if e_phentsize != PHDR_SIZE:
        errors.append(f"Expected e_phentsize={PHDR_SIZE}, got {e_phentsize}")

    ph_end = e_phoff + e_phnum * e_phentsize
    if e_phoff < EHDR_SIZE or ph_end > len(data):
        errors.append(
            f"Program header table out of bounds: phoff={e_phoff}, end={ph_end}, file_size={len(data)}"
        )

    if errors and strict:
        raise ValueError("; ".join(errors))

    phdrs: list[dict[str, int]] = []
    if e_phentsize == PHDR_SIZE and e_phoff >= EHDR_SIZE and ph_end <= len(data):
        for idx in range(e_phnum):
            off = e_phoff + idx * PHDR_SIZE
            (
                p_type,
                p_flags,
                p_offset,
                p_vaddr,
                p_paddr,
                p_filesz,
                p_memsz,
                p_align,
            ) = _PHDR_STRUCT.unpack_from(data, off)
            phdrs.append(
                {
                    "p_type": p_type,
                    "p_flags": p_flags,
                    "p_offset": p_offset,
                    "p_vaddr": p_vaddr,
                    "p_paddr": p_paddr,
                    "p_filesz": p_filesz,
                    "p_memsz": p_memsz,
                    "p_align": p_align,
                }
            )

    load_segments = [ph for ph in phdrs if ph["p_type"] == PT_LOAD]
    if not load_segments:
        errors.append("No PT_LOAD segment found")

    entry_covered = False
    for ph in load_segments:
        if ph["p_memsz"] < ph["p_filesz"]:
            errors.append(f"PT_LOAD p_memsz ({ph['p_memsz']}) < p_filesz ({ph['p_filesz']})")
        if ph["p_offset"] + ph["p_filesz"] > len(data):
            errors.append(
                f"PT_LOAD file range [{ph['p_offset']}, {ph['p_offset'] + ph['p_filesz']}) "
                f"exceeds file_size={len(data)}"
            )
        if ph["p_vaddr"] <= e_entry < ph["p_vaddr"] + ph["p_filesz"]:
            if ph["p_flags"] & PF_X:
                entry_covered = True
            else:
                errors.append(
                    f"e_entry {hex(e_entry)} falls in non-executable PT_LOAD (flags={format_p_flags(ph['p_flags'])})"
                )

    if not entry_covered and not any("non-executable" in e for e in errors):
        errors.append(f"e_entry {hex(e_entry)} is not covered by any PT_LOAD file-backed range")

    if errors and strict:
        raise ValueError("; ".join(errors))

    ehdr = {
        "ei_class": ei_class,
        "ei_data": ei_data,
        "ei_version": ei_version,
        "ei_osabi": ei_osabi,
        "ei_abiversion": ei_abiversion,
        "e_type": e_type,
        "e_machine": e_machine,
        "e_version": e_version,
        "e_entry": e_entry,
        "e_phoff": e_phoff,
        "e_shoff": e_shoff,
        "e_flags": e_flags,
        "e_ehsize": e_ehsize,
        "e_phentsize": e_phentsize,
        "e_phnum": e_phnum,
        "e_shentsize": e_shentsize,
        "e_shnum": e_shnum,
        "e_shstrndx": e_shstrndx,
    }

    return {
        "ehdr": ehdr,
        "phdrs": phdrs,
        "file_size": len(data),
        "valid_executable": len(errors) == 0,
        "errors": errors,
    }


def build_minimal_elf64_header(
    *,
    entry: int,
    filesz: int,
    memsz: int | None = None,
    vaddr: int = 0x400000,
    p_flags: int = PF_R | PF_X,
    p_align: int = 0x1000,
    e_osabi: int = 0,
) -> bytes:
    """Build an exact 120-byte (0x78) ELF64 x86-64 header + single PT_LOAD program header."""
    if memsz is None:
        memsz = filesz
    if filesz < MINIMAL_ELF64_HEADER_SIZE:
        raise ValueError(f"filesz ({filesz}) must be >= {MINIMAL_ELF64_HEADER_SIZE}")
    if memsz < filesz:
        raise ValueError(f"memsz ({memsz}) must be >= filesz ({filesz})")
    if not (vaddr <= entry < vaddr + filesz):
        raise ValueError(
            f"entry ({hex(entry)}) must lie in [{hex(vaddr)}, {hex(vaddr + filesz)})"
        )
    if not (0 <= e_osabi <= 255):
        raise ValueError(f"e_osabi out of byte range: {e_osabi}")
    if not (0 <= p_flags <= 7):
        raise ValueError(f"p_flags out of range [0, 7]: {p_flags}")

    e_ident = bytearray(16)
    e_ident[0:4] = ELF_MAGIC
    e_ident[4] = ELFCLASS64
    e_ident[5] = ELFDATA2LSB
    e_ident[6] = EV_CURRENT
    e_ident[7] = e_osabi

    ehdr = _EHDR_STRUCT.pack(
        bytes(e_ident),
        ET_EXEC,
        EM_X86_64,
        EV_CURRENT,
        entry,
        EHDR_SIZE,  # e_phoff
        0,  # e_shoff
        0,  # e_flags
        EHDR_SIZE,
        PHDR_SIZE,
        1,  # e_phnum
        0,  # e_shentsize
        0,  # e_shnum
        0,  # e_shstrndx
    )
    phdr = _PHDR_STRUCT.pack(
        PT_LOAD,
        p_flags,
        0,  # p_offset
        vaddr,
        vaddr,  # p_paddr
        filesz,
        memsz,
        p_align,
    )
    return ehdr + phdr


def wrap_code_as_elf64(
    machine_code: bytes,
    *,
    vaddr: int = 0x400000,
    p_flags: int = PF_R | PF_X,
    extra_bss: int = 0,
    p_align: int = 0x1000,
    e_osabi: int = 0,
) -> bytes:
    """Wrap raw x86-64 machine code with a minimal 120-byte ELF64 header."""
    if not machine_code:
        raise ValueError("machine_code must be non-empty")
    if extra_bss < 0:
        raise ValueError(f"extra_bss must be >= 0, got {extra_bss}")
    filesz = MINIMAL_ELF64_HEADER_SIZE + len(machine_code)
    header = build_minimal_elf64_header(
        entry=vaddr + MINIMAL_ELF64_HEADER_SIZE,
        filesz=filesz,
        memsz=filesz + extra_bss,
        vaddr=vaddr,
        p_flags=p_flags,
        p_align=p_align,
        e_osabi=e_osabi,
    )
    return header + machine_code


def format_elf64_summary(parsed: dict[str, Any]) -> str:
    """Format a parsed ELF64 dict into a deterministic human-readable summary."""
    ehdr = parsed["ehdr"]
    phdrs = parsed["phdrs"]
    e_type_str = _E_TYPE_NAMES.get(ehdr["e_type"], f"0x{ehdr['e_type']:x}")
    e_mach_str = "EM_X86_64" if ehdr["e_machine"] == EM_X86_64 else f"0x{ehdr['e_machine']:x}"

    lines = [
        "ELF64 Header:",
        f"  class: ELF{64 if ehdr['ei_class'] == ELFCLASS64 else ehdr['ei_class']} (EI_CLASS={ehdr['ei_class']})",
        f"  endianness: LSB (EI_DATA={ehdr['ei_data']})",
        f"  osabi: {ehdr['ei_osabi']}",
        f"  e_type: {e_type_str} ({ehdr['e_type']})",
        f"  e_machine: {e_mach_str} ({ehdr['e_machine']})",
        f"  e_entry: 0x{ehdr['e_entry']:x}",
        f"  e_phoff: 0x{ehdr['e_phoff']:x}",
        f"  e_shoff: 0x{ehdr['e_shoff']:x}",
        f"  e_ehsize: {ehdr['e_ehsize']}",
        f"  e_phentsize: {ehdr['e_phentsize']}",
        f"  e_phnum: {ehdr['e_phnum']}",
        f"  file_size: {parsed['file_size']}",
        f"Program Headers ({len(phdrs)}):",
    ]
    for idx, ph in enumerate(phdrs):
        pt_name = _PT_TYPE_NAMES.get(ph["p_type"], f"0x{ph['p_type']:x}")
        flags_str = format_p_flags(ph["p_flags"])
        lines.append(
            f"  [{idx}] {pt_name} flags={flags_str} (0x{ph['p_flags']:x}) "
            f"offset=0x{ph['p_offset']:x} vaddr=0x{ph['p_vaddr']:x} paddr=0x{ph['p_paddr']:x} "
            f"filesz=0x{ph['p_filesz']:x} ({ph['p_filesz']}) "
            f"memsz=0x{ph['p_memsz']:x} ({ph['p_memsz']}) align=0x{ph['p_align']:x}"
        )
    return "\n".join(lines)
