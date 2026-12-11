"""258-token byte representation (<b:00>..<b:ff>, <bytes_start>, <bytes_end>)."""

from __future__ import annotations

import re

BYTES_START = "<bytes_start>"
BYTES_END = "<bytes_end>"
BYTE_TOKENS: tuple[str, ...] = tuple(f"<b:{i:02x}>" for i in range(256))
ALL_NEW_TOKENS: tuple[str, ...] = BYTE_TOKENS + (BYTES_START, BYTES_END)

_BLOCK_RE = re.compile(r"<bytes_start>(.*?)<bytes_end>", flags=re.DOTALL)
_BYTE_TOK_RE = re.compile(r"<b:([0-9a-f]{2})>")


def build_added_tokens() -> list:
    """Return AddedToken objects for all 258 byte and delimiter tokens.

    All tokens keep special=False so vLLM's default skip_special_tokens=True
    preserves <bytes_start>, <b:XX>, and <bytes_end> in decoded text.
    """
    from tokenizers import AddedToken

    return [
        AddedToken(tok, special=False, normalized=False, lstrip=False, rstrip=False)
        for tok in ALL_NEW_TOKENS
    ]


def encode_bytes(data: bytes, wrap: bool = True) -> str:
    """Encode raw bytes into <b:00>..<b:ff> tokens (1.0 token/byte)."""
    body = "".join(BYTE_TOKENS[b] for b in data)
    if wrap:
        return f"{BYTES_START}{body}{BYTES_END}"
    return body


def extract_byte_blocks(text: str) -> list[str]:
    """Extract inner payloads for all <bytes_start>...<bytes_end> blocks in text."""
    return _BLOCK_RE.findall(text)


def decode_bytes(
    text: str,
    *,
    require_delimiters: bool = True,
    strict: bool = True,
) -> bytes | None:
    """Decode the final byte-token block in text back into raw bytes.

    Returns None if delimiters are required and missing, or if strict=True
    and non-whitespace tokens outside <b:xx> appear inside the block.
    """
    blocks = extract_byte_blocks(text)
    if require_delimiters:
        if not blocks:
            return None
        inner = blocks[-1]
    else:
        inner = blocks[-1] if blocks else text

    if strict:
        leftover = _BYTE_TOK_RE.sub("", inner).strip()
        if leftover:
            return None

    return bytes(int(h, 16) for h in _BYTE_TOK_RE.findall(inner))
