"""Unit tests for the +258 byte-token codec."""

import unittest

from binary_writing.byte_tokens import (
    ALL_NEW_TOKENS,
    BYTES_END,
    BYTES_START,
    BYTE_TOKENS,
    decode_bytes,
    encode_bytes,
    extract_byte_blocks,
)


class TestByteTokens(unittest.TestCase):
    def test_token_inventory(self) -> None:
        self.assertEqual(len(BYTE_TOKENS), 256)
        self.assertEqual(len(ALL_NEW_TOKENS), 258)
        self.assertEqual(len(set(ALL_NEW_TOKENS)), 258)
        self.assertEqual(BYTES_START, "<bytes_start>")
        self.assertEqual(BYTES_END, "<bytes_end>")

    def test_full_256_byte_roundtrip(self) -> None:
        payload = bytes(range(256))
        encoded = encode_bytes(payload)
        self.assertTrue(encoded.startswith(BYTES_START))
        self.assertTrue(encoded.endswith(BYTES_END))
        self.assertEqual(decode_bytes(encoded), payload)

    def test_empty_payload(self) -> None:
        encoded = encode_bytes(b"")
        self.assertEqual(encoded, f"{BYTES_START}{BYTES_END}")
        self.assertEqual(decode_bytes(encoded), b"")

    def test_extracts_final_block_with_surrounding_prose(self) -> None:
        first = encode_bytes(b"\x01\x02")
        final = encode_bytes(b"\x7fELF\x02\x01\x01\x00")
        text = f"Draft:\n{first}\nReasoning complete.\n{final}\nDone."
        self.assertEqual(len(extract_byte_blocks(text)), 2)
        self.assertEqual(decode_bytes(text), b"\x7fELF\x02\x01\x01\x00")

    def test_strict_and_missing_delimiter_rejection(self) -> None:
        self.assertIsNone(decode_bytes("<b:7f><b:45>", require_delimiters=True))
        self.assertEqual(decode_bytes("<b:7f><b:45>", require_delimiters=False), b"\x7fE")
        self.assertIsNone(decode_bytes(f"{BYTES_START}<b:7f>oops<b:45>{BYTES_END}", strict=True))
        self.assertIsNone(decode_bytes(f"{BYTES_START}<b:zz>{BYTES_END}", strict=True))
        self.assertEqual(
            decode_bytes(f"{BYTES_START} <b:7f>\n<b:45> {BYTES_END}", strict=True),
            b"\x7fE",
        )


if __name__ == "__main__":
    unittest.main()
