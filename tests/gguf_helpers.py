"""Shared builders for tests that need a GGUF file: metadata entries and a writer."""

from __future__ import annotations

import struct
from pathlib import Path

# Metadata value type ids from the GGUF spec.
T_UINT32 = 4
T_BOOL = 7
T_STRING = 8
T_ARRAY = 9


def kv_string(key: str, value: str) -> bytes:
    return _key(key) + struct.pack("<I", T_STRING) + _str(value)


def kv_uint32(key: str, value: int) -> bytes:
    return _key(key) + struct.pack("<I", T_UINT32) + struct.pack("<I", value)


def kv_string_array(key: str, values: list[str]) -> bytes:
    body = struct.pack("<I", T_STRING) + struct.pack("<Q", len(values))
    body += b"".join(_str(v) for v in values)
    return _key(key) + struct.pack("<I", T_ARRAY) + body


def kv_uint32_array(key: str, values: list[int]) -> bytes:
    body = struct.pack("<I", T_UINT32) + struct.pack("<Q", len(values))
    body += b"".join(struct.pack("<I", v) for v in values)
    return _key(key) + struct.pack("<I", T_ARRAY) + body


def _key(key: str) -> bytes:
    return _str(key)


def _str(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(
    path: Path, entries: list[bytes], *, version: int = 3, magic: bytes = b"GGUF"
) -> Path:
    counts = struct.pack("<Q", 0) + struct.pack("<Q", len(entries))  # tensors, metadata pairs
    header = magic + struct.pack("<I", version) + counts
    path.write_bytes(header + b"".join(entries) + b"\x00" * 32)  # trailing tensor data
    return path


def kv_bool_array(key: str, values: list[bool]) -> bytes:
    body = struct.pack("<I", T_BOOL) + struct.pack("<Q", len(values)) + bytes(values)
    return _key(key) + struct.pack("<I", T_ARRAY) + body
