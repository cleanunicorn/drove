"""Tests for the minimal GGUF metadata reader."""

from __future__ import annotations

import struct
from pathlib import Path

from drove.gguf import ModelMetadata, read_model_metadata, uses_sliding_window_attention

# Metadata value type ids from the GGUF spec.
T_UINT32 = 4
T_STRING = 8
T_ARRAY = 9


def _kv_string(key: str, value: str) -> bytes:
    return _key(key) + struct.pack("<I", T_STRING) + _str(value)


def _kv_uint32(key: str, value: int) -> bytes:
    return _key(key) + struct.pack("<I", T_UINT32) + struct.pack("<I", value)


def _kv_string_array(key: str, values: list[str]) -> bytes:
    body = struct.pack("<I", T_STRING) + struct.pack("<Q", len(values))
    body += b"".join(_str(v) for v in values)
    return _key(key) + struct.pack("<I", T_ARRAY) + body


def _kv_uint32_array(key: str, values: list[int]) -> bytes:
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


def test_detects_a_sliding_window_model(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_string("general.architecture", "gemma3"),
            _kv_uint32("gemma3.context_length", 131072),
            _kv_uint32("gemma3.attention.sliding_window", 1024),
        ],
    )
    assert uses_sliding_window_attention(model) is True


def test_model_without_the_key_is_not_sliding_window(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_string("general.architecture", "qwen3"),
            _kv_uint32("qwen3.context_length", 32768),
        ],
    )
    assert uses_sliding_window_attention(model) is False


def test_declared_window_of_zero_means_full_attention(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [_kv_uint32("someearch.attention.sliding_window", 0)],
    )
    assert uses_sliding_window_attention(model) is False


def test_scan_walks_past_arrays_to_reach_later_keys(tmp_path: Path) -> None:
    """Tokenizer vocabularies sit between the keys we read; skipping must be exact."""
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_string("general.architecture", "gemma3"),
            _kv_string_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(500)]),
            _kv_uint32_array("tokenizer.ggml.token_type", list(range(500))),
            _kv_uint32("gemma3.attention.sliding_window", 512),
        ],
    )
    assert uses_sliding_window_attention(model) is True


def test_missing_file_is_unknown(tmp_path: Path) -> None:
    assert uses_sliding_window_attention(tmp_path / "nope.gguf") is None


def test_non_gguf_file_is_unknown(tmp_path: Path) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"this is not a model" * 8)
    assert uses_sliding_window_attention(path) is None


def test_truncated_header_is_unknown(tmp_path: Path) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0))
    assert uses_sliding_window_attention(path) is None


def test_unsupported_version_is_unknown(tmp_path: Path) -> None:
    entries = [_kv_uint32("x.attention.sliding_window", 8)]
    model = write_gguf(tmp_path / "m.gguf", entries, version=1)
    assert uses_sliding_window_attention(model) is None


def test_empty_file_is_unknown(tmp_path: Path) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"")
    assert uses_sliding_window_attention(path) is None


# ── read_model_metadata ──────────────────────────────────────────────────────


def test_reads_context_name_and_template_past_the_vocabulary(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_string("general.architecture", "qwen3"),
            _kv_string("general.name", "Qwen3 8B"),
            _kv_uint32("qwen3.context_length", 40960),
            _kv_string_array("tokenizer.ggml.tokens", ["a", "b", "c"]),
            _kv_string("tokenizer.chat_template", "{% if tools %}<think>{% endif %}"),
        ],
    )
    meta = read_model_metadata(model)
    assert meta == ModelMetadata(
        architecture="qwen3",
        name="Qwen3 8B",
        context_length=40960,
        chat_template="{% if tools %}<think>{% endif %}",
    )


def test_context_length_prefers_the_declared_architecture(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_uint32("clip.context_length", 512),
            _kv_string("general.architecture", "llama"),
            _kv_uint32("llama.context_length", 8192),
        ],
    )
    meta = read_model_metadata(model)
    assert meta is not None and meta.context_length == 8192


def test_metadata_is_none_for_a_non_gguf_file(tmp_path: Path) -> None:
    bogus = tmp_path / "m.gguf"
    bogus.write_bytes(b"not a gguf file at all")
    assert read_model_metadata(bogus) is None


def test_reads_the_kv_cache_shape_of_the_models_own_architecture(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_string("general.architecture", "qwen35"),
            _kv_uint32("qwen35.block_count", 65),
            _kv_uint32("qwen35.embedding_length", 5120),
            _kv_uint32("qwen35.attention.head_count", 24),
            _kv_uint32("qwen35.attention.head_count_kv", 4),
            _kv_uint32("qwen35.attention.key_length", 256),
            _kv_uint32("qwen35.attention.value_length", 256),
            _kv_uint32("qwen35.full_attention_interval", 4),
            _kv_uint32("qwen35.nextn_predict_layers", 1),
            _kv_uint32("clip.vision.block_count", 27),
        ],
    )
    meta = read_model_metadata(model)
    assert meta is not None
    assert (meta.block_count, meta.embedding_length, meta.head_count) == (65, 5120, 24)
    assert (meta.head_count_kv, meta.key_length, meta.value_length) == (4, 256, 256)
    assert (meta.full_attention_interval, meta.nextn_predict_layers) == (4, 1)


def test_per_layer_head_counts_are_unknown_not_guessed(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            _kv_string("general.architecture", "a"),
            _kv_uint32_array("a.attention.head_count_kv", [4, 8]),
            _kv_uint32("a.block_count", 2),
        ],
    )
    meta = read_model_metadata(model)
    assert meta is not None
    assert (meta.head_count_kv, meta.block_count) == (None, 2)
