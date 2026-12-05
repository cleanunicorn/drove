"""Tests for the minimal GGUF metadata reader."""

from __future__ import annotations

import struct
from pathlib import Path

from drove.gguf import ModelMetadata, read_model_metadata, uses_sliding_window_attention
from tests.gguf_helpers import (
    kv_bool_array,
    kv_string,
    kv_string_array,
    kv_uint32,
    kv_uint32_array,
    write_gguf,
)


def test_detects_a_sliding_window_model(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            kv_string("general.architecture", "gemma3"),
            kv_uint32("gemma3.context_length", 131072),
            kv_uint32("gemma3.attention.sliding_window", 1024),
        ],
    )
    assert uses_sliding_window_attention(model) is True


def test_model_without_the_key_is_not_sliding_window(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            kv_string("general.architecture", "qwen3"),
            kv_uint32("qwen3.context_length", 32768),
        ],
    )
    assert uses_sliding_window_attention(model) is False


def test_declared_window_of_zero_means_full_attention(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [kv_uint32("someearch.attention.sliding_window", 0)],
    )
    assert uses_sliding_window_attention(model) is False


def test_scan_walks_past_arrays_to_reach_later_keys(tmp_path: Path) -> None:
    """Tokenizer vocabularies sit between the keys we read; skipping must be exact."""
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            kv_string("general.architecture", "gemma3"),
            kv_string_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(500)]),
            kv_uint32_array("tokenizer.ggml.token_type", list(range(500))),
            kv_uint32("gemma3.attention.sliding_window", 512),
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
    entries = [kv_uint32("x.attention.sliding_window", 8)]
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
            kv_string("general.architecture", "qwen3"),
            kv_string("general.name", "Qwen3 8B"),
            kv_uint32("qwen3.context_length", 40960),
            kv_string_array("tokenizer.ggml.tokens", ["a", "b", "c"]),
            kv_string("tokenizer.chat_template", "{% if tools %}<think>{% endif %}"),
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
            kv_uint32("clip.context_length", 512),
            kv_string("general.architecture", "llama"),
            kv_uint32("llama.context_length", 8192),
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
            kv_string("general.architecture", "qwen35"),
            kv_uint32("qwen35.block_count", 65),
            kv_uint32("qwen35.embedding_length", 5120),
            kv_uint32("qwen35.attention.head_count", 24),
            kv_uint32("qwen35.attention.head_count_kv", 4),
            kv_uint32("qwen35.attention.key_length", 256),
            kv_uint32("qwen35.attention.value_length", 256),
            kv_uint32("qwen35.full_attention_interval", 4),
            kv_uint32("qwen35.nextn_predict_layers", 1),
            kv_uint32("clip.vision.block_count", 27),
        ],
    )
    meta = read_model_metadata(model)
    assert meta is not None
    assert (meta.block_count, meta.embedding_length, meta.head_count) == (65, 5120, 24)
    assert (meta.head_count_kv, meta.key_length, meta.value_length) == (4, 256, 256)
    assert (meta.full_attention_interval, meta.nextn_predict_layers) == (4, 1)


def test_reads_per_layer_head_counts_and_the_sliding_window_layout(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            kv_string("general.architecture", "a"),
            kv_uint32_array("a.attention.head_count_kv", [8, 1]),
            kv_bool_array("a.attention.sliding_window_pattern", [True, False]),
            kv_uint32("a.attention.sliding_window", 512),
            kv_uint32("a.attention.shared_kv_layers", 3),
            kv_uint32("a.attention.key_length_swa", 256),
            kv_uint32("a.attention.value_length_swa", 128),
            kv_uint32("a.block_count", 2),
        ],
    )
    meta = read_model_metadata(model)
    assert meta is not None
    assert (meta.head_count_kv, meta.head_count_kv_layers) == (None, (8, 1))
    assert meta.sliding_window_pattern == (True, False)
    assert (meta.sliding_window, meta.shared_kv_layers) == (512, 3)
    assert (meta.key_length_swa, meta.value_length_swa, meta.block_count) == (256, 128, 2)


def test_an_array_of_another_type_is_skipped_exactly(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "m.gguf",
        [
            kv_string("general.architecture", "a"),
            kv_string_array("a.attention.sliding_window_pattern", ["x", "yy"]),
            kv_uint32("a.block_count", 2),
        ],
    )
    meta = read_model_metadata(model)
    assert meta is not None
    assert (meta.sliding_window_pattern, meta.block_count) == (None, 2)
