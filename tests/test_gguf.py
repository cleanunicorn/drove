"""Tests for the minimal GGUF metadata reader."""

from __future__ import annotations

import struct
from pathlib import Path

from drove.gguf import (
    GGUFModelProfile,
    ModelMetadata,
    inspect_gguf_model,
    read_model_metadata,
    uses_sliding_window_attention,
)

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


def _tensor_info(
    name: str, dims: tuple[int, ...] = (128, 128), ggml_type: int = 0, offset: int = 0
) -> bytes:
    body = _str(name) + struct.pack("<I", len(dims))
    body += b"".join(struct.pack("<Q", d) for d in dims)
    body += struct.pack("<IQ", ggml_type, offset)
    return body


def write_gguf(
    path: Path,
    entries: list[bytes],
    *,
    tensors: list[bytes] | None = None,
    data_bytes: int = 0,
    version: int = 3,
    magic: bytes = b"GGUF",
) -> Path:
    """Write a GGUF header; with *data_bytes*, pad to 32-byte alignment and add tensor data."""
    tensor_list = tensors or []
    counts = struct.pack("<Q", len(tensor_list)) + struct.pack("<Q", len(entries))
    header = magic + struct.pack("<I", version) + counts
    body = header + b"".join(entries) + b"".join(tensor_list)
    if data_bytes:
        body += b"\x00" * (-len(body) % 32) + b"\x01" * data_bytes
    else:
        body += b"\x00" * 32
    path.write_bytes(body)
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


def test_reads_moe_counts_and_ple_tensor_from_gguf(tmp_path: Path) -> None:
    model = write_gguf(
        tmp_path / "qwen4.gguf",
        [
            _kv_string("general.architecture", "qwen4moe"),
            _kv_uint32("qwen4moe.block_count", 40),
            _kv_uint32("qwen4moe.expert_count", 256),
            _kv_uint32("qwen4moe.expert_used_count", 8),
        ],
        tensors=[
            _tensor_info("token_embd.weight"),
            _tensor_info("per_layer_token_embd.weight"),
        ],
    )
    meta = read_model_metadata(model)
    assert meta is not None
    assert meta.is_moe is True
    assert meta.block_count == 40
    assert meta.expert_count == 256
    assert meta.expert_used_count == 8
    assert meta.has_ple is True


def test_inspect_gguf_model_detects_split_engram_shard(tmp_path: Path) -> None:
    shard1 = write_gguf(
        tmp_path / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        [
            _kv_string("general.architecture", "qwen4moe"),
            _kv_uint32("qwen4moe.block_count", 40),
            _kv_uint32("qwen4moe.expert_count", 256),
            _kv_uint32("qwen4moe.expert_used_count", 8),
        ],
        tensors=[_tensor_info("blk.0.ffn_gate_exps.weight")],
        data_bytes=4096,
    )
    shard2 = write_gguf(
        tmp_path / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        [_kv_string("general.architecture", "qwen4moe")],
        tensors=[_tensor_info("per_layer_token_embd.weight")],
        data_bytes=8192,
    )

    profile = inspect_gguf_model(shard1)
    assert isinstance(profile, GGUFModelProfile)
    assert profile.is_moe is True
    assert profile.has_ple is True
    assert profile.ple_bytes == 8192  # the Engram tensor's data, not the shard header
    assert profile.total_bytes == shard1.stat().st_size + shard2.stat().st_size
    assert profile.active_weight_bytes == profile.total_bytes - 8192


def test_inspect_gguf_model_measures_engram_inside_the_main_file(tmp_path: Path) -> None:
    # Expert tensor: offsets 0..1024 (+ padding to 1056); Engram table: 1056..end.
    model = write_gguf(
        tmp_path / "qwen4.gguf",
        [
            _kv_string("general.architecture", "qwen4moe"),
            _kv_uint32("qwen4moe.expert_count", 256),
        ],
        tensors=[
            _tensor_info("per_layer_token_embd.weight", offset=1056),
            _tensor_info("blk.0.ffn_gate_exps.weight", offset=0),
        ],
        data_bytes=1056 + 20000,
    )
    profile = inspect_gguf_model(model)
    assert profile is not None
    assert profile.has_ple is True
    assert profile.ple_bytes == 20000
    assert profile.active_weight_bytes == profile.total_bytes - 20000


def test_inspect_gguf_model_honours_general_alignment(tmp_path: Path) -> None:
    header_only = write_gguf(
        tmp_path / "probe.gguf",
        [_kv_uint32("general.alignment", 64)],
        tensors=[_tensor_info("per_layer_token_embd.weight")],
    )
    header_len = header_only.stat().st_size - 32
    data_start = header_len + (-header_len % 64)
    model = tmp_path / "aligned.gguf"
    model.write_bytes(
        header_only.read_bytes()[:header_len] + b"\x00" * (data_start - header_len) + b"\x01" * 500
    )
    profile = inspect_gguf_model(model)
    assert profile is not None
    assert profile.ple_bytes == 500


def test_inspect_gguf_model_ignores_non_positive_general_alignment(tmp_path: Path) -> None:
    t_int32 = 5
    bad_align = _str("general.alignment") + struct.pack("<Ii", t_int32, -1)
    model = write_gguf(
        tmp_path / "bad_align.gguf",
        [bad_align],
        tensors=[_tensor_info("per_layer_token_embd.weight")],
        data_bytes=500,
    )
    profile = inspect_gguf_model(model)
    assert profile is not None
    assert profile.ple_bytes == 500
