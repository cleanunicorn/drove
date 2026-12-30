"""Tests for the minimal GGUF metadata reader."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from drove import gguf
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


def test_reads_routed_expert_bytes_and_nextn_mtp_layers(tmp_path: Path) -> None:
    # attn: 0..512, shared expert: 512..1024, routed experts: 1024..5120 (4096 B),
    # PLE table: 5120..7168 (2048 B).
    model = write_gguf(
        tmp_path / "qwen4.gguf",
        [
            _kv_string("general.architecture", "qwen4exp"),
            _kv_uint32("qwen4exp.block_count", 41),
            _kv_uint32("qwen4exp.expert_count", 256),
            _kv_uint32("qwen4exp.expert_used_count", 8),
            _kv_uint32("qwen4exp.nextn_predict_layers", 1),
        ],
        tensors=[
            _tensor_info("blk.0.attn_qkv.weight", offset=0),
            _tensor_info("blk.0.ffn_gate_shexp.weight", offset=512),
            _tensor_info("blk.0.ffn_gate_exps.weight", offset=1024),
            _tensor_info("per_layer_token_embd.weight", offset=5120),
        ],
        data_bytes=7168,
    )
    meta = read_model_metadata(model)
    assert meta is not None
    assert meta.has_mtp is True
    assert meta.nextn_predict_layers == 1
    assert meta.expert_bytes == 4096
    assert meta.ple_bytes == 2048

    mmproj = tmp_path / "mmproj-BF16.gguf"
    mmproj.write_bytes(b"\x00" * 1000)
    profile = inspect_gguf_model(model, mmproj_path=mmproj)
    assert profile is not None
    assert profile.has_mtp is True
    assert profile.expert_bytes == 4096
    assert profile.routed_expert_bytes == 4096
    assert profile.mmproj_bytes == 1000
    assert profile.ple_bytes == 2048
    # Non-expert active bytes include the header + attention + shared experts + mmproj.
    assert profile.non_expert_bytes == profile.active_weight_bytes - 4096


def test_gguf_inspection_enforces_models_dir_containment_for_shards_mmproj_and_ple(
    tmp_path: Path,
) -> None:
    from drove.gguf import gguf_shard_paths

    models_dir = tmp_path / "models"
    model_dir = models_dir / "qwen"
    shared_dir = models_dir / "shared"
    outside_dir = tmp_path / "outside"
    for d in (model_dir, shared_dir, outside_dir):
        d.mkdir(parents=True)

    shard1 = write_gguf(
        model_dir / "qwen-00001-of-00002.gguf",
        [_kv_string("general.architecture", "qwen4moe")],
        tensors=[_tensor_info("blk.0.attn_qkv.weight")],
        data_bytes=1024,
    )
    outside_shard = write_gguf(
        outside_dir / "qwen-00002-of-00002.gguf",
        [_kv_string("general.architecture", "qwen4moe")],
        tensors=[_tensor_info("per_layer_token_embd.weight")],
        data_bytes=4096,
    )
    (model_dir / "qwen-00002-of-00002.gguf").symlink_to(outside_shard)
    assert gguf_shard_paths(shard1, models_dir=models_dir) == [shard1]

    shared_ple = shared_dir / "engram.gguf"
    shared_ple.write_bytes(b"\x00" * 2048)
    profile = inspect_gguf_model(shard1, ple_paths=[shared_ple], models_dir=models_dir)
    assert profile is not None and profile.ple_bytes == 2048

    outside_file = outside_dir / "secret.gguf"
    outside_file.write_bytes(b"\x00" * 512)
    outward_link = model_dir / "escape.gguf"
    outward_link.symlink_to(outside_file)

    with pytest.raises(ValueError, match="resolves outside"):
        inspect_gguf_model(shard1, ple_paths=[outside_file], models_dir=models_dir)
    with pytest.raises(ValueError, match="resolves outside"):
        inspect_gguf_model(shard1, ple_paths=[outward_link], models_dir=models_dir)
    with pytest.raises(ValueError, match="resolves outside"):
        inspect_gguf_model(shard1, mmproj_path=outward_link, models_dir=models_dir)


def test_inspect_gguf_model_drops_per_block_plan_when_a_shard_is_unreadable(
    tmp_path: Path,
) -> None:
    shard1 = write_gguf(
        tmp_path / "moe-00001-of-00002.gguf",
        [
            _kv_string("general.architecture", "qwen4moe"),
            _kv_uint32("qwen4moe.block_count", 2),
            _kv_uint32("qwen4moe.expert_count", 64),
        ],
        tensors=[_tensor_info("blk.0.ffn_gate_chexps.weight")],
        data_bytes=4096,
    )
    readable = inspect_gguf_model(shard1)
    assert readable is not None
    assert readable.expert_bytes == 4096  # chunked experts count as routed experts
    assert readable.expert_block_bytes == ((0, 4096),)

    (tmp_path / "moe-00002-of-00002.gguf").write_bytes(b"not a gguf file")
    profile = inspect_gguf_model(shard1)
    assert profile is not None
    # A partial per-block table could under-offload; fall back to the estimate.
    assert profile.expert_block_bytes == ()
    assert profile.expert_bytes == 0
    assert profile.routed_expert_bytes == int(profile.active_weight_bytes * 0.80)


# ── Shared header scans ──────────────────────────────────────────────────────


@pytest.fixture
def scans(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record each header scan, starting from an empty cache."""
    gguf._headers.clear()
    calls: list[bool] = []
    scan = gguf._scan_header

    def spy(buf, *, window_only=False):  # type: ignore[no-untyped-def]
        calls.append(window_only)
        return scan(buf, window_only=window_only)

    monkeypatch.setattr(gguf, "_scan_header", spy)
    return calls


def _named(path: Path, name: str, window: int = 512) -> Path:
    return write_gguf(
        path, [_kv_string("general.name", name), _kv_uint32("a.attention.sliding_window", window)]
    )


def test_metadata_and_window_checks_share_a_scan_until_the_file_changes(
    tmp_path: Path, scans: list[bool]
) -> None:
    model = _named(tmp_path / "m.gguf", "old")
    assert uses_sliding_window_attention(model) is True
    meta = read_model_metadata(model)
    assert meta is not None and meta.name == "old"
    assert len(scans) == 1

    # A same-size replacement can preserve the timestamp.
    st = model.stat()
    other = _named(tmp_path / "other", "new", window=0)
    os.utime(other, ns=(st.st_atime_ns, st.st_mtime_ns))
    other.replace(model)
    meta = read_model_metadata(model)
    assert meta is not None and meta.name == "new"
    assert uses_sliding_window_attention(model) is False
    assert len(scans) == 2


@pytest.mark.parametrize("count", [8, 9, 12])
def test_split_model_keeps_the_first_header(tmp_path: Path, scans: list[bool], count: int) -> None:
    shards = [
        _named(tmp_path / f"model-{i:05}-of-{count:05}.gguf", "m", window=512 if i == 1 else 0)
        for i in range(1, count + 1)
    ]
    profile = inspect_gguf_model(shards[0])
    assert profile is not None
    assert profile.total_bytes == sum(p.stat().st_size for p in shards)
    assert uses_sliding_window_attention(shards[0]) is True
    if count == 8:
        # A model that fits in the cache can reuse every shard on a second lookup.
        assert inspect_gguf_model(shards[0]) == profile
    assert len(scans) == count


def test_early_window_survives_a_truncated_header_and_is_not_cached(
    tmp_path: Path, scans: list[bool]
) -> None:
    model = write_gguf(tmp_path / "m.gguf", [_kv_uint32("a.attention.sliding_window", 128), b""])
    model.write_bytes(model.read_bytes()[:-32])
    assert read_model_metadata(model) is None
    assert uses_sliding_window_attention(model) is True
    assert not gguf._headers


@pytest.mark.parametrize("lengths", [[3], [2**64 - 1, 0], [2**63]])
def test_string_array_past_the_end_is_malformed(tmp_path: Path, lengths: list[int]) -> None:
    body = struct.pack("<IIQ", T_ARRAY, T_STRING, 4) + b"".join(
        struct.pack("<Q", n) for n in lengths
    )
    path = tmp_path / "m.gguf"
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + _key("tokens") + body)
    assert read_model_metadata(path) is None
    assert uses_sliding_window_attention(path) is None
