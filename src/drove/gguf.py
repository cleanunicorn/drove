"""Minimal GGUF metadata reader.

Only enough of the format to answer questions drove needs before starting a
backend. Adding the full ``gguf`` package as a dependency would pull in numpy
for a handful of header fields.

Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""

from __future__ import annotations

import logging
import mmap
import re
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_MAGIC = b"GGUF"
_MIN_VERSION = 2  # v1 sized its counts differently and predates every model we serve

# Metadata value types, mapped to their fixed width in bytes.
_FIXED_WIDTHS = {
    0: 1,  # uint8
    1: 1,  # int8
    2: 2,  # uint16
    3: 2,  # int16
    4: 4,  # uint32
    5: 4,  # int32
    6: 4,  # float32
    7: 1,  # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}
_TYPE_STRING = 8
_TYPE_ARRAY = 9

#: Key suffix every sliding-window architecture sets (gemma3.attention.sliding_window,
#: phi3.attention.sliding_window, …).
_SLIDING_WINDOW_SUFFIX = ".attention.sliding_window"

#: Key suffix for the training context length (llama.context_length, qwen3.context_length, …).
_CONTEXT_LENGTH_SUFFIX = ".context_length"
_BLOCK_COUNT_SUFFIX = ".block_count"
_EXPERT_COUNT_SUFFIX = ".expert_count"
_EXPERT_USED_COUNT_SUFFIX = ".expert_used_count"

#: Tensor name fragment identifying per-layer n-gram embeddings (e.g. Qwen4 Engram).
_PLE_TENSOR_MARKER = "per_layer_token_embd"

#: Default tensor-data alignment when ``general.alignment`` is absent.
_DEFAULT_ALIGNMENT = 32

#: Split GGUF shard name: <stem>-00001-of-00002.gguf
_GGUF_SHARD_RE = re.compile(r"^(?P<stem>.+)-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)

#: String keys read by ``read_model_metadata``.
_METADATA_STRING_KEYS = frozenset(
    {"general.architecture", "general.name", "tokenizer.chat_template"}
)


class _MalformedGGUF(Exception):
    """The file is not a GGUF file, or its header does not parse."""


class _Cursor:
    """Sequential reader over a memory-mapped GGUF header."""

    def __init__(self, buf: mmap.mmap | bytes) -> None:
        self._buf = buf
        self._off = 0
        self._len = len(buf)

    def _take(self, n: int) -> int:
        start = self._off
        if start + n > self._len:
            raise _MalformedGGUF("truncated header")
        self._off += n
        return start

    def u32(self) -> int:
        off = self._take(4)
        return int(struct.unpack_from("<I", self._buf, off)[0])

    def u64(self) -> int:
        off = self._take(8)
        return int(struct.unpack_from("<Q", self._buf, off)[0])

    def string(self) -> str:
        length = self.u64()
        off = self._take(length)
        return bytes(self._buf[off : off + length]).decode("utf-8", errors="replace")

    def skip(self, n: int) -> None:
        self._take(n)

    @property
    def pos(self) -> int:
        return self._off

    @property
    def size(self) -> int:
        return self._len

    def read_int(self, value_type: int) -> int | None:
        """Read an integer value, or None if this type is not an integer."""
        formats = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
        fmt = formats.get(value_type)
        if fmt is None:
            self.skip_value(value_type)
            return None
        off = self._take(_FIXED_WIDTHS[value_type])
        return int(struct.unpack_from(fmt, self._buf, off)[0])

    def skip_value(self, value_type: int) -> None:
        width = _FIXED_WIDTHS.get(value_type)
        if width is not None:
            self.skip(width)
            return
        if value_type == _TYPE_STRING:
            self.skip(self.u64())
            return
        if value_type == _TYPE_ARRAY:
            item_type = self.u32()
            count = self.u64()
            item_width = _FIXED_WIDTHS.get(item_type)
            if item_width is not None:
                self.skip(item_width * count)
                return
            if item_type == _TYPE_STRING:
                # Tokenizer vocabularies live here; skipping each length is the
                # only way past them, but the keys we want come earlier.
                for _ in range(count):
                    self.skip(self.u64())
                return
            raise _MalformedGGUF(f"unsupported array element type {item_type}")
        raise _MalformedGGUF(f"unsupported value type {value_type}")


def uses_sliding_window_attention(model_path: Path) -> bool | None:
    """Return whether a GGUF model uses sliding-window attention.

    Returns None when the file cannot be inspected (missing, not GGUF, or a
    header this reader does not understand), so callers can tell "no" apart
    from "unknown".
    """
    try:
        with model_path.open("rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                return _scan_for_sliding_window(buf)
    except (OSError, ValueError, _MalformedGGUF) as e:
        logger.debug("Could not read GGUF metadata from %s: %s", model_path, e)
        return None


def _open_header(buf: mmap.mmap | bytes) -> tuple[_Cursor, int]:
    """Validate the GGUF preamble and return (cursor at metadata KV count, tensor count)."""
    cur = _Cursor(buf)
    if bytes(buf[:4]) != _MAGIC:
        raise _MalformedGGUF("missing GGUF magic")
    cur.skip(4)
    version = cur.u32()
    if version < _MIN_VERSION:
        raise _MalformedGGUF(f"unsupported GGUF version {version}")
    tensor_count = cur.u64()
    return cur, tensor_count


def _scan_for_sliding_window(buf: mmap.mmap | bytes) -> bool | None:
    cur, _ = _open_header(buf)
    kv_count = cur.u64()

    for _ in range(kv_count):
        key = cur.string()
        value_type = cur.u32()
        if key.endswith(_SLIDING_WINDOW_SUFFIX):
            window = cur.read_int(value_type)
            # A declared window of 0 means the architecture has the key but
            # keeps full attention.
            return bool(window)
        cur.skip_value(value_type)
    return False


def _scan_tensors_for_ple(cur: _Cursor, tensor_count: int, alignment: int) -> tuple[bool, int]:
    """Return (has PLE/Engram tensor, bytes those tensors occupy in this file).

    Tensor sizes come from the gap between consecutive data offsets (the last
    tensor runs to end of file), so no per-quantization block-size table is
    needed; alignment padding is counted with the tensor before it.
    """
    entries: list[tuple[int, bool]] = []
    for _ in range(tensor_count):
        name = cur.string()
        n_dims = cur.u32()
        cur.skip(n_dims * 8 + 4)  # dims (n_dims * uint64) + ggml_type (uint32)
        entries.append((cur.u64(), _PLE_TENSOR_MARKER in name))
    if not any(is_ple for _, is_ple in entries):
        return False, 0

    data_start = -(-cur.pos // alignment) * alignment
    data_len = max(0, cur.size - data_start)
    entries.sort()
    ple_bytes = 0
    for i, (offset, is_ple) in enumerate(entries):
        if not is_ple:
            continue
        end = entries[i + 1][0] if i + 1 < len(entries) else data_len
        ple_bytes += max(0, min(end, data_len) - offset)
    return True, ple_bytes


@dataclass(frozen=True)
class ModelMetadata:
    """The GGUF header fields drove uses to describe and tune a model."""

    architecture: str | None = None
    name: str | None = None
    context_length: int | None = None
    chat_template: str | None = None
    block_count: int | None = None
    expert_count: int | None = None
    expert_used_count: int | None = None
    has_ple: bool = False
    #: Bytes the PLE/Engram tensors occupy inside this file (0 when absent).
    ple_bytes: int = 0

    @property
    def is_moe(self) -> bool:
        """True when the GGUF declares routed Mixture-of-Experts weights."""
        return bool(self.expert_count and self.expert_count > 0)


def read_model_metadata(model_path: Path) -> ModelMetadata | None:
    """Return the architecture, display name, context, MoE, and PLE metadata.

    Returns None when the file cannot be inspected, like
    ``uses_sliding_window_attention``.
    """
    try:
        with model_path.open("rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                return _scan_model_metadata(buf)
    except (OSError, ValueError, _MalformedGGUF) as e:
        logger.debug("Could not read GGUF metadata from %s: %s", model_path, e)
        return None


def _pick_arch_int(values: dict[str, int], arch: str | None) -> int | None:
    val = values.get(arch) if arch else None
    if val is None and len(values) == 1:
        val = next(iter(values.values()))
    return val


def _scan_model_metadata(buf: mmap.mmap | bytes) -> ModelMetadata:
    cur, tensor_count = _open_header(buf)
    kv_count = cur.u64()

    strings: dict[str, str] = {}
    context_lengths: dict[str, int] = {}
    block_counts: dict[str, int] = {}
    expert_counts: dict[str, int] = {}
    expert_used_counts: dict[str, int] = {}
    alignment = _DEFAULT_ALIGNMENT
    for _ in range(kv_count):
        key = cur.string()
        value_type = cur.u32()
        if key in _METADATA_STRING_KEYS and value_type == _TYPE_STRING:
            strings[key] = cur.string()
        elif key.endswith(_CONTEXT_LENGTH_SUFFIX):
            value = cur.read_int(value_type)
            if value:
                context_lengths[key.removesuffix(_CONTEXT_LENGTH_SUFFIX)] = value
        elif key.endswith(_BLOCK_COUNT_SUFFIX):
            value = cur.read_int(value_type)
            if value:
                block_counts[key.removesuffix(_BLOCK_COUNT_SUFFIX)] = value
        elif key.endswith(_EXPERT_COUNT_SUFFIX):
            value = cur.read_int(value_type)
            if value:
                expert_counts[key.removesuffix(_EXPERT_COUNT_SUFFIX)] = value
        elif key.endswith(_EXPERT_USED_COUNT_SUFFIX):
            value = cur.read_int(value_type)
            if value:
                expert_used_counts[key.removesuffix(_EXPERT_USED_COUNT_SUFFIX)] = value
        elif key == "general.alignment":
            value = cur.read_int(value_type)
            if value and value > 0:
                alignment = value
        else:
            cur.skip_value(value_type)

    has_ple, ple_bytes = False, 0
    if tensor_count > 0:
        try:
            has_ple, ple_bytes = _scan_tensors_for_ple(cur, tensor_count, alignment)
        except _MalformedGGUF:
            has_ple, ple_bytes = False, 0

    arch = strings.get("general.architecture")
    return ModelMetadata(
        architecture=arch,
        name=strings.get("general.name"),
        context_length=_pick_arch_int(context_lengths, arch),
        chat_template=strings.get("tokenizer.chat_template"),
        block_count=_pick_arch_int(block_counts, arch),
        expert_count=_pick_arch_int(expert_counts, arch),
        expert_used_count=_pick_arch_int(expert_used_counts, arch),
        has_ple=has_ple,
        ple_bytes=ple_bytes,
    )


@dataclass(frozen=True)
class GGUFModelProfile:
    """Combined metadata and shard-size breakdown for a GGUF model on disk."""

    metadata: ModelMetadata
    total_bytes: int
    ple_bytes: int = 0
    has_ple: bool = False

    @property
    def is_moe(self) -> bool:
        return self.metadata.is_moe

    @property
    def active_weight_bytes(self) -> int:
        """Weight bytes excluding PLE/Engram tensors, which can stream lazily."""
        return max(0, self.total_bytes - self.ple_bytes)


def gguf_shard_paths(model_path: Path) -> list[Path]:
    """Return the model file followed by any sibling split GGUF shards."""
    shards: list[Path] = [model_path]
    match = _GGUF_SHARD_RE.match(model_path.name)
    if match:
        stem = match.group("stem")
        try:
            siblings = sorted(
                f
                for f in model_path.parent.iterdir()
                if f.is_file()
                and f != model_path
                and (m := _GGUF_SHARD_RE.match(f.name))
                and m.group("stem") == stem
            )
            shards.extend(siblings)
        except OSError:
            pass
    return shards


def inspect_gguf_model(
    model_path: Path, *, ple_paths: Iterable[Path] = ()
) -> GGUFModelProfile | None:
    """Inspect a GGUF model, its split shards, and any configured ``--ple`` files."""
    meta = read_model_metadata(model_path)
    if meta is None:
        return None

    shards = gguf_shard_paths(model_path)
    total_bytes = 0
    ple_bytes = 0
    has_ple = False

    for shard in shards:
        try:
            size = shard.stat().st_size
        except OSError:
            continue
        total_bytes += size
        shard_meta = meta if shard == model_path else read_model_metadata(shard)
        if shard_meta is not None and shard_meta.has_ple:
            has_ple = True
            ple_bytes += shard_meta.ple_bytes

    seen = {s.resolve() for s in shards if s.exists()}
    for ple_path in ple_paths:
        if not ple_path.is_file():
            continue
        try:
            resolved = ple_path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            size = ple_path.stat().st_size
        except OSError:
            continue
        has_ple = True
        total_bytes += size
        ple_bytes += size

    return GGUFModelProfile(
        metadata=meta,
        total_bytes=total_bytes,
        ple_bytes=ple_bytes,
        has_ple=has_ple,
    )
