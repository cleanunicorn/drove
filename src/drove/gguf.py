"""Minimal GGUF metadata reader.

Only enough of the format to answer questions drove needs before starting a
backend. Adding the full ``gguf`` package as a dependency would pull in numpy
for a handful of header fields.

Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""

from __future__ import annotations

import logging
import mmap
import os
import re
import struct
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import BinaryIO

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

#: Per-architecture scalar fields used for model description and tuning.
_ARCH_INT_SUFFIXES = (
    ".context_length",
    ".block_count",
    ".expert_count",
    ".expert_used_count",
    ".nextn_predict_layers",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
)

#: Tensor name fragment identifying per-layer n-gram embeddings (e.g. Qwen4 Engram).
_PLE_TENSOR_MARKER = "per_layer_token_embd"
#: Tensor name fragment identifying routed MoE expert weights (--cpu-moe / --n-cpu-moe).
# Routed expert tensors: ``ffn_{up,down,gate}_exps`` and chunked ``*_chexps``
# (shared experts are ``*_shexp`` and stay on the GPU).
_EXPERT_TENSOR_MARKERS = ("_exps", "_chexps")

#: Default tensor-data alignment when ``general.alignment`` is absent.
_DEFAULT_ALIGNMENT = 32

#: Split GGUF shard name: <stem>-00001-of-00002.gguf
_GGUF_SHARD_RE = re.compile(r"^(?P<stem>.+)-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
#: Transformer block tensor prefix: blk.<index>.<rest>
_BLOCK_TENSOR_RE = re.compile(r"^blk\.(?P<idx>\d+)\.")

#: String keys read by ``read_model_metadata``.
_METADATA_STRING_KEYS = frozenset(
    {"general.architecture", "general.name", "tokenizer.chat_template"}
)


_unpack_u64 = struct.Struct("<Q").unpack_from


class _MalformedGGUF(Exception):
    """The file is not a GGUF file, or its header does not parse."""


@dataclass(frozen=True)
class _Header:
    """The key/value metadata one scan collects, and where the tensor table starts."""

    tensor_count: int
    tensor_offset: int
    strings: dict[str, str]
    integers: dict[str, int]
    sliding_window: bool


# Tuning and the prompt-cache check ask about the same file independently.
# Keep successful scans only, keyed by file revision so a replaced file is reread.
_HEADER_CACHE_SIZE = 8
type _FileRevision = tuple[int, int, int, int, int]
_headers: OrderedDict[_FileRevision, _Header] = OrderedDict()
_headers_lock = Lock()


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
                self._skip_strings(count)
                return
            raise _MalformedGGUF(f"unsupported array element type {item_type}")
        raise _MalformedGGUF(f"unsupported value type {value_type}")

    def _skip_strings(self, count: int) -> None:
        """Walk past a string array, whose lengths are only known one by one.

        Vocabularies hold hundreds of thousands of tokens and dominate the scan,
        so this keeps the offset local instead of calling u64() and skip().
        """
        buf, pos, last = self._buf, self._off, self._len - 8
        for _ in range(count):
            if pos > last:
                raise _MalformedGGUF("truncated header")
            pos += 8 + _unpack_u64(buf, pos)[0]
        self.skip(pos - self._off)


def _file_revision(source: BinaryIO) -> _FileRevision:
    st = os.fstat(source.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _read_header(source: BinaryIO, buf: mmap.mmap, *, cache: bool = True) -> _Header:
    """Scan the metadata once, sharing the result between callers."""
    revision = _file_revision(source)
    with _headers_lock:
        if revision in _headers:
            _headers.move_to_end(revision)
            return _headers[revision]
    header = _scan_header(buf)
    # Do not keep a scan of a file that was being written.
    if cache and _file_revision(source) == revision:
        with _headers_lock:
            _headers[revision] = header
            if len(_headers) > _HEADER_CACHE_SIZE:
                _headers.popitem(last=False)
    return header


def uses_sliding_window_attention(model_path: Path) -> bool | None:
    """Return whether a GGUF model uses sliding-window attention.

    Returns None when the file cannot be inspected (missing, not GGUF, or a
    header this reader does not understand), so callers can tell "no" apart
    from "unknown".
    """
    try:
        with model_path.open("rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                try:
                    return _read_header(f, buf).sliding_window
                except _MalformedGGUF:
                    # The answer is usable even if a later record is not.
                    return _scan_header(buf, window_only=True).sliding_window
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


def _scan_header(buf: mmap.mmap | bytes, *, window_only: bool = False) -> _Header:
    """Read every key drove uses; *window_only* stops at the sliding-window key."""
    cur, tensors = _open_header(buf)
    count = cur.u64()
    strings: dict[str, str] = {}
    integers: dict[str, int] = {}
    window = None
    for _ in range(count):
        key, kind = cur.string(), cur.u32()
        if window is None and key.endswith(_SLIDING_WINDOW_SUFFIX):
            window = bool(cur.read_int(kind))
            if window_only:
                break
        elif not window_only and key in _METADATA_STRING_KEYS and kind == _TYPE_STRING:
            strings[key] = cur.string()
        elif not window_only and (key.endswith(_ARCH_INT_SUFFIXES) or key == "general.alignment"):
            value = cur.read_int(kind)
            if value and value > 0:
                integers[key] = value
        else:
            cur.skip_value(kind)
    return _Header(
        tensor_count=tensors,
        tensor_offset=cur.pos,
        strings=strings,
        integers=integers,
        sliding_window=bool(window),
    )


def _scan_tensors(
    cur: _Cursor, tensor_count: int, alignment: int
) -> tuple[bool, int, int, tuple[tuple[int, int], ...]]:
    """Return (has_ple, ple_bytes, expert_bytes, per-block expert bytes) in this file.

    Tensor sizes come from the gap between consecutive data offsets (the last
    tensor runs to end of file), so no per-quantization block-size table is
    needed; alignment padding is counted with the tensor before it.
    """
    entries: list[tuple[int, bool, bool, int]] = []
    for _ in range(tensor_count):
        name = cur.string()
        n_dims = cur.u32()
        cur.skip(n_dims * 8 + 4)  # dims (n_dims * uint64) + ggml_type (uint32)
        is_ple = _PLE_TENSOR_MARKER in name
        is_exp = not is_ple and any(marker in name for marker in _EXPERT_TENSOR_MARKERS)
        blk_idx = -1
        if is_exp and (m := _BLOCK_TENSOR_RE.match(name)) is not None:
            blk_idx = int(m.group("idx"))
        entries.append((cur.u64(), is_ple, is_exp, blk_idx))
    has_ple = any(is_ple for _, is_ple, _, _ in entries)
    if not has_ple and not any(is_exp for _, _, is_exp, _ in entries):
        return False, 0, 0, ()

    data_start = -(-cur.pos // alignment) * alignment
    data_len = max(0, cur.size - data_start)
    entries.sort()
    ple_bytes = 0
    expert_bytes = 0
    per_block: dict[int, int] = {}
    for i, (offset, is_ple, is_exp, blk_idx) in enumerate(entries):
        if not is_ple and not is_exp:
            continue
        end = entries[i + 1][0] if i + 1 < len(entries) else data_len
        span = max(0, min(end, data_len) - offset)
        if is_ple:
            ple_bytes += span
        else:
            expert_bytes += span
            if blk_idx >= 0:
                per_block[blk_idx] = per_block.get(blk_idx, 0) + span
    return has_ple, ple_bytes, expert_bytes, tuple(sorted(per_block.items()))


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
    #: Bytes routed MoE expert tensors (``*_exps*``) occupy inside this file (0 when absent).
    expert_bytes: int = 0
    #: Sorted ``(block_index, routed_expert_bytes)`` pairs inside this file.
    expert_block_bytes: tuple[tuple[int, int], ...] = ()
    #: Embedded Multi-Token Prediction layer count (``<arch>.nextn_predict_layers``).
    nextn_predict_layers: int | None = None
    embedding_length: int | None = None
    head_count: int | None = None
    head_count_kv: int | None = None
    key_length: int | None = None
    value_length: int | None = None

    @property
    def is_moe(self) -> bool:
        """True when the GGUF declares routed Mixture-of-Experts weights."""
        return bool(self.expert_count and self.expert_count > 0)

    @property
    def has_mtp(self) -> bool:
        """True when the GGUF embeds Multi-Token Prediction (NextN) layers."""
        return bool(self.nextn_predict_layers and self.nextn_predict_layers > 0)


def read_model_metadata(model_path: Path, *, cache: bool = True) -> ModelMetadata | None:
    """Return the architecture, display name, context, MoE, and PLE metadata.

    Returns None when the file cannot be inspected, like
    ``uses_sliding_window_attention``.
    """
    try:
        with model_path.open("rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                header = _read_header(f, buf, cache=cache)
                cur = _Cursor(buf)
                cur.skip(header.tensor_offset)
                return _metadata_from_header(cur, header)
    except (OSError, ValueError, _MalformedGGUF) as e:
        logger.debug("Could not read GGUF metadata from %s: %s", model_path, e)
        return None


def _pick_arch_int(values: dict[str, int], arch: str | None) -> int | None:
    val = values.get(arch) if arch else None
    if val is None and len(values) == 1:
        val = next(iter(values.values()))
    return val


def _metadata_from_header(cur: _Cursor, header: _Header) -> ModelMetadata:
    """Resolve architecture-specific fields and size the tensors at *cur*."""
    tensor_count, strings, values = header.tensor_count, header.strings, header.integers
    integers: dict[str, dict[str, int]] = {suffix: {} for suffix in _ARCH_INT_SUFFIXES}
    for key, value in values.items():
        if key.endswith(_ARCH_INT_SUFFIXES):
            suffix = next(s for s in _ARCH_INT_SUFFIXES if key.endswith(s))
            integers[suffix][key.removesuffix(suffix)] = value
    alignment = values.get("general.alignment", _DEFAULT_ALIGNMENT)

    has_ple, ple_bytes, expert_bytes = False, 0, 0
    expert_block_bytes: tuple[tuple[int, int], ...] = ()
    if tensor_count > 0:
        try:
            has_ple, ple_bytes, expert_bytes, expert_block_bytes = _scan_tensors(
                cur, tensor_count, alignment
            )
        except _MalformedGGUF:
            has_ple, ple_bytes, expert_bytes, expert_block_bytes = False, 0, 0, ()

    arch = strings.get("general.architecture")
    return ModelMetadata(
        architecture=arch,
        name=strings.get("general.name"),
        context_length=_pick_arch_int(integers[".context_length"], arch),
        chat_template=strings.get("tokenizer.chat_template"),
        block_count=_pick_arch_int(integers[".block_count"], arch),
        expert_count=_pick_arch_int(integers[".expert_count"], arch),
        expert_used_count=_pick_arch_int(integers[".expert_used_count"], arch),
        embedding_length=_pick_arch_int(integers[".embedding_length"], arch),
        head_count=_pick_arch_int(integers[".attention.head_count"], arch),
        head_count_kv=_pick_arch_int(integers[".attention.head_count_kv"], arch),
        key_length=_pick_arch_int(integers[".attention.key_length"], arch),
        value_length=_pick_arch_int(integers[".attention.value_length"], arch),
        has_ple=has_ple,
        ple_bytes=ple_bytes,
        expert_bytes=expert_bytes,
        expert_block_bytes=expert_block_bytes,
        nextn_predict_layers=_pick_arch_int(integers[".nextn_predict_layers"], arch),
    )


@dataclass(frozen=True)
class GGUFModelProfile:
    """Combined metadata and shard-size breakdown for a GGUF model on disk."""

    metadata: ModelMetadata
    total_bytes: int
    ple_bytes: int = 0
    has_ple: bool = False
    expert_bytes: int = 0
    mmproj_bytes: int = 0
    expert_block_bytes: tuple[tuple[int, int], ...] = ()

    @property
    def is_moe(self) -> bool:
        return self.metadata.is_moe

    @property
    def has_mtp(self) -> bool:
        return self.metadata.has_mtp

    @property
    def active_weight_bytes(self) -> int:
        """Weight bytes excluding PLE/Engram tensors, which can stream lazily."""
        return max(0, self.total_bytes - self.ple_bytes)

    @property
    def routed_expert_bytes(self) -> int:
        """Bytes occupied by routed MoE expert tensors (estimated at 80% when unscanned)."""
        if not self.is_moe:
            return 0
        core_active = max(0, self.active_weight_bytes - self.mmproj_bytes)
        if self.expert_bytes > 0:
            return min(self.expert_bytes, core_active)
        return int(core_active * 0.80)

    @property
    def non_expert_bytes(self) -> int:
        """Active weight bytes that stay on GPU during MoE expert offloading (incl. mmproj)."""
        return max(0, self.active_weight_bytes - self.routed_expert_bytes)


def _is_within_root(root: Path, candidate: Path) -> bool:
    """True when *candidate* resolves (following symlinks) strictly inside *root*.

    Mirrors ``model_store.is_within``; duplicated because model_store imports this module.
    """
    try:
        resolved_root = root.resolve()
        resolved_candidate = candidate.resolve()
    except OSError, RuntimeError:
        return False
    return resolved_candidate != resolved_root and resolved_candidate.is_relative_to(resolved_root)


def gguf_shard_paths(model_path: Path, *, models_dir: Path | None = None) -> list[Path]:
    """Return the model file followed by any sibling split GGUF shards inside its directory."""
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
                and _is_within_root(model_path.parent, f)
                and (models_dir is None or _is_within_root(models_dir, f))
            )
            shards.extend(siblings)
        except OSError:
            pass
    return shards


def inspect_gguf_model(
    model_path: Path,
    *,
    ple_paths: Iterable[Path] = (),
    mmproj_path: Path | None = None,
    models_dir: Path | None = None,
) -> GGUFModelProfile | None:
    """Inspect a GGUF model, its split shards, and any configured ``--ple`` / ``--mmproj`` files."""
    allowed_root = models_dir if models_dir is not None else model_path.parent
    checked_ple: list[Path] = []
    for ple_path in ple_paths:
        if not _is_within_root(allowed_root, ple_path):
            raise ValueError(
                f"Companion path '{ple_path}' resolves outside {allowed_root}. "
                "Place companion files inside the models directory."
            )
        checked_ple.append(ple_path)
    if mmproj_path is not None and not _is_within_root(allowed_root, mmproj_path):
        raise ValueError(
            f"Companion path '{mmproj_path}' resolves outside {allowed_root}. "
            "Place companion files inside the models directory."
        )

    meta = read_model_metadata(model_path)
    if meta is None:
        return None

    shards = gguf_shard_paths(model_path, models_dir=models_dir)
    # Keep smaller models warm in full. Larger sets would evict the primary
    # header before the follow-up sliding-window check.
    cache_shards = len(shards) <= _HEADER_CACHE_SIZE
    total_bytes = 0
    ple_bytes = 0
    expert_bytes = 0
    mmproj_bytes = 0
    has_ple = False
    block_experts: dict[int, int] = {}
    blocks_complete = True

    for shard in shards:
        try:
            size = shard.stat().st_size
        except OSError:
            continue
        total_bytes += size
        shard_meta = meta if shard == model_path else read_model_metadata(shard, cache=cache_shards)
        if shard_meta is None:
            # A partial per-block table could under-offload; use the uniform estimate.
            blocks_complete = False
        else:
            expert_bytes += shard_meta.expert_bytes
            for blk_idx, blk_bytes in shard_meta.expert_block_bytes:
                block_experts[blk_idx] = block_experts.get(blk_idx, 0) + blk_bytes
            if shard_meta.has_ple:
                has_ple = True
                ple_bytes += shard_meta.ple_bytes

    seen = {s.resolve() for s in shards if s.exists()}
    for ple_path in checked_ple:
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

    if mmproj_path is not None and mmproj_path.is_file():
        try:
            resolved = mmproj_path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                mmproj_bytes = mmproj_path.stat().st_size
                total_bytes += mmproj_bytes
        except OSError:
            pass

    return GGUFModelProfile(
        metadata=meta,
        total_bytes=total_bytes,
        ple_bytes=ple_bytes,
        has_ple=has_ple,
        expert_bytes=expert_bytes if blocks_complete else 0,
        mmproj_bytes=mmproj_bytes,
        expert_block_bytes=tuple(sorted(block_experts.items())) if blocks_complete else (),
    )
