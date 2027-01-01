"""HuggingFace model discovery and download logic."""

from __future__ import annotations

import enum
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Any, Literal

import httpx
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub import constants as hub_constants
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from huggingface_hub.utils import _http as hub_http

from drove.backend import BACKEND_CLEF, CLEF_FILES, VALID_BACKENDS, infer_tts_engine
from drove.download_state import MANIFEST_NAME, write_state
from drove.model_store import MMPROJ_RE, is_within, validate_model_name
from drove.transfer_supervisor import Send, Worker

type ProgressCallback = Callable[[int, int, str], None]


type DownloadState = Literal[
    "new", "retrying", "resumed", "progress", "skipped", "complete", "configuring"
]


@dataclass(frozen=True)
class DownloadEvent:
    """Absolute payload progress; transferred excludes preexisting byte credits."""

    filename: str
    index: int
    count: int
    state: DownloadState
    completed: float
    total: int
    transferred: float = 0


type EventCallback = Callable[[DownloadEvent], None]


def _progress_adapter(
    report: Callable[[float, float, bool], None],
    network: Callable[[float], None] | None = None,
) -> type:
    """Implement Hub's public tqdm_class protocol without rendering a second bar.

    Count payload bytes even when disable=True. Xet's aggregated-bar protocol
    routes reconstruction and network counters to this single instance; only
    reconstruction advances payload progress, since network bytes may differ
    due to compression/deduplication. Rich owns all display and speed rendering.
    Network bytes still prove the transfer is alive: they go to ``network``.
    """

    class TransferProgress:
        def __init__(
            self, *, initial: float = 0, total: float | None = None, **kwargs: object
        ) -> None:
            self.n = max(0, initial)
            self.total = total
            report(self.n, 0, initial > 0)

        def update(self, amount: float = 1) -> None:
            amount = max(0, amount)
            self.n += amount
            report(self.n, amount, False)

        def update_transfer(self, amount: float) -> None:
            """Accept Xet network progress without counting payload bytes twice."""
            if network is not None and amount > 0:
                network(amount)

        def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
            """Accept Hub display updates; Rich renders the progress bar."""

        def set_transfer_postfix_str(self, s: str = "", refresh: bool = True) -> None:
            """Accept Xet's separate network-speed display updates."""

        def close(self) -> None:
            pass

        def __enter__(self) -> TransferProgress:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            self.close()

    return TransferProgress


type Report = Callable[[float, float, bool], None]
type Fetch = Callable[[str, str, str, Report, Callable[[BaseException], None]], str]

# Network heartbeats are only liveness; one a second is plenty.
_HEARTBEAT_INTERVAL = 1.0
# Hub's plain-HTTP path reports progress once per chunk (10 MiB by default),
# which at a slow but healthy 100 KB/s is longer than the stall timeout.
# 256 KiB chunks report progress down to about 4 KB/s.
_HTTP_CHUNK_SIZE = 256 * 1024


def _hub_transfer(repo_id: str, filename: str, local_dir: str, tqdm_class: type) -> str:
    return hf_hub_download(
        repo_id=repo_id, filename=filename, local_dir=local_dir, tqdm_class=tqdm_class
    )


class _SharedTopics(set[str]):
    """Hub's once-per-process server-warning topics, reported to the parent as they are added."""

    def __init__(self, seen: set[str], send: Send) -> None:
        super().__init__(seen)
        self._send = send

    def add(self, topic: str) -> None:
        if topic not in self:
            self._send(("warned", topic), False)
        super().add(topic)


def _child_transfer(
    send: Send, repo_id: str, filename: str, local_dir: str, warned: set[str]
) -> str:
    """Worker-process side of :func:`_fetcher`: forward progress to the parent.

    ``warned`` holds the server-warning topics (such as Hub's "unauthenticated"
    notice) already shown by drove or an earlier worker, so a restarted worker
    does not print them again.
    """
    hub_constants.DOWNLOAD_CHUNK_SIZE = _HTTP_CHUNK_SIZE
    hub_http._WARNED_TOPICS = _SharedTopics(warned, send)
    last_beat = 0.0

    def report(position: float, transferred: float, resumed: bool) -> None:
        send(("progress", position, transferred, resumed), transferred > 0)

    def network(amount: float) -> None:
        nonlocal last_beat
        now = time.monotonic()
        if now - last_beat >= _HEARTBEAT_INTERVAL:
            last_beat = now
            send(("alive",), True)

    return _hub_transfer(repo_id, filename, local_dir, _progress_adapter(report, network))


# hf_xet raises plain RuntimeError for every failure ("CAS Client Error: ...",
# "File not found: ...", "Auth error: ..."); only these wrapped transport
# errors from its HTTP client are worth another attempt.
_XET_NETWORK_MARKERS = (
    "connection",
    "timed out",
    "timeout",
    "error sending request",
    "dns",
    "broken pipe",
    "reset by peer",
    "network",
    "unreachable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "too many requests",
)


def _transient(exc: BaseException) -> bool:
    """Whether a failed transfer is worth retrying: network trouble, not a bad request."""
    if isinstance(exc, HfHubHTTPError):
        status = exc.response.status_code if exc.response is not None else None
        return status is None or status == 429 or status >= 500
    if isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, LocalEntryNotFoundError):
        # Raised when the Hub cannot be reached and nothing is cached yet.
        return True
    if isinstance(exc, OSError):
        # Hub's size check after a connection dropped mid-file.
        return "Consistency check failed" in str(exc)
    if type(exc) is RuntimeError:
        message = str(exc).lower()
        return any(marker in message for marker in _XET_NETWORK_MARKERS)
    return False


@contextmanager
def _fetcher() -> Iterator[Fetch]:
    """Yield a fetch that runs every file of one download in a single supervised worker."""
    with Worker() as worker:

        def fetch(
            repo_id: str,
            filename: str,
            local_dir: str,
            report: Report,
            on_retry: Callable[[BaseException], None],
        ) -> str:
            def forward(payload: tuple[Any, ...]) -> None:
                if payload[0] == "progress":
                    report(*payload[1:])
                elif payload[0] == "warned":
                    hub_http._WARNED_TOPICS.add(payload[1])

            result: str = worker.run(
                _child_transfer,
                # The live set is pickled again for every attempt, so a
                # restarted worker sees topics warned about since this began.
                (repo_id, filename, local_dir, hub_http._WARNED_TOPICS),
                on_report=forward,
                retryable=_transient,
                on_retry=on_retry,
            )
            return result

        yield fetch


class FileStatus(enum.Enum):
    """Status of a local file relative to its remote counterpart."""

    MISSING = "missing"
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"


# Matches shard suffixes like -00001-of-00012
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}", re.IGNORECASE)

# Model file extensions we download for text and vision: GGUF only.  drove
# serves GGUF with llama-server and never converts other weight formats.
_MODEL_EXTS = {".gguf"}

# Speech synthesis weights and tokenizer/config support files.
_TTS_WEIGHT_EXTS = {".safetensors", ".bin", ".pt", ".pth"}
_TTS_SUPPORT_EXTS = {".json", ".txt", ".model", ".tiktoken", ".yaml", ".yml", ".jinja"}

# Apple Silicon MLX weights and tokenizer/config support files.
_MLX_WEIGHT_EXTS = {".safetensors"}
_MLX_SUPPORT_EXTS = {".json", ".txt", ".model", ".tiktoken", ".yaml", ".yml", ".jinja"}
# mlx-lm needs config.json and a tokenizer; Whisper and most embedding repos ship neither.
_MLX_TOKENIZER_FILES = {"tokenizer.json", "tokenizer.model", "tokenizer_config.json"}
# HuggingFace pipeline tags of models mlx-lm can serve. Repos with another tag
# (speech recognition, vision-language, embeddings) are not text models; a
# repo without a tag is judged by its files alone.
_MLX_TEXT_PIPELINES = {"text-generation", "text2text-generation", "conversational"}

# ONNX weights (".data" covers external-data files like model.onnx.data).
_ONNX_EXTS = {".onnx", ".onnx_data", ".data"}

# Small support files an ONNX ASR model needs alongside its weights
_ONNX_EXTRA_EXTS = {".txt", ".json", ".model"}

# Quantization variant infix in ONNX filenames (e.g. encoder-model.int8.onnx)
_ONNX_QUANT_RE = re.compile(r"\.(int8|uint8|fp16|int8_fp16)\.", re.IGNORECASE)


def parse_model_ref(ref: str) -> tuple[str, str | None]:
    """Split 'org/repo:QUANT' into (repo_id, quant).

    >>> parse_model_ref("unsloth/Qwen3.5-35B-A3B-GGUF:Q4_K_M")
    ('unsloth/Qwen3.5-35B-A3B-GGUF', 'Q4_K_M')
    >>> parse_model_ref("unsloth/Qwen3.5-35B-A3B-GGUF")
    ('unsloth/Qwen3.5-35B-A3B-GGUF', None)
    """
    if ":" in ref:
        repo_id, quant = ref.rsplit(":", 1)
        return repo_id, quant.strip() or None
    return ref, None


def _fetch_files_with_sizes(
    repo_id: str,
    backend: str | None = None,
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """Return (model_files, mmproj_files, extra_files) as {filename: size_bytes} dicts.

    For ONNX repos (e.g. ASR models like Parakeet), model files are the ONNX
    weights and extra_files are the small support files (vocab, config) the
    runtime needs next to them.
    """
    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    siblings = [(s.rfilename, s.size or 0) for s in info.siblings or []]

    onnx_mode = backend == "asr" or (backend is None and any(_is_onnx_file(p) for p, _ in siblings))
    model_files: dict[str, int] = {}
    mmproj_files: dict[str, int] = {}
    extra_files: dict[str, int] = {}

    for path, size in siblings:
        suffix = PurePosixPath(path).suffix.lower()
        if onnx_mode:
            if suffix in _ONNX_EXTS:
                model_files[path] = size
            elif suffix in _ONNX_EXTRA_EXTS:
                extra_files[path] = size
        elif suffix in _MODEL_EXTS:
            if MMPROJ_RE.search(Path(path).name):
                mmproj_files[path] = size
            else:
                model_files[path] = size
    if backend == BACKEND_CLEF:
        available = dict(siblings)
        for name in CLEF_FILES:
            if name not in available:
                raise ValueError(f"Clef repository '{repo_id}' is missing {name}")
            extra_files[name] = available[name]
    return model_files, mmproj_files, extra_files


def _is_onnx_file(filename: str) -> bool:
    """True when *filename* is an ONNX weights file."""
    return PurePosixPath(filename).suffix.lower() == ".onnx"


def is_onnx_files(files: dict[str, int]) -> bool:
    """True when the model files are ONNX weights (ASR backend)."""
    return any(_is_onnx_file(f) for f in files)


def available_onnx_quants(files: dict[str, int]) -> dict[str, int]:
    """Return {variant: total_bytes} for each ONNX quant variant in *files*.

    Unquantized files are grouped under "default". Insertion order is the
    order in which each variant is first encountered.
    """
    out: dict[str, int] = {}
    for fname, size in files.items():
        m = _ONNX_QUANT_RE.search(Path(fname).name)
        tag = m.group(1).lower() if m else "default"
        out[tag] = out.get(tag, 0) + size
    return out


def filter_onnx_quant(files: dict[str, int], quant: str | None) -> dict[str, int]:
    """Filter ONNX files by quantization variant.

    With *quant* set (e.g. "int8"), keep only files carrying that infix.
    Without it, keep only the unquantized variants.
    """
    if quant is not None:
        needle = f".{quant.lower()}."
        return {f: s for f, s in files.items() if needle in Path(f).name.lower()}
    # No quant requested: drop quantized variants, keeping the full-precision files.
    return {f: s for f, s in files.items() if not _ONNX_QUANT_RE.search(Path(f).name)}


# Quantization tags in GGUF filenames, bounded by separators so model names
# like "Qwen4" or "OQ3" are not misread as quants.
_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"(?:UD-)?(?:I|T)?Q\d+(?:_[A-Za-z0-9]{1,3})+"
    r"|(?:MX|NV)FP\d+(?:_[A-Za-z0-9]+)?"
    r"|\d+(?:\.\d+)?[-_]?bpw"
    r"|BF16|FP(?:32|16|8|4)|F(?:32|16)"
    r"|Q\d+"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Split GGUF stems into tokens on separators, keeping decimal dots like "2.6bpw" intact.
_STEM_SPLIT_RE = re.compile(r"[-_/]+|(?<!\d)\.(?!\d)")
_SAFE_VARIANT_TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_NON_TAG_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _gguf_stem(filename: str) -> str:
    """Return the basename without extension and split-shard suffix."""
    return _SHARD_RE.sub("", PurePosixPath(filename).stem)


def _file_stem(filename: str) -> str:
    """Return the repo-relative path without extension and split-shard suffix."""
    p = PurePosixPath(filename)
    stem = _SHARD_RE.sub("", p.stem)
    return f"{p.parent.as_posix()}/{stem}" if p.parent != PurePosixPath(".") else stem


def _normalize_quant_tag(raw: str) -> str:
    if raw.lower().endswith("bpw"):
        return raw.lower()
    return raw.upper()


def quant_tag(filename: str) -> str | None:
    """Extract the quantization tag from a filename, or None if absent."""
    matches = list(_QUANT_RE.finditer(_gguf_stem(filename)))
    if not matches:
        return None
    return _normalize_quant_tag(matches[-1].group(1))


def _common_token_bounds(tokenized: list[list[str]]) -> tuple[int, int]:
    """Return the lengths of the common leading and trailing token slices."""
    min_len = min(len(tokens) for tokens in tokenized)
    prefix = 0
    while prefix < min_len and len({tokens[prefix] for tokens in tokenized}) == 1:
        prefix += 1
    suffix = 0
    while (
        prefix + suffix < min_len
        and len({tokens[len(tokens) - 1 - suffix] for tokens in tokenized}) == 1
    ):
        suffix += 1
    return prefix, suffix


def _stem_labels(stems: list[str]) -> dict[str, str] | None:
    """Derive short, model-name-safe variant labels from distinct GGUF stems."""
    tokenized = [[tok for tok in _STEM_SPLIT_RE.split(stem) if tok] for stem in stems]
    if not all(tokenized):
        return None
    min_len = min(len(tokens) for tokens in tokenized)
    prefix, suffix = _common_token_bounds(tokenized)
    if prefix >= min_len:
        prefix = 0
        suffix = 0
    elif prefix + suffix >= min_len:
        suffix = 0

    labels: dict[str, str] = {}
    seen_lower: set[str] = set()
    for stem, tokens in zip(stems, tokenized, strict=True):
        parts = tokens[prefix : len(tokens) - suffix if suffix else None]
        clean = _NON_TAG_CHARS_RE.sub("-", "-".join(parts)).strip("-_.")
        if not _SAFE_VARIANT_TAG_RE.fullmatch(clean):
            return None
        key = clean.lower()
        if key in seen_lower:
            return None
        seen_lower.add(key)
        labels[stem] = clean
    return labels


def _is_primary_stem(stem: str, tag: str) -> bool:
    """True when *stem* lives at repo root or inside a directory matching *tag*."""
    parent = PurePosixPath(stem).parent
    return parent == PurePosixPath(".") or parent.as_posix().lower() == tag.lower()


def _disambiguate_tag_group(
    tag: str, by_stem: dict[str, dict[str, int]]
) -> dict[str, dict[str, int]] | None:
    """Split a quant tag that matched multiple distinct GGUF stems into unique tags.

    When exactly one stem is primary (at repo root or inside a directory named
    after *tag*), it keeps the bare *tag* and appears first, while secondary
    stems receive ``<tag>-<qualifier>``. Otherwise each stem receives
    ``<tag>-<qualifier>`` (with an empty-remainder stem, such as a bare build
    beside an ``-imatrix`` build, keeping bare *tag*).
    """
    stems = list(by_stem.keys())
    primaries = [stem for stem in stems if _is_primary_stem(stem, tag)]
    primary_stem = primaries[0] if len(primaries) == 1 else None
    if primary_stem is not None:
        stems = [primary_stem, *(s for s in stems if s != primary_stem)]

    tokenized = [[tok for tok in _STEM_SPLIT_RE.split(stem) if tok] for stem in stems]
    if not all(tokenized):
        return None
    prefix, suffix = _common_token_bounds(tokenized)

    result: dict[str, dict[str, int]] = {}
    seen_lower: set[str] = set()
    for stem, tokens in zip(stems, tokenized, strict=True):
        if stem == primary_stem:
            label = tag
        else:
            parts = tokens[prefix : len(tokens) - suffix if suffix else None]
            qual = _NON_TAG_CHARS_RE.sub("-", "-".join(parts)).strip("-_.")
            if not qual and primary_stem is None:
                label = tag
            else:
                if not qual:
                    qual = _NON_TAG_CHARS_RE.sub("-", "-".join(tokens)).strip("-_.")
                label = f"{tag}-{qual}"
        if not _SAFE_VARIANT_TAG_RE.fullmatch(label):
            return None
        key = label.lower()
        if key in seen_lower:
            return None
        seen_lower.add(key)
        result[label] = by_stem[stem]
    return result


def _expand_tagged_groups(
    tagged: dict[str, dict[str, int]],
) -> dict[str, dict[str, int]]:
    """Split any quant tag that spans multiple distinct model stems."""
    reserved = {tag.lower() for tag in tagged}
    expanded: dict[str, dict[str, int]] = {}
    seen_lower: set[str] = set()
    for tag, group in tagged.items():
        by_stem: dict[str, dict[str, int]] = {}
        for fname, size in group.items():
            by_stem.setdefault(_file_stem(fname), {})[fname] = size
        split = _disambiguate_tag_group(tag, by_stem) if len(by_stem) >= 2 else None
        if split is not None and not any(
            k.lower() in seen_lower or (k.lower() != tag.lower() and k.lower() in reserved)
            for k in split
        ):
            for label, files in split.items():
                expanded[label] = files
                seen_lower.add(label.lower())
        else:
            expanded[tag] = group
            seen_lower.add(tag.lower())
    return expanded


def group_by_quant(files: dict[str, int]) -> dict[str, dict[str, int]]:
    """Group GGUF files by quantization tag, falling back to distinct model stems."""
    tagged: dict[str, dict[str, int]] = {}
    for fname, size in files.items():
        tag = quant_tag(fname)
        if tag is None:
            continue
        tagged.setdefault(tag, {})[fname] = size

    if len(tagged) >= 2:
        return _expand_tagged_groups(tagged)

    if len(tagged) == 1:
        tag, only_group = next(iter(tagged.items()))
        untagged_stems = {_file_stem(f) for f in files if f not in only_group}
        tag_by_stem: dict[str, dict[str, int]] = {}
        for fname, size in only_group.items():
            tag_by_stem.setdefault(_file_stem(fname), {})[fname] = size
        if len(tag_by_stem) < 2 and len(untagged_stems) < 2:
            return tagged
        if len(tag_by_stem) >= 2 and len(untagged_stems) < 2:
            primaries = [s for s in tag_by_stem if _is_primary_stem(s, tag)]
            if len(primaries) == 1:
                split = _disambiguate_tag_group(tag, tag_by_stem)
                if split is not None:
                    return split

    by_stem: dict[str, dict[str, int]] = {}
    for fname, size in files.items():
        by_stem.setdefault(_file_stem(fname), {})[fname] = size
    if len(by_stem) < 2:
        return tagged

    labels = _stem_labels(list(by_stem.keys()))
    if labels is None:
        return tagged
    return {labels[stem]: group for stem, group in by_stem.items()}


def filter_by_quant(files: dict[str, int], quant: str) -> dict[str, int]:
    """Filter files by exact quantization or variant tag match (case-insensitive)."""
    q = quant.lower()
    for tag, group in group_by_quant(files).items():
        if tag.lower() == q:
            return dict(group)
    return {}


def available_quants(files: dict[str, int]) -> dict[str, int]:
    """Return {TAG: total_bytes} for each detectable quantization or variant in *files*.

    When recognizable quantization tags distinguish the repository's variants,
    files without a tag are skipped. Otherwise, when the repository contains
    multiple distinct GGUF model stems (after stripping split-shard suffixes),
    each stem's distinguishing label is returned. Insertion order is the order
    in which each variant is first encountered.
    """
    return {tag: sum(group.values()) for tag, group in group_by_quant(files).items()}


# Preferred mmproj variants, best first.
_MMPROJ_PREF = ["f16", "bf16", "f32"]


def pick_mmproj(files: dict[str, int]) -> dict[str, int]:
    """Select a single mmproj file from multiple variants.

    Preference order: F16 > BF16 > F32 > smallest file.
    """
    if len(files) <= 1:
        return files
    names = list(files.keys())
    for tag in _MMPROJ_PREF:
        for name in names:
            if tag in Path(name).stem.lower():
                return {name: files[name]}
    # Fallback: pick smallest
    smallest = min(names, key=lambda n: files[n])
    return {smallest: files[smallest]}


def is_sharded(files: list[str]) -> bool:
    """True when files contain shard suffixes (-00001-of-00012)."""
    return any(_SHARD_RE.search(Path(f).name) for f in files)


def first_shard(files: list[str]) -> str:
    """Return the first shard from a sorted list of shard filenames."""
    return sorted(files, key=lambda f: Path(f).name)[0]


def infer_local_name(repo_id: str, files: list[str], quant: str | None) -> str:
    """Derive a clean local model name using the repo/name:quant format.

    Examples:
        infer_local_name("unsloth/Qwen3-8B-GGUF", [...], "Q8_0")
        → "unsloth/Qwen3-8B-GGUF:Q8_0"

        infer_local_name("unsloth/Qwen3-8B-GGUF", [...], None)
        → "unsloth/Qwen3-8B-GGUF"
    """
    if quant:
        return f"{repo_id}:{quant}"
    return repo_id


class DownloadPlan:
    """Resolved download plan — all metadata known before any I/O."""

    def __init__(
        self,
        repo_id: str,
        files: dict[str, int],  # filename → size in bytes
        local_name: str,
        sharded: bool,
        mmproj_files: dict[str, int] | None = None,
        extra_files: dict[str, int] | None = None,
        onnx_files: dict[str, int] | None = None,
        tts_engine: str | None = None,
        mlx_model: bool = False,
        clef_model: bool = False,
    ) -> None:
        self.tts_engine = tts_engine
        self.mlx_model = mlx_model
        self.is_clef = clef_model
        self.repo_id = repo_id
        self.files = files  # preserves insertion order
        self.local_name = local_name
        self.sharded = sharded
        self.mmproj_files = mmproj_files or {}
        self.extra_files = extra_files or {}
        # Full pre-quant-filter set of ONNX weights, so the CLI can offer
        # the other variants (e.g. int8) after a default resolution.
        self.onnx_files = onnx_files or {}

    @property
    def file_names(self) -> list[str]:
        return list(self.files.keys())

    @property
    def is_asr(self) -> bool:
        """True when this plan downloads an ONNX (ASR backend) model."""
        return not self.is_tts and is_onnx_files(self.files)

    @property
    def is_tts(self) -> bool:
        """True when the plan preserves a speech engine's repository layout."""
        return self.tts_engine is not None

    @property
    def is_mlx(self) -> bool:
        """True when the plan downloads an Apple Silicon MLX repository."""
        return self.mlx_model

    @property
    def total_bytes(self) -> int:
        return (
            sum(self.files.values())
            + sum(self.mmproj_files.values())
            + sum(self.extra_files.values())
        )

    def destination(self, models_dir: Path) -> Path:
        """Return the model directory (always a directory).

        Validated on every call, not once at construction: ``local_name`` is
        mutable (the quant picker rewrites it), and the directory must stay
        inside *models_dir* even through an existing namespace symlink.
        """
        destination = models_dir / validate_model_name(self.local_name)
        if not is_within(models_dir, destination):
            raise ValueError(
                f"Model '{self.local_name}' would be written outside {models_dir}; "
                "remove the symlink or choose another --name."
            )
        return destination

    def _check_targets(self, models_dir: Path) -> None:
        """Refuse to start if any path the download touches resolves outside *models_dir*.

        Covers every local file, the Hub's raw target for nested repository
        files, the Hub's ``.cache`` folder (metadata, locks and partial files
        live there), and the sidecar config (and TTS marker) written
        afterwards. Each target is checked with everything already beneath
        it, following links, so a pre-existing symlink can't redirect a read
        or write, not even from behind a link that itself stays inside.
        """
        dest = self.destination(models_dir)
        # Called for its check: raises ValueError for colliding flattened paths
        # before any I/O. The result is computed again in download().
        self._expected_files(models_dir)
        targets = [dest / ".cache", dest / MANIFEST_NAME]
        for repo_file in self._all_remote_files():
            targets += [self._local_path(repo_file, models_dir), dest / repo_file]
        if self.is_tts or self.is_mlx or self.file_names:
            entry = (
                "model.tts"
                if self.is_tts
                else "model.mlx"
                if self.is_mlx
                else Path(first_shard(self.file_names)).name
            )
            targets += [dest / entry, (dest / entry).with_suffix(".toml")]
        seen: set[Path] = set()
        for target in targets:
            _check_tree(models_dir, target, seen)

    def _local_path(self, repo_file: str, models_dir: Path) -> Path:
        """Return the local path, preserving TTS and MLX repository directories."""
        if self.is_tts or self.is_mlx:
            _validate_relative_path(repo_file)
            return self.destination(models_dir) / repo_file
        return self.destination(models_dir) / Path(repo_file).name

    def _expected_files(self, models_dir: Path) -> dict[str, int]:
        """Return {local path relative to the destination: remote bytes} for the record.

        Raises ValueError when two repository files would land on one local
        path (flattening), which would otherwise overwrite one with the other.
        """
        dest = self.destination(models_dir)
        expected: dict[str, int] = {}
        for repo_file, size in self._all_remote_files().items():
            rel = self._local_path(repo_file, models_dir).relative_to(dest).as_posix()
            if rel in expected:
                raise ValueError(
                    f"Repository files would overwrite each other as '{rel}'; "
                    "download a single quantization with :QUANT."
                )
            expected[rel] = size
        return expected

    def _all_remote_files(self) -> dict[str, int]:
        """Return all files (model + mmproj + extras) with their remote sizes."""
        all_files: dict[str, int] = {}
        all_files.update(self.files)
        all_files.update(self.mmproj_files)
        all_files.update(self.extra_files)
        return all_files

    def check_local_files(self, models_dir: Path) -> dict[str, tuple[FileStatus, int]]:
        """Check local status of each file.

        Returns {repo_filename: (status, local_size_bytes)}.
        """
        self._check_targets(models_dir)
        result: dict[str, tuple[FileStatus, int]] = {}
        for repo_file, remote_size in self._all_remote_files().items():
            local = self._local_path(repo_file, models_dir)
            if not local.exists():
                result[repo_file] = (FileStatus.MISSING, 0)
            elif local.stat().st_size >= remote_size:
                result[repo_file] = (FileStatus.COMPLETE, local.stat().st_size)
            else:
                result[repo_file] = (
                    FileStatus.INCOMPLETE,
                    local.stat().st_size,
                )
        return result

    def execute(
        self,
        models_dir: Path,
        progress_cb: ProgressCallback | None = None,
        *,
        event_cb: EventCallback | None = None,
    ) -> Path:
        """Download all files and return the path to the model entry point.

        A download record marks the destination incomplete before the first
        transfer and complete after the last, so an interrupted download is
        never listed or served (see drove.download_state).
        """
        with _fetcher() as fetch:
            return self._execute(models_dir, progress_cb, event_cb, fetch)

    def _execute(
        self,
        models_dir: Path,
        progress_cb: ProgressCallback | None,
        event_cb: EventCallback | None,
        fetch: Fetch,
    ) -> Path:
        self._check_targets(models_dir)
        dest = self.destination(models_dir)
        expected = self._expected_files(models_dir)
        dest.mkdir(parents=True, exist_ok=True)
        write_state(dest, "incomplete", expected)
        all_files = (
            sorted(self.file_names)
            + sorted(self.mmproj_files.keys())
            + sorted(self.extra_files.keys())
        )
        total_count = len(all_files)
        statuses = self.check_local_files(models_dir)
        sizes = self._all_remote_files()
        finished = 0.0

        for i, repo_file in enumerate(all_files):
            status, _ = statuses.get(repo_file, (FileStatus.MISSING, 0))
            if status == FileStatus.COMPLETE:
                if progress_cb:
                    progress_cb(i + 1, total_count, f"{repo_file} (skipped)")
                finished += sizes[repo_file]
                if event_cb:
                    event_cb(
                        DownloadEvent(
                            repo_file, i + 1, total_count, "skipped", finished, self.total_bytes
                        )
                    )
                continue
            if progress_cb:
                progress_cb(i + 1, total_count, repo_file)

            def report(position: float, transferred: float, resumed: bool) -> None:
                if event_cb:
                    event_cb(
                        DownloadEvent(
                            repo_file,
                            i + 1,
                            total_count,
                            "resumed" if resumed else "progress",
                            finished + min(max(0, position), sizes[repo_file]),
                            self.total_bytes,
                            transferred,
                        )
                    )

            def retrying(error: BaseException) -> None:
                if event_cb:
                    event_cb(
                        DownloadEvent(
                            repo_file, i + 1, total_count, "retrying", finished, self.total_bytes
                        )
                    )

            if event_cb:
                event_cb(
                    DownloadEvent(
                        repo_file,
                        i + 1,
                        total_count,
                        "retrying" if status == FileStatus.INCOMPLETE else "new",
                        finished,
                        self.total_bytes,
                    )
                )
            downloaded = fetch(self.repo_id, repo_file, str(dest), report, retrying)
            # Flatten any repo subdirectory structure
            downloaded_path = Path(downloaded)
            flat_path = dest / downloaded_path.name
            if (
                not self.is_tts
                and not self.is_mlx
                and downloaded_path != flat_path
                and downloaded_path.exists()
            ):
                downloaded_path.rename(flat_path)
            finished += sizes[repo_file]
            if event_cb:
                event_cb(
                    DownloadEvent(
                        repo_file, i + 1, total_count, "complete", finished, self.total_bytes
                    )
                )

        if self.is_tts:
            if event_cb:
                event_cb(
                    DownloadEvent(
                        "model.tts",
                        total_count,
                        total_count,
                        "configuring",
                        finished,
                        self.total_bytes,
                    )
                )
            # Prepare worker settings before publishing the entry: a running
            # proxy may discover it as soon as the marker becomes visible.
            from drove.model_config import load_model_config, save_model_config

            primary = dest / "model.tts"
            cfg = load_model_config(primary)
            save_model_config(
                primary,
                cfg.model_copy(
                    update={
                        "backend": "tts",
                        "tts_engine": self.tts_engine,
                        "tts_model_dir": ".",
                    }
                ),
            )
            primary.touch()
            write_state(dest, "complete", expected)
            return primary
        if self.is_mlx:
            if event_cb:
                event_cb(
                    DownloadEvent(
                        "model.mlx",
                        total_count,
                        total_count,
                        "configuring",
                        finished,
                        self.total_bytes,
                    )
                )
            from drove.model_config import load_model_config, save_model_config

            primary = dest / "model.mlx"
            cfg = load_model_config(primary)
            save_model_config(primary, cfg.model_copy(update={"backend": "mlx"}))
            primary.touch()
            write_state(dest, "complete", expected)
            return primary
        primary = dest / Path(first_shard(self.file_names)).name
        if self.is_clef:
            # Publish the backend before a running proxy can discover the GGUF.
            from drove.model_config import load_model_config, save_model_config

            cfg = load_model_config(primary)
            if cfg.backend is None:
                save_model_config(primary, cfg.model_copy(update={"backend": BACKEND_CLEF}))
        write_state(dest, "complete", expected)
        return primary


# Matches a standalone "mlx" token in a HuggingFace repo name
# (e.g. "unsloth/Qwen4-35B-A3B-MLX-4bit", "org/model-mlx", "org/mlx-model").
_MLX_REPO_TOKEN_RE = re.compile(r"(?:^|[-_.])mlx(?:$|[-_.])", re.IGNORECASE)


def is_mlx_repo(
    repo_id: str,
    *,
    tags: list[str] | None = None,
    library_name: str | None = None,
) -> bool:
    """True when HuggingFace metadata or repo naming identifies an Apple Silicon MLX repository."""
    lower = repo_id.strip().lower()
    if lower.startswith("mlx-community/"):
        return True
    repo_name = lower.split("/", 1)[-1]
    if _MLX_REPO_TOKEN_RE.search(repo_name):
        return True
    if library_name and library_name.lower() == "mlx":
        return True
    if tags and "mlx" in {t.lower() for t in tags}:
        return True
    return False


def resolve_download(
    model_ref: str,
    name_override: str | None = None,
    tts_engine: str | None = None,
    *,
    backend: str | None = None,
) -> DownloadPlan:
    """Resolve a model reference to a DownloadPlan without downloading.

    Fetches repo metadata (including file sizes) from HuggingFace.
    Raises ValueError if no matching files are found.
    """
    repo_id, quant = parse_model_ref(model_ref)
    if backend is None and repo_id.lower() == "netprojects/clef-2-gguf":
        backend = BACKEND_CLEF
    if backend is not None and backend not in VALID_BACKENDS:
        valid = ", ".join(sorted(VALID_BACKENDS))
        raise ValueError(f"Unknown backend '{backend}'. Valid backends: {valid}")
    if tts_engine is not None and backend not in {None, "tts"}:
        raise ValueError("--tts-engine requires the TTS backend.")
    engine = tts_engine or (infer_tts_engine(repo_id) if backend in {None, "tts"} else None)
    if backend == "tts" and engine is None:
        raise ValueError(f"No TTS engine recognized for '{repo_id}'; pass --tts-engine.")
    if engine:
        if quant:
            raise ValueError("TTS repositories do not support quantization tags.")
        return _resolve_tts_download(repo_id, engine, name_override)
    if backend == "mlx" or (backend is None and is_mlx_repo(repo_id)):
        if quant:
            raise ValueError(
                "MLX repositories publish one quantization per repo (e.g. "
                "mlx-community/Qwen3-32B-4bit); omit :QUANT."
            )
        return _resolve_mlx_download(repo_id, name_override, explicit=backend == "mlx")
    files, mmproj_files, extra_files = _fetch_files_with_sizes(repo_id, backend)
    if backend == "asr" and not is_onnx_files(files):
        raise ValueError(f"No ONNX model weights found in repo '{repo_id}'.")
    if backend in ("llama", BACKEND_CLEF) and not files:
        raise ValueError(f"No GGUF model weights found in repo '{repo_id}'.")

    if not files:
        if backend is None:
            mlx_plan = _try_resolve_tagged_mlx(repo_id, name_override, quant)
            if mlx_plan is not None:
                return mlx_plan
        raise ValueError(
            f"No GGUF, MLX, or ONNX model files found in repo '{repo_id}'. drove serves GGUF "
            "(text and vision), MLX (Apple Silicon), and ONNX (speech-to-text) weights and "
            "does not convert raw PyTorch checkpoints; download a '-GGUF' or 'mlx-community' "
            "build of this model instead (or pass --backend mlx for an untagged MLX repo)."
        )

    onnx_files: dict[str, int] = {}
    if is_onnx_files(files):
        # ONNX repos carry quant variants as filename infixes (model.int8.onnx)
        onnx_files = files
        matched = filter_onnx_quant(files, quant)
        if not matched:
            raise ValueError(
                f"No files matching quantization '{quant}' in '{repo_id}'.\n"
                "Available variants: " + _summarise_onnx_quants(list(files.keys()))
            )
        files = matched
    elif quant:
        matched = filter_by_quant(files, quant)
        if not matched:
            available = _summarise_quants(list(files.keys()))
            raise ValueError(
                f"No files matching quantization '{quant}' in '{repo_id}'.\nAvailable: {available}"
            )
        files = matched

    mmproj_files = pick_mmproj(mmproj_files)
    sharded = is_sharded(list(files.keys()))
    if name_override is not None:
        local_name = name_override
    else:
        local_name = infer_local_name(repo_id, list(files.keys()), quant)
    validate_model_name(local_name)

    return DownloadPlan(
        repo_id=repo_id,
        files=files,
        local_name=local_name,
        sharded=sharded,
        mmproj_files=mmproj_files,
        extra_files=extra_files,
        onnx_files=onnx_files,
        clef_model=backend == BACKEND_CLEF,
    )


def _summarise_onnx_quants(files: list[str]) -> str:
    """List the quant variants present in ONNX filenames (plus 'default')."""
    return ", ".join(sorted(available_onnx_quants(dict.fromkeys(files, 0))))


def _summarise_quants(files: list[str]) -> str:
    """Extract unique quantization or variant tags from filenames for display."""
    quants = available_quants(dict.fromkeys(files, 0))
    if not quants:
        return ", ".join(sorted({Path(f).suffix for f in files}))
    return ", ".join(sorted(quants))


def _validate_relative_path(value: str) -> None:
    path = PurePosixPath(value)
    if not value or not path.parts or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"Expected a relative model path, got '{value}'.")


def _check_tree(models_dir: Path, root: Path, seen: set[Path]) -> None:
    """Raise ValueError unless *root* and everything under it resolve inside *models_dir*.

    Directory links are followed and their real targets scanned as well;
    *seen* holds the real directories already scanned, which also ends loops.
    """
    stack = [root]
    while stack:
        path = stack.pop()
        if not is_within(models_dir, path):
            raise ValueError(
                f"'{path}' resolves outside {models_dir}; remove the symlink and retry."
            )
        real = path.resolve()
        if real in seen or not real.is_dir():
            continue
        seen.add(real)
        try:
            stack += real.iterdir()
        except OSError as exc:
            raise ValueError(f"Cannot check '{path}' before downloading: {exc}") from exc


def _resolve_tts_download(repo_id: str, engine: str, name: str | None) -> DownloadPlan:
    if engine not in {"kokoro", "qwen", "chatterbox", "fish", "kitten"}:
        raise ValueError("Unknown TTS engine. Use kokoro, qwen, chatterbox, fish, or kitten.")
    local_name = validate_model_name(name if name is not None else repo_id)
    info = HfApi().model_info(repo_id, files_metadata=True)
    weights: dict[str, int] = {}
    support: dict[str, int] = {}
    for file in info.siblings or []:
        path = file.rfilename
        _validate_relative_path(path)
        suffix = PurePosixPath(path).suffix.lower()
        if engine == "kitten":
            # The pinned Python runtime uses packed LM weights. C++ bundles,
            # alternate LM packings and optional decoders add unused gigabytes.
            if path.startswith(("cpp/", "decoders/")):
                continue
            if path.startswith("lm/") and suffix in _TTS_WEIGHT_EXTS:
                if path != "lm/model-ternary.safetensors":
                    continue
            # Built-in references and speaker embeddings are needed at runtime;
            # keep license/attribution files alongside the downloaded weights.
            if suffix in {".wav", ".npy", ".npz", ".md"} or PurePosixPath(path).name == "LICENSE":
                support[path] = file.size or 0
                continue
        if suffix in _TTS_WEIGHT_EXTS:
            weights[path] = file.size or 0
        elif suffix in _TTS_SUPPORT_EXTS:
            support[path] = file.size or 0
    if not weights:
        raise ValueError(f"No TTS weights found in repo '{repo_id}'.")
    return DownloadPlan(
        repo_id=repo_id,
        files=weights,
        extra_files=support,
        local_name=local_name,
        sharded=False,
        tts_engine=engine,
    )


def _try_resolve_tagged_mlx(
    repo_id: str, name_override: str | None, quant: str | None
) -> DownloadPlan | None:
    """Fallback check: inspect HF tags/library_name when a repo has no GGUF/ONNX files."""
    info = HfApi().model_info(repo_id, files_metadata=True)
    tags = list(getattr(info, "tags", None) or [])
    library_name = getattr(info, "library_name", None)
    if not is_mlx_repo(repo_id, tags=tags, library_name=library_name):
        return None
    if quant:
        raise ValueError(
            "MLX repositories publish one quantization per repo (e.g. "
            "mlx-community/Qwen3-32B-4bit); omit :QUANT."
        )
    return _build_mlx_plan(repo_id, info, name_override, explicit=False)


def _resolve_mlx_download(repo_id: str, name: str | None, *, explicit: bool) -> DownloadPlan:
    info = HfApi().model_info(repo_id, files_metadata=True)
    return _build_mlx_plan(repo_id, info, name, explicit=explicit)


def _check_mlx_text_model(repo_id: str, info: object, *, explicit: bool) -> None:
    """Reject MLX repos the mlx-lm worker cannot serve as a text model.

    ``mlx-community`` also publishes Whisper, vision-language and embedding
    conversions; registering one would list a chat model whose every request
    fails. ``--backend mlx`` skips the pipeline-tag check (the tag can be
    missing or wrong), but never the files mlx-lm needs to load at all.
    """
    # Files first: when they are missing, --backend mlx cannot help, so the
    # pipeline-tag message (which suggests it) would mislead.
    names = {PurePosixPath(f.rfilename).name for f in getattr(info, "siblings", None) or []}
    if "config.json" not in names or not names & _MLX_TOKENIZER_FILES:
        raise ValueError(
            f"'{repo_id}' is not an mlx-lm text model: it needs config.json and a tokenizer "
            "(tokenizer.json, tokenizer.model or tokenizer_config.json)."
        )
    pipeline = getattr(info, "pipeline_tag", None)
    if not explicit and isinstance(pipeline, str) and pipeline not in _MLX_TEXT_PIPELINES:
        raise ValueError(
            f"'{repo_id}' is an MLX {pipeline} model; drove's MLX backend serves "
            "text-generation models only (pass --backend mlx to download it anyway)."
        )


def _build_mlx_plan(
    repo_id: str, info: object, name: str | None, *, explicit: bool
) -> DownloadPlan:
    _check_mlx_text_model(repo_id, info, explicit=explicit)
    local_name = validate_model_name(name if name is not None else repo_id)
    weights: dict[str, int] = {}
    support: dict[str, int] = {}
    siblings = getattr(info, "siblings", None) or []
    for file in siblings:
        path = file.rfilename
        _validate_relative_path(path)
        suffix = PurePosixPath(path).suffix.lower()
        if suffix in _MLX_WEIGHT_EXTS:
            weights[path] = file.size or 0
        elif suffix in _MLX_SUPPORT_EXTS:
            support[path] = file.size or 0
    if not weights:
        raise ValueError(f"No MLX .safetensors weights found in repo '{repo_id}'.")
    return DownloadPlan(
        repo_id=repo_id,
        files=weights,
        extra_files=support,
        local_name=local_name,
        sharded=is_sharded(list(weights.keys())),
        mlx_model=True,
    )
