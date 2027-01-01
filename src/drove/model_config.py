"""Per-model configuration stored as sidecar TOML files."""

from __future__ import annotations

import re
import shlex
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal, cast, get_args, get_origin

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator

from drove.atomic_write import write_text_atomic
from drove.backend import BACKEND_MLX, detect_backend


class DownloadInfo(BaseModel):
    """Metadata about how a model was downloaded."""

    repo_id: str
    files: list[str]
    quant: str | None = None


#: Config keys that drove consumes itself; excluded from llama-server args.
_DROVE_ONLY_FIELDS = frozenset(
    {
        "backend",
        "runtime",
        "asr_model",
        "asr_quantization",
        "asr_device",
        "mlx_kv_bits",
        "tts_engine",
        "tts_voice",
        "tts_device",
        "tts_model_dir",
        "tts_language",
        "tts_max_chunk_chars",
        "tts_memory_mb",
        "tts_normalize",
        "tts_preset",
    }
)

#: Boolean keys llama-server exposes as a ``--flag`` / ``--no-flag`` pair, where
#: ``false`` must emit the negated flag instead of omitting the argument.
_NEGATABLE_FIELDS = frozenset({"cache_prompt", "context_shift", "repack"})

#: Keys whose llama-server flag is not the snake_case → --kebab-case default.
_FLAG_OVERRIDES = {
    "n_parallel": "--parallel",
    "n_gpu_layers_draft": "--gpu-layers-draft",
    "draft_p_min": "--spec-draft-p-min",
}

_NGRAM_FLAGS = {
    algo: {
        "spec_ngram_size_n": f"--spec-{algo}-size-n",
        "spec_ngram_size_m": f"--spec-{algo}-size-m",
    }
    for algo in ("ngram-simple", "ngram-map-k", "ngram-map-k4v")
}
_NGRAM_FLAGS["ngram-mod"] = {"spec_ngram_size_n": "--spec-ngram-mod-n-match"}
_NGRAM_KEYS = ("spec_ngram_size_n", "spec_ngram_size_m")

#: Values llama-server accepts for ``--flash-attn``.
_FLASH_ATTN_VALUES = ("on", "off", "auto")

SpecType = Literal[
    "none",
    "draft-simple",
    "draft-eagle3",
    "draft-mtp",
    "draft-dflash",
    "draft-dspark",
    "draft-dflash2",
    "draft-lilicorr",
    "ngram-simple",
    "ngram-map-k",
    "ngram-map-k4v",
    "ngram-mod",
    "ngram-cache",
]
_VALID_SPEC_TYPES = frozenset(get_args(SpecType))
_MLX_ALLOWED_SPEC_TYPES = frozenset({"none", "draft-simple"})
#: Draft types that run a separate draft GGUF (``model_draft``). ``draft-mtp`` is
#: absent: it drafts with the Multi-Token Prediction layers inside the main model.
#: Without a draft model llama-server starts with no speculative decoding at all.
_DRAFT_MODEL_SPEC_TYPES = (
    "draft-simple",
    "draft-eagle3",
    "draft-dflash",
    "draft-dflash2",
    "draft-dspark",
    "draft-lilicorr",
)
#: Draft types llama-server refuses to chain with one another.
_EXCLUSIVE_SPEC_TYPES = frozenset(
    {"draft-dflash", "draft-dflash2", "draft-dspark", "draft-lilicorr"}
)
#: MLX speculative decoding, named once for every message that reports it.
_MLX_SPEC_SUPPORT = "MLX models support only draft-simple speculative decoding with model_draft"


# Raw llama-server flags that affect the tuning plan or replace its settings.
_TUNING_VALUE_FLAGS = {
    "-c": "ctx_size",
    "--ctx-size": "ctx_size",
    "-b": "batch_size",
    "--batch-size": "batch_size",
    "-ub": "ubatch_size",
    "--ubatch-size": "ubatch_size",
    "-np": "n_parallel",
    "--parallel": "n_parallel",
    "-t": "threads",
    "--threads": "threads",
    "-tb": "threads_batch",
    "--threads-batch": "threads_batch",
    "-C": "cpu_mask",
    "--cpu-mask": "cpu_mask",
    "--cpu-strict": "cpu_strict",
    "--poll": "poll",
    "-ts": "tensor_split",
    "--tensor-split": "tensor_split",
    "-ctxcp": "ctx_checkpoints",
    "--ctx-checkpoints": "ctx_checkpoints",
    "--swa-checkpoints": "ctx_checkpoints",
    "-fitc": "fit_ctx",
    "--fit-ctx": "fit_ctx",
    "-fitt": "fit_target",
    "--fit-target": "fit_target",
    "--cache-reuse": "cache_reuse",
    "--cache-ram": "cache_ram",
    "--kv-unified-per-slot": "kv_unified_per_slot",
    "-dev": "device",
    "--device": "device",
    "-mg": "main_gpu",
    "--main-gpu": "main_gpu",
    "-sm": "split_mode",
    "--split-mode": "split_mode",
    "-fa": "flash_attn",
    "--flash-attn": "flash_attn",
    "-fit": "fit",
    "--fit": "fit",
    "-lzm": "lazy_mode",
    "--lazy-mode": "lazy_mode",
    "-lm": "load_mode",
    "--load-mode": "load_mode",
    "-ngl": "n_gpu_layers",
    "--gpu-layers": "n_gpu_layers",
    "--n-gpu-layers": "n_gpu_layers",
    "-ncmoe": "n_cpu_moe",
    "--n-cpu-moe": "n_cpu_moe",
    "--moe-cache-mib": "moe_cache_mib",
    "--moe-cache-cpu-share": "moe_cache_cpu_share",
    "-ot": "override_tensor",
    "--override-tensor": "override_tensor",
    "--spec-type": "spec_type",
    "--spec-draft-p-min": "draft_p_min",
    "--draft-p-min": "draft_p_min",
    "--spec-draft-model": "model_draft",
    "-ngld": "n_gpu_layers_draft",
    "--spec-draft-ngl": "n_gpu_layers_draft",
    "--gpu-layers-draft": "n_gpu_layers_draft",
    "--n-gpu-layers-draft": "n_gpu_layers_draft",
    "-devd": "device_draft",
    "--spec-draft-device": "device_draft",
    "--device-draft": "device_draft",
    "-ctkd": "cache_type_k_draft",
    "--spec-draft-type-k": "cache_type_k_draft",
    "--cache-type-k-draft": "cache_type_k_draft",
    "-ctvd": "cache_type_v_draft",
    "--spec-draft-type-v": "cache_type_v_draft",
    "--cache-type-v-draft": "cache_type_v_draft",
    "-md": "model_draft",
    "--model-draft": "model_draft",
    "-ctk": "cache_type_k",
    "--cache-type-k": "cache_type_k",
    "-ctv": "cache_type_v",
    "--cache-type-v": "cache_type_v",
}
_TUNING_SWITCH_FLAGS = {
    "--swa-full": ("swa_full", True),
    "--kv-unified": ("kv_unified", True),
    "-kvu": ("kv_unified", True),
    "--no-kv-unified": ("kv_unified", False),
    "-no-kvu": ("kv_unified", False),
    "--jinja": ("jinja", True),
    "--no-jinja": ("jinja", False),
    "--mlock": ("mlock", True),
    "--no-mlock": ("mlock", False),
    "--no-mmap": ("load_mode", "none"),
    "--mmap": ("load_mode", "mmap"),
    "--cache-prompt": ("cache_prompt", True),
    "--no-cache-prompt": ("cache_prompt", False),
    "-cmoe": ("cpu_moe", True),
    "--cpu-moe": ("cpu_moe", True),
    "--repack": ("repack", True),
    "-nr": ("repack", False),
    "--no-repack": ("repack", False),
}
SPECULATIVE_CONFIG_KEYS = ("spec_type", "model_draft", "spec_ngram_size_n", "spec_ngram_size_m")


def has_explicit_speculative(mapping: Mapping[str, Any]) -> bool:
    """Return True when *mapping* configures any speculative decoding setting."""
    return any(mapping.get(key) is not None for key in SPECULATIVE_CONFIG_KEYS)


def _normalize_on_off(value: str) -> str:
    lowered = value.strip().lower()
    if lowered in ("true", "1", "yes"):
        return "on"
    if lowered in ("false", "0", "no"):
        return "off"
    return lowered


def _split_flag(arg: str) -> tuple[str, str | None]:
    """Split ``--flag=value`` into ``('--flag', 'value')``, else ``(arg, None)``."""
    if arg.startswith("-") and "=" in arg:
        flag, _, val = arg.partition("=")
        return flag, val
    return arg, None


def raw_llama_tuning_overrides(extra_args: Iterable[str]) -> dict[str, Any]:
    """Read the last raw value of each flag used to choose tuning settings."""
    overrides: dict[str, Any] = {}
    args = iter(extra_args)
    for raw_arg in args:
        arg, inline_val = _split_flag(raw_arg)
        if inline_val is None and arg in _TUNING_SWITCH_FLAGS:
            skey, sval = _TUNING_SWITCH_FLAGS[arg]
            overrides[skey] = sval
            continue
        key = _TUNING_VALUE_FLAGS.get(arg)
        if key is None:
            continue
        value = inline_val if inline_val is not None else next(args, None)
        if value is None:
            continue
        if key in ("fit", "flash_attn", "lazy_mode"):
            overrides[key] = _normalize_on_off(value)
        elif key in (
            "ctx_size",
            "main_gpu",
            "n_gpu_layers_draft",
            "n_gpu_layers",
            "n_cpu_moe",
            "moe_cache_mib",
            "batch_size",
            "ubatch_size",
            "n_parallel",
            "threads",
            "threads_batch",
            "cpu_strict",
            "poll",
            "ctx_checkpoints",
            "fit_ctx",
            "cache_reuse",
            "cache_ram",
            "kv_unified_per_slot",
        ):
            try:
                overrides[key] = int(value)
            except ValueError:
                overrides[key] = value
        elif key in ("moe_cache_cpu_share", "draft_p_min"):
            try:
                overrides[key] = float(value)
            except ValueError:
                overrides[key] = value
        elif key == "override_tensor":
            existing = overrides.get(key)
            overrides[key] = [*existing, value] if isinstance(existing, list) else [value]
        else:
            overrides[key] = value
    return overrides


Workload = Literal["auto", "coding", "chat", "throughput"]

# Only these fields can be reclaimed on a later profile change. An edit to the
# saved value makes the key manual, including edits made outside the CLI.
WORKLOAD_KEYS = frozenset(
    {
        "ctx_size",
        "fit",
        "fit_ctx",
        "fit_target",
        "batch_size",
        "ubatch_size",
        "threads_batch",
        "n_parallel",
        "ctx_checkpoints",
        "cache_reuse",
        "tensor_split",
        "mlock",
        "load_mode",
    }
)


class ModelConfig(BaseModel):
    """Per-model parameters.

    Most keys map to llama-server CLI flags (snake_case → --kebab-case).
    See: https://github.com/ggml-org/llama.cpp/tree/master/tools/server

    Keys in ``_DROVE_ONLY_FIELDS`` configure drove itself (backend selection
    and the built-in ASR worker) and are never forwarded to llama-server.
    """

    model_config = ConfigDict(extra="ignore")

    # Private so tuning history cannot become a CLI flag or a global default.
    _tuning: dict[str, Any] = PrivateAttr(default_factory=dict)

    @property
    def workload(self) -> Workload:
        name = self._tuning.get("profile")
        return cast(Workload, name) if name in get_args(Workload) else "auto"

    @property
    def tuned_keys(self) -> set[str]:
        return {
            k for k in WORKLOAD_KEYS & self._tuning.keys() if getattr(self, k) == self._tuning[k]
        }

    # Context and memory
    ctx_size: int | None = None
    n_gpu_layers: int | None = None
    main_gpu: int | None = None
    tensor_split: str | None = None

    # Batching
    batch_size: int | None = None
    ubatch_size: int | None = None
    n_parallel: int | None = None  # → --parallel (number of server slots)

    # Sampling defaults
    temp: float | None = None
    top_p: float | None = None
    top_k: int | None = None

    # Performance
    threads: int | None = None
    threads_batch: int | None = None
    cpu_mask: str | None = None
    cpu_strict: int | None = Field(default=None, ge=0, le=1)
    poll: int | None = Field(default=None, ge=0, le=100)

    # Flash attention (on, off, auto)
    flash_attn: str | None = None

    @field_validator("flash_attn", mode="before")
    @classmethod
    def _coerce_flash_attn(cls, v: Any) -> str | None:
        if v is None:
            return None
        if isinstance(v, bool):
            return "on" if v else "off"
        return _normalize_on_off(str(v))

    # Rope scaling
    rope_freq_base: float | None = None
    rope_freq_scale: float | None = None

    # Quantization
    cache_type_k: str | None = None
    cache_type_v: str | None = None

    # Prompt cache / KV reuse
    cache_prompt: bool | None = None  # llama-server default: enabled
    cache_reuse: int | None = None  # min chunk size reused via KV shifting (0 = off)
    cache_ram: int | None = None  # MiB of RAM for the prompt cache (-1 = no limit, 0 = off)
    ctx_checkpoints: int | None = None
    context_shift: bool | None = None
    swa_full: bool | None = None

    # Model loading (auto, none, mmap, mlock, mmap+mlock, dio)
    load_mode: str | None = None
    lazy_mode: Literal["auto", "on", "off"] | None = None
    mlock: bool | None = None
    no_warmup: bool | None = None
    repack: bool | None = None

    @field_validator("lazy_mode", "fit", mode="before")
    @classmethod
    def _coerce_on_off(cls, v: Any) -> Any:
        """Accept TOML booleans and truthy strings for llama-server on/off flags."""
        if v is None:
            return None
        if isinstance(v, bool):
            return "on" if v else "off"
        if isinstance(v, str):
            return _normalize_on_off(v)
        return v

    # MoE offloading, GPU expert cache, and tensor placement
    cpu_moe: bool | None = None
    n_cpu_moe: int | None = Field(default=None, ge=0)
    moe_cache_mib: int | None = Field(default=None, ge=0)
    moe_cache_cpu_share: float | None = Field(default=None, ge=0.0, le=1.0)
    override_tensor: list[str] | None = None

    # Automatic device-memory fitting
    fit: Literal["on", "off"] | None = None
    fit_target: str | None = None
    fit_ctx: int | None = Field(default=None, ge=0)

    # Extra GGUF shards (e.g. standalone PLE / Engram lookup tables)
    ple: list[str] | None = None

    @field_validator("override_tensor", "ple", mode="before")
    @classmethod
    def _coerce_str_list(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, str):
            return [v]
        return v

    # Speculative decoding (draft model or model-free n-gram / prompt lookup)
    model_draft: str | None = None
    n_gpu_layers_draft: int | None = None  # → --gpu-layers-draft
    ctx_size_draft: int | None = Field(default=None, ge=0)
    draft_max: int | None = Field(default=None, ge=1)
    draft_min: int | None = Field(default=None, ge=0)
    draft_p_min: float | None = Field(default=None, ge=0.0, le=1.0)
    spec_type: str | None = None
    spec_ngram_size_n: int | None = Field(default=None, ge=1)
    spec_ngram_size_m: int | None = Field(default=None, ge=1)

    @field_validator("spec_type", mode="before")
    @classmethod
    def _validate_spec_type(cls, v: Any) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("spec_type must be a string.")
        parts = [part.strip() for part in v.split(",")]
        if not parts or any(not part for part in parts):
            raise ValueError("spec_type cannot be empty or contain empty entries.")
        invalid = [part for part in parts if part not in _VALID_SPEC_TYPES]
        if invalid:
            valid = ", ".join(sorted(_VALID_SPEC_TYPES))
            raise ValueError(
                f"Unknown spec_type {', '.join(repr(p) for p in invalid)}. Valid types: {valid}"
            )
        if len(set(parts)) != len(parts):
            raise ValueError(f"Duplicate entries in spec_type: '{v}'.")
        if "none" in parts and len(parts) > 1:
            raise ValueError("spec_type 'none' cannot be combined with other types.")
        exclusive = [part for part in parts if part in _EXCLUSIVE_SPEC_TYPES]
        if len(exclusive) > 1:
            raise ValueError(
                f"spec_type {' and '.join(exclusive)} cannot be combined: llama-server "
                "accepts only one of draft-dflash, draft-dflash2, draft-dspark and "
                "draft-lilicorr."
            )
        return ",".join(parts)

    # Multimodal
    mmproj: str | None = None

    # Escape hatch: raw llama-server arguments, appended last so they win over
    # anything drove generated (e.g. ["--no-webui", "--lora", "/path/a.gguf"]).
    extra_args: list[str] | None = None

    # Drove-specific settings (never passed to llama-server)
    runtime: str | None = None
    backend: str | None = None  # "llama" (default), "mlx", "asr", "clef", or "tts"
    asr_model: str | None = None  # onnx-asr model type, e.g. "nemo-parakeet-tdt-0.6b-v3"
    asr_quantization: str | None = None  # e.g. "int8"
    asr_device: Literal["auto", "cpu", "coreml", "cuda"] | None = None
    mlx_kv_bits: int | None = Field(default=None, ge=2, le=8)

    tts_engine: Literal["kokoro", "qwen", "chatterbox", "fish", "kitten"] | None = None
    tts_voice: str | None = None
    tts_model_dir: str | None = None  # relative to the model sidecar, or absolute
    tts_device: Literal["auto", "cpu", "cuda", "mps"] | None = None
    tts_language: str | None = None
    tts_max_chunk_chars: int | None = Field(default=None, ge=150)
    tts_normalize: bool | None = None  # Kitten: default false for multilingual safety
    tts_preset: Literal["stable", "expressive"] | None = None
    tts_memory_mb: int | None = Field(default=None, gt=0)

    def _spec_types(self) -> tuple[str, ...]:
        """Return the configured speculative decoding types in order."""
        return tuple(self.spec_type.split(",")) if self.spec_type else ()

    def validate_speculative(self, backend: str) -> list[str]:
        """Raise for speculative settings no backend can use; return keys *backend* ignores.

        Every ``draft-*`` type except the embedded ``draft-mtp`` drafts with a
        separate ``model_draft`` GGUF, so without one llama-server would start with
        no speculative decoding at all. The MLX worker supports ``draft-simple``
        with ``model_draft`` only, so it ignores every other ``spec_type`` value
        and the n-gram sizes.
        """
        needs_draft = [t for t in self._spec_types() if t in _DRAFT_MODEL_SPEC_TYPES]
        if needs_draft and not self.model_draft:
            raise ValueError(
                f"spec_type {needs_draft[0]} needs a draft model: set model_draft, "
                "or choose an n-gram spec_type or draft-mtp."
            )
        return self.mlx_ignored_keys() if backend == BACKEND_MLX else []

    def mlx_ignored_keys(self) -> list[str]:
        """Speculative keys the MLX worker ignores (it runs draft-simple with model_draft only)."""
        ignored = [key for key in _NGRAM_KEYS if getattr(self, key) is not None]
        if any(t not in _MLX_ALLOWED_SPEC_TYPES for t in self._spec_types()):
            ignored.insert(0, "spec_type")
        return ignored

    def to_llama_args(self) -> list[str]:
        """Convert config to llama-server CLI arguments."""
        if self.ctx_size_draft:
            raise ValueError("llama-server no longer supports ctx_size_draft; use ctx_size.")
        if self.flash_attn is not None and self.flash_attn not in _FLASH_ATTN_VALUES:
            # Loading tolerates it so `drove models config --unset flash_attn` can repair
            # the file; llama-server would exit on it with a less helpful message.
            raise ValueError(
                f"Invalid flash_attn '{self.flash_attn}': llama-server accepts only "
                f"{', '.join(_FLASH_ATTN_VALUES)}. Fix it in the model sidecar, "
                "_global.toml or config.toml [llama_server], e.g. "
                "drove models config <model> --unset flash_attn."
            )
        types = self._spec_types()
        ngram_types = [t for t in types if t in _NGRAM_FLAGS]
        has_ngram_sizes = self.spec_ngram_size_n is not None or self.spec_ngram_size_m is not None
        if has_ngram_sizes and len(ngram_types) > 1:
            raise ValueError(
                "spec_ngram_size_n and spec_ngram_size_m cannot be used when chaining "
                "multiple n-gram spec_types; use extra_args for per-algorithm flags."
            )
        spec_flags = _NGRAM_FLAGS[ngram_types[0]] if len(ngram_types) == 1 else {}
        if self.spec_ngram_size_n is not None and "spec_ngram_size_n" not in spec_flags:
            raise ValueError("spec_ngram_size_n requires a supported n-gram spec_type.")
        if self.spec_ngram_size_m is not None and "spec_ngram_size_m" not in spec_flags:
            raise ValueError(
                "spec_ngram_size_m requires ngram-simple, ngram-map-k or ngram-map-k4v."
            )

        # draft_min/draft_max bound the draft model when one drafts; a chain of
        # model-free n-gram types containing ngram-mod hands them to ngram-mod.
        model_free_ngram_mod = "ngram-mod" in types and not any(
            t.startswith("draft-") for t in types
        )
        draft_limit_prefix = (
            "--spec-ngram-mod-n"
            if model_free_ngram_mod and not self.model_draft
            else "--spec-draft-n"
        )
        flags = {
            **_FLAG_OVERRIDES,
            **spec_flags,
            "draft_min": f"{draft_limit_prefix}-min",
            "draft_max": f"{draft_limit_prefix}-max",
        }
        args: list[str] = []
        extra: list[str] = []
        for field, value in self.model_dump(exclude_none=True).items():
            if field in _DROVE_ONLY_FIELDS or field == "ctx_size_draft":
                continue
            if field == "extra_args":
                extra = [str(v) for v in value]
                continue
            flag = flags.get(field, "--" + field.replace("_", "-"))
            if isinstance(value, bool):
                if field in _NEGATABLE_FIELDS:
                    args.append(flag if value else "--no-" + flag.removeprefix("--"))
                elif value:
                    args.append(flag)
            elif isinstance(value, list):
                for item in value:
                    args.extend([flag, str(item)])
            else:
                args.extend([flag, str(value)])
        # Raw passthrough goes last: llama-server takes the last occurrence of a flag.
        args.extend(extra)
        return args

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)

    def layered(self, update: Mapping[str, Any]) -> ModelConfig:
        """Return this config with a higher-priority layer's *update* applied on top.

        Like ``model_copy(update=...)``, except that n-gram sizes set alongside a
        ``spec_type`` this layer replaces are dropped (see
        :func:`superseded_ngram_keys`).
        """
        stale = superseded_ngram_keys(self.to_dict(), update)
        return self.model_copy(update={**dict.fromkeys(stale), **update})


def superseded_ngram_keys(lower: Mapping[str, Any], upper: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the n-gram size keys of *lower* that *upper* makes stale.

    ``spec_ngram_size_n``/``_m`` belong to the ``spec_type`` they were set with
    (``--spec-ngram-mod-n-match`` for ngram-mod, ``--spec-ngram-simple-size-n``
    for ngram-simple, none for ngram-cache). When a higher layer such as a model
    sidecar switches ``spec_type`` without setting its own sizes, the sizes
    inherited from ``_global.toml`` would map to the wrong flag or none at all, so
    they do not carry over. Sizes from a layer that sets no ``spec_type`` are
    defaults for whichever type a higher layer picks, and are kept.
    """
    lower_type = lower.get("spec_type")
    if "spec_type" not in upper or lower_type is None or upper["spec_type"] == lower_type:
        return ()
    return tuple(key for key in _NGRAM_KEYS if key not in upper and lower.get(key) is not None)


# Safe-token shape for values handed to the ASR worker's command line.
# Not a whitelist: onnx-asr supports more model types than drove's known-repo
# table, and setting asr_model manually is the documented escape hatch.
_ASR_VALUE_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_drove_key(key: str, value: str) -> None:
    """Validate drove-specific config values when they are set via the CLI.

    Fails fast with a helpful message instead of leaving a value that only
    blows up when the backend subprocess starts.
    """
    if key == "backend":
        from drove.backend import VALID_BACKENDS

        if value.strip().lower() not in VALID_BACKENDS:
            valid = ", ".join(sorted(VALID_BACKENDS))
            raise ValueError(f"Unknown backend '{value}'. Valid backends: {valid}")
    elif key in ("asr_model", "asr_quantization") and not _ASR_VALUE_RE.match(value):
        raise ValueError(
            f"Invalid value for '{key}': '{value}'. "
            "Use letters, digits, dots, dashes, and underscores only "
            "(e.g. nemo-parakeet-tdt-0.6b-v3, int8)."
        )


# List-valued keys set from one CLI string; each entry becomes its own flag.
_LIST_CONFIG_KEYS = frozenset({"override_tensor", "ple"})
# Integer keys that must be strictly positive when set via CLI / --fix.
_POSITIVE_INT_KEYS = frozenset(
    {"ctx_size", "threads", "threads_batch", "batch_size", "ubatch_size", "n_parallel"}
)


def _parse_bool_cli(key: str, value: str) -> bool:
    """Strictly parse a CLI boolean string, raising a concise ValueError on typos."""
    lowered = value.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid boolean for '{key}': '{value}'. Expected true/false, yes/no, on/off, or 1/0."
    )


def _coerce_config_value(key: str, value: str) -> Any:
    """Coerce a CLI string into the type declared for *key* on ``ModelConfig``.

    Raises ValueError for unknown keys, so both the per-model and the global
    setter reject typos the same way.
    """
    fields = ModelConfig.model_fields
    if key not in fields:
        valid = ", ".join(sorted(fields.keys()))
        raise ValueError(f"Unknown config key '{key}'. Valid keys: {valid}")

    _validate_drove_key(key, value)
    if key == "flash_attn":
        normalized = _normalize_on_off(value)
        if normalized not in _FLASH_ATTN_VALUES:
            raise ValueError(
                f"Invalid flash_attn '{value}'. Valid values: {', '.join(_FLASH_ATTN_VALUES)}."
            )
        return normalized
    if key.startswith(("tts_", "spec_")) or key in {
        "asr_device",
        "mlx_kv_bits",
        "ctx_size_draft",
        "draft_max",
        "draft_min",
        "draft_p_min",
        "lazy_mode",
        "n_cpu_moe",
        "moe_cache_mib",
        "moe_cache_cpu_share",
        "override_tensor",
        "fit",
        "fit_ctx",
        "cpu_strict",
        "poll",
        "ple",
    }:
        raw: Any = value
        if key in _LIST_CONFIG_KEYS:
            # Several entries in one value, comma-separated (llama-server's own
            # --override-tensor list syntax): `a.gguf,b.gguf`. Not shlex: tensor
            # patterns are regexes whose backslashes must survive, and paths may
            # contain spaces.
            raw = [item.strip() for item in value.split(",") if item.strip()]
        try:
            validated = ModelConfig.model_validate({key: raw})
        except ValidationError as exc:
            first = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            raise ValueError(f"Invalid value for '{key}': '{value}' ({first}).") from None
        return getattr(validated, key)

    annotation = fields[key].annotation
    # Resolve Optional[X] → X
    origin = getattr(annotation, "__origin__", None)
    if origin is type(None):
        raise ValueError(f"Cannot set NoneType field '{key}'")

    args = getattr(annotation, "__args__", None)
    inner = args[0] if args else annotation

    if inner is bool:
        return _parse_bool_cli(key, value)
    if inner is int:
        parsed = int(value)
        if key in _POSITIVE_INT_KEYS and parsed <= 0:
            raise ValueError(f"Invalid value for '{key}': must be greater than 0 (got {parsed}).")
        return parsed
    if inner is float:
        return float(value)
    if get_origin(inner) is list:
        # Shell-style splitting so a whole argument string can be pasted in:
        #   drove models config mymodel extra_args "--lora /path/a.gguf"
        return shlex.split(value)
    return value


def coerce_model_config_value(key: str, value: str) -> Any:
    """Coerce and validate a CLI string for *key* on ``ModelConfig``."""
    return _coerce_config_value(key, value)


GLOBAL_CONFIG_FILENAME = "_global.toml"


def global_config_path(models_dir: Path) -> Path:
    """Return the path to the global model config file in the models directory."""
    return models_dir / GLOBAL_CONFIG_FILENAME


def load_global_model_config(models_dir: Path) -> ModelConfig:
    """Load global model config from _global.toml, returning defaults if absent."""
    cfg_path = global_config_path(models_dir)
    if not cfg_path.exists():
        return ModelConfig()
    with cfg_path.open("rb") as f:
        data = tomllib.load(f)
    return ModelConfig(**data)


def save_global_model_config(models_dir: Path, config: ModelConfig) -> None:
    """Write global model config to _global.toml."""
    cfg_path = global_config_path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(cfg_path, tomli_w.dumps(config.to_dict()), mode=0o666, keep_mode=True)


def set_global_model_config_key(models_dir: Path, key: str, value: str) -> ModelConfig:
    """Set a single key in the global model config, coercing the string value."""
    config = load_global_model_config(models_dir)
    coerced = _coerce_config_value(key, value)
    updated = config.model_copy(update={key: coerced})
    save_global_model_config(models_dir, updated)
    return updated


def resolve_model_relative_paths(
    model_path: Path,
    paths: Iterable[str],
    *,
    models_dir: Path | None = None,
) -> list[Path]:
    """Expand ``~`` and resolve companion paths inside *models_dir* (or the model directory)."""
    from drove.model_store import is_within  # local: model_store imports this module

    allowed_root = models_dir if models_dir is not None else model_path.parent
    resolved: list[Path] = []
    for raw in paths:
        try:
            expanded = Path(raw).expanduser()
        except RuntimeError as exc:
            raise ValueError(f"Cannot expand '~' in path {raw!r}: unknown user or home.") from exc
        candidate = expanded if expanded.is_absolute() else model_path.parent / expanded
        if not is_within(allowed_root, candidate):
            raise ValueError(
                f"Companion path '{raw}' resolves outside {allowed_root}. "
                "Place companion files inside the models directory."
            )
        resolved.append(candidate)
    return resolved


def resolve_active_mmproj_path(
    model_path: Path,
    mmproj: str | None,
    extra_args: Iterable[str] | None = None,
    *,
    models_dir: Path | None = None,
) -> Path | None:
    """Return the active vision projector path for *model_path*, or None when disabled/unset.

    A sidecar ``mmproj`` must resolve inside *models_dir* (``ValueError`` otherwise).
    An ``extra_args`` ``--mmproj`` is the verbatim escape hatch: llama-server opens it
    relative to drove's working directory, so it is resolved the same way and never
    blocks startup; one outside *models_dir* is simply not inspected (None).
    """
    from drove.model_store import is_within  # local: model_store imports this module

    selected = mmproj
    from_extra_args = False
    if extra_args is not None:
        it = iter(extra_args)
        for raw_arg in it:
            arg, inline_val = _split_flag(raw_arg)
            if arg in ("-mm", "--mmproj"):
                val = inline_val if inline_val is not None else next(it, None)
                if val is not None:
                    selected = val
                    from_extra_args = True
            elif arg == "--no-mmproj" and inline_val is None:
                selected = None
                from_extra_args = False
    if not selected:
        return None
    if not from_extra_args:
        return resolve_model_relative_paths(model_path, (selected,), models_dir=models_dir)[0]
    try:
        candidate = Path(selected).expanduser().absolute()
    except RuntimeError:
        return None
    allowed_root = models_dir if models_dir is not None else model_path.parent
    return candidate if is_within(allowed_root, candidate) else None


def config_path_for_model(model_path: Path) -> Path:
    """Return the sidecar config path for a model file."""
    return model_path.with_suffix(".toml")


def load_model_config(model_path: Path) -> ModelConfig:
    """Load per-model config from sidecar TOML, returning defaults if absent."""
    cfg_path = config_path_for_model(model_path)
    if not cfg_path.exists():
        return ModelConfig()
    with cfg_path.open("rb") as f:
        data = tomllib.load(f)
    config = ModelConfig(**data)
    if isinstance(data.get("drove_tune"), dict):
        config._tuning = data["drove_tune"]
    return config


def save_model_config(
    model_path: Path,
    config: ModelConfig,
    *,
    workload: Workload | None = None,
    tuned: dict[str, Any] | None = None,
) -> None:
    """Write per-model config to sidecar TOML file, preserving [download] section."""
    cfg_path = config_path_for_model(model_path)

    # Preserve existing [download] section if present
    existing: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("rb") as f:
            existing = tomllib.load(f)

    data = config.to_dict()
    if tuned is None:
        tuned = {k: data[k] for k in config.tuned_keys if k in data}
    profile = workload or config.workload
    if tuned or profile != "auto":
        data["drove_tune"] = {"profile": profile, **tuned}
    if "download" in existing:
        data["download"] = existing["download"]

    write_text_atomic(cfg_path, tomli_w.dumps(data), mode=0o666, keep_mode=True)


def set_model_config_key(model_path: Path, key: str, value: str) -> ModelConfig:
    """Set a single key in the model config, coercing the string value to the right type."""
    config = load_model_config(model_path)
    coerced = _coerce_config_value(key, value)
    updated = config.model_copy(update={key: coerced})
    if key == "spec_type" or key in _NGRAM_KEYS:
        if detect_backend(model_path, updated) == BACKEND_MLX and key in updated.mlx_ignored_keys():
            raise ValueError(f"{_MLX_SPEC_SUPPORT}; '{key}' applies to llama-server models.")
    # Explicitly setting even the current value pins it across profile switches.
    updated._tuning = {k: v for k, v in config._tuning.items() if k != key}
    save_model_config(model_path, updated)
    return updated


def load_download_info(model_path: Path) -> DownloadInfo | None:
    """Load download metadata from sidecar TOML, or None if absent."""
    cfg_path = config_path_for_model(model_path)
    if not cfg_path.exists():
        return None
    with cfg_path.open("rb") as f:
        data = tomllib.load(f)
    dl = data.get("download")
    if not dl:
        return None
    return DownloadInfo(**dl)


def resolve_model_alias(models_dir: Path, ref: str) -> str | None:
    """Resolve a HuggingFace reference (org/repo or org/repo:quant) to a local model name.

    Scans sidecar TOML files (recursively) for matching repo_id and optional
    quant tag.  Returns the local model name, or None if no match found.
    """
    # Parse optional quant tag
    quant: str | None
    if ":" in ref:
        repo_id, quant_tag = ref.rsplit(":", 1)
        quant = quant_tag.strip().lower() or None
    else:
        repo_id, quant = ref, None

    from drove.model_store import is_within  # local: model_store imports this module

    for p in sorted(models_dir.rglob("*.toml")):
        if p.name == GLOBAL_CONFIG_FILENAME or not is_within(models_dir, p):
            continue
        try:
            with p.open("rb") as f:
                data = tomllib.load(f)
        except Exception:
            continue
        dl = data.get("download")
        if not dl or dl.get("repo_id") != repo_id:
            continue
        stored_quant = dl.get("quant", "")
        if quant is None or (stored_quant and stored_quant.lower() == quant):
            # Model name is the parent directory relative to models_dir,
            # or the TOML stem for legacy flat files.
            if p.parent == models_dir:
                return p.stem
            return str(p.parent.relative_to(models_dir))
    return None


def save_download_info(model_path: Path, info: DownloadInfo) -> None:
    """Write download metadata to the [download] section of the sidecar TOML."""
    cfg_path = config_path_for_model(model_path)

    existing: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("rb") as f:
            existing = tomllib.load(f)

    existing["download"] = info.model_dump(exclude_none=True)
    write_text_atomic(cfg_path, tomli_w.dumps(existing), mode=0o666, keep_mode=True)
