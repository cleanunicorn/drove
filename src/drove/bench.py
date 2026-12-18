"""Empirical model parameter tuning with ``llama-bench`` and ``llama-completion``."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import psutil

from drove.gguf import GGUFModelProfile
from drove.hardware import HardwareProfile, LlamaServerCapabilities, _gguf_kv_bits
from drove.model_config import (
    _DROVE_ONLY_FIELDS,
    ModelConfig,
    Workload,
    coerce_model_config_value,
)

_MIB = 1024**2
_GIB = 1024**3

#: Ordered variable groups swept by ``benchmark_model_settings``.
BENCH_GROUPS: tuple[str, ...] = (
    "moe",
    "load",
    "kv",
    "batch",
    "threads",
    "moe_cache",
)

_GROUP_ALIASES: dict[str, str] = {
    "moe": "moe",
    "ncmoe": "moe",
    "n_cpu_moe": "moe",
    "load": "load",
    "load_mode": "load",
    "repack": "load",
    "kv": "kv",
    "flash_attn": "kv",
    "cache": "moe_cache",
    "moe_cache": "moe_cache",
    "moe-cache": "moe_cache",
    "batch": "batch",
    "ubatch": "batch",
    "threads": "threads",
    "affinity": "threads",
    "poll": "threads",
}

#: Minimum relative gain required to replace a baseline setting (avoids jitter churn).
MIN_RELATIVE_GAIN = 0.015

#: Natural-language prompt (~260 tokens) used for realistic MoE expert routing in llama-completion.
_COMPLETION_PROMPT = (
    "The lighthouse keeper had kept a logbook for thirty-one years, and in all that time he had "
    "never once written down a lie. So when the ship appeared on the horizon on the first calm "
    "morning of October, with no flag, no lights and no one on deck, he sat at his small wooden "
    "table for a long while before he picked up the pen. Below him the sea was flat and grey, "
    "and the gulls had gone quiet. He wrote the date, the hour, the barometric pressure, and the "
    "direction of the wind, then turned to the appendices on coastal navigation, tidal currents, "
    "signal lamps, harbour Soundings, and mechanical clockwork regulators before continuing his "
    "detailed technical entry:\n"
)

_PERF_PROMPT_RE = re.compile(
    r"prompt eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens\s*"
    r"\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
    re.IGNORECASE,
)
_PERF_EVAL_RE = re.compile(
    r"(?<!prompt )eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*runs\s*"
    r"\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BenchTrial:
    """One measured parameter configuration and its throughput."""

    stage: str
    runner: str
    label: str
    params: dict[str, Any]
    pp_tps: float
    tg_tps: float
    score: float
    is_baseline: bool = False
    is_winner: bool = False
    error: str | None = None


@dataclass(frozen=True)
class BenchStageSummary:
    """Outcome of sweeping one variable group."""

    stage: str
    runner: str
    baseline_label: str
    winner_label: str
    baseline_pp_tps: float
    baseline_tg_tps: float
    baseline_score: float
    winner_pp_tps: float
    winner_tg_tps: float
    winner_score: float
    updates: dict[str, Any]
    trials: tuple[BenchTrial, ...] = ()

    @property
    def compared(self) -> bool:
        valid = [trial for trial in self.trials if trial.error is None and trial.score > 0]
        return any(t.is_baseline for t in valid) and any(not t.is_baseline for t in valid)

    @property
    def speedup_pct(self) -> float:
        if self.baseline_score <= 0:
            return 0.0
        return (self.winner_score / self.baseline_score - 1.0) * 100.0


@dataclass(frozen=True)
class BenchReport:
    """Complete empirical benchmark report for one GGUF model."""

    model_name: str
    workload: Workload
    llama_bench_bin: str
    llama_completion_bin: str | None
    fixed_keys: tuple[str, ...]
    fixed_values: dict[str, Any]
    baseline_settings: dict[str, Any]
    recommended_settings: dict[str, Any]
    changed_settings: dict[str, Any]
    cleared_keys: tuple[str, ...]
    reasons: dict[str, str]
    baseline_pp_tps: float
    baseline_tg_tps: float
    baseline_score: float
    final_pp_tps: float
    final_tg_tps: float
    final_score: float
    stages: tuple[BenchStageSummary, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def speedup_pct(self) -> float:
        if self.baseline_score <= 0:
            return 0.0
        return (self.final_score / self.baseline_score - 1.0) * 100.0

    @property
    def completed_groups(self) -> tuple[str, ...]:
        """Only count sweeps that compared the baseline to a usable alternative."""
        return tuple(stage.stage for stage in self.stages if stage.compared)

    @property
    def verified(self) -> bool:
        return bool(self.completed_groups) and self.baseline_score > 0 and self.final_score > 0

    def to_json_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["completed_groups"] = list(self.completed_groups)
        data["verified"] = self.verified
        data["speedup_pct"] = round(self.speedup_pct, 2)
        return data


def parse_fixed_params(specs: Iterable[str]) -> tuple[set[str], dict[str, Any]]:
    """Parse ``--fix KEY`` / ``--fix KEY=VALUE`` options into ``(fixed_keys, fixed_values)``.

    Tokens without ``=`` may list several comma-separated keys (``--fix ctx_size,flash_attn``).
    Tokens containing ``=`` keep commas inside the value intact (``--fix tensor_split=3,1``).
    """
    valid_fields = set(ModelConfig.model_fields) - set(_DROVE_ONLY_FIELDS) - {"extra_args"}
    fixed_keys: set[str] = set()
    fixed_values: dict[str, Any] = {}

    for raw in specs:
        entry = raw.strip()
        if not entry:
            continue
        if "=" in entry:
            key, _, raw_val = entry.partition("=")
            key = key.strip().replace("-", "_")
            if key not in valid_fields:
                valid = ", ".join(sorted(valid_fields))
                raise ValueError(f"Unknown or non-tunable fixed key '{key}'. Valid keys: {valid}")
            val_str = raw_val.strip()
            if not val_str:
                raise ValueError(f"Missing value after '=' in --fix '{entry}'.")
            coerced = coerce_model_config_value(key, val_str)
            fixed_keys.add(key)
            fixed_values[key] = coerced
        else:
            for part in entry.split(","):
                key = part.strip().replace("-", "_")
                if not key:
                    continue
                if key not in valid_fields:
                    valid = ", ".join(sorted(valid_fields))
                    raise ValueError(
                        f"Unknown or non-tunable fixed key '{key}'. Valid keys: {valid}"
                    )
                fixed_keys.add(key)

    return fixed_keys, fixed_values


def parse_bench_groups(raw: str | None) -> tuple[str, ...]:
    """Parse a comma-separated ``--bench-vars`` string into canonical ordered group names."""
    if raw is None or not raw.strip() or raw.strip().lower() == "all":
        return BENCH_GROUPS
    requested: set[str] = set()
    for token in raw.split(","):
        cleaned = token.strip().lower()
        if not cleaned:
            continue
        if cleaned == "all":
            return BENCH_GROUPS
        mapped = _GROUP_ALIASES.get(cleaned)
        if mapped is None:
            valid = ", ".join(BENCH_GROUPS)
            raise ValueError(f"Unknown benchmark variable group '{token.strip()}'. Valid: {valid}")
        requested.add(mapped)
    if not requested:
        return BENCH_GROUPS
    return tuple(g for g in BENCH_GROUPS if g in requested)


def resolve_sibling_binary(llama_server_bin: str, tool_name: str) -> str | None:
    """Locate a sibling llama.cpp CLI tool (``llama-bench``, ``llama-completion``).

    Checks the directory of *llama_server_bin*, its resolved symlink target directory
    (e.g. ``~/.local/share/drove/llama.cpp/llama-bXXXX/``), and finally ``PATH``.
    """
    candidates: list[Path] = []
    if llama_server_bin:
        found = shutil.which(llama_server_bin)
        server_path = Path(found) if found else Path(llama_server_bin).expanduser()
        candidates.append(server_path.parent / tool_name)
        try:
            resolved_dir = server_path.resolve().parent
            if resolved_dir != server_path.parent:
                candidates.append(resolved_dir / tool_name)
        except OSError:
            pass

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(tool_name)


def workload_turn_weights(workload: Workload) -> tuple[float, float]:
    """Representative ``(prompt_tokens, gen_tokens)`` turn shape for *workload*."""
    return {
        "chat": (1024.0, 256.0),
        "auto": (2048.0, 256.0),
        "coding": (4096.0, 256.0),
        "throughput": (4096.0, 512.0),
    }[workload]


def score_throughput(pp_tps: float, tg_tps: float, workload: Workload = "auto") -> float:
    """Compute effective turn throughput (tokens/s) from prefill and decode speeds."""
    if pp_tps <= 0 and tg_tps <= 0:
        return 0.0
    if tg_tps <= 0:
        return max(0.0, pp_tps)
    if pp_tps <= 0:
        return max(0.0, tg_tps)
    w_pp, w_tg = workload_turn_weights(workload)
    turn_seconds = (w_pp / pp_tps) + (w_tg / tg_tps)
    if turn_seconds <= 0 or not math.isfinite(turn_seconds):
        return 0.0
    return (w_pp + w_tg) / turn_seconds


def _all_moe_block_cutoff(profile: GGUFModelProfile) -> int:
    """Return an ``--n-cpu-moe`` value that offloads every MoE block in *profile*."""
    if profile.expert_block_bytes:
        return max(idx for idx, _ in profile.expert_block_bytes) + 1
    blocks = (profile.metadata.block_count or 0) + (profile.metadata.nextn_predict_layers or 0)
    return max(blocks, 128)


def _normalize_flash_attn_json(val: Any) -> str:
    if isinstance(val, bool):
        return "on" if val else "off"
    text = str(val).strip().lower()
    if text in ("1", "on", "true", "enabled"):
        return "on"
    if text in ("0", "off", "false", "disabled"):
        return "off"
    return "auto"


def _normalize_mask(mask: Any) -> str:
    text = str(mask or "0x0").strip().lower()
    if not text or text in ("0", "0x0", "0x00"):
        return "0x0"
    try:
        val = int(text, 16) if text.startswith("0x") else int(text)
        return "0x0" if val == 0 else hex(val)
    except ValueError:
        return text


def parse_llama_bench_jsonl(output: str) -> list[dict[str, Any]]:
    """Parse ``llama-bench -o jsonl`` (or ``-o json``) stdout into normalized row dicts."""
    stripped = output.strip()
    if not stripped:
        return []
    rows: list[dict[str, Any]] = []
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                rows.extend(item for item in parsed if isinstance(item, dict))
                return rows
        except json.JSONDecodeError:
            pass
    for line in stripped.splitlines():
        line_s = line.strip()
        if not line_s.startswith("{"):
            continue
        try:
            obj = json.loads(line_s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "avg_ts" in obj:
            rows.append(obj)
    return rows


def parse_llama_completion_perf(output: str) -> tuple[float, float] | None:
    """Extract ``(pp_tps, tg_tps)`` from ``llama-completion --perf`` log output."""
    pp_matches = _PERF_PROMPT_RE.findall(output)
    tg_matches = _PERF_EVAL_RE.findall(output)
    if not pp_matches or not tg_matches:
        return None
    try:
        pp_tps = float(pp_matches[-1][1])
        tg_tps = float(tg_matches[-1][1])
    except ValueError, IndexError:
        return None
    if pp_tps <= 0 or tg_tps <= 0:
        return None
    return pp_tps, tg_tps


def _preferred_cpu_mask(hw: HardwareProfile, settings: Mapping[str, Any]) -> str | None:
    """Compute the hex CPU affinity mask ``ServerManager`` uses on Linux, if active."""
    if settings.get("cpu_mask"):
        norm = _normalize_mask(settings["cpu_mask"])
        return None if norm == "0x0" else norm
    if settings.get("cpu_strict") == 0:
        return None
    preferred = hw.preferred_cpus
    threads = settings.get("threads")
    threads_batch = settings.get("threads_batch")
    if (
        hw.is_linux
        and preferred
        and isinstance(threads, int)
        and 0 < threads <= len(preferred)
        and (
            threads_batch is None
            or (isinstance(threads_batch, int) and 0 < threads_batch <= len(preferred))
        )
    ):
        return hex(sum(1 << cpu for cpu in preferred))
    return None


def build_llama_bench_command(
    bench_bin: str,
    model_path: Path,
    profile: GGUFModelProfile,
    hw: HardwareProfile,
    base: Mapping[str, Any],
    sweep: Mapping[str, Iterable[Any]] | None = None,
    *,
    n_prompt: int = 256,
    n_gen: int = 64,
    repetitions: int = 1,
    no_warmup: bool = False,
    bench_flags: set[str] | None = None,
) -> list[str]:
    """Build a ``llama-bench -o jsonl`` command from effective settings and sweep lists.

    Note ``llama-bench`` uses ``,`` as its parameter-sweep separator, ``/`` inside
    ``--device`` and ``--tensor-split``, and ``;`` inside ``--override-tensor``.
    """
    sweep = sweep or {}

    def fmt_vals(key: str, default: Any, transform: Callable[[Any], str] = str) -> str:
        if key in sweep:
            return ",".join(transform(v) for v in sweep[key])
        return transform(default)

    ngl = base.get("n_gpu_layers", -1 if hw.has_gpu else 0)
    if base.get("fit") == "on" and "n_gpu_layers" not in base:
        ngl = -1

    if "n_cpu_moe" in sweep:
        ncmoe_arg = ",".join(str(int(v)) for v in sweep["n_cpu_moe"])
    elif base.get("cpu_moe") is True:
        ncmoe_arg = str(_all_moe_block_cutoff(profile))
    else:
        ncmoe_arg = str(int(base.get("n_cpu_moe") or 0))

    threads_default = int(base.get("threads") or hw.perf_cores or 4)
    batch_default = int(base.get("batch_size") or 2048)
    ubatch_default = int(base.get("ubatch_size") or 512)
    fa_default = str(base.get("flash_attn") or ("on" if hw.is_tunable else "auto"))
    ctk_default = str(base.get("cache_type_k") or "f16")
    ctv_default = str(base.get("cache_type_v") or "f16")
    lm_default = str(base.get("load_mode") or "auto")
    lzm_default = str(base.get("lazy_mode") or "auto")
    repack_default = 0 if base.get("repack") is False else 1
    poll_default = int(base["poll"]) if base.get("poll") is not None else 50

    auto_mask = _preferred_cpu_mask(hw, base)
    mask_default = auto_mask or "0x0"
    strict_default = (
        int(base["cpu_strict"])
        if base.get("cpu_strict") is not None
        else (1 if auto_mask is not None else 0)
    )

    cmd = [
        bench_bin,
        "-m",
        str(model_path),
        "-o",
        "jsonl",
        "-r",
        str(max(1, repetitions)),
        "-p",
        str(max(0, n_prompt)),
        "-n",
        str(max(0, n_gen)),
        "-ngl",
        fmt_vals("n_gpu_layers", ngl),
        "-ncmoe",
        ncmoe_arg,
        "-b",
        fmt_vals("batch_size", batch_default),
        "-ub",
        fmt_vals("ubatch_size", ubatch_default),
        "-ctk",
        fmt_vals("cache_type_k", ctk_default),
        "-ctv",
        fmt_vals("cache_type_v", ctv_default),
        "-fa",
        fmt_vals("flash_attn", fa_default),
        "-t",
        fmt_vals("threads", threads_default),
        "-C",
        fmt_vals("cpu_mask", mask_default, _normalize_mask),
        "--cpu-strict",
        fmt_vals("cpu_strict", strict_default, lambda v: "1" if bool(int(v)) else "0"),
        "--poll",
        fmt_vals("poll", poll_default),
    ]
    if bench_flags is None or "-lm" in bench_flags:
        cmd.extend(["-lm", fmt_vals("load_mode", lm_default)])
    if bench_flags is None or "-lzm" in bench_flags:
        cmd.extend(["-lzm", fmt_vals("lazy_mode", lzm_default)])
    if bench_flags is None or "--repack" in bench_flags:
        cmd.extend(
            ["--repack", fmt_vals("repack", repack_default, lambda v: "1" if bool(v) else "0")]
        )
    if no_warmup:
        cmd.append("--no-warmup")
    if base.get("fit_target"):
        cmd.extend(["-fitt", str(base["fit_target"]).replace(",", "/")])
    if base.get("fit_ctx"):
        cmd.extend(["-fitc", str(base["fit_ctx"])])
    if base.get("split_mode"):
        cmd.extend(["-sm", str(base["split_mode"])])
    if base.get("main_gpu") is not None:
        cmd.extend(["-mg", str(base["main_gpu"])])
    if base.get("device"):
        cmd.extend(["-dev", str(base["device"]).replace(",", "/")])
    if base.get("tensor_split"):
        cmd.extend(["-ts", str(base["tensor_split"]).replace(",", "/")])
    overrides = base.get("override_tensor")
    if overrides:
        joined = ";".join(overrides) if isinstance(overrides, (list, tuple)) else str(overrides)
        cmd.extend(["-ot", joined])
    return cmd


#: ModelConfig fields supported directly by ``llama-completion`` (excludes server-only flags).
_COMPLETION_SUPPORTED_FIELDS = frozenset(
    {
        "ctx_size",
        "n_gpu_layers",
        "main_gpu",
        "tensor_split",
        "batch_size",
        "ubatch_size",
        "threads",
        "threads_batch",
        "cpu_mask",
        "cpu_strict",
        "poll",
        "flash_attn",
        "rope_freq_base",
        "rope_freq_scale",
        "cache_type_k",
        "cache_type_v",
        "swa_full",
        "load_mode",
        "lazy_mode",
        "repack",
        "cpu_moe",
        "n_cpu_moe",
        "moe_cache_mib",
        "moe_cache_cpu_share",
        "override_tensor",
        "fit",
        "fit_target",
        "fit_ctx",
    }
)


def build_llama_completion_command(
    completion_bin: str,
    model_path: Path,
    hw: HardwareProfile,
    settings: Mapping[str, Any],
    *,
    n_gen: int = 128,
) -> list[str]:
    """Build a single-shot ``llama-completion --perf`` command honoring full MoE cache flags."""
    cfg_dict = {
        k: v for k, v in settings.items() if k in _COMPLETION_SUPPORTED_FIELDS and v is not None
    }
    model_cfg = ModelConfig(**cfg_dict)

    cmd = [
        completion_bin,
        "--model",
        str(model_path),
        "--no-conversation",
        "--single-turn",
        "--simple-io",
        "--no-display-prompt",
        "--ignore-eos",
        "--perf",
        "--temp",
        "0",
        "-p",
        _COMPLETION_PROMPT,
        "-n",
        str(max(16, n_gen)),
    ]
    auto_mask = _preferred_cpu_mask(hw, settings)
    if auto_mask is not None and model_cfg.cpu_mask is None and model_cfg.cpu_strict is None:
        cmd.extend(["--cpu-mask", auto_mask, "--cpu-strict", "1"])
    cmd.extend(model_cfg.to_llama_args())
    return cmd


def _kv_vram_bytes(
    profile: GGUFModelProfile,
    settings: Mapping[str, Any],
    ctx_size: int,
) -> int:
    bits_per_tok = _gguf_kv_bits(profile, dict(settings))
    return (max(1024, ctx_size) * bits_per_tok) // 8


def _non_expert_gpu_bytes(profile: GGUFModelProfile, settings: Mapping[str, Any]) -> int:
    ple_off = settings.get("lazy_mode") == "on" or "per_layer_token_embd=CPU" in (
        settings.get("override_tensor") or ()
    )
    return profile.non_expert_bytes if ple_off else profile.non_expert_bytes + profile.ple_bytes


def _candidate_thread_counts(hw: HardwareProfile, current: int) -> list[int]:
    perf = hw.perf_cores or current or 4
    logical = hw.logical_cpus or perf
    raw = {
        current,
        max(1, perf // 2),
        max(1, (perf * 2) // 3),
        max(1, perf - 2),
        perf,
    }
    if logical > perf:
        raw.add((perf + logical) // 2)
        if logical - 2 > perf:
            raw.add(logical - 2)
        raw.add(logical)
    return sorted(n for n in raw if n >= 1)


def _candidate_ncmoe_cutoffs(
    hw: HardwareProfile,
    profile: GGUFModelProfile,
    settings: Mapping[str, Any],
    ctx_size: int,
) -> list[int]:
    """Return VRAM-safe ``n_cpu_moe`` layer cutoffs that leave room for *ctx_size* KV cache."""
    if not profile.is_moe or hw.is_apple_silicon or hw.gpu_vram_bytes <= 0:
        return []
    vram = hw.gpu_vram_bytes
    non_exp = _non_expert_gpu_bytes(profile, settings)
    kv_bytes = _kv_vram_bytes(profile, settings, ctx_size)
    all_cutoff = _all_moe_block_cutoff(profile)
    candidates: set[int] = {all_cutoff}
    if isinstance(cur := settings.get("n_cpu_moe"), int) and cur >= 0:
        candidates.add(cur)

    # Test cutoffs with 768 MiB, 1280 MiB, and 2048 MiB compute headroom.
    for reserve_mib in (768, 1280, 2048):
        free_for_experts = vram - non_exp - kv_bytes - reserve_mib * _MIB
        if free_for_experts <= 0:
            continue
        if profile.expert_block_bytes:
            remaining = sum(sz for _, sz in profile.expert_block_bytes)
            if remaining <= free_for_experts:
                candidates.add(0)
                continue
            for blk_idx, sz in profile.expert_block_bytes:
                remaining -= sz
                if remaining <= free_for_experts:
                    candidates.add(blk_idx + 1)
                    break
        elif (blocks := profile.metadata.block_count or 0) > 1 and profile.routed_expert_bytes > 0:
            per_layer = profile.routed_expert_bytes / blocks
            gpu_layers = min(blocks, int(free_for_experts // per_layer))
            if gpu_layers >= 1:
                candidates.add(max(0, blocks - gpu_layers))

    return sorted(candidates)


def _candidate_moe_cache_mibs(
    hw: HardwareProfile,
    profile: GGUFModelProfile,
    settings: Mapping[str, Any],
    ctx_size: int,
) -> list[int]:
    """Return candidate ``moe_cache_mib`` sizes around available VRAM after KV cache."""
    gpu_count = max(1, hw.gpu_count)
    device_vram = hw.gpu_vram_bytes // gpu_count
    if device_vram <= 0:
        return []
    per_dev_non_exp = _non_expert_gpu_bytes(profile, settings) // gpu_count
    per_dev_kv = _kv_vram_bytes(profile, settings, ctx_size) // gpu_count
    raw_free = device_vram - per_dev_non_exp - per_dev_kv

    # Hard upper bound: all device VRAM after non-expert weights and 512 MiB CUDA work reserve.
    # Hybrid linear/full-attention models (e.g. Qwen4 GDN) use far less KV VRAM than
    # full-layer estimates predict, so also step upward from baseline and let live
    # context allocation at effective_ctx enforce the exact ceiling.
    hard_cap_mib = int(
        min(
            profile.routed_expert_bytes // _MIB + 256,
            max(0, ((device_vram - per_dev_non_exp - 512 * _MIB) // (256 * _MIB)) * 256),
        )
    )
    est_max_mib = int(
        min(
            hard_cap_mib,
            max(0, ((raw_free - 512 * _MIB) // (256 * _MIB)) * 256),
        )
    )
    baseline = int(settings.get("moe_cache_mib") or 0)
    sizes: set[int] = set()
    if baseline >= 512:
        sizes.add(baseline)
        for delta in (-512, 512, 1024, 1536):
            stepped = ((baseline + delta) // 256) * 256
            if 512 <= stepped <= hard_cap_mib:
                sizes.add(stepped)
    for reserve_mib in (2048, 1536, 1024, 640):
        cand = int(((raw_free - reserve_mib * _MIB) // (256 * _MIB)) * 256)
        if 512 <= cand <= est_max_mib:
            sizes.add(cand)
    if est_max_mib >= 512:
        sizes.add(est_max_mib)
    return sorted(sizes)


def _can_pin_host_weights(
    hw: HardwareProfile,
    profile: GGUFModelProfile,
    settings: Mapping[str, Any],
    *,
    available_ram_bytes: int | None = None,
) -> tuple[bool, bool]:
    """Return ``(can_use_load_mode_none, can_use_load_mode_dio)`` for CUDA pinned experts."""
    if hw.gpu_backend != "cuda":
        return False, False
    avail = available_ram_bytes
    if avail is None:
        try:
            avail = int(psutil.virtual_memory().available)
        except Exception:
            avail = int(hw.total_memory_bytes * 0.75)
    lazy_ple = settings.get("lazy_mode") == "on" and profile.has_ple
    host_loaded = profile.active_weight_bytes if lazy_ple else profile.total_bytes
    if settings.get("cpu_moe") is True:
        host_resident = profile.routed_expert_bytes + (0 if lazy_ple else profile.ple_bytes)
    elif isinstance(cutoff := settings.get("n_cpu_moe"), int) and cutoff > 0:
        if profile.expert_block_bytes:
            host_resident = sum(sz for idx, sz in profile.expert_block_bytes if idx < cutoff)
        else:
            blocks = max(1, profile.metadata.block_count or 1)
            host_resident = int(profile.routed_expert_bytes * min(1.0, cutoff / blocks))
    else:
        host_resident = host_loaded
    if host_resident <= 0:
        return False, False
    can_dio = host_resident + 4 * _GIB <= avail
    can_none = 2 * host_resident + 4 * _GIB <= avail
    return can_none, can_dio


RunnerFn = Callable[[list[str], float], subprocess.CompletedProcess[str]]


def _default_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _format_params_label(params: Mapping[str, Any]) -> str:
    if not params:
        return "baseline"
    parts: list[str] = []
    for k, v in params.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:g}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def _paired_rates[K](
    rows: list[dict[str, Any]], key: Callable[[dict[str, Any]], K]
) -> dict[K, dict[str, float]]:
    """Pair prefill and decode rows by candidate, ignoring incomplete measurements."""
    rates: dict[K, dict[str, float]] = {}
    for row in rows:
        metric = "tg" if int(row.get("n_gen", 0)) > 0 else "pp"
        if metric == "pp" and not int(row.get("n_prompt", 0)):
            continue
        rates.setdefault(key(row), {})[metric] = float(row["avg_ts"])
    return {k: m for k, m in rates.items() if m.get("pp", 0) > 0 and m.get("tg", 0) > 0}


def _best_candidate[K](
    rates: dict[K, dict[str, float]], baseline: K, workload: Workload
) -> tuple[K, float]:
    """Keep the current setting unless a candidate clears the noise threshold."""
    winner = baseline
    best = score_throughput(rates[baseline]["pp"], rates[baseline]["tg"], workload)
    for candidate, metrics in rates.items():
        score = score_throughput(metrics["pp"], metrics["tg"], workload)
        if score > best * (1 + MIN_RELATIVE_GAIN):
            winner, best = candidate, score
    return winner, best


@dataclass
class _BenchmarkRun:
    """Inputs and evolving settings shared by the ordered, independent sweeps."""

    model_path: Path
    profile: GGUFModelProfile
    hw: HardwareProfile
    caps: LlamaServerCapabilities
    workload: Workload
    llama_bench_bin: str
    llama_completion_bin: str | None
    bench_flags: set[str] | None
    enabled_groups: tuple[str, ...]
    n_prompt: int
    n_gen: int
    repetitions: int
    timeout_seconds: float
    available_ram_bytes: int | None
    runner: RunnerFn
    progress_cb: Callable[[str], None] | None
    working: dict[str, Any]
    locked: set[str]
    notes: list[str] = field(default_factory=list)
    stages: list[BenchStageSummary] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)

    @property
    def effective_ctx(self) -> int:
        return int(
            self.working.get("ctx_size")
            or self.working.get("fit_ctx")
            or self.profile.metadata.context_length
            or 8192
        )

    @property
    def is_gpu(self) -> bool:
        return (
            self.hw.has_gpu
            and self.working.get("n_gpu_layers") != 0
            and self.working.get("device") != "none"
        )

    @property
    def is_discrete_gpu(self) -> bool:
        return self.is_gpu and not self.hw.is_apple_silicon and self.hw.gpu_vram_bytes > 0

    @property
    def can_change_offload(self) -> bool:
        return "moe" in self.enabled_groups and not (
            {"cpu_moe", "n_cpu_moe", "moe_cache_mib", "moe_cache_cpu_share"} & self.locked
        )

    @property
    def defer_moe_to_cache(self) -> bool:
        return (
            self.working.get("cpu_moe") is True
            and "moe_cache" in self.enabled_groups
            and self.llama_completion_bin is not None
            and self.caps.cpu_moe
            and self.caps.moe_cache_mib
            and self.is_discrete_gpu
            and self.profile.is_moe
        )

    def notify(self, msg: str) -> None:
        if self.progress_cb is not None:
            self.progress_cb(msg)

    def bench_rows(
        self,
        cfg: Mapping[str, Any],
        sweep: Mapping[str, Iterable[Any]] | None = None,
        *,
        pp: int | None = None,
        tg: int | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        cmd = build_llama_bench_command(
            self.llama_bench_bin,
            self.model_path,
            self.profile,
            self.hw,
            cfg,
            sweep,
            n_prompt=self.n_prompt if pp is None else pp,
            n_gen=self.n_gen if tg is None else tg,
            repetitions=self.repetitions,
            bench_flags=self.bench_flags,
        )
        try:
            proc = self.runner(cmd, self.timeout_seconds)
        except (OSError, subprocess.SubprocessError) as exc:
            return [], str(exc)
        if proc.returncode != 0:
            detail = (proc.stderr or "").strip().splitlines()
            return [], detail[-1] if detail else f"llama-bench exited with {proc.returncode}"
        rows = parse_llama_bench_jsonl(proc.stdout)
        if rows:
            return rows, None
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        tail = err.splitlines()[-1] if err else f"exit code {proc.returncode}"
        return [], tail

    def completion_point(
        self,
        cfg: Mapping[str, Any],
    ) -> tuple[float, float, str | None]:
        if not self.llama_completion_bin:
            return 0.0, 0.0, "llama-completion binary not found"
        cmd = build_llama_completion_command(
            self.llama_completion_bin,
            self.model_path,
            self.hw,
            cfg,
            n_gen=self.n_gen,
        )
        try:
            proc = self.runner(cmd, self.timeout_seconds)
        except (OSError, subprocess.SubprocessError) as exc:
            return 0.0, 0.0, str(exc)
        combined_out = f"{proc.stdout}\n{proc.stderr}"
        if proc.returncode != 0:
            lines = [ln.strip() for ln in combined_out.splitlines() if ln.strip()]
            return 0.0, 0.0, (lines[-1] if lines else f"exit code {proc.returncode}")
        parsed = parse_llama_completion_perf(combined_out)
        if parsed is None:
            return 0.0, 0.0, "no timing output from llama-completion --perf"
        return parsed[0], parsed[1], None


def _sweep_moe(run: _BenchmarkRun) -> None:
    if not (
        run.can_change_offload
        and run.profile.is_moe
        and run.is_discrete_gpu
        and not run.defer_moe_to_cache
    ):
        return
    cutoffs = _candidate_ncmoe_cutoffs(run.hw, run.profile, run.working, run.effective_ctx)
    if len(cutoffs) > 1:
        run.notify(f"Benchmarking MoE layer offload cutoffs ({', '.join(map(str, cutoffs))}) ...")
        all_cut = _all_moe_block_cutoff(run.profile)
        base_cut = (
            all_cut
            if run.working.get("cpu_moe") is True
            else int(run.working.get("n_cpu_moe") or 0)
        )
        rows, err = run.bench_rows(run.working, {"n_cpu_moe": cutoffs})
        if rows:
            by_cut = _paired_rates(rows, lambda r: int(r.get("n_cpu_moe", 0)))
            if base_cut in by_cut and len(by_cut) > 1:
                base_metrics = by_cut[base_cut]
                base_score = score_throughput(base_metrics["pp"], base_metrics["tg"], run.workload)
                best_cut, best_score = _best_candidate(by_cut, base_cut, run.workload)
                trials = tuple(
                    BenchTrial(
                        stage="moe",
                        runner="llama-bench",
                        label=f"n_cpu_moe={c}",
                        params={"n_cpu_moe": c},
                        pp_tps=m["pp"],
                        tg_tps=m["tg"],
                        score=score_throughput(m["pp"], m["tg"], run.workload),
                        is_baseline=(c == base_cut),
                        is_winner=(c == best_cut),
                    )
                    for c, m in sorted(by_cut.items())
                )
                updates: dict[str, Any] = {}
                if best_cut != base_cut:
                    if best_cut >= all_cut and run.caps.cpu_moe:
                        updates = {"cpu_moe": True, "n_cpu_moe": None}
                        run.working["cpu_moe"] = True
                        run.working.pop("n_cpu_moe", None)
                        run.reasons["cpu_moe"] = (
                            f"llama-bench: full CPU MoE offload ({best_score:.1f} eff tok/s)"
                        )
                    else:
                        updates = {
                            "n_cpu_moe": best_cut,
                            "cpu_moe": None,
                            "moe_cache_mib": None,
                            "moe_cache_cpu_share": None,
                        }
                        run.working["n_cpu_moe"] = best_cut
                        for k in ("cpu_moe", "moe_cache_mib", "moe_cache_cpu_share"):
                            run.working.pop(k, None)
                        win_m = by_cut[best_cut]
                        run.reasons["n_cpu_moe"] = (
                            f"llama-bench: offload {best_cut} MoE block(s) "
                            f"({win_m['pp']:.1f} pp / {win_m['tg']:.1f} tg tok/s)"
                        )
                run.stages.append(
                    BenchStageSummary(
                        stage="moe",
                        runner="llama-bench",
                        baseline_label=f"n_cpu_moe={base_cut}",
                        winner_label=f"n_cpu_moe={best_cut}",
                        baseline_pp_tps=base_metrics["pp"],
                        baseline_tg_tps=base_metrics["tg"],
                        baseline_score=base_score,
                        winner_pp_tps=by_cut[best_cut]["pp"],
                        winner_tg_tps=by_cut[best_cut]["tg"],
                        winner_score=best_score,
                        updates=updates,
                        trials=trials,
                    )
                )
        elif err:
            run.notes.append(f"MoE cutoff sweep skipped ({err}).")


def _sweep_load(run: _BenchmarkRun) -> None:
    cur_lm = str(run.working.get("load_mode") or "auto")
    cur_lzm = str(run.working.get("lazy_mode") or "auto")
    cur_repack = run.working.get("repack") is not False

    lm_cands = [cur_lm]
    if "load_mode" not in run.locked:
        can_none, can_dio = _can_pin_host_weights(
            run.hw, run.profile, run.working, available_ram_bytes=run.available_ram_bytes
        )
        # On Linux/macOS, "auto" is mmap; avoid reloading 35+ GB weights twice for both.
        if cur_lm not in ("auto", "mmap"):
            lm_cands.append("mmap")
        if can_none and "none" not in lm_cands:
            lm_cands.append("none")
        elif can_dio and not can_none and "dio" not in lm_cands:
            lm_cands.append("dio")

    lzm_cands = [cur_lzm]
    if "lazy_mode" not in run.locked and run.profile.has_ple and run.caps.lazy_mode:
        avail = run.available_ram_bytes
        if avail is None:
            try:
                avail = int(psutil.virtual_memory().available)
            except Exception:
                avail = 0
        if avail > 0 and run.profile.total_bytes <= int(avail * 0.50) and "off" not in lzm_cands:
            lzm_cands.append("off")

    # On CUDA/ROCm, host weights use device-pinned/host buffers where CPU extra_bufts
    # (repack) do not apply unless --no-host is set; sweep repack on CPU-only runs.
    repack_cands = [cur_repack]
    if "repack" not in run.locked and not run.is_gpu:
        if (not cur_repack) not in repack_cands:
            repack_cands.append(not cur_repack)

    combos = [(lm, lzm, rpk) for lm in lm_cands for lzm in lzm_cands for rpk in repack_cands]
    if len(combos) > 1:
        run.notify(f"Benchmarking load/lazy/repack modes ({len(combos)} combinations) ...")
        sweep_args: dict[str, Iterable[Any]] = {}
        if len(lm_cands) > 1:
            sweep_args["load_mode"] = lm_cands
        if len(lzm_cands) > 1:
            sweep_args["lazy_mode"] = lzm_cands
        if len(repack_cands) > 1:
            sweep_args["repack"] = [1 if r else 0 for r in repack_cands]

        rows, err = run.bench_rows(run.working, sweep_args)
        if rows:
            by_combo = _paired_rates(
                rows,
                lambda r: (
                    str(r.get("load_mode") or cur_lm),
                    str(r.get("lazy_mode") or cur_lzm),
                    bool(r.get("repack", cur_repack)),
                ),
            )
            base_load = (cur_lm, cur_lzm, cur_repack)
            if base_load in by_combo and len(by_combo) > 1:
                base_m = by_combo[base_load]
                base_sc = score_throughput(base_m["pp"], base_m["tg"], run.workload)
                best_load, best_sc = _best_candidate(by_combo, base_load, run.workload)
                trials = tuple(
                    BenchTrial(
                        stage="load",
                        runner="llama-bench",
                        label=f"load_mode={lk[0]}, lazy_mode={lk[1]}, repack={lk[2]}",
                        params={"load_mode": lk[0], "lazy_mode": lk[1], "repack": lk[2]},
                        pp_tps=m["pp"],
                        tg_tps=m["tg"],
                        score=score_throughput(m["pp"], m["tg"], run.workload),
                        is_baseline=(lk == base_load),
                        is_winner=(lk == best_load),
                    )
                    for lk, m in by_combo.items()
                )
                updates: dict[str, Any] = {}
                win_m = by_combo[best_load]
                if best_load[0] != cur_lm and "load_mode" not in run.locked:
                    updates["load_mode"] = best_load[0]
                    run.working["load_mode"] = best_load[0]
                    run.reasons["load_mode"] = (
                        f"llama-bench: load_mode={best_load[0]} "
                        f"({win_m['pp']:.1f} pp / {win_m['tg']:.1f} tg tok/s)"
                    )
                if best_load[1] != cur_lzm and "lazy_mode" not in run.locked:
                    updates["lazy_mode"] = best_load[1]
                    run.working["lazy_mode"] = best_load[1]
                    run.reasons["lazy_mode"] = f"llama-bench: lazy_mode={best_load[1]}"
                if best_load[2] != cur_repack and "repack" not in run.locked:
                    updates["repack"] = best_load[2]
                    run.working["repack"] = best_load[2]
                    run.reasons["repack"] = f"llama-bench: repack={best_load[2]}"
                base_load_lbl = (
                    f"load_mode={base_load[0]}, lazy_mode={base_load[1]}, repack={base_load[2]}"
                )
                win_load_lbl = (
                    f"load_mode={best_load[0]}, lazy_mode={best_load[1]}, repack={best_load[2]}"
                )
                run.stages.append(
                    BenchStageSummary(
                        stage="load",
                        runner="llama-bench",
                        baseline_label=base_load_lbl,
                        winner_label=win_load_lbl,
                        baseline_pp_tps=base_m["pp"],
                        baseline_tg_tps=base_m["tg"],
                        baseline_score=base_sc,
                        winner_pp_tps=by_combo[best_load]["pp"],
                        winner_tg_tps=by_combo[best_load]["tg"],
                        winner_score=best_sc,
                        updates=updates,
                        trials=trials,
                    )
                )
        elif err:
            run.notes.append(f"Load-mode sweep skipped ({err}).")


def _sweep_kv(run: _BenchmarkRun) -> None:
    if {"cache_type_k", "cache_type_v", "flash_attn"} <= run.locked:
        return
    cur_ctk = str(run.working.get("cache_type_k") or "f16")
    cur_ctv = str(run.working.get("cache_type_v") or "f16")
    cur_fa = str(run.working.get("flash_attn") or ("on" if run.hw.is_tunable else "auto"))

    # Check whether f16 KV fits alongside weights + minimal MoE/compute budget at effective_ctx.
    f16_fits = True
    if run.is_discrete_gpu:
        non_exp = _non_expert_gpu_bytes(run.profile, run.working)
        if run.working.get("cpu_moe") is True:
            min_cache = 512 * _MIB if run.caps.moe_cache_mib else 0
            gpu_weights = non_exp + min_cache
        elif isinstance(nc := run.working.get("n_cpu_moe"), int) and nc > 0:
            offloaded = sum(sz for i, sz in run.profile.expert_block_bytes if i < nc)
            gpu_weights = (
                run.profile.active_weight_bytes
                if run.working.get("lazy_mode") == "on"
                else run.profile.total_bytes
            ) - offloaded
        else:
            gpu_weights = (
                run.profile.active_weight_bytes
                if run.working.get("lazy_mode") == "on"
                else run.profile.total_bytes
            )
        f16_kv = _kv_vram_bytes(
            run.profile, {"cache_type_k": "f16", "cache_type_v": "f16"}, run.effective_ctx
        )
        f16_fits = (gpu_weights + f16_kv + 768 * _MIB) <= run.hw.gpu_vram_bytes

    kv_types: list[str] = []
    for t in (cur_ctk, cur_ctv, "q8_0", "f16"):
        if t == "f16" and not f16_fits and cur_ctk != "f16" and cur_ctv != "f16":
            continue
        if t not in kv_types:
            kv_types.append(t)

    ctk_cands = [cur_ctk] if "cache_type_k" in run.locked else kv_types
    ctv_cands = [cur_ctv] if "cache_type_v" in run.locked else kv_types
    fa_cands = [cur_fa]
    if "flash_attn" not in run.locked:
        if "on" not in fa_cands:
            fa_cands.append("on")
        # Quantized V cache requires Flash Attention; test off only when f16 V is tested.
        if "f16" in ctv_cands and "off" not in fa_cands:
            fa_cands.append("off")

    kv_rows = []
    err_on = None
    if len(ctk_cands) > 1 or len(ctv_cands) > 1 or len(fa_cands) > 1:
        run.notify("Benchmarking KV cache precision and Flash Attention ...")
        on_fa = [fa for fa in fa_cands if fa != "off"]
        if on_fa and (
            len(ctk_cands) > 1 or len(ctv_cands) > 1 or len(on_fa) > 1 or "off" in fa_cands
        ):
            r_on, err_on = run.bench_rows(
                run.working,
                {
                    "cache_type_k": ctk_cands,
                    "cache_type_v": ctv_cands,
                    "flash_attn": on_fa,
                },
            )
            kv_rows.extend(r_on)
        if "off" in fa_cands and "f16" in ctv_cands:
            r_off, _ = run.bench_rows(
                run.working,
                {
                    "cache_type_k": ctk_cands,
                    "cache_type_v": ["f16"],
                    "flash_attn": ["off"],
                },
            )
            kv_rows.extend(r_off)

    if kv_rows:
        by_kv = _paired_rates(
            kv_rows,
            lambda r: (
                str(r.get("type_k") or cur_ctk),
                str(r.get("type_v") or cur_ctv),
                _normalize_flash_attn_json(r.get("flash_attn", cur_fa)),
            ),
        )
        if len(by_kv) > 1:
            base_fa_norm = "on" if cur_fa == "auto" and ("q8_0" in (cur_ctk, cur_ctv)) else cur_fa
            base_kv = (cur_ctk, cur_ctv, cur_fa)
            if base_kv not in by_kv:
                base_kv = (cur_ctk, cur_ctv, base_fa_norm)
            if base_kv not in by_kv:
                run.notes.append("KV sweep skipped: missing baseline timings.")
                return
            base_m = by_kv[base_kv]
            base_sc = score_throughput(base_m["pp"], base_m["tg"], run.workload)
            best_kv, best_sc = _best_candidate(by_kv, base_kv, run.workload)
            trials = tuple(
                BenchTrial(
                    stage="kv",
                    runner="llama-bench",
                    label=f"ctk={kk[0]}, ctv={kk[1]}, fa={kk[2]}",
                    params={"cache_type_k": kk[0], "cache_type_v": kk[1], "flash_attn": kk[2]},
                    pp_tps=m["pp"],
                    tg_tps=m["tg"],
                    score=score_throughput(m["pp"], m["tg"], run.workload),
                    is_baseline=(kk == base_kv),
                    is_winner=(kk == best_kv),
                )
                for kk, m in by_kv.items()
            )
            updates = {}
            win_kv_m = by_kv[best_kv]
            if best_kv[0] != cur_ctk and "cache_type_k" not in run.locked:
                updates["cache_type_k"] = best_kv[0]
                run.working["cache_type_k"] = best_kv[0]
                run.reasons["cache_type_k"] = (
                    f"llama-bench: cache_type_k={best_kv[0]} "
                    f"({win_kv_m['pp']:.1f} pp / {win_kv_m['tg']:.1f} tg tok/s)"
                )
            if best_kv[1] != cur_ctv and "cache_type_v" not in run.locked:
                updates["cache_type_v"] = best_kv[1]
                run.working["cache_type_v"] = best_kv[1]
                run.reasons["cache_type_v"] = (
                    f"llama-bench: cache_type_v={best_kv[1]} "
                    f"({win_kv_m['pp']:.1f} pp / {win_kv_m['tg']:.1f} tg tok/s)"
                )
            if best_kv[2] != cur_fa and "flash_attn" not in run.locked:
                updates["flash_attn"] = best_kv[2]
                run.working["flash_attn"] = best_kv[2]
                run.reasons["flash_attn"] = f"llama-bench: flash_attn={best_kv[2]}"
            run.stages.append(
                BenchStageSummary(
                    stage="kv",
                    runner="llama-bench",
                    baseline_label=f"ctk={base_kv[0]}, ctv={base_kv[1]}, fa={base_kv[2]}",
                    winner_label=f"ctk={best_kv[0]}, ctv={best_kv[1]}, fa={best_kv[2]}",
                    baseline_pp_tps=base_m["pp"],
                    baseline_tg_tps=base_m["tg"],
                    baseline_score=base_sc,
                    winner_pp_tps=win_kv_m["pp"],
                    winner_tg_tps=win_kv_m["tg"],
                    winner_score=best_sc,
                    updates=updates,
                    trials=trials,
                )
            )
    elif err_on:
        run.notes.append(f"KV/Flash-Attention sweep skipped ({err_on}).")


def _sweep_batch(run: _BenchmarkRun) -> None:
    if {"batch_size", "ubatch_size"} <= run.locked:
        return
    cur_b = int(run.working.get("batch_size") or (2048 if run.is_gpu else 1024))
    cur_ub = int(run.working.get("ubatch_size") or (512 if run.is_gpu else 256))
    max_b = min(run.effective_ctx, 4096 if run.is_gpu else 2048)

    if "ubatch_size" not in run.locked:
        ub_pool = (256, 512, 1024, 2048) if run.is_gpu else (128, 256, 512, 1024)
        ub_cap = cur_b if "batch_size" in run.locked else min(max_b, 2048)
        ub_cands = sorted({cur_ub, *(x for x in ub_pool if x <= ub_cap)})
    else:
        ub_cands = [cur_ub]
    b_cands = [cur_b]
    if "batch_size" not in run.locked:
        b_cands = sorted(
            {cur_b, *(x for x in (512, 1024, 2048, 4096) if min(ub_cands) <= x <= max_b)}
        )

    pp_cap = 1024 if (run.profile.is_moe and run.is_discrete_gpu) else 2048
    pp_tokens = min(run.effective_ctx, max(run.n_prompt, min(max(ub_cands), pp_cap)))
    valid_pairs = [(b, ub) for b in b_cands for ub in ub_cands if ub <= b]
    if len(valid_pairs) > 1:
        run.notify(f"Benchmarking batch & ubatch sizes (pp{pp_tokens}) ...")
        rows, err = run.bench_rows(
            run.working,
            {"batch_size": b_cands, "ubatch_size": ub_cands},
            pp=pp_tokens,
            tg=0,
        )
        if rows:
            by_pair: dict[tuple[int, int], float] = {}
            for r in rows:
                b = int(r.get("n_batch", cur_b))
                ub = int(r.get("n_ubatch", cur_ub))
                if ub <= b and int(r.get("n_prompt", 0)) > 0 and float(r["avg_ts"]) > 0:
                    by_pair[(b, ub)] = float(r["avg_ts"])
            base_pair = (cur_b, cur_ub)
            if base_pair in by_pair and len(by_pair) > 1:
                base_pp = by_pair[base_pair]
                best_pair = base_pair
                best_pp = base_pp
                # Prefer keeping cur_b when prefill throughput ties across logical batch sizes.
                ordered_pairs = sorted(
                    by_pair.items(),
                    key=lambda item: (item[0][0] != cur_b, item[0][0], item[0][1]),
                )
                for pair, pp_val in ordered_pairs:
                    if pp_val > best_pp * (1.0 + MIN_RELATIVE_GAIN):
                        best_pair = pair
                        best_pp = pp_val
                trials = tuple(
                    BenchTrial(
                        stage="batch",
                        runner="llama-bench",
                        label=f"batch_size={pair[0]}, ubatch_size={pair[1]}",
                        params={"batch_size": pair[0], "ubatch_size": pair[1]},
                        pp_tps=pp_val,
                        tg_tps=0.0,
                        score=pp_val,
                        is_baseline=(pair == base_pair),
                        is_winner=(pair == best_pair),
                    )
                    for pair, pp_val in sorted(by_pair.items())
                )
                updates = {}
                if best_pair[0] != cur_b and "batch_size" not in run.locked:
                    updates["batch_size"] = best_pair[0]
                    run.working["batch_size"] = best_pair[0]
                    run.reasons["batch_size"] = (
                        f"llama-bench: batch_size={best_pair[0]} ({best_pp:.1f} pp tok/s)"
                    )
                if best_pair[1] != cur_ub and "ubatch_size" not in run.locked:
                    updates["ubatch_size"] = best_pair[1]
                    run.working["ubatch_size"] = best_pair[1]
                    run.reasons["ubatch_size"] = (
                        f"llama-bench: ubatch_size={best_pair[1]} ({best_pp:.1f} pp tok/s)"
                    )
                run.stages.append(
                    BenchStageSummary(
                        stage="batch",
                        runner="llama-bench",
                        baseline_label=f"batch_size={base_pair[0]}, ubatch_size={base_pair[1]}",
                        winner_label=f"batch_size={best_pair[0]}, ubatch_size={best_pair[1]}",
                        baseline_pp_tps=base_pp,
                        baseline_tg_tps=0.0,
                        baseline_score=base_pp,
                        winner_pp_tps=best_pp,
                        winner_tg_tps=0.0,
                        winner_score=best_pp,
                        updates=updates,
                        trials=trials,
                    )
                )
        elif err:
            run.notes.append(f"Batch-size sweep skipped ({err}).")


def _sweep_threads(run: _BenchmarkRun) -> None:
    if {"threads", "threads_batch", "cpu_mask", "cpu_strict", "poll"} <= run.locked:
        return
    cur_t = int(run.working.get("threads") or run.hw.perf_cores or 4)
    cur_tb = int(run.working.get("threads_batch") or cur_t)
    t_cands = (
        [cur_t]
        if {"threads", "threads_batch"} <= run.locked
        else sorted({cur_tb, *_candidate_thread_counts(run.hw, cur_t)})
    )
    # Sub-step 5a: sweep thread counts without forcing a too-narrow CPU mask on >perf_cores.
    thread_probe_cfg = dict(run.working)
    if max(t_cands) > len(run.hw.preferred_cpus or ()) and not (
        {"cpu_mask", "cpu_strict"} & run.locked
    ):
        thread_probe_cfg["cpu_strict"] = 0
        thread_probe_cfg.pop("cpu_mask", None)

    trials_list: list[BenchTrial] = []
    stage_updates: dict[str, Any] = {}
    base_pp_t = 0.0
    base_tg_t = 0.0
    win_pp_t = 0.0
    win_tg_t = 0.0

    if len(t_cands) > 1:
        run.notify(f"Benchmarking thread counts ({', '.join(map(str, t_cands))}) ...")
        rows, err = run.bench_rows(thread_probe_cfg, {"threads": t_cands})
        if rows:
            by_t = _paired_rates(rows, lambda r: int(r.get("n_threads", cur_t)))
            if cur_t in by_t and cur_tb in by_t:
                best_t, best_tb = cur_t, cur_tb
                base_tg_t = by_t[cur_t]["tg"]
                base_pp_t = by_t[cur_tb]["pp"]
                win_tg_t = base_tg_t
                win_pp_t = base_pp_t
                if "threads" not in run.locked:
                    for nt, m in by_t.items():
                        if m["tg"] > win_tg_t * (1.0 + MIN_RELATIVE_GAIN):
                            best_t = nt
                            win_tg_t = m["tg"]
                if "threads_batch" not in run.locked:
                    for nt, m in by_t.items():
                        if m["pp"] > win_pp_t * (1.0 + MIN_RELATIVE_GAIN):
                            best_tb = nt
                            win_pp_t = m["pp"]
                for nt, m in sorted(by_t.items()):
                    trials_list.append(
                        BenchTrial(
                            stage="threads",
                            runner="llama-bench",
                            label=f"threads={nt}",
                            params={"threads": nt},
                            pp_tps=m["pp"],
                            tg_tps=m["tg"],
                            score=score_throughput(m["pp"], m["tg"], run.workload),
                            is_baseline=(nt == cur_t),
                            is_winner=(nt in {best_t, best_tb}),
                        )
                    )
                if best_t != cur_t and "threads" not in run.locked:
                    stage_updates["threads"] = best_t
                    run.working["threads"] = best_t
                    run.reasons["threads"] = (
                        f"llama-bench: {best_t} decode threads ({win_tg_t:.1f} tg tok/s)"
                    )
                if best_tb != cur_tb and "threads_batch" not in run.locked:
                    stage_updates["threads_batch"] = best_tb
                    run.working["threads_batch"] = best_tb
                    run.reasons["threads_batch"] = (
                        f"llama-bench: {best_tb} batch threads ({win_pp_t:.1f} pp tok/s)"
                    )
        elif err:
            run.notes.append(f"Thread-count sweep skipped ({err}).")

    # Sub-step 5b: sweep CPU affinity (preferred physical mask vs OS scheduler) and poll level.
    eff_t = int(run.working.get("threads") or cur_t)
    eff_tb = int(run.working.get("threads_batch") or cur_tb)
    cur_poll = int(run.working["poll"]) if run.working.get("poll") is not None else 50
    poll_cands = [cur_poll] if "poll" in run.locked else sorted({cur_poll, 0, 50, 100})

    can_use_pref_mask = (
        run.hw.is_linux
        and bool(run.hw.preferred_cpus)
        and max(eff_t, eff_tb) <= len(run.hw.preferred_cpus)
    )
    pref_hex = (
        hex(sum(1 << cpu for cpu in run.hw.preferred_cpus)) if run.hw.preferred_cpus else "0x0"
    )
    cur_auto_mask = _preferred_cpu_mask(run.hw, run.working)
    cur_mask_norm = _normalize_mask(run.working.get("cpu_mask") or cur_auto_mask or "0x0")
    cur_strict = (
        int(run.working["cpu_strict"])
        if run.working.get("cpu_strict") is not None
        else (1 if cur_mask_norm != "0x0" else 0)
    )

    # Evaluate OS-scheduled (mask=0x0, strict=0) vs pinned physical cores (pref_hex, strict=1).
    affinity_modes: list[tuple[str, int]] = [(cur_mask_norm, cur_strict)]
    if not ({"cpu_mask", "cpu_strict"} & run.locked):
        if ("0x0", 0) not in affinity_modes:
            affinity_modes.append(("0x0", 0))
        if can_use_pref_mask and (pref_hex, 1) not in affinity_modes:
            affinity_modes.append((pref_hex, 1))

    if len(poll_cands) > 1 or len(affinity_modes) > 1:
        run.notify("Benchmarking CPU affinity and thread polling ...")
        # Sweep masks/strict/poll in a single llama-bench invocation so weights load once.
        masks_sweep = list(dict.fromkeys(m for m, _ in affinity_modes))
        stricts_sweep = list(dict.fromkeys(s for _, s in affinity_modes))
        probe = dict(run.working)
        probe["threads"] = eff_t
        aff_rows, affinity_error = run.bench_rows(
            probe,
            {
                "cpu_mask": masks_sweep,
                "cpu_strict": stricts_sweep,
                "poll": poll_cands,
            },
        )
        if affinity_error:
            run.notes.append(f"CPU affinity sweep skipped ({affinity_error}).")
        valid_aff_pairs = set(affinity_modes)
        aff_rows = [
            r
            for r in aff_rows
            if (
                _normalize_mask(r.get("cpu_mask", "0x0")),
                1 if bool(r.get("cpu_strict", False)) else 0,
            )
            in valid_aff_pairs
        ]
        if aff_rows:
            by_aff = _paired_rates(
                aff_rows,
                lambda r: (
                    _normalize_mask(r.get("cpu_mask", "0x0")),
                    int(bool(r.get("cpu_strict", False))),
                    int(r.get("poll", cur_poll)),
                ),
            )
            base_aff = (cur_mask_norm, cur_strict, cur_poll)
            if base_aff in by_aff and len(by_aff) > 1:
                base_m = by_aff[base_aff]
                best_aff, best_sc = _best_candidate(by_aff, base_aff, run.workload)
                for ak, m in by_aff.items():
                    trials_list.append(
                        BenchTrial(
                            stage="threads",
                            runner="llama-bench",
                            label=f"mask={ak[0]}, strict={ak[1]}, poll={ak[2]}",
                            params={"cpu_mask": ak[0], "cpu_strict": ak[1], "poll": ak[2]},
                            pp_tps=m["pp"],
                            tg_tps=m["tg"],
                            score=score_throughput(m["pp"], m["tg"], run.workload),
                            is_baseline=(ak == base_aff),
                            is_winner=(ak == best_aff),
                        )
                    )
                if best_aff[2] != cur_poll and "poll" not in run.locked:
                    stage_updates["poll"] = best_aff[2]
                    run.working["poll"] = best_aff[2]
                    run.reasons["poll"] = (
                        f"llama-bench: poll={best_aff[2]} ({best_sc:.1f} eff tok/s)"
                    )
                if (best_aff[0], best_aff[1]) != (cur_mask_norm, cur_strict) and not (
                    {"cpu_mask", "cpu_strict"} & run.locked
                ):
                    if best_aff[1] == 0:
                        stage_updates["cpu_strict"] = 0
                        stage_updates["cpu_mask"] = None
                        run.working["cpu_strict"] = 0
                        run.working.pop("cpu_mask", None)
                        run.reasons["cpu_strict"] = (
                            f"llama-bench: OS thread scheduling outperformed strict pinning "
                            f"({by_aff[best_aff]['tg']:.1f} tg tok/s)"
                        )
                    else:
                        stage_updates["cpu_mask"] = best_aff[0]
                        stage_updates["cpu_strict"] = 1
                        run.working["cpu_mask"] = best_aff[0]
                        run.working["cpu_strict"] = 1
                        run.reasons["cpu_mask"] = f"llama-bench: pinned mask {best_aff[0]}"
                if base_pp_t == 0.0:
                    base_pp_t, base_tg_t = base_m["pp"], base_m["tg"]
                win_pp_t, win_tg_t = by_aff[best_aff]["pp"], by_aff[best_aff]["tg"]

    if trials_list:
        b_sc = score_throughput(base_pp_t, base_tg_t, run.workload)
        w_sc = score_throughput(win_pp_t, win_tg_t, run.workload)
        base_t_lbl = f"threads={cur_t}/{cur_tb}, strict={cur_strict}, poll={cur_poll}"
        run.stages.append(
            BenchStageSummary(
                stage="threads",
                runner="llama-bench",
                baseline_label=base_t_lbl,
                winner_label=_format_params_label(stage_updates) if stage_updates else "baseline",
                baseline_pp_tps=base_pp_t,
                baseline_tg_tps=base_tg_t,
                baseline_score=b_sc,
                winner_pp_tps=win_pp_t,
                winner_tg_tps=win_tg_t,
                winner_score=w_sc,
                updates=stage_updates,
                trials=tuple(trials_list),
            )
        )


_CACHE_KEYS = (
    "load_mode",
    "cpu_moe",
    "n_cpu_moe",
    "moe_cache_mib",
    "moe_cache_cpu_share",
    "threads",
)


def _sweep_moe_cache(run: _BenchmarkRun) -> None:
    """Compare dynamic expert caching with the current placement at the real context."""
    if not (run.profile.is_moe and run.is_discrete_gpu and run.caps.moe_cache_mib):
        run.notes.append("Skipped MoE cache: requires a supported MoE model and discrete GPU.")
        return
    if not run.llama_completion_bin:
        run.notes.append("Skipped MoE cache: llama-completion not found.")
        return
    partial = run.working.get("cpu_moe") is not True
    if partial and not run.working.get("n_cpu_moe"):
        run.notes.append("Skipped MoE cache: no experts are offloaded to CPU.")
        return
    if partial and (not run.caps.cpu_moe or {"cpu_moe", "n_cpu_moe"} & run.locked):
        run.notes.append(
            "Skipped MoE cache: partial offload cannot switch to full CPU MoE "
            "because placement is fixed or unsupported."
        )
        return
    if partial and "moe_cache_mib" in run.locked and not run.working.get("moe_cache_mib"):
        run.notes.append("Skipped MoE cache: cache size is fixed to zero.")
        return

    run.notify(f"Benchmarking MoE GPU cache at ctx_size={run.effective_ctx} ...")
    trials: list[BenchTrial] = []
    best = dict(run.working)
    winner = 0

    def measure(cfg: dict[str, Any]) -> bool:
        nonlocal best, winner
        params = {k: cfg[k] for k in _CACHE_KEYS if k in cfg}
        pp, tg, error = run.completion_point(cfg)
        score = score_throughput(pp, tg, run.workload) if error is None else 0.0
        trials.append(
            BenchTrial(
                stage="moe_cache",
                runner="llama-completion",
                params=params,
                label=_format_params_label(params),
                pp_tps=pp,
                tg_tps=tg,
                score=score,
                error=error,
                is_baseline=len(trials) == 0,
            )
        )
        if score > trials[winner].score * (1 + MIN_RELATIVE_GAIN):
            winner = len(trials) - 1
            best = cfg
        return error is None

    if not measure(best):
        run.notes.append(
            f"MoE cache baseline failed at ctx_size={run.effective_ctx} ({trials[0].error})."
        )
        return

    if not partial and "load" in run.enabled_groups and "load_mode" not in run.locked:
        can_none, can_dio = _can_pin_host_weights(
            run.hw, run.profile, best, available_ram_bytes=run.available_ram_bytes
        )
        for mode, ok in (("none", can_none), ("dio", can_dio), ("mmap", True)):
            if ok and mode != best.get("load_mode"):
                measure({**best, "load_mode": mode})

    # Static partial offload and dynamic caching use mutually exclusive placement flags.
    cache_cfg = {**best, "cpu_moe": True}
    cache_cfg.pop("n_cpu_moe", None)
    current = int(cache_cfg.get("moe_cache_mib") or 0)
    if "moe_cache_mib" not in run.locked:
        sizes = _candidate_moe_cache_mibs(run.hw, run.profile, cache_cfg, run.effective_ctx)
        for size in sizes:
            if size > current and not measure({**cache_cfg, "moe_cache_mib": size}):
                break  # Larger allocations are unlikely to fit either.
        for size in reversed(sizes):
            if size < current:
                measure({**cache_cfg, "moe_cache_mib": size})
    if partial and current:
        measure(cache_cfg)

    if (
        run.caps.moe_cache_cpu_share
        and "moe_cache_cpu_share" not in run.locked
        and best.get("cpu_moe")
        and best.get("moe_cache_mib")
    ):
        current_share = float(best.get("moe_cache_cpu_share") or 0)
        for share in (0.0, 0.25, 0.5, 0.75):
            if math.isclose(share, current_share, abs_tol=1e-3):
                continue
            candidate = {**best, "moe_cache_cpu_share": share}
            # Leave two logical CPUs for pinned CUDA expert transfers.
            limit = (run.hw.logical_cpus or 0) - 2
            if (
                share > 0
                and candidate.get("load_mode") in ("none", "dio", "mlock")
                and "threads" not in run.locked
                and 0 < limit < int(candidate.get("threads") or 0)
            ):
                candidate["threads"] = limit
            measure(candidate)

    if not partial and run.defer_moe_to_cache and run.can_change_offload:
        cuts = _candidate_ncmoe_cutoffs(run.hw, run.profile, best, run.effective_ctx)
        partial_cuts = [c for c in cuts if 0 < c < _all_moe_block_cutoff(run.profile)]
        if partial_cuts:
            candidate = {**best, "n_cpu_moe": min(partial_cuts)}
            for key in ("cpu_moe", "moe_cache_mib", "moe_cache_cpu_share"):
                candidate.pop(key, None)
            measure(candidate)

    if len(trials) == 1:
        run.notes.append(
            "Skipped MoE cache: no alternative cache sizes or CPU shares "
            "fit the memory budget and fixed settings."
        )
        return
    baseline, chosen = trials[0], trials[winner]
    updates = {}
    for key in _CACHE_KEYS:
        if key in run.locked or run.working.get(key) == best.get(key):
            continue
        updates[key] = best.get(key)
        if key not in best:
            run.working.pop(key, None)
            run.reasons.pop(key, None)
        else:
            run.working[key] = best[key]
            run.reasons[key] = (
                f"llama-completion: {key}={best[key]} "
                f"({chosen.pp_tps:.1f} pp / {chosen.tg_tps:.1f} tg tok/s)"
            )
    run.stages.append(
        BenchStageSummary(
            stage="moe_cache",
            runner="llama-completion",
            baseline_label=baseline.label,
            winner_label=chosen.label,
            baseline_pp_tps=baseline.pp_tps,
            baseline_tg_tps=baseline.tg_tps,
            baseline_score=baseline.score,
            winner_pp_tps=chosen.pp_tps,
            winner_tg_tps=chosen.tg_tps,
            winner_score=chosen.score,
            updates=updates,
            trials=tuple(replace(t, is_winner=i == winner) for i, t in enumerate(trials)),
        )
    )


def _measure_end_to_end(
    run: _BenchmarkRun, cfg: Mapping[str, Any], use_completion: bool
) -> tuple[float, float, float]:
    """Measure the actual prefill and decode settings with the same tool on both sides."""
    if use_completion:
        pp, tg, err = run.completion_point(cfg)
        tool = "llama-completion"
    else:
        tool = "llama-bench"
        threads = int(cfg.get("threads") or run.hw.perf_cores or 4)
        batch_threads = int(cfg.get("threads_batch") or threads)
        # llama-bench has a single -t for both phases. Preserve the combined
        # configuration's automatic affinity when splitting the measurements.
        if batch_threads != threads:
            prefill, err = run.bench_rows(cfg, {"threads": [batch_threads]}, tg=0)
            decode, decode_err = run.bench_rows(cfg, pp=0)
            err = err or decode_err
        else:
            prefill, err = run.bench_rows(cfg)
            decode = prefill
        pp = next(
            (
                float(r["avg_ts"])
                for r in prefill
                if int(r.get("n_prompt", 0)) > 0 and not int(r.get("n_gen", 0))
            ),
            0.0,
        )
        tg = next((float(r["avg_ts"]) for r in decode if int(r.get("n_gen", 0)) > 0), 0.0)
    if err or pp <= 0 or tg <= 0:
        run.notes.append(f"End-to-end {tool} verification failed: {err or 'incomplete timings'}")
        return 0.0, 0.0, 0.0
    return pp, tg, score_throughput(pp, tg, run.workload)


def _verify(
    run: _BenchmarkRun, initial: dict[str, Any]
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    use_completion = bool(
        run.is_discrete_gpu
        and run.profile.is_moe
        and (initial.get("moe_cache_mib") or run.working.get("moe_cache_mib"))
    )
    run.notify("Measuring end-to-end baseline vs tuned configuration ...")
    baseline = _measure_end_to_end(run, initial, use_completion)
    if run.working == initial:
        return baseline, baseline
    final = _measure_end_to_end(run, run.working, use_completion)
    if baseline[2] <= 0 or final[2] < baseline[2]:
        run.notes.append(
            "Combined candidate settings failed to match baseline in end-to-end verification; "
            "keeping baseline configuration."
        )
        run.working = dict(initial)
        run.reasons.clear()
        if final[2] > 0:
            final = baseline
    return baseline, final


_SWEEPS: dict[str, Callable[[_BenchmarkRun], None]] = {
    "moe": _sweep_moe,
    "load": _sweep_load,
    "kv": _sweep_kv,
    "batch": _sweep_batch,
    "threads": _sweep_threads,
    "moe_cache": _sweep_moe_cache,
}


def benchmark_model_settings(
    *,
    model_name: str,
    model_path: Path,
    profile: GGUFModelProfile,
    hw: HardwareProfile,
    caps: LlamaServerCapabilities,
    workload: Workload,
    baseline_settings: Mapping[str, Any],
    llama_bench_bin: str,
    llama_completion_bin: str | None = None,
    bench_flags: set[str] | None = None,
    fixed_keys: set[str] | None = None,
    fixed_values: Mapping[str, Any] | None = None,
    groups: Iterable[str] = BENCH_GROUPS,
    n_prompt: int = 256,
    n_gen: int = 64,
    repetitions: int = 1,
    timeout_seconds: float = 600.0,
    available_ram_bytes: int | None = None,
    runner: RunnerFn = _default_runner,
    progress_cb: Callable[[str], None] | None = None,
) -> BenchReport:
    """Empirically test parameter candidates and return improved settings.

    Starts from *baseline_settings* (with *fixed_values* overlaid), sweeps each
    enabled group in order, keeps improvements exceeding :data:`MIN_RELATIVE_GAIN`,
    and verifies the combined configuration end-to-end against the baseline.
    """
    locked = set(fixed_keys or ())
    pinned_vals = dict(fixed_values or {})
    locked.update(pinned_vals.keys())
    requested_locks = tuple(sorted(locked))

    initial_baseline = {**baseline_settings, **pinned_vals}
    run = _BenchmarkRun(
        model_path=model_path,
        profile=profile,
        hw=hw,
        caps=caps,
        workload=workload,
        llama_bench_bin=llama_bench_bin,
        llama_completion_bin=llama_completion_bin,
        bench_flags=bench_flags,
        enabled_groups=tuple(groups),
        n_prompt=n_prompt,
        n_gen=n_gen,
        repetitions=repetitions,
        timeout_seconds=timeout_seconds,
        available_ram_bytes=available_ram_bytes,
        runner=runner,
        progress_cb=progress_cb,
        working=dict(initial_baseline),
        locked=locked,
    )
    if bench_flags is not None:
        for key, flag in (("load_mode", "-lm"), ("lazy_mode", "-lzm"), ("repack", "--repack")):
            if flag not in bench_flags:
                if "load" in run.enabled_groups or key in run.working:
                    run.notes.append(
                        f"llama-bench does not support {flag}. Skipping {key} measurements."
                    )
                locked.add(key)

    for name in BENCH_GROUPS:
        if name not in run.enabled_groups:
            continue
        before = len(run.stages)
        _SWEEPS[name](run)
        if len(run.stages) > before and not run.stages[-1].compared:
            run.notes.append(f"{name}: no successful alternative to compare with the baseline.")
    if not any(stage.compared for stage in run.stages):
        run.notes.append(
            "No requested sweep compared a baseline with a successful alternative. "
            "Check the selected groups, fixed settings and runtime support."
        )
        run.working = dict(initial_baseline)
        run.reasons.clear()

    (base_pp_f, base_tg_f, base_sc_f), (final_pp_f, final_tg_f, final_sc_f) = _verify(
        run, initial_baseline
    )
    working, reasons = run.working, run.reasons
    for fkey, fval in pinned_vals.items():
        working[fkey] = fval
        reasons.setdefault(fkey, "Pinned via --fix")

    changed: dict[str, Any] = {k: v for k, v in working.items() if baseline_settings.get(k) != v}
    cleared = tuple(sorted(k for k in baseline_settings if k not in working))

    return BenchReport(
        model_name=model_name,
        workload=workload,
        llama_bench_bin=llama_bench_bin,
        llama_completion_bin=llama_completion_bin,
        fixed_keys=requested_locks,
        fixed_values=pinned_vals,
        baseline_settings=dict(baseline_settings),
        recommended_settings=working,
        changed_settings=changed,
        cleared_keys=cleared,
        reasons=reasons,
        baseline_pp_tps=base_pp_f,
        baseline_tg_tps=base_tg_f,
        baseline_score=base_sc_f,
        final_pp_tps=final_pp_f,
        final_tg_tps=final_tg_f,
        final_score=final_sc_f,
        stages=tuple(run.stages),
        notes=tuple(run.notes),
    )
