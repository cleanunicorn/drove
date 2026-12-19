"""Empirical model parameter tuning directly against ``llama-server``."""

from __future__ import annotations

import math
import socket
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
import psutil

from drove.gguf import GGUFModelProfile
from drove.hardware import HardwareProfile, LlamaServerCapabilities, _gguf_kv_bits
from drove.model_config import (
    _DROVE_ONLY_FIELDS,
    ModelConfig,
    Workload,
    coerce_model_config_value,
    resolve_model_relative_paths,
)
from drove.model_store import resolve_draft_model
from drove.project_context import CODING_GUIDELINES
from drove.startup_errors import diagnose_startup_failure
from drove.tools import TOOL_DEFINITIONS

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

#: Realistic coding prompt excerpt used for harness-shaped ``llama-server`` benchmarks.
_HARNESS_CODE_CONTEXT = """\
You are reviewing a Python service module that manages background worker leases.
Identify any concurrency bugs, edge cases in timeout expiry, or resource leaks,
then propose a minimal patch and explain the reasoning step by step.

```python
from __future__ import annotations
import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class Lease:
    key: str
    owner: str
    expires_at: float
    fencing_token: int


class LeaseManager:
    def __init__(self, default_ttl: float = 30.0) -> None:
        self._default_ttl = default_ttl
        self._leases: dict[str, Lease] = {}
        self._token = 0
        self._lock = asyncio.Lock()

    async def acquire(self, key: str, owner: str, ttl: float | None = None) -> Lease | None:
        now = time.monotonic()
        async with self._lock:
            current = self._leases.get(key)
            if current is not None and current.expires_at > now and current.owner != owner:
                return None
            self._token += 1
            lease = Lease(
                key=key,
                owner=owner,
                expires_at=now + (ttl or self._default_ttl),
                fencing_token=self._token,
            )
            self._leases[key] = lease
            return lease

    async def release(self, key: str, owner: str) -> bool:
        async with self._lock:
            current = self._leases.get(key)
            if current is None or current.owner != owner:
                return False
            del self._leases[key]
            return True
```
"""

#: Extra realistic code paragraph repeated when a larger ``--bench-prompt`` is requested.
_HARNESS_PADDING_BLOCK = (
    "\nAdditional trace context: worker-04 renewed lease 'shard-17' 12ms after deadline "
    "during a GC pause while worker-09 observed stale fencing_token=418 in the write-ahead "
    "log; verify monotonic clock handling, lock acquisition ordering, and idempotent retries.\n"
)

#: ModelConfig fields passed directly to ``llama-server``.
_SERVER_CONFIG_FIELDS = frozenset(
    set(ModelConfig.model_fields) - set(_DROVE_ONLY_FIELDS) - {"extra_args"}
)


@dataclass(frozen=True)
class ServerTrialResult:
    """Measured prefill/decode throughput or error from one ``llama-server`` trial."""

    pp_tps: float
    tg_tps: float
    error: str | None = None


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
    llama_server_bin: str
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
    valid_fields = set(_SERVER_CONFIG_FIELDS)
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


def _normalize_mask(mask: Any) -> str:
    text = str(mask or "0x0").strip().lower()
    if not text or text in ("0", "0x0", "0x00"):
        return "0x0"
    try:
        val = int(text, 16) if text.startswith("0x") else int(text)
        return "0x0" if val == 0 else hex(val)
    except ValueError:
        return text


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


def build_llama_server_command(
    server_bin: str,
    model_path: Path,
    hw: HardwareProfile,
    settings: Mapping[str, Any],
    *,
    port: int = 0,
    models_dir: Path | None = None,
    auto_tune: bool = True,
    prompt_cache: bool = False,
    uses_swa: bool = False,
) -> list[str]:
    """Build a ``llama-server`` command matching :class:`ServerManager` flag-for-flag."""
    cfg_dict = {k: v for k, v in settings.items() if k in _SERVER_CONFIG_FIELDS and v is not None}
    model_cfg = ModelConfig(**cfg_dict)

    if model_cfg.mmproj:
        resolved_mmproj = resolve_model_relative_paths(
            model_path, (model_cfg.mmproj,), models_dir=models_dir
        )[0]
        model_cfg = model_cfg.model_copy(update={"mmproj": str(resolved_mmproj)})
    if model_cfg.ple:
        resolved_ple = resolve_model_relative_paths(
            model_path, model_cfg.ple, models_dir=models_dir
        )
        model_cfg = model_cfg.model_copy(update={"ple": [str(p) for p in resolved_ple]})
    if model_cfg.model_draft:
        draft_root = models_dir if models_dir is not None else model_path.parent
        draft_path = resolve_draft_model(draft_root, model_path, model_cfg.model_draft)
        draft_updates: dict[str, Any] = {"model_draft": str(draft_path)}
        if (
            model_cfg.n_gpu_layers_draft is None
            and model_cfg.n_gpu_layers is not None
            and model_cfg.n_gpu_layers != 0
        ):
            draft_updates["n_gpu_layers_draft"] = model_cfg.n_gpu_layers
        model_cfg = model_cfg.model_copy(update=draft_updates)

    if prompt_cache and uses_swa and model_cfg.swa_full is None:
        model_cfg = model_cfg.model_copy(update={"swa_full": True})

    cmd = [
        server_bin,
        "--model",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if auto_tune and model_cfg.cpu_mask is None and model_cfg.cpu_strict is None:
        auto_mask = _preferred_cpu_mask(hw, settings)
        if auto_mask is not None:
            cmd.extend(["--cpu-mask", auto_mask, "--cpu-strict", "1"])
    cmd.extend(model_cfg.to_llama_args())
    return cmd


def build_harness_benchmark_payload(
    *,
    n_prompt: int = 512,
    n_gen: int = 64,
    ctx_size: int = 8192,
    include_tools: bool = True,
) -> dict[str, Any]:
    """Build a deterministic harness-shaped ``/v1/chat/completions`` request payload.

    Uses Drove's real coding guidelines and tool schemas (when the context window
    has headroom) so MoE expert routing and prefill work mirror ``drove chat``.
    """
    max_tokens = max(16, n_gen)
    # Leave room for chat template overhead and generation inside ctx_size.
    budget_tokens = max(128, ctx_size - max_tokens - 256)
    target_tokens = min(max(128, n_prompt), budget_tokens)

    # Full tool definitions are ~1.5k tokens; include them when context comfortably fits.
    use_tools = include_tools and ctx_size >= 4096 and budget_tokens >= 2048
    system_text = (
        CODING_GUIDELINES if budget_tokens >= 1024 else "You are a helpful coding assistant."
    )
    user_text = _HARNESS_CODE_CONTEXT

    # Approximate ~4 chars/token to expand user context up to target_tokens when requested.
    approx_used = (len(system_text) + len(user_text)) // 4 + (1500 if use_tools else 0)
    if target_tokens > approx_used:
        pad_tokens = target_tokens - approx_used
        block_tokens = max(1, len(_HARNESS_PADDING_BLOCK) // 4)
        repeats = min(128, pad_tokens // block_tokens)
        if repeats > 0:
            user_text = user_text + (_HARNESS_PADDING_BLOCK * repeats)

    payload: dict[str, Any] = {
        "model": "drove-bench",
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "cache_prompt": False,
        "ignore_eos": True,
    }
    if use_tools:
        payload["tools"] = TOOL_DEFINITIONS
    return payload


def parse_server_timings(data: Mapping[str, Any]) -> tuple[float, float] | None:
    """Extract ``(pp_tps, tg_tps)`` from a ``llama-server`` completion JSON response."""
    timings = data.get("timings")
    if not isinstance(timings, Mapping):
        return None

    def _rate(rate_key: str, count_key: str, ms_key: str) -> float:
        direct = timings.get(rate_key)
        if isinstance(direct, int | float) and math.isfinite(direct) and direct > 0:
            return float(direct)
        count = timings.get(count_key)
        ms = timings.get(ms_key)
        if isinstance(count, int | float) and isinstance(ms, int | float) and count > 0 and ms > 0:
            return float(count) / (float(ms) / 1000.0)
        return 0.0

    pp_tps = _rate("prompt_per_second", "prompt_n", "prompt_ms")
    tg_tps = _rate("predicted_per_second", "predicted_n", "predicted_ms")
    if pp_tps <= 0 or tg_tps <= 0:
        return None
    return pp_tps, tg_tps


def _allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _with_port(cmd: list[str], port: int) -> list[str]:
    updated = list(cmd)
    for i, arg in enumerate(updated):
        if arg == "--port" and i + 1 < len(updated):
            updated[i + 1] = str(port)
            return updated
        if arg.startswith("--port="):
            updated[i] = f"--port={port}"
            return updated
    updated.extend(["--port", str(port)])
    return updated


def _read_log_tail(log_file: Any) -> str:
    try:
        log_file.flush()
        log_file.seek(0)
        return str(log_file.read())
    except OSError:
        return ""


def _summarize_server_failure(stderr: str, returncode: int | None) -> str:
    diag = diagnose_startup_failure(stderr)
    if diag is not None:
        return diag.reason
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    if lines:
        return lines[-1]
    return f"llama-server exited with code {returncode}"


ServerRunnerFn = Callable[[list[str], dict[str, Any], int, float], ServerTrialResult]


def _default_server_runner(
    cmd: list[str],
    payload: dict[str, Any],
    repetitions: int,
    timeout_seconds: float,
) -> ServerTrialResult:
    """Launch ``llama-server``, wait for ``/health``, run harness request(s), and stop."""
    port = _allocate_free_port()
    run_cmd = _with_port(cmd, port)
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + max(10.0, timeout_seconds)
    proc: subprocess.Popen[str] | None = None

    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as log_file:
        try:
            proc = subprocess.Popen(
                run_cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
            with httpx.Client(trust_env=False) as client:
                # 1. Wait until llama-server finishes loading model, mmproj, KV, and MoE cache.
                while True:
                    rc = proc.poll()
                    if rc is not None:
                        return ServerTrialResult(
                            0.0, 0.0, _summarize_server_failure(_read_log_tail(log_file), rc)
                        )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return ServerTrialResult(0.0, 0.0, "llama-server startup timed out")
                    try:
                        resp = client.get(f"{base_url}/health", timeout=min(2.0, remaining))
                        if resp.status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.25)

                # 2. Measure harness-shaped /v1/chat/completions request(s).
                pp_samples: list[float] = []
                tg_samples: list[float] = []
                reps = max(1, repetitions)
                for _ in range(reps):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return ServerTrialResult(0.0, 0.0, "llama-server request timed out")
                    try:
                        resp = client.post(
                            f"{base_url}/v1/chat/completions",
                            json=payload,
                            timeout=remaining,
                        )
                    except httpx.HTTPError as exc:
                        return ServerTrialResult(0.0, 0.0, f"llama-server request failed: {exc}")
                    if resp.status_code != 200:
                        detail = resp.text.strip().splitlines()
                        msg = detail[-1] if detail else f"HTTP {resp.status_code}"
                        return ServerTrialResult(
                            0.0, 0.0, f"llama-server HTTP {resp.status_code}: {msg}"
                        )
                    try:
                        body = resp.json()
                    except ValueError as exc:
                        return ServerTrialResult(0.0, 0.0, f"invalid JSON from llama-server: {exc}")
                    parsed = parse_server_timings(body)
                    if parsed is None:
                        return ServerTrialResult(
                            0.0, 0.0, "missing timings in llama-server response"
                        )
                    pp_samples.append(parsed[0])
                    tg_samples.append(parsed[1])

                return ServerTrialResult(
                    statistics.median(pp_samples),
                    statistics.median(tg_samples),
                    None,
                )
        except OSError as exc:
            return ServerTrialResult(0.0, 0.0, str(exc))
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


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
        perf,
    }
    if logical > perf:
        raw.add((perf + logical) // 2)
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
    """Return candidate ``moe_cache_mib`` sizes around available VRAM after KV and mmproj."""
    gpu_count = max(1, hw.gpu_count)
    device_vram = hw.gpu_vram_bytes // gpu_count
    if device_vram <= 0:
        return []
    per_dev_non_exp = _non_expert_gpu_bytes(profile, settings) // gpu_count
    per_dev_kv = _kv_vram_bytes(profile, settings, ctx_size) // gpu_count
    # Multimodal projectors also allocate a CLIP compute buffer on top of weights.
    mmproj_compute_reserve = 256 * _MIB if profile.mmproj_bytes > 0 else 0
    raw_free = device_vram - per_dev_non_exp - per_dev_kv - mmproj_compute_reserve

    # Hard upper bound: device VRAM after non-expert weights, mmproj compute reserve,
    # and 768 MiB CUDA/server work headroom. Hybrid linear/full-attention models use
    # less KV VRAM than full-layer estimates predict, so also step upward from baseline
    # and let live llama-server startup enforce the exact ceiling.
    hard_cap_mib = int(
        min(
            profile.routed_expert_bytes // _MIB + 256,
            max(
                0,
                (
                    (device_vram - per_dev_non_exp - mmproj_compute_reserve - 768 * _MIB)
                    // (256 * _MIB)
                )
                * 256,
            ),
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


def _freeze_value(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze_value(v)) for k, v in value.items()))
    return value


def _config_cache_key(cfg: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(
        sorted(
            (k, _freeze_value(v))
            for k, v in cfg.items()
            if k in _SERVER_CONFIG_FIELDS and v is not None
        )
    )


@dataclass
class _BenchmarkRun:
    """Inputs, evolving settings, and trial cache shared by all sweeps."""

    model_path: Path
    profile: GGUFModelProfile
    hw: HardwareProfile
    caps: LlamaServerCapabilities
    workload: Workload
    llama_server_bin: str
    models_dir: Path | None
    auto_tune: bool
    prompt_cache: bool
    uses_swa: bool
    enabled_groups: tuple[str, ...]
    n_prompt: int
    n_gen: int
    repetitions: int
    timeout_seconds: float
    available_ram_bytes: int | None
    runner: ServerRunnerFn
    progress_cb: Callable[[str], None] | None
    working: dict[str, Any]
    locked: set[str]
    notes: list[str] = field(default_factory=list)
    stages: list[BenchStageSummary] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)
    _cache: dict[tuple[tuple[str, Any], ...], ServerTrialResult] = field(default_factory=dict)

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
            and self.caps.cpu_moe
            and self.caps.moe_cache_mib
            and self.is_discrete_gpu
            and self.profile.is_moe
        )

    def notify(self, msg: str) -> None:
        if self.progress_cb is not None:
            self.progress_cb(msg)

    def server_point(
        self,
        cfg: Mapping[str, Any],
        *,
        n_prompt: int | None = None,
    ) -> ServerTrialResult:
        """Measure *cfg* on ``llama-server`` with a harness-shaped prompt (cached)."""
        prompt_tokens = self.n_prompt if n_prompt is None else n_prompt
        cache_key: tuple[tuple[str, Any], ...] = (
            *_config_cache_key(cfg),
            ("_n_prompt", prompt_tokens),
        )
        if cache_key in self._cache:
            return self._cache[cache_key]

        cmd = build_llama_server_command(
            self.llama_server_bin,
            self.model_path,
            self.hw,
            cfg,
            port=0,
            models_dir=self.models_dir,
            auto_tune=self.auto_tune,
            prompt_cache=self.prompt_cache,
            uses_swa=self.uses_swa,
        )
        ctx = int(
            cfg.get("ctx_size")
            or cfg.get("fit_ctx")
            or self.profile.metadata.context_length
            or 8192
        )
        payload = build_harness_benchmark_payload(
            n_prompt=prompt_tokens,
            n_gen=self.n_gen,
            ctx_size=ctx,
        )
        result = self.runner(cmd, payload, self.repetitions, self.timeout_seconds)
        self._cache[cache_key] = result
        return result


def _sweep_moe(run: _BenchmarkRun) -> None:
    if not (
        run.can_change_offload
        and run.profile.is_moe
        and run.is_discrete_gpu
        and not run.defer_moe_to_cache
    ):
        return
    cutoffs = _candidate_ncmoe_cutoffs(run.hw, run.profile, run.working, run.effective_ctx)
    if len(cutoffs) <= 1:
        return
    run.notify(f"Benchmarking MoE layer offload cutoffs ({', '.join(map(str, cutoffs))}) ...")
    all_cut = _all_moe_block_cutoff(run.profile)
    base_cut = (
        all_cut if run.working.get("cpu_moe") is True else int(run.working.get("n_cpu_moe") or 0)
    )

    def _cfg_for_cut(cut: int) -> dict[str, Any]:
        cand = dict(run.working)
        if cut >= all_cut and run.caps.cpu_moe:
            cand["cpu_moe"] = True
            cand.pop("n_cpu_moe", None)
        else:
            cand["n_cpu_moe"] = cut
            for k in ("cpu_moe", "moe_cache_mib", "moe_cache_cpu_share"):
                cand.pop(k, None)
        return cand

    trials: list[BenchTrial] = []
    ordered = [base_cut, *(c for c in reversed(cutoffs) if c != base_cut)]
    winner_idx = 0
    best_cut = base_cut

    for idx, cut in enumerate(ordered):
        res = run.server_point(_cfg_for_cut(cut))
        sc = score_throughput(res.pp_tps, res.tg_tps, run.workload) if res.error is None else 0.0
        trials.append(
            BenchTrial(
                stage="moe",
                runner="llama-server",
                label=f"n_cpu_moe={cut}",
                params={"n_cpu_moe": cut},
                pp_tps=res.pp_tps,
                tg_tps=res.tg_tps,
                score=sc,
                is_baseline=(idx == 0),
                error=res.error,
            )
        )
        if idx == 0 and res.error is not None:
            run.notes.append(f"MoE cutoff sweep skipped ({res.error}).")
            return
        if res.error is not None and cut < base_cut:
            # Fewer CPU-offloaded blocks require more VRAM; smaller cutoffs will also OOM.
            break
        if sc > trials[winner_idx].score * (1.0 + MIN_RELATIVE_GAIN):
            winner_idx = len(trials) - 1
            best_cut = cut

    if len(trials) <= 1:
        return
    base_t, win_t = trials[0], trials[winner_idx]
    updates: dict[str, Any] = {}
    if best_cut != base_cut:
        if best_cut >= all_cut and run.caps.cpu_moe:
            updates = {"cpu_moe": True, "n_cpu_moe": None}
            run.working["cpu_moe"] = True
            run.working.pop("n_cpu_moe", None)
            run.reasons["cpu_moe"] = (
                f"llama-server: full CPU MoE offload ({win_t.score:.1f} eff tok/s)"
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
            run.reasons["n_cpu_moe"] = (
                f"llama-server: offload {best_cut} MoE block(s) "
                f"({win_t.pp_tps:.1f} pp / {win_t.tg_tps:.1f} tg tok/s)"
            )
    run.stages.append(
        BenchStageSummary(
            stage="moe",
            runner="llama-server",
            baseline_label=base_t.label,
            winner_label=win_t.label,
            baseline_pp_tps=base_t.pp_tps,
            baseline_tg_tps=base_t.tg_tps,
            baseline_score=base_t.score,
            winner_pp_tps=win_t.pp_tps,
            winner_tg_tps=win_t.tg_tps,
            winner_score=win_t.score,
            updates=updates,
            trials=tuple(replace(t, is_winner=i == winner_idx) for i, t in enumerate(trials)),
        )
    )


def _sweep_load(run: _BenchmarkRun) -> None:
    cur_lm = str(run.working.get("load_mode") or "auto")
    cur_lzm = str(run.working.get("lazy_mode") or "auto")
    cur_repack = run.working.get("repack") is not False

    lm_cands = [cur_lm]
    if "load_mode" not in run.locked:
        can_none, can_dio = _can_pin_host_weights(
            run.hw, run.profile, run.working, available_ram_bytes=run.available_ram_bytes
        )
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

    repack_cands = [cur_repack]
    if "repack" not in run.locked and not run.is_gpu:
        if (not cur_repack) not in repack_cands:
            repack_cands.append(not cur_repack)

    combos = [(lm, lzm, rpk) for lm in lm_cands for lzm in lzm_cands for rpk in repack_cands]
    if len(combos) <= 1:
        return
    run.notify(f"Benchmarking load/lazy/repack modes ({len(combos)} combinations) ...")

    base_combo = (cur_lm, cur_lzm, cur_repack)
    trials: list[BenchTrial] = []
    winner_idx = 0
    best_combo = base_combo

    for idx, combo in enumerate(combos):
        cand = dict(run.working)
        if combo[0] != "auto" or "load_mode" in run.working:
            cand["load_mode"] = combo[0]
        if combo[1] != "auto" or "lazy_mode" in run.working:
            cand["lazy_mode"] = combo[1]
        if combo[2] is False or "repack" in run.working:
            cand["repack"] = combo[2]
        res = run.server_point(cand)
        sc = score_throughput(res.pp_tps, res.tg_tps, run.workload) if res.error is None else 0.0
        trials.append(
            BenchTrial(
                stage="load",
                runner="llama-server",
                label=f"load_mode={combo[0]}, lazy_mode={combo[1]}, repack={combo[2]}",
                params={"load_mode": combo[0], "lazy_mode": combo[1], "repack": combo[2]},
                pp_tps=res.pp_tps,
                tg_tps=res.tg_tps,
                score=sc,
                is_baseline=(idx == 0),
                error=res.error,
            )
        )
        if idx == 0 and res.error is not None:
            run.notes.append(f"Load-mode sweep skipped ({res.error}).")
            return
        if sc > trials[winner_idx].score * (1.0 + MIN_RELATIVE_GAIN):
            winner_idx = idx
            best_combo = combo

    base_t, win_t = trials[0], trials[winner_idx]
    updates: dict[str, Any] = {}
    if best_combo[0] != base_combo[0] and "load_mode" not in run.locked:
        updates["load_mode"] = best_combo[0]
        run.working["load_mode"] = best_combo[0]
        run.reasons["load_mode"] = (
            f"llama-server: load_mode={best_combo[0]} "
            f"({win_t.pp_tps:.1f} pp / {win_t.tg_tps:.1f} tg tok/s)"
        )
    if best_combo[1] != base_combo[1] and "lazy_mode" not in run.locked:
        updates["lazy_mode"] = best_combo[1]
        run.working["lazy_mode"] = best_combo[1]
        run.reasons["lazy_mode"] = f"llama-server: lazy_mode={best_combo[1]}"
    if best_combo[2] != base_combo[2] and "repack" not in run.locked:
        updates["repack"] = best_combo[2]
        run.working["repack"] = best_combo[2]
        run.reasons["repack"] = f"llama-server: repack={best_combo[2]}"

    run.stages.append(
        BenchStageSummary(
            stage="load",
            runner="llama-server",
            baseline_label=base_t.label,
            winner_label=win_t.label,
            baseline_pp_tps=base_t.pp_tps,
            baseline_tg_tps=base_t.tg_tps,
            baseline_score=base_t.score,
            winner_pp_tps=win_t.pp_tps,
            winner_tg_tps=win_t.tg_tps,
            winner_score=win_t.score,
            updates=updates,
            trials=tuple(replace(t, is_winner=i == winner_idx) for i, t in enumerate(trials)),
        )
    )


def _sweep_kv(run: _BenchmarkRun) -> None:
    if {"cache_type_k", "cache_type_v", "flash_attn"} <= run.locked:
        return
    cur_ctk = str(run.working.get("cache_type_k") or "f16")
    cur_ctv = str(run.working.get("cache_type_v") or "f16")
    cur_fa = str(run.working.get("flash_attn") or ("on" if run.hw.is_tunable else "auto"))

    f16_fits = True
    if run.is_discrete_gpu:
        non_exp = _non_expert_gpu_bytes(run.profile, run.working)
        if run.working.get("cpu_moe") is True:
            min_cache = (
                int(run.working.get("moe_cache_mib") or 512) * _MIB if run.caps.moe_cache_mib else 0
            )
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

    base_kv = (cur_ctk, cur_ctv, cur_fa)
    candidates: list[tuple[str, str, str]] = [base_kv]

    def _add_kv(ctk: str, ctv: str, fa: str) -> None:
        if "cache_type_k" in run.locked and ctk != cur_ctk:
            return
        if "cache_type_v" in run.locked and ctv != cur_ctv:
            return
        if "flash_attn" in run.locked and fa != cur_fa:
            return
        # Quantized V cache requires Flash Attention.
        if fa == "off" and ctv != "f16":
            return
        if (ctk, ctv, fa) not in candidates:
            candidates.append((ctk, ctv, fa))

    _add_kv("q8_0", "q8_0", "on" if "flash_attn" not in run.locked else cur_fa)
    if f16_fits:
        _add_kv("f16", "f16", "on" if "flash_attn" not in run.locked else cur_fa)
        _add_kv("f16", "f16", "off")
    if cur_fa != "on":
        _add_kv(cur_ctk, cur_ctv, "on")

    if len(candidates) <= 1:
        return
    run.notify(
        f"Benchmarking KV cache precision and Flash Attention ({len(candidates)} configs) ..."
    )

    trials: list[BenchTrial] = []
    winner_idx = 0
    best_kv = base_kv

    for idx, kv in enumerate(candidates):
        cand = {
            **run.working,
            "cache_type_k": kv[0],
            "cache_type_v": kv[1],
            "flash_attn": kv[2],
        }
        res = run.server_point(cand)
        sc = score_throughput(res.pp_tps, res.tg_tps, run.workload) if res.error is None else 0.0
        trials.append(
            BenchTrial(
                stage="kv",
                runner="llama-server",
                label=f"ctk={kv[0]}, ctv={kv[1]}, fa={kv[2]}",
                params={"cache_type_k": kv[0], "cache_type_v": kv[1], "flash_attn": kv[2]},
                pp_tps=res.pp_tps,
                tg_tps=res.tg_tps,
                score=sc,
                is_baseline=(idx == 0),
                error=res.error,
            )
        )
        if idx == 0 and res.error is not None:
            run.notes.append(f"KV/Flash-Attention sweep skipped ({res.error}).")
            return
        if sc > trials[winner_idx].score * (1.0 + MIN_RELATIVE_GAIN):
            winner_idx = idx
            best_kv = kv

    base_t, win_t = trials[0], trials[winner_idx]
    updates: dict[str, Any] = {}
    if best_kv[0] != base_kv[0] and "cache_type_k" not in run.locked:
        updates["cache_type_k"] = best_kv[0]
        run.working["cache_type_k"] = best_kv[0]
        run.reasons["cache_type_k"] = (
            f"llama-server: cache_type_k={best_kv[0]} "
            f"({win_t.pp_tps:.1f} pp / {win_t.tg_tps:.1f} tg tok/s)"
        )
    if best_kv[1] != base_kv[1] and "cache_type_v" not in run.locked:
        updates["cache_type_v"] = best_kv[1]
        run.working["cache_type_v"] = best_kv[1]
        run.reasons["cache_type_v"] = (
            f"llama-server: cache_type_v={best_kv[1]} "
            f"({win_t.pp_tps:.1f} pp / {win_t.tg_tps:.1f} tg tok/s)"
        )
    if best_kv[2] != base_kv[2] and "flash_attn" not in run.locked:
        updates["flash_attn"] = best_kv[2]
        run.working["flash_attn"] = best_kv[2]
        run.reasons["flash_attn"] = f"llama-server: flash_attn={best_kv[2]}"

    run.stages.append(
        BenchStageSummary(
            stage="kv",
            runner="llama-server",
            baseline_label=base_t.label,
            winner_label=win_t.label,
            baseline_pp_tps=base_t.pp_tps,
            baseline_tg_tps=base_t.tg_tps,
            baseline_score=base_t.score,
            winner_pp_tps=win_t.pp_tps,
            winner_tg_tps=win_t.tg_tps,
            winner_score=win_t.score,
            updates=updates,
            trials=tuple(replace(t, is_winner=i == winner_idx) for i, t in enumerate(trials)),
        )
    )


def _sweep_batch(run: _BenchmarkRun) -> None:
    if {"batch_size", "ubatch_size"} <= run.locked:
        return
    cur_b = int(run.working.get("batch_size") or (2048 if run.is_gpu else 1024))
    cur_ub = int(run.working.get("ubatch_size") or (512 if run.is_gpu else 256))
    max_b = min(run.effective_ctx, 4096 if run.is_gpu else 2048)

    ub_pool = (256, 512, 1024) if run.is_gpu else (128, 256, 512)
    b_pool = (1024, 2048, 4096) if run.is_gpu else (512, 1024, 2048)

    pairs: list[tuple[int, int]] = [(cur_b, cur_ub)]
    if "ubatch_size" not in run.locked:
        for ub in ub_pool:
            if ub <= cur_b and (cur_b, ub) not in pairs:
                pairs.append((cur_b, ub))
    if "batch_size" not in run.locked:
        for b in b_pool:
            if cur_ub <= b <= max_b and (b, cur_ub) not in pairs:
                pairs.append((b, cur_ub))

    if len(pairs) <= 1:
        return
    run.notify(f"Benchmarking batch & ubatch sizes ({len(pairs)} configs) ...")

    trials: list[BenchTrial] = []
    winner_idx = 0
    best_pair = (cur_b, cur_ub)

    for idx, (b, ub) in enumerate(pairs):
        cand = {**run.working, "batch_size": b, "ubatch_size": ub}
        res = run.server_point(cand)
        sc = score_throughput(res.pp_tps, res.tg_tps, run.workload) if res.error is None else 0.0
        trials.append(
            BenchTrial(
                stage="batch",
                runner="llama-server",
                label=f"batch_size={b}, ubatch_size={ub}",
                params={"batch_size": b, "ubatch_size": ub},
                pp_tps=res.pp_tps,
                tg_tps=res.tg_tps,
                score=sc,
                is_baseline=(idx == 0),
                error=res.error,
            )
        )
        if idx == 0 and res.error is not None:
            run.notes.append(f"Batch-size sweep skipped ({res.error}).")
            return
        if res.pp_tps > trials[winner_idx].pp_tps * (1.0 + MIN_RELATIVE_GAIN):
            winner_idx = idx
            best_pair = (b, ub)

    base_t, win_t = trials[0], trials[winner_idx]
    updates: dict[str, Any] = {}
    if best_pair[0] != cur_b and "batch_size" not in run.locked:
        updates["batch_size"] = best_pair[0]
        run.working["batch_size"] = best_pair[0]
        run.reasons["batch_size"] = (
            f"llama-server: batch_size={best_pair[0]} ({win_t.pp_tps:.1f} pp tok/s)"
        )
    if best_pair[1] != cur_ub and "ubatch_size" not in run.locked:
        updates["ubatch_size"] = best_pair[1]
        run.working["ubatch_size"] = best_pair[1]
        run.reasons["ubatch_size"] = (
            f"llama-server: ubatch_size={best_pair[1]} ({win_t.pp_tps:.1f} pp tok/s)"
        )
    run.stages.append(
        BenchStageSummary(
            stage="batch",
            runner="llama-server",
            baseline_label=base_t.label,
            winner_label=win_t.label,
            baseline_pp_tps=base_t.pp_tps,
            baseline_tg_tps=base_t.tg_tps,
            baseline_score=base_t.score,
            winner_pp_tps=win_t.pp_tps,
            winner_tg_tps=win_t.tg_tps,
            winner_score=win_t.score,
            updates=updates,
            trials=tuple(replace(t, is_winner=i == winner_idx) for i, t in enumerate(trials)),
        )
    )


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

    trials_list: list[BenchTrial] = []
    stage_updates: dict[str, Any] = {}
    base_res = run.server_point(run.working)
    if base_res.error is not None:
        run.notes.append(f"Thread sweep skipped ({base_res.error}).")
        return
    base_pp_t, base_tg_t = base_res.pp_tps, base_res.tg_tps
    win_pp_t, win_tg_t = base_pp_t, base_tg_t

    # Sub-step 1: sweep thread counts (testing threads=nt, threads_batch=nt for each).
    if len(t_cands) > 1:
        run.notify(f"Benchmarking thread counts ({', '.join(map(str, t_cands))}) ...")
        best_t, best_tb = cur_t, cur_tb
        best_tg, best_pp = base_tg_t, base_pp_t
        for nt in t_cands:
            cand = dict(run.working)
            cand["threads"] = nt
            cand["threads_batch"] = nt
            if nt > len(run.hw.preferred_cpus or ()) and not (
                {"cpu_mask", "cpu_strict"} & run.locked
            ):
                cand["cpu_strict"] = 0
                cand.pop("cpu_mask", None)
            res = run.server_point(cand)
            sc = (
                score_throughput(res.pp_tps, res.tg_tps, run.workload) if res.error is None else 0.0
            )
            trials_list.append(
                BenchTrial(
                    stage="threads",
                    runner="llama-server",
                    label=f"threads={nt}",
                    params={"threads": nt, "threads_batch": nt},
                    pp_tps=res.pp_tps,
                    tg_tps=res.tg_tps,
                    score=sc,
                    is_baseline=(nt == cur_t and cur_t == cur_tb),
                    error=res.error,
                )
            )
            if res.error is None:
                if "threads" not in run.locked and res.tg_tps > best_tg * (1.0 + MIN_RELATIVE_GAIN):
                    best_t = nt
                    best_tg = res.tg_tps
                if "threads_batch" not in run.locked and res.pp_tps > best_pp * (
                    1.0 + MIN_RELATIVE_GAIN
                ):
                    best_tb = nt
                    best_pp = res.pp_tps

        if best_t != cur_t and "threads" not in run.locked:
            stage_updates["threads"] = best_t
            run.working["threads"] = best_t
            run.reasons["threads"] = (
                f"llama-server: {best_t} decode threads ({best_tg:.1f} tg tok/s)"
            )
        if best_tb != cur_tb and "threads_batch" not in run.locked:
            stage_updates["threads_batch"] = best_tb
            run.working["threads_batch"] = best_tb
            run.reasons["threads_batch"] = (
                f"llama-server: {best_tb} batch threads ({best_pp:.1f} pp tok/s)"
            )
        if best_t != best_tb and (best_t != cur_t or best_tb != cur_tb):
            # Verify the split (threads, threads_batch) pair directly.
            split_res = run.server_point(run.working)
            if split_res.error is None:
                win_pp_t, win_tg_t = split_res.pp_tps, split_res.tg_tps
            else:
                # Revert unverified split if llama-server rejected it.
                for key, prev in (("threads", cur_t), ("threads_batch", cur_tb)):
                    if key in stage_updates:
                        stage_updates.pop(key, None)
                        run.working[key] = prev
                        run.reasons.pop(key, None)
        else:
            win_pp_t, win_tg_t = best_pp, best_tg

    # Sub-step 2: sweep poll level and CPU affinity sequentially (avoids Cartesian reloads).
    eff_t = int(run.working.get("threads") or cur_t)
    eff_tb = int(run.working.get("threads_batch") or cur_tb)
    cur_poll = int(run.working["poll"]) if run.working.get("poll") is not None else 50
    poll_cands = [] if "poll" in run.locked else [p for p in (0, 50, 100) if p != cur_poll]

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

    affinity_alts: list[tuple[str, int]] = []
    if not ({"cpu_mask", "cpu_strict"} & run.locked):
        if (cur_mask_norm, cur_strict) != ("0x0", 0):
            affinity_alts.append(("0x0", 0))
        if can_use_pref_mask and (cur_mask_norm, cur_strict) != (pref_hex, 1):
            affinity_alts.append((pref_hex, 1))

    if poll_cands or affinity_alts:
        run.notify("Benchmarking CPU affinity and thread polling ...")
        cur_res = run.server_point(run.working)
        cur_sc = (
            score_throughput(cur_res.pp_tps, cur_res.tg_tps, run.workload)
            if cur_res.error is None
            else 0.0
        )
        if not trials_list:
            trials_list.append(
                BenchTrial(
                    stage="threads",
                    runner="llama-server",
                    label=f"mask={cur_mask_norm}, strict={cur_strict}, poll={cur_poll}",
                    params={"cpu_mask": cur_mask_norm, "cpu_strict": cur_strict, "poll": cur_poll},
                    pp_tps=cur_res.pp_tps,
                    tg_tps=cur_res.tg_tps,
                    score=cur_sc,
                    is_baseline=True,
                    error=cur_res.error,
                )
            )

        best_sc = cur_sc
        best_poll = cur_poll
        for poll_val in poll_cands:
            cand = {**run.working, "poll": poll_val}
            res = run.server_point(cand)
            sc = (
                score_throughput(res.pp_tps, res.tg_tps, run.workload) if res.error is None else 0.0
            )
            trials_list.append(
                BenchTrial(
                    stage="threads",
                    runner="llama-server",
                    label=f"poll={poll_val}",
                    params={"poll": poll_val},
                    pp_tps=res.pp_tps,
                    tg_tps=res.tg_tps,
                    score=sc,
                    error=res.error,
                )
            )
            if sc > best_sc * (1.0 + MIN_RELATIVE_GAIN):
                best_sc = sc
                best_poll = poll_val
                win_pp_t, win_tg_t = res.pp_tps, res.tg_tps

        if best_poll != cur_poll and "poll" not in run.locked:
            stage_updates["poll"] = best_poll
            run.working["poll"] = best_poll
            run.reasons["poll"] = f"llama-server: poll={best_poll} ({best_sc:.1f} eff tok/s)"

        for mask_val, strict_val in affinity_alts:
            cand = dict(run.working)
            if strict_val == 0:
                cand["cpu_strict"] = 0
                cand.pop("cpu_mask", None)
            else:
                cand["cpu_mask"] = mask_val
                cand["cpu_strict"] = 1
            res = run.server_point(cand)
            sc = (
                score_throughput(res.pp_tps, res.tg_tps, run.workload) if res.error is None else 0.0
            )
            trials_list.append(
                BenchTrial(
                    stage="threads",
                    runner="llama-server",
                    label=f"mask={mask_val}, strict={strict_val}",
                    params={"cpu_mask": mask_val, "cpu_strict": strict_val},
                    pp_tps=res.pp_tps,
                    tg_tps=res.tg_tps,
                    score=sc,
                    error=res.error,
                )
            )
            if sc > best_sc * (1.0 + MIN_RELATIVE_GAIN):
                best_sc = sc
                win_pp_t, win_tg_t = res.pp_tps, res.tg_tps
                if strict_val == 0:
                    stage_updates["cpu_strict"] = 0
                    stage_updates["cpu_mask"] = None
                    run.working["cpu_strict"] = 0
                    run.working.pop("cpu_mask", None)
                    run.reasons["cpu_strict"] = (
                        f"llama-server: OS thread scheduling outperformed strict pinning "
                        f"({res.tg_tps:.1f} tg tok/s)"
                    )
                else:
                    stage_updates["cpu_mask"] = mask_val
                    stage_updates["cpu_strict"] = 1
                    run.working["cpu_mask"] = mask_val
                    run.working["cpu_strict"] = 1
                    run.reasons["cpu_mask"] = f"llama-server: pinned mask {mask_val}"

    if trials_list:
        if not any(t.is_baseline for t in trials_list):
            trials_list.insert(
                0,
                BenchTrial(
                    stage="threads",
                    runner="llama-server",
                    label=f"threads={cur_t}/{cur_tb}, strict={cur_strict}, poll={cur_poll}",
                    params={
                        "threads": cur_t,
                        "threads_batch": cur_tb,
                        "cpu_strict": cur_strict,
                        "poll": cur_poll,
                    },
                    pp_tps=base_pp_t,
                    tg_tps=base_tg_t,
                    score=score_throughput(base_pp_t, base_tg_t, run.workload),
                    is_baseline=True,
                ),
            )
        b_sc = score_throughput(base_pp_t, base_tg_t, run.workload)
        w_sc = score_throughput(win_pp_t, win_tg_t, run.workload)
        best_idx = max(range(len(trials_list)), key=lambda i: trials_list[i].score)
        base_t_lbl = f"threads={cur_t}/{cur_tb}, strict={cur_strict}, poll={cur_poll}"
        run.stages.append(
            BenchStageSummary(
                stage="threads",
                runner="llama-server",
                baseline_label=base_t_lbl,
                winner_label=_format_params_label(stage_updates) if stage_updates else "baseline",
                baseline_pp_tps=base_pp_t,
                baseline_tg_tps=base_tg_t,
                baseline_score=b_sc,
                winner_pp_tps=win_pp_t,
                winner_tg_tps=win_tg_t,
                winner_score=w_sc,
                updates=stage_updates,
                trials=tuple(
                    replace(t, is_winner=i == best_idx) for i, t in enumerate(trials_list)
                ),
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
    """Compare dynamic expert caching with the current placement on ``llama-server``."""
    if not (run.profile.is_moe and run.is_discrete_gpu and run.caps.moe_cache_mib):
        run.notes.append("Skipped MoE cache: requires a supported MoE model and discrete GPU.")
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
        res = run.server_point(cfg)
        score = score_throughput(res.pp_tps, res.tg_tps, run.workload) if res.error is None else 0.0
        trials.append(
            BenchTrial(
                stage="moe_cache",
                runner="llama-server",
                params=params,
                label=_format_params_label(params),
                pp_tps=res.pp_tps,
                tg_tps=res.tg_tps,
                score=score,
                error=res.error,
                is_baseline=len(trials) == 0,
            )
        )
        if score > trials[winner].score * (1 + MIN_RELATIVE_GAIN):
            winner = len(trials) - 1
            best = cfg
        return res.error is None

    if not measure(best):
        run.notes.append(
            f"MoE cache baseline failed at ctx_size={run.effective_ctx} ({trials[0].error})."
        )
        return

    # Static partial offload and dynamic caching use mutually exclusive placement flags.
    cache_cfg = {**best, "cpu_moe": True}
    cache_cfg.pop("n_cpu_moe", None)
    current = int(cache_cfg.get("moe_cache_mib") or 0)
    if "moe_cache_mib" not in run.locked:
        sizes = _candidate_moe_cache_mibs(run.hw, run.profile, cache_cfg, run.effective_ctx)
        for size in sizes:
            if size > current and not measure({**cache_cfg, "moe_cache_mib": size}):
                break  # Larger allocations will also exceed VRAM.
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
                f"llama-server: {key}={best[key]} "
                f"({chosen.pp_tps:.1f} pp / {chosen.tg_tps:.1f} tg tok/s)"
            )
    run.stages.append(
        BenchStageSummary(
            stage="moe_cache",
            runner="llama-server",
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


def _measure_end_to_end(run: _BenchmarkRun, cfg: Mapping[str, Any]) -> tuple[float, float, float]:
    """Measure the exact configuration on ``llama-server`` (reusing cached trials)."""
    res = run.server_point(cfg)
    if res.error or res.pp_tps <= 0 or res.tg_tps <= 0:
        run.notes.append(
            f"End-to-end llama-server verification failed: {res.error or 'incomplete timings'}"
        )
        return 0.0, 0.0, 0.0
    return res.pp_tps, res.tg_tps, score_throughput(res.pp_tps, res.tg_tps, run.workload)


def _verify(
    run: _BenchmarkRun, initial: dict[str, Any]
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    run.notify("Verifying end-to-end baseline vs tuned configuration on llama-server ...")
    baseline = _measure_end_to_end(run, initial)
    if baseline[2] <= 0:
        if run.working != initial:
            run.notes.append(
                "Baseline end-to-end verification failed; keeping baseline configuration."
            )
            run.working = dict(initial)
            run.reasons.clear()
        return baseline, (0.0, 0.0, 0.0)
    if run.working == initial:
        return baseline, baseline
    final = _measure_end_to_end(run, run.working)
    if final[2] < baseline[2]:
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
    llama_server_bin: str,
    models_dir: Path | None = None,
    auto_tune: bool = True,
    prompt_cache: bool = False,
    uses_swa: bool = False,
    fixed_keys: set[str] | None = None,
    fixed_values: Mapping[str, Any] | None = None,
    groups: Iterable[str] = BENCH_GROUPS,
    n_prompt: int = 512,
    n_gen: int = 64,
    repetitions: int = 1,
    timeout_seconds: float = 600.0,
    available_ram_bytes: int | None = None,
    runner: ServerRunnerFn = _default_server_runner,
    progress_cb: Callable[[str], None] | None = None,
) -> BenchReport:
    """Empirically test parameter candidates directly on ``llama-server``.

    Starts from *baseline_settings* (with *fixed_values* overlaid), sweeps each
    enabled group in order using the exact ``llama-server`` flags Drove serves with
    (including ``mmproj``, ``ple``, ``model_draft``, and ``swa_full``), keeps
    improvements exceeding :data:`MIN_RELATIVE_GAIN`, and verifies the combined
    configuration end-to-end against the baseline.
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
        llama_server_bin=llama_server_bin,
        models_dir=models_dir,
        auto_tune=auto_tune,
        prompt_cache=prompt_cache,
        uses_swa=uses_swa,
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
        llama_server_bin=llama_server_bin,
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
