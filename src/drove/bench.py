"""Empirical model parameter tuning directly against ``llama-server``."""

from __future__ import annotations

import math
import os
import socket
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from pathlib import Path
from typing import Any

import httpx
import psutil

from drove.gguf import GGUFModelProfile
from drove.hardware import (
    HardwareProfile,
    LlamaServerCapabilities,
    _gguf_kv_bits,
    nvidia_free_vram_mib,
)
from drove.llama_args import llama_server_args
from drove.model_config import (
    _DROVE_ONLY_FIELDS,
    ModelConfig,
    Workload,
    coerce_model_config_value,
)
from drove.project_context import CODING_GUIDELINES
from drove.startup_errors import StartupDiagnosis, match_startup_failure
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
    "spec",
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
    "spec": "spec",
    "speculative": "spec",
    "spec_type": "spec",
    "draft": "spec",
}

#: Minimum relative gain required to replace a baseline setting (avoids jitter churn).
MIN_RELATIVE_GAIN = 0.015

#: Least request time assumed outside the server's own timings (HTTP, templating).
#: Trials raise it when they measure more.
_REQUEST_OVERHEAD_SECONDS = 1.0

#: How much slower than the best trial a request must be before it is stopped.
_STOP_MARGIN = 1.25

#: Requests per trial when repeating them costs little next to loading the model.
_AUTO_REPETITIONS = 3

#: How often to check whether ``llama-server`` finished loading.
_HEALTH_POLL_SECONDS = 0.05
#: Grace period between SIGTERM and SIGKILL.
_STOP_SECONDS = 5.0
#: A killed server only exits once the kernel has finished its pending disk reads
#: and freed its memory, which can take many seconds for a large model.
_KILL_SECONDS = 60.0


@dataclass(frozen=True)
class _HarnessPrompt:
    """One coding benchmark prompt and its domain-specific padding template."""

    topic: str
    instruction: str
    code: str
    padding: str


#: Realistic coding prompts varied across repetitions so stateful speculative
#: tables (``ngram-mod``, ``ngram-cache``) cannot replay an earlier completion.
_HARNESS_PROMPTS: tuple[_HarnessPrompt, ...] = (
    _HarnessPrompt(
        topic="Python async worker lease manager",
        instruction=(
            "You are reviewing a Python service module that manages background worker leases.\n"
            "Identify any concurrency bugs, edge cases in timeout expiry, or resource leaks,\n"
            "then propose a minimal patch and explain the reasoning step by step."
        ),
        code="""\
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
```""",
        padding=(
            "\nLease trace #{ref}: worker-{a:02d} renewed shard-{b:02d} {c}ms after deadline "
            "while peer-{d:02d} saw fencing_token={e} in the write-ahead log."
        ),
    ),
    _HarnessPrompt(
        topic="Go bounded ring buffer",
        instruction=(
            "Profile this Go bounded ring buffer for lock contention, wrap-around errors,\n"
            "and silent data loss under concurrent producers, then outline concrete fixes."
        ),
        code="""\
```go
package ring

import "sync"

type Buffer struct {
	mu    sync.Mutex
	items [][]byte
	head  int
	tail  int
	count int
}

func New(capacity int) *Buffer {
	return &Buffer{items: make([][]byte, capacity)}
}

func (b *Buffer) Push(chunk []byte) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.count == len(b.items) {
		b.head = (b.head + 1) % len(b.items)
		b.count--
	}
	b.items[b.tail] = chunk
	b.tail = (b.tail + 1) % len(b.items)
	b.count++
	return true
}

func (b *Buffer) Pop() ([]byte, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.count == 0 {
		return nil, false
	}
	out := b.items[b.head]
	b.head = (b.head + 1) % len(b.items)
	b.count--
	return out, true
}
```""",
        padding=(
            "\nProfiler sample #{ref}: goroutine-{a:02d} blocked {c}ms on ring slot {b:02d} "
            "with consumer-{d:02d} lagging by {e} frames."
        ),
    ),
    _HarnessPrompt(
        topic="SQLite crash-recovery migration store",
        instruction=(
            "Diagnose why this Python SQLite migration runner can leave partial schema state\n"
            "after a crash or lock timeout, and sketch a safe transactional recovery path."
        ),
        code="""\
```python
import sqlite3
from pathlib import Path


class MigrationRunner:
    def __init__(self, db_path: Path) -> None:
        self.conn = sqlite3.connect(db_path, isolation_level=None)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_versions (version INT PRIMARY KEY, checksum TEXT)"
        )

    def applied(self) -> dict[int, str]:
        rows = self.conn.execute("SELECT version, checksum FROM schema_versions").fetchall()
        return {int(v): str(c) for v, c in rows}

    def apply_script(self, version: int, checksum: str, sql: str) -> None:
        existing = self.applied()
        if version in existing:
            return
        self.conn.executescript(sql)
        self.conn.execute(
            "INSERT INTO schema_versions(version, checksum) VALUES (?, ?)",
            (version, checksum),
        )
```""",
        padding=(
            "\nJournal record #{ref}: tx-{e} scanned migration v{a:02d} on volume-{b:02d} "
            "after {c}ms busy wait from checkpoint-{d:02d}."
        ),
    ),
    _HarnessPrompt(
        topic="TypeScript webhook signature verifier",
        instruction=(
            "Audit this TypeScript webhook signature verifier and header parser for timing\n"
            "leaks, replay bypasses, and malformed-input crashes, then harden the implementation."
        ),
        code="""\
```ts
import crypto from "node:crypto";

export interface WebhookResult {
  valid: boolean;
  timestamp: number;
}

export function verifyWebhook(
  secret: string,
  header: string,
  rawBody: string,
  nowSeconds: number,
): WebhookResult {
  const parts = Object.fromEntries(header.split(",").map((pair) => pair.split("=")));
  const ts = Number(parts.t);
  if (Math.abs(nowSeconds - ts) > 300) {
    return { valid: false, timestamp: ts };
  }
  const expected = crypto
    .createHmac("sha256", secret)
    .update(`${ts}.${rawBody}`)
    .digest("hex");
  return { valid: parts.v1 === expected, timestamp: ts };
}
```""",
        padding=(
            "\nGateway log #{ref}: delivery-{e} from edge-{a:02d} arrived with skew={c}ms "
            "for tenant-{b:02d} key-slot-{d:02d}."
        ),
    ),
    _HarnessPrompt(
        topic="Rust upstream circuit breaker",
        instruction=(
            "List the trickiest state transitions in this Rust circuit breaker and write\n"
            "focused regression test cases that expose any broken half-open behavior."
        ),
        code="""\
```rust
use std::time::{Duration, Instant};

#[derive(Debug, PartialEq, Eq)]
pub enum State { Closed, Open(Instant), HalfOpen }

pub struct CircuitBreaker {
    state: State,
    failures: u32,
    threshold: u32,
    cooldown: Duration,
}

impl CircuitBreaker {
    pub fn allow(&mut self, now: Instant) -> bool {
        match self.state {
            State::Closed => true,
            State::Open(until) if now >= until => {
                self.state = State::HalfOpen;
                true
            }
            State::Open(_) => false,
            State::HalfOpen => true,
        }
    }

    pub fn record_failure(&mut self, now: Instant) {
        self.failures += 1;
        if self.failures >= self.threshold {
            self.state = State::Open(now + self.cooldown);
        }
    }

    pub fn record_success(&mut self) {
        self.failures = 0;
        self.state = State::Closed;
    }
}
```""",
        padding=(
            "\nBreaker event #{ref}: upstream-{a:02d} probe-{b:02d} took {c}ms "
            "on pool-{d:02d} epoch={e}."
        ),
    ),
    _HarnessPrompt(
        topic="Python hot-reloading config loader",
        instruction=(
            "Simplify this Python configuration loader so hot reloads are atomic, schema\n"
            "errors pinpoint the offending key, and partial writes cannot corrupt active state."
        ),
        code="""\
```python
import json
from pathlib import Path
from typing import Any


class ConfigLoader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.mtime: float = 0.0
        self.values: dict[str, Any] = {}

    def reload_if_changed(self) -> dict[str, Any]:
        stat = self.path.stat()
        if stat.st_mtime <= self.mtime:
            return self.values
        self.mtime = stat.st_mtime
        self.values.clear()
        parsed = json.loads(self.path.read_text(encoding="utf-8"))
        for key, value in parsed.items():
            self.values[key] = value
        return self.values
```""",
        padding=(
            "\nReload audit #{ref}: watcher-{a:02d} read revision r{e} in {c}ms "
            "for profile-{b:02d} node-{d:02d}."
        ),
    ),
)

#: Distinct task framings used when ``--bench-reps`` exceeds ``len(_HARNESS_PROMPTS)``.
_EXTRA_SAMPLE_ANGLES: tuple[str, ...] = (
    "Pass {pass_num} ({topic}): write targeted regression tests covering boundary inputs.",
    "Pass {pass_num} ({topic}): analyze worst-case latency and memory spikes under bursts.",
    "Pass {pass_num} ({topic}): design metrics, structured logs, and rollout checks.",
    "Pass {pass_num} ({topic}): refactor to isolate pure state transitions from I/O.",
)


def _benchmark_user_text(sample_index: int, min_chars: int) -> str:
    """Build a unique coding prompt and non-repeating padding for *sample_index*."""
    idx = max(0, sample_index)
    prompt = _HARNESS_PROMPTS[idx % len(_HARNESS_PROMPTS)]
    pass_idx = idx // len(_HARNESS_PROMPTS)
    if pass_idx == 0:
        instruction = prompt.instruction
    else:
        angle = _EXTRA_SAMPLE_ANGLES[(pass_idx - 1) % len(_EXTRA_SAMPLE_ANGLES)]
        instruction = angle.format(topic=prompt.topic, pass_num=pass_idx + 1)

    body = f"{instruction}\n\n{prompt.code}\n"
    parts = [body]
    total = len(body)
    seq = 1
    while total < min_chars:
        seed = idx * 997 + seq
        line = prompt.padding.format(
            ref=f"{idx + 1}.{seq}",
            a=(seed * 7) % 89 + 1,
            b=(seed * 11) % 73 + 1,
            c=(seed * 17) % 240 + 5,
            d=(seed * 13) % 67 + 1,
            e=seed * 29 + 101,
        )
        parts.append(line)
        total += len(line)
        seq += 1
    return "".join(parts)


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
    prompt_n: int | None = None
    predicted_n: int | None = None
    startup_failure: StartupDiagnosis | None = None
    #: The request was abandoned because it could no longer beat the best trial.
    stopped_early: bool = False
    #: ``(pp_tps, tg_tps)`` of each request behind the medians above.
    samples: tuple[tuple[float, float], ...] = ()
    #: Longest request time the server's own timings did not account for.
    overhead_seconds: float = 0.0
    #: VRAM left while the server was still loaded, on single-GPU NVIDIA hosts.
    free_vram_mib: int | None = None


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
    prompt_n: int | None = None
    predicted_n: int | None = None
    stopped_early: bool = False
    samples: tuple[tuple[float, float], ...] = ()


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
        # A trial stopped for being too slow ran, and lost: that is a comparison.
        valid = [
            trial
            for trial in self.trials
            if trial.stopped_early or (trial.error is None and trial.score > 0)
        ]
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
    verification_failure: StartupDiagnosis | None = None
    sweep_failures: dict[str, str] = field(default_factory=dict)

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


def losing_request_seconds(
    best_score: float, workload: Workload, n_prompt: int, n_gen: int, overhead: float = 0.0
) -> float | None:
    """Return the time after which a request is clearly slower than *best_score*.

    The score divides the workload's tokens by ``w_pp / pp_tps + w_tg / tg_tps``.
    Each term is the measured phase time scaled by ``weight / measured tokens``,
    so the elapsed time times the smaller scale never exceeds the scored time.
    Fewer tokens than requested only raise the scales, which keeps the bound valid.
    The margin on top keeps noise and *overhead* from stopping a close contender.
    """
    if best_score <= 0:
        return None
    w_pp, w_tg = workload_turn_weights(workload)
    scale = min(w_pp / max(1, n_prompt), w_tg / max(16, n_gen))
    slowest = (w_pp + w_tg) / best_score / scale
    return slowest * _STOP_MARGIN + max(_REQUEST_OVERHEAD_SECONDS, 2 * overhead)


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


# Parsed placement options without typed ModelConfig fields. Never replay arbitrary
# extra_args (they can contain credentials, listeners, and other private options).
_RUNTIME_FLAGS = {
    "device": "--device",
    "split_mode": "--split-mode",
    "kv_unified_per_slot": "--kv-unified-per-slot",
    "device_draft": "--device-draft",
    "cache_type_k_draft": "--cache-type-k-draft",
    "cache_type_v_draft": "--cache-type-v-draft",
}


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
    extra: list[str] = []
    for key, flag in _RUNTIME_FLAGS.items():
        if settings.get(key) is not None:
            extra.extend((flag, str(settings[key])))
    for key in ("kv_unified", "jinja"):
        if settings.get(key) is not None:
            prefix = "--" if settings[key] else "--no-"
            extra.append(prefix + key.replace("_", "-"))
    args = llama_server_args(
        model_path,
        ModelConfig(**cfg_dict, extra_args=extra),
        models_dir=models_dir or model_path.parent,
        hardware=hw,
        host="127.0.0.1",
        port=port,
        auto_tune=auto_tune,
        prompt_cache=prompt_cache,
        uses_swa=uses_swa,
    )
    return [server_bin, *args]


def build_harness_benchmark_payload(
    *,
    n_prompt: int = 512,
    n_gen: int = 64,
    ctx_size: int = 8192,
    include_tools: bool = True,
    count_tokens: Callable[[dict[str, Any]], int] | None = None,
    sample_index: int = 0,
) -> dict[str, Any]:
    """Fit the rendered prompt and completion in one slot, including template overhead.

    Pass a distinct *sample_index* per repetition so stateful speculative caches
    (such as ``ngram-mod`` and ``ngram-cache``) cannot memorize earlier outputs.
    """
    max_tokens = max(16, n_gen)
    target = min(n_prompt, ctx_size - max_tokens - 1)
    if target < 1:
        raise ValueError(
            f"No room for a prompt in a {ctx_size}-token slot with {max_tokens} output tokens"
        )

    def payload_for(system: str, user: str, tools: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": "drove-bench",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
            "cache_prompt": False,
        }
        if tools:
            # llama-server rejects banning EOG tokens when tools install a grammar.
            payload["tools"] = TOOL_DEFINITIONS
        else:
            payload["ignore_eos"] = True
        return payload

    def size(payload: dict[str, Any]) -> int:
        if count_tokens is not None:
            return count_tokens(payload)
        # Approximation for offline previews and injected runners only.
        chars = sum(len(m["content"]) for m in payload["messages"])
        return 16 + chars // 4 + (1500 if "tools" in payload else 0)

    # Decide tool and system-prompt inclusion against one fixed reference prompt so
    # every repetition in a trial uses the same grammar and system-prompt mode.
    system = CODING_GUIDELINES
    reference_user = _benchmark_user_text(0, min_chars=0)
    tools = include_tools and target >= 2048
    if tools and size(payload_for(system, reference_user, True)) > target:
        tools = False
    if not tools and size(payload_for(system, reference_user, False)) > target:
        system = "You are a helpful coding assistant."

    # Keep the largest fitting prefix. Tokenize the complete chat template, since
    # characters per token and the overhead of tool definitions are model-specific.
    text = _benchmark_user_text(sample_index, min_chars=len(reference_user) + target * 6)
    lo, hi = 1, len(text)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = payload_for(system, text[:mid], tools)
        count = size(candidate)
        if count > target:
            hi = mid - 1
        else:
            best = candidate
            if count == target:
                break
            lo = mid + 1
    if best is None:
        raise ValueError(f"Chat template and prompt do not fit the {target}-token input budget")
    return best


def _server_slot_ctx(client: httpx.Client, deadline: float) -> int:
    """Read the loaded server's post-fit per-slot context size from ``/props``."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError("Timed out sizing the benchmark prompt")
    response = client.get("/props", timeout=remaining)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Invalid response from /props")
    settings = data.get("default_generation_settings")
    ctx = settings.get("n_ctx") if isinstance(settings, dict) else None
    if type(ctx) is not int or ctx <= 0:
        raise ValueError("Missing per-slot context size in /props")
    return ctx


def _server_payload(
    client: httpx.Client,
    deadline: float,
    n_prompt: int,
    n_gen: int,
    *,
    ctx_size: int,
    sample_index: int = 0,
) -> dict[str, Any]:
    """Use the loaded server's post-fit slot limit and actual chat tokenizer."""

    def request(path: str, body: dict[str, Any]) -> dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError("Timed out sizing the benchmark prompt")
        response = client.post(path, json=body, timeout=remaining)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError(f"Invalid response from {path}")
        return data

    def count_tokens(payload: dict[str, Any]) -> int:
        prompt = request("/apply-template", payload).get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("Missing rendered prompt in /apply-template")
        tokens = request(
            "/tokenize", {"content": prompt, "add_special": True, "parse_special": True}
        ).get("tokens")
        if not isinstance(tokens, list) or not tokens:
            raise ValueError("Missing prompt tokens in /tokenize")
        return len(tokens)

    return build_harness_benchmark_payload(
        n_prompt=n_prompt,
        n_gen=n_gen,
        ctx_size=ctx_size,
        count_tokens=count_tokens,
        sample_index=sample_index,
    )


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


def _read_log_tail(fd: int) -> str:
    # On a timeout the child may still be writing. Read a bounded snapshot
    # without moving the shared file offset.
    try:
        limit = 256 * 1024
        start = max(0, os.fstat(fd).st_size - limit)
        return os.pread(fd, limit, start).decode("utf-8", errors="replace")
    except OSError:
        return ""


def _server_startup_failure(stderr: str, returncode: int | None) -> ServerTrialResult:
    # The benchmark log is temporary. Keep actionable advice in the report,
    # but never copy arbitrary backend output into the CLI or JSON.
    diagnosis = match_startup_failure(stderr, local=True)
    if diagnosis is None:
        if returncode is None:
            diagnosis = StartupDiagnosis(
                "llama-server startup timed out", "Increase --bench-timeout and retry."
            )
        else:
            status = f"signal {-returncode}" if returncode < 0 else f"code {returncode}"
            diagnosis = StartupDiagnosis(
                f"llama-server exited during startup with {status}",
                "Run 'drove doctor' and check that llama-server can load this model.",
            )
    return ServerTrialResult(0.0, 0.0, diagnosis.reason, startup_failure=diagnosis)


class ServerStuckError(RuntimeError):
    """A killed ``llama-server`` is still alive, so later trials would compete with it."""

    def __init__(self, pid: int) -> None:
        super().__init__(f"llama-server (PID {pid}) did not exit after it was killed")
        self.pid = pid


def _stop_server(proc: subprocess.Popen[str], *, force: bool) -> None:
    """Stop *proc* and wait until its memory is free for the next trial."""
    if not force:
        proc.terminate()
        try:
            proc.wait(timeout=_STOP_SECONDS)
            return
        except subprocess.TimeoutExpired:
            pass
    proc.kill()
    try:
        proc.wait(timeout=_KILL_SECONDS)
    except subprocess.TimeoutExpired:
        raise ServerStuckError(proc.pid) from None


ServerRunnerFn = Callable[[list[str], dict[str, Any], int, float], ServerTrialResult]


def _default_server_runner(
    cmd: list[str],
    n_prompt: int,
    n_gen: int,
    repetitions: int | None,
    timeout_seconds: float,
    *,
    request_budget: float | None = None,
) -> ServerTrialResult:
    """Launch ``llama-server``, wait for ``/health``, run harness request(s), and stop.

    With *repetitions* unset, send several requests if the first one is quick
    next to loading the model. With *request_budget*, a request still running
    after that many seconds has lost to the best trial, so the server is stopped.
    """
    port = _allocate_free_port()
    run_cmd = _with_port(cmd, port)
    base_url = f"http://127.0.0.1:{port}"
    started = time.monotonic()
    deadline = started + max(10.0, timeout_seconds)
    proc: subprocess.Popen[str] | None = None
    abandoned = False

    with tempfile.TemporaryFile() as log_file:
        try:
            proc = subprocess.Popen(
                run_cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
            with httpx.Client(base_url=base_url, trust_env=False) as client:
                # 1. Wait until llama-server finishes loading model, mmproj, KV, and MoE cache.
                while True:
                    rc = proc.poll()
                    remaining = deadline - time.monotonic()
                    if rc is not None or remaining <= 0:
                        return _server_startup_failure(_read_log_tail(log_file.fileno()), rc)
                    try:
                        resp = client.get(f"{base_url}/health", timeout=min(2.0, remaining))
                        if resp.status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(_HEALTH_POLL_SECONDS)

                load_seconds = time.monotonic() - started
                # 2. Measure harness-shaped /v1/chat/completions request(s).
                # Each repetition uses a distinct prompt so stateful speculative
                # tables (such as ngram-mod and ngram-cache) cannot memorize and
                # replay earlier deterministic completions.
                try:
                    ctx_size = _server_slot_ctx(client, deadline)
                except (httpx.HTTPError, ValueError) as exc:
                    return ServerTrialResult(0.0, 0.0, f"Cannot size benchmark prompt: {exc}")
                samples: list[tuple[float, float]] = []
                overhead = 0.0
                reps = repetitions
                while reps is None or len(samples) < reps:
                    try:
                        payload = _server_payload(
                            client,
                            deadline,
                            n_prompt,
                            n_gen,
                            ctx_size=ctx_size,
                            sample_index=len(samples),
                        )
                    except (httpx.HTTPError, ValueError) as exc:
                        return ServerTrialResult(0.0, 0.0, f"Cannot size benchmark prompt: {exc}")
                    sent = time.monotonic()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return ServerTrialResult(0.0, 0.0, "llama-server request timed out")
                    try:
                        resp = client.post(
                            f"{base_url}/v1/chat/completions",
                            json=payload,
                            timeout=min(remaining, request_budget or remaining),
                        )
                    except httpx.ReadTimeout as exc:
                        # The response is not streamed, so the read timeout
                        # covers the whole request.
                        if request_budget is None or request_budget >= remaining:
                            return ServerTrialResult(
                                0.0, 0.0, f"llama-server request failed: {exc}"
                            )
                        abandoned = True
                        return ServerTrialResult(
                            0.0,
                            0.0,
                            f"stopped after {request_budget:.1f}s: slower than the best trial",
                            stopped_early=True,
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
                    timings = body["timings"]
                    prompt_n = timings.get("prompt_n")
                    predicted_n = timings.get("predicted_n")
                    if type(prompt_n) is not int or prompt_n <= 0:
                        return ServerTrialResult(0.0, 0.0, "missing prompt token count")
                    if type(predicted_n) is not int or predicted_n < 16:
                        return ServerTrialResult(0.0, 0.0, "fewer than 16 generated tokens")
                    samples.append(parsed)
                    elapsed = time.monotonic() - sent
                    timed = prompt_n / parsed[0] + predicted_n / parsed[1]
                    overhead = max(overhead, elapsed - timed)
                    if reps is None:
                        cheap = elapsed <= max(3.0, load_seconds / 3)
                        reps = _AUTO_REPETITIONS if cheap else 1

                return ServerTrialResult(
                    statistics.median(pp for pp, _ in samples),
                    statistics.median(tg for _, tg in samples),
                    prompt_n=prompt_n,
                    predicted_n=predicted_n,
                    samples=tuple(samples),
                    overhead_seconds=overhead,
                    free_vram_mib=nvidia_free_vram_mib(),
                )
        except OSError as exc:
            if proc is None:
                reason = os.strerror(exc.errno) if exc.errno is not None else type(exc).__name__
                diagnosis = StartupDiagnosis(
                    f"could not launch llama-server ({reason})",
                    "Check the selected runtime's executable. For a managed build, run "
                    "'drove runtime doctor'. For a system build, check llama_server_bin.",
                )
                return ServerTrialResult(0.0, 0.0, diagnosis.reason, startup_failure=diagnosis)
            return ServerTrialResult(0.0, 0.0, str(exc))
        finally:
            if proc is not None and proc.poll() is None:
                # An abandoned request can hold up a polite stop, so skip the wait.
                _stop_server(proc, force=abandoned)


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


def _climb[T: (int, float)](values: Iterable[T], current: T, holds_up: Callable[[T], bool]) -> None:
    """Try ordered *values* outward from *current* until each direction gets worse.

    Every trial reloads the model, and these settings have a single peak in
    practice, so values beyond a clear drop are not worth a launch.
    """
    ordered = sorted(values)
    above = [v for v in ordered if v > current]
    below = [v for v in reversed(ordered) if v < current]
    for direction in (above, below):
        for value in direction:
            if not holds_up(value):
                break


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
    #: Requests per trial; None until the first trial shows how many are cheap.
    repetitions: int | None
    timeout_seconds: float
    available_ram_bytes: int | None
    runner: ServerRunnerFn | None
    progress_cb: Callable[[str], None] | None
    working: dict[str, Any]
    locked: set[str]
    notes: list[str] = field(default_factory=list)
    sweep_failures: dict[str, str] = field(default_factory=dict)
    stages: list[BenchStageSummary] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)
    verification_failure: StartupDiagnosis | None = None
    _cache: dict[tuple[str, ...], ServerTrialResult] = field(default_factory=dict)
    _overhead: float = 0.0
    _budgets: dict[tuple[str, ...], float] = field(default_factory=dict)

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

    def skip_sweep(self, baseline: BenchTrial) -> None:
        """Record a failed baseline under the same group ID used by successful trials."""
        assert baseline.error is not None
        self.sweep_failures[baseline.stage] = baseline.error

    def server_point(
        self,
        cfg: Mapping[str, Any],
        *,
        verify: bool = False,
        beat: BenchTrial | None = None,
    ) -> ServerTrialResult:
        """Reuse identical commands within the sweep, then remeasure finalists.

        *beat* is the trial a candidate must outperform to matter. Leave it unset
        when the caller needs the rates of losing trials too.
        """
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
        cache_key = tuple(cmd)
        repetitions = max(3, self.repetitions or 0) if verify else self.repetitions
        budget = None
        if beat is not None:
            # First requests are often slower, so compare with the slowest one.
            rates = beat.samples or ((beat.pp_tps, beat.tg_tps),)
            slowest = min(score_throughput(pp, tg, self.workload) for pp, tg in rates)
            budget = losing_request_seconds(
                slowest, self.workload, self.n_prompt, self.n_gen, self._overhead
            )
        if not verify and cache_key in self._cache:
            cached = self._cache[cache_key]
            # A stopped trial only proves it loses to an equal or better score.
            if not cached.stopped_early or (
                budget is not None and budget <= self._budgets[cache_key]
            ):
                return cached

        if self.runner is None:
            result = _default_server_runner(
                cmd,
                self.n_prompt,
                self.n_gen,
                repetitions,
                self.timeout_seconds,
                request_budget=budget,
            )
        else:
            payload = build_harness_benchmark_payload(
                n_prompt=self.n_prompt, n_gen=self.n_gen, ctx_size=self.effective_ctx
            )
            result = self.runner(cmd, payload, repetitions or 1, self.timeout_seconds)
        self._overhead = max(self._overhead, result.overhead_seconds)
        if self.repetitions is None and result.samples:
            # Medians are only comparable over the same number of requests.
            self.repetitions = len(result.samples)
        if not verify:
            self._cache[cache_key] = result
            if budget is not None:
                self._budgets[cache_key] = budget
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

    sweep = _ScoredSweep(run, "moe")
    ordered = [base_cut, *(c for c in reversed(cutoffs) if c != base_cut)]
    for cut in ordered:
        res = sweep.compare(_cfg_for_cut(cut), {"n_cpu_moe": cut}, f"n_cpu_moe={cut}")
        if res.error is not None:
            if len(sweep.trials) == 1:
                run.skip_sweep(sweep.best)
                return
            if not res.stopped_early and cut < base_cut:
                # Fewer CPU-offloaded blocks require more VRAM; smaller cutoffs will also OOM.
                break

    if len(sweep.trials) <= 1:
        return
    win_t = sweep.best
    best_cut = win_t.params["n_cpu_moe"]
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
    sweep.record_stage(updates)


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
        repack_cands.append(not cur_repack)

    combos = list(product(lm_cands, lzm_cands, repack_cands))
    if len(combos) <= 1:
        return
    run.notify(f"Benchmarking load/lazy/repack modes ({len(combos)} combinations) ...")

    sweep = _ScoredSweep(run, "load")
    for lm, lazy, repack in combos:
        cand = dict(run.working)
        if lm != "auto" or "load_mode" in run.working:
            cand["load_mode"] = lm
        if lazy != "auto" or "lazy_mode" in run.working:
            cand["lazy_mode"] = lazy
        if not repack or "repack" in run.working:
            cand["repack"] = repack
        res = sweep.compare(
            cand,
            {"load_mode": lm, "lazy_mode": lazy, "repack": repack},
            f"load_mode={lm}, lazy_mode={lazy}, repack={repack}",
        )
        if len(sweep.trials) == 1 and res.error is not None:
            run.skip_sweep(sweep.best)
            return

    sweep.apply_winner(rates_for={"load_mode"})


def _sweep_kv(run: _BenchmarkRun) -> None:
    if {"cache_type_k", "cache_type_v", "flash_attn"} <= run.locked:
        return
    cur_ctk = str(run.working.get("cache_type_k") or "f16")
    cur_ctv = str(run.working.get("cache_type_v") or "f16")
    cur_fa = str(
        run.working.get("flash_attn") or ("on" if (run.auto_tune and run.hw.is_tunable) else "auto")
    )

    f16_fits = True
    if run.is_discrete_gpu:
        non_exp = _non_expert_gpu_bytes(run.profile, run.working)
        if run.working.get("cpu_moe") is True:
            min_cache = (
                int(run.working.get("moe_cache_mib") or 512) * _MIB if run.caps.moe_cache_mib else 0
            )
            gpu_weights = non_exp + min_cache
        else:
            offloaded = 0
            if isinstance(nc := run.working.get("n_cpu_moe"), int) and nc > 0:
                offloaded = sum(sz for i, sz in run.profile.expert_block_bytes if i < nc)
            gpu_weights = (
                run.profile.active_weight_bytes
                if run.working.get("lazy_mode") == "on"
                else run.profile.total_bytes
            ) - offloaded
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

    flash = cur_fa if "flash_attn" in run.locked else "on"
    _add_kv("q8_0", "q8_0", flash)
    _add_kv("q8_0", "q4_0", flash)
    if f16_fits:
        _add_kv("f16", "f16", flash)
        _add_kv("f16", "f16", "off")
    if cur_fa != "on":
        _add_kv(cur_ctk, cur_ctv, "on")

    if len(candidates) <= 1:
        return
    run.notify(
        f"Benchmarking KV cache precision and Flash Attention ({len(candidates)} configs) ..."
    )

    sweep = _ScoredSweep(run, "kv")
    for ctk, ctv, fa in candidates:
        params = {"cache_type_k": ctk, "cache_type_v": ctv, "flash_attn": fa}
        cand = {**run.working, **params} if sweep.trials else dict(run.working)
        res = sweep.compare(cand, params, f"ctk={ctk}, ctv={ctv}, fa={fa}")
        if len(sweep.trials) == 1 and res.error is not None:
            run.skip_sweep(sweep.best)
            return

    sweep.apply_winner(rates_for={"cache_type_k", "cache_type_v"})


@dataclass
class _ScoredSweep:
    """Record llama-server sweep trials and track the winning configuration.

    ``measure()`` compares candidates against one unchanged stage baseline;
    ``compare()`` requires each new winner to beat the current incumbent.
    """

    run: _BenchmarkRun
    stage: str
    keys: tuple[str, ...] = ()
    trials: list[BenchTrial] = field(default_factory=list)
    winner: int = 0

    def _record(
        self, res: ServerTrialResult, params: dict[str, Any], label: str, score: float
    ) -> BenchTrial:
        trial = BenchTrial(
            stage=self.stage,
            runner="llama-server",
            params=params,
            label=label,
            pp_tps=res.pp_tps,
            tg_tps=res.tg_tps,
            score=score,
            is_baseline=not self.trials,
            error=res.error,
            prompt_n=res.prompt_n,
            predicted_n=res.predicted_n,
            stopped_early=res.stopped_early,
            samples=res.samples,
        )
        self.trials.append(trial)
        return trial

    def compare(self, cfg: dict[str, Any], params: dict[str, Any], label: str) -> ServerTrialResult:
        """Placement, loading and KV trials must improve on the current winner."""
        res = self.run.server_point(cfg, beat=self.best if self.trials else None)
        score = (
            score_throughput(res.pp_tps, res.tg_tps, self.run.workload)
            if res.error is None
            else 0.0
        )
        self._record(res, params, label, score)
        if score > self.best.score * (1 + MIN_RELATIVE_GAIN):
            self.winner = len(self.trials) - 1
        return res

    def apply_winner(self, *, rates_for: set[str]) -> None:
        """Apply changes relative to the effective defaults recorded in the first trial."""
        baseline, best = self.trials[0], self.best
        updates = {}
        for key, value in best.params.items():
            if value == baseline.params[key] or key in self.run.locked:
                continue
            updates[key] = value
            self.run.working[key] = value
            reason = f"llama-server: {key}={value}"
            if key in rates_for:
                reason += f" ({best.pp_tps:.1f} pp / {best.tg_tps:.1f} tg tok/s)"
            self.run.reasons[key] = reason
        self.record_stage(updates)

    def measure(self, *, full: bool = False, **changes: Any) -> BenchTrial:
        """Run one candidate. *full* keeps the rates of trials that cannot win."""
        params = {k: self.run.working[k] for k in self.keys if k in self.run.working}
        params.update({k: v for k, v in changes.items() if k not in self.run.locked})
        for trial in self.trials:
            if trial.params == params:
                return trial
        beat = self.best if self.trials and not full else None
        res = self.run.server_point({**self.run.working, **params}, beat=beat)
        score = (
            score_throughput(res.pp_tps, res.tg_tps, self.run.workload)
            if res.error is None
            else 0.0
        )
        trial = self._record(res, params, _format_params_label(params), score)
        # Apply the noise threshold once against the baseline. After that, rank
        # all qualifying candidates by the same end-to-end objective.
        if score > self.trials[0].score * (1 + MIN_RELATIVE_GAIN) and score > self.best.score:
            self.winner = len(self.trials) - 1
        return trial

    def holds_up(self, **changes: Any) -> bool:
        """Measure one candidate and tell whether it stays within noise of the best."""
        best = self.best.score
        return self.measure(**changes).score >= best * (1 - MIN_RELATIVE_GAIN)

    @property
    def best(self) -> BenchTrial:
        return self.trials[self.winner]

    def record_stage(self, updates: dict[str, Any]) -> None:
        base, best = self.trials[0], self.best
        self.run.stages.append(
            BenchStageSummary(
                stage=self.stage,
                runner="llama-server",
                baseline_label=base.label,
                winner_label=best.label,
                baseline_pp_tps=base.pp_tps,
                baseline_tg_tps=base.tg_tps,
                baseline_score=base.score,
                winner_pp_tps=best.pp_tps,
                winner_tg_tps=best.tg_tps,
                winner_score=best.score,
                updates=updates,
                trials=tuple(replace(t, is_winner=t is best) for t in self.trials),
            )
        )

    def finish(self) -> None:
        if len(self.trials) < 2:
            return
        best = self.best
        updates = {k: v for k, v in best.params.items() if self.run.working.get(k) != v}
        for key, value in updates.items():
            if value is None:
                self.run.working.pop(key, None)
                self.run.reasons.pop(key, None)
            else:
                self.run.working[key] = value
                self.run.reasons[key] = f"llama-server: {key}={value} ({best.score:.1f} eff tok/s)"
        self.record_stage(updates)


def _sweep_batch(run: _BenchmarkRun) -> None:
    if {"batch_size", "ubatch_size"} <= run.locked:
        return
    cur_b = int(run.working.get("batch_size") or (2048 if run.is_gpu else 1024))
    cur_ub = int(run.working.get("ubatch_size") or (512 if run.is_gpu else 256))
    max_b = min(run.effective_ctx, 4096 if run.is_gpu else 2048)
    ub_pool = (256, 512, 1024) if run.is_gpu else (128, 256, 512)
    b_pool = (1024, 2048, 4096) if run.is_gpu else (512, 1024, 2048)

    run.notify("Benchmarking batch & ubatch sizes ...")
    sweep = _ScoredSweep(run, "batch", ("batch_size", "ubatch_size"))
    baseline = sweep.measure()
    if baseline.error:
        run.skip_sweep(baseline)
        return
    if "ubatch_size" not in run.locked:
        _climb(
            [ub for ub in ub_pool if ub <= cur_b],
            cur_ub,
            lambda ub: sweep.holds_up(ubatch_size=ub),
        )
    if "batch_size" not in run.locked:
        _climb(
            [b for b in b_pool if cur_ub <= b <= max_b],
            cur_b,
            lambda b: sweep.holds_up(batch_size=b),
        )
    sweep.finish()


def _sweep_threads(run: _BenchmarkRun) -> None:
    keys = ("threads", "threads_batch", "cpu_mask", "cpu_strict", "poll")
    if set(keys) <= run.locked:
        return
    sweep = _ScoredSweep(run, "threads", keys)
    baseline = sweep.measure()
    if baseline.error:
        run.skip_sweep(baseline)
        return

    cur_t = int(run.working.get("threads") or run.hw.perf_cores or 4)
    cur_tb = int(run.working.get("threads_batch") or cur_t)
    if not {"threads", "threads_batch"} <= run.locked:
        counts = sorted({cur_tb, *_candidate_thread_counts(run.hw, cur_t)})
        run.notify(f"Benchmarking thread counts ({', '.join(map(str, counts))}) ...")
        # Prefill and decode can peak at different counts, so keep going while
        # either rate holds up. *full* because the split below needs both rates.
        peak = {"pp": baseline.pp_tps, "tg": baseline.tg_tps}

        def try_count(nt: int) -> bool:
            trial = sweep.measure(full=True, threads=nt, threads_batch=nt)
            floor = 1 - MIN_RELATIVE_GAIN
            useful = trial.pp_tps >= peak["pp"] * floor or trial.tg_tps >= peak["tg"] * floor
            peak["pp"] = max(peak["pp"], trial.pp_tps)
            peak["tg"] = max(peak["tg"], trial.tg_tps)
            return useful

        if cur_tb != cur_t:
            try_count(cur_t)
        _climb(counts, cur_t, try_count)
        # Separate prefill and decode peaks suggest a split to try. Only a
        # measured pair can win, including when one of the counts is fixed.
        if not {"threads", "threads_batch"} & run.locked:
            valid = [trial for trial in sweep.trials if trial.score > 0]
            if valid:
                decode = max(valid, key=lambda t: t.tg_tps)
                prefill = max(valid, key=lambda t: t.pp_tps)
                if decode is not prefill:
                    sweep.measure(
                        threads=decode.params.get("threads", cur_t),
                        threads_batch=prefill.params.get("threads_batch", cur_tb),
                    )

    if "poll" not in run.locked:
        run.notify("Benchmarking thread polling ...")
        counts_best = sweep.best.params
        _climb(
            (0, 50, 100),
            int(counts_best.get("poll", 50)),
            lambda poll: sweep.holds_up(**{**counts_best, "poll": poll}),
        )

    if not {"cpu_mask", "cpu_strict"} & run.locked:
        best = sweep.best.params
        t = int(best.get("threads") or cur_t)
        tb = int(best.get("threads_batch") or t)
        preferred = run.hw.preferred_cpus
        can_pin = run.hw.is_linux and preferred and max(t, tb) <= len(preferred)
        mask = _preferred_cpu_mask(run.hw, best) if run.auto_tune else best.get("cpu_mask")
        if mask or best.get("cpu_strict"):
            sweep.measure(**{**best, "cpu_mask": None, "cpu_strict": 0})
        if can_pin:
            pref_hex = hex(sum(1 << cpu for cpu in preferred))
            if _normalize_mask(mask) != pref_hex or best.get("cpu_strict", 1) != 1:
                sweep.measure(**{**best, "cpu_mask": pref_hex, "cpu_strict": 1})
    sweep.finish()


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
    sweep = _ScoredSweep(run, "moe_cache")
    best = dict(run.working)
    # Cache size and free VRAM of the latest trial that ran with a cache.
    room: tuple[int, int] | None = None

    def measure(cfg: dict[str, Any]) -> bool:
        nonlocal best, room
        params = {k: cfg[k] for k in _CACHE_KEYS if k in cfg}
        res = sweep.compare(cfg, params, _format_params_label(params))
        if (
            res.free_vram_mib is not None
            and run.hw.gpu_backend == "cuda"
            and cfg.get("moe_cache_mib")
        ):
            room = (int(cfg["moe_cache_mib"]), res.free_vram_mib)
        if sweep.best is sweep.trials[-1]:
            best = cfg
        return res.error is None or res.stopped_early

    def holds_up(cfg: dict[str, Any]) -> bool:
        previous = sweep.best.score
        measure(cfg)
        return sweep.trials[-1].score >= previous * (1 - MIN_RELATIVE_GAIN)

    if not measure(best):
        run.skip_sweep(sweep.trials[0])
        return

    # Static partial offload and dynamic caching use mutually exclusive placement flags.
    cache_cfg = {**best, "cpu_moe": True}
    cache_cfg.pop("n_cpu_moe", None)
    current = int(cache_cfg.get("moe_cache_mib") or 0)
    if "moe_cache_mib" not in run.locked:
        sizes = _candidate_moe_cache_mibs(run.hw, run.profile, cache_cfg, run.effective_ctx)
        for size in (s for s in sizes if s > current):
            if room is not None and size - room[0] > room[1]:
                run.notes.append(
                    f"Skipped moe_cache_mib={size} and larger: only {room[1]} MiB of VRAM "
                    f"was free at moe_cache_mib={room[0]}."
                )
                break
            previous = sweep.best.score
            if not measure({**cache_cfg, "moe_cache_mib": size}):
                break  # Larger allocations will also exceed VRAM.
            # A drop only says something about the size when the best trial also
            # uses a cache: a small cache can lose where a large one wins.
            if (
                current
                and not partial
                and sweep.trials[-1].score < previous * (1 - MIN_RELATIVE_GAIN)
            ):
                break
        # A smaller cache only helps when a larger one does not.
        if int(best.get("moe_cache_mib") or 0) <= current:
            for size in reversed(sizes):
                if (
                    size < current
                    and not holds_up({**cache_cfg, "moe_cache_mib": size})
                    and not partial
                ):
                    break
    if partial and current:
        measure(cache_cfg)

    if (
        run.caps.moe_cache_cpu_share
        and "moe_cache_cpu_share" not in run.locked
        and best.get("cpu_moe")
        and best.get("moe_cache_mib")
    ):
        current_share = float(best.get("moe_cache_cpu_share") or 0)
        share_cfg = dict(best)

        def try_share(share: float) -> bool:
            candidate = {**share_cfg, "moe_cache_cpu_share": share}
            limit = (run.hw.logical_cpus or 0) - 2
            if (
                share > 0
                and candidate.get("load_mode") in ("none", "dio", "mlock")
                and "threads" not in run.locked
                and 0 < limit < int(candidate.get("threads") or 0)
            ):
                candidate["threads"] = limit
            return holds_up(candidate)

        _climb((0.0, 0.25, 0.5, 0.75), current_share, try_share)

    if not partial and run.defer_moe_to_cache and run.can_change_offload:
        cuts = _candidate_ncmoe_cutoffs(run.hw, run.profile, best, run.effective_ctx)
        partial_cuts = [c for c in cuts if 0 < c < _all_moe_block_cutoff(run.profile)]
        if partial_cuts:
            candidate = {**best, "n_cpu_moe": min(partial_cuts)}
            for key in ("cpu_moe", "moe_cache_mib", "moe_cache_cpu_share"):
                candidate.pop(key, None)
            measure(candidate)

    if len(sweep.trials) == 1:
        run.notes.append(
            "Skipped MoE cache: no alternative cache sizes or CPU shares "
            "fit the memory budget and fixed settings."
        )
        return
    chosen = sweep.best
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
    sweep.record_stage(updates)


def _measure_end_to_end(run: _BenchmarkRun, cfg: Mapping[str, Any]) -> tuple[float, float, float]:
    """Measure an independent sample, outside the exploration cache."""
    res = run.server_point(cfg, verify=True)
    if res.error or res.pp_tps <= 0 or res.tg_tps <= 0:
        run.verification_failure = res.startup_failure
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
    if final[2] <= baseline[2] * (1 + MIN_RELATIVE_GAIN):
        run.notes.append(
            f"Combined settings failed to beat baseline by {MIN_RELATIVE_GAIN:.1%} "
            "in fresh verification; "
            "keeping baseline configuration."
        )
        run.working = dict(initial)
        run.reasons.clear()
        if final[2] > 0:
            final = baseline
    return baseline, final


def _uses_draft_threshold(spec_type: str | None, *, has_draft_model: bool) -> bool:
    """Whether ``--spec-draft-p-min`` applies to this speculative configuration."""
    if spec_type == "none":
        return False
    if has_draft_model:
        return True
    if not isinstance(spec_type, str):
        return False
    return any(part.strip().startswith("draft-") for part in spec_type.split(","))


def _sweep_spec(run: _BenchmarkRun) -> None:
    """Compare speculative decoding strategies and acceptance thresholds."""
    keys = ("spec_type", "draft_p_min", "spec_ngram_size_n", "spec_ngram_size_m")
    if {"spec_type", "draft_p_min"} <= run.locked:
        return
    has_draft_model = bool(run.working.get("model_draft"))
    cur_spec = run.working.get("spec_type")
    has_locked_ngram_sizes = bool({"spec_ngram_size_n", "spec_ngram_size_m"} & run.locked)

    spec_candidates: list[str | None] = [cur_spec]
    if "spec_type" not in run.locked and not has_draft_model and not has_locked_ngram_sizes:
        if cur_spec not in (None, "none"):
            spec_candidates.append("none")
        if run.profile.has_mtp and run.caps.draft_mtp and "draft-mtp" not in spec_candidates:
            spec_candidates.append("draft-mtp")
        if run.caps.spec_ngram_mod and "ngram-mod" not in spec_candidates:
            spec_candidates.append("ngram-mod")
        if run.caps.spec_ngram_cache and "ngram-cache" not in spec_candidates:
            spec_candidates.append("ngram-cache")

    can_tune_p_min = "draft_p_min" not in run.locked and (
        _uses_draft_threshold(cur_spec, has_draft_model=has_draft_model)
        or any(
            _uses_draft_threshold(cand, has_draft_model=has_draft_model)
            for cand in spec_candidates[1:]
        )
    )
    if len(spec_candidates) <= 1 and not can_tune_p_min:
        return

    run.notify("Benchmarking speculative decoding ...")
    sweep = _ScoredSweep(run, "spec", keys)
    baseline = sweep.measure()
    if baseline.error:
        run.skip_sweep(baseline)
        return

    for cand_spec in spec_candidates[1:]:
        changes: dict[str, Any] = {"spec_type": cand_spec}
        for stale in ("spec_ngram_size_n", "spec_ngram_size_m"):
            if stale in run.working:
                changes[stale] = None
        if not _uses_draft_threshold(cand_spec, has_draft_model=has_draft_model):
            if "draft_p_min" in run.working and "draft_p_min" not in run.locked:
                changes["draft_p_min"] = None
        sweep.measure(**changes)

    best_params = sweep.best.params
    best_spec = best_params.get("spec_type", cur_spec)
    if "draft_p_min" not in run.locked and _uses_draft_threshold(
        best_spec, has_draft_model=has_draft_model
    ):
        cur_p_min = float(best_params.get("draft_p_min") or 0.5)
        _climb(
            (0.4, 0.5, 0.65, 0.8),
            cur_p_min,
            lambda p_min: sweep.holds_up(**{**best_params, "draft_p_min": p_min}),
        )

    sweep.finish()


_SWEEPS: dict[str, Callable[[_BenchmarkRun], None]] = {
    "moe": _sweep_moe,
    "load": _sweep_load,
    "kv": _sweep_kv,
    "batch": _sweep_batch,
    "threads": _sweep_threads,
    "moe_cache": _sweep_moe_cache,
    "spec": _sweep_spec,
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
    repetitions: int | None = None,
    timeout_seconds: float = 600.0,
    available_ram_bytes: int | None = None,
    runner: ServerRunnerFn | None = None,
    progress_cb: Callable[[str], None] | None = None,
    drove_command: str = "drove",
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
    # Several groups can share a cached baseline. Keep per-group failures in JSON,
    # but report each cause once even if fresh verification succeeds.
    failed_groups: dict[str, list[str]] = {}
    for group, reason in run.sweep_failures.items():
        failed_groups.setdefault(reason, []).append(group)
    for reason, skipped in failed_groups.items():
        run.notes.append(f"Skipped {', '.join(skipped)} ({reason}).")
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
        sweep_failures=run.sweep_failures,
        verification_failure=(
            run.verification_failure.for_model(model_name, drove_command=drove_command)
            if run.verification_failure
            else None
        ),
    )
