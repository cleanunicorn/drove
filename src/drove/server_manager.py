"""Manages the llama-server subprocess lifecycle."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import importlib.util
import logging
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import psutil

if TYPE_CHECKING:
    from collections.abc import Iterable

    from drove.model_config import ModelConfig

from drove import host_memory
from drove.backend import (
    BACKEND_ASR,
    BACKEND_CLEF,
    BACKEND_LLAMA,
    BACKEND_MLX,
    BACKEND_TTS,
    detect_backend,
    infer_asr_model_type,
)
from drove.config import DEFAULT_PROMPT_CACHE_DIR, Config
from drove.gguf import gguf_shard_paths, inspect_gguf_model, uses_sliding_window_attention
from drove.hardware import (
    HardwareProfile,
    ModelTuningRecommendation,
    detect_hardware,
    detect_llama_capabilities,
    effective_eviction_limits,
    recommend_mlx_settings,
    recommend_model_settings,
    resolve_llama_tuning_layer,
    runtime_free_memory,
)
from drove.llama_args import llama_server_args
from drove.model_config import (
    config_path_for_model,
    global_config_path,
    load_download_info,
    load_global_model_config,
    load_model_config,
    raw_llama_tuning_overrides,
    resolve_active_mmproj_path,
    resolve_model_relative_paths,
)
from drove.model_store import (
    ModelStore,
    estimate_primary_memory,
    mlx_model_dir,
    resolve_draft_model,
    validate_model_name,
)
from drove.runtimes import clef_head, diagnostic_binary, lease, resolve_binary
from drove.startup_errors import (
    LOG_HINT,
    MODEL,
    OUT_OF_MEMORY,
    BackendStartupError,
    BackendStartupTimeout,
    StartupDiagnosis,
    diagnose_startup_failure,
    lost_backend_message,
)

logger = logging.getLogger(__name__)

HEALTH_CHECK_INTERVAL = 0.5  # seconds between health poll attempts
STOP_TIMEOUT_SECONDS = 10.0
# How long to wait for a backend that dropped a request to turn out to be dead.
_EXIT_WAIT_SECONDS = 2.0
# How long a dead backend may take to give back its GPU and pinned memory.
DEAD_EXIT_TIMEOUT_SECONDS = 60.0
# An MLX worker writes its whole KV cache (tens of GB for a large model with a
# long context) while it shuts down, so it gets far longer before SIGKILL.
MLX_STOP_TIMEOUT_SECONDS = 120.0
IDLE_CHECK_INTERVAL_SECONDS = 30.0  # how often each idle watcher re-evaluates its model


_STDERR_MAX_BYTES = 256 * 1024  # keep last 256 KB of stderr

_PROMPT_CACHE_GLOB = "slot-*.bin"
_MLX_CACHE_GLOB = "mlx-cache.*"
# Temp files the MLX worker writes before renaming them into place
# (MlxLmRuntime.close); one left behind means that save was killed.
_MLX_CACHE_TMP_GLOB = ".mlx-cache.*.tmp.safetensors"
_PROMPT_CACHE_FILE_RE = re.compile(r"^slot-(\d+)\.bin$")
_PROMPT_CACHE_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PROMPT_CACHE_SLUG_RE = re.compile(r"-[0-9a-f]{8}$")


def _prompt_cache_slug(model_name: str) -> str:
    """Return a filesystem-safe directory name for a model's prompt cache.

    Model names contain path separators ("unsloth/Qwen3-8B-GGUF"), so they are
    sanitized and suffixed with a short digest of the original name to keep
    two models that sanitize to the same string apart.
    """
    safe = _PROMPT_CACHE_UNSAFE_RE.sub("_", model_name).strip("_") or "model"
    digest = hashlib.sha256(model_name.encode()).hexdigest()[:8]
    return f"{safe}-{digest}"


def _make_private(path: Path, mode: int) -> None:
    """Give *path* the owner-only *mode* if this user owns it and others have access."""
    try:
        info = path.lstat()
        if not stat.S_ISLNK(info.st_mode) and info.st_uid == os.getuid() and info.st_mode & 0o077:
            path.chmod(mode)
    except OSError as e:
        logger.debug("Could not make %s private: %s", path, e)


def _check_draft_backend(backend: str, draft_path: Path, draft_ref: str) -> None:
    """Reject a draft model the target's backend cannot load as its draft.

    llama-server takes a GGUF file; the MLX worker takes an MLX model directory.
    Checked before eviction, so a mismatched draft cannot evict anything.
    """
    if backend not in (BACKEND_LLAMA, BACKEND_MLX):
        return
    if draft_path.is_dir():
        draft_backend = BACKEND_MLX
    else:
        draft_backend = detect_backend(draft_path, load_model_config(draft_path))
    if draft_backend != backend:
        expected = "a GGUF model" if backend == BACKEND_LLAMA else "an MLX model"
        raise ValueError(
            f"Draft model '{draft_ref}' uses the {draft_backend} backend, but a {backend} "
            f"model needs {expected} as its draft."
        )


def _estimate_model_memory(
    model_path: Path,
    model_cfg: ModelConfig | None = None,
    models_dir: Path | None = None,
) -> int:
    """Estimate the memory needed to serve a model, in bytes.

    Uses on-disk file size as a proxy for resident weight memory: all shards
    for sharded GGUF models, all .safetensors files for MLX models, all .onnx
    files in the directory for ASR models, or the single model file otherwise.
    When speculative decoding (`model_draft`) is configured, the draft model's
    weights are included too. KV cache and runtime overhead are not counted, so
    budgets should leave headroom.
    """
    total = _estimate_primary_memory(model_path, model_cfg, models_dir)
    if model_cfg is not None and model_cfg.model_draft and models_dir is not None:
        try:
            draft_path = resolve_draft_model(models_dir, model_path, model_cfg.model_draft)
        except ValueError:
            draft_path = None
        if draft_path is not None:
            total += _estimate_primary_memory(draft_path, None, models_dir)
    return total


_mlx_model_dir = mlx_model_dir
_estimate_primary_memory = estimate_primary_memory


# Returned by ServerManager._ensure_running_locked: release the lock and retry.
_RETRY = object()

# How long an uncacheable tuning result (failed --help probe) from the pre-lock
# warm-up stays valid for the locked start; older entries are probed again.
_TUNING_HANDOFF_TTL_SECONDS = 60.0


class BackendUnavailableError(BackendStartupError):
    """The backend executable is missing or cannot be launched.

    Distinct from ``FileNotFoundError``, which the proxy reads as "unknown
    model" (404); this one is a server-side problem (503). It always carries a
    diagnosis, since drove itself knows what is missing.
    """

    def __init__(self, message: str, *, diagnosis: StartupDiagnosis) -> None:
        super().__init__(message, diagnosis=diagnosis)


async def _read_context_length(client: httpx.AsyncClient, base: str) -> int | None:
    """llama-server reports the per-slot window after fitting and parallel allocation."""
    try:
        response = await client.get(f"{base}/props", timeout=2.0)
        if response.status_code != 200:
            return None
        props = response.json()
    except httpx.HTTPError, ValueError:
        # Older servers may not expose properties. Keep the catalog fallback.
        return None
    settings = props.get("default_generation_settings") if isinstance(props, dict) else None
    length = settings.get("n_ctx") if isinstance(settings, dict) else None
    return length if type(length) is int and length > 0 else None


def _config_mtimes(model_path: Path, models_dir: Path) -> tuple[float, float]:
    """Return model and global config timestamps, using zero for absent files."""
    model = config_path_for_model(model_path)
    global_cfg = global_config_path(models_dir)
    return (
        model.stat().st_mtime if model.exists() else 0.0,
        global_cfg.stat().st_mtime if global_cfg.exists() else 0.0,
    )


@dataclass(frozen=True)
class LoadedContext:
    """A running backend's window and the configuration it started with."""

    model_path: Path
    config_mtimes: tuple[float, float]
    length: int

    def matches(self, primary: Path, models_dir: Path) -> bool:
        """Check the catalog entry on the worker thread, ignoring stale snapshots."""
        if self.model_path != primary:
            return False
        try:
            return self.config_mtimes == _config_mtimes(primary, models_dir)
        except OSError:
            return False


def _oom_kill_count() -> int:
    """Processes the Linux kernel has OOM-killed since boot (0 when unknown)."""
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("oom_kill "):
                return int(line.split()[1])
    except OSError, ValueError:
        pass
    return 0


def _is_exiting(pid: int) -> bool:
    """Whether the kernel has torn down *pid*'s memory but not finished its exit.

    A killed backend can take many seconds to release its GPU, so its exit
    status arrives long after its connections have dropped.
    """
    try:
        return Path(f"/proc/{pid}/statm").read_text().split()[0] == "0"
    except OSError, IndexError:
        return False


class _ModelInstance:
    """State for a single running llama-server process."""

    def __init__(
        self,
        model_name: str,
        process: asyncio.subprocess.Process,
        port: int,
        model_path: Path,
        config_mtimes: tuple[float, float],
        backend: str = BACKEND_LLAMA,
        *,
        process_group: bool = False,
    ) -> None:
        self.model_name = model_name
        self.process = process
        self.port = port
        self.model_path = model_path
        self.backend = backend
        self.process_group = process_group or backend == BACKEND_TTS
        self.config_mtimes = config_mtimes  # (per-model mtime, global mtime) at startup
        self.context_length: int | None = None  # per request, reported by llama-server
        self.needs_restart: bool = False
        self.stopping: bool = False  # drove itself is ending the process
        self.dead: bool = False  # it dropped a request and is gone, perhaps not reaped yet
        self._oom_kills_at_start = _oom_kill_count()
        self.est_memory_bytes: int = 0
        self.loaded_at: float = time.time()
        self.last_request_time: float = time.monotonic()
        self.active_requests: int = 0
        self._stderr_buf: bytearray = bytearray()
        self._stderr_task: asyncio.Task[None] | None = None

    def start_stderr_reader(self) -> None:
        """Start a background task that continuously drains stderr into a buffer."""
        if self.process.stderr is not None:
            self._stderr_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        assert self.process.stderr is not None
        try:
            while True:
                chunk = await self.process.stderr.read(8192)
                if not chunk:
                    break
                self._stderr_buf.extend(chunk)
                # Trim to keep only the tail
                if len(self._stderr_buf) > _STDERR_MAX_BYTES:
                    self._stderr_buf = self._stderr_buf[-_STDERR_MAX_BYTES:]
        except Exception:
            pass

    @property
    def stderr_text(self) -> str:
        return bytes(self._stderr_buf).decode(errors="replace").strip()

    @property
    def is_running(self) -> bool:
        return self.process.returncode is None

    @property
    def out_of_memory(self) -> bool:
        """Whether the kernel's OOM killer appears to have ended this backend."""
        code = self.process.returncode
        # uv reports its worker's SIGKILL as 128 + 9.
        killed = code in (-signal.SIGKILL, 128 + signal.SIGKILL) or (
            code is None and _is_exiting(self.process.pid)
        )
        return killed and not self.stopping and _oom_kill_count() > self._oom_kills_at_start

    @property
    def idle_seconds(self) -> float:
        return time.monotonic() - self.last_request_time

    def get_process_stats(self) -> dict[str, object] | None:
        if not self.is_running:
            return None
        try:
            proc = psutil.Process(self.process.pid)
            mem = proc.memory_info()
            cpu_times = proc.cpu_times()
            elapsed = time.time() - proc.create_time()
            rss = mem.rss
            cpu_seconds = cpu_times.user + cpu_times.system
            if self.process_group:
                # uv is only the supervisor; model allocations and inference
                # CPU time belong to its Python worker and worker descendants.
                for child in proc.children(recursive=True):
                    try:
                        child_mem = child.memory_info()
                        child_cpu = child.cpu_times()
                    except psutil.NoSuchProcess, psutil.AccessDenied:
                        continue
                    rss += child_mem.rss
                    cpu_seconds += child_cpu.user + child_cpu.system
            cpu_pct = cpu_seconds / elapsed * 100 if elapsed > 0 else 0
            return {
                "memory_rss_bytes": rss,
                "cpu_percent": round(cpu_pct, 1),
            }
        except psutil.NoSuchProcess, psutil.AccessDenied:
            return None


# (GGUF shard revisions, PLE file revisions, mmproj revision, llama-server path, its mtime)
type _TuningShardRevision = tuple[Path, int, int, int]
type _TuningKey = tuple[
    tuple[_TuningShardRevision, ...],
    tuple[_TuningShardRevision, ...],
    _TuningShardRevision | None,
    str,
    float,
]
# (recommendation, whether it may be cached)
type _TuningResult = tuple[ModelTuningRecommendation | None, bool]


def _tuning_shard_revision(path: Path) -> _TuningShardRevision:
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def _tuning_optional_revision(path: Path) -> _TuningShardRevision:
    return _tuning_shard_revision(path) if path.exists() else (path, -1, -1, -1)


class ServerManager:
    """Manages multiple llama-server subprocesses, one per model.

    Each model gets its own llama-server on a dynamically assigned port.
    Models are started lazily on first request and stopped after idle timeout.
    """

    def __init__(self, config: Config, *, hardware: HardwareProfile | None = None) -> None:
        self._config = config
        self._hardware = (
            hardware if hardware is not None else detect_hardware(diagnostic_binary(config))
        )
        self._instances: dict[str, _ModelInstance] = {}
        self._idle_tasks: dict[str, asyncio.Task[None]] = {}
        # Guards registry changes and eviction decisions. Never held while a
        # backend waits for health or restores its prompt cache (see _start).
        self._lock = asyncio.Lock()
        # Models spawned but not yet ready (healthy and cache restored). Each
        # event fires when that start settles: ready, failed, or stopped.
        self._starting: dict[str, asyncio.Event] = {}
        # Models waiting for others to be evicted, whose saved prompt cache is needed next.
        self._incoming: set[str] = set()
        # (path, mtime) → whether that GGUF uses sliding-window attention.
        self._swa_cache: dict[tuple[str, float], bool | None] = {}
        self._tuning_cache: dict[_TuningKey, ModelTuningRecommendation | None] = {}
        # One computation per key at a time: concurrent cold starts share it.
        self._tuning_inflight: dict[_TuningKey, asyncio.Future[_TuningResult]] = {}
        # An uncacheable result (failed --help probe) is handed to the next caller
        # once, so the pre-lock warm-up and the locked start do not both probe.
        # Entries carry a monotonic timestamp and expire after
        # _TUNING_HANDOFF_TTL_SECONDS, so a start that never reached the
        # locked path cannot leave a stale result for a much later start.
        self._tuning_handoff: dict[_TuningKey, tuple[float, ModelTuningRecommendation | None]] = {}

    @property
    def is_running(self) -> bool:
        return any(inst.is_running for inst in self._instances.values())

    @property
    def loaded_models(self) -> list[str]:
        return [name for name, inst in self._instances.items() if inst.is_running]

    def context_snapshot(self) -> dict[str, LoadedContext]:
        """Copy live context data on the event loop without touching the filesystem."""
        return {
            name: LoadedContext(inst.model_path, inst.config_mtimes, inst.context_length)
            for name, inst in self._instances.items()
            if inst.context_length is not None and inst.is_running and name not in self._starting
        }

    @staticmethod
    def request_context_length(slot: object | None) -> int | None:
        """The window of the instance that actually handles this request."""
        return slot.context_length if isinstance(slot, _ModelInstance) else None

    @property
    def current_model(self) -> str | None:
        """The fallback model: the first ready loaded model, else the first loaded one.

        A model still starting is returned only when no loaded model is ready;
        ``fallback_model`` waits for it before it is claimed.
        """
        models = self.loaded_models
        ready = [name for name in models if name not in self._starting]
        candidates = ready or models
        return candidates[0] if candidates else None

    async def fallback_model(self) -> str | None:
        """The model to serve a request that names none, once it is ready.

        Waits out a start in progress, so a model-less request is never sent
        to a backend that is not yet healthy or still restoring its prompt
        cache. Returns None when no model is loaded (for instance, the only
        start failed). Claim the result with ``request_started`` without an
        await in between.
        """
        while True:
            model = self.current_model
            if model is None or (starting := self._starting.get(model)) is None:
                return model
            await starting.wait()

    @property
    def model_loaded_at(self) -> float | None:
        """For backwards compatibility — returns loaded_at of the first model."""
        models = self.loaded_models
        if models:
            return self._instances[models[0]].loaded_at
        return None

    @property
    def idle_seconds(self) -> float:
        """For backwards compatibility — returns minimum idle across all models."""
        running = [inst for inst in self._instances.values() if inst.is_running]
        if not running:
            return 0.0
        return min(inst.idle_seconds for inst in running)

    def _get_config_mtimes(self, model_path: Path) -> tuple[float, float]:
        return _config_mtimes(model_path, self._config.models_dir)

    def base_url_for(self, model_name: str) -> str:
        inst = self._instances.get(model_name)
        port = inst.port if inst else 0
        return f"http://{self._config.llama_server_host}:{port}"

    @property
    def base_url(self) -> str:
        """For backwards compatibility — returns base_url of the first loaded model."""
        model = self.current_model
        if model:
            return self.base_url_for(model)
        return f"http://{self._config.llama_server_host}:0"

    def get_process_stats(self) -> dict[str, object] | None:
        """Return aggregated stats, or per-model stats if multiple models loaded."""
        running = {name: inst for name, inst in self._instances.items() if inst.is_running}
        if not running:
            return None
        if len(running) == 1:
            return next(iter(running.values())).get_process_stats()
        return {name: inst.get_process_stats() for name, inst in running.items()}

    def get_all_model_info(self) -> list[dict[str, object]]:
        """Return status info for all loaded models."""
        now = time.time()
        result = []
        for name, inst in self._instances.items():
            if not inst.is_running:
                continue
            result.append(
                {
                    "name": name,
                    "loaded_seconds": round(now - inst.loaded_at, 1),
                    "idle_seconds": round(inst.idle_seconds, 1),
                    "idle_timeout_seconds": self._config.idle_timeout_seconds,
                    "active_requests": inst.active_requests,
                    "port": inst.port,
                    "est_memory_bytes": inst.est_memory_bytes,
                }
            )
        return result

    def record_request(self, model_name: str) -> None:
        """Call on each proxied request to reset the idle timer for a model."""
        inst = self._instances.get(model_name)
        if inst:
            inst.last_request_time = time.monotonic()

    def request_started(self, model_name: str) -> object | None:
        """Mark a request as in-flight for a model.

        Returns the claimed slot to pass to ``request_finished``, or None when
        the model is not loaded.
        """
        # Claims synchronously, with no await between lookup and increment, so
        # no stop can interleave; the idle watcher re-checks under the lock.
        return self._claim_slot(model_name)

    def request_finished(self, model_name: str, slot: object | None = None) -> None:
        """Mark a request as complete and reset the idle timer for a model.

        *slot* is what ``ensure_running(claim=True)`` or ``request_started``
        returned. When given, only that instance is released: if the model has
        since been restarted, the new instance's count is left alone.
        """
        inst = self._instances.get(model_name)
        if slot is not None and inst is not slot:
            return
        if inst:
            inst.active_requests = max(0, inst.active_requests - 1)
            inst.last_request_time = time.monotonic()

    async def lost_backend_message(self, model_name: str, slot: object | None) -> str:
        """Explain why the backend holding *slot* dropped a request (client-safe)."""
        diagnosis = None
        if isinstance(slot, _ModelInstance):
            # The connection drops slightly before the process can be reaped.
            deadline = time.monotonic() + _EXIT_WAIT_SECONDS
            while (
                slot.is_running
                and not _is_exiting(slot.process.pid)
                and time.monotonic() < deadline
            ):
                await asyncio.sleep(0.05)
            slot.dead = not slot.is_running or _is_exiting(slot.process.pid)
            if slot.out_of_memory:
                diagnosis = OUT_OF_MEMORY
            elif slot.stopping:
                diagnosis = StartupDiagnosis("drove unloaded it", "Send the request again.")
            elif slot.dead:
                diagnosis = StartupDiagnosis("the backend exited unexpectedly", LOG_HINT)
            logger.error(
                "Backend for model=%s dropped a request (exit code %s): %s",
                model_name,
                slot.process.returncode,
                diagnosis.reason if diagnosis else "connection lost",
            )
        return lost_backend_message(model_name, diagnosis)

    async def ensure_running(self, model_name: str, *, claim: bool = False) -> object | None:
        """Ensure llama-server is running for the requested model.

        If the model is already loaded with an up-to-date config, this is a no-op.
        When the per-model or global config file has been modified since startup,
        the instance is restarted if idle; otherwise it is flagged for restart once
        all in-flight requests finish (the idle watcher handles that case).
        When ``max_loaded_models`` or the ``max_memory`` budget would be
        exceeded, least-recently-used models are drained (wait for their active
        requests to finish) and evicted before starting the new one.

        A model that is running, ready and on its current config is returned
        without taking the manager lock, so another model's cold start never
        delays it. A model another request is starting is waited for and then
        shared; starting, restarting and evicting run under the lock, which is
        released while a backend waits for health and restores its cache.

        If *claim* is True, atomically increment ``active_requests`` before
        returning: with no await between choosing the instance and claiming
        it, and with every stop either unregistering the instance before its
        first await or re-checking ``active_requests`` under the lock, a
        concurrent eviction or idle stop cannot kill this server between the
        time ``ensure_running`` returns and the request is forwarded.  Callers passing
        ``claim=True`` must pair it with a later ``request_finished`` call,
        passing the slot this returns (None when *claim* is False).
        Raises ValueError for an unsafe or non-canonical model name, before
        any instance lookup, so alternate spellings never become new keys.
        """
        validate_model_name(model_name)
        while True:
            inst = self._instances.get(model_name)
            if self._is_ready(model_name, inst):
                # Fast path, no lock: the check and the claim run without an
                # await between them, and every stop removes the instance from
                # the registry before its first await, so a model cannot be
                # stopped between this check and the claim. A cold start of
                # another model never delays a request for a loaded one.
                return self._claim_slot(model_name) if claim else None
            if (starting := self._starting.get(model_name)) is not None:
                # Another request is starting this model: reuse its instance.
                await starting.wait()
                continue
            # Inspecting the GGUF and probing llama-server can take seconds on a
            # first start; warm that cache before taking the lock so requests for
            # other models are not held up behind it.
            await self._prewarm_model_tuning(model_name)
            async with self._lock:
                if model_name in self._starting:
                    continue  # a start began while we waited for the lock
                slot = await self._ensure_running_locked(model_name, claim=claim)
            if slot is not _RETRY:
                return slot

    def _is_ready(self, model_name: str, inst: _ModelInstance | None) -> bool:
        """Whether *inst* is running, fully started, and on its current config."""
        return (
            inst is not None
            and inst.is_running
            and not inst.dead
            and model_name not in self._starting
            and self._get_config_mtimes(inst.model_path) == inst.config_mtimes
        )

    async def _ensure_running_locked(self, model_name: str, *, claim: bool) -> object | None:
        """The slow path of ``ensure_running``: restart, evict, start (lock held).

        Returns ``_RETRY`` when a concurrent request began starting this model
        while eviction had the lock released: the caller waits for that start.
        """
        inst = self._instances.get(model_name)
        if inst is not None and inst.is_running and not inst.dead:
            # Check whether the config changed since this instance was started.
            current_mtimes = self._get_config_mtimes(inst.model_path)
            if current_mtimes != inst.config_mtimes:
                if inst.active_requests == 0:
                    # A broken replacement config must not cost us the
                    # healthy instance we are about to stop.
                    self._prepare_start(model_name)
                    logger.info(
                        "Config changed for model=%s, restarting with new config",
                        model_name,
                    )
                    await self._stop_instance(model_name)
                    # Fall through to _evict_if_needed + _start
                else:
                    logger.info(
                        "Config changed for model=%s, will restart when requests finish",
                        model_name,
                    )
                    inst.needs_restart = True
                    return self._claim_slot(model_name) if claim else None
            else:
                # Running with current config, nothing to do.
                return self._claim_slot(model_name) if claim else None
        elif inst is not None:
            # Clean up stale instance if process died
            await self._stop_instance(model_name)
        # Resolve before evicting so an unknown model cannot evict anything.
        # Validate the config (and backend choice) first too, so a broken
        # sidecar cannot evict healthy models for a start that must fail.
        model_path, model_cfg, backend = self._prepare_start(model_name)
        if backend == BACKEND_LLAMA:
            self._llama_binary(model_cfg)
        incoming_bytes = _estimate_model_memory(model_path, model_cfg, self._config.models_dir)
        self._incoming.add(model_name)
        try:
            await self._evict_if_needed(incoming_bytes, model_name=model_name)
        finally:
            self._incoming.discard(model_name)
        # Eviction may have released the lock to drain a busy model, and a
        # concurrent request for this model may have started it meanwhile.
        if model_name in self._starting:
            return _RETRY
        inst = self._instances.get(model_name)
        if inst is not None and inst.is_running and not inst.dead:
            return self._claim_slot(model_name) if claim else None
        if inst is not None:
            await self._stop_instance(model_name)
        # _start re-reads the config: a sidecar edited while eviction waited
        # must be what launches (and what the recorded mtimes describe).
        await self._start(model_name)
        return self._claim_slot(model_name) if claim else None

    def _prepare_start(self, model_name: str) -> tuple[Path, ModelConfig, str]:
        """Resolve the model and validate its config and backend, touching nothing.

        Raises FileNotFoundError for an unknown model and ValueError (which
        includes TOML and pydantic validation errors) for a broken config.
        """
        model_path = self._resolve_model(model_name)
        model_cfg = self._effective_model_config(model_path)
        backend = detect_backend(model_path, model_cfg)
        if backend == BACKEND_CLEF:
            self._clef_binaries(model_cfg)
            from drove.workers.clef import validate_files

            try:
                validate_files(model_path, self._config.models_dir, model_cfg.ctx_size)
            except ValueError as exc:
                raise BackendUnavailableError(
                    str(exc), diagnosis=StartupDiagnosis("Clef model validation failed", str(exc))
                ) from exc
        if backend in (BACKEND_LLAMA, BACKEND_MLX):
            ignored = model_cfg.validate_speculative(backend)
            if ignored:
                # Usually inherited from _global.toml, which also serves GGUF models;
                # setting them on an MLX model directly is refused by the CLI.
                logger.warning(
                    "Model %s uses the MLX backend, which supports only draft-simple "
                    "speculative decoding with model_draft; ignoring %s",
                    model_name,
                    ", ".join(ignored),
                )
        if backend == BACKEND_LLAMA:
            model_cfg.to_llama_args()  # Reject unsupported speculative options before eviction.
            llama_overrides, global_dict, model_dict = self._explicit_llama_settings(model_cfg)
            combined = {**llama_overrides, **global_dict, **model_dict}
            if combined.get("mmproj"):
                resolve_model_relative_paths(
                    model_path, (combined["mmproj"],), models_dir=self._config.models_dir
                )
            if combined.get("ple"):
                resolve_model_relative_paths(
                    model_path, combined["ple"], models_dir=self._config.models_dir
                )
        if model_cfg.model_draft:
            draft_path = resolve_draft_model(
                self._config.models_dir, model_path, model_cfg.model_draft
            )
            _check_draft_backend(backend, draft_path, model_cfg.model_draft)
        return model_path, model_cfg, backend

    def _effective_eviction_limits(self) -> tuple[int, int, str]:
        """Return (max_loaded_models, max_memory_bytes, max_memory_label)."""
        return effective_eviction_limits(self._config, self._hardware)

    def _claim_slot(self, model_name: str) -> _ModelInstance | None:
        """Increment active_requests for a model, synchronously.

        Needs no lock as long as the caller does not await between selecting
        the instance and calling this: stops unregister an instance before
        their first await, and the idle watcher re-checks under the lock.
        Returns the claimed instance, which identifies the slot to release.
        """
        inst = self._instances.get(model_name)
        if inst is not None:
            inst.active_requests += 1
            inst.last_request_time = time.monotonic()
        return inst

    async def _evict_if_needed(
        self, incoming_bytes: int = 0, *, model_name: str | None = None
    ) -> None:
        """Evict loaded models until count and memory budgets allow one more.

        Two independent limits apply: ``max_loaded_models`` caps the number of
        loaded models, and ``max_memory`` caps the combined memory estimate of
        the loaded models plus *incoming_bytes* (the estimate for the model
        about to start). Either limit set to 0 means unlimited.

        Prefers evicting a model with no active connections: models that are
        still serving in-flight requests are left running. Among the idle
        models the least-recently-used is chosen. Only when every loaded model
        is busy do we fall back to draining the least-recently-used one (wait
        for its active requests to finish before stopping it).

        *model_name* is the model about to start: if a concurrent request has
        started it while the lock was released, return without evicting
        anything, so the caller can reuse that instance.

        Must be called while holding ``self._lock``.
        """
        max_models, max_memory, max_memory_label = self._effective_eviction_limits()
        if max_models <= 0 and max_memory <= 0:
            return  # unlimited

        if max_memory > 0 and incoming_bytes > max_memory:
            logger.warning(
                "Model memory estimate (%d bytes) alone exceeds max_memory=%s; "
                "starting it anyway after evicting all other models",
                incoming_bytes,
                max_memory_label,
            )

        # Loop: draining the busy fallback releases the lock, so the situation
        # may change while we wait. Re-evaluate from scratch after every drain
        # or eviction — memory pressure can require evicting more than one model.
        while True:
            running = {n: i for n, i in self._instances.items() if i.is_running}
            if model_name is not None and model_name in running:
                return
            over_count = max_models > 0 and len(running) >= max_models
            used_bytes = sum(i.est_memory_bytes for i in running.values())
            over_memory = (
                max_memory > 0 and bool(running) and used_bytes + incoming_bytes > max_memory
            )
            if not over_count and not over_memory:
                return

            # A starting model counts toward the budgets but is never a victim:
            # its starter is about to claim it. With only starting models left,
            # release the lock until one settles, then re-evaluate.
            evictable = {n: i for n, i in running.items() if n not in self._starting}
            if not evictable:
                await self._wait_for_a_start()
                continue
            # Prefer an idle model (no active connections); pick LRU among those.
            # Fall back to the LRU of all running models only when all are busy.
            idle = {n: i for n, i in evictable.items() if i.active_requests == 0}
            candidates = idle or evictable
            victim_name = min(candidates, key=lambda n: candidates[n].last_request_time)
            victim = running[victim_name]

            if victim.active_requests == 0:
                reason = (
                    f"max_loaded_models={max_models}"
                    if over_count
                    else f"max_memory={max_memory_label}"
                )
                logger.info("Evicting model=%s to make room (%s)", victim_name, reason)
                await self._stop_instance(victim_name)
                continue

            # Every running model is busy: wait for the LRU to drain. Release
            # the lock while waiting so its in-flight requests can complete.
            logger.info(
                "Waiting for %d active request(s) on model=%s before evicting",
                victim.active_requests,
                victim_name,
            )
            self._lock.release()
            try:
                while victim.active_requests > 0:
                    await asyncio.sleep(0.5)
            finally:
                await self._relock()
            # The victim may have been re-claimed (or capacity freed) while the
            # lock was released; loop back to re-evaluate before stopping anything.

    async def _wait_for_a_start(self) -> None:
        """Release the lock until any in-progress start settles (lock held)."""
        waits = [asyncio.ensure_future(event.wait()) for event in self._starting.values()]
        self._lock.release()
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waits:
                waiter.cancel()
            await self._relock()

    async def _reacquire_lock(self) -> bool:
        """Take back the lock this task released, even if cancelled meanwhile.

        Callers released the lock inside an ``async with self._lock`` block,
        which releases it again on exit. Giving up on a cancelled acquire
        would make that exit release a lock held by another task, so the
        acquire is shielded and always completed. Returns True when the task
        was cancelled while waiting; the caller must re-raise it.
        """
        acquire = asyncio.ensure_future(self._lock.acquire())
        cancelled = False
        while True:
            try:
                await asyncio.shield(acquire)
                return cancelled
            except asyncio.CancelledError:
                if acquire.cancelled():
                    raise  # the loop itself is shutting down
                cancelled = True

    async def _relock(self) -> None:
        """``_reacquire_lock``, re-raising a cancellation once the lock is held."""
        if await self._reacquire_lock():
            raise asyncio.CancelledError

    async def stop(self) -> None:
        """Gracefully stop all running llama-server processes."""
        async with self._lock:
            names = list(self._instances.keys())
            for name in names:
                await self._stop_instance(name)

    async def stop_model(self, model_name: str) -> None:
        """Gracefully stop a specific model's llama-server."""
        async with self._lock:
            await self._stop_instance(model_name)

    async def _start(self, model_name: str) -> None:
        """Spawn a backend for a model that has no tracked instance or watcher.

        Must be called while holding ``self._lock``, and returns with it held.
        The lock is released while the backend becomes healthy and its prompt
        cache is restored, so requests for other models are not held up. The
        instance stays registered meanwhile (it counts toward capacity) and is
        marked in ``_starting``: it is neither claimed nor evicted until ready.
        Refuses rather than overwrite an existing entry, which would leave its
        process untracked.
        """
        if (
            model_name in self._instances
            or model_name in self._idle_tasks
            or model_name in self._starting
        ):
            raise RuntimeError(f"Model {model_name!r} is already registered; not starting it again")
        model_path, model_cfg, backend = self._prepare_start(model_name)
        # Match the settings used for this launch. Edits during tuning or process
        # creation must still invalidate the instance's reported context window.
        config_mtimes = self._get_config_mtimes(model_path)

        port = _find_free_port()
        slot_save_path: Path | None = None
        runtime_binary = None
        use_process_group = backend in (BACKEND_TTS, BACKEND_CLEF)
        if backend == BACKEND_CLEF:
            llama, clef = self._clef_binaries(model_cfg)
            runtime_binary = llama
            cmd = [
                sys.executable,
                "-m",
                "drove.workers.clef",
                "--llama",
                llama,
                "--clef",
                clef,
                "--gguf",
                str(model_path),
                "--name",
                model_name,
                "--host",
                self._config.llama_server_host,
                "--port",
                str(port),
                "--ctx",
                str(model_cfg.ctx_size or 8192),
            ]
            if model_cfg.n_gpu_layers is not None:
                cmd.extend(["--gpu-layers", str(model_cfg.n_gpu_layers)])
            elif model_cfg.fit is not None:
                cmd.extend(["--fit", model_cfg.fit])
                if model_cfg.fit == "on" and model_cfg.fit_target is not None:
                    cmd.extend(["--fit-target", model_cfg.fit_target])
        elif backend == BACKEND_TTS:
            cmd = self._build_tts_command(model_name, model_path, model_cfg, port)
        elif backend == BACKEND_ASR:
            cmd = self._build_asr_command(model_name, model_path, model_cfg, port)
        elif backend == BACKEND_MLX:
            mlx_cache_dir = self._prepare_prompt_cache_dir(model_name)
            cmd, use_process_group = self._build_mlx_command(
                model_name, model_path, model_cfg, port, mlx_cache_dir
            )
        else:
            binary = self._llama_binary(model_cfg)
            runtime_binary = binary
            slot_save_path = self._prepare_prompt_cache_dir(model_name)
            uses_swa = False
            if slot_save_path is not None:
                uses_swa = bool(await self._detect_sliding_window(model_path))
            tuning = await self._model_tuning(model_path, model_cfg, binary)
            cmd = [
                binary,
                *self._build_args(
                    model_path, model_cfg, port, slot_save_path, uses_swa, tuning=tuning
                ),
            ]
            await self._check_host_memory(model_name, model_path, model_cfg, cmd)

        logger.info("Starting %s backend: %s", backend, " ".join(cmd))
        try:
            with lease(self._config, runtime_binary) as fds:
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    # Nothing reads backend stdout; an unread pipe would block the
                    # backend once it fills. stderr is drained for diagnostics.
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=use_process_group,
                    pass_fds=fds,
                )
        except (OSError, ValueError) as e:
            raise BackendUnavailableError(
                f"Could not launch {cmd[0]!r}: {e}",
                diagnosis=StartupDiagnosis(
                    "the backend executable could not be launched",
                    "Check that it exists, is executable, and is built for this machine "
                    "('drove doctor'); the server log has the operating system's error.",
                ),
            ) from e

        inst = _ModelInstance(
            model_name,
            process,
            port,
            model_path,
            config_mtimes,
            backend,
            process_group=use_process_group,
        )
        inst.est_memory_bytes = _estimate_model_memory(
            model_path, model_cfg, self._config.models_dir
        )
        inst.start_stderr_reader()
        self._instances[model_name] = inst
        settled = self._starting[model_name] = asyncio.Event()

        try:
            failure: BaseException | None = None
            self._lock.release()
            try:
                await self._wait_for_health(inst)
                if slot_save_path is not None:
                    await self._restore_prompt_cache(inst, slot_save_path)
            except BaseException as e:
                failure = e
            if await self._reacquire_lock() and failure is None:
                failure = asyncio.CancelledError()

            tracked = self._instances.get(model_name) is inst
            if failure is not None:
                if not isinstance(failure, asyncio.CancelledError):
                    # stderr rides on the exception's notes; the proxy logs them
                    # once with the traceback and keeps them out of any response.
                    logger.error("Backend failed to start for model=%s: %s", model_name, failure)
                # No idle watcher exists yet. A failed or cancelled start must
                # not leave its model process running indefinitely.
                if tracked:
                    await self._stop_instance(model_name)
                raise failure
            if not tracked or not inst.is_running:
                # Stopped (shutdown, stop_model) while it was starting.
                if tracked:
                    await self._stop_instance(model_name)
                raise RuntimeError(f"Model {model_name!r} was stopped while starting")
            self._start_idle_watcher(model_name)
        finally:
            del self._starting[model_name]
            settled.set()
        logger.info("Backend ready (model=%s, backend=%s, port=%d)", model_name, backend, port)

    async def _check_host_memory(
        self, model_name: str, model_path: Path, model_cfg: ModelConfig, cmd: list[str]
    ) -> None:
        """Refuse to start *cmd* when its weights cannot fit in host RAM.

        Runs after eviction, so the memory of the models it stopped is available again.
        """
        # Only Linux reports what a new process can get, page cache included.
        if not self._config.memory_check or not self._hardware.is_linux:
            return
        # The command line has the last word, extra_args included.
        settings = raw_llama_tuning_overrides(cmd[1:])
        if not host_memory.holds_weights(settings):
            return
        if any(arg.partition("=")[0] == "--rpc" for arg in cmd):
            return  # other machines take part of the weights, and drove cannot tell how much
        most = _estimate_model_memory(model_path, model_cfg, self._config.models_dir)
        refusal = await asyncio.to_thread(self._host_shortage, model_path, settings, cmd[0], most)
        if refusal is not None:
            raise BackendStartupError(
                f"Not enough memory to start {model_name!r}: {refusal.reason}", diagnosis=refusal
            )

    def _host_shortage(
        self, model_path: Path, settings: dict[str, Any], binary: str, most: int
    ) -> StartupDiagnosis | None:
        """Why the weights cannot fit in host RAM, or None when they may (blocking)."""
        available = host_memory.available_bytes()
        if available is None or most + host_memory.MARGIN_BYTES <= available:
            return None
        # Projector and PLE files are left out: they may well be on the GPU or on disk.
        profile = inspect_gguf_model(model_path, models_dir=self._config.models_dir)
        if profile is None:
            return None
        room = available - host_memory.MARGIN_BYTES
        if host_memory.held_weight_bytes(profile, settings, self._hardware.gpu_vram_bytes) <= room:
            return None
        try:
            # drove's own probe knows CUDA and ROCm; this build may offload elsewhere.
            devices = sum(runtime_free_memory(binary))
        except OSError, ValueError, subprocess.SubprocessError:
            return None
        vram = max(self._hardware.gpu_vram_bytes, devices)
        held = host_memory.held_weight_bytes(profile, settings, vram)
        return host_memory.shortage(held, available) if held > room else None

    async def _stop_instance(self, model_name: str) -> None:
        task = self._idle_tasks.pop(model_name, None)
        # The idle watcher calls this from inside its own task: cancelling it
        # here would raise CancelledError at the next await and leave the
        # process running. It exits on its own right after this returns.
        if task is not None and task is not asyncio.current_task():
            task.cancel()

        inst = self._instances.pop(model_name, None)
        if inst is None:
            return
        # A model that never became ready has served nothing: saving its slots
        # now would overwrite (or, for empty slots, delete) the prompt cache
        # files its start was about to restore.
        save_cache = model_name not in self._starting
        # The stderr reader is left running: it ends on EOF, and until then it
        # drains any descendant still holding the pipe so it cannot block.
        try:
            await self._terminate(inst, save_cache=save_cache)
        except BaseException:
            # Interrupted (e.g. cancelled mid-grace-wait): the instance is no
            # longer tracked, so never leave its process running.
            _kill_now(inst)
            raise

    async def _terminate(self, inst: _ModelInstance, *, save_cache: bool = True) -> None:
        if inst.is_running and not _is_exiting(inst.process.pid):
            inst.stopping = True
        stop_timeout = _stop_timeout(inst)
        if inst.process_group:
            # uv supervises the Python worker. Signal its isolated process group,
            # including when the supervisor has already exited but a child remains.
            try:
                os.killpg(inst.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(inst.process.wait(), timeout=stop_timeout)
            except TimeoutError:
                logger.warning(
                    "%s worker did not stop in time, killing its process group", inst.backend
                )
            finally:
                # A supervisor can exit before its children, so reap stragglers
                # even when waiting for the supervisor succeeded.
                try:
                    os.killpg(inst.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            await _wait_reaped(inst)
            return

        if not inst.is_running:
            return
        if inst.dead:
            # Until it is reaped it still holds the memory its replacement needs. Polled,
            # because process.wait() also waits for any child that keeps a pipe open.
            deadline = time.monotonic() + DEAD_EXIT_TIMEOUT_SECONDS
            while inst.is_running and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            if inst.is_running:
                logger.warning("Dead backend was not reaped (model=%s)", inst.model_name)
            return

        if save_cache:
            await self._save_prompt_cache(inst)

        label = _backend_label(inst.backend)
        logger.info("Stopping %s (model=%s, pid=%d)", label, inst.model_name, inst.process.pid)
        try:
            inst.process.send_signal(signal.SIGTERM)
            try:
                await asyncio.wait_for(inst.process.wait(), timeout=stop_timeout)
            except TimeoutError:
                logger.warning("%s did not stop in time, sending SIGKILL", label)
                inst.process.kill()
                await _wait_reaped(inst)
        except ProcessLookupError:
            pass  # already gone

    async def _wait_for_health(self, inst: _ModelInstance) -> None:
        base = f"http://{self._config.llama_server_host}:{inst.port}"
        timeout = self._config.startup_timeout_seconds
        deadline = time.monotonic() + timeout
        async with httpx.AsyncClient() as client:
            while time.monotonic() < deadline:
                if not inst.is_running:
                    # Give the stderr reader a moment to finish draining
                    await asyncio.sleep(0.2)
                    stderr = inst.stderr_text
                    exited = BackendStartupError(
                        "Model server exited unexpectedly during startup",
                        diagnosis=(
                            OUT_OF_MEMORY
                            if inst.out_of_memory
                            else diagnose_startup_failure(stderr)
                        ),
                    )
                    if stderr:
                        exited.add_note(f"stderr: {stderr}")
                    raise exited
                try:
                    resp = await client.get(f"{base}/health", timeout=2.0)
                    if resp.status_code == 200:
                        if inst.backend == BACKEND_LLAMA:
                            inst.context_length = await _read_context_length(client, base)
                        return
                except httpx.TransportError:
                    pass
                await asyncio.sleep(HEALTH_CHECK_INTERVAL)
        stderr = inst.stderr_text
        timed_out = BackendStartupTimeout(
            f"Model server did not become healthy within {timeout}s",
            diagnosis=diagnose_startup_failure(stderr, timeout=timeout),
        )
        if stderr:
            timed_out.add_note(f"stderr (last lines):\n{_tail(stderr, 30)}")
        raise timed_out

    def _explicit_llama_settings(
        self, model_cfg: ModelConfig
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Return the user's (config.toml [llama_server], _global.toml, sidecar) settings."""
        return (
            self._config.llama_server.model_dump(exclude_none=True),
            load_global_model_config(self._config.models_dir).to_dict(),
            model_cfg.to_dict(),
        )

    async def _prewarm_model_tuning(self, model_name: str) -> None:
        """Compute and cache a GGUF model's tuning without holding the lock.

        Best effort: any problem (unknown model, broken sidecar) is left for the
        locked start path to report.
        """
        if not self._config.auto_tune:
            return
        try:
            model_path = self._resolve_model(model_name)
            model_cfg = self._effective_model_config(model_path)
            if detect_backend(model_path, model_cfg) != BACKEND_LLAMA:
                return
            await self._model_tuning(model_path, model_cfg)
        except Exception:  # the locked start path re-raises it with context
            logger.debug("Could not pre-compute tuning for %s", model_name, exc_info=True)

    async def _model_tuning(
        self, model_path: Path, model_cfg: ModelConfig, binary: str | None = None
    ) -> ModelTuningRecommendation | None:
        """Per-model MoE/PLE/fit recommendation, computed off the event loop.

        Inspecting the GGUF walks its whole metadata and tensor table, and the
        first probe of a llama-server binary runs ``--help``; both run in a
        worker thread and the result is cached per model shard, PLE file and binary
        revision. A result built from a failed ``--help`` probe is not cached,
        so the next start probes again.
        """
        if not self._config.auto_tune:
            return None
        llama_overrides, global_dict, model_dict = self._explicit_llama_settings(model_cfg)
        combined = {**llama_overrides, **global_dict, **model_dict}
        raw_ple = combined.get("ple") or []
        ple_paths = resolve_model_relative_paths(
            model_path, raw_ple, models_dir=self._config.models_dir
        )
        mmproj_path = resolve_active_mmproj_path(
            model_path,
            combined.get("mmproj"),
            model_dict.get("extra_args", global_dict.get("extra_args")),
            models_dir=self._config.models_dir,
        )
        selected = binary or self._runtime_binary(model_cfg)
        exe = shutil.which(selected) or selected
        try:
            shard_key = tuple(
                _tuning_shard_revision(p)
                for p in gguf_shard_paths(model_path, models_dir=self._config.models_dir)
            )
            # An upgraded binary may support new flags, so its mtime is part of the key.
            exe_mtime = os.stat(exe).st_mtime if os.path.exists(exe) else 0.0
            # A PLE or mmproj file that appears, disappears or changes alters the profile.
            ple_key = tuple(_tuning_optional_revision(p) for p in ple_paths)
            mmproj_key = _tuning_optional_revision(mmproj_path) if mmproj_path is not None else None
        except OSError:
            return None
        key: _TuningKey = (shard_key, ple_key, mmproj_key, exe, exe_mtime)
        if key in self._tuning_cache:
            return self._tuning_cache[key]
        handoff = self._tuning_handoff.pop(key, None)
        if handoff is not None:
            stored_at, handed = handoff
            if time.monotonic() - stored_at <= _TUNING_HANDOFF_TTL_SECONDS:
                return handed
        task = self._tuning_inflight.get(key)
        if task is None:
            task = asyncio.ensure_future(
                asyncio.to_thread(
                    self._compute_model_tuning, model_path, ple_paths, mmproj_path, selected
                )
            )
            self._tuning_inflight[key] = task
            task.add_done_callback(functools.partial(self._settle_model_tuning, key))
        # Shielded: a cancelled caller must not cancel the computation others share.
        rec, _ = await asyncio.shield(task)
        return rec

    def _settle_model_tuning(self, key: _TuningKey, task: asyncio.Future[_TuningResult]) -> None:
        """Record a finished tuning computation once, however many callers awaited it."""
        self._tuning_inflight.pop(key, None)
        if task.cancelled() or task.exception() is not None:
            return
        rec, cacheable = task.result()
        if cacheable:
            self._tuning_cache[key] = rec
        else:
            self._tuning_handoff[key] = (time.monotonic(), rec)

    def _compute_model_tuning(
        self,
        model_path: Path,
        ple_paths: list[Path],
        mmproj_path: Path | None,
        selected: str,
    ) -> _TuningResult:
        """Return (recommendation, whether it may be cached)."""
        profile = inspect_gguf_model(
            model_path,
            ple_paths=ple_paths,
            mmproj_path=mmproj_path,
            models_dir=self._config.models_dir,
        )
        if profile is None:
            return None, True
        caps = detect_llama_capabilities(selected)
        return recommend_model_settings(self._hardware, profile, caps), caps.probed

    def _build_args(
        self,
        model_path: Path,
        model_cfg: ModelConfig,
        port: int,
        slot_save_path: Path | None = None,
        uses_swa: bool = False,
        *,
        tuning: ModelTuningRecommendation | None = None,
    ) -> list[str]:
        """Build llama-server args; *tuning* comes from ``_model_tuning`` (off-loop)."""
        from drove.model_config import ModelConfig  # local import to avoid circular

        # Start with hardware auto-tuned defaults (Apple Silicon Metal + unified RAM,
        # Linux CUDA/ROCm/CPU), then per-model MoE/PLE/VRAM-fit recommendations,
        # then layer config.toml [llama_server] → _global.toml → per-model sidecar.
        llama_overrides, global_dict, model_dict = self._explicit_llama_settings(model_cfg)
        raw_overrides = raw_llama_tuning_overrides(
            model_dict.get("extra_args", global_dict.get("extra_args")) or ()
        )
        llama_fields = type(self._config.llama_server).model_fields
        hw_defaults, llama_overrides, dropped_v_cache, blocked_fit_ngl = resolve_llama_tuning_layer(
            auto_tune=self._config.auto_tune,
            hardware=self._hardware,
            tuning=tuning,
            llama_overrides=llama_overrides,
            llama_fields_set=set(self._config.llama_server.model_fields_set),
            llama_field_defaults={k: f.default for k, f in llama_fields.items()},
            global_dict=global_dict,
            model_dict=model_dict,
            raw_overrides=raw_overrides,
        )
        user_explicit = {**llama_overrides, **global_dict, **model_dict, **raw_overrides}
        if blocked_fit_ngl:
            logger.warning(
                "%s exceeds GPU memory; enabling --fit, but n_gpu_layers = %s is set "
                "explicitly, so llama-server will not size GPU layers. Remove "
                "n_gpu_layers from config.toml [llama_server], _global.toml or the "
                "model sidecar to let --fit choose.",
                model_path.name,
                user_explicit["n_gpu_layers"],
            )
        if dropped_v_cache:
            logger.info(
                "%s: not quantizing the V cache because flash_attn is off",
                model_path.name,
            )

        base_cfg = ModelConfig(**{**hw_defaults, **llama_overrides})
        # Layer on global model config from _global.toml in models dir
        merged = base_cfg.layered(global_dict)
        # Model-specific overrides take precedence
        merged = merged.layered(model_dict)

        return llama_server_args(
            model_path,
            merged,
            models_dir=self._config.models_dir,
            hardware=self._hardware,
            host=self._config.llama_server_host,
            port=port,
            auto_tune=self._config.auto_tune,
            prompt_cache=slot_save_path is not None,
            uses_swa=uses_swa,
            slot_save_path=slot_save_path,
        )

    def _effective_model_config(self, model_path: Path) -> ModelConfig:
        return load_global_model_config(self._config.models_dir).layered(
            load_model_config(model_path).to_dict()
        )

    def _runtime_binary(self, model_cfg: ModelConfig, *, clef: bool = False) -> str:
        try:
            return resolve_binary(self._config, model_cfg.runtime, clef=clef)
        except (ValueError, OSError) as exc:
            hint = (
                "Install a Clef-compatible build with 'drove runtime install clef'."
                if clef
                else "Run 'drove runtime doctor' and check the selected profile."
            )
            raise BackendUnavailableError(
                str(exc), diagnosis=StartupDiagnosis("the selected runtime is unavailable", hint)
            ) from exc

    def _llama_binary(self, model_cfg: ModelConfig) -> str:
        binary = self._runtime_binary(model_cfg)
        if not shutil.which(binary):
            raise BackendUnavailableError(
                f"llama-server binary '{binary}' not found on PATH. "
                "Install llama.cpp or set 'llama_server_bin' in config.",
                diagnosis=StartupDiagnosis(
                    "llama-server was not found on the server's PATH",
                    "Install llama.cpp, or point 'llama_server_bin' at it "
                    "('drove config llama_server_bin /path/to/llama-server').",
                ),
            )
        return binary

    def _clef_binaries(self, model_cfg: ModelConfig) -> tuple[str, str]:
        llama = self._runtime_binary(model_cfg, clef=True)
        head = clef_head(self._config.runtimes_dir)
        clef = str(head) if head.is_file() else "clef2"
        for binary, hint in (
            (llama, "Set DROVE_CLEF_LLAMA_SERVER_BIN to the patched llama-server."),
            (clef, "Run drove runtime install clef --with-head or install clef2 on PATH."),
        ):
            if binary != str(head) and not shutil.which(binary):
                message = f"Clef executable '{binary}' not found"
                raise BackendUnavailableError(
                    f"{message}. {hint}", diagnosis=StartupDiagnosis(message, hint)
                )
        return llama, clef

    def _build_tts_command(
        self, model_name: str, model_path: Path, model_cfg: ModelConfig, port: int
    ) -> list[str]:
        """Run bundled Cathy engines in their compatible Python environment."""
        model_cfg = load_global_model_config(self._config.models_dir).layered(model_cfg.to_dict())
        uv = shutil.which("uv")
        if uv is None:
            raise BackendUnavailableError(
                "Text-to-speech requires uv on PATH to manage Python 3.12 engines.",
                diagnosis=StartupDiagnosis(
                    "text-to-speech needs uv, which is not on the server's PATH",
                    "Install uv (https://docs.astral.sh/uv/) and restart the drove server.",
                ),
            )
        runtime = Path(__file__).parent / "workers" / "tts_runtime"
        engine = model_cfg.tts_engine or "kokoro"
        # Cache environments outside the installed package; Drove's Python 3.14
        # requirements must not leak into Cathy's Python 3.12 engine environments.
        cmd = [
            uv,
            "run",
            "--no-project",
            "--python",
            "3.12",
            "--with-requirements",
            str(runtime / f"{engine}.txt"),
            "python",
            str(runtime / "worker.py"),
            "--engine",
            engine,
            "--model-name",
            model_name,
            "--host",
            self._config.llama_server_host,
            "--port",
            str(port),
            "--device",
            model_cfg.tts_device or "auto",
            "--voice",
            model_cfg.tts_voice or "female",
        ]
        if model_cfg.tts_model_dir:
            directory = Path(model_cfg.tts_model_dir).expanduser()
            if not directory.is_absolute():
                directory = model_path.parent / directory
            cmd.extend(["--model-dir", str(directory.resolve())])
        if model_cfg.tts_language:
            cmd.extend(["--language", model_cfg.tts_language])
        if model_cfg.tts_max_chunk_chars:
            cmd.extend(["--max-chunk-chars", str(model_cfg.tts_max_chunk_chars)])
        if engine == "kitten":
            if model_cfg.tts_normalize:
                cmd.append("--normalize")
            if model_cfg.tts_preset:
                cmd.extend(["--preset", model_cfg.tts_preset])
        return cmd

    def _build_asr_command(
        self, model_name: str, model_path: Path, model_cfg: ModelConfig, port: int
    ) -> list[str]:
        """Build the command for the built-in ASR worker subprocess."""
        if not _onnx_asr_available():
            raise BackendStartupError(
                f"Model '{model_name}' is a speech-to-text model, but the 'onnx-asr' "
                "package is not installed. Install drove with the asr extra: "
                "pip install 'drove[asr]'",
                diagnosis=StartupDiagnosis(
                    "the speech-to-text extra (onnx-asr) is not installed",
                    "Rerun 'make install' (its default extras include asr).",
                ),
            )

        model_type = model_cfg.asr_model or self._infer_asr_model_type(model_name, model_path)
        cmd = [
            sys.executable,
            "-m",
            "drove.workers.asr",
            "--model-dir",
            str(model_path.parent),
            "--model-type",
            model_type,
            "--host",
            self._config.llama_server_host,
            "--port",
            str(port),
        ]
        if model_cfg.asr_quantization:
            cmd.extend(["--quantization", model_cfg.asr_quantization])
        device = model_cfg.asr_device
        if device is None and self._config.auto_tune:
            if self._hardware.is_apple_silicon:
                device = "coreml"
            elif self._hardware.gpu_backend == "cuda":
                device = "cuda"
        if device:
            cmd.extend(["--device", device])
        return cmd

    def _build_mlx_command(
        self,
        model_name: str,
        model_path: Path,
        model_cfg: ModelConfig,
        port: int,
        prompt_cache_dir: Path | None = None,
    ) -> tuple[list[str], bool]:
        """Build the command for the Apple Silicon MLX worker subprocess.

        Returns ``(cmd, uses_process_group)``. Uses the active interpreter when
        ``mlx_lm`` is installed there; on Apple Silicon falls back to a cached
        ``uv run`` Python 3.12 environment so users need no manual venv setup.
        """
        merged = load_global_model_config(self._config.models_dir).layered(model_cfg.to_dict())
        model_dir = _mlx_model_dir(model_path)
        worker_args = [
            "--model-dir",
            str(model_dir),
            "--model-name",
            model_name,
            "--host",
            self._config.llama_server_host,
            "--port",
            str(port),
        ]
        if merged.ctx_size is not None and merged.ctx_size > 0:
            worker_args.extend(["--ctx-size", str(merged.ctx_size)])
        if merged.temp is not None:
            worker_args.extend(["--temp", str(merged.temp)])
        if merged.top_p is not None:
            worker_args.extend(["--top-p", str(merged.top_p)])
        if merged.top_k is not None:
            worker_args.extend(["--top-k", str(merged.top_k)])
        kv_bits = merged.mlx_kv_bits
        if kv_bits is None and self._config.auto_tune:
            # Primary weights only, matching `drove tune` and `drove models config`.
            mlx_rec = recommend_mlx_settings(
                self._hardware, _estimate_primary_memory(model_path, merged)
            )
            kv_bits = mlx_rec.settings.get("mlx_kv_bits")
        if kv_bits is not None:
            worker_args.extend(["--kv-bits", str(kv_bits)])
        if merged.model_draft:
            draft_primary = resolve_draft_model(
                self._config.models_dir, model_path, merged.model_draft
            )
            worker_args.extend(["--draft-model-dir", str(_mlx_model_dir(draft_primary))])
            if merged.draft_max is not None:
                worker_args.extend(["--num-draft-tokens", str(merged.draft_max)])
        if prompt_cache_dir is not None and merged.cache_prompt is not False:
            worker_args.extend(
                ["--prompt-cache-file", str(prompt_cache_dir / "mlx-cache.safetensors")]
            )

        if _mlx_lm_available():
            return [sys.executable, "-m", "drove.workers.mlx_worker", *worker_args], False

        if self._hardware.is_apple_silicon:
            uv = shutil.which("uv")
            if uv is not None:
                # Run as a script: its directory becomes sys.path[0], so the file
                # must not be named ``mlx.py`` or it would shadow the ``mlx`` package.
                worker_script = Path(__file__).parent / "workers" / "mlx_worker.py"
                return (
                    [
                        uv,
                        "run",
                        "--no-project",
                        "--python",
                        "3.12",
                        "--with",
                        "mlx-lm>=0.22.0",
                        "--with",
                        "fastapi>=0.135.2",
                        "--with",
                        "uvicorn>=0.42.0",
                        "python",
                        str(worker_script),
                        *worker_args,
                    ],
                    True,
                )

        raise BackendUnavailableError(
            f"Model '{model_name}' uses the MLX backend, which requires Apple Silicon "
            "(macOS arm64) and 'mlx-lm' (or 'uv' on PATH to provision it automatically).",
            diagnosis=StartupDiagnosis(
                "MLX models need Apple Silicon and mlx-lm (or uv on PATH to provide it)",
                "On Apple Silicon, rerun 'make install' (its default extras include mlx); "
                "elsewhere, download a GGUF build of this model instead.",
            ),
        )

    def _infer_asr_model_type(self, model_name: str, model_path: Path) -> str:
        """Infer the onnx-asr model type from download metadata or the model name."""
        download = load_download_info(model_path)
        candidates = [model_name]
        if download is not None:
            candidates.insert(0, download.repo_id)
        for ref in candidates:
            inferred = infer_asr_model_type(ref)
            if inferred:
                return inferred
        raise BackendStartupError(
            f"Cannot determine the ASR model type for '{model_name}'. "
            f"Set it explicitly with: drove models config '{model_name}' asr_model <type> "
            "(e.g. nemo-parakeet-tdt-0.6b-v3)",
            diagnosis=StartupDiagnosis(
                "drove cannot tell which speech-to-text model type this is",
                f"Set it with 'drove models config {MODEL} asr_model <type>' "
                "(for example nemo-parakeet-tdt-0.6b-v3).",
            ),
        )

    # ── Prompt cache persistence ──────────────────────────────────────────────
    #
    # llama-server keeps a prompt (KV) cache in RAM, which dies with the
    # process — and drove stops that process on every idle timeout. With
    # ``prompt_cache`` enabled, each slot's KV cache is written to disk before
    # the process is stopped and restored right after the next one is healthy,
    # so a woken model does not re-process a prompt it already saw. Cache files
    # older than ``prompt_cache_ttl_seconds`` are discarded, and then the oldest ones
    # until the rest fit ``prompt_cache_max_size``. They hold conversation text, so
    # only their owner can read them.
    #
    # None of this is load-bearing: every failure path degrades to "no cache".

    def _prompt_cache_dir_for(self, model_name: str) -> Path:
        """Return the directory holding a model's saved slot caches."""
        return self._config.prompt_cache_dir / _prompt_cache_slug(model_name)

    def _prepare_prompt_cache_dir(self, model_name: str) -> Path | None:
        """Create the model's slot-cache directory and discard what is past the limits.

        Returns None when the prompt cache is disabled or the directory cannot
        be created, in which case ``--slot-save-path`` is not passed at all.
        """
        if not self._config.prompt_cache:
            return None
        cache_dir = self._prompt_cache_dir_for(model_name)
        try:
            # The modes apply only to directories created here.
            cache_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            cache_dir.mkdir(mode=0o700, exist_ok=True)
        except OSError as e:
            logger.warning("Prompt cache disabled for model=%s: %s", model_name, e)
            return None
        _make_private(cache_dir, 0o700)  # one made by an earlier version is not
        self.prune_prompt_cache(keep=cache_dir)
        return cache_dir

    def _prune_expired(self, cache_dir: Path) -> None:
        """Delete abandoned MLX temp files, then caches older than the TTL (0 = never).

        A temp file older than the MLX stop timeout belongs to a save that was
        killed (a live save finishes or is killed within that time), so it is
        deleted whatever the TTL; these can be many GB each.
        """
        now = time.time()
        self._unlink_older_than(
            cache_dir.glob(_MLX_CACHE_TMP_GLOB), now - MLX_STOP_TIMEOUT_SECONDS, "abandoned"
        )
        ttl = self._config.prompt_cache_ttl_seconds
        if ttl <= 0:
            return
        self._unlink_older_than(self._cache_files(cache_dir), now - ttl, "expired")

    @staticmethod
    def _cache_files(cache_dir: Path) -> list[Path]:
        return [*cache_dir.glob(_PROMPT_CACHE_GLOB), *cache_dir.glob(_MLX_CACHE_GLOB)]

    @staticmethod
    def _unlink_older_than(paths: Iterable[Path], cutoff: float, reason: str) -> None:
        for path in paths:
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    logger.info("Discarded %s prompt cache %s", reason, path)
            except OSError:
                continue

    def prune_prompt_cache(self, *, keep: Path | None = None) -> None:
        """Drop caches of every model that are past the age or the total size limit.

        The size limit spares *keep*, the directory of a model whose files were just
        written or are about to be restored, and models about to start. Models being
        started are left alone, so this is safe to call at any time.
        """
        if not self._config.prompt_cache:
            return
        root = self._config.prompt_cache_dir
        if root == DEFAULT_PROMPT_CACHE_DIR:
            # Any other directory is the user's, and may be shared on purpose.
            _make_private(root, 0o700)
        restoring = {self._prompt_cache_dir_for(name) for name in self._starting}
        spared = {keep, *restoring, *map(self._prompt_cache_dir_for, self._incoming)}
        try:
            # Only names made by _prompt_cache_slug: the directory may hold other data.
            cache_dirs = [
                path
                for path in root.iterdir()
                if _PROMPT_CACHE_SLUG_RE.search(path.name) and path.is_dir()
            ]
        except OSError:
            return
        files: list[tuple[float, int, Path]] = []
        for cache_dir in cache_dirs:
            if cache_dir not in restoring:
                self._prune_expired(cache_dir)
            cache_files = self._cache_files(cache_dir)
            if cache_files:
                # Without any, it may be a folder of the user's, such as "photos-20240101".
                _make_private(cache_dir, 0o700)
            for path in cache_files:
                _make_private(path, 0o600)
                try:
                    info = path.stat()
                except OSError:
                    continue
                files.append((info.st_mtime, info.st_size, path))

        limit = self._config.prompt_cache_max_bytes
        total = sum(size for _, size, _ in files)
        for _, size, path in sorted(files):
            if limit <= 0 or total <= limit:
                return
            if path.parent in spared:
                continue
            try:
                path.unlink()
            except OSError:
                continue
            total -= size
            logger.info("Discarded prompt cache %s to stay below prompt_cache_max_size", path)

    async def _detect_sliding_window(self, model_path: Path) -> bool | None:
        """Whether this GGUF uses sliding-window attention (None = could not tell).

        Reading the header walks the metadata block — cheap for a model that
        declares a window early, but a model without one is only proven negative
        after the tokenizer vocabulary, so this runs off the event loop and the
        answer is cached per file revision.
        """
        try:
            key = (str(model_path), model_path.stat().st_mtime)
        except OSError:
            return None
        if key not in self._swa_cache:
            self._swa_cache[key] = await asyncio.to_thread(
                uses_sliding_window_attention, model_path
            )
            if self._swa_cache[key] is None:
                logger.info(
                    "Could not read GGUF metadata for %s; not enabling --swa-full, "
                    "which may leave the prompt cache unusable if this model uses SWA",
                    model_path.name,
                )
        return self._swa_cache[key]

    async def _save_prompt_cache(self, inst: _ModelInstance) -> None:
        """Write each idle slot's KV cache to disk before the process is stopped."""
        if not self._config.prompt_cache or inst.backend != BACKEND_LLAMA:
            return
        base = f"http://{self._config.llama_server_host}:{inst.port}"
        try:
            async with httpx.AsyncClient(
                timeout=self._config.prompt_cache_timeout_seconds
            ) as client:
                resp = await client.get(f"{base}/slots")
                resp.raise_for_status()
                slots = resp.json()
                if not isinstance(slots, list):
                    return
                for slot in slots:
                    if isinstance(slot, dict):
                        await self._save_slot(client, base, inst.model_name, slot)
        except (httpx.HTTPError, OSError, ValueError) as e:
            logger.warning("Could not save prompt cache for model=%s: %s", inst.model_name, e)
        # llama-server creates the files with its own mode, and they add to the total.
        self.prune_prompt_cache(keep=self._prompt_cache_dir_for(inst.model_name))

    async def _save_slot(
        self,
        client: httpx.AsyncClient,
        base: str,
        model_name: str,
        slot: dict[str, object],
    ) -> None:
        """Save one slot's KV cache, dropping the file when the slot was empty."""
        slot_id = slot.get("id")
        if not isinstance(slot_id, int) or slot.get("is_processing"):
            return
        filename = f"slot-{slot_id}.bin"
        resp = await client.post(
            f"{base}/slots/{slot_id}",
            params={"action": "save"},
            json={"filename": filename},
        )
        if resp.status_code != 200:
            logger.warning(
                "Prompt cache save failed for model=%s slot=%d: HTTP %d",
                model_name,
                slot_id,
                resp.status_code,
            )
            return
        body = resp.json()
        n_saved = body.get("n_saved", 0) if isinstance(body, dict) else 0
        if not n_saved:
            # Empty slot: drop the file so the next start skips a pointless restore.
            (self._prompt_cache_dir_for(model_name) / filename).unlink(missing_ok=True)
            return
        logger.info(
            "Saved prompt cache for model=%s (slot=%d, %s tokens)", model_name, slot_id, n_saved
        )

    async def _restore_prompt_cache(self, inst: _ModelInstance, cache_dir: Path) -> None:
        """Load previously saved slot caches into a freshly started server."""
        files = sorted(cache_dir.glob(_PROMPT_CACHE_GLOB))
        if not files:
            return
        base = f"http://{self._config.llama_server_host}:{inst.port}"
        try:
            async with httpx.AsyncClient(
                timeout=self._config.prompt_cache_timeout_seconds
            ) as client:
                for path in files:
                    match = _PROMPT_CACHE_FILE_RE.match(path.name)
                    if match is None:
                        continue
                    await self._restore_slot(client, base, inst.model_name, path, int(match[1]))
        except (httpx.HTTPError, OSError, ValueError) as e:
            logger.warning("Could not restore prompt cache for model=%s: %s", inst.model_name, e)

    async def _restore_slot(
        self,
        client: httpx.AsyncClient,
        base: str,
        model_name: str,
        path: Path,
        slot_id: int,
    ) -> None:
        """Restore one slot cache, deleting the file when the server rejects it.

        A rejection means the file no longer matches the server (context size,
        KV cache type or slot count changed), so it is dead weight from here on.
        """
        resp = await client.post(
            f"{base}/slots/{slot_id}",
            params={"action": "restore"},
            json={"filename": path.name},
        )
        if resp.status_code != 200:
            logger.info(
                "Discarding unusable prompt cache %s (HTTP %d)", path.name, resp.status_code
            )
            path.unlink(missing_ok=True)
            return
        body = resp.json()
        n_restored = body.get("n_restored", 0) if isinstance(body, dict) else 0
        logger.info(
            "Restored prompt cache for model=%s (slot=%d, %s tokens)",
            model_name,
            slot_id,
            n_restored,
        )

    def _resolve_model(self, model_name: str) -> Path:
        return ModelStore(self._config.models_dir).resolve(model_name)

    def _start_idle_watcher(self, model_name: str) -> None:
        self._idle_tasks[model_name] = asyncio.create_task(self._idle_watcher(model_name))

    def _idle_stop_reason(self, inst: _ModelInstance) -> str | None:
        """Why the idle watcher should stop *inst* now, or None to keep it.

        Never stops a model with requests in flight. A config change seen while
        idle flags the instance for restart.
        """
        if inst.active_requests > 0:
            return None
        if self._get_config_mtimes(inst.model_path) != inst.config_mtimes:
            inst.needs_restart = True
        if inst.needs_restart:
            return "config"
        if (
            self._config.idle_timeout_seconds > 0
            and inst.idle_seconds >= self._config.idle_timeout_seconds
        ):
            return "idle"
        return None

    async def _idle_watcher(self, model_name: str) -> None:
        inst = self._instances.get(model_name)
        while True:
            await asyncio.sleep(IDLE_CHECK_INTERVAL_SECONDS)
            if inst is None or self._instances.get(model_name) is not inst or not inst.is_running:
                return
            if self._idle_stop_reason(inst) is None:
                continue
            async with self._lock:
                # A request may have claimed the model while we waited for the
                # lock (the fast path and request_started claim without it), or
                # the instance may have been stopped or replaced: decide again.
                if self._instances.get(model_name) is not inst or not inst.is_running:
                    return
                reason = self._idle_stop_reason(inst)
                if reason is None:
                    continue
                if reason == "config":
                    logger.info(
                        "Stopping model=%s to apply config changes (will restart on next request)",
                        model_name,
                    )
                else:
                    logger.info(
                        "Idle timeout reached for model=%s (%.0fs), stopping",
                        model_name,
                        inst.idle_seconds,
                    )
                await self._stop_instance(model_name)
            return


def _onnx_asr_available() -> bool:
    return importlib.util.find_spec("onnx_asr") is not None


def _mlx_lm_available() -> bool:
    return importlib.util.find_spec("mlx_lm") is not None


def _find_free_port() -> int:
    """Bind to port 0 to let the OS assign an available port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port: int = s.getsockname()[1]
        return port


def _stop_timeout(inst: _ModelInstance) -> float:
    """Grace period between SIGTERM and SIGKILL for a backend."""
    return MLX_STOP_TIMEOUT_SECONDS if inst.backend == BACKEND_MLX else STOP_TIMEOUT_SECONDS


def _backend_label(backend: str) -> str:
    """Human-readable process name for log messages."""
    return "llama-server" if backend == BACKEND_LLAMA else f"{backend} worker"


def _kill_now(inst: _ModelInstance) -> None:
    try:
        if inst.process_group:
            os.killpg(inst.process.pid, signal.SIGKILL)
        else:
            inst.process.kill()
    except ProcessLookupError:
        pass


async def _wait_reaped(inst: _ModelInstance) -> None:
    """Wait for a killed backend, giving up after STOP_TIMEOUT_SECONDS.

    asyncio only reports the exit once every pipe closes, which a surviving
    descendant can prevent forever; the caller holds the manager lock.
    """
    try:
        await asyncio.wait_for(inst.process.wait(), timeout=STOP_TIMEOUT_SECONDS)
    except TimeoutError:
        logger.warning(
            "Backend did not exit after SIGKILL (model=%s, pid=%d); giving up waiting",
            inst.model_name,
            inst.process.pid,
        )


def _tail(text: str, n: int) -> str:
    """Return the last *n* lines of *text*."""
    lines = text.splitlines()
    return "\n".join(lines[-n:])
