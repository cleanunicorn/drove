"""Host hardware inspection and Apple Silicon unified-memory tuning heuristics."""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

import psutil

_GIB = 1024**3
_MIB = 1024**2


def _sysctl_str(key: str) -> str | None:
    """Read a macOS sysctl string key, returning None when absent or unavailable."""
    sysctl = shutil.which("sysctl") or "/usr/sbin/sysctl"
    try:
        proc = subprocess.run(
            [sysctl, "-n", key],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return None
    if proc.returncode != 0:
        return None
    value = proc.stdout.strip()
    return value or None


def _sysctl_int(key: str) -> int | None:
    raw = _sysctl_str(key)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


@dataclass(frozen=True)
class HardwareProfile:
    """Detected host capabilities used for zero-config Apple Silicon tuning."""

    os_name: str
    arch: str
    total_memory_bytes: int
    chip_brand: str | None = None
    perf_cores: int | None = None
    eff_cores: int | None = None
    wired_limit_mb: int | None = None

    @property
    def is_macos(self) -> bool:
        return self.os_name == "Darwin"

    @property
    def is_apple_silicon(self) -> bool:
        return self.os_name == "Darwin" and self.arch.lower() in {"arm64", "aarch64"}

    @property
    def default_metal_wired_bytes(self) -> int:
        """Default macOS Metal wired-memory ceiling (~75% on >=36 GiB Macs, else 2/3)."""
        if not self.is_apple_silicon or self.total_memory_bytes <= 0:
            return 0
        if self.total_memory_bytes >= 36 * _GIB:
            return (self.total_memory_bytes * 3) // 4
        return (self.total_memory_bytes * 2) // 3

    @property
    def effective_gpu_budget_bytes(self) -> int:
        """Usable Metal unified memory in bytes, respecting iogpu.wired_limit_mb if set."""
        if not self.is_apple_silicon:
            return 0
        if self.wired_limit_mb is not None and self.wired_limit_mb > 0:
            return min(self.wired_limit_mb * _MIB, self.total_memory_bytes)
        return self.default_metal_wired_bytes

    @property
    def recommended_wired_limit_mb(self) -> int | None:
        """Suggested iogpu.wired_limit_mb on high-RAM Apple Silicon (~90%, >=12 GiB OS reserve).

        Returns None when not on >=64 GiB Apple Silicon or when the current wired
        limit already unlocks at least ~88% of unified memory.
        """
        if not self.is_apple_silicon or self.total_memory_bytes < 64 * _GIB:
            return None
        target_bytes = min(
            int(self.total_memory_bytes * 0.90),
            self.total_memory_bytes - 12 * _GIB,
        )
        if self.effective_gpu_budget_bytes >= int(self.total_memory_bytes * 0.88):
            return None
        return target_bytes // _MIB

    @property
    def recommended_model_budget_bytes(self) -> int:
        """Model weight budget leaving ~10% Metal headroom for KV caches and buffers."""
        if not self.is_apple_silicon or self.effective_gpu_budget_bytes < 16 * _GIB:
            return 0
        gib = max(8, int(self.effective_gpu_budget_bytes * 0.90) // _GIB)
        return gib * _GIB

    @property
    def recommended_max_memory(self) -> str:
        budget = self.recommended_model_budget_bytes
        if budget <= 0:
            return "0"
        return f"{budget // _GIB}GiB"

    @property
    def recommended_cache_ram_mb(self) -> int | None:
        """Suggested llama-server --cache-ram (MiB) so parked long-context chats stay warm."""
        if not self.is_apple_silicon:
            return None
        if self.total_memory_bytes >= 96 * _GIB:
            return 32768
        if self.total_memory_bytes >= 48 * _GIB:
            return 16384
        if self.total_memory_bytes >= 24 * _GIB:
            return 8192
        return None

    def recommended_llama_defaults(self) -> dict[str, Any]:
        """Return tuned llama-server settings for this host, or {} when none apply."""
        if not self.is_apple_silicon:
            return {}
        defaults: dict[str, Any] = {
            "n_gpu_layers": -1,
            "flash_attn": "on",
            "cache_reuse": 256,
            "batch_size": 2048,
            "ubatch_size": 512,
            "no_warmup": True,
        }
        if self.perf_cores is not None and self.perf_cores > 0:
            # Pin CPU worker threads to performance cores so macOS never schedules
            # synchronous compute barriers onto efficiency cores.
            defaults["threads"] = self.perf_cores
        cache_ram = self.recommended_cache_ram_mb
        if cache_ram is not None:
            defaults["cache_ram"] = cache_ram
        return defaults

    def recommended_config_overrides(self) -> dict[str, Any]:
        """Return top-level + nested config overrides for drove init / drove tune."""
        if not self.is_apple_silicon:
            return {}
        overrides: dict[str, Any] = {
            "llama_server": self.recommended_llama_defaults(),
        }
        if self.recommended_model_budget_bytes > 0:
            # Allow multiple models (chat + draft + ASR + TTS) to stay warm in unified
            # memory simultaneously, bounded by the Metal wired-memory budget.
            overrides["max_loaded_models"] = 0
            overrides["max_memory"] = self.recommended_max_memory
        return overrides


def detect_hardware() -> HardwareProfile:
    """Inspect the current machine without raising on restricted environments."""
    os_name = platform.system()
    arch = platform.machine()
    try:
        total_mem = int(psutil.virtual_memory().total)
    except OSError, AttributeError, RuntimeError, NotImplementedError:
        total_mem = 0

    if os_name != "Darwin":
        return HardwareProfile(os_name=os_name, arch=arch, total_memory_bytes=total_mem)

    sysctl_mem = _sysctl_int("hw.memsize")
    if sysctl_mem is not None and sysctl_mem > 0:
        total_mem = sysctl_mem

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        total_memory_bytes=total_mem,
        chip_brand=_sysctl_str("machdep.cpu.brand_string"),
        perf_cores=_sysctl_int("hw.perflevel0.physicalcpu"),
        eff_cores=_sysctl_int("hw.perflevel1.physicalcpu"),
        wired_limit_mb=_sysctl_int("iogpu.wired_limit_mb"),
    )
