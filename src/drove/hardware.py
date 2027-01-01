"""Host hardware inspection and Apple Silicon / Linux auto-tuning heuristics."""

from __future__ import annotations

import math
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import psutil

if TYPE_CHECKING:
    from drove.config import Config
    from drove.gguf import GGUFModelProfile

_GIB = 1024**3
_MIB = 1024**2
_DRM_CARD_RE = re.compile(r"^card\d+$")
# One device line of `llama-server --list-devices`, e.g.
# "  CUDA0: NVIDIA GeForce RTX 3080 (9874 MiB, 928 MiB free)".
_LIST_DEVICE_RE = re.compile(
    r"^\s*(?P<kind>CUDA|ROCm|HIP)\d+:\s*(?P<name>.+?)\s*"
    r"\((?P<total>\d+) MiB,\s*\d+ MiB free\)\s*$",
    re.MULTILINE,
)
_NVML_MISMATCH = "NVIDIA driver/library version mismatch (nvidia-smi failed)"

GpuBackend = Literal["metal", "cuda", "rocm"]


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


def parse_cpulist(spec: str) -> list[int]:
    """Parse a Linux sysfs CPU list such as ``'0-3,8,10-11'`` into sorted CPU IDs."""
    cpus: set[int] = set()
    for part in spec.strip().split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, _, hi_s = token.partition("-")
            lo, hi = int(lo_s), int(hi_s)
            if hi >= lo >= 0:
                cpus.update(range(lo, hi + 1))
        else:
            val = int(token)
            if val >= 0:
                cpus.add(val)
    return sorted(cpus)


def _physical_core_key(topo: Path) -> tuple[int, ...] | None:
    """Identify the physical core a logical CPU belongs to (None = unknown).

    The SMT sibling list names the core directly. ``core_id`` alone is not
    unique: arm64 restarts it in every cluster (an RK3588 reports core_id 0-3
    for both its A55 and A76 clusters, all in package 0), so the fallback key
    includes ``cluster_id`` when the kernel exposes it.
    """
    for name in ("core_cpus_list", "thread_siblings_list"):
        try:
            siblings = parse_cpulist((topo / name).read_text())
        except OSError, ValueError:
            continue
        if siblings:
            return tuple(siblings)
    try:
        core = int((topo / "core_id").read_text())
        package = int((topo / "physical_package_id").read_text())
    except OSError, ValueError:
        return None
    try:
        cluster = int((topo / "cluster_id").read_text())
    except OSError, ValueError:
        cluster = -1
    if min(core, package) < 0:
        return None
    return (-1, package, cluster, core)  # The -1 keeps it apart from sibling lists.


def _physical_core_cpus(cpus: list[int], sysfs_root: Path) -> tuple[int, ...]:
    """Select one logical CPU per physical core when topology is available."""
    cores: dict[tuple[int, ...], int] = {}
    for cpu in cpus:
        topo = sysfs_root / "devices" / "system" / "cpu" / f"cpu{cpu}" / "topology"
        key = _physical_core_key(topo)
        if key is None:
            return ()
        cores.setdefault(key, cpu)
    return tuple(cores.values())


def _detect_linux_cpu(
    sysfs_root: Path = Path("/sys"),
    proc_cpuinfo: Path = Path("/proc/cpuinfo"),
) -> tuple[str | None, int | None, int | None, int | None, tuple[int, ...]]:
    """Return CPU counts and the logical CPU IDs selected for inference."""
    try:
        allowed = set(os.sched_getaffinity(0))
    except AttributeError, OSError:
        allowed = set()
    brand: str | None = None
    try:
        if proc_cpuinfo.is_file():
            for line in proc_cpuinfo.read_text(errors="replace").splitlines():
                key, sep, val = line.partition(":")
                if sep and key.strip() in {"model name", "Model", "Hardware", "Processor"}:
                    candidate = val.strip()
                    if candidate:
                        brand = candidate
                        break
    except OSError:
        pass

    try:
        logical = psutil.cpu_count(logical=True)
    except Exception:
        logical = None

    # Intel hybrid topology exposes separate CPU lists for P-cores and E-cores.
    p_list_file = sysfs_root / "devices" / "cpu_core" / "cpus"
    e_list_file = sysfs_root / "devices" / "cpu_atom" / "cpus"
    perf_cpus: list[int] = []
    eff: int | None = None
    try:
        if p_list_file.is_file():
            perf_cpus = parse_cpulist(p_list_file.read_text())
        if e_list_file.is_file():
            e_cpus = parse_cpulist(e_list_file.read_text())
            if e_cpus:
                eff = len(_physical_core_cpus(e_cpus, sysfs_root) or e_cpus)
    except OSError, ValueError:
        pass

    if allowed:
        perf_cpus = [cpu for cpu in perf_cpus if cpu in allowed]
    if perf_cpus:
        preferred = _physical_core_cpus(perf_cpus, sysfs_root)
        return brand, len(preferred or perf_cpus), eff, logical, preferred if allowed else ()

    preferred = _physical_core_cpus(sorted(allowed), sysfs_root)
    if preferred:
        return brand, len(preferred), eff, logical, preferred

    try:
        physical = psutil.cpu_count(logical=False)
    except Exception:
        physical = None
    return brand, physical, eff, logical, ()


def nvidia_free_vram_mib() -> int | None:
    """Return free VRAM on a single-GPU NVIDIA host, or None when unknown."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return None
    lines = proc.stdout.split()
    if proc.returncode != 0 or len(lines) != 1 or not lines[0].isdigit():
        return None
    return int(lines[0])


def _detect_nvidia_gpus() -> tuple[str | None, int, int, str | None]:
    """Query ``nvidia-smi`` for CUDA GPUs, returning (name, vram_bytes, count, warning)."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None, 0, 0, None
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return None, 0, 0, None

    if proc.returncode != 0:
        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        if "Driver/library version mismatch" in combined:
            return None, 0, 0, _NVML_MISMATCH
        if "Failed to initialize NVML" in combined or "NVIDIA-SMI has failed" in combined:
            first_line = combined.splitlines()[0].strip() if combined else "NVML error"
            return None, 0, 0, f"nvidia-smi failed ({first_line})"
        return None, 0, 0, None

    names: list[str] = []
    total_vram = 0
    for line in proc.stdout.splitlines():
        if not line.strip() or "," not in line:
            continue
        raw_name, _, raw_mib = line.rpartition(",")
        name = raw_name.strip()
        try:
            mib = int(float(raw_mib.strip()))
        except ValueError:
            continue
        if mib > 0:
            names.append(name or "NVIDIA GPU")
            total_vram += mib * _MIB

    if not names:
        return None, 0, 0, None
    return _gpu_label(names), total_vram, len(names), None


def _gpu_label(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    if len(set(names)) == 1:
        return f"{len(names)}x {names[0]}"
    return ", ".join(names)


def _runtime_devices(binary: str) -> list[tuple[str, int, int]]:
    """Device ID, total and free MiB in the selected runtime's device order."""
    result = subprocess.run(
        [binary, "--list-devices"], capture_output=True, text=True, timeout=15, check=True
    )
    output = result.stdout + "\n" + result.stderr
    if re.search(
        r"failed to (?:init|load|enumerate|query)|initiali[sz]ation (?:error|failed)"
        r"|no CUDA-capable device",
        output,
        re.I,
    ):
        raise ValueError("GPU initialization failed. Check the driver and selected Clef runtime.")
    devices = re.findall(r"^\s*(\w+\d+):.*?\((\d+) MiB,\s*(\d+) MiB free\)", output, re.M)
    if not devices and (
        "Available devices:" not in output or re.search(r"^\s*\w+\d+:", output, re.M)
    ):
        raise ValueError("Could not determine free GPU memory from llama-server --list-devices")
    return [(name, int(total), int(free)) for name, total, free in devices]


def runtime_free_memory(binary: str) -> tuple[int, ...]:
    """Free bytes per device as seen by this specific llama-server."""
    return tuple(min(total, free) * _MIB for _, total, free in _runtime_devices(binary))


def runtime_device_sizes(binary: str) -> dict[str, int]:
    """Persistent splits must follow runtime order, independent of temporary GPU use."""
    try:
        return {name: total for name, total, _ in _runtime_devices(binary)}
    except OSError, ValueError, subprocess.SubprocessError:
        return {}


def _detect_llama_server_gpus(
    llama_server_bin: str,
) -> tuple[GpuBackend | None, str | None, int, int]:
    """Ask llama-server which GPUs it will use: (backend, name, vram_bytes, count).

    This sees exactly the devices llama-server offloads to, so it still works
    when nvidia-smi does not (an NVML driver/library mismatch breaks nvidia-smi
    while CUDA keeps working). CUDA devices win over ROCm/HIP ones.
    """
    exe = shutil.which(llama_server_bin)
    if exe is None:
        return None, None, 0, 0
    try:
        proc = subprocess.run(
            [exe, "--list-devices"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return None, None, 0, 0
    found: dict[GpuBackend, tuple[list[str], int]] = {}
    for match in _LIST_DEVICE_RE.finditer(f"{proc.stdout}\n{proc.stderr}"):
        backend: GpuBackend = "cuda" if match["kind"] == "CUDA" else "rocm"
        names, total = found.get(backend, ([], 0))
        names.append(match["name"])
        found[backend] = (names, total + int(match["total"]) * _MIB)
    for backend in ("cuda", "rocm"):
        if backend in found:
            names, total = found[backend]
            if total > 0:
                return backend, _gpu_label(names), total, len(names)
    return None, None, 0, 0


def _detect_amd_rocm_gpus(drm_root: Path = Path("/sys/class/drm")) -> tuple[str | None, int, int]:
    """Inspect Linux AMDGPU sysfs nodes for discrete/high-VRAM ROCm GPUs (>=2 GiB)."""
    if not drm_root.is_dir():
        return None, 0, 0
    names: list[str] = []
    total_vram = 0
    try:
        entries = sorted(drm_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return None, 0, 0

    for card in entries:
        if not _DRM_CARD_RE.match(card.name):
            continue
        dev = card / "device"
        try:
            vendor = (dev / "vendor").read_text().strip().lower()
            if vendor != "0x1002":
                continue
            vram = int((dev / "mem_info_vram_total").read_text().strip())
        except OSError, ValueError:
            continue
        if vram < 2 * _GIB:
            continue
        try:
            prod = (dev / "product_name").read_text().strip()
        except OSError:
            prod = ""
        names.append(prod or "AMD Radeon / Instinct GPU")
        total_vram += vram

    if not names:
        return None, 0, 0
    label = (
        names[0]
        if len(names) == 1
        else f"{len(names)}x {names[0]}"
        if len(set(names)) == 1
        else ", ".join(names)
    )
    return label, total_vram, len(names)


@dataclass(frozen=True)
class HardwareProfile:
    """Detected host capabilities used for zero-config Apple Silicon and Linux tuning."""

    os_name: str
    arch: str
    total_memory_bytes: int
    chip_brand: str | None = None
    perf_cores: int | None = None
    eff_cores: int | None = None
    logical_cpus: int | None = None
    wired_limit_mb: int | None = None
    gpu_backend: GpuBackend | None = None
    gpu_name: str | None = None
    gpu_vram_bytes: int = 0
    gpu_count: int = 0
    gpu_warning: str | None = None
    preferred_cpus: tuple[int, ...] = ()

    @property
    def is_macos(self) -> bool:
        return self.os_name == "Darwin"

    @property
    def is_linux(self) -> bool:
        return self.os_name == "Linux"

    @property
    def is_apple_silicon(self) -> bool:
        return self.os_name == "Darwin" and self.arch.lower() in {"arm64", "aarch64"}

    @property
    def is_tunable(self) -> bool:
        return self.is_apple_silicon or self.is_linux

    @property
    def has_gpu(self) -> bool:
        return self.is_apple_silicon or self.gpu_vram_bytes > 0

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
        """Usable GPU memory in bytes (Metal unified ceiling or discrete CUDA/ROCm VRAM)."""
        if self.is_apple_silicon:
            if self.wired_limit_mb is not None and self.wired_limit_mb > 0:
                return min(self.wired_limit_mb * _MIB, self.total_memory_bytes)
            return self.default_metal_wired_bytes
        if self.gpu_vram_bytes > 0:
            return self.gpu_vram_bytes
        return 0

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
        """Multi-model weight budget (~90% of >=16 GiB GPU memory, or ~80% of >=32 GiB CPU RAM).

        The CPU-RAM budget needs a clean GPU probe: when it failed, the host keeps
        the single-model cap rather than risk loading several models onto a GPU.
        """
        if not self.is_tunable:
            return 0
        if self.effective_gpu_budget_bytes >= 16 * _GIB:
            gib = max(8, int(self.effective_gpu_budget_bytes * 0.90) // _GIB)
            return gib * _GIB
        if (
            self.is_linux
            and self.gpu_vram_bytes == 0
            and self.gpu_warning is None
            and self.total_memory_bytes >= 32 * _GIB
        ):
            # A failed GPU probe may hide a GPU llama-server still offloads to;
            # sizing several models to host RAM would then overfill its VRAM.
            gib = max(16, int(self.total_memory_bytes * 0.80) // _GIB)
            return gib * _GIB
        return 0

    @property
    def recommended_max_memory(self) -> str:
        budget = self.recommended_model_budget_bytes
        if budget <= 0:
            return "0"
        return f"{budget // _GIB}GiB"

    @property
    def recommended_cache_ram_mb(self) -> int | None:
        """Suggested llama-server --cache-ram (MiB) in host CPU RAM for parked chats."""
        if not self.is_tunable:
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
        if not self.is_tunable:
            return {}
        defaults: dict[str, Any] = {
            "n_gpu_layers": -1,
            "flash_attn": "on",
            "cache_reuse": 256,
            "no_warmup": True,
        }
        if self.has_gpu:
            defaults["batch_size"] = 2048
            defaults["ubatch_size"] = 512
        if self.perf_cores is not None and self.perf_cores > 0:
            defaults["threads"] = self.perf_cores
        cache_ram = self.recommended_cache_ram_mb
        if cache_ram is not None:
            defaults["cache_ram"] = cache_ram
        return defaults

    def recommended_config_overrides(self) -> dict[str, Any]:
        """Return top-level + nested config overrides for drove init / drove tune."""
        if not self.is_tunable:
            return {}
        overrides: dict[str, Any] = {
            "auto_tune": True,
            "llama_server": self.recommended_llama_defaults(),
        }
        if self.recommended_model_budget_bytes > 0:
            overrides["max_loaded_models"] = 0
            overrides["max_memory"] = self.recommended_max_memory
        return overrides


def effective_eviction_limits(config: Config, hardware: HardwareProfile) -> tuple[int, int, str]:
    """Return the (max_loaded_models, max_memory_bytes, max_memory_label) the server enforces.

    With ``auto_tune`` on a tunable host, when neither ``max_loaded_models`` nor
    ``max_memory`` was set in the config file or environment, the single-model cap
    is lifted and loaded weights are bounded by the hardware budget instead.
    """
    fields_set = config.model_fields_set
    if (
        config.auto_tune
        and hardware.is_tunable
        and "max_loaded_models" not in fields_set
        and "max_memory" not in fields_set
        and hardware.recommended_model_budget_bytes > 0
    ):
        return 0, hardware.recommended_model_budget_bytes, hardware.recommended_max_memory
    return config.max_loaded_models, config.max_memory_bytes, config.max_memory


def _detect_linux_gpus(
    llama_server_bin: str,
) -> tuple[GpuBackend | None, str | None, int, int, str | None]:
    """Return (backend, name, vram_bytes, count, warning) for a Linux host's GPUs."""
    nv_name, nv_vram, nv_count, nv_warn = _detect_nvidia_gpus()
    if nv_count > 0:
        return "cuda", nv_name, nv_vram, nv_count, None
    fix = "reboot or reload the nvidia kernel modules"
    amd_name, amd_vram, amd_count = _detect_amd_rocm_gpus()
    if amd_count > 0:
        return "rocm", amd_name, amd_vram, amd_count, f"{nv_warn}; {fix}." if nv_warn else None
    ls_backend, ls_name, ls_vram, ls_count = _detect_llama_server_gpus(llama_server_bin)
    if ls_count > 0:
        warning = None
        if nv_warn:
            warning = (
                f"{nv_warn}; GPU memory was read from `llama-server --list-devices` "
                f"instead. To fix nvidia-smi, {fix}."
            )
        return ls_backend, ls_name, ls_vram, ls_count, warning
    if nv_warn:
        return (
            None,
            None,
            0,
            0,
            f"{nv_warn} and llama-server reported no GPU; {fix}. Until then, auto-tuning "
            "keeps one model loaded at a time.",
        )
    return None, None, 0, 0, None


def detect_hardware(llama_server_bin: str = "llama-server") -> HardwareProfile:
    """Inspect the current machine without raising on restricted environments.

    On Linux, GPUs come from nvidia-smi, then AMD sysfs, then (when neither
    finds one) ``llama-server --list-devices``.
    """
    os_name = platform.system()
    arch = platform.machine()
    try:
        total_mem = int(psutil.virtual_memory().total)
    except OSError, AttributeError, RuntimeError, NotImplementedError:
        total_mem = 0

    if os_name == "Darwin":
        sysctl_mem = _sysctl_int("hw.memsize")
        if sysctl_mem is not None and sysctl_mem > 0:
            total_mem = sysctl_mem
        is_arm = arch.lower() in {"arm64", "aarch64"}
        return HardwareProfile(
            os_name=os_name,
            arch=arch,
            total_memory_bytes=total_mem,
            chip_brand=_sysctl_str("machdep.cpu.brand_string"),
            perf_cores=_sysctl_int("hw.perflevel0.physicalcpu"),
            eff_cores=_sysctl_int("hw.perflevel1.physicalcpu"),
            wired_limit_mb=_sysctl_int("iogpu.wired_limit_mb"),
            gpu_backend="metal" if is_arm else None,
        )

    if os_name == "Linux":
        brand, perf, eff, logical, preferred = _detect_linux_cpu()
        backend, name, vram, count, warning = _detect_linux_gpus(llama_server_bin)
        return HardwareProfile(
            os_name=os_name,
            arch=arch,
            total_memory_bytes=total_mem,
            chip_brand=brand,
            perf_cores=perf,
            eff_cores=eff,
            logical_cpus=logical,
            preferred_cpus=preferred,
            gpu_backend=backend,
            gpu_name=name,
            gpu_vram_bytes=vram,
            gpu_count=count,
            gpu_warning=warning,
        )

    return HardwareProfile(os_name=os_name, arch=arch, total_memory_bytes=total_mem)


@dataclass(frozen=True)
class LlamaServerCapabilities:
    """Optional llama-server CLI flags detected from ``llama-server --help``."""

    cpu_moe: bool = False
    n_cpu_moe: bool = False
    moe_cache_mib: bool = False
    moe_cache_cpu_share: bool = False
    lazy_mode: bool = False
    override_tensor: bool = False
    fit: bool = False
    fit_target: bool = False
    fit_ctx: bool = False
    ctx_checkpoints: bool = False
    tensor_split: bool = False
    mlock: bool = False
    mmap_mlock: bool = False
    draft_mtp: bool = False
    spec_ngram_mod: bool = False
    spec_ngram_cache: bool = False
    # False when ``--help`` could not be run or printed no flags: the result says
    # nothing about the binary and must not be cached as if it did.
    probed: bool = False


_CAPABILITIES_CACHE: dict[tuple[str, int], LlamaServerCapabilities] = {}


def _parse_llama_capabilities(help_text: str) -> LlamaServerCapabilities:
    # Whole-flag matches only: "--cpu-moe" must not match "--n-cpu-moe", nor
    # "--fit" match "--fit-target".
    present = set(re.findall(r"(?<![\w-])--[a-z0-9][\w-]*", help_text))
    has_spec_type = "--spec-type" in present
    draft_mtp = has_spec_type and bool(re.search(r"(?<![\w-])draft-mtp(?![\w-])", help_text))
    spec_ngram_mod = has_spec_type and bool(re.search(r"(?<![\w-])ngram-mod(?![\w-])", help_text))
    spec_ngram_cache = has_spec_type and bool(
        re.search(r"(?<![\w-])ngram-cache(?![\w-])", help_text)
    )
    return LlamaServerCapabilities(
        cpu_moe="--cpu-moe" in present,
        n_cpu_moe="--n-cpu-moe" in present,
        moe_cache_mib="--moe-cache-mib" in present,
        moe_cache_cpu_share="--moe-cache-cpu-share" in present,
        lazy_mode="--lazy-mode" in present,
        override_tensor="--override-tensor" in present,
        fit="--fit" in present,
        fit_target="--fit-target" in present,
        fit_ctx="--fit-ctx" in present,
        ctx_checkpoints="--ctx-checkpoints" in present,
        tensor_split="--tensor-split" in present,
        mlock="--mlock" in present,
        mmap_mlock="--load-mode" in present and "mmap+mlock" in help_text,
        draft_mtp=draft_mtp,
        spec_ngram_mod=spec_ngram_mod,
        spec_ngram_cache=spec_ngram_cache,
        probed=bool(present),
    )


def detect_llama_capabilities(llama_server_bin: str = "llama-server") -> LlamaServerCapabilities:
    """Probe ``llama-server --help`` once per binary version for optional flags."""
    exe = shutil.which(llama_server_bin)
    if exe is None:
        return LlamaServerCapabilities()
    try:
        mtime_ns = os.stat(exe).st_mtime_ns
    except OSError:
        return LlamaServerCapabilities()
    cache_key = (exe, mtime_ns)
    cached = _CAPABILITIES_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [exe, "--help"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return LlamaServerCapabilities()
    caps = _parse_llama_capabilities(f"{proc.stdout}\n{proc.stderr}")
    if caps.probed:
        _CAPABILITIES_CACHE[cache_key] = caps
    return caps


@dataclass(frozen=True)
class ModelTuningRecommendation:
    """Per-model llama-server settings derived from hardware and GGUF structure."""

    settings: dict[str, Any]
    reasons: dict[str, str]
    clear_keys: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def recommend_model_settings(
    hw: HardwareProfile,
    profile: GGUFModelProfile,
    capabilities: LlamaServerCapabilities,
    *,
    kv_quant: bool = False,
) -> ModelTuningRecommendation:
    """Compute per-model tuning settings for a GGUF model on *hw*.

    Handles MoE expert CPU offloading + GPU LRU expert caching (or partial
    ``--n-cpu-moe`` layer offloading) on discrete GPUs when weights exceed VRAM,
    lazy SSD streaming for large PLE/Engram tables, Apple Silicon unified-memory
    pressure, embedded Multi-Token Prediction, and automatic layer fitting for
    oversized models.
    """
    settings: dict[str, Any] = {}
    reasons: dict[str, str] = {}
    clear_keys: list[str] = []
    notes: list[str] = []

    is_discrete_gpu = not hw.is_apple_silicon and hw.gpu_vram_bytes > 0
    # Weights can be split across GPUs, so fit checks use the total; per-device
    # buffers (the MoE expert cache, KV pressure on small cards) use one card.
    vram = hw.gpu_vram_bytes if is_discrete_gpu else 0
    gpu_count = max(1, hw.gpu_count)
    device_vram = vram // gpu_count
    metal_budget = hw.effective_gpu_budget_bytes if hw.is_apple_silicon else 0
    gpu_budget = metal_budget if hw.is_apple_silicon else vram
    ram = hw.total_memory_bytes
    active_bytes = profile.active_weight_bytes
    total_bytes = profile.total_bytes
    non_expert_bytes = profile.non_expert_bytes

    # 1. Large PLE / Engram lookup tables (e.g. Qwen4's per_layer_token_embd).
    # Multi-GiB sparse n-gram tables (>=4 GiB) or models exceeding 70% of RAM
    # stream on demand via mmap rather than faulting the entire table into RAM.
    if profile.has_ple and (
        profile.ple_bytes >= 4 * _GIB or (ram > 0 and total_bytes > int(ram * 0.70))
    ):
        if capabilities.lazy_mode:
            settings["load_mode"] = "mmap"
            reasons["load_mode"] = "Memory-map weights so lazy PLE/Engram reads stream from disk"
            settings["lazy_mode"] = "on"
            reasons["lazy_mode"] = (
                "Stream large PLE/Engram rows on demand from SSD instead of filling RAM"
            )
        else:
            notes.append(
                "Upgrade llama-server for --lazy-mode so the PLE/Engram table can "
                "stream from SSD instead of filling host RAM."
            )

    # PLE tensors stay off the GPU only when --override-tensor or --lazy-mode is active.
    ple_stays_off_discrete_gpu = (
        not profile.has_ple or capabilities.override_tensor or settings.get("lazy_mode") == "on"
    )
    discrete_gpu_weights = active_bytes if ple_stays_off_discrete_gpu else total_bytes
    metal_weights = (
        active_bytes if (not profile.has_ple or settings.get("lazy_mode") == "on") else total_bytes
    )

    # 2. Weights exceeding discrete GPU VRAM or Apple Silicon Metal wired memory.
    exceeds_vram = is_discrete_gpu and discrete_gpu_weights > int(vram * 0.85)
    if exceeds_vram and profile.is_moe:
        non_expert_gpu = (
            non_expert_bytes if ple_stays_off_discrete_gpu else non_expert_bytes + profile.ple_bytes
        )
        non_experts_fit = non_expert_gpu <= int(vram * 0.85)
        vram_reserve = max(1536 * _MIB, int(device_vram * 0.25))
        if non_experts_fit and capabilities.cpu_moe and capabilities.moe_cache_mib:
            settings["n_gpu_layers"] = -1
            reasons["n_gpu_layers"] = "Keep attention, shared layers, and KV cache on the GPU"
            settings["cpu_moe"] = True
            reasons["cpu_moe"] = (
                "Offload routed MoE experts to host RAM so active layers fit in VRAM"
            )
            per_device_non_expert = non_expert_gpu // gpu_count
            free_for_cache = device_vram - per_device_non_expert - vram_reserve
            cache_mib = (free_for_cache // (256 * _MIB)) * 256
            if cache_mib >= 512:
                settings["moe_cache_mib"] = cache_mib
                reasons["moe_cache_mib"] = f"Pin hot MoE experts in a {cache_mib} MiB GPU LRU cache"
                if (
                    capabilities.moe_cache_cpu_share
                    and device_vram <= 12 * _GIB
                    and (hw.perf_cores or 0) >= 4
                ):
                    settings["moe_cache_cpu_share"] = 0.5
                    reasons["moe_cache_cpu_share"] = (
                        "Compute half of MoE cache misses on CPU to reduce PCIe stalls"
                    )
        elif non_experts_fit and (capabilities.n_cpu_moe or capabilities.cpu_moe):
            free_for_experts = vram - non_expert_gpu - vram_reserve * gpu_count
            cpu_layers, gpu_moe_layers, total_moe_layers = (
                _plan_partial_cpu_moe(profile, free_for_experts)
                if capabilities.n_cpu_moe
                else (0, 0, 0)
            )
            if cpu_layers > 0 and gpu_moe_layers >= 1:
                settings["n_gpu_layers"] = -1
                reasons["n_gpu_layers"] = "Keep attention, shared layers, and KV cache on the GPU"
                settings["n_cpu_moe"] = cpu_layers
                reasons["n_cpu_moe"] = (
                    f"Offload MoE experts in blocks 0-{cpu_layers - 1} "
                    f"({total_moe_layers - gpu_moe_layers} MoE layer(s)) to host RAM; "
                    f"keep {gpu_moe_layers} of {total_moe_layers} MoE layer(s) in VRAM"
                )
            elif capabilities.cpu_moe:
                settings["n_gpu_layers"] = -1
                reasons["n_gpu_layers"] = "Keep attention, shared layers, and KV cache on the GPU"
                settings["cpu_moe"] = True
                reasons["cpu_moe"] = (
                    "Offload routed MoE experts to host RAM so active layers fit in VRAM"
                )
                notes.append(
                    "Upgrade llama-server for --moe-cache-mib to cache hot MoE experts in VRAM."
                )
            elif capabilities.fit:
                clear_keys.append("n_gpu_layers")
                settings["fit"] = "on"
                reasons["fit"] = "Auto-fit layers and context into available GPU VRAM"
        elif capabilities.fit:
            clear_keys.append("n_gpu_layers")
            settings["fit"] = "on"
            reasons["fit"] = (
                "Non-expert layers alone exceed VRAM; let llama-server fit layers automatically"
                if not non_experts_fit
                else "Auto-fit layers and context into available GPU VRAM"
            )

        if device_vram <= 12 * _GIB and (
            "cpu_moe" in settings or "n_cpu_moe" in settings or settings.get("fit") == "on"
        ):
            settings["cache_type_k"] = "q8_0"
            reasons["cache_type_k"] = (
                "Halve K-cache VRAM so more memory stays free for MoE experts and context"
            )
            settings["cache_type_v"] = "q8_0"
            reasons["cache_type_v"] = (
                "Halve V-cache VRAM so more memory stays free for MoE experts and context"
            )
    elif exceeds_vram:
        if capabilities.fit:
            clear_keys.append("n_gpu_layers")
            settings["fit"] = "on"
            reasons["fit"] = (
                "Model exceeds VRAM; let llama-server fit layers and context automatically"
            )
        if device_vram <= 12 * _GIB:
            settings["cache_type_k"] = "q8_0"
            reasons["cache_type_k"] = "Halve K-cache VRAM on a <=12 GiB GPU"
            settings["cache_type_v"] = "q8_0"
            reasons["cache_type_v"] = "Halve V-cache VRAM on a <=12 GiB GPU"
    elif hw.is_apple_silicon and metal_budget > 0 and metal_weights > int(metal_budget * 0.85):
        if metal_weights > metal_budget and capabilities.fit:
            clear_keys.append("n_gpu_layers")
            settings["fit"] = "on"
            reasons["fit"] = (
                "Weights exceed the Metal wired-memory ceiling; fit layers automatically"
            )
            if hw.recommended_wired_limit_mb is not None:
                notes.append(
                    "Raise macOS Metal wired memory for full GPU offload: "
                    f"sudo sysctl iogpu.wired_limit_mb={hw.recommended_wired_limit_mb}"
                )
        settings["cache_type_k"] = "q8_0"
        reasons["cache_type_k"] = (
            "Halve K-cache memory so weights and context fit within Metal wired memory"
        )
        settings["cache_type_v"] = "q8_0"
        reasons["cache_type_v"] = (
            "Halve V-cache memory so weights and context fit within Metal wired memory"
        )

    # Fitting GPU layers bails out if tensor placement is already overridden.
    if (
        profile.has_ple
        and is_discrete_gpu
        and total_bytes > int(vram * 0.85)
        and capabilities.override_tensor
        and settings.get("fit") != "on"
    ):
        settings["override_tensor"] = ["per_layer_token_embd=CPU"]
        reasons["override_tensor"] = "Keep the PLE/Engram lookup table out of scarce GPU VRAM"

    # 3. Embedded Multi-Token Prediction (e.g. Qwen4 / Qwen3.8 nextn_predict_layers),
    # enabled only when no VRAM overflow tuning was needed and memory leaves >=30% headroom
    # for the MTP draft context (counting PLE in GPU memory unless lazy_mode or override_tensor
    # kept it off the GPU).
    if (
        profile.has_mtp
        and capabilities.draft_mtp
        and "fit" not in settings
        and "cpu_moe" not in settings
        and "n_cpu_moe" not in settings
    ):
        ple_off_gpu = settings.get("lazy_mode") == "on" or "override_tensor" in settings
        gpu_resident_bytes = active_bytes if ple_off_gpu else total_bytes
        has_headroom = (gpu_budget > 0 and gpu_resident_bytes <= int(gpu_budget * 0.70)) or (
            not hw.has_gpu and ram > 0 and total_bytes <= int(ram * 0.60)
        )
        if has_headroom:
            settings["spec_type"] = "draft-mtp"
            reasons["spec_type"] = (
                "Enable embedded Multi-Token Prediction layers for faster generation"
            )

    # 4. Weights held in host RAM leave less of it for the RAM prompt cache.
    host_cache_mb = hw.recommended_cache_ram_mb
    if host_cache_mb is not None:
        host_weights = _host_weight_bytes(profile, settings, vram)
        reserve = max(8 * _GIB, ram // 4)  # the OS, other programs, KV cache and buffers
        spare_mb = max(0, ram - host_weights - reserve) // 2 // _MIB
        cache_mb = max(1024, spare_mb // 1024 * 1024)
        if cache_mb < host_cache_mb:
            settings["cache_ram"] = cache_mb
            reasons["cache_ram"] = (
                f"Shrink the RAM prompt cache: about {host_weights / _GIB:.0f} GiB of "
                "weights stay in host memory"
            )

    # 5. Explicit KV quantization request (e.g. `drove tune <model> --kv-quant`).
    if kv_quant:
        settings.setdefault("cache_type_k", "q8_0")
        reasons.setdefault(
            "cache_type_k", "Halve K-cache memory bandwidth with near-lossless 8-bit KV"
        )
        settings.setdefault("cache_type_v", "q8_0")
        reasons.setdefault(
            "cache_type_v", "Halve V-cache memory bandwidth with near-lossless 8-bit KV"
        )

    return ModelTuningRecommendation(
        settings=settings,
        reasons=reasons,
        clear_keys=tuple(clear_keys),
        notes=tuple(notes),
    )


def _host_weight_bytes(profile: GGUFModelProfile, settings: dict[str, Any], vram: int) -> int:
    """Estimate the weights *settings* keep in host RAM (*vram* is 0 without a discrete GPU)."""
    lazy = settings.get("lazy_mode") == "on"
    if not vram:
        return profile.active_weight_bytes if lazy else profile.total_bytes
    host = 0
    if settings.get("cpu_moe"):
        host = profile.routed_expert_bytes
    elif cpu_blocks := settings.get("n_cpu_moe"):
        if profile.expert_block_bytes:
            host = sum(size for block, size in profile.expert_block_bytes if block < cpu_blocks)
        else:
            blocks = max(1, profile.metadata.block_count or 0)
            host = profile.routed_expert_bytes * min(cpu_blocks, blocks) // blocks
    elif settings.get("fit") == "on":
        host = max(0, profile.active_weight_bytes - int(vram * 0.85))
    if "override_tensor" in settings and not lazy:
        host += profile.ple_bytes
    return host


def _plan_partial_cpu_moe(
    profile: GGUFModelProfile,
    free_for_experts: int,
) -> tuple[int, int, int]:
    """Return ``(n_cpu_moe, gpu_moe_layers, total_moe_layers)`` fitting *free_for_experts*.

    ``llama-server --n-cpu-moe N`` offloads MoE experts in blocks ``0 .. N - 1``.
    When per-block expert byte sizes were scanned from the GGUF, picks the exact
    block cutoff ``N`` so leading dense blocks (e.g. DeepSeek) and trailing MTP
    expert blocks are accounted for; falls back to uniform ``block_count`` division
    for synthetic profiles without scanned tensors.
    """
    if free_for_experts <= 0:
        return 0, 0, 0
    if profile.expert_block_bytes:
        blocks = profile.expert_block_bytes
        total_moe = len(blocks)
        if total_moe <= 1:
            return 0, 0, total_moe
        remaining = sum(sz for _, sz in blocks)
        if remaining <= free_for_experts:
            # Every scanned block fits, yet the model overflowed VRAM: the block
            # table is incomplete (experts without a ``blk.N.`` prefix), so any
            # cutoff would be a guess. Let the caller fall back to cpu_moe/fit.
            return 0, 0, total_moe
        for pos, (blk_idx, sz) in enumerate(blocks):
            remaining -= sz
            gpu_moe = total_moe - (pos + 1)
            if gpu_moe >= 1 and remaining <= free_for_experts:
                return blk_idx + 1, gpu_moe, total_moe
        return 0, 0, total_moe

    block_count = profile.metadata.block_count or 0
    routed = profile.routed_expert_bytes
    if block_count <= 1 or routed <= 0:
        return 0, 0, block_count
    bytes_per_layer = routed / block_count
    gpu_moe_layers = min(block_count - 1, int(free_for_experts // bytes_per_layer))
    if gpu_moe_layers < 1:
        return 0, 0, block_count
    return block_count - gpu_moe_layers, gpu_moe_layers, block_count


def gguf_gpu_budget(
    hw: HardwareProfile, settings: dict[str, Any], devices_mib: tuple[int, ...]
) -> int | None:
    """Usable bytes in runtime order, after filtering devices by name."""
    mode = settings.get("split_mode", "layer")
    if mode not in ("layer", "tensor", "none", "row"):
        return None
    if "device" in settings and len(devices_mib) != len(settings["device"].split(",")):
        return None
    total = hw.effective_gpu_budget_bytes
    if not devices_mib:
        if hw.gpu_count > 1 and (mode in ("none", "row") or "tensor_split" in settings):
            return None
        if settings.get("main_gpu", 0) != 0 and mode in ("none", "row"):
            return None
        return total
    if min(devices_mib) <= 0:
        return None
    if mode in ("none", "row"):
        # Row splitting keeps KV on the main GPU. Charge all weights there
        # conservatively because the runtime's row allocation is unknown.
        index = settings.get("main_gpu", 0)
        if not isinstance(index, int) or not 0 <= index < len(devices_mib):
            return None
        return min(total, devices_mib[index] * _MIB)
    if "tensor_split" in settings:
        try:
            shares = [float(part) for part in settings["tensor_split"].split(",")]
        except ValueError:
            return None
        if len(shares) != len(devices_mib) or any(x < 0 for x in shares):
            return None
        scale = sum(shares)
        if not scale or not math.isfinite(scale):
            return None
        # The first device to fill limits the whole context. A zero share
        # excludes that device altogether.
        for size, share in zip(devices_mib, shares, strict=True):
            if share:
                total = int(min(total, size * _MIB * (scale / share)))
    return min(total, sum(devices_mib) * _MIB)


def _kv_bits_per_token(
    *,
    layers: int | None,
    heads: int | None,
    kv_heads: int | None,
    embedding: int | None,
    key_length: int | None,
    value_length: int | None,
    key_bits: int,
    value_bits: int,
) -> int:
    # Each layer caches one key and one value per KV head per token.
    head_dim = embedding // heads if embedding and heads else None
    key_dim = key_length or head_dim
    value_dim = value_length or head_dim or key_dim
    kv_heads = kv_heads or heads
    if layers and kv_heads and key_dim and value_dim:
        return layers * kv_heads * (key_dim * key_bits + value_dim * value_bits)
    # Without full attention metadata, assume a 4096-wide multi-head cache.
    return (layers or 32) * 4096 * (key_bits + value_bits)


def _context_size(
    budget: int, weights: int, training_ctx: int | None, bits_per_token: int
) -> tuple[int, str] | None:
    """Estimate a total context from the space left for all resident KV caches."""
    if training_ctx is None or training_ctx <= 0 or budget <= weights:
        return None

    capacity = (budget - weights) * 8 // bits_per_token
    if capacity >= training_ctx:
        return training_ctx, "Training context fits the estimated KV cache budget"
    # Avoid pinning a tiny window when memory is too tight to size reliably.
    if capacity < 1024:
        return None
    cache_mib = (budget - weights) // _MIB
    return capacity // 1024 * 1024, f"~{cache_mib} MiB for KV cache (training limit {training_ctx})"


def recommend_gguf_context(
    hw: HardwareProfile,
    profile: GGUFModelProfile,
    settings: dict[str, Any],
    *,
    devices_mib: tuple[int, ...] = (),
    draft: GGUFModelProfile | None = None,
) -> tuple[int, str] | None:
    """Size the saved context after resolving placement and KV cache overrides."""
    if settings.get("fit") == "on":
        return None
    offload = settings.get("n_gpu_layers") != 0 and settings.get("device") != "none"
    if offload and "device" in settings and not hw.has_gpu:
        return None
    gpu = hw.has_gpu and offload
    # Reserve 10% for GPU work buffers, or 20% for the OS and buffers on CPU.
    if gpu:
        vram = gguf_gpu_budget(hw, settings, devices_mib)
        if vram is None:
            return None
        budget = vram * 9 // 10
    else:
        budget = hw.total_memory_bytes * 4 // 5
    weights = profile.total_bytes
    discrete = gpu and not hw.is_apple_silicon
    if settings.get("lazy_mode") == "on" or (
        discrete and "per_layer_token_embd=CPU" in (settings.get("override_tensor") or ())
    ):
        weights -= profile.ple_bytes
    if discrete and profile.is_moe:
        if settings.get("cpu_moe"):
            weights -= profile.routed_expert_bytes
            cache = settings.get("moe_cache_mib", 0)
            if not isinstance(cache, int) or cache < 0:
                return None
            # llama-server splits this single cache across devices with the layers.
            weights += cache * _MIB
        elif isinstance(cutoff := settings.get("n_cpu_moe"), int) and cutoff > 0:
            weights -= sum(size for i, size in profile.expert_block_bytes if i < cutoff)

    training = profile.metadata.context_length
    bits = _gguf_kv_bits(profile, settings)
    if settings.get("model_draft"):
        if draft is None or not draft.total_bytes or not training:
            return None
        training = min(training, draft.metadata.context_length or training)
        draft_bits = _gguf_kv_bits(draft, settings, "_draft")
        draft_device = settings.get("device_draft", settings.get("device"))
        cpu_draft = settings.get("n_gpu_layers_draft") == 0 or draft_device == "none"
        if not gpu and hw.has_gpu and not cpu_draft and settings.get("n_gpu_layers_draft"):
            # A CPU primary does not establish a GPU budget for a separate offload.
            return None
        if discrete and cpu_draft:
            # A CPU draft has its own RAM budget, independent of GPU VRAM.
            host = _context_size(
                hw.total_memory_bytes * 4 // 5, draft.total_bytes, training, draft_bits
            )
            if host is None:
                return None
            training = host[0]
        elif draft_device not in (settings.get("device"), "none"):
            return None
        else:
            weights += draft.total_bytes
            bits += draft_bits
    return _context_size(budget, weights, training, bits)


def _gguf_kv_bits(profile: GGUFModelProfile, settings: dict[str, Any], suffix: str = "") -> int:
    # Rounded up from ggml block sizes to account for per-block quantization scales
    # (q8_0: 8.5, q5_0: 5.5, q5_1: 6.0, q4_0/iq4_nl: 4.5, q4_1: 5.0 bits/value).
    bits = {
        "q8_0": 9,
        "q5_1": 6,
        "q5_0": 6,
        "q4_1": 5,
        "q4_0": 5,
        "iq4_nl": 5,
        "f32": 32,
    }
    meta = profile.metadata
    key_type = str(settings.get("cache_type_k" + suffix) or "").lower()
    val_type = str(settings.get("cache_type_v" + suffix) or "").lower()
    return _kv_bits_per_token(
        layers=meta.block_count,
        heads=meta.head_count,
        kv_heads=meta.head_count_kv,
        embedding=meta.embedding_length,
        key_length=meta.key_length,
        value_length=meta.value_length,
        key_bits=bits.get(key_type, 16),
        value_bits=bits.get(val_type, 16),
    )


def recommend_mlx_context(
    hw: HardwareProfile,
    weight_bytes: int,
    config: dict[str, int],
    kv_bits: int | None,
    *,
    draft: tuple[int, dict[str, int]] | None = None,
) -> tuple[int, str] | None:
    """Estimate a per-request cap for the MLX worker on Apple Silicon."""
    if not hw.is_apple_silicon:
        return None
    training = config.get("max_position_embeddings")
    # The MLX worker disables KV quantization for speculative decoding.
    bits = _mlx_kv_bits(config, kv_bits + 1 if kv_bits and not draft else 16)
    if draft:
        draft_bytes, draft_config = draft
        if not draft_bytes or not training:
            return None
        weight_bytes += draft_bytes
        bits += _mlx_kv_bits(draft_config, 16)
        training = min(training, draft_config.get("max_position_embeddings", training))
    return _context_size(hw.effective_gpu_budget_bytes * 9 // 10, weight_bytes, training, bits)


def _mlx_kv_bits(config: dict[str, int], bits: int) -> int:
    return _kv_bits_per_token(
        layers=config.get("num_hidden_layers"),
        heads=config.get("num_attention_heads"),
        kv_heads=config.get("num_key_value_heads"),
        embedding=config.get("hidden_size"),
        key_length=config.get("head_dim"),
        value_length=config.get("head_dim"),
        key_bits=bits,
        value_bits=bits,
    )


def recommend_mlx_settings(
    hw: HardwareProfile,
    weight_bytes: int,
    *,
    kv_quant: bool = False,
) -> ModelTuningRecommendation:
    """Compute per-model tuning settings for an Apple Silicon MLX model on *hw*."""
    settings: dict[str, Any] = {}
    reasons: dict[str, str] = {}
    metal_budget = hw.effective_gpu_budget_bytes if hw.is_apple_silicon else 0
    if metal_budget > 0 and weight_bytes > int(metal_budget * 0.75):
        settings["mlx_kv_bits"] = 8
        reasons["mlx_kv_bits"] = (
            "Quantize MLX KV cache to 8-bit so weights and long context fit Metal memory"
        )
    elif kv_quant:
        settings["mlx_kv_bits"] = 8
        reasons["mlx_kv_bits"] = "Halve MLX KV-cache memory bandwidth with near-lossless 8-bit KV"
    return ModelTuningRecommendation(settings=settings, reasons=reasons)


def resolve_llama_tuning_layer(
    *,
    auto_tune: bool,
    hardware: HardwareProfile,
    tuning: ModelTuningRecommendation | None,
    llama_overrides: dict[str, Any],
    llama_fields_set: set[str],
    llama_field_defaults: dict[str, Any],
    global_dict: dict[str, Any],
    model_dict: dict[str, Any],
    raw_overrides: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], bool, bool]:
    """Return ``(auto_defaults, effective_llama_overrides, dropped_v_cache, blocked_fit_ngl)``."""
    from drove.model_config import has_explicit_speculative

    effective_llama = dict(llama_overrides)
    explicit_fit = raw_overrides.get("fit", model_dict.get("fit", global_dict.get("fit")))
    explicit_fit_off = explicit_fit == "off"
    pre_explicit = {**effective_llama, **global_dict, **model_dict, **raw_overrides}
    has_user_tensor_override = (
        pre_explicit.get("cpu_moe") is True
        or pre_explicit.get("n_cpu_moe") is not None
        or bool(pre_explicit.get("override_tensor"))
    )

    clear_keys: set[str] = set()
    if auto_tune and tuning is not None and not explicit_fit_off and not has_user_tensor_override:
        clear_keys.update(tuning.clear_keys)
    if explicit_fit == "on":
        clear_keys.add("n_gpu_layers")
    for key in sorted(clear_keys):
        if key not in llama_fields_set or effective_llama.get(key) == llama_field_defaults.get(key):
            effective_llama.pop(key, None)

    # `drove tune --apply` writes the host-wide cache_ram default to config.toml.
    # That copy is not a user's choice, so a smaller per-model value still applies.
    if (
        auto_tune
        and tuning is not None
        and "cache_ram" in tuning.settings
        and effective_llama.get("cache_ram") == hardware.recommended_cache_ram_mb
    ):
        effective_llama.pop("cache_ram", None)

    user_explicit = {**effective_llama, **global_dict, **model_dict, **raw_overrides}
    auto_defaults: dict[str, Any] = {}
    dropped_v_cache = False
    blocked_fit_ngl = False
    if auto_tune:
        auto_defaults = dict(hardware.recommended_llama_defaults())
        if tuning is not None:
            if not explicit_fit_off and not has_user_tensor_override:
                for key in tuning.clear_keys:
                    auto_defaults.pop(key, None)
            rec_settings = {k: v for k, v in tuning.settings.items() if k not in raw_overrides}
            if has_user_tensor_override and explicit_fit != "on":
                rec_settings.pop("fit", None)
            if explicit_fit == "on":
                rec_settings.pop("override_tensor", None)
            if "n_cpu_moe" in user_explicit:
                rec_settings.pop("cpu_moe", None)
                rec_settings.pop("moe_cache_mib", None)
                rec_settings.pop("moe_cache_cpu_share", None)
            if "cpu_moe" in user_explicit:
                rec_settings.pop("n_cpu_moe", None)
            if user_explicit.get("cpu_moe") is False:
                rec_settings.pop("moe_cache_mib", None)
                rec_settings.pop("moe_cache_cpu_share", None)
            if has_explicit_speculative(user_explicit):
                rec_settings.pop("spec_type", None)
            blocked_fit_ngl = (
                rec_settings.get("fit") == "on"
                and "fit" not in user_explicit
                and "n_gpu_layers" in user_explicit
            )
            effective_flash_attn = user_explicit.get("flash_attn", auto_defaults.get("flash_attn"))
            if "cache_type_v" not in user_explicit and drop_flash_attn_dependent(
                rec_settings, effective_flash_attn
            ):
                dropped_v_cache = True
            auto_defaults.update(rec_settings)
        if explicit_fit == "on":
            auto_defaults.pop("n_gpu_layers", None)

    return auto_defaults, effective_llama, dropped_v_cache, blocked_fit_ngl


# KV cache types llama-server accepts for V without Flash Attention.
_UNQUANTIZED_KV_TYPES = frozenset({"f32", "f16", "bf16"})


def drop_flash_attn_dependent(settings: dict[str, Any], flash_attn: object) -> list[str]:
    """Remove recommended settings llama-server rejects when Flash Attention is off.

    A quantized V cache requires Flash Attention; with ``flash_attn = "off"``
    llama-server refuses to create the context, so the model never starts.
    Mutates *settings* and returns the keys it removed.
    """
    if str(flash_attn).strip().lower() not in ("off", "false", "0", "no"):
        return []
    value = settings.get("cache_type_v")
    if value is None or str(value).lower() in _UNQUANTIZED_KV_TYPES:
        return []
    del settings["cache_type_v"]
    return ["cache_type_v"]
