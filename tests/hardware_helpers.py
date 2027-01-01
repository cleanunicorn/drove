"""Hardware profiles and isolated configs shared by the auto-tuning tests."""

from __future__ import annotations

from pathlib import Path

from drove.config import Config, load_config
from drove.hardware import HardwareProfile

GIB = 1024**3


def isolated_config(tmp_path: Path, **kwargs: object) -> Config:
    """Build a Config isolated from any ~/.config/drove/config.toml on the host."""
    load_config(tmp_path / "isolated-nonexistent.toml")
    return Config(**kwargs)  # type: ignore[arg-type]


def mac_studio_128gb(*, wired_limit_mb: int | None = None) -> HardwareProfile:
    return HardwareProfile(
        os_name="Darwin",
        arch="arm64",
        total_memory_bytes=128 * GIB,
        chip_brand="Apple M4 Max",
        perf_cores=12,
        eff_cores=4,
        wired_limit_mb=wired_limit_mb,
    )


def linux_cuda(
    *, ram_gib: int, vram_gib: int, perf_cores: int | None = None, gpu_name: str | None = None
) -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=ram_gib * GIB,
        perf_cores=perf_cores,
        gpu_backend="cuda",
        gpu_name=gpu_name,
        gpu_vram_bytes=vram_gib * GIB,
        gpu_count=1,
    )
