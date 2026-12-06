"""Tests for `drove doctor` and `drove tune` (drove.cli.doctor)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from drove.cli import app
from drove.config import load_config, write_default_config
from drove.hardware import HardwareProfile
from tests.hardware_helpers import GIB, mac_studio_128gb


def test_doctor_displays_metal_budget_and_sysctl_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: mac_studio_128gb())
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)

    res = CliRunner().invoke(app, ["-c", str(cfg_path), "doctor"])
    assert res.exit_code == 0, res.output
    assert "Apple M4 Max" in res.stdout
    assert "96.0 GiB" in res.stdout
    assert "iogpu.wired_limit_mb=117964" in res.stdout


def test_tune_previews_and_applies_mac_studio_settings(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)

    preview = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "--memory", "128GiB"])
    assert preview.exit_code == 0, preview.output
    assert "86GiB" in preview.stdout
    assert load_config(cfg_path).max_memory == "0"

    applied = CliRunner().invoke(
        app,
        [
            "-c",
            str(cfg_path),
            "tune",
            "--memory",
            "128GiB",
            "--perf-cores",
            "16",
            "--keep-loaded",
            "--kv-quant",
            "--apply",
        ],
    )
    assert applied.exit_code == 0, applied.output
    reloaded = load_config(cfg_path)
    assert reloaded.max_loaded_models == 0
    assert reloaded.max_memory == "86GiB"
    assert reloaded.idle_timeout_seconds == 0
    assert reloaded.llama_server.flash_attn == "on"
    assert reloaded.llama_server.threads == 16
    assert reloaded.llama_server.cache_type_k == "q8_0"
    assert reloaded.llama_server.cache_type_v == "q8_0"


def test_linux_doctor_and_tune_with_vram_and_nvml_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    linux_nvml_broken = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=60 * GIB,
        chip_brand="AMD Ryzen 9 5900X",
        perf_cores=12,
        logical_cpus=24,
        gpu_warning="NVIDIA driver/library version mismatch (NVML failed); reboot to restore CUDA.",
    )
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: linux_nvml_broken)
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)

    doc = CliRunner().invoke(app, ["-c", str(cfg_path), "doctor"])
    assert doc.exit_code == 0, doc.output
    assert "12 physical (24 logical threads)" in doc.stdout
    assert "driver/library version mismatch" in doc.output.lower()

    # Tune for a 24 GiB Linux GPU workstation and apply
    tuned = CliRunner().invoke(
        app,
        ["-c", str(cfg_path), "tune", "--platform", "linux", "--vram", "24GiB", "--apply"],
    )
    assert tuned.exit_code == 0, tuned.output
    reloaded = load_config(cfg_path)
    assert reloaded.max_loaded_models == 0
    assert reloaded.max_memory == "21GiB"
    assert reloaded.llama_server.threads == 12
    assert reloaded.llama_server.cache_ram == 16384
    assert reloaded.llama_server.flash_attn == "on"


def _linux_cpu_host(llama_server_bin: str = "llama-server") -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=60 * GIB,
        perf_cores=12,
        logical_cpus=24,
    )


def test_doctor_shows_effective_auto_tuned_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", _linux_cpu_host)
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("auto_tune = true\n")

    res = CliRunner().invoke(app, ["-c", str(cfg_path), "doctor"])
    assert res.exit_code == 0, res.output
    # 80% of 60 GiB host RAM, as ServerManager enforces it — not the raw "1" / "0"
    assert "0 (auto-tuned)" in res.stdout
    assert "48GiB (auto-tuned)" in res.stdout


def test_tune_memory_on_linux_host_keeps_linux_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", _linux_cpu_host)
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)

    res = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "--memory", "64GiB", "--apply"])
    assert res.exit_code == 0, res.output
    assert "Metal" not in res.stdout
    assert "iogpu" not in res.stdout
    reloaded = load_config(cfg_path)
    assert reloaded.max_memory == "51GiB"  # Linux CPU rule: 80% of 64 GiB
    assert reloaded.auto_tune is True
    assert reloaded.llama_server.threads == 12
    assert reloaded.llama_server.batch_size is None  # GPU-only setting


def test_tune_apply_failure_reports_keys_already_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove import config as config_module

    monkeypatch.setattr("drove.cli.doctor.detect_hardware", _linux_cpu_host)
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    real_set = config_module.set_config_value

    def flaky_set(key: str, value: object, path: Path | None = None) -> None:
        if key == "max_memory":
            raise OSError("disk full")
        real_set(key, value, path)

    monkeypatch.setattr("drove.cli.doctor.set_config_value", flaky_set)
    res = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "--apply"])
    assert res.exit_code == 1
    assert "max_memory" in res.output
    assert "Already applied: auto_tune, max_loaded_models" in " ".join(res.output.split())


def test_tune_apply_clears_a_stale_multi_model_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An earlier tune (made while the GPU went undetected) sized the budget to
    # host RAM; on the real 10 GB card no multi-model budget fits.
    rtx_3080_host = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=60 * GIB,
        perf_cores=12,
        logical_cpus=24,
        gpu_backend="cuda",
        gpu_name="NVIDIA GeForce RTX 3080",
        gpu_vram_bytes=9874 * 1024**2,
        gpu_count=1,
    )
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: rtx_3080_host)
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    cfg_path.write_text(
        cfg_path.read_text()
        .replace("max_loaded_models = 1", "max_loaded_models = 0")
        .replace('max_memory = "0"', 'max_memory = "48GiB"')
    )
    assert load_config(cfg_path).max_memory == "48GiB"

    res = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "--apply"])
    assert res.exit_code == 0, res.output
    reloaded = load_config(cfg_path)
    assert reloaded.max_loaded_models == 1
    assert reloaded.max_memory == "0"
