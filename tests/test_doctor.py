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


def test_tune_model_previews_and_applies_sidecar_for_moe_engram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities
    from drove.model_config import (
        DownloadInfo,
        ModelConfig,
        load_download_info,
        load_model_config,
        save_download_info,
        save_model_config,
    )

    models_dir = tmp_path / "models"
    model_dir = models_dir / "qwen4-35b-a3b"
    model_dir.mkdir(parents=True)
    primary = model_dir / "qwen4-35b-a3b.gguf"
    primary.write_bytes(b"GGUF")
    save_download_info(
        primary, DownloadInfo(repo_id="unsloth/Qwen4-35B-A3B-GGUF", files=["a.gguf"])
    )
    save_model_config(primary, ModelConfig(ctx_size=65536, n_cpu_moe=12))

    from drove.config import set_config_value

    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)

    rtx_4070_laptop = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=16 * GIB,
        perf_cores=8,
        gpu_backend="cuda",
        gpu_name="NVIDIA GeForce RTX 4070 Laptop GPU",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    profile = GGUFModelProfile(
        metadata=ModelMetadata(
            architecture="qwen4moe",
            block_count=40,
            expert_count=256,
            expert_used_count=8,
            has_ple=True,
        ),
        total_bytes=35 * GIB,
        ple_bytes=20 * GIB,
        has_ple=True,
    )
    caps = LlamaServerCapabilities(
        cpu_moe=True,
        n_cpu_moe=True,
        moe_cache_mib=True,
        moe_cache_cpu_share=True,
        lazy_mode=True,
        override_tensor=True,
        fit=True,
    )
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: rtx_4070_laptop)
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: profile)
    monkeypatch.setattr("drove.cli.doctor.detect_llama_capabilities", lambda _bin: caps)

    preview = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "qwen4-35b-a3b"])
    assert preview.exit_code == 0, preview.output
    assert "Model tuning plan" in preview.stdout
    assert "moe_cache_mib" in preview.stdout
    assert "3072" in preview.stdout
    assert "lazy_mode" in preview.stdout
    assert "n_cpu_moe" in preview.stdout
    assert "unset (cleared)" in preview.stdout
    assert load_model_config(primary).cpu_moe is None

    applied = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "qwen4-35b-a3b", "--apply"])
    assert applied.exit_code == 0, applied.output
    reloaded_model = load_model_config(primary)
    assert reloaded_model.ctx_size == 65536  # existing user setting preserved
    assert reloaded_model.n_cpu_moe is None  # cleared when cpu_moe=True is applied
    assert reloaded_model.cpu_moe is True
    assert reloaded_model.moe_cache_mib == 3072
    assert reloaded_model.moe_cache_cpu_share == 0.5
    assert reloaded_model.load_mode == "mmap"
    assert reloaded_model.lazy_mode == "on"
    assert reloaded_model.override_tensor == ["per_layer_token_embd=CPU"]
    assert reloaded_model.cache_type_k == "q8_0"
    assert reloaded_model.cache_type_v == "q8_0"
    # Host-wide auto_tune defaults stay out of the sidecar so config.toml keeps control.
    assert reloaded_model.threads is None
    assert reloaded_model.flash_attn is None
    assert reloaded_model.batch_size is None
    dl = load_download_info(primary)
    assert dl is not None and dl.repo_id == "unsloth/Qwen4-35B-A3B-GGUF"


def test_tune_model_previews_cleared_n_gpu_layers_and_warns_only_on_custom_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities
    from drove.model_config import ModelConfig, load_model_config, save_model_config

    models_dir = tmp_path / "models"
    model_dir = models_dir / "dense-14b"
    model_dir.mkdir(parents=True)
    primary = model_dir / "dense-14b.gguf"
    primary.write_bytes(b"GGUF")
    save_model_config(primary, ModelConfig(n_gpu_layers=40))

    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)  # writes [llama_server] n_gpu_layers = -1
    set_config_value("models_dir", str(models_dir), cfg_path)

    rtx_4070 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=32 * GIB,
        perf_cores=8,
        gpu_backend="cuda",
        gpu_name="NVIDIA GeForce RTX 4070",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen3", block_count=40),
        total_bytes=10 * GIB,
    )
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: rtx_4070)
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: profile)
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities",
        lambda _bin: LlamaServerCapabilities(fit=True),
    )

    preview = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "dense-14b"])
    assert preview.exit_code == 0, preview.output
    assert "n_gpu_layers" in preview.stdout
    assert "unset (cleared)" in preview.stdout
    # Built-in n_gpu_layers = -1 written by write_default_config must not warn.
    assert "config.toml sets llama_server.n_gpu_layers" not in preview.output

    # Custom non-default n_gpu_layers in config.toml DOES warn.
    set_config_value("llama_server.n_gpu_layers", 20, cfg_path)
    custom_preview = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "dense-14b"])
    assert custom_preview.exit_code == 0, custom_preview.output
    assert "config.toml sets llama_server.n_gpu_layers = 20" in custom_preview.output

    applied = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "dense-14b", "--apply"])
    assert applied.exit_code == 0, applied.output
    reloaded = load_model_config(primary)
    assert reloaded.fit == "on"
    assert reloaded.n_gpu_layers is None
