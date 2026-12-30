"""Tests for `drove doctor` and `drove tune` (drove.cli.doctor)."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest
from typer.testing import CliRunner

from drove.cli import app
from drove.config import load_config, write_default_config
from drove.hardware import HardwareProfile
from tests.hardware_helpers import GIB, mac_studio_128gb


def test_doctor_checks_cuda_build_separately_from_installed_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=32 * GIB,
        gpu_backend="cuda",
        gpu_name="RTX 3080",
        gpu_vram_bytes=10 * GIB,
    )

    def detect(binary: str) -> HardwareProfile:
        assert binary == "/bin/sh"
        return hw

    monkeypatch.setattr("drove.cli.doctor.detect_hardware", detect)
    monkeypatch.setattr("drove.cli.runtime.detect_hardware", detect)
    monkeypatch.setenv("DROVE_LLAMA_SERVER_BIN", "/bin/sh")
    monkeypatch.setenv("DROVE_RUNTIMES_DIR", str(tmp_path / "runtimes"))
    compiler = tmp_path / "nvcc"
    monkeypatch.setenv("CUDACXX", str(compiler))
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in ("CC", "CXX", "CMAKE_GENERATOR"):
        monkeypatch.delenv(name, raising=False)
    for name in ("cc", "c++", "cmake", "git", "make"):
        tool = tmp_path / name
        tool.write_text("#!/bin/sh\necho 'test tool'\n")
        tool.chmod(0o755)
    monkeypatch.setenv("CXX", "c++ -m64")
    runner = CliRunner()
    missing = runner.invoke(app, ["doctor"])
    assert missing.exit_code == 0, missing.output
    assert "/bin/sh" in missing.stdout
    assert "llama.cpp build (CUDA)" in missing.stdout
    assert "nvcc not found" in missing.stdout
    assert "CUDACXX" in missing.stdout

    compiler.write_text("#!/bin/sh\necho 'test CUDA compiler'\n")
    compiler.chmod(0o755)
    found = runner.invoke(app, ["doctor"])
    assert found.exit_code == 0, found.output
    assert "tools available" in found.stdout
    assert f"nvcc {compiler}" in found.stdout

    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/sh\n[ "$1" != "--query-gpu=name,compute_cap" ]\n')
    smi.chmod(0o755)
    failed = runner.invoke(app, ["doctor"])
    assert failed.exit_code == 0, failed.output
    assert "tools available" not in failed.stdout
    assert "nvidia-smi" in failed.stdout
    assert f"nvcc {compiler}" in failed.stdout
    install = runner.invoke(app, ["runtime", "install", "--offline"])
    assert install.exit_code == 1
    assert "nvidia-smi" in install.output
    assert not (tmp_path / "runtimes").exists()

    # Even before the first managed build, the system server can enumerate GPUs.
    monkeypatch.setenv("DROVE_RUNTIME", "managed")
    preview = runner.invoke(app, ["runtime", "install", "--dry-run"])
    assert preview.exit_code == 0, preview.output
    assert "default: cuda" in preview.stdout
    managed = runner.invoke(app, ["doctor"])
    assert managed.exit_code == 0, managed.output
    assert "llama.cpp build (CUDA)" in managed.stdout
    assert "Runtime 'managed' is unavailable" in managed.output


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


@pytest.mark.parametrize(
    ("inspect_result", "expected"),
    [
        (
            (("/usr/local/bin/go", (1, 26, 2), "go version go1.26.2 linux/amd64"), None),
            "/usr/local/bin/go (go version go1.26.2 linux/amd64)",
        ),
        (
            (None, ("/usr/bin/go", "go1.23.4")),
            "outdated: /usr/bin/go (go1.23.4) · source builds need Go 1.25+",
        ),
        (
            (None, None),
            "missing · source builds need Go 1.25+ (make install-go)",
        ),
    ],
)
def test_doctor_reports_go_toolchain_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inspect_result: object,
    expected: str,
) -> None:
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: mac_studio_128gb())
    monkeypatch.setattr("drove.chat_binary.inspect_go_toolchain", lambda: inspect_result)
    monkeypatch.delenv("DROVE_CHAT_BIN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)

    res = CliRunner().invoke(app, ["-c", str(cfg_path), "doctor"])
    assert res.exit_code == 0, res.output
    assert "Go compiler" in res.stdout
    assert "no local client" in res.stdout
    assert expected in " ".join(res.stdout.split())


def test_doctor_checks_local_chat_clients_in_launch_order_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove import chat_binary
    from drove.cli.doctor import _chat_client_status

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DROVE_CHAT_BIN", raising=False)
    monkeypatch.setattr(
        chat_binary, "download_prebuilt_binary", lambda **kw: pytest.fail("download")
    )
    cached = chat_binary._cache_path(chat_binary._sources())
    cached.parent.mkdir(parents=True)
    cached.touch(mode=0o600)
    assert "no local client" in _chat_client_status()
    cached.chmod(0o700)
    assert _chat_client_status() == f"cached {cached}"
    standalone = tmp_path / ".local/bin/drove-chat"
    standalone.parent.mkdir(parents=True)
    standalone.touch(mode=0o700)
    assert _chat_client_status() == f"standalone {standalone}"
    monkeypatch.setenv("DROVE_CHAT_BIN", str(cached))
    assert _chat_client_status() == f"DROVE_CHAT_BIN={cached}"
    monkeypatch.setenv("DROVE_CHAT_BIN", "")
    assert "invalid override" in _chat_client_status()


def test_doctor_checks_local_server_proxies_in_launch_order_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove import proxy_binary
    from drove.cli.doctor import _server_proxy_status

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DROVE_PROXY_BIN", raising=False)
    monkeypatch.setattr(
        proxy_binary, "download_prebuilt_binary", lambda **kw: pytest.fail("download")
    )
    assert "no local proxy" in _server_proxy_status()
    cached = proxy_binary._cache_path(proxy_binary._go_module_root())
    cached.parent.mkdir(parents=True)
    cached.touch(mode=0o700)
    assert _server_proxy_status() == f"cached {cached}"
    standalone = tmp_path / ".local/bin/drove-proxy"
    standalone.parent.mkdir(parents=True)
    standalone.write_text("#!/bin/sh\necho old-digest\n")
    standalone.chmod(0o700)
    status = _server_proxy_status()
    assert status.startswith(f"standalone {standalone} does not match")
    standalone.write_text("#!/missing/interpreter\n")
    status = _server_proxy_status()
    assert status.startswith("unavailable")
    assert str(standalone) in status
    monkeypatch.setenv("DROVE_PROXY_BIN", str(cached))
    assert _server_proxy_status() == f"DROVE_PROXY_BIN={cached}"
    monkeypatch.setenv("DROVE_PROXY_BIN", "")
    assert "set but empty" in _server_proxy_status()


@pytest.mark.parametrize("standalone", [False, True])
def test_doctor_reports_unreadable_proxy_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, standalone: bool
) -> None:
    from drove import proxy_binary
    from drove.cli.doctor import _server_proxy_status

    def unreadable(_root: Path) -> str:
        raise PermissionError("cannot read go.mod")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DROVE_PROXY_BIN", raising=False)
    monkeypatch.setattr(proxy_binary, "proxy_source_digest", unreadable)
    if standalone:
        proxy = tmp_path / ".local/bin/drove-proxy"
        proxy.parent.mkdir(parents=True)
        proxy.write_text("#!/bin/sh\necho digest\n")
        proxy.chmod(0o700)
    status = _server_proxy_status()
    assert status.startswith("unavailable")
    assert "cannot read go.mod" in status
    assert "permissions" in status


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


def _moe_tune_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hw: HardwareProfile | None = None
) -> tuple[Path, Path, list[list[Path]]]:
    """A downloaded MoE GGUF on an 8 GiB GPU; returns (config path, model path, inspected)."""
    from drove.config import set_config_value
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities

    models_dir = tmp_path / "models"
    model_dir = models_dir / "moe"
    model_dir.mkdir(parents=True)
    primary = model_dir / "moe.gguf"
    primary.write_bytes(b"GGUF")
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)

    host = hw or HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=16 * GIB,
        perf_cores=8,
        gpu_backend="cuda",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen4moe", expert_count=256, has_ple=True),
        total_bytes=35 * GIB,
        ple_bytes=20 * GIB,
        has_ple=True,
    )
    caps = LlamaServerCapabilities(
        cpu_moe=True, moe_cache_mib=True, lazy_mode=True, override_tensor=True, probed=True
    )
    inspected: list[list[Path]] = []

    def fake_inspect(
        _path: Path, *, ple_paths: list[Path], mmproj_path: Path | None = None, **_kw: object
    ) -> GGUFModelProfile:
        inspected.append(list(ple_paths))
        return profile

    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: host)
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", fake_inspect)
    monkeypatch.setattr("drove.cli.doctor.detect_llama_capabilities", lambda _bin: caps)
    return cfg_path, primary, inspected


def test_tune_model_apply_keeps_host_wide_choices_out_of_the_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.model_config import load_model_config

    cfg_path, primary, _ = _moe_tune_setup(tmp_path, monkeypatch)
    set_config_value("llama_server.cache_type_k", "q4_0", cfg_path)
    set_config_value("llama_server.n_gpu_layers", 30, cfg_path)

    result = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe", "--apply"])
    assert result.exit_code == 0, result.output
    flat = " ".join(result.stdout.replace("│", " ").split())
    assert "config.toml [llama_server] sets" in flat
    assert "q4_0" in flat
    sidecar = load_model_config(primary)
    assert sidecar.cache_type_k is None  # config.toml's q4_0 still applies
    assert sidecar.n_gpu_layers is None  # config.toml's 30 still applies
    assert sidecar.cpu_moe is True  # recommendations config.toml doesn't set are written
    assert sidecar.cache_type_v == "q8_0"


def test_tune_model_skips_quantized_v_cache_when_flash_attn_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.model_config import load_model_config

    cfg_path, primary, _ = _moe_tune_setup(tmp_path, monkeypatch)
    set_config_value("llama_server.flash_attn", "off", cfg_path)
    result = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe", "--apply"])
    assert result.exit_code == 0, result.output
    assert "V cache stays unquantized" in result.output
    sidecar = load_model_config(primary)
    assert sidecar.cache_type_v is None
    assert sidecar.cache_type_k == "q8_0"


def test_tune_model_never_writes_a_quantized_v_cache_over_the_sidecar_when_fa_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.model_config import ModelConfig, load_model_config, save_model_config

    cfg_path, primary, _ = _moe_tune_setup(tmp_path, monkeypatch)
    set_config_value("llama_server.flash_attn", "off", cfg_path)
    save_model_config(primary, ModelConfig(cache_type_v="f16"))
    result = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe", "--kv-quant", "--apply"])
    assert result.exit_code == 0, result.output
    # llama-server rejects a quantized V cache without Flash Attention.
    assert load_model_config(primary).cache_type_v == "f16"


@pytest.mark.parametrize("raw_flags", [False, True])
def test_tune_model_keeps_hand_set_n_gpu_layers_when_fit_stays_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_flags: bool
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
    extra_args = ["-fit", "on", "--fit", "off", "--flash-attn", "on", "-fa", "off"]
    save_model_config(
        primary,
        ModelConfig(
            n_gpu_layers=20,
            cache_type_v="f16" if raw_flags else None,
            extra_args=extra_args if raw_flags else None,
        ),
    )
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)
    (models_dir / "_global.toml").write_text('fit = "on"\n' if raw_flags else 'fit = "off"\n')

    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=32 * GIB,
        perf_cores=8,
        gpu_backend="cuda",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen3", block_count=40), total_bytes=10 * GIB
    )
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: hw)
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: profile)
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities",
        lambda _bin: LlamaServerCapabilities(fit=True),
    )

    result = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "dense-14b", "--apply"])
    assert result.exit_code == 0, result.output
    assert "Cleared so --fit" not in result.output
    sidecar = load_model_config(primary)
    assert sidecar.n_gpu_layers == 20  # the user's VRAM-fitting choice survives
    assert sidecar.fit is None
    if raw_flags:
        assert sidecar.cache_type_v == "f16"
        assert sidecar.extra_args == extra_args


def test_tune_model_reports_a_broken_sidecar_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path, primary, _ = _moe_tune_setup(tmp_path, monkeypatch)
    primary.with_suffix(".toml").write_text('lazy_mode = "maybe"\n')
    result = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe"])
    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Could not read the model configuration for 'moe'" in result.output


def test_tune_model_rejects_keep_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path, _, _ = _moe_tune_setup(tmp_path, monkeypatch)
    result = CliRunner().invoke(
        app, ["-c", str(cfg_path), "tune", "moe", "--keep-loaded", "--apply"]
    )
    assert result.exit_code == 1
    assert "--keep-loaded" in result.output
    assert load_config(cfg_path).idle_timeout_seconds != 0


def test_tune_model_runs_on_hosts_without_host_wide_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    intel_mac = HardwareProfile(os_name="Darwin", arch="x86_64", total_memory_bytes=32 * GIB)
    assert not intel_mac.is_tunable
    cfg_path, _, _ = _moe_tune_setup(tmp_path, monkeypatch, hw=intel_mac)
    result = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe"])
    assert result.exit_code == 0, result.output
    assert "Unsupported host" not in result.output
    assert "lazy_mode" in result.stdout


def test_tune_model_resolves_ple_from_global_config_and_warns_without_auto_tune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.model_config import set_global_model_config_key

    cfg_path, primary, inspected = _moe_tune_setup(tmp_path, monkeypatch)
    set_global_model_config_key(primary.parent.parent, "ple", "engram.gguf")
    set_config_value("auto_tune", False, cfg_path)
    result = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe"])
    assert result.exit_code == 0, result.output
    assert inspected == [[primary.parent / "engram.gguf"]]
    assert "auto_tune is off" in result.output
    flat = " ".join(result.stdout.replace("│", " ").split())
    assert "needs auto_tune" in flat


def test_tune_model_keeps_n_cpu_moe_when_cpu_moe_is_not_recommended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A host-wide cpu_moe = true must not wipe a dense model's sidecar n_cpu_moe."""
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.model_config import (
        ModelConfig,
        load_model_config,
        save_model_config,
        set_global_model_config_key,
    )

    cfg_path, primary, _ = _moe_tune_setup(tmp_path, monkeypatch)
    dense = GGUFModelProfile(metadata=ModelMetadata(architecture="qwen3"), total_bytes=4 * GIB)
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: dense)
    set_global_model_config_key(primary.parent.parent, "cpu_moe", "true")
    save_model_config(primary, ModelConfig(n_cpu_moe=12))

    result = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe", "--apply"])
    assert result.exit_code == 0, result.output
    assert load_model_config(primary).n_cpu_moe == 12


def test_tune_model_preserves_existing_speculative_settings_against_draft_mtp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities
    from drove.model_config import (
        ModelConfig,
        load_model_config,
        save_model_config,
        set_global_model_config_key,
    )

    models_dir = tmp_path / "models"
    model_dir = models_dir / "qwen4"
    model_dir.mkdir(parents=True)
    primary = model_dir / "qwen4.gguf"
    primary.write_bytes(b"GGUF")
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)

    profile = GGUFModelProfile(
        metadata=ModelMetadata(
            architecture="qwen4exp", block_count=41, expert_count=256, nextn_predict_layers=1
        ),
        total_bytes=33 * GIB,
        ple_bytes=11 * GIB,
        has_ple=True,
    )
    caps = LlamaServerCapabilities(lazy_mode=True, draft_mtp=True, probed=True)
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: mac_studio_128gb())
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: profile)
    monkeypatch.setattr("drove.cli.doctor.detect_llama_capabilities", lambda _bin: caps)

    # Fresh model with no speculative config gets spec_type = "draft-mtp".
    res = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "qwen4", "--apply"])
    assert res.exit_code == 0, res.output
    assert "MTP" in res.stdout
    assert load_model_config(primary).spec_type == "draft-mtp"

    # Sidecar with user-chosen spec_type = "ngram-simple" is preserved, never overwritten.
    save_model_config(primary, ModelConfig(spec_type="ngram-simple"))
    res_sidecar = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "qwen4", "--apply"])
    assert res_sidecar.exit_code == 0, res_sidecar.output
    assert load_model_config(primary).spec_type == "ngram-simple"

    # _global.toml with n-gram settings clears stale sidecar draft-mtp and blocks rewriting it.
    save_model_config(primary, ModelConfig(spec_type="draft-mtp"))
    set_global_model_config_key(models_dir, "spec_type", "ngram-mod")
    set_global_model_config_key(models_dir, "spec_ngram_size_n", "12")
    res_global = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "qwen4", "--apply"])
    assert res_global.exit_code == 0, res_global.output
    assert load_model_config(primary).spec_type is None

    # A sidecar that switches the global n-gram type keeps its own spec_type; the
    # global n-gram size it supersedes does not make tune clear or overwrite it.
    save_model_config(primary, ModelConfig(spec_type="ngram-cache"))
    res_switch = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "qwen4", "--apply"])
    assert res_switch.exit_code == 0, res_switch.output
    assert load_model_config(primary).spec_type == "ngram-cache"


@pytest.fixture
def context_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    import sys

    from drove.config import set_config_value
    from drove.hardware import LlamaServerCapabilities
    from tests.test_gguf import _kv_string, _kv_uint32, write_gguf

    models = tmp_path / "models"
    (models / "chat").mkdir(parents=True)
    primary = write_gguf(
        models / "chat" / "chat.gguf",
        [
            _kv_string("general.architecture", "llama"),
            _kv_uint32("llama.context_length", 131072),
            _kv_uint32("llama.block_count", 32),
            _kv_uint32("llama.embedding_length", 4096),
            _kv_uint32("llama.attention.head_count", 32),
            _kv_uint32("llama.attention.head_count_kv", 8),
        ],
    )
    cfg = tmp_path / "config.toml"
    write_default_config(cfg)
    set_config_value("models_dir", str(models), cfg)
    # Simulated targets skip the capability probe if the binary is absent.
    # Use a known executable so the mock below runs even without llama-server.
    monkeypatch.setattr("drove.cli.doctor.diagnostic_binary", lambda *_: sys.executable)
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: mac_studio_128gb())
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities", lambda _bin: LlamaServerCapabilities()
    )
    return cfg, primary


@pytest.mark.parametrize(("quant", "expected"), [(False, 58368), (True, 74752)])
def test_tune_sizes_gguf_context_for_effective_cache(
    context_model: tuple[Path, Path], quant: bool, expected: int
) -> None:
    from drove.config import set_config_value
    from drove.model_config import load_model_config

    cfg, primary = context_model
    runner = CliRunner()
    args = ["-c", str(cfg), "tune", "chat", "--vram", "8GiB"]
    # 128 KiB per token at f16, 90% of 8 GiB available, rounded down to 1K.
    # With Flash Attention off only the K cache can use q8_0.
    if quant:
        set_config_value("llama_server.flash_attn", "off", cfg)
        args.append("--kv-quant")
    preview = runner.invoke(app, args)
    assert preview.exit_code == 0, preview.output
    assert "ctx_size" in preview.stdout and str(expected) in preview.stdout
    assert not primary.with_suffix(".toml").exists()

    applied = runner.invoke(app, [*args, "--apply"])
    assert applied.exit_code == 0, applied.output
    assert load_model_config(primary).ctx_size == expected


def test_tune_caps_cpu_context_at_training_limit(context_model: tuple[Path, Path]) -> None:
    from drove.model_config import load_model_config

    cfg, primary = context_model
    args = ["-c", str(cfg), "tune", "--all", "--vram", "0", "--memory", "64GiB", "--apply"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert load_model_config(primary).ctx_size == 131072


@pytest.mark.parametrize(
    ("global_config", "sidecar", "expected", "source"),
    [
        ("", "ctx_size = 0", 0, "sidecar"),
        ("", "ctx_size = 65536", 65536, "sidecar"),
        ("ctx_size = 8192", "", None, "_global.toml"),
        ("", 'extra_args = ["-c", "32768"]', None, "extra_args"),
        ('extra_args = ["--ctx-size=0"]', "", None, "extra_args"),
        ("", 'fit = "on"', None, None),
    ],
)
def test_tune_respects_existing_context(
    context_model: tuple[Path, Path],
    global_config: str,
    sidecar: str,
    expected: int | None,
    source: str | None,
) -> None:
    from drove.model_config import load_model_config

    cfg, primary = context_model
    (primary.parent.parent / "_global.toml").write_text(global_config)
    primary.with_suffix(".toml").write_text(sidecar)
    result = CliRunner().invoke(app, ["-c", str(cfg), "tune", "chat", "--kv-quant", "--apply"])
    assert result.exit_code == 0, result.output
    if source:
        assert f"Already set in {source}" in " ".join(result.stdout.split())
    saved = load_model_config(primary)
    assert saved.ctx_size == expected
    assert saved.cache_type_k == "q8_0"


def test_switch_workloads_and_preserve_manual_edits(
    context_model: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.hardware import LlamaServerCapabilities
    from drove.model_config import load_model_config, set_model_config_key

    cfg, primary = context_model
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities",
        lambda _: LlamaServerCapabilities(ctx_checkpoints=True, probed=True),
    )
    runner = CliRunner()
    args = ["-c", str(cfg), "tune", "--all"]
    path = primary.with_suffix(".toml")
    preview = runner.invoke(app, [*args, "--profile", "coding"])
    assert preview.exit_code == 0, preview.output
    assert "ctx_checkpoints" in preview.stdout and not path.exists()

    def apply(*options: str) -> None:
        result = runner.invoke(app, [*args, "--apply", *options])
        assert result.exit_code == 0, result.output

    apply("--profile", "coding")
    coding = load_model_config(primary)
    assert coding.workload == "coding"
    assert (coding.ctx_size, coding.cache_reuse, coding.n_parallel) == (131072, 128, 1)
    assert (coding.threads_batch, coding.ctx_checkpoints) == (12, 32)
    assert (coding.batch_size, coding.ubatch_size) == (2048, 512)
    assert "--drove-tune" not in coding.to_llama_args()
    mtime = path.stat().st_mtime_ns
    apply()  # remembers coding
    assert path.stat().st_mtime_ns == mtime

    apply("--profile", "chat")
    chat = load_model_config(primary)
    assert chat.ctx_size == 16384 and chat.cache_reuse is None
    assert (chat.batch_size, chat.ubatch_size) == (512, 128)
    assert chat.ctx_checkpoints == 4

    # A CLI pin (even at the same value) and a hand edit both survive retuning.
    set_model_config_key(primary, "threads_batch", "12")
    path.write_text(path.read_text().replace("ctx_size = 16384", "ctx_size = 32768", 1))
    apply("--profile", "throughput", "--perf-cores", "6")
    throughput = load_model_config(primary)
    assert (throughput.ctx_size, throughput.threads_batch) == (32768, 12)
    assert (throughput.batch_size, throughput.ubatch_size) == (4096, 1024)
    assert throughput.n_parallel == 4
    assert "--parallel" in throughput.to_llama_args()
    apply("--profile", "auto")
    auto = load_model_config(primary)
    assert auto.n_parallel is auto.batch_size is auto.ubatch_size is None
    assert auto.ctx_size == 32768 and auto.threads_batch == 12


def test_workload_respects_host_sidecar_and_raw_overrides(
    context_model: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.hardware import LlamaServerCapabilities
    from drove.model_config import ModelConfig, load_model_config, save_model_config

    cfg, primary = context_model
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities",
        lambda _: LlamaServerCapabilities(ctx_checkpoints=True, fit_target=True, fit_ctx=True),
    )
    set_config_value("llama_server.batch_size", 256, cfg)
    (primary.parent.parent / "_global.toml").write_text("threads_batch = 3\n")
    save_model_config(
        primary,
        ModelConfig(
            fit="on",
            cache_reuse=0,
            extra_args=["-np", "2", "--swa-checkpoints=12", "-fitc", "1024", "--fit-target=512"],
        ),
    )
    result = CliRunner().invoke(
        app, ["-c", str(cfg), "tune", "chat", "--profile", "coding", "--apply"]
    )
    assert result.exit_code == 0, result.output
    saved = load_model_config(primary)
    assert saved.batch_size is None and saved.ubatch_size == 128
    assert saved.threads_batch is saved.ctx_checkpoints is saved.n_parallel is None
    assert saved.cache_reuse == 0
    assert saved.fit_ctx is saved.fit_target is saved.ctx_size is None


def test_fit_workload_only_uses_supported_runtime_options(
    context_model: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.hardware import _parse_llama_capabilities
    from drove.model_config import load_model_config

    cfg, primary = context_model
    primary.with_suffix(".toml").write_text('fit = "on"\n')
    flags = "--fit on --fit-ctx N --fit-target N"
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities", lambda _: _parse_llama_capabilities(flags)
    )
    args = ["-c", str(cfg), "tune", "chat", "--profile", "coding", "--vram", "10GiB", "--apply"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    saved = load_model_config(primary)
    assert saved.fit_ctx == 16384 and saved.fit_target == "1024"
    assert saved.ctx_size is None
    assert "--fit-ctx" in saved.to_llama_args() and "--fit-target" in saved.to_llama_args()
    flags = "--fit on"
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    saved = load_model_config(primary)
    assert saved.fit_ctx is saved.fit_target is None


def test_retune_releases_automatic_fit_when_model_fits(
    context_model: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.hardware import _parse_llama_capabilities
    from drove.model_config import load_model_config

    cfg, primary = context_model
    with primary.open("ab") as stream:
        stream.truncate(6 * GIB)
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities",
        lambda _: _parse_llama_capabilities("--fit on --fit-ctx N --fit-target N"),
    )
    args = ["-c", str(cfg), "tune", "chat", "--profile", "chat", "--apply", "--vram"]
    for vram in ("4GiB", "16GiB", "4GiB"):
        result = CliRunner().invoke(app, [*args, vram])
        assert result.exit_code == 0, result.output
        saved = load_model_config(primary)
        if vram == "4GiB":
            assert saved.fit == "on" and saved.fit_ctx == 4096 and saved.ctx_size is None
        else:
            assert saved.ctx_size == 16384
            assert saved.fit is saved.fit_ctx is saved.fit_target is None


def test_mlx_workload_only_tunes_the_request_limit(context_model: tuple[Path, Path]) -> None:
    from drove.model_config import load_model_config

    cfg, primary = context_model
    directory = primary.parent.parent / "mlx"
    directory.mkdir()
    marker = directory / "model.mlx"
    marker.touch()
    (directory / "weights.safetensors").write_bytes(b"weights")
    (directory / "config.json").write_text('{"max_position_embeddings":65536}')
    for profile, limit in (("chat", 16384), ("throughput", 8192), ("coding", 65536)):
        args = ["-c", str(cfg), "tune", "mlx", "--profile", profile, "--apply"]
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output
        assert load_model_config(marker).to_dict() == {"ctx_size": limit}
    (directory.parent / "_global.toml").write_text("ctx_size = 2048")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert load_model_config(marker).ctx_size is None
    assert load_model_config(marker).workload == "coding"
    # Resetting the profile must still work while the global context takes precedence.
    result = CliRunner().invoke(
        app, ["-c", str(cfg), "tune", "mlx", "--profile", "auto", "--apply"]
    )
    assert result.exit_code == 0, result.output
    assert load_model_config(marker).workload == "auto"


def test_mlx_retune_does_not_pin_a_stale_context(context_model: tuple[Path, Path]) -> None:
    from drove.model_config import load_model_config

    cfg, primary = context_model
    directory = primary.parent.parent / "mlx"
    directory.mkdir()
    marker = directory / "model.mlx"
    marker.touch()
    (directory / "config.json").write_text('{"max_position_embeddings":65536}')
    with (directory / "weights.safetensors").open("wb") as stream:
        stream.truncate(10 * GIB)

    args = ["-c", str(cfg), "tune", "mlx", "--apply", "--memory"]
    for opts, expected in (
        (["128GiB", "--profile", "coding"], 65536),
        (["16GiB", "--profile", "chat"], None),
        (["128GiB"], 16384),
    ):
        result = CliRunner().invoke(app, [*args, *opts])
        assert result.exit_code == 0, result.output
        assert load_model_config(marker).ctx_size == expected


def test_host_tune_rejects_workload_without_model(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    result = CliRunner().invoke(app, ["-c", str(path), "tune", "--profile", "coding", "--apply"])
    assert result.exit_code == 1
    assert "--profile requires" in result.output and not path.exists()


@pytest.mark.parametrize("pinned", [False, True])
def test_tune_explains_missing_benchmark_target_and_simulated_memory_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pinned: bool
) -> None:
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _: pytest.fail("probed host"))
    cfg = tmp_path / "config.toml"
    args = ["-c", str(cfg), "tune", "--memory", "48gb", "--bench"]
    if pinned:
        args.extend(["--fix", "ctx_size=98000"])
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert result.stdout == ""
    message, hint = result.stderr.split("Next: ")
    message = " ".join(message.split())
    assert "--bench requires a MODEL or --all" in message
    assert "--memory" in message and "live hardware" in message
    assert "models list" in hint
    if pinned:
        assert "tune MODEL --bench --fix ctx_size=98000" in hint
        assert "tune MODEL --memory 48gb --fix ctx_size=98000" in hint
    else:
        assert "tune MODEL --bench" in hint
        assert "tune --memory 48gb" in hint
        assert "--fix" not in hint
    assert not cfg.exists()


@pytest.mark.parametrize("target", ["org/qwen:Q4_K_M", "--all"])
def test_tune_implicit_benchmark_rejects_simulation_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _: pytest.fail("probed host"))
    cfg = tmp_path / "test config.toml"
    report = tmp_path / "bench.json"
    result = CliRunner().invoke(
        app,
        [
            "-c",
            str(cfg),
            "tune",
            target,
            "--vram",
            "0",
            "--bench-output",
            str(report),
            "--fix",
            "ctx_size=98000",
            "--apply",
        ],
        env={"DROVE_MODELS_DIR": None, "DROVE_BENCHMARKS_DIR": None},
    )
    assert result.exit_code == 1
    message, hint = result.stderr.split("Next: ")
    assert "live hardware" in " ".join(message.split()) and "--vram" in message
    assert "requires a MODEL" not in message
    prefix = ["drove", "--config", str(cfg), "tune", target]
    assert [shlex.split(line) for line in hint.splitlines() if line.startswith("  ")] == [
        [*prefix, "--bench", "--fix", "ctx_size=98000"],
        [*prefix, "--vram", "0", "--fix", "ctx_size=98000"],
    ]
    assert not cfg.exists() and not report.exists()


def test_tune_missing_model_keeps_benchmark_options_and_pins() -> None:
    result = CliRunner().invoke(
        app,
        ["tune", "--bench-vars", "threads", "--bench-wait", "30", "-F", "ctx_size", "-F", "poll=0"],
        env={"COLUMNS": "40"},
    )
    assert result.exit_code == 1
    assert "--bench requires a MODEL or --all" in " ".join(result.stderr.split())
    assert (
        "tune MODEL --bench --fix ctx_size --fix poll=0 --bench-wait 30 --bench-vars threads"
        in result.stderr
    )
    assert "Preview settings" not in result.stderr


def test_tune_fix_without_benchmark_still_needs_a_model(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    result = CliRunner().invoke(
        app, ["-c", str(cfg), "tune", "--bench-wait", "0", "-F", "ctx_size=98000"]
    )
    assert result.exit_code == 1
    assert "--fix" in result.stderr and "MODEL or --all" in result.stderr
    assert "tune MODEL --fix ctx_size=98000" in result.stderr
    assert "--bench" not in result.stderr
    assert not cfg.exists()


@pytest.mark.parametrize("name", ["--apply", "--all", "--bench-output=report.json"])
def test_tune_retry_never_turns_a_model_name_into_an_option(name: str) -> None:
    result = CliRunner().invoke(app, ["tune", "--memory", "48gb", "--bench", "--", name])
    assert result.exit_code == 1
    message, hint = result.stderr.split("Next: ")
    assert "Invalid model name" in message
    assert "models list" in hint and name not in hint


@pytest.mark.parametrize(
    ("flag", "value", "expected"),
    [
        ("--fix", "ctx_size=", "Missing value"),
        ("--bench-vars", "unknown", "Unknown benchmark"),
        ("--memory", "0", "greater than zero"),
        ("--vram", "1abc", "Invalid size"),
    ],
)
def test_tune_missing_model_does_not_repeat_invalid_options(
    flag: str, value: str, expected: str
) -> None:
    result = CliRunner().invoke(app, ["tune", "--bench", flag, value])
    assert result.exit_code == 1
    message, hint = result.stderr.split("Next: ")
    assert expected in message
    assert value not in hint.split()


def test_tune_benchmark_hint_separates_host_settings_and_keeps_native_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("platform.system", lambda: "Linux")
    result = CliRunner().invoke(
        app, ["tune", "--bench", "--platform", "linux", "--keep-loaded", "--memory", "48gb"]
    )
    assert result.exit_code == 1
    message, hint = result.stderr.split("Next: ")
    assert "--memory" in message and "--keep-loaded" in message
    assert "--platform" not in message
    benchmark, preview = [line for line in hint.splitlines() if " tune " in line]
    assert "--platform linux" in benchmark and "--keep-loaded" not in benchmark
    assert "--memory 48gb" in preview and "--keep-loaded" in preview
    assert "--bench" not in preview and "MODEL" not in preview


def test_tune_all_previews_and_applies_across_gguf_and_mlx_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities
    from drove.model_config import ModelConfig, load_model_config, save_model_config

    models_dir = tmp_path / "models"
    moe_dir = models_dir / "moe-model"
    moe_dir.mkdir(parents=True)
    moe_primary = moe_dir / "moe.gguf"
    moe_primary.write_bytes(b"GGUF")

    mlx_dir = models_dir / "mlx-model"
    mlx_dir.mkdir(parents=True)
    mlx_primary = mlx_dir / "model.mlx"
    mlx_primary.write_bytes(b"")
    (mlx_dir / "weights.safetensors").write_bytes(b"\x00" * 16)

    (mlx_dir / "config.json").write_text('{"text_config":{"max_position_embeddings":8192}}')

    tts_dir = models_dir / "kokoro"
    tts_dir.mkdir(parents=True)
    tts_primary = tts_dir / "kokoro.tts"
    tts_primary.write_bytes(b"")
    save_model_config(tts_primary, ModelConfig(backend="tts", tts_engine="kokoro"))

    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)

    mac_24 = HardwareProfile(
        os_name="Darwin", arch="arm64", total_memory_bytes=24 * GIB, gpu_backend="metal"
    )
    moe_profile = GGUFModelProfile(
        metadata=ModelMetadata(
            architecture="qwen4exp", expert_count=256, has_ple=True, context_length=131072
        ),
        total_bytes=35 * GIB,
        ple_bytes=20 * GIB,
        has_ple=True,
    )
    caps = LlamaServerCapabilities(lazy_mode=True, probed=True)
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: mac_24)
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: moe_profile)
    monkeypatch.setattr("drove.cli.doctor.detect_llama_capabilities", lambda _bin: caps)
    monkeypatch.setattr("drove.cli.doctor.estimate_primary_memory", lambda *_a: 14 * GIB)

    # Validation errors on incompatible flag combinations
    both = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe-model", "--all"])
    assert both.exit_code == 1
    keep = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "--all", "--keep-loaded"])
    assert keep.exit_code == 1

    preview = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "--all"])
    assert preview.exit_code == 0, preview.output
    assert "Recommended updates for 2 of 2 tunable model(s) (1 speech model(s) skipped)" in (
        " ".join(preview.output.split())
    )
    assert load_model_config(moe_primary).lazy_mode is None
    assert load_model_config(mlx_primary).mlx_kv_bits is None
    assert load_model_config(mlx_primary).ctx_size is None

    applied = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "--all", "--apply"])
    assert applied.exit_code == 0, applied.output
    assert load_model_config(moe_primary).lazy_mode == "on"
    assert load_model_config(mlx_primary).mlx_kv_bits == 8
    # The GGUF has no room for a pinned window. The MLX cache fits 1K tokens.
    assert load_model_config(moe_primary).ctx_size is None
    assert load_model_config(mlx_primary).ctx_size == 1024

    # Idempotency: re-running --all --apply finds 0 pending changes and does not rewrite mtimes.
    moe_sidecar = moe_primary.with_suffix(".toml")
    mlx_sidecar = mlx_primary.with_suffix(".toml")
    moe_mtime = moe_sidecar.stat().st_mtime_ns
    mlx_mtime = mlx_sidecar.stat().st_mtime_ns
    again = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "--all", "--apply"])
    assert again.exit_code == 0, again.output
    assert "Updated 0 of 2 tunable model(s)" in " ".join(again.output.split())
    assert moe_sidecar.stat().st_mtime_ns == moe_mtime
    assert mlx_sidecar.stat().st_mtime_ns == mlx_mtime


def test_tune_model_clears_stale_moe_cache_and_override_tensor_on_strategy_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities
    from drove.model_config import ModelConfig, load_model_config, save_model_config

    models_dir = tmp_path / "models"
    model_dir = models_dir / "moe"
    model_dir.mkdir(parents=True)
    primary = model_dir / "moe.gguf"
    primary.write_bytes(b"GGUF")
    # Prior sidecar tuned for a build with --cpu-moe + --moe-cache-mib + --override-tensor.
    save_model_config(
        primary,
        ModelConfig(
            cpu_moe=True,
            moe_cache_mib=3072,
            moe_cache_cpu_share=0.5,
            override_tensor=["per_layer_token_embd=CPU"],
        ),
    )

    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)

    rtx_4090 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * GIB,
        perf_cores=12,
        gpu_backend="cuda",
        gpu_vram_bytes=24 * GIB,
        gpu_count=1,
    )
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen4exp", block_count=40, expert_count=256),
        total_bytes=32 * GIB,
        ple_bytes=10 * GIB,
        has_ple=True,
        expert_bytes=20 * GIB,
    )
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: rtx_4090)
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: profile)

    # 1. Switch to upstream --n-cpu-moe (no --moe-cache-mib): clears cpu_moe & moe_cache_*.
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities",
        lambda _bin: LlamaServerCapabilities(
            cpu_moe=True, n_cpu_moe=True, override_tensor=True, probed=True
        ),
    )
    res_partial = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe", "--apply"])
    assert res_partial.exit_code == 0, res_partial.output
    partial_cfg = load_model_config(primary)
    assert partial_cfg.n_cpu_moe is not None and partial_cfg.n_cpu_moe > 0
    assert partial_cfg.cpu_moe is None
    assert partial_cfg.moe_cache_mib is None
    assert partial_cfg.moe_cache_cpu_share is None

    # 2. Switch to a build with only --fit: clears override_tensor so --fit can size layers.
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities",
        lambda _bin: LlamaServerCapabilities(fit=True, override_tensor=True, probed=True),
    )
    res_fit = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe", "--apply"])
    assert res_fit.exit_code == 0, res_fit.output
    fit_cfg = load_model_config(primary)
    assert fit_cfg.fit == "on"
    assert fit_cfg.override_tensor is None
    assert fit_cfg.n_cpu_moe is None


def test_models_config_displays_all_llama_server_and_auto_tune_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities

    models_dir = tmp_path / "models"
    model_dir = models_dir / "moe"
    model_dir.mkdir(parents=True)
    primary = model_dir / "moe.gguf"
    primary.write_bytes(b"GGUF")

    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)
    set_config_value("auto_tune", True, cfg_path)
    set_config_value("llama_server.batch_size", 4096, cfg_path)

    rtx_4070 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=32 * GIB,
        perf_cores=8,
        gpu_backend="cuda",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen3moe", block_count=48, expert_count=128),
        total_bytes=int(17.3 * GIB),
        expert_bytes=int(16.3 * GIB),
    )
    caps = LlamaServerCapabilities(cpu_moe=True, moe_cache_mib=True, probed=True)
    monkeypatch.setattr("drove.cli.models.detect_hardware", lambda _bin: rtx_4070)
    monkeypatch.setattr("drove.cli.models.inspect_gguf_model", lambda *_a, **_kw: profile)
    monkeypatch.setattr("drove.cli.models.detect_llama_capabilities", lambda _bin: caps)

    res = CliRunner().invoke(app, ["-c", str(cfg_path), "models", "config", "moe"])
    assert res.exit_code == 0, res.output
    flat = " ".join(res.stdout.replace("│", " ").split())
    assert "batch_size 4096 config.toml" in flat
    assert "cache_reuse 256 auto_tune" in flat
    assert "cpu_moe True auto_tune" in flat
    assert "moe_cache_mib 5120 auto_tune" in flat

    # Raw extra_args overrides (including --flag=value) show up with SOURCE = extra_args.
    from drove.model_config import ModelConfig, save_model_config

    save_model_config(primary, ModelConfig(extra_args=["--flash-attn=off"]))
    res_extra = CliRunner().invoke(app, ["-c", str(cfg_path), "models", "config", "moe"])
    assert res_extra.exit_code == 0, res_extra.output
    flat_extra = " ".join(res_extra.stdout.replace("│", " ").split())
    assert "flash_attn off extra_args" in flat_extra
    assert "cache_type_v" not in flat_extra

    # Companion paths escaping models_dir fail drove tune cleanly, while drove models config
    # still renders the table so the user can inspect and fix the offending sidecar key.
    outside_ple = tmp_path / "outside-engram.gguf"
    outside_ple.write_bytes(b"\x00" * 64)
    save_model_config(primary, ModelConfig(ple=["../../outside-engram.gguf"]))
    res_bad_tune = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "moe"])
    assert res_bad_tune.exit_code == 1
    assert "resolves outside" in res_bad_tune.output

    res_inspect_bad = CliRunner().invoke(app, ["-c", str(cfg_path), "models", "config", "moe"])
    assert res_inspect_bad.exit_code == 0, res_inspect_bad.output
    assert "../../outside-engram.gguf" in res_inspect_bad.stdout


@pytest.mark.parametrize("shadowed", [False, True])
def test_tune_model_does_not_write_fit_beside_a_host_wide_tensor_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shadowed: bool
) -> None:
    from drove.config import set_config_value
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities
    from drove.model_config import load_model_config

    models_dir = tmp_path / "models"
    model_dir = models_dir / "dense-14b"
    model_dir.mkdir(parents=True)
    primary = model_dir / "dense-14b.gguf"
    primary.write_bytes(b"GGUF")
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)
    if shadowed:
        # The sidecar shadows the host cpu_moe today; clearing it for fit would expose it.
        (models_dir / "_global.toml").write_text("cpu_moe = true\n")
        primary.with_suffix(".toml").write_text("cpu_moe = false\n")
    else:
        (models_dir / "_global.toml").write_text('override_tensor = ["blk\\\\.0\\\\.=CPU"]\n')

    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=32 * GIB,
        perf_cores=8,
        gpu_backend="cuda",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    # A dense model larger than VRAM: on its own, tune recommends fit = "on".
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen3", block_count=40), total_bytes=10 * GIB
    )
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: hw)
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: profile)
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities",
        lambda _bin: LlamaServerCapabilities(fit=True, override_tensor=True),
    )

    result = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "dense-14b", "--apply"])
    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    if shadowed:
        assert "_global.toml sets cpu_moe = True; fit not written alongside it." in output
    else:
        assert "fit not written alongside a tensor override" in output
    sidecar = load_model_config(primary)
    assert sidecar.fit is None
    if shadowed:
        assert sidecar.cpu_moe is False


def test_tune_all_reports_failures_but_still_tunes_the_other_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import set_config_value
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities
    from drove.model_config import load_model_config

    models_dir = tmp_path / "models"
    good = models_dir / "good" / "good.gguf"
    bad = models_dir / "bad" / "bad.gguf"
    for path in (good, bad):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"GGUF")
    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)

    mac_24 = HardwareProfile(
        os_name="Darwin", arch="arm64", total_memory_bytes=24 * GIB, gpu_backend="metal"
    )
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen4exp", expert_count=256, has_ple=True),
        total_bytes=35 * GIB,
        ple_bytes=20 * GIB,
        has_ple=True,
    )

    def fake_inspect(path: Path, **_kw: object) -> GGUFModelProfile | None:
        return None if path == bad else profile

    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin: mac_24)
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", fake_inspect)
    monkeypatch.setattr(
        "drove.cli.doctor.detect_llama_capabilities",
        lambda _bin: LlamaServerCapabilities(lazy_mode=True, probed=True),
    )

    result = CliRunner().invoke(app, ["-c", str(cfg_path), "tune", "--all", "--apply"])
    assert result.exit_code == 1
    output = " ".join(result.output.split())
    assert "Updated 1 of 2 tunable model(s)" in output
    assert "1 model(s) could not be tuned" in output
    assert load_model_config(good).lazy_mode == "on"
    assert not bad.with_suffix(".toml").exists()


@pytest.fixture
def clef_tune(tmp_path, monkeypatch):
    from drove.gguf import GGUFModelProfile, ModelMetadata

    root = tmp_path / "models" / "decision"
    root.mkdir(parents=True)
    (root / "model.gguf").touch()
    sidecar = root / "model.toml"
    sidecar.write_text(
        'backend = "clef"\nctx_size = 1024\nn_gpu_layers = 12\n[download]\nrepo_id = "test/clef"\n'
    )
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'models_dir = "{root.parent}"\n')
    binary = tmp_path / "patched"
    binary.write_text("""#!/bin/sh
case "$1" in
--help) echo '--fit --fit-target';;
--list-devices) echo 'Available devices:'; echo '  CUDA0: RTX (10240 MiB, 9216 MiB free)';;
*) exit 1;;
esac
""")
    binary.chmod(0o755)
    monkeypatch.setenv("DROVE_CLEF_LLAMA_SERVER_BIN", str(binary))
    monkeypatch.setattr(
        "drove.cli.doctor.inspect_gguf_model",
        lambda *a, **kw: GGUFModelProfile(ModelMetadata(), 36 * GIB),
    )

    def tune(*args):
        return CliRunner().invoke(app, ["-c", str(cfg), "tune", *args])

    return tune, sidecar, binary


def test_clef_tuning_and_batch(clef_tune):
    import tomllib

    tune, sidecar, _ = clef_tune
    original = sidecar.read_bytes()
    result = tune("decision")
    assert result.exit_code == 0, result.output
    assert "7.5 GiB" in result.output and "28.5 GiB" in result.output
    assert sidecar.read_bytes() == original
    result = tune("--all", "--apply", "--kv-quant")
    assert result.exit_code == 0, result.output
    assert "Updated 1 of 1" in result.output
    assert tomllib.loads(sidecar.read_text()) == dict(
        backend="clef",
        ctx_size=1024,
        fit="on",
        fit_target="1536",
        download={"repo_id": "test/clef"},
    )
    assert "Already tuned" in tune("decision", "--apply").output


def test_clef_tune_probe_failure_and_cpu(clef_tune):
    tune, sidecar, binary = clef_tune
    original = sidecar.read_bytes()
    binary.write_text("#!/bin/sh\nexit 1\n")
    assert tune("--all", "--apply").exit_code == 1
    assert sidecar.read_bytes() == original
    binary.write_text(
        "#!/bin/sh\necho 'failed to initialize CUDA' >&2\necho 'Available devices:'\n"
    )
    assert tune("decision", "--apply").exit_code == 1
    assert sidecar.read_bytes() == original
    assert "10.0 GiB" in tune("decision", "--vram", "10GiB").output
    binary.write_text("#!/bin/sh\necho 'Available devices:'\n")
    assert tune("decision", "--apply").exit_code == 0
    assert "n_gpu_layers = 0" in sidecar.read_text()


def test_clef_tune_respects_global_placement_and_margin(clef_tune):
    tune, sidecar, _ = clef_tune
    original = sidecar.read_bytes()
    defaults = sidecar.parent.parent / "_global.toml"
    defaults.write_text("n_gpu_layers = 4\n")
    assert "Keeping explicit" in tune("decision", "--apply").output
    assert sidecar.read_bytes() == original
    defaults.write_text('fit_target = "2048"\n')
    result = tune("decision", "--apply")
    assert "7.0 GiB" in result.output
    assert "fit_target" not in sidecar.read_text()


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["--device", "CUDA1"], 9216),
        (["--split-mode=none", "--main-gpu", "1"], 9216),
        (["-dev", "CUDA1,CUDA0", "-sm", "none"], 9216),
        (["-sm", "row", "-mg", "1"], 9216),
        (["-ts", "0,1"], 9216),
        (["-ts", "1,1"], 68608),
        (["-ts", "nan,1"], None),
        (["--device", "CUDA1,CUDA1"], None),
        (["--device", "CUDA2"], None),
        (["--device", "none"], 131072),
        (["-sm", "none", "-mg", "2"], None),
        ([], 131072),
    ],
)
def test_tune_uses_only_selected_gpu_memory(
    context_model: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    expected: int | None,
) -> None:
    from drove.hardware import HardwareProfile
    from drove.model_config import ModelConfig, load_model_config, save_model_config
    from tests.test_hardware import _fake_list_devices

    cfg, primary = context_model
    hw = HardwareProfile("Linux", "x86_64", 64 * GIB, gpu_vram_bytes=32 * GIB, gpu_count=2)
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _: hw)
    _fake_list_devices(
        monkeypatch,
        "Available devices:\n  CUDA0: Large (24576 MiB, 1000 MiB free)\n"
        "  CUDA1: Small (8192 MiB, 8000 MiB free)\n",
    )
    with primary.open("ab") as stream:
        stream.truncate(6 * GIB)
    save_model_config(primary, ModelConfig(extra_args=flags))
    result = CliRunner().invoke(app, ["-c", str(cfg), "tune", "chat", "--apply"])
    assert result.exit_code == 0, result.output
    assert load_model_config(primary).ctx_size == expected


@pytest.mark.parametrize(
    ("primary_gib", "draft_layers", "expected"),
    [(6, -1, None), (4, None, 8192), (4, 0, 25600)],
)
def test_tune_accounts_for_draft_weights_and_cache(
    context_model: tuple[Path, Path],
    primary_gib: int,
    draft_layers: int | None,
    expected: int | None,
) -> None:
    from drove.model_config import ModelConfig, load_model_config, save_model_config

    cfg, primary = context_model
    draft = primary.parent.parent / "draft" / "draft.gguf"
    draft.parent.mkdir()
    draft.write_bytes(primary.read_bytes())
    with draft.open("ab") as stream:
        stream.truncate((2 if primary_gib == 6 else 1) * GIB)
    with primary.open("ab") as stream:
        stream.truncate(primary_gib * GIB)
    save_model_config(primary, ModelConfig(model_draft="draft", n_gpu_layers_draft=draft_layers))
    result = CliRunner().invoke(app, ["-c", str(cfg), "tune", "chat", "--vram", "8GiB", "--apply"])
    assert result.exit_code == 0, result.output
    saved = load_model_config(primary)
    assert saved.ctx_size == expected
    assert saved.model_draft == "draft"


def test_unresolved_draft_clears_only_generated_context(context_model: tuple[Path, Path]) -> None:
    from drove.model_config import load_model_config, set_model_config_key

    cfg, primary = context_model
    runner = CliRunner()
    args = ["-c", str(cfg), "tune", "chat", "--apply"]
    assert runner.invoke(app, args).exit_code == 0
    assert load_model_config(primary).ctx_size == 131072
    (primary.parent.parent / "_global.toml").write_text('model_draft = "missing"')
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert load_model_config(primary).ctx_size is None
    set_model_config_key(primary, "ctx_size", "4096")
    assert runner.invoke(app, args).exit_code == 0
    assert load_model_config(primary).ctx_size == 4096


def test_mlx_draft_needs_two_unquantized_caches(context_model: tuple[Path, Path]) -> None:
    from drove.model_config import load_model_config

    cfg, primary = context_model
    models = primary.parent.parent
    for name, size in (("mlx", 9), ("draft", 4)):
        directory = models / name
        directory.mkdir()
        (directory / "model.mlx").touch()
        (directory / "config.json").write_text(
            '{"max_position_embeddings":131072,"num_hidden_layers":32,'
            '"num_key_value_heads":8,"head_dim":128}'
        )
        with (directory / "weights.safetensors").open("wb") as stream:
            stream.truncate(size * GIB)
    (models / "_global.toml").write_text('model_draft = "draft"\nmlx_kv_bits = 4')
    args = ["-c", str(cfg), "tune", "mlx", "--platform", "macos", "--memory", "24GiB", "--apply"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    # 90% of a 16 GiB Metal ceiling less 13 GiB of weights, at 256 KiB/token.
    assert load_model_config(models / "mlx" / "model.mlx").ctx_size == 5120
