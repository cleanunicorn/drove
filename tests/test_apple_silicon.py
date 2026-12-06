"""Tests for Apple Silicon 128 GB tuning, speculative decoding, MPS/CoreML, and launchd."""

from __future__ import annotations

import plistlib
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from drove.cli import app
from drove.config import Config, load_config, write_default_config
from drove.hardware import (
    HardwareProfile,
    _detect_amd_rocm_gpus,
    _detect_linux_cpu,
    _detect_nvidia_gpus,
    detect_hardware,
    parse_cpulist,
)
from drove.launchd import LAUNCHD_LABEL, build_launchd_plist, write_launchd_plist
from drove.model_config import ModelConfig, set_model_config_key
from drove.server_manager import ServerManager, _estimate_model_memory
from drove.workers.asr import OnnxAsrEngine, select_onnx_providers
from drove.workers.tts_runtime import engines as tts_engines
from drove.workers.tts_runtime.worker import resolve_tts_device

GIB = 1024**3


def _isolated_config(tmp_path: Path, **kwargs: object) -> Config:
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


# ── HardwareProfile heuristics ───────────────────────────────────────────────


def test_mac_studio_128gb_default_wired_budget() -> None:
    hw = mac_studio_128gb()
    assert hw.is_macos is True
    assert hw.is_apple_silicon is True
    # 75% of 128 GiB = 96 GiB Metal default wired limit
    assert hw.effective_gpu_budget_bytes == 96 * GIB
    # 90% of 96 GiB = 86 GiB resident weight budget
    assert hw.recommended_max_memory == "86GiB"
    assert hw.recommended_cache_ram_mb == 32768
    # Suggests unlocking ~90% (116 GiB = 117964 MiB, leaving >=12 GiB for macOS)
    assert hw.recommended_wired_limit_mb == 117964

    llama = hw.recommended_llama_defaults()
    assert llama == {
        "n_gpu_layers": -1,
        "flash_attn": "on",
        "cache_reuse": 256,
        "batch_size": 2048,
        "ubatch_size": 512,
        "no_warmup": True,
        "threads": 12,
        "cache_ram": 32768,
    }


def test_mac_studio_128gb_with_raised_wired_limit() -> None:
    hw = mac_studio_128gb(wired_limit_mb=117964)
    assert hw.effective_gpu_budget_bytes == 117964 * 1024**2
    assert hw.recommended_max_memory == "103GiB"
    # Already >= 88% of 128 GiB, so no further sysctl hint is needed
    assert hw.recommended_wired_limit_mb is None


def test_unknown_platform_emits_no_overrides() -> None:
    hw = HardwareProfile(os_name="FreeBSD", arch="x86_64", total_memory_bytes=32 * GIB)
    assert hw.is_apple_silicon is False
    assert hw.is_tunable is False
    assert hw.recommended_max_memory == "0"
    assert hw.recommended_llama_defaults() == {}
    assert hw.recommended_config_overrides() == {}


def test_linux_cuda_workstation_auto_tuning() -> None:
    # 64 GiB host RAM + 24 GiB RTX 4090 + 12 physical / 24 logical cores
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * GIB,
        chip_brand="AMD Ryzen 9 7900X",
        perf_cores=12,
        logical_cpus=24,
        gpu_backend="cuda",
        gpu_name="NVIDIA GeForce RTX 4090",
        gpu_vram_bytes=24 * GIB,
        gpu_count=1,
    )
    assert hw.is_linux is True
    assert hw.is_tunable is True
    assert hw.has_gpu is True
    # 90% of 24 GiB VRAM = 21 GiB model weight budget
    assert hw.recommended_max_memory == "21GiB"
    # --cache-ram uses 64 GiB host RAM → 16384 MiB
    assert hw.recommended_cache_ram_mb == 16384
    assert hw.recommended_llama_defaults() == {
        "n_gpu_layers": -1,
        "flash_attn": "on",
        "cache_reuse": 256,
        "no_warmup": True,
        "batch_size": 2048,
        "ubatch_size": 512,
        "threads": 12,
        "cache_ram": 16384,
    }


def test_linux_small_vram_gpu_keeps_single_model_cap_but_tunes_host_cache() -> None:
    # 10 GiB RTX 3080 (<16 GiB threshold) + 60 GiB host RAM
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=60 * GIB,
        perf_cores=12,
        gpu_backend="cuda",
        gpu_name="NVIDIA GeForce RTX 3080",
        gpu_vram_bytes=10 * GIB,
        gpu_count=1,
    )
    # Avoids lifting max_loaded_models on small VRAM cards, while still tuning llama_server
    assert hw.recommended_max_memory == "0"
    assert "max_loaded_models" not in hw.recommended_config_overrides()
    assert hw.recommended_llama_defaults()["cache_ram"] == 16384
    assert hw.recommended_llama_defaults()["batch_size"] == 2048


def test_linux_cpu_only_high_ram_server_budget() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * GIB,
        perf_cores=16,
    )
    assert hw.has_gpu is False
    # 80% of 64 GiB RAM = 51 GiB
    assert hw.recommended_max_memory == "51GiB"
    llama = hw.recommended_llama_defaults()
    assert llama["threads"] == 16
    assert llama["flash_attn"] == "on"
    assert llama["cache_ram"] == 16384
    # CPU-only omits GPU micro-batch overrides
    assert "batch_size" not in llama


def test_linux_hybrid_cpu_topology_counts_physical_p_cores_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert parse_cpulist("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]

    sysfs = tmp_path / "sys"
    (sysfs / "devices" / "cpu_core").mkdir(parents=True)
    (sysfs / "devices" / "cpu_atom").mkdir(parents=True)
    # 4 physical P-cores with SMT (8 logical CPUs: 0-7) + 4 E-cores (8-11)
    (sysfs / "devices" / "cpu_core" / "cpus").write_text("0-7\n")
    (sysfs / "devices" / "cpu_atom" / "cpus").write_text("8-11\n")
    for cpu in range(8):
        topo = sysfs / "devices" / "system" / "cpu" / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "core_id").write_text(f"{cpu // 2}\n")
        (topo / "physical_package_id").write_text("0\n")
    for cpu in range(8, 12):
        topo = sysfs / "devices" / "system" / "cpu" / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "core_id").write_text(f"{cpu}\n")
        (topo / "physical_package_id").write_text("0\n")

    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("model name\t: Intel(R) Core(TM) i9-14900K\n")

    monkeypatch.setattr(
        "drove.hardware.os.sched_getaffinity", lambda _: {1, 2, 3, 5, 6, 8, 9}, raising=False
    )
    brand, perf, eff, _, preferred = _detect_linux_cpu(sysfs_root=sysfs, proc_cpuinfo=cpuinfo)
    assert preferred == (1, 2, 5, 6)
    assert brand == "Intel(R) Core(TM) i9-14900K"
    assert perf == 4
    assert eff == 4


def test_linux_nvidia_smi_and_nvml_mismatch_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("drove.hardware.shutil.which", lambda _: "/usr/bin/nvidia-smi")

    # Multi-GPU success
    monkeypatch.setattr(
        "drove.hardware.subprocess.run",
        lambda *a, **kw: SimpleNamespace(
            returncode=0,
            stdout="NVIDIA RTX A6000, 49140\nNVIDIA RTX A6000, 49140\n",
            stderr="",
        ),
    )
    name, vram, count, warn = _detect_nvidia_gpus()
    assert name == "2x NVIDIA RTX A6000"
    assert vram == 2 * 49140 * 1024**2
    assert count == 2
    assert warn is None

    # NVML driver/library mismatch warning
    monkeypatch.setattr(
        "drove.hardware.subprocess.run",
        lambda *a, **kw: SimpleNamespace(
            returncode=18,
            stdout="Failed to initialize NVML: Driver/library version mismatch\n",
            stderr="",
        ),
    )
    name, vram, count, warn = _detect_nvidia_gpus()
    assert count == 0
    assert warn is not None and "driver/library version mismatch" in warn.lower()


def test_linux_amd_rocm_sysfs_detection(tmp_path: Path) -> None:
    drm = tmp_path / "drm"
    # card0: tiny 512 MiB iGPU carveout (ignored); card1: 24 GiB RX 7900 XTX; card1-DP-1: connector
    for folder, vendor, vram_bytes, product in [
        ("card0", "0x1002", 512 * 1024**2, "AMD Radeon Graphics"),
        ("card1", "0x1002", 24 * GIB, "AMD Radeon RX 7900 XTX"),
        ("card1-DP-1", "0x1002", 24 * GIB, "Connector"),
    ]:
        dev = drm / folder / "device"
        dev.mkdir(parents=True)
        (dev / "vendor").write_text(vendor)
        (dev / "mem_info_vram_total").write_text(str(vram_bytes))
        (dev / "product_name").write_text(product)

    name, vram, count = _detect_amd_rocm_gpus(drm_root=drm)
    assert name == "AMD Radeon RX 7900 XTX"
    assert vram == 24 * GIB
    assert count == 1


def test_detect_hardware_reads_darwin_sysctl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("drove.hardware.platform.system", lambda: "Darwin")
    monkeypatch.setattr("drove.hardware.platform.machine", lambda: "arm64")
    values = {
        "hw.memsize": str(128 * GIB),
        "machdep.cpu.brand_string": "Apple M3 Ultra",
        "hw.perflevel0.physicalcpu": "24",
        "hw.perflevel1.physicalcpu": "8",
        "iogpu.wired_limit_mb": "0",
    }
    monkeypatch.setattr("drove.hardware._sysctl_str", lambda key: values.get(key))

    hw = detect_hardware()
    assert hw.is_apple_silicon is True
    assert hw.chip_brand == "Apple M3 Ultra"
    assert hw.total_memory_bytes == 128 * GIB
    assert hw.perf_cores == 24
    assert hw.eff_cores == 8


# ── ServerManager Apple Silicon auto-tuning & multi-model residency ──────────


def test_server_manager_auto_tunes_llama_args_on_mac_studio(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model = models_dir / "qwen.gguf"
    model.write_bytes(b"x" * 1024)

    # Auto-tuning is opt-in: the default config adds no hardware flags.
    default_mgr = ServerManager(
        _isolated_config(tmp_path, models_dir=models_dir, prompt_cache=False),
        hardware=mac_studio_128gb(),
    )
    default_args = default_mgr._build_args(model, ModelConfig(), 8081)
    for flag in ("--flash-attn", "--cache-reuse", "--cache-ram", "--batch-size", "--no-warmup"):
        assert flag not in default_args

    config = _isolated_config(tmp_path, models_dir=models_dir, prompt_cache=False, auto_tune=True)
    manager = ServerManager(config, hardware=mac_studio_128gb())
    args = manager._build_args(model, ModelConfig(), 8081)

    assert args[args.index("--flash-attn") + 1] == "on"
    assert args[args.index("--cache-reuse") + 1] == "256"
    assert args[args.index("--cache-ram") + 1] == "32768"
    assert args[args.index("--batch-size") + 1] == "2048"
    assert args[args.index("--ubatch-size") + 1] == "512"
    assert args[args.index("--threads") + 1] == "12"
    assert "--no-warmup" in args

    # Per-model sidecar overrides win cleanly over hardware defaults
    override = ModelConfig(flash_attn="off", threads=8, cache_reuse=512)
    overridden_args = manager._build_args(model, override, 8081)
    assert overridden_args[overridden_args.index("--flash-attn") + 1] == "off"
    assert overridden_args[overridden_args.index("--threads") + 1] == "8"
    assert overridden_args[overridden_args.index("--cache-reuse") + 1] == "512"


def test_server_manager_lifts_single_model_cap_on_mac_studio_unless_explicit(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    hw = mac_studio_128gb()

    # Default (auto_tune off) keeps the single-model cap even on a Mac Studio
    default_mgr = ServerManager(_isolated_config(tmp_path, models_dir=models_dir), hardware=hw)
    assert default_mgr._effective_eviction_limits() == (1, 0, "0")

    # auto_tune with unset limits → multi-model residency bounded by 86 GiB Metal budget
    auto_mgr = ServerManager(
        _isolated_config(tmp_path, models_dir=models_dir, auto_tune=True), hardware=hw
    )
    assert auto_mgr._effective_eviction_limits() == (0, 86 * GIB, "86GiB")

    # Explicit max_loaded_models in config wins over auto_tune
    explicit_mgr = ServerManager(
        _isolated_config(tmp_path, models_dir=models_dir, max_loaded_models=2, auto_tune=True),
        hardware=hw,
    )
    assert explicit_mgr._effective_eviction_limits() == (2, 0, "0")

    # auto_tune=False restores single-model default
    untuned_mgr = ServerManager(
        _isolated_config(tmp_path, models_dir=models_dir, auto_tune=False), hardware=hw
    )
    assert untuned_mgr._effective_eviction_limits() == (1, 0, "0")


def test_idle_timeout_zero_keeps_model_loaded(tmp_path: Path) -> None:
    config = _isolated_config(tmp_path, models_dir=tmp_path / "models", idle_timeout_seconds=0)
    manager = ServerManager(config)
    model = tmp_path / "models" / "m.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")

    proc = MagicMock(returncode=None, stderr=None)
    from drove.server_manager import _ModelInstance

    inst = _ModelInstance("m", proc, 9001, model, manager._get_config_mtimes(model))
    inst.last_request_time -= 999_999
    assert manager._idle_stop_reason(inst) is None

    # Config edits still trigger a reload when idle
    model.with_suffix(".toml").write_text("ctx_size = 8192\n")
    assert manager._idle_stop_reason(inst) == "config"


# ── Speculative decoding (draft models + n-gram lookup) ──────────────────────


def test_speculative_decoding_resolves_store_draft_and_counts_memory(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    target = models_dir / "big.gguf"
    target.write_bytes(b"t" * 1000)
    draft_dir = models_dir / "org" / "draft"
    draft_dir.mkdir(parents=True)
    draft = draft_dir / "small.gguf"
    draft.write_bytes(b"d" * 250)

    cfg = set_model_config_key(target, "model_draft", "org/draft")
    cfg = set_model_config_key(target, "draft_max", "16")
    cfg = set_model_config_key(target, "draft_min", "2")
    cfg = set_model_config_key(target, "draft_p_min", "0.75")

    assert _estimate_model_memory(target, cfg, models_dir) == 1250

    manager = ServerManager(
        _isolated_config(tmp_path, models_dir=models_dir, auto_tune=False, prompt_cache=False),
        hardware=HardwareProfile("FreeBSD", "x86_64", 32 * GIB),
    )
    args = manager._build_args(target, cfg, 8090)
    assert args[args.index("--model-draft") + 1] == str(draft)
    # Offloads draft layers to GPU automatically when target uses GPU offload
    assert args[args.index("--gpu-layers-draft") + 1] == "-1"
    assert args[args.index("--spec-draft-n-max") + 1] == "16"
    assert args[args.index("--spec-draft-n-min") + 1] == "2"
    assert args[args.index("--spec-draft-p-min") + 1] == "0.75"


def test_speculative_decoding_ngram_lookup_flags(tmp_path: Path) -> None:
    model = tmp_path / "coder.gguf"
    model.write_bytes(b"x")
    cfg = set_model_config_key(model, "spec_type", "ngram-simple")
    cfg = set_model_config_key(model, "spec_ngram_size_n", "12")
    cfg = set_model_config_key(model, "spec_ngram_size_m", "48")
    args = cfg.to_llama_args()
    assert args[args.index("--spec-type") + 1] == "ngram-simple"
    assert args[args.index("--spec-ngram-simple-size-n") + 1] == "12"
    assert args[args.index("--spec-ngram-simple-size-m") + 1] == "48"

    with pytest.raises(ValueError):
        set_model_config_key(model, "spec_type", "invalid-spec")


def test_speculative_ngram_mod_flags() -> None:
    config = ModelConfig(spec_type="ngram-mod", draft_min=16, draft_max=32, spec_ngram_size_n=12)
    args = config.to_llama_args()
    assert args[args.index("--spec-ngram-mod-n-min") + 1] == "16"
    assert args[args.index("--spec-ngram-mod-n-max") + 1] == "32"
    assert args[args.index("--spec-ngram-mod-n-match") + 1] == "12"


def test_speculative_draft_context_override_is_rejected() -> None:
    with pytest.raises(ValueError, match="ctx_size_draft"):
        ModelConfig(ctx_size_draft=4096).to_llama_args()


def test_linux_auto_tune_pins_selected_physical_cpus(tmp_path: Path) -> None:
    hardware = HardwareProfile("Linux", "x86_64", 32 * GIB, perf_cores=2, preferred_cpus=(2, 5))
    manager = ServerManager(_isolated_config(tmp_path, auto_tune=True), hardware=hardware)
    args = manager._build_args(tmp_path / "model.gguf", ModelConfig(), 8081)
    assert args[args.index("--cpu-mask") + 1] == "0x24"
    assert args[args.index("--cpu-strict") + 1] == "1"
    assert args[args.index("--threads") + 1] == "2"


def test_speculative_draft_rejects_outside_models_dir(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    outside = tmp_path / "secret.gguf"
    outside.write_bytes(b"s")
    target = models_dir / "big.gguf"
    target.write_bytes(b"t")
    target.with_suffix(".toml").write_text(f'model_draft = "{outside}"\n')

    manager = ServerManager(_isolated_config(tmp_path, models_dir=models_dir, auto_tune=False))
    with pytest.raises(ValueError, match="Draft model"):
        manager._prepare_start("big")


# ── macOS MPS TTS & CoreML ASR acceleration ──────────────────────────────────


def test_resolve_tts_device_prefers_cuda_then_mps_then_cpu() -> None:
    cuda_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    mps_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    cpu_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )

    assert resolve_tts_device("auto", cuda_torch) == "cuda"
    assert resolve_tts_device("auto", mps_torch) == "mps"
    assert resolve_tts_device("auto", cpu_torch) == "cpu"
    assert resolve_tts_device("cpu", mps_torch) == "cpu"


def test_tts_synthesize_recovers_from_mps_oom(monkeypatch: pytest.MonkeyPatch) -> None:
    emptied: list[bool] = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            OutOfMemoryError=MemoryError,
            empty_cache=lambda: None,
        ),
        mps=SimpleNamespace(empty_cache=lambda: emptied.append(True)),
    )
    monkeypatch.setattr(
        tts_engines,
        "import_module",
        lambda name: fake_torch if name == "torch" else None,
    )

    engine = SimpleNamespace(chunk_limit=600)
    calls: list[int] = []

    def synth(group: str) -> list[str]:
        calls.append(len(group))
        if len(group) > 300:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 96.00 GB)")
        return [group]

    long_text = "Sentence one is fairly long. " * 16
    chunks = list(tts_engines._synthesize(engine, long_text, synth))
    assert emptied == [True]
    assert engine.chunk_limit == 300
    # The failed 600-char group was re-split, not duplicated or dropped: every
    # sentence comes out exactly once, in order, in chunks under the new limit.
    assert calls[0] > 300
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert " ".join(chunks).split() == long_text.split()


def test_tts_synthesize_reraises_non_oom_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    emptied: list[bool] = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=lambda: None),
        mps=SimpleNamespace(empty_cache=lambda: emptied.append(True)),
    )
    monkeypatch.setattr(
        tts_engines,
        "import_module",
        lambda name: fake_torch if name == "torch" else None,
    )
    engine = SimpleNamespace(chunk_limit=600)

    def synth(group: str) -> list[str]:
        raise RuntimeError("Expected all tensors to be on the same device")

    with pytest.raises(RuntimeError, match="same device"):
        list(tts_engines._synthesize(engine, "One sentence. Another sentence.", synth))
    assert engine.chunk_limit == 600
    assert emptied == []


def test_select_onnx_providers_prefers_coreml_on_macos() -> None:
    apple_avail = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers("auto", apple_avail) == [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_onnx_providers("coreml", apple_avail) == [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_onnx_providers("cpu", apple_avail) == ["CPUExecutionProvider"]
    assert select_onnx_providers("coreml", ["CPUExecutionProvider"]) == ["CPUExecutionProvider"]


def test_onnx_asr_engine_falls_back_to_cpu_when_coreml_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_load_model(
        model_type: str,
        model_dir: str,
        quantization: str | None = None,
        providers: list[str] | None = None,
    ) -> object:
        calls.append(list(providers or []))
        if providers and "CoreMLExecutionProvider" in providers:
            raise RuntimeError("CoreML partition compile error")
        return SimpleNamespace(recognize=lambda wav: "ok")

    fake_onnx_asr = SimpleNamespace(load_model=fake_load_model)
    monkeypatch.setitem(__import__("sys").modules, "onnx_asr", fake_onnx_asr)
    monkeypatch.setattr(
        "drove.workers.asr.select_onnx_providers",
        lambda device: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )

    engine = OnnxAsrEngine("nemo-parakeet-tdt-0.6b-v3", tmp_path, "int8", device="coreml")
    assert engine.recognize("x.wav") == "ok"
    assert calls == [
        ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]


def test_server_manager_passes_coreml_to_asr_on_apple_silicon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drove.server_manager._onnx_asr_available", lambda: True)
    models_dir = tmp_path / "models" / "parakeet-tdt-0.6b-v3"
    models_dir.mkdir(parents=True)
    primary = models_dir / "encoder.onnx"
    primary.write_bytes(b"onnx")

    manager = ServerManager(
        _isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=True),
        hardware=mac_studio_128gb(),
    )
    cmd = manager._build_asr_command("parakeet-tdt-0.6b-v3", primary, ModelConfig(), 9100)
    assert cmd[cmd.index("--device") + 1] == "coreml"

    linux_cuda_hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * GIB,
        gpu_backend="cuda",
        gpu_vram_bytes=24 * GIB,
        gpu_count=1,
    )
    cuda_mgr = ServerManager(
        _isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=True),
        hardware=linux_cuda_hw,
    )
    cuda_cmd = cuda_mgr._build_asr_command("parakeet-tdt-0.6b-v3", primary, ModelConfig(), 9101)
    assert cuda_cmd[cuda_cmd.index("--device") + 1] == "cuda"


# ── CLI: drove init, drove doctor, drove tune, and launchd plist ─────────────


def test_init_auto_tunes_on_mac_studio_128gb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drove.cli.main.detect_hardware", mac_studio_128gb)
    cfg_path = tmp_path / "config.toml"

    res = CliRunner().invoke(app, ["-c", str(cfg_path), "init", "--auto-tune"])
    assert res.exit_code == 0, res.output
    assert "Apple M4 Max" in res.stdout

    data = tomllib.loads(cfg_path.read_text())
    assert data["auto_tune"] is True
    assert data["max_loaded_models"] == 0
    assert data["max_memory"] == "86GiB"
    assert data["llama_server"]["flash_attn"] == "on"
    assert data["llama_server"]["cache_reuse"] == 256
    assert data["llama_server"]["cache_ram"] == 32768
    assert data["llama_server"]["threads"] == 12
    assert load_config(cfg_path).max_memory == "86GiB"


def test_init_defaults_to_untuned_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("drove.cli.main.detect_hardware", mac_studio_128gb)
    cfg_path = tmp_path / "config.toml"

    res = CliRunner().invoke(app, ["-c", str(cfg_path), "init"])
    assert res.exit_code == 0, res.output
    data = tomllib.loads(cfg_path.read_text())
    assert data["auto_tune"] is False
    assert data["max_loaded_models"] == 1
    assert data["max_memory"] == "0"
    assert "flash_attn" not in data["llama_server"]


def test_init_no_auto_tune_writes_baseline_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drove.cli.main.detect_hardware", mac_studio_128gb)
    cfg_path = tmp_path / "config.toml"

    res = CliRunner().invoke(app, ["-c", str(cfg_path), "init", "--no-auto-tune"])
    assert res.exit_code == 0, res.output
    data = tomllib.loads(cfg_path.read_text())
    assert data["auto_tune"] is False
    assert data["max_loaded_models"] == 1
    assert data["max_memory"] == "0"


def test_doctor_displays_metal_budget_and_sysctl_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", mac_studio_128gb)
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
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda: linux_nvml_broken)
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


def test_launchd_plist_round_trips_valid_xml(tmp_path: Path) -> None:
    plist_file = tmp_path / "LaunchAgents" / "dev.drove.server.plist"
    log_file = tmp_path / "Logs" / "drove" / "server.log"
    write_launchd_plist(
        plist_file,
        drove_bin="/Users/daniel/.local/bin/drove",
        env_path="/opt/homebrew/bin:/usr/bin:/bin",
        log_path=log_file,
    )
    parsed = plistlib.loads(plist_file.read_bytes())
    assert parsed["Label"] == LAUNCHD_LABEL
    assert parsed["ProgramArguments"] == ["/Users/daniel/.local/bin/drove", "server"]
    assert parsed["EnvironmentVariables"] == {"PATH": "/opt/homebrew/bin:/usr/bin:/bin"}
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["StandardOutPath"] == str(log_file)
    assert build_launchd_plist("/bin/drove", env_path="/bin").startswith(b"<?xml")


def _linux_cpu_host() -> HardwareProfile:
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
