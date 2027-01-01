"""Tests for hardware detection and auto-tuning heuristics (drove.hardware)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from drove.hardware import (
    HardwareProfile,
    _detect_amd_rocm_gpus,
    _detect_linux_cpu,
    _detect_llama_server_gpus,
    _detect_nvidia_gpus,
    detect_hardware,
    effective_eviction_limits,
    parse_cpulist,
)
from tests.hardware_helpers import GIB, isolated_config, mac_studio_128gb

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


def _write_topology(sysfs: Path, cpu: int, **files: str) -> None:
    topo = sysfs / "devices" / "system" / "cpu" / f"cpu{cpu}" / "topology"
    topo.mkdir(parents=True)
    for name, value in files.items():
        (topo / name).write_text(f"{value}\n")


@pytest.mark.parametrize("with_sibling_lists", [True, False])
def test_linux_arm_clusters_with_repeated_core_ids_keep_every_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_sibling_lists: bool
) -> None:
    # An RK3588: cpu0-3 (A55) and cpu4-7 (A76) both report core_id 0-3 in
    # package 0; only cluster_id or the sibling lists tell the cores apart.
    sysfs = tmp_path / "sys"
    for cpu in range(8):
        files = {"core_id": str(cpu % 4), "physical_package_id": "0", "cluster_id": str(cpu // 4)}
        if with_sibling_lists:
            files |= {"core_cpus_list": str(cpu), "thread_siblings_list": str(cpu)}
        _write_topology(sysfs, cpu, **files)
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("Hardware\t: Rockchip RK3588\n")

    monkeypatch.setattr("drove.hardware.os.sched_getaffinity", lambda _: set(range(8)))
    _, perf, _, _, preferred = _detect_linux_cpu(sysfs_root=sysfs, proc_cpuinfo=cpuinfo)
    assert preferred == tuple(range(8))
    assert perf == 8


def test_linux_smt_sibling_lists_pick_one_cpu_per_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2 cores x 2 threads, siblings numbered apart (0+2, 1+3) as on most x86 hosts.
    sysfs = tmp_path / "sys"
    for cpu in range(4):
        _write_topology(
            sysfs,
            cpu,
            core_id=str(cpu % 2),
            physical_package_id="0",
            core_cpus_list=f"{cpu % 2},{cpu % 2 + 2}",
        )
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("")

    monkeypatch.setattr("drove.hardware.os.sched_getaffinity", lambda _: set(range(4)))
    _, perf, _, _, preferred = _detect_linux_cpu(sysfs_root=sysfs, proc_cpuinfo=cpuinfo)
    assert preferred == (0, 1)
    assert perf == 2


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


# ── llama-server --list-devices fallback ─────────────────────────────────────

# Verbatim from a host whose nvidia-smi fails with an NVML driver/library mismatch.
_RTX_3080_DEVICES = (
    "Available devices:\n  CUDA0: NVIDIA GeForce RTX 3080 (9874 MiB, 928 MiB free)\n"
)


def _fake_list_devices(monkeypatch: pytest.MonkeyPatch, stdout: str) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(cmd: list[str], **kw: object) -> SimpleNamespace:
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("drove.hardware.shutil.which", lambda name: f"/opt/bin/{name}")
    monkeypatch.setattr("drove.hardware.subprocess.run", run)
    return calls


def test_llama_server_list_devices_parses_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_list_devices(monkeypatch, _RTX_3080_DEVICES)
    assert _detect_llama_server_gpus("my-llama-server") == (
        "cuda",
        "NVIDIA GeForce RTX 3080",
        9874 * 1024**2,
        1,
    )
    assert calls == [["/opt/bin/my-llama-server", "--list-devices"]]

    # CUDA wins over other backends; Vulkan devices are not counted.
    _fake_list_devices(
        monkeypatch,
        "Available devices:\n"
        "  Vulkan0: NVIDIA RTX A6000 (49140 MiB, 48000 MiB free)\n"
        "  CUDA0: NVIDIA RTX A6000 (49140 MiB, 48000 MiB free)\n"
        "  CUDA1: NVIDIA RTX A6000 (49140 MiB, 48000 MiB free)\n",
    )
    assert _detect_llama_server_gpus("llama-server") == (
        "cuda",
        "2x NVIDIA RTX A6000",
        2 * 49140 * 1024**2,
        2,
    )

    _fake_list_devices(monkeypatch, "Available devices:\n")
    assert _detect_llama_server_gpus("llama-server") == (None, None, 0, 0)

    monkeypatch.setattr("drove.hardware.shutil.which", lambda name: None)
    assert _detect_llama_server_gpus("llama-server") == (None, None, 0, 0)


def _linux_host_with_broken_nvml(monkeypatch: pytest.MonkeyPatch, devices: str) -> None:
    monkeypatch.setattr("drove.hardware.platform.system", lambda: "Linux")
    monkeypatch.setattr("drove.hardware.platform.machine", lambda: "x86_64")
    monkeypatch.setattr(
        "drove.hardware.psutil.virtual_memory", lambda: SimpleNamespace(total=60 * GIB)
    )
    monkeypatch.setattr(
        "drove.hardware._detect_linux_cpu", lambda: ("AMD Ryzen 9 3900X", 12, None, 24, ())
    )
    monkeypatch.setattr(
        "drove.hardware._detect_nvidia_gpus",
        lambda: (None, 0, 0, "NVIDIA driver/library version mismatch (nvidia-smi failed)"),
    )
    monkeypatch.setattr("drove.hardware._detect_amd_rocm_gpus", lambda: (None, 0, 0))
    _fake_list_devices(monkeypatch, devices)


def test_broken_nvml_falls_back_to_llama_server_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # nvidia-smi fails while CUDA works: drove must still see the 10 GB card, so
    # auto-tuning does not size several models to host RAM and overfill VRAM.
    _linux_host_with_broken_nvml(monkeypatch, _RTX_3080_DEVICES)
    hw = detect_hardware()
    assert hw.gpu_backend == "cuda"
    assert hw.gpu_name == "NVIDIA GeForce RTX 3080"
    assert hw.gpu_vram_bytes == 9874 * 1024**2
    assert hw.gpu_warning is not None
    assert "llama-server --list-devices" in hw.gpu_warning
    assert "max_memory" not in hw.recommended_config_overrides()
    config = isolated_config(tmp_path, auto_tune=True)
    assert effective_eviction_limits(config, hw) == (1, 0, "0")


def test_broken_nvml_without_any_gpu_keeps_one_model_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _linux_host_with_broken_nvml(monkeypatch, "Available devices:\n")
    hw = detect_hardware()
    assert hw.gpu_vram_bytes == 0
    assert hw.gpu_warning is not None and "one model loaded at a time" in hw.gpu_warning
    # A clean CPU-only host of the same size would get a 48 GiB multi-model budget.
    assert hw.recommended_model_budget_bytes == 0
    assert "max_loaded_models" not in hw.recommended_config_overrides()
    config = isolated_config(tmp_path, auto_tune=True)
    assert effective_eviction_limits(config, hw) == (1, 0, "0")


# ── MoE, PLE/Engram, and per-model tuning recommendations ──────────────────────


def test_parse_llama_capabilities() -> None:
    from drove.hardware import _parse_llama_capabilities

    caps = _parse_llama_capabilities(
        "--cpu-moe\n--n-cpu-moe N\n--moe-cache-mib N\n--moe-cache-cpu-share F\n"
        "--lazy-mode MODE\n--override-tensor X\n--fit on\n"
    )
    assert caps.cpu_moe is True
    assert caps.n_cpu_moe is True
    assert caps.moe_cache_mib is True
    assert caps.moe_cache_cpu_share is True
    assert caps.lazy_mode is True
    assert caps.override_tensor is True
    assert caps.fit is True

    old_caps = _parse_llama_capabilities("--ctx-size N\n--n-gpu-layers N\n")
    assert old_caps.cpu_moe is False
    assert old_caps.moe_cache_mib is False
    assert old_caps.lazy_mode is False


def test_parse_llama_capabilities_matches_whole_flags_only() -> None:
    from drove.hardware import _parse_llama_capabilities

    caps = _parse_llama_capabilities(
        "-ncmoe, --n-cpu-moe N   keep N layers' experts on CPU\n"
        "-fitt, --fit-target MiB  target margin\n"
        "--moe-cache-mib-extra N\n"
    )
    assert caps.n_cpu_moe is True
    assert caps.cpu_moe is False
    assert caps.fit is False
    assert caps.moe_cache_mib is False


def test_recommend_model_settings_for_low_vram_moe_with_engram() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import (
        LlamaServerCapabilities,
        recommend_gguf_context,
        recommend_model_settings,
    )

    # 8 GiB RTX 4070 laptop + 16 GiB RAM running Qwen4-35B-A3B (15 GiB core + 20 GiB Engram)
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
            context_length=131072,
            head_count_kv=8,
            key_length=128,
            value_length=128,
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

    rec = recommend_model_settings(rtx_4070_laptop, profile, caps)
    assert rec.settings["cpu_moe"] is True
    assert rec.settings["n_gpu_layers"] == -1
    assert rec.settings["moe_cache_mib"] == 3072
    assert rec.settings["moe_cache_cpu_share"] == 0.5
    assert rec.settings["load_mode"] == "mmap"
    assert rec.settings["lazy_mode"] == "on"
    assert rec.settings["override_tensor"] == ["per_layer_token_embd=CPU"]
    assert rec.settings["cache_type_k"] == "q8_0"
    assert rec.settings["cache_type_v"] == "q8_0"
    # 3 GiB resident layers + 3 GiB expert cache leave 1.2 GiB for q8_0 KV.
    context = recommend_gguf_context(rtx_4070_laptop, profile, rec.settings)
    assert context is not None and context[0] == 13312


def test_recommend_model_settings_gates_on_llama_capabilities() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    rtx_4070_laptop = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=16 * GIB,
        perf_cores=8,
        gpu_backend="cuda",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen4moe", expert_count=128, has_ple=True),
        total_bytes=30 * GIB,
        ple_bytes=16 * GIB,
        has_ple=True,
    )
    rec = recommend_model_settings(rtx_4070_laptop, profile, LlamaServerCapabilities())
    assert "cpu_moe" not in rec.settings
    assert "moe_cache_mib" not in rec.settings
    assert "lazy_mode" not in rec.settings
    assert any("--lazy-mode" in note for note in rec.notes)


def test_recommend_model_settings_dense_overflow_uses_fit_and_clears_ngl() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    rtx_4070 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=32 * GIB,
        perf_cores=8,
        gpu_backend="cuda",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    dense_14b = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen3", block_count=40),
        total_bytes=10 * GIB,
    )
    rec = recommend_model_settings(rtx_4070, dense_14b, LlamaServerCapabilities(fit=True))
    assert rec.settings["fit"] == "on"
    assert "n_gpu_layers" in rec.clear_keys
    assert rec.settings["cache_type_k"] == "q8_0"


def test_fit_recommendation_omits_engram_tensor_override() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=16 * GIB,
        gpu_backend="cuda",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    caps = LlamaServerCapabilities(fit=True, lazy_mode=True, override_tensor=True)
    for expert_count in (None, 128):  # dense and MoE on a backend without --cpu-moe
        model = GGUFModelProfile(
            metadata=ModelMetadata(expert_count=expert_count),
            total_bytes=16 * GIB,
            ple_bytes=6 * GIB,
            has_ple=True,
        )
        rec = recommend_model_settings(hw, model, caps)
        assert rec.settings["fit"] == "on"
        assert rec.settings["lazy_mode"] == "on"
        assert rec.settings["load_mode"] == "mmap"
        assert "override_tensor" not in rec.settings


def test_recommend_model_settings_apple_silicon_uses_lazy_mode_without_cpu_moe() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    mac_24gb = HardwareProfile(
        os_name="Darwin",
        arch="arm64",
        total_memory_bytes=24 * GIB,
        perf_cores=10,
        gpu_backend="metal",
    )
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen4moe", expert_count=256, has_ple=True),
        total_bytes=35 * GIB,
        ple_bytes=20 * GIB,
        has_ple=True,
    )
    caps = LlamaServerCapabilities(cpu_moe=True, moe_cache_mib=True, lazy_mode=True)
    rec = recommend_model_settings(mac_24gb, profile, caps)
    assert rec.settings["load_mode"] == "mmap"
    assert rec.settings["lazy_mode"] == "on"
    assert "cpu_moe" not in rec.settings
    assert "moe_cache_mib" not in rec.settings


def test_recommend_model_settings_sizes_moe_cache_per_gpu_on_multi_gpu_hosts() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    caps = LlamaServerCapabilities(cpu_moe=True, moe_cache_mib=True, moe_cache_cpu_share=True)
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen4moe", expert_count=256),
        total_bytes=35 * GIB,
    )

    def host(vram_gib: int, count: int) -> HardwareProfile:
        return HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            total_memory_bytes=64 * GIB,
            perf_cores=8,
            gpu_backend="cuda",
            gpu_vram_bytes=vram_gib * GIB,
            gpu_count=count,
        )

    one_16 = recommend_model_settings(host(16, 1), profile, caps)
    two_8 = recommend_model_settings(host(16, 2), profile, caps)
    # One 16 GiB card: 16 - 20% of 35 GiB (7) - 25% reserve (4) = 5 GiB of cache.
    assert one_16.settings["moe_cache_mib"] == 5120
    # Two 8 GiB cards must not be sized like one 16 GiB card: per card,
    # 8 - 7/2 - 2 GiB reserve = 2.5 GiB, which fits on either card.
    assert two_8.settings["moe_cache_mib"] == 2560
    # The small-card tweaks follow per-device VRAM, not the 16 GiB total.
    assert two_8.settings["cache_type_k"] == "q8_0"
    assert two_8.settings["moe_cache_cpu_share"] == 0.5
    assert "cache_type_k" not in one_16.settings


def test_drop_flash_attn_dependent_removes_only_quantized_v_cache_when_off() -> None:
    from drove.hardware import drop_flash_attn_dependent

    settings: dict[str, object] = {"cache_type_k": "q8_0", "cache_type_v": "q8_0"}
    assert drop_flash_attn_dependent(settings, "on") == []
    assert drop_flash_attn_dependent(settings, None) == []
    assert "cache_type_v" in settings
    assert drop_flash_attn_dependent(settings, "off") == ["cache_type_v"]
    assert settings == {"cache_type_k": "q8_0"}  # a quantized K cache works without FA
    unquantized: dict[str, object] = {"cache_type_v": "f16"}
    assert drop_flash_attn_dependent(unquantized, "off") == []


def test_detect_llama_capabilities_does_not_cache_a_failed_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from drove import hardware

    exe = tmp_path / "llama-server"
    exe.write_text("")
    monkeypatch.setattr(hardware.shutil, "which", lambda _bin: str(exe))
    monkeypatch.setattr(hardware, "_CAPABILITIES_CACHE", {})
    calls: list[int] = []

    def slow_then_ok(*_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
        calls.append(1)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired("llama-server", 5.0)
        return subprocess.CompletedProcess([], 0, stdout="--cpu-moe  --fit [on|off]", stderr="")

    monkeypatch.setattr(hardware.subprocess, "run", slow_then_ok)
    first = hardware.detect_llama_capabilities("llama-server")
    assert first.probed is False and first.cpu_moe is False
    second = hardware.detect_llama_capabilities("llama-server")
    assert second.probed is True and second.cpu_moe is True and second.fit is True
    assert hardware.detect_llama_capabilities("llama-server") is second  # now cached
    assert len(calls) == 2


def test_parse_llama_capabilities_detects_draft_mtp() -> None:
    from drove.hardware import _parse_llama_capabilities

    modern = _parse_llama_capabilities(
        "--spec-type none,draft-simple,draft-eagle3,draft-mtp,ngram-simple\n"
    )
    assert modern.draft_mtp is True

    older = _parse_llama_capabilities("--spec-type none,draft-simple,ngram-simple\n")
    assert older.draft_mtp is False


def test_recommend_model_settings_uses_measured_expert_bytes_for_larger_moe_cache() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    # 10 GiB RTX 3080 running a 17.3 GiB MoE model where 16.3 GiB are routed experts
    # and only 1.0 GiB are attention/shared layers (vs 3.46 GiB under a 20% heuristic).
    rtx_3080 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=60 * GIB,
        perf_cores=12,
        gpu_backend="cuda",
        gpu_vram_bytes=10 * GIB,
        gpu_count=1,
    )
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen3moe", block_count=48, expert_count=128),
        total_bytes=int(17.3 * GIB),
        expert_bytes=int(16.3 * GIB),
    )
    caps = LlamaServerCapabilities(cpu_moe=True, moe_cache_mib=True, moe_cache_cpu_share=True)
    rec = recommend_model_settings(rtx_3080, profile, caps)
    # 10 GiB VRAM - 1.0 GiB non-expert - 2.5 GiB reserve = 6.5 GiB (6656 MiB) cache.
    assert rec.settings["moe_cache_mib"] == 6656


def test_recommend_model_settings_partial_n_cpu_moe_when_moe_cache_unavailable() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    # Standard upstream llama-server with --cpu-moe and --n-cpu-moe, no --moe-cache-mib.
    caps = LlamaServerCapabilities(cpu_moe=True, n_cpu_moe=True, moe_cache_mib=False)
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen35moe", block_count=40, expert_count=256),
        total_bytes=22 * GIB,
        expert_bytes=20 * GIB,  # 0.5 GiB/layer; 2 GiB non-expert
    )
    rtx_4090 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * GIB,
        perf_cores=12,
        gpu_backend="cuda",
        gpu_vram_bytes=24 * GIB,
        gpu_count=1,
    )
    rec = recommend_model_settings(rtx_4090, profile, caps)
    # 24 GiB VRAM - 2 GiB non-expert - 6 GiB reserve = 16 GiB → 32 of 40 MoE layers fit!
    assert "cpu_moe" not in rec.settings
    assert rec.settings["n_cpu_moe"] == 8
    assert rec.settings["n_gpu_layers"] == -1

    # On a 3 GiB card where non-expert layers fit (2 GiB <= 85%) but 0 expert layers
    # fit after the 1.5 GiB KV reserve, fall back to cpu_moe = True.
    tiny_gpu = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=32 * GIB,
        gpu_backend="cuda",
        gpu_vram_bytes=3 * GIB,
        gpu_count=1,
    )
    tiny_rec = recommend_model_settings(tiny_gpu, profile, caps)
    assert tiny_rec.settings["cpu_moe"] is True
    assert "n_cpu_moe" not in tiny_rec.settings


def test_recommend_model_settings_oversized_moe_non_experts_falls_back_to_fit() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    # Huge MoE model whose non-expert layers alone (12 GiB) exceed an 8 GiB GPU.
    gpu_8gb = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=128 * GIB,
        gpu_backend="cuda",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    huge_moe = GGUFModelProfile(
        metadata=ModelMetadata(architecture="deepseek2", block_count=61, expert_count=256),
        total_bytes=160 * GIB,
        expert_bytes=148 * GIB,  # non_expert_bytes = 12 GiB > 8 GiB * 0.85
    )
    caps = LlamaServerCapabilities(cpu_moe=True, moe_cache_mib=True, fit=True)
    rec = recommend_model_settings(gpu_8gb, huge_moe, caps)
    assert rec.settings["fit"] == "on"
    assert "n_gpu_layers" in rec.clear_keys
    assert "cpu_moe" not in rec.settings


def test_recommend_model_settings_enables_lazy_mode_for_large_ple_on_high_ram_host() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    host_64gb = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * GIB,
        gpu_backend="cuda",
        gpu_vram_bytes=10 * GIB,
        gpu_count=1,
    )
    caps = LlamaServerCapabilities(cpu_moe=True, moe_cache_mib=True, lazy_mode=True)
    # 33 GiB total (< 70% of 64 GiB) with an 11 GiB PLE table (>= 4 GiB) still streams lazily.
    big_ple = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen4exp", expert_count=256, has_ple=True),
        total_bytes=33 * GIB,
        ple_bytes=11 * GIB,
        has_ple=True,
    )
    rec_big = recommend_model_settings(host_64gb, big_ple, caps)
    assert rec_big.settings["load_mode"] == "mmap"
    assert rec_big.settings["lazy_mode"] == "on"

    # Small 1.8 GiB PLE table on a 4.6 GiB model stays resident in memory.
    small_ple = GGUFModelProfile(
        metadata=ModelMetadata(architecture="gemma4", has_ple=True),
        total_bytes=int(4.6 * GIB),
        ple_bytes=int(1.8 * GIB),
        has_ple=True,
    )
    rec_small = recommend_model_settings(host_64gb, small_ple, caps)
    assert "lazy_mode" not in rec_small.settings


def test_recommend_model_settings_apple_silicon_overflow_and_embedded_mtp() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import (
        LlamaServerCapabilities,
        recommend_mlx_settings,
        recommend_model_settings,
    )

    caps = LlamaServerCapabilities(fit=True, draft_mtp=True)
    mac_128 = mac_studio_128gb()  # 96 GiB Metal ceiling

    # Roomy model with embedded MTP layers gets spec_type = "draft-mtp".
    mtp_model = GGUFModelProfile(
        metadata=ModelMetadata(
            architecture="qwen4exp", block_count=41, expert_count=256, nextn_predict_layers=1
        ),
        total_bytes=33 * GIB,
        ple_bytes=11 * GIB,
        has_ple=True,
    )
    roomy_rec = recommend_model_settings(mac_128, mtp_model, caps)
    assert roomy_rec.settings["spec_type"] == "draft-mtp"

    # Oversized model (>96 GiB Metal wired ceiling) enables --fit, q8_0 KV, and sysctl note,
    # and omits draft-mtp because memory has no MTP headroom.
    oversized = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen3", block_count=80, nextn_predict_layers=1),
        total_bytes=100 * GIB,
    )
    over_rec = recommend_model_settings(mac_128, oversized, caps)
    assert over_rec.settings["fit"] == "on"
    assert "n_gpu_layers" in over_rec.clear_keys
    assert over_rec.settings["cache_type_k"] == "q8_0"
    assert "spec_type" not in over_rec.settings
    assert any("iogpu.wired_limit_mb" in note for note in over_rec.notes)

    # MLX KV quantization triggers above 75% of Metal ceiling or with kv_quant=True,
    # and never mistakes discrete Linux CUDA/ROCm VRAM for Apple Silicon Metal memory.
    assert recommend_mlx_settings(mac_128, 20 * GIB).settings == {}
    assert recommend_mlx_settings(mac_128, 20 * GIB, kv_quant=True).settings == {"mlx_kv_bits": 8}
    assert recommend_mlx_settings(mac_128, 80 * GIB).settings == {"mlx_kv_bits": 8}
    linux_8gb = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=32 * GIB,
        gpu_backend="cuda",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    assert recommend_mlx_settings(linux_8gb, 7 * GIB).settings == {}


def test_partial_n_cpu_moe_accounts_for_leading_dense_and_trailing_mtp_blocks() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    # Blocks 0, 1, 2 are dense (no _exps); blocks 3..6 are MoE (2 GiB each = 8 GiB)
    # plus block 7 is an MTP expert block (2 GiB), total 10 GiB experts + 2 GiB non-expert.
    blocks = tuple((idx, 2 * GIB) for idx in range(3, 8))
    profile = GGUFModelProfile(
        metadata=ModelMetadata(
            architecture="deepseek2", block_count=7, expert_count=256, nextn_predict_layers=1
        ),
        total_bytes=12 * GIB,
        expert_bytes=10 * GIB,
        expert_block_bytes=blocks,
    )
    # 12 GiB GPU: 2 GiB non-expert + 3 GiB reserve = 7 GiB left (fits 3 MoE blocks = 6 GiB).
    # Offloading 2 MoE blocks (blocks 3 and 4) requires --n-cpu-moe 5 (blocks 0..4), NOT 2!
    gpu_12 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * GIB,
        gpu_backend="cuda",
        gpu_vram_bytes=12 * GIB,
        gpu_count=1,
    )
    caps = LlamaServerCapabilities(cpu_moe=True, n_cpu_moe=True, moe_cache_mib=False)
    rec = recommend_model_settings(gpu_12, profile, caps)
    assert rec.settings["n_cpu_moe"] == 5


def test_ple_vram_accounting_without_override_tensor_or_lazy_mode() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities, recommend_model_settings

    gpu_24 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * GIB,
        gpu_backend="cuda",
        gpu_vram_bytes=24 * GIB,
        gpu_count=1,
    )
    # 14 GiB core + 14 GiB PLE = 28 GiB total. Without --override-tensor or --lazy-mode,
    # PLE lands on GPU with n_gpu_layers = -1, so --fit must activate and draft-mtp must not.
    ple_heavy = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen4exp", block_count=40, nextn_predict_layers=1),
        total_bytes=28 * GIB,
        ple_bytes=14 * GIB,
        has_ple=True,
    )
    rec = recommend_model_settings(
        gpu_24, ple_heavy, LlamaServerCapabilities(fit=True, draft_mtp=True)
    )
    assert rec.settings["fit"] == "on"
    assert "n_gpu_layers" in rec.clear_keys
    assert "spec_type" not in rec.settings


def test_parse_llama_capabilities_detects_speculative_types() -> None:
    from drove.hardware import _parse_llama_capabilities

    caps = _parse_llama_capabilities(
        "--spec-type TYPE   [none, draft-mtp, ngram-mod, ngram-cache]\n"
    )
    assert caps.draft_mtp is True
    assert caps.spec_ngram_mod is True
    assert caps.spec_ngram_cache is True

    without_flag = _parse_llama_capabilities("draft-mtp ngram-mod ngram-cache\n")
    assert without_flag.draft_mtp is False
    assert without_flag.spec_ngram_mod is False
    assert without_flag.spec_ngram_cache is False

    partial_names = _parse_llama_capabilities(
        "--spec-type TYPE   [ngram-mod-extra, ngram-cache-v2]\n"
    )
    assert partial_names.spec_ngram_mod is False
    assert partial_names.spec_ngram_cache is False


def test_gguf_kv_bits_credits_4bit_and_5bit_kv_quantization() -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import _gguf_kv_bits, recommend_gguf_context

    profile = GGUFModelProfile(
        metadata=ModelMetadata(
            architecture="qwen3",
            block_count=32,
            context_length=262144,
            head_count=32,
            head_count_kv=8,
            key_length=128,
            value_length=128,
        ),
        total_bytes=8 * GIB,
    )
    f16_bits = _gguf_kv_bits(profile, {"cache_type_k": "f16", "cache_type_v": "f16"})
    q8_bits = _gguf_kv_bits(profile, {"cache_type_k": "q8_0", "cache_type_v": "q8_0"})
    k8v4_bits = _gguf_kv_bits(profile, {"cache_type_k": "q8_0", "cache_type_v": "q4_0"})
    k5v5_bits = _gguf_kv_bits(profile, {"cache_type_k": "q5_0", "cache_type_v": "q5_1"})
    q4_bits = _gguf_kv_bits(profile, {"cache_type_k": "q4_0", "cache_type_v": "iq4_nl"})

    assert f16_bits > q8_bits > k8v4_bits > k5v5_bits > q4_bits > 0

    gpu_12 = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * GIB,
        gpu_backend="cuda",
        gpu_vram_bytes=12 * GIB,
        gpu_count=1,
    )
    ctx_q8 = recommend_gguf_context(
        gpu_12, profile, {"cache_type_k": "q8_0", "cache_type_v": "q8_0"}
    )
    ctx_k8v4 = recommend_gguf_context(
        gpu_12, profile, {"cache_type_k": "q8_0", "cache_type_v": "q4_0"}
    )
    ctx_q4 = recommend_gguf_context(
        gpu_12, profile, {"cache_type_k": "q4_0", "cache_type_v": "q4_0"}
    )
    assert ctx_q8 is not None and ctx_k8v4 is not None and ctx_q4 is not None
    assert ctx_q4[0] > ctx_k8v4[0] > ctx_q8[0]
