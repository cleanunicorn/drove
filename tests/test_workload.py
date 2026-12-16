"""Workload planning constraints that depend on the target runtime."""

from __future__ import annotations

import pytest

from drove.gguf import GGUFModelProfile, ModelMetadata
from drove.hardware import (
    HardwareProfile,
    _parse_llama_capabilities,
    runtime_device_sizes,
)
from drove.model_config import raw_llama_tuning_overrides
from drove.workload import recommend_workload
from tests.hardware_helpers import GIB


def test_runtime_split_uses_ordered_totals_and_respects_device_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_hardware import _fake_list_devices

    _fake_list_devices(
        monkeypatch,
        "Available devices:\n  CUDA0: Large (24576 MiB, 1000 MiB free)\n"
        "  CUDA1: Small (8192 MiB, 8000 MiB free)\n",
    )
    totals = runtime_device_sizes("llama-server")
    assert totals == {"CUDA0": 24576, "CUDA1": 8192}
    sizes = tuple(totals.values())
    hw = HardwareProfile("Linux", "x86_64", 64 * GIB, gpu_vram_bytes=32 * GIB, gpu_count=2)
    model = GGUFModelProfile(ModelMetadata(context_length=32768), 12 * GIB)
    caps = _parse_llama_capabilities("--tensor-split N0,N1 --fit-target MiB0,MiB1")

    def split(*args: str, devices: tuple[int, ...] = sizes) -> object:
        return recommend_workload(
            hw, model, caps, raw_llama_tuning_overrides(args), "auto", devices_mib=devices
        ).settings.get("tensor_split")

    assert split() == "3,1"
    assert split(devices=(8192, 8192)) is None
    assert split(devices=(8192,)) is None
    assert split("--device=CUDA1") is None
    assert split("-sm", "none") is None
    assert split("--main-gpu=1") is None
    assert split("-mg", "1") is None
    assert split("-ts", "1,1") is None
    assert split("--fit=on") is None
    fitted = recommend_workload(hw, model, caps, {"fit": "on"}, "auto", devices_mib=sizes)
    assert fitted.settings["fit_target"] == "2457,819"


def test_expert_cache_is_shared_across_gpus() -> None:
    from drove.hardware import recommend_gguf_context

    model = GGUFModelProfile(
        ModelMetadata(context_length=131072, expert_count=16),
        total_bytes=20 * GIB,
        expert_bytes=14 * GIB,
    )
    settings = {"cpu_moe": True, "moe_cache_mib": 2048}
    for count in (1, 2):
        hw = HardwareProfile("Linux", "x86_64", 64 * GIB, gpu_vram_bytes=16 * GIB, gpu_count=count)
        context = recommend_gguf_context(hw, model, settings)
        # 14.4 GiB budget less 6 GiB of resident weights and one 2 GiB cache.
        assert context is not None and context[0] == 12288


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ("--load-mode MODE (mmap+mlock)", {"load_mode": "mmap+mlock"}),
        ("--mlock", {"mlock": True}),
        ("--load-mode MODE", {}),
    ],
)
def test_lock_requires_support_ram_and_permission(
    monkeypatch: pytest.MonkeyPatch, flags: str, expected: dict[str, object]
) -> None:
    hw = HardwareProfile("Linux", "x86_64", 32 * GIB)
    caps = _parse_llama_capabilities(flags)
    model = GGUFModelProfile(ModelMetadata(), 4 * GIB)
    monkeypatch.setattr("drove.workload.can_lock_weights", lambda size: True)

    def lock(*args: str, simulated: bool = False) -> dict[str, object]:
        settings = recommend_workload(
            hw, model, caps, raw_llama_tuning_overrides(args), "auto", simulated=simulated
        ).settings
        return {key: settings[key] for key in ("mlock", "load_mode") if key in settings}

    assert lock() == expected
    assert lock("--load-mode=mmap") == {}
    assert lock("--lazy-mode=on") == {}
    assert lock("--no-mlock") == {}
    assert lock(simulated=True) == {}
    model = GGUFModelProfile(ModelMetadata(), 16 * GIB)
    assert lock() == {}
    model = GGUFModelProfile(ModelMetadata(), 4 * GIB)
    monkeypatch.setattr("drove.workload.can_lock_weights", lambda size: False)
    assert lock() == {}


def test_throughput_bounds_parallel_slots_and_batches() -> None:
    hw = HardwareProfile("Linux", "x86_64", 32 * GIB, gpu_vram_bytes=8 * GIB)
    model = GGUFModelProfile(ModelMetadata(context_length=8192), 2 * GIB)
    caps = _parse_llama_capabilities("--ctx-checkpoints N")
    raw = raw_llama_tuning_overrides(["-b", "256", "--no-cache-prompt", "-tb=3"])
    plan = recommend_workload(hw, model, caps, raw, "throughput")
    assert plan.settings == {"ctx_size": 8192, "n_parallel": 2, "ubatch_size": 256}
    raw = raw_llama_tuning_overrides(["--kv-unified-per-slot=2048", "-ub", "128"])
    plan = recommend_workload(hw, model, caps, raw, "throughput")
    assert not {"ctx_size", "n_parallel", "ubatch_size"} & plan.settings.keys()
    plan = recommend_workload(hw, model, caps, {"fit": "on"}, "coding")
    assert "ctx_size" not in plan.settings and "fit_ctx" not in plan.settings
    caps = _parse_llama_capabilities("--fit-ctx N")
    plan = recommend_workload(hw, model, caps, {"fit": "on"}, "coding")
    assert plan.settings["fit_ctx"] == 8192


def test_draft_context_respects_cache_overrides_and_placement() -> None:
    from drove.hardware import recommend_gguf_context

    hw = HardwareProfile("Linux", "x86_64", 4 * GIB, gpu_vram_bytes=8 * GIB)
    meta = ModelMetadata(
        context_length=131072, block_count=32, head_count_kv=8, key_length=128, value_length=128
    )
    model = GGUFModelProfile(meta, 4 * GIB)
    draft = GGUFModelProfile(meta, GIB)

    def capacity(*flags: str) -> int | None:
        settings = raw_llama_tuning_overrides(["--spec-draft-model", "draft", *flags])
        context = recommend_gguf_context(hw, model, settings, draft=draft)
        return context[0] if context else None

    assert capacity() == 8192
    assert capacity("-ctkd", "q8_0", "--cache-type-v-draft=q8_0") == 11264
    # The CPU draft fits fewer tokens than the primary on this low-RAM host.
    assert capacity("-ngld", "0") == 17408
    assert capacity("--device-draft", "none") == 17408
    assert capacity("--device-draft", "CUDA1") is None


def test_unresolved_gpu_selection_does_not_use_aggregate_memory() -> None:
    from drove.hardware import recommend_gguf_context

    hw = HardwareProfile("Linux", "x86_64", 64 * GIB, gpu_vram_bytes=32 * GIB, gpu_count=2)
    model = GGUFModelProfile(ModelMetadata(context_length=131072), 6 * GIB)
    assert recommend_gguf_context(hw, model, {"split_mode": "none"}) is None
    assert recommend_gguf_context(hw, model, {"device": "CUDA1"}) is None
    assert recommend_gguf_context(hw, model, {"tensor_split": "0,1"}) is None
