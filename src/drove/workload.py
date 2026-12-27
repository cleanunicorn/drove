"""Per-model workload recommendations, applied after placement and cache precision."""

from __future__ import annotations

import math
from typing import Any

import psutil

from drove.gguf import GGUFModelProfile
from drove.hardware import (
    HardwareProfile,
    LlamaServerCapabilities,
    ModelTuningRecommendation,
    recommend_gguf_context,
)
from drove.model_config import Workload

_MIB = 1024**2


def can_lock_weights(size: int) -> bool:
    """Check the tuning process's soft limit without raising it or locking anything."""
    try:
        import resource

        limit, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        return (limit == resource.RLIM_INFINITY or limit >= size) and (
            size <= psutil.virtual_memory().available // 2
        )
    except ImportError, AttributeError, OSError, ValueError:
        return False


def workload_context(
    estimate: tuple[int, str] | None, workload: Workload, *, mlx: bool = False
) -> tuple[int, str] | None:
    if estimate is None:
        return None
    if workload == "chat" and estimate[0] > 16384:
        return 16384, "Bound chat cache memory to 16K tokens"
    if mlx and workload == "throughput" and estimate[0] > 8192:
        return 8192, "Limit each MLX request to 8K tokens for shorter turns"
    return estimate


def recommend_workload(
    hw: HardwareProfile,
    model: GGUFModelProfile,
    caps: LlamaServerCapabilities,
    explicit: dict[str, Any],
    workload: Workload,
    *,
    devices_mib: tuple[int, ...] = (),
    draft: GGUFModelProfile | None = None,
    simulated: bool = False,
    lock_weights: bool | None = None,
) -> ModelTuningRecommendation:
    """Fill unset fields only. Explicit values also constrain related recommendations.

    *lock_weights* replays an earlier decision that depended on free memory.
    """
    settings: dict[str, Any] = {}
    reasons: dict[str, str] = {}

    def add(key: str, value: Any, reason: str) -> None:
        if key not in explicit:
            settings[key] = value
            reasons[key] = reason

    def positive(key: str) -> int | None:
        value = explicit.get(key, settings.get(key))
        return value if isinstance(value, int) and value > 0 else None

    gpu = hw.has_gpu and explicit.get("n_gpu_layers") != 0 and explicit.get("device") != "none"
    fitting = explicit.get("fit") == "on"
    unequal_gpus = (
        len(devices_mib) == hw.gpu_count
        and len(set(devices_mib)) > 1
        and min(devices_mib) > 0
        and "device" not in explicit
    )
    training = model.metadata.context_length
    per_slot = "kv_unified_per_slot" in explicit
    if not per_slot and "ctx_size" not in explicit:
        estimate = workload_context(
            recommend_gguf_context(hw, model, explicit, devices_mib=devices_mib, draft=draft),
            workload,
        )
        if estimate:
            add("ctx_size", *estimate)

    if fitting and gpu:
        if caps.fit_target:
            average_mib = hw.effective_gpu_budget_bytes // max(1, hw.gpu_count) // _MIB
            sizes = devices_mib if unequal_gpus else (average_mib,)
            margins = ",".join(str(max(512, min(4096, size // 10))) for size in sizes)
            add("fit_target", margins, "Reserve working memory per GPU while fitting layers")
        if caps.fit_ctx and "ctx_size" not in explicit and not per_slot and training:
            floor = {"auto": 4096, "chat": 4096, "coding": 16384, "throughput": 8192}[workload]
            add("fit_ctx", min(training, floor), "Minimum total context during automatic fitting")

    context = positive("ctx_size") or positive("fit_ctx")
    if explicit.get("ctx_size") == 0:
        context = training
    if not per_slot:
        if workload == "throughput":
            # Avoid splitting a short window into many unusable slots.
            slots = min(4 if gpu else 2, max(1, (context or 4096) // 4096))
            add(
                "n_parallel",
                slots,
                "Serve concurrent requests with at least 4K per slot when possible",
            )
        elif workload != "auto" or (context and context <= 8192):
            add("n_parallel", 1, "Keep the whole context available to one request")

    slots = positive("n_parallel") or 1
    if caps.ctx_checkpoints and explicit.get("cache_prompt") is not False:
        checkpoints = {"auto": 8, "chat": 4, "coding": 32, "throughput": 4}[workload]
        if context and context // slots < 8192:
            checkpoints = min(checkpoints, 4)
        add("ctx_checkpoints", checkpoints, "Budget saved prompt checkpoints per slot")
    if workload == "coding" and explicit.get("cache_prompt") is not False:
        add("cache_reuse", 128, "Reuse smaller unchanged prompt sections after code edits")

    budget = hw.effective_gpu_budget_bytes if gpu else hw.total_memory_bytes
    tight = fitting or (budget > 0 and model.total_bytes > budget * 0.8)
    # Keep ordinary GPU host defaults out of the sidecar. Bound the physical
    # batch first under pressure, even with an explicit logical batch.
    batch, micro = {
        "auto": (2048, 512),
        "coding": (2048, 512),
        "chat": (512, 128),
        "throughput": (4096, 1024),
    }[workload]
    if not gpu:
        batch, micro = min(batch, 1024), min(micro, 256)
    if tight:
        micro = min(micro, 128)
    if context:
        batch = min(batch, context)
    batch = max(batch, positive("ubatch_size") or 0)
    micro = min(micro, positive("batch_size") or batch)
    if workload != "auto" or batch != 2048:
        add("batch_size", batch, "Logical prompt batch sized for context and workload")
    if workload != "auto" or micro != 512:
        add("ubatch_size", micro, "Limit temporary memory during prompt processing")
    if hw.perf_cores and hw.perf_cores > 0:
        add("threads_batch", hw.perf_cores, "Process prompts on physical or performance cores")

    if (
        gpu
        and caps.tensor_split
        and not fitting
        and unequal_gpus
        and not {"split_mode", "main_gpu", "override_tensor"} & explicit.keys()
    ):
        divisor = math.gcd(*devices_mib)
        ratios = ",".join(str(size // divisor) for size in devices_mib)
        add("tensor_split", ratios, "Split layers in proportion to each GPU's VRAM")

    if (
        not simulated
        and (caps.mlock or caps.mmap_mlock)
        and not {"mlock", "load_mode"} & explicit.keys()
        and explicit.get("lazy_mode") != "on"
        and not model.has_ple
        and (not gpu or explicit.get("cpu_moe") or positive("n_cpu_moe"))
        and 0 < model.total_bytes <= hw.total_memory_bytes // 4
        and (can_lock_weights(model.total_bytes) if lock_weights is None else lock_weights)
    ):
        reason = "Keep CPU weights resident within the OS memory lock limit"
        if caps.mmap_mlock:
            add("load_mode", "mmap+mlock", reason)
        else:
            add("mlock", True, reason)
    return ModelTuningRecommendation(settings=settings, reasons=reasons)
