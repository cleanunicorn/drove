"""Shared llama-server arguments for serving and local benchmark trials."""

from pathlib import Path

from drove.hardware import HardwareProfile
from drove.model_config import ModelConfig, resolve_model_relative_paths
from drove.model_store import resolve_draft_model


def llama_server_args(
    model_path: Path,
    merged: ModelConfig,
    *,
    models_dir: Path,
    hardware: HardwareProfile,
    host: str,
    port: int,
    auto_tune: bool,
    prompt_cache: bool,
    uses_swa: bool,
    slot_save_path: Path | None = None,
) -> list[str]:
    """Resolve companion files and runtime defaults after configuration layering."""
    # Resolve relative and ~-prefixed mmproj and ple paths inside models_dir
    if merged.mmproj:
        merged = merged.model_copy(
            update={
                "mmproj": str(
                    resolve_model_relative_paths(
                        model_path, (merged.mmproj,), models_dir=models_dir
                    )[0]
                )
            }
        )
    if merged.ple:
        merged = merged.model_copy(
            update={
                "ple": [
                    str(p)
                    for p in resolve_model_relative_paths(
                        model_path, merged.ple, models_dir=models_dir
                    )
                ]
            }
        )

    # Resolve draft model names/paths and offload draft layers to GPU by default
    if merged.model_draft:
        draft_path = resolve_draft_model(models_dir, model_path, merged.model_draft)
        draft_updates: dict[str, object] = {"model_draft": str(draft_path)}
        if (
            merged.n_gpu_layers_draft is None
            and merged.n_gpu_layers is not None
            and merged.n_gpu_layers != 0
        ):
            draft_updates["n_gpu_layers_draft"] = merged.n_gpu_layers
        merged = merged.model_copy(update=draft_updates)

    args = [
        "--model",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
    ]
    if slot_save_path is not None:
        args.extend(["--slot-save-path", f"{slot_save_path}/"])
    if prompt_cache:
        # A restored KV cache is only reusable if the whole cache was
        # serialized, and sliding-window models keep only the window unless
        # the full SWA cache is enabled. Measured on gemma-4-E4B: without
        # --swa-full a restored cache produced zero reuse (23 tokens
        # re-processed); with it, 22 of 23 tokens came from the cache. It
        # costs memory (5.8 GB → 7.0 GB at 32k context on that model), so it
        # is only added for models that actually use SWA. An explicit
        # swa_full in the model config still wins.
        if uses_swa and merged.swa_full is None:
            merged = merged.model_copy(update={"swa_full": True})
    preferred = hardware.preferred_cpus
    affinity_flags = (
        "--cpu-mask",
        "--cpu-range",
        "--cpu-strict",
        "-C",
        "-Cr",
    )
    if (
        auto_tune
        and hardware.is_linux
        and preferred
        and merged.cpu_mask is None
        and merged.cpu_strict is None
        and merged.threads is not None
        and 0 < merged.threads <= len(preferred)
        and (merged.threads_batch is None or 0 < merged.threads_batch <= len(preferred))
        and not any(arg.startswith(affinity_flags) for arg in merged.extra_args or [])
    ):
        mask = sum(1 << cpu for cpu in preferred)
        args.extend(["--cpu-mask", hex(mask), "--cpu-strict", "1"])
    options = merged.to_llama_args()
    # Qwen chat needs templates and a separate reasoning channel. Respect
    # explicit flags, including --flag=value and templates disabled by users.
    flags = {arg.partition("=")[0] for arg in options}
    if "qwen" in model_path.name.lower() and "--no-jinja" not in flags:
        if "--jinja" not in flags:
            args.append("--jinja")
        if "--reasoning-format" not in flags:
            args.extend(["--reasoning-format", "deepseek"])
    args.extend(options)
    return args
