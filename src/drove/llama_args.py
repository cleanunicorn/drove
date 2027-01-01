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
    overrides: dict[str, object] = {}
    if merged.mmproj:
        overrides["mmproj"] = str(
            resolve_model_relative_paths(model_path, (merged.mmproj,), models_dir=models_dir)[0]
        )
    if merged.ple:
        overrides["ple"] = [
            str(p)
            for p in resolve_model_relative_paths(model_path, merged.ple, models_dir=models_dir)
        ]
    if merged.model_draft:
        overrides["model_draft"] = str(
            resolve_draft_model(models_dir, model_path, merged.model_draft)
        )
        if merged.n_gpu_layers_draft is None and merged.n_gpu_layers:
            overrides["n_gpu_layers_draft"] = merged.n_gpu_layers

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
    # Sliding-window models can only reuse a restored slot if the whole KV
    # cache was saved. Respect explicit opt-outs because full SWA costs memory.
    if prompt_cache and uses_swa and merged.swa_full is None:
        overrides["swa_full"] = True
    if overrides:
        merged = merged.model_copy(update=overrides)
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
