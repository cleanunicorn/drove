"""Hardware diagnostics (``drove doctor``) and tuning planner (``drove tune``)."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.text import Text

from drove.backend import BACKEND_LLAMA, detect_backend
from drove.cli.models import complete_model_name
from drove.cli.output import console, error, fields, heading, hint, section, success, table, warning
from drove.config import Config, ConfigError, parse_size, set_config_value
from drove.gguf import GGUFModelProfile, inspect_gguf_model
from drove.hardware import (
    GpuBackend,
    HardwareProfile,
    LlamaServerCapabilities,
    detect_hardware,
    detect_llama_capabilities,
    drop_flash_attn_dependent,
    effective_eviction_limits,
    recommend_model_settings,
)
from drove.model_config import (
    config_path_for_model,
    load_global_model_config,
    load_model_config,
    raw_llama_tuning_overrides,
    resolve_model_relative_paths,
    save_model_config,
)
from drove.model_store import ModelStore

_GIB = 1024**3


def _fmt_gib(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "unknown"
    return f"{num_bytes / _GIB:.1f} GiB"


def _budget_reason(hw: HardwareProfile) -> str:
    if hw.is_apple_silicon:
        return "Fit resident weights inside Metal wired memory (~10% KV headroom)"
    if hw.gpu_vram_bytes > 0:
        backend = (hw.gpu_backend or "GPU").upper()
        return f"Fit resident weights inside {backend} VRAM (~10% KV headroom)"
    return "Keep multiple models warm within ~80% of host RAM"


def _llama_default_reasons(hw: HardwareProfile) -> dict[str, str]:
    gpu_label = (
        "Apple Silicon Metal GPU"
        if hw.is_apple_silicon
        else f"{(hw.gpu_backend or 'GPU').upper()} GPU"
        if hw.has_gpu
        else "GPU when available (no-op on CPU builds)"
    )
    return {
        "n_gpu_layers": f"Offload layers to {gpu_label}",
        "flash_attn": "Enable Flash Attention for faster prefill & lower KV bandwidth",
        "cache_reuse": "Shift & reuse KV blocks when agents edit mid-conversation",
        "cache_ram": "Keep multiple long-context prompt caches warm in host CPU RAM",
        "batch_size": "Larger GPU prefill batch throughput",
        "ubatch_size": "Larger GPU physical micro-batch size",
        "threads": (
            "Match the worker count to detected performance cores"
            if hw.is_apple_silicon
            else "Match the worker count to detected physical or performance cores"
        ),
        "no_warmup": "Skip redundant startup forward pass",
    }


def _flatten_recommendations(
    hw: HardwareProfile,
    *,
    keep_loaded: bool = False,
    kv_quant: bool = False,
) -> list[tuple[str, Any, str]]:
    """Build (config_key, recommended_value, reason) rows for *hw*."""
    rows: list[tuple[str, Any, str]] = []
    overrides = hw.recommended_config_overrides()
    if overrides.get("auto_tune"):
        rows.append(
            (
                "auto_tune",
                True,
                "Re-derive llama-server defaults from detected hardware at each start",
            )
        )
    if "max_loaded_models" in overrides:
        rows.append(
            (
                "max_loaded_models",
                overrides["max_loaded_models"],
                "Keep chat, draft, ASR, and TTS models warm simultaneously",
            )
        )
    if "max_memory" in overrides:
        rows.append(("max_memory", overrides["max_memory"], _budget_reason(hw)))
    elif overrides:
        # No multi-model budget fits this hardware: restore the single-model
        # defaults, so --apply also clears a budget an earlier tune wrote.
        rows.append(
            (
                "max_loaded_models",
                1,
                "No multi-model budget fits this hardware: keep one model loaded",
            )
        )
        rows.append(("max_memory", "0", "No weight budget; max_loaded_models limits residency"))
    if keep_loaded:
        rows.append(
            (
                "idle_timeout_seconds",
                0,
                "Never unload idle models until memory budget evicts them",
            )
        )

    llama = dict(overrides.get("llama_server") or {})
    reasons = _llama_default_reasons(hw)
    for key in (
        "n_gpu_layers",
        "threads",
        "flash_attn",
        "cache_reuse",
        "cache_ram",
        "batch_size",
        "ubatch_size",
        "no_warmup",
    ):
        if key in llama:
            rows.append((f"llama_server.{key}", llama[key], reasons[key]))

    if kv_quant:
        rows.append(
            (
                "llama_server.cache_type_k",
                "q8_0",
                "Halve K-cache memory bandwidth with near-lossless 8-bit KV",
            )
        )
        rows.append(
            (
                "llama_server.cache_type_v",
                "q8_0",
                "Halve V-cache memory bandwidth with near-lossless 8-bit KV",
            )
        )
    return rows


def _current_value(conf: Config, dotted_key: str, hw: HardwareProfile) -> object:
    """Return the value the server actually uses for *dotted_key* on *hw*."""
    section_name, _, leaf = dotted_key.rpartition(".")
    if section_name == "llama_server":
        return getattr(conf.llama_server, leaf, None)
    if leaf in {"max_loaded_models", "max_memory"}:
        return _effective_limit_labels(conf, hw)[leaf]
    return getattr(conf, leaf, None)


def _effective_limit_labels(conf: Config, hw: HardwareProfile) -> dict[str, str]:
    """Label the eviction limits the server enforces, marking auto-tuned ones."""
    max_models, _, max_memory_label = effective_eviction_limits(conf, hw)
    tuned = (max_models, max_memory_label) != (conf.max_loaded_models, conf.max_memory)
    suffix = " (auto-tuned)" if tuned else ""
    return {
        "max_loaded_models": f"{max_models}{suffix}",
        "max_memory": f"{max_memory_label}{suffix}",
    }


def _cpu_cores_label(hw: HardwareProfile) -> str | None:
    if hw.perf_cores is None:
        return None
    if hw.eff_cores is not None:
        label = f"{hw.perf_cores} performance + {hw.eff_cores} efficiency"
    else:
        label = f"{hw.perf_cores} physical"
    if hw.logical_cpus is not None and hw.logical_cpus > hw.perf_cores:
        label += f" ({hw.logical_cpus} logical threads)"
    return label


def doctor(ctx: typer.Context) -> None:
    """Inspect hardware, GPU/Metal limits, and backend acceleration."""
    conf: Config = ctx.obj["config"]
    cfg_path: Path = ctx.obj["config_path"]
    hw = detect_hardware(conf.llama_server_bin)

    out = console()
    heading(out, "Doctor", hw.chip_brand or f"{hw.os_name} {hw.arch}")

    hw_rows: list[tuple[str, object]] = [
        ("Platform", f"{hw.os_name} ({hw.arch})"),
        ("Total RAM", _fmt_gib(hw.total_memory_bytes)),
    ]
    cores = _cpu_cores_label(hw)
    if cores:
        hw_rows.append(("CPU cores", cores))
    if hw.is_apple_silicon:
        wired_note = (
            f"custom iogpu.wired_limit_mb={hw.wired_limit_mb}"
            if hw.wired_limit_mb and hw.wired_limit_mb > 0
            else "macOS default (~75%)"
        )
        hw_rows.append(
            ("Metal GPU budget", f"{_fmt_gib(hw.effective_gpu_budget_bytes)} ({wired_note})")
        )
    elif hw.gpu_vram_bytes > 0:
        backend = (hw.gpu_backend or "gpu").upper()
        hw_rows.append(
            (
                "GPU",
                f"{hw.gpu_name or backend} · {_fmt_gib(hw.gpu_vram_bytes)} VRAM ({backend})",
            )
        )
    elif hw.is_linux:
        hw_rows.append(("GPU", "none detected (CPU mode)"))
    if hw.recommended_max_memory != "0":
        hw_rows.append(("Recommended max_memory", hw.recommended_max_memory))
    fields(out, hw_rows)

    section(out, "Backends")
    llama_path = shutil.which(conf.llama_server_bin)
    mlx_installed = importlib.util.find_spec("mlx_lm") is not None
    uv_path = shutil.which("uv")
    onnx_installed = importlib.util.find_spec("onnx_asr") is not None

    ort_providers: list[str] = []
    if onnx_installed:
        from drove.workers.asr import select_onnx_providers

        ort_providers = select_onnx_providers("auto")

    backend_rows: list[tuple[str, object]] = [
        ("llama-server", llama_path or f"missing ({conf.llama_server_bin!r} not on PATH)"),
    ]
    if hw.is_apple_silicon:
        mlx_status = (
            "installed (mlx-lm)"
            if mlx_installed
            else f"on-demand via uv ({uv_path})"
            if uv_path
            else "missing (install uv or pip install 'drove[mlx]')"
        )
        backend_rows.append(("MLX (Apple Silicon)", mlx_status))
    else:
        backend_rows.append(
            ("MLX (Apple Silicon)", "installed" if mlx_installed else "macOS arm64 only")
        )
    backend_rows.extend(
        [
            (
                "ASR (onnx-asr)",
                f"installed · {', '.join(ort_providers)}" if onnx_installed else "not installed",
            ),
            ("uv (TTS / MLX runtime)", uv_path or "missing"),
            ("ffmpeg (audio codecs)", shutil.which("ffmpeg") or "missing (WAV only)"),
        ]
    )
    fields(out, backend_rows)

    section(out, "Active configuration")
    limits = _effective_limit_labels(conf, hw)
    fields(
        out,
        [
            ("Config file", f"{cfg_path} ({'exists' if cfg_path.exists() else 'defaults'})"),
            ("auto_tune", conf.auto_tune),
            ("max_loaded_models", limits["max_loaded_models"]),
            ("max_memory", limits["max_memory"]),
            (
                "idle_timeout_seconds",
                f"{conf.idle_timeout_seconds}s"
                if conf.idle_timeout_seconds > 0
                else "0 (keep loaded)",
            ),
            ("prompt_cache", conf.prompt_cache),
        ],
    )

    if hw.gpu_warning:
        warning(hw.gpu_warning)

    if not llama_path:
        install_hint = (
            "brew install llama.cpp"
            if hw.is_macos
            else "Install llama.cpp and add llama-server to PATH."
        )
        warning("llama-server was not found on PATH.", next_step=install_hint)

    if hw.recommended_wired_limit_mb is not None:
        hint(
            out,
            f"Unlock ~{_fmt_gib(hw.recommended_wired_limit_mb * 1024**2)} Metal wired memory "
            "for larger models/KV caches: "
            f"sudo sysctl iogpu.wired_limit_mb={hw.recommended_wired_limit_mb} (reset with =0).",
        )
    if hw.is_tunable:
        hint(out, "Preview or persist tuned settings: drove tune --apply")


def _model_arch_summary(profile: GGUFModelProfile) -> str:
    meta = profile.metadata
    parts = [meta.architecture or "gguf"]
    if meta.is_moe:
        if meta.expert_used_count:
            parts.append(f"MoE ({meta.expert_count} experts, {meta.expert_used_count} active)")
        else:
            parts.append(f"MoE ({meta.expert_count} experts)")
    else:
        parts.append("dense")
    if profile.has_ple:
        parts.append("PLE/Engram")
    if meta.block_count:
        parts.append(f"{meta.block_count} layers")
    return " · ".join(parts)


def _model_size_summary(profile: GGUFModelProfile) -> str:
    total = _fmt_gib(profile.total_bytes)
    if profile.ple_bytes > 0:
        return (
            f"{total} ({_fmt_gib(profile.active_weight_bytes)} core + "
            f"{_fmt_gib(profile.ple_bytes)} PLE/Engram)"
        )
    return total


def _tune_model(
    conf: Config,
    hw: HardwareProfile,
    model_name: str,
    *,
    simulated: bool,
    kv_quant: bool,
    apply: bool,
) -> None:
    store = ModelStore(conf.models_dir)
    try:
        primary = store.resolve(model_name)
    except (FileNotFoundError, ValueError) as exc:
        error(str(exc), next_step="List downloaded models: drove models list")
        raise typer.Exit(1) from None

    try:
        current_cfg = load_model_config(primary)
        global_cfg = load_global_model_config(conf.models_dir)
        backend = detect_backend(primary, current_cfg)
    except (ValueError, OSError) as exc:
        error(
            f"Could not read the model configuration for '{model_name}': {exc}",
            next_step=f"Fix or remove {config_path_for_model(primary)} and retry.",
        )
        raise typer.Exit(1) from None
    if backend != BACKEND_LLAMA:
        warning(
            f"Per-model tuning applies to GGUF (llama-server) models; '{model_name}' uses "
            f"the {backend} backend."
        )
        return

    # Same precedence as the server: the sidecar's ple wins over _global.toml's.
    sidecar_dict = current_cfg.to_dict()
    global_dict = global_cfg.to_dict()
    raw_ple = sidecar_dict.get("ple", global_dict.get("ple")) or []
    ple_paths = resolve_model_relative_paths(primary, raw_ple)
    profile = inspect_gguf_model(primary, ple_paths=ple_paths)
    if profile is None:
        error(
            f"Could not read GGUF metadata from {primary}.",
            next_step="Verify the file is a valid GGUF model.",
        )
        raise typer.Exit(1)

    if simulated and shutil.which(conf.llama_server_bin) is None:
        caps = LlamaServerCapabilities(
            cpu_moe=True,
            n_cpu_moe=True,
            moe_cache_mib=True,
            moe_cache_cpu_share=True,
            lazy_mode=True,
            override_tensor=True,
            fit=True,
        )
    else:
        caps = detect_llama_capabilities(conf.llama_server_bin)

    rec = recommend_model_settings(hw, profile, caps, kv_quant=kv_quant)
    rec_settings = dict(rec.settings)
    rec_reasons = dict(rec.reasons)
    notes = list(rec.notes)

    host_defaults = dict(hw.recommended_llama_defaults())
    # Settings the user chose host-wide (config.toml [llama_server], _global.toml)
    # rank below the sidecar, so writing a recommendation over them there would
    # silently override the user's choice. A key the sidecar already sets is
    # per-model already and may be updated.
    raw_overrides = raw_llama_tuning_overrides(
        sidecar_dict.get("extra_args", global_cfg.extra_args) or ()
    )
    llama_set = {key: getattr(conf.llama_server, key) for key in conf.llama_server.model_fields_set}
    host_explicit: dict[str, tuple[str, Any]] = {
        **{k: ("config.toml [llama_server]", v) for k, v in llama_set.items() if v is not None},
        **{k: ("_global.toml", v) for k, v in global_dict.items()},
        **{k: ("extra_args", v) for k, v in raw_overrides.items()},
    }
    # Raw flags come last in the actual command, after all typed settings.
    if "flash_attn" in raw_overrides:
        effective_flash_attn: Any = raw_overrides["flash_attn"]
    elif "flash_attn" in sidecar_dict:
        effective_flash_attn = sidecar_dict["flash_attn"]
    elif "flash_attn" in host_explicit:
        effective_flash_attn = host_explicit["flash_attn"][1]
    else:
        effective_flash_attn = host_defaults.get("flash_attn") if conf.auto_tune else None
    # Unconditional: --apply writes recommendations into the sidecar, so a
    # quantized V cache would replace the sidecar's own value and the model
    # would fail to start with Flash Attention off.
    if drop_flash_attn_dependent(rec_settings, effective_flash_attn):
        rec_reasons.pop("cache_type_v", None)
        notes.append(
            "flash_attn is off, so the V cache stays unquantized (it needs Flash Attention)."
        )
    kept: dict[str, str] = {}
    for key in list(rec_settings):
        if key not in raw_overrides and (key in sidecar_dict or key not in host_explicit):
            continue
        source, value = host_explicit[key]
        kept[key] = (
            f"Already set in {source}"
            if value == rec_settings[key]
            else f"Not written: {source} sets {key} = {value}"
        )
        del rec_settings[key]
    # The clears exist to make room for --fit. When a host-wide setting kept
    # fit from being written, clearing would only lose the user's value.
    configured_fit = sidecar_dict.get("fit", global_dict.get("fit"))
    effective_fit = raw_overrides.get("fit", rec_settings.get("fit", configured_fit))
    fit_on = effective_fit == "on"
    if fit_on:
        # llama-server cannot fit GPU layers with a tensor placement override.
        rec_settings.pop("override_tensor", None)
        rec_reasons.pop("override_tensor", None)
        for cleared in rec.clear_keys:
            host_defaults.pop(cleared, None)

    default_reasons = _llama_default_reasons(hw)

    cleared_reasons: dict[str, str] = {}
    for key in rec.clear_keys if fit_on else ():
        if key in raw_overrides or key in rec_settings:
            continue
        if getattr(current_cfg, key, None) is not None:
            cleared_reasons[key] = (
                "Cleared so --fit can auto-size GPU layers"
                if key == "n_gpu_layers"
                else "Cleared to avoid conflicting with recommended settings"
            )
    # cpu_moe may already be on host-wide (kept above); n_cpu_moe still conflicts.
    effective_cpu_moe = rec_settings.get(
        "cpu_moe", host_explicit["cpu_moe"][1] if "cpu_moe" in kept else None
    )
    if effective_cpu_moe is True and current_cfg.n_cpu_moe is not None:
        cleared_reasons["n_cpu_moe"] = "Cleared because cpu_moe = True offloads all MoE experts"

    combined: dict[str, Any] = {
        **host_defaults,
        **{k: None for k in cleared_reasons},
        **{k: host_explicit[k][1] for k in kept},
        **rec_settings,
    }
    # Host defaults are shown for context but never written: auto_tune applies
    # them at start, and freezing them in a sidecar would shadow config.toml.
    default_label = (
        "auto_tune default; not written"
        if conf.auto_tune
        else "needs auto_tune = true; not written"
    )
    combined_reasons: dict[str, str] = {
        **{
            k: f"{default_reasons[k]} ({default_label})"
            for k in host_defaults
            if k in default_reasons and k not in rec_settings
        },
        **cleared_reasons,
        **rec_reasons,
        **kept,
    }

    ordered_keys = [
        "n_gpu_layers",
        "cpu_moe",
        "n_cpu_moe",
        "moe_cache_mib",
        "moe_cache_cpu_share",
        "load_mode",
        "lazy_mode",
        "override_tensor",
        "fit",
        "cache_type_k",
        "cache_type_v",
        "threads",
        "flash_attn",
        "cache_reuse",
        "cache_ram",
        "batch_size",
        "ubatch_size",
        "no_warmup",
    ]
    rows: list[tuple[str, Any, str]] = [
        (key, combined[key], combined_reasons.get(key, ""))
        for key in ordered_keys
        if key in combined
    ]
    for key, value in combined.items():
        if key not in ordered_keys:
            rows.append((key, value, combined_reasons.get(key, "")))

    sidecar_path = config_path_for_model(primary)
    out = console()
    heading(out, "Model tuning plan", model_name)
    hw_summary = (
        f"Apple Silicon · {_fmt_gib(hw.total_memory_bytes)} unified"
        if hw.is_apple_silicon
        else (
            f"{hw.gpu_name or (hw.gpu_backend or 'GPU').upper()} · "
            f"{_fmt_gib(hw.gpu_vram_bytes)} VRAM · {_fmt_gib(hw.total_memory_bytes)} RAM"
            if hw.gpu_vram_bytes > 0
            else f"CPU mode · {_fmt_gib(hw.total_memory_bytes)} RAM"
        )
    )
    fields(
        out,
        [
            ("Architecture", _model_arch_summary(profile)),
            ("Model size", _model_size_summary(profile)),
            ("Target hardware", hw_summary),
            ("Sidecar config", sidecar_path),
        ],
    )

    plan_table = table("KEY", "CURRENT", "RECOMMENDED", "WHY")
    plan_table.columns[0].style = "cyan"
    for key, recommended, reason in rows:
        current = getattr(current_cfg, key, None)
        cur_label = "unset" if current is None else str(current)
        rec_label = (
            "unset (cleared)"
            if recommended is None
            else ", ".join(recommended)
            if isinstance(recommended, list)
            else str(recommended)
        )
        plan_table.add_row(Text(key), Text(cur_label), Text(rec_label), Text(reason))
    out.print(plan_table)

    for note in notes:
        warning(note)
    if not conf.auto_tune and host_defaults:
        warning(
            "auto_tune is off, so the host defaults above do not apply at start; "
            "enable them with: drove config auto_tune true"
        )
    default_ngl = type(conf.llama_server).model_fields["n_gpu_layers"].default
    if (
        "n_gpu_layers" in rec.clear_keys
        and "n_gpu_layers" in conf.llama_server.model_fields_set
        and conf.llama_server.n_gpu_layers != default_ngl
    ):
        warning(
            f"config.toml sets llama_server.n_gpu_layers = {conf.llama_server.n_gpu_layers}, "
            "which prevents --fit from auto-sizing GPU layers unless cleared."
        )

    if not rec_settings and not cleared_reasons:
        hint(out, "No model-specific settings needed; auto_tune host defaults already apply.")
        return
    if not apply:
        hint(out, f"Write the model-specific settings to {sidecar_path}: add --apply")
        return

    updates: dict[str, Any] = {key: None for key in cleared_reasons}
    updates.update(rec_settings)
    try:
        updated = current_cfg.model_copy(update=updates)
        save_model_config(primary, updated)
    except (ValueError, OSError) as exc:
        error(f"Could not write model configuration to {sidecar_path}: {exc}")
        raise typer.Exit(1) from exc

    summary = f"Applied {len(rec_settings)} model-specific setting(s)"
    if cleared_reasons:
        summary += f" and cleared {len(cleared_reasons)}"
    success(
        f"{summary} in {sidecar_path}.",
        next_step=f"Inspect with drove models config {model_name}.",
    )


def tune(
    ctx: typer.Context,
    model: Annotated[
        str | None,
        typer.Argument(
            help="Optional downloaded model name to tune per-model sidecar settings for.",
            autocompletion=complete_model_name,
        ),
    ] = None,
    memory: Annotated[
        str | None,
        typer.Option(
            "--memory",
            help=(
                "Target system/unified RAM size (e.g. '128GiB'). Keeps the detected OS; "
                "add --platform macos to plan an Apple Silicon profile from another host."
            ),
        ),
    ] = None,
    vram: Annotated[
        str | None,
        typer.Option(
            "--vram",
            help="Target discrete GPU VRAM size on Linux (e.g. '24GiB', '48GiB').",
        ),
    ] = None,
    target_platform: Annotated[
        Literal["auto", "macos", "linux"],
        typer.Option(
            "--platform",
            help="Target OS profile: auto (current host), macos, or linux.",
        ),
    ] = "auto",
    wired_limit_mb: Annotated[
        int | None,
        typer.Option(
            "--wired-limit-mb",
            min=0,
            help="Target macOS iogpu.wired_limit_mb value (0 = default 75% ceiling).",
        ),
    ] = None,
    perf_cores: Annotated[
        int | None,
        typer.Option(
            "--perf-cores", min=1, help="Override physical/performance-core thread count."
        ),
    ] = None,
    keep_loaded: Annotated[
        bool,
        typer.Option(
            "--keep-loaded",
            help="Set idle_timeout_seconds = 0 so loaded models stay warm until evicted.",
        ),
    ] = False,
    kv_quant: Annotated[
        bool,
        typer.Option(
            "--kv-quant",
            help="Quantize llama-server K/V caches to q8_0 (~50% less KV memory & bandwidth).",
        ),
    ] = False,
    apply: Annotated[
        bool,
        typer.Option(
            "--apply",
            help=(
                "Write recommended settings into config.toml, or into the model's "
                "sidecar TOML when MODEL is given."
            ),
        ),
    ] = False,
) -> None:
    """Recommend or apply high-throughput Apple Silicon or Linux settings."""
    conf: Config = ctx.obj["config"]
    cfg_path: Path = ctx.obj["config_path"]
    if model is not None and keep_loaded:
        error(
            "--keep-loaded sets the host-wide idle_timeout_seconds and cannot be combined "
            "with a model.",
            next_step="Run it separately: drove tune --keep-loaded --apply",
        )
        raise typer.Exit(1)
    detected = detect_hardware(conf.llama_server_bin)

    target_bytes = detected.total_memory_bytes
    if memory is not None:
        try:
            target_bytes = parse_size(memory)
        except ValueError as exc:
            error(str(exc), next_step="Example: drove tune --memory 128GiB")
            raise typer.Exit(1) from None
        if target_bytes <= 0:
            error("--memory must be greater than zero.", next_step="Example: --memory 128GiB")
            raise typer.Exit(1)

    target_vram = detected.gpu_vram_bytes
    if vram is not None:
        try:
            target_vram = parse_size(vram)
        except ValueError as exc:
            error(str(exc), next_step="Example: drove tune --vram 24GiB")
            raise typer.Exit(1) from None

    # Pick OS/arch profile:
    # - explicit --platform wins
    # - --vram implies Linux discrete GPU when --platform is auto
    # - --wired-limit-mb (a macOS-only knob) plans an Apple Silicon profile
    # - otherwise keep the detected OS; --memory on a Linux host stays Linux, and
    #   only a host drove cannot tune falls back to an Apple Silicon preview
    linux_arch = detected.arch if detected.is_linux else "x86_64"
    if target_platform == "macos":
        os_name, arch = "Darwin", "arm64"
    elif target_platform == "linux" or vram is not None:
        os_name, arch = "Linux", linux_arch
    elif wired_limit_mb is not None:
        os_name, arch = "Darwin", "arm64"
    elif memory is not None and not detected.is_tunable:
        os_name, arch = "Darwin", "arm64"
    else:
        os_name, arch = detected.os_name, detected.arch
    if wired_limit_mb is not None and os_name != "Darwin":
        warning("--wired-limit-mb only applies to macOS profiles; ignoring it.")
        wired_limit_mb = None

    simulated = (
        os_name != detected.os_name
        or memory is not None
        or vram is not None
        or wired_limit_mb is not None
    )
    gpu_backend: GpuBackend | None
    if os_name == "Darwin" and arch == "arm64":
        gpu_backend = "metal"
        target_vram = 0
    elif target_vram > 0:
        gpu_backend = detected.gpu_backend if detected.gpu_backend in {"cuda", "rocm"} else "cuda"
    else:
        gpu_backend = None

    hw = HardwareProfile(
        os_name=os_name,
        arch=arch,
        total_memory_bytes=target_bytes,
        chip_brand=detected.chip_brand if not simulated else None,
        perf_cores=perf_cores
        if perf_cores is not None
        else (None if simulated and os_name != detected.os_name else detected.perf_cores),
        eff_cores=detected.eff_cores if not simulated else None,
        logical_cpus=detected.logical_cpus if not simulated else None,
        wired_limit_mb=wired_limit_mb if wired_limit_mb is not None else detected.wired_limit_mb,
        gpu_backend=gpu_backend,
        gpu_name=detected.gpu_name if not simulated else None,
        gpu_vram_bytes=target_vram,
        gpu_count=detected.gpu_count if not simulated else (1 if target_vram > 0 else 0),
    )

    if model is not None:
        # Per-model settings (PLE/Engram lazy loading in particular) depend only on
        # RAM and VRAM, so they apply on hosts without host-wide tuning too.
        _tune_model(conf, hw, model, simulated=simulated, kv_quant=kv_quant, apply=apply)
        return

    if not hw.is_tunable:
        warning(
            "Unsupported host for automatic tuning; pass --memory 128GiB or --platform linux "
            "to preview a profile."
        )
        return

    rows = _flatten_recommendations(hw, keep_loaded=keep_loaded, kv_quant=kv_quant)
    out = console()
    if hw.is_apple_silicon:
        subtitle = hw.chip_brand or f"Apple Silicon · {_fmt_gib(hw.total_memory_bytes)}"
        summary_fields = [
            ("Unified memory", _fmt_gib(hw.total_memory_bytes)),
            ("Metal GPU ceiling", _fmt_gib(hw.effective_gpu_budget_bytes)),
            ("Model weight budget", hw.recommended_max_memory),
        ]
    else:
        subtitle = hw.chip_brand or f"Linux ({hw.arch}) · {_fmt_gib(hw.total_memory_bytes)}"
        gpu_summary = (
            f"{hw.gpu_name or (hw.gpu_backend or 'GPU').upper()} · {_fmt_gib(hw.gpu_vram_bytes)}"
            if hw.gpu_vram_bytes > 0
            else "CPU mode (no discrete GPU detected)"
        )
        summary_fields = [
            ("Host RAM", _fmt_gib(hw.total_memory_bytes)),
            ("GPU VRAM", gpu_summary),
            (
                "Model weight budget",
                hw.recommended_max_memory
                if hw.recommended_max_memory != "0"
                else "single-model default",
            ),
        ]
    heading(out, "Tuning plan", subtitle)
    fields(out, summary_fields)

    plan_table = table("KEY", "CURRENT", "RECOMMENDED", "WHY")
    plan_table.columns[0].style = "cyan"
    for key, recommended, reason in rows:
        current = _current_value(conf, key, detected)
        cur_label = "unset" if current is None else str(current)
        plan_table.add_row(Text(key), Text(cur_label), Text(str(recommended)), Text(reason))
    out.print(plan_table)

    if hw.recommended_wired_limit_mb is not None:
        hint(
            out,
            f"Optional macOS wired-memory boost (~90% RAM): "
            f"sudo sysctl iogpu.wired_limit_mb={hw.recommended_wired_limit_mb}, "
            f"then re-run drove tune --wired-limit-mb {hw.recommended_wired_limit_mb} --apply",
        )
    if detected.gpu_warning and not simulated:
        warning(detected.gpu_warning)

    if not apply:
        hint(out, f"Write these settings to {cfg_path}: add --apply")
        return

    applied: list[str] = []
    try:
        for key, recommended, _ in rows:
            set_config_value(key, recommended, cfg_path)
            applied.append(key)
    except (ConfigError, ValueError, OSError) as exc:
        landed = ", ".join(applied) if applied else "none"
        error(
            f"Could not write tuned configuration at {key}: {exc}",
            next_step=f"Already applied: {landed}. Fix the error and re-run drove tune --apply.",
        )
        raise typer.Exit(1) from exc

    success(
        f"Applied {len(rows)} tuned setting(s) to {cfg_path}.",
        next_step="Inspect with drove config or start drove serve.",
    )
