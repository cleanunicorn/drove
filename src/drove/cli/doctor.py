"""Hardware diagnostics (``drove doctor``) and tuning planner (``drove tune``)."""

from __future__ import annotations

import importlib.util
import logging
import os
import platform
import shlex
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NoReturn

import typer
from rich.text import Text

from drove.backend import BACKEND_CLEF, BACKEND_LLAMA, BACKEND_MLX, detect_backend
from drove.cli.logo import banner
from drove.cli.models import _drove_command, _valid_name, complete_model_name
from drove.cli.output import (
    console,
    error,
    fields,
    heading,
    hint,
    info,
    section,
    success,
    table,
    warning,
)
from drove.config import Config, ConfigError, parse_size, set_config_value
from drove.gguf import GGUFModelProfile, inspect_gguf_model, uses_sliding_window_attention
from drove.hardware import (
    GpuBackend,
    HardwareProfile,
    LlamaServerCapabilities,
    detect_hardware,
    detect_llama_capabilities,
    drop_flash_attn_dependent,
    effective_eviction_limits,
    gguf_gpu_budget,
    recommend_mlx_context,
    recommend_mlx_settings,
    recommend_model_settings,
    runtime_device_sizes,
    runtime_free_memory,
)
from drove.model_config import (
    SPECULATIVE_CONFIG_KEYS,
    WORKLOAD_KEYS,
    ModelConfig,
    Workload,
    config_path_for_model,
    global_config_path,
    has_explicit_speculative,
    load_global_model_config,
    load_model_config,
    raw_llama_tuning_overrides,
    resolve_active_mmproj_path,
    resolve_model_relative_paths,
    save_model_config,
)
from drove.model_store import (
    ModelStore,
    estimate_primary_memory,
    mlx_model_dir,
    read_mlx_text_config,
    resolve_draft_model,
)
from drove.runtime_build import auto_backend, inspect_build_tools
from drove.runtimes import diagnostic_binary, resolve_binary
from drove.workload import recommend_workload, workload_context

if TYPE_CHECKING:
    from drove.bench import BenchReport
    from drove.bench_results import SavedBenchmark
    from drove.cli.bench import BenchOptions as _BenchOptions


def benchmark_model_settings(*args: Any, **kwargs: Any) -> BenchReport:
    """Lazy wrapper so `drove doctor` doesn't import drove.bench eagerly."""
    from drove.bench import benchmark_model_settings as _benchmark_model_settings

    return _benchmark_model_settings(*args, **kwargs)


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


def _chat_client_status() -> str:
    """Follow chat's lookup order without downloading, building or running a client."""
    from drove.chat_binary import BuildUnavailable, prebuilt_client, standalone_client

    try:
        client = standalone_client()
    except BuildUnavailable as exc:
        return f"invalid override. {exc}"
    if client:
        return (
            f"DROVE_CHAT_BIN={client}" if "DROVE_CHAT_BIN" in os.environ else f"standalone {client}"
        )
    cached = prebuilt_client(download=False)
    if cached:
        return f"cached {cached}"
    return "no local client (needs a prebuilt binary or a source build)"


def _server_proxy_status() -> str:
    """Follow the server's lookup order without downloading or building a proxy."""
    from drove.proxy_binary import ProxyBinaryError, local_proxy_binary

    try:
        proxy = local_proxy_binary()
    except ProxyBinaryError as exc:
        return f"unavailable. {exc}"
    if proxy is None:
        return "no local proxy (the server needs a prebuilt binary or a source build)"
    return f"{proxy.label} {proxy.problem}" if proxy.problem else proxy.label


def doctor(ctx: typer.Context) -> None:
    """Inspect hardware, backends, the server proxy, the chat client and build tools."""
    conf: Config = ctx.obj["config"]
    cfg_path: Path = ctx.obj["config_path"]
    banner()
    selected = diagnostic_binary(conf)
    hw = detect_hardware(selected or conf.llama_server_bin)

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
    llama_path = shutil.which(selected)
    mlx_installed = importlib.util.find_spec("mlx_lm") is not None
    uv_path = shutil.which("uv")
    onnx_installed = importlib.util.find_spec("onnx_asr") is not None

    ort_providers: list[str] = []
    if onnx_installed:
        from drove.workers.asr import select_onnx_providers

        ort_providers = select_onnx_providers("auto")

    missing = f"missing ({selected!r} not on PATH)" if selected else f"{conf.runtime!r} unavailable"
    backend_rows: list[tuple[str, object]] = [("llama-server", llama_path or missing)]
    build_backend = auto_backend(hw)
    tools = inspect_build_tools(build_backend)
    build_status = "\n".join(tools.problems) or "tools available"
    if tools.nvcc and "nvcc" in tools.versions:
        build_status = f"nvcc {tools.nvcc} · {build_status}"
    backend_rows.append((f"llama.cpp build ({build_backend.upper()})", build_status))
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
    from drove.chat_binary import inspect_go_toolchain

    go_info, go_old = inspect_go_toolchain()
    if go_info:
        go_status = f"{go_info[0]} ({go_info[2]})"
    else:
        detail = f"outdated: {go_old[0]} ({go_old[1]})" if go_old else "missing"
        go_status = f"{detail} · source builds need Go 1.25+ (make install-go)"
    backend_rows.extend(
        [
            (
                "ASR (onnx-asr)",
                f"installed · {', '.join(ort_providers)}" if onnx_installed else "not installed",
            ),
            ("uv (TTS / MLX runtime)", uv_path or "missing"),
            ("Server proxy", _server_proxy_status()),
            ("Chat client", _chat_client_status()),
            ("Go compiler", go_status),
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

    if not selected:
        warning(f"Runtime {conf.runtime!r} is unavailable.", next_step="drove runtime doctor")
    elif not llama_path:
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
    if profile.has_mtp:
        parts.append("MTP")
    if meta.block_count:
        parts.append(f"{meta.block_count} layers")
    return " · ".join(parts)


def _model_size_summary(profile: GGUFModelProfile) -> str:
    total = _fmt_gib(profile.total_bytes)
    if profile.ple_bytes > 0 or profile.mmproj_bytes > 0:
        core = max(0, profile.active_weight_bytes - profile.mmproj_bytes)
        parts = [f"{_fmt_gib(core)} core"]
        if profile.mmproj_bytes > 0:
            parts.append(f"{_fmt_gib(profile.mmproj_bytes)} mmproj")
        if profile.ple_bytes > 0:
            parts.append(f"{_fmt_gib(profile.ple_bytes)} PLE/Engram")
        return f"{total} ({' + '.join(parts)})"
    return total


def _hw_summary_label(hw: HardwareProfile) -> str:
    if hw.is_apple_silicon:
        return f"Apple Silicon · {_fmt_gib(hw.total_memory_bytes)} unified"
    if hw.gpu_vram_bytes > 0:
        return (
            f"{hw.gpu_name or (hw.gpu_backend or 'GPU').upper()} · "
            f"{_fmt_gib(hw.gpu_vram_bytes)} VRAM · {_fmt_gib(hw.total_memory_bytes)} RAM"
        )
    return f"CPU mode · {_fmt_gib(hw.total_memory_bytes)} RAM"


def _tune_mlx_model(
    models_dir: Path,
    hw: HardwareProfile,
    model_name: str,
    primary: Path,
    current_cfg: ModelConfig,
    global_dict: dict[str, Any],
    *,
    kv_quant: bool,
    workload: Workload,
    apply: bool,
    fixed_keys: set[str] | None = None,
    fixed_values: dict[str, Any] | None = None,
) -> bool:
    """Preview or write MLX per-model tuning settings; return True when changes apply."""
    locked = set(fixed_keys or ())
    pinned = dict(fixed_values or {})
    locked.update(pinned.keys())

    weight_bytes = estimate_primary_memory(primary, current_cfg)
    rec = recommend_mlx_settings(hw, weight_bytes, kv_quant=kv_quant)
    rec_settings = dict(rec.settings)
    rec_reasons = dict(rec.reasons)
    previous = current_cfg.tuned_keys - locked
    sidecar_dict = {k: v for k, v in current_cfg.to_dict().items() if k not in previous}
    sidecar_dict.update(pinned)
    for fkey in locked - pinned.keys():
        rec_settings.pop(fkey, None)
        rec_reasons.pop(fkey, None)
    for fkey, fval in pinned.items():
        rec_settings[fkey] = fval
        rec_reasons[fkey] = "Pinned via --fix"
    kept: dict[str, str] = {}
    if sidecar_dict.get("model_draft", global_dict.get("model_draft")):
        rec_settings.pop("mlx_kv_bits", None)
        if kv_quant:
            warning("The MLX worker disables KV quantization with a draft model.")
    for key in list(rec_settings):
        if key not in sidecar_dict and key in global_dict:
            val = global_dict[key]
            kept[key] = (
                "Already set in _global.toml"
                if val == rec_settings[key]
                else f"Not written: _global.toml sets {key} = {val}"
            )
            del rec_settings[key]

    effective = {**global_dict, **sidecar_dict, **rec_settings}
    if "ctx_size" not in effective and hw.is_apple_silicon:
        draft = None
        if ref := effective.get("model_draft"):
            try:
                path = resolve_draft_model(models_dir, primary, ref)
                draft = (
                    estimate_primary_memory(path, models_dir=models_dir),
                    read_mlx_text_config(mlx_model_dir(path)),
                )
            except OSError, ValueError:
                draft = (0, {})
            if not draft[0]:
                warning("Skipping ctx_size because the MLX draft model could not be sized.")
        context = recommend_mlx_context(
            hw,
            weight_bytes,
            read_mlx_text_config(mlx_model_dir(primary)),
            effective.get("mlx_kv_bits"),
            draft=draft,
        )
        if context := workload_context(context, workload, mlx=True):
            if "ctx_size" not in locked:
                rec_settings["ctx_size"], rec_reasons["ctx_size"] = context
    managed = {k: v for k, v in rec_settings.items() if k == "ctx_size" and k not in locked}
    if "ctx_size" in previous and "ctx_size" not in managed:
        if hw.is_apple_silicon or "ctx_size" in global_dict:
            rec_settings["ctx_size"] = None
            rec_reasons["ctx_size"] = "Clear previous tuning because no context could be sized"
        else:
            # A non-Apple host cannot resize the cache. Preserve ownership if
            # --kv-quant writes an unrelated setting.
            managed["ctx_size"] = current_cfg.ctx_size

    sidecar_path = config_path_for_model(primary)
    out = console()
    heading(out, "Model tuning plan", model_name)
    fields(
        out,
        [
            ("Architecture", "MLX safetensors (Apple Silicon)"),
            ("Model size", _fmt_gib(weight_bytes)),
            ("Target hardware", _hw_summary_label(hw)),
            ("Workload", workload),
            ("Sidecar config", sidecar_path),
        ],
    )
    combined = {**{k: global_dict[k] for k in kept}, **rec_settings}
    combined_reasons = {**rec_reasons, **kept}
    if "ctx_size" in effective:
        combined["ctx_size"] = effective["ctx_size"]
        source = "sidecar" if "ctx_size" in sidecar_dict else "_global.toml"
        combined_reasons["ctx_size"] = (
            "Clear previous tuning to use _global.toml"
            if "ctx_size" in previous
            else f"Already set in {source}"
        )
    if combined:
        plan_table = table("KEY", "CURRENT", "RECOMMENDED", "WHY")
        plan_table.columns[0].style = "cyan"
        for key, recommended in combined.items():
            current = getattr(current_cfg, key, None)
            cur_label = "unset" if current is None else str(current)
            plan_table.add_row(
                Text(key),
                Text(cur_label),
                Text("unset (cleared)" if recommended is None else str(recommended)),
                Text(combined_reasons.get(key, "")),
            )
        out.print(plan_table)

    pending_writes = {k: v for k, v in rec_settings.items() if getattr(current_cfg, k, None) != v}
    pinned_unmanaged = bool(locked & current_cfg.tuned_keys)
    if not pending_writes and not pinned_unmanaged and workload == current_cfg.workload:
        if rec_settings:
            hint(out, f"Already tuned; {sidecar_path} matches all recommended settings.")
        else:
            hint(out, "No model-specific MLX settings needed for this hardware profile.")
        return False
    if not apply:
        hint(out, f"Write the model-specific settings to {sidecar_path}: add --apply")
        return True

    try:
        updated = current_cfg.model_copy(update=pending_writes)
        save_model_config(primary, updated, workload=workload, tuned=managed)
    except (ValueError, OSError) as exc:
        error(f"Could not write model configuration to {sidecar_path}: {exc}")
        raise typer.Exit(1) from exc

    success(
        f"Saved {workload} tuning in {sidecar_path}.",
        next_step=f"Inspect with drove models config {model_name}.",
    )
    return True


def _load_global_cfg_or_exit(models_dir: Path) -> ModelConfig:
    try:
        return load_global_model_config(models_dir)
    except (ValueError, OSError) as exc:
        gpath = global_config_path(models_dir)
        error(
            f"Could not read global model configuration {gpath}: {exc}",
            next_step=f"Fix or remove {gpath} and retry.",
        )
        raise typer.Exit(1) from None


def _tune_clef_model(
    conf: Config,
    hw: HardwareProfile,
    name: str,
    primary: Path,
    current: ModelConfig,
    defaults: ModelConfig,
    *,
    simulated: bool,
    apply: bool,
) -> bool:
    """Let the patched runtime fit layers at load time, keeping Clef's batch intact."""
    effective = defaults.layered(current.to_dict())
    out = console()
    section(out, f"Clef · {name}")
    try:
        profile = inspect_gguf_model(primary, models_dir=conf.models_dir)
        if profile is None:
            raise ValueError(f"Could not read GGUF metadata from {primary}")
        devices: tuple[int, ...]
        if simulated:
            devices = (hw.effective_gpu_budget_bytes,) if hw.effective_gpu_budget_bytes else ()
            binary = "simulated"
        else:
            binary = resolve_binary(conf, effective.runtime, clef=True)
            devices = runtime_free_memory(binary)
        fields(
            out,
            [
                ("Clef backbone", binary),
                ("Context / batch", effective.ctx_size or 8192),
                ("GGUF weights", _fmt_gib(profile.total_bytes)),
            ],
        )
        if defaults.n_gpu_layers is not None or (current.fit is None and defaults.fit == "off"):
            warning("Keeping explicit _global.toml placement. Remove it to allow Clef fitting.")
            return False
        changes: dict[str, Any]
        if devices:
            if not simulated:
                caps = detect_llama_capabilities(binary)
                if not (caps.fit and caps.fit_target):
                    raise ValueError(
                        "Clef runtime requires --fit and --fit-target for automatic placement"
                    )
            target = effective.fit_target if effective.fit_target is not None else "1536"
            targets = [int(value) for value in target.split(",")]
            if len(targets) == 1:
                targets *= len(devices)
            if len(targets) != len(devices) or min(targets) < 0:
                raise ValueError(
                    "fit_target must be nonnegative MiB per device or one shared value"
                )
            budget = sum(
                max(0, free - reserve * 1024**2)
                for free, reserve in zip(devices, targets, strict=True)
            )
            gpu = min(profile.total_bytes, budget)
            fields(
                out,
                [
                    ("Free GPU memory", _fmt_gib(sum(devices))),
                    ("GPU weights (upper bound)", _fmt_gib(gpu)),
                    ("CPU weights (lower bound)", _fmt_gib(profile.total_bytes - gpu)),
                ],
            )
            out.print(f"fit = on, fit_target = {target} MiB. Size GPU layers at launch.")
            if current.n_gpu_layers is not None:
                out.print(
                    f"Clear fixed n_gpu_layers = {current.n_gpu_layers} for automatic fitting."
                )
            changes = {"fit": "on", "n_gpu_layers": None}
            if effective.fit_target is None:
                changes["fit_target"] = target
        else:
            out.print("CPU only · n_gpu_layers = 0 (no GPU visible to this runtime)")
            changes = {"n_gpu_layers": 0}
        updated = current.model_copy(update=changes)
        if updated.to_dict() == current.to_dict():
            hint(out, "Already tuned.")
            return False
        if apply:
            save_model_config(primary, updated)
            success(f"Applied Clef settings for {name}.")
        else:
            hint(out, "Add --apply to write Clef settings.")
        return True
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        error(f"Could not tune Clef model '{name}': {exc}")
        raise typer.Exit(1) from exc


def _selected_device_sizes(totals: dict[str, int], device: str | None) -> tuple[int, ...]:
    """Order memory totals as llama-server indexes the selected devices."""
    if device is None:
        return tuple(totals.values())
    names = [name.strip() for name in device.split(",")]
    if len(set(names)) != len(names) or any(name not in totals for name in names):
        return ()
    return tuple(totals[name] for name in names)


def _draft_model_path(
    conf: Config, primary: Path, effective: dict[str, Any], raw_overrides: dict[str, Any]
) -> Path | None:
    """Locate the configured draft model, or None when it cannot be resolved."""
    ref = effective.get("model_draft")
    # Raw flags go straight to llama-server. Relative raw paths are
    # process-relative and cannot be resolved as model store names.
    if not ref or ("model_draft" in raw_overrides and not Path(ref).is_absolute()):
        return None
    try:
        return resolve_draft_model(conf.models_dir, primary, ref)
    except OSError, ValueError:
        return None


def _tune_model(
    conf: Config,
    hw: HardwareProfile,
    model_name: str,
    *,
    simulated: bool,
    kv_quant: bool,
    workload: Workload | None,
    apply: bool,
    fixed_keys: set[str] | None = None,
    fixed_values: dict[str, Any] | None = None,
    bench_opts: _BenchOptions | None = None,
    bench_reports: list[BenchReport] | None = None,
    resolved: tuple[Path, ModelConfig, ModelConfig, str] | None = None,
    device_cache: dict[str, dict[str, int]] | None = None,
) -> bool:
    """Preview or write per-model tuning; return True when model-specific updates exist."""
    if resolved is not None:
        primary, current_cfg, global_cfg, backend = resolved
    else:
        store = ModelStore(conf.models_dir)
        try:
            # An alias such as org/repo can match several quants. Name the one chosen.
            model_name, primary = store.locate(model_name)
        except (FileNotFoundError, ValueError) as exc:
            error(str(exc), next_step="List downloaded models: drove models list")
            raise typer.Exit(1) from None

        global_cfg = _load_global_cfg_or_exit(conf.models_dir)
        try:
            current_cfg = load_model_config(primary)
            effective_cfg = global_cfg.layered(current_cfg.to_dict())
            backend = detect_backend(primary, effective_cfg)
        except (ValueError, OSError) as exc:
            error(
                f"Could not read the model configuration for '{model_name}': {exc}",
                next_step=f"Fix or remove {config_path_for_model(primary)} and retry.",
            )
            raise typer.Exit(1) from None

    bench_enabled = bench_opts is not None and bench_opts.enabled
    saved: SavedBenchmark | None = None
    if bench_opts is not None and bench_opts.apply_last:
        from drove.bench import parse_fixed_params
        from drove.cli.bench import load_saved_result, local_time

        saved = load_saved_result(conf, model_name, bench_opts)
        info(f"Using the benchmark of '{saved.model}' saved on {local_time(saved)}.")
        # Rebuild the plan the benchmark started from, then overlay its results.
        kv_quant = saved.kv_quant
        workload = saved.report.workload
        fixed_keys, fixed_values = parse_fixed_params(saved.fix)
        if saved.perf_cores is not None:
            hw = replace(hw, perf_cores=saved.perf_cores)
    host_hw = hw
    if saved is not None and not saved.evidence.hardware_changes(hw):
        # Small drifts in reported memory must not change the recommendations.
        hw = saved.evidence.hardware

    locked = set(fixed_keys or ())
    pinned = dict(fixed_values or {})
    locked.update(pinned.keys())

    if backend == BACKEND_CLEF:
        if bench_enabled:
            warning(f"Skipping Clef decision model '{model_name}' during benchmarking.")
            return False
        return _tune_clef_model(
            conf, hw, model_name, primary, current_cfg, global_cfg, simulated=simulated, apply=apply
        )
    global_dict = global_cfg.to_dict()
    workload = workload or current_cfg.workload
    if backend == BACKEND_MLX:
        if bench_enabled:
            warning(f"Skipping MLX model '{model_name}' (benchmarking targets GGUF).")
            return False
        return _tune_mlx_model(
            conf.models_dir,
            hw,
            model_name,
            primary,
            current_cfg,
            global_dict,
            kv_quant=kv_quant,
            workload=workload,
            apply=apply,
            fixed_keys=locked,
            fixed_values=pinned,
        )
    if backend != BACKEND_LLAMA:
        warning(
            f"Per-model tuning applies to GGUF (llama-server) and MLX models; "
            f"'{model_name}' uses the {backend} backend."
        )
        return False

    # Same precedence as the server: sidecar > _global.toml > config.toml [llama_server].
    previous = current_cfg.tuned_keys - locked
    sidecar_dict = {k: v for k, v in current_cfg.to_dict().items() if k not in previous}
    sidecar_dict.update(pinned)
    effective_extra_args = sidecar_dict.get("extra_args", global_cfg.extra_args) or ()
    try:
        raw_ple = sidecar_dict.get("ple", global_dict.get("ple")) or []
        ple_paths = resolve_model_relative_paths(primary, raw_ple, models_dir=conf.models_dir)
        mmproj_path = resolve_active_mmproj_path(
            primary,
            sidecar_dict.get("mmproj", global_dict.get("mmproj")),
            effective_extra_args,
            models_dir=conf.models_dir,
        )
        profile = inspect_gguf_model(
            primary,
            ple_paths=ple_paths,
            mmproj_path=mmproj_path,
            models_dir=conf.models_dir,
        )
    except ValueError as exc:
        error(
            f"Could not resolve companion paths for '{model_name}': {exc}",
            next_step=f"Check mmproj/ple in {config_path_for_model(primary)}.",
        )
        raise typer.Exit(1) from None
    if profile is None:
        error(
            f"Could not read GGUF metadata from {primary}.",
            next_step="Verify the file is a valid GGUF model.",
        )
        raise typer.Exit(1)

    selected = diagnostic_binary(conf, current_cfg.runtime or global_cfg.runtime)
    if simulated and shutil.which(selected) is None:
        caps = LlamaServerCapabilities(
            cpu_moe=True,
            n_cpu_moe=True,
            moe_cache_mib=True,
            moe_cache_cpu_share=True,
            lazy_mode=True,
            override_tensor=True,
            fit=True,
            fit_ctx=True,
            fit_target=True,
            ctx_checkpoints=True,
            draft_mtp=True,
        )
    else:
        caps = detect_llama_capabilities(selected)

    raw_overrides = raw_llama_tuning_overrides(effective_extra_args)
    for key in pinned.keys() & raw_overrides.keys():
        if pinned[key] != raw_overrides[key]:
            error(
                f"--fix {key} conflicts with extra_args for {model_name}.",
                next_step="Remove the conflicting raw flag or use its value.",
            )
            raise typer.Exit(1)
    placement = {**global_dict, **sidecar_dict, **raw_overrides}
    device = placement.get("device")
    devices: tuple[int, ...] = ()
    if not simulated and device != "none" and (hw.gpu_count > 1 or device):
        if device_cache is None:
            device_cache = {}
        if selected not in device_cache:
            device_cache[selected] = runtime_device_sizes(selected)
        devices = _selected_device_sizes(device_cache[selected], device)
    vram = gguf_gpu_budget(hw, placement, devices)
    if vram and devices and not hw.is_apple_silicon:
        count = 1 if placement.get("split_mode") in ("none", "row") else len(devices)
        hw = replace(hw, gpu_vram_bytes=vram, gpu_count=count)
    rec = recommend_model_settings(hw, profile, caps, kv_quant=kv_quant)
    rec_settings = dict(rec.settings)
    rec_reasons = dict(rec.reasons)
    notes = list(rec.notes)

    host_defaults = dict(hw.recommended_llama_defaults())
    # Settings the user chose host-wide (config.toml [llama_server], _global.toml)
    # rank below the sidecar, so writing a recommendation over them there would
    # silently override the user's choice. A key the sidecar already sets is
    # per-model already and may be updated.
    llama_set = {key: getattr(conf.llama_server, key) for key in conf.llama_server.model_fields_set}
    if "cache_ram" in rec_settings and llama_set.get("cache_ram") == hw.recommended_cache_ram_mb:
        # Written by host-wide tuning, not chosen by the user (see resolve_llama_tuning_layer).
        del llama_set["cache_ram"]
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
    kept: dict[str, tuple[Any, str]] = {}
    cleared_reasons: dict[str, str] = {}
    if "spec_type" in rec_settings:
        # 1. Host-wide model_draft or n-gram sizes (or raw --spec-type/--model-draft) take priority
        # unless the sidecar itself sets a custom non-MTP spec_type.
        host_spec_conflict = next(
            (
                skey
                for skey in SPECULATIVE_CONFIG_KEYS
                if skey in host_explicit
                and (
                    skey in raw_overrides or skey != "spec_type" or "spec_type" not in sidecar_dict
                )
            ),
            None,
        )
        if host_spec_conflict is not None and not (
            "spec_type" in sidecar_dict and sidecar_dict["spec_type"] != rec_settings["spec_type"]
        ):
            source, value = host_explicit[host_spec_conflict]
            reason = (
                f"Already set in {source}"
                if host_spec_conflict == "spec_type" and value == rec_settings["spec_type"]
                else f"Not written: {source} sets {host_spec_conflict} = {value}"
            )
            kept[host_spec_conflict] = (value, reason)
            if (
                sidecar_dict.get("spec_type") == rec_settings["spec_type"]
                and host_spec_conflict != "spec_type"
            ):
                cleared_reasons["spec_type"] = (
                    f"Cleared because {source} sets {host_spec_conflict} = {value}"
                )
            del rec_settings["spec_type"]
            rec_reasons.pop("spec_type", None)
        elif has_explicit_speculative(sidecar_dict) and (
            sidecar_dict.get("spec_type") != rec_settings["spec_type"]
            or any(
                sidecar_dict.get(k) is not None
                for k in ("model_draft", "spec_ngram_size_n", "spec_ngram_size_m")
            )
        ):
            for skey in SPECULATIVE_CONFIG_KEYS:
                if skey in sidecar_dict:
                    kept[skey] = (
                        sidecar_dict[skey],
                        f"Not written: sidecar sets {skey} = {sidecar_dict[skey]}",
                    )
                    break
            del rec_settings["spec_type"]
            rec_reasons.pop("spec_type", None)

    if (
        "cpu_moe" in rec_settings
        and "n_cpu_moe" in host_explicit
        and ("n_cpu_moe" in raw_overrides or "cpu_moe" not in sidecar_dict)
    ):
        source, value = host_explicit["n_cpu_moe"]
        kept["n_cpu_moe"] = (value, f"Not written: {source} sets n_cpu_moe = {value}")
        for dropped in ("cpu_moe", "moe_cache_mib", "moe_cache_cpu_share"):
            rec_settings.pop(dropped, None)
            rec_reasons.pop(dropped, None)
    if (
        "n_cpu_moe" in rec_settings
        and "cpu_moe" in host_explicit
        and ("cpu_moe" in raw_overrides or "n_cpu_moe" not in sidecar_dict)
    ):
        source, value = host_explicit["cpu_moe"]
        kept["cpu_moe"] = (value, f"Not written: {source} sets cpu_moe = {value}")
        rec_settings.pop("n_cpu_moe", None)
        rec_reasons.pop("n_cpu_moe", None)

    # Like the server, never pair a recommended --fit with a host-wide tensor
    # placement override: only the sidecar's own overrides are cleared for fit.
    if sidecar_dict.get("fit") == "off":
        rec_settings.pop("fit", None)
        rec_reasons.pop("fit", None)
    if "fit" in rec_settings and "fit" not in sidecar_dict and "fit" not in host_explicit:
        for okey in ("cpu_moe", "n_cpu_moe", "override_tensor"):
            # Even a host value the sidecar shadows today would resurface once the
            # clears below remove the sidecar's own override for fit.
            if okey not in host_explicit:
                continue
            source, value = host_explicit[okey]
            if okey == "cpu_moe":
                active = value is True
            elif okey == "n_cpu_moe":
                active = value is not None
            else:
                active = bool(value)
            if active:
                reason = f"Set in {source}; fit not written alongside a tensor override"
                if okey in sidecar_dict and okey not in raw_overrides:
                    # The sidecar's value is what runs today; show it, not the host's.
                    notes.append(f"{source} sets {okey} = {value}; fit not written alongside it.")
                else:
                    kept.setdefault(okey, (value, reason))
                del rec_settings["fit"]
                rec_reasons.pop("fit", None)
                break

    for key in list(rec_settings):
        if key not in raw_overrides and (key in sidecar_dict or key not in host_explicit):
            continue
        source, value = host_explicit[key]
        kept[key] = (
            value,
            f"Already set in {source}"
            if value == rec_settings[key]
            else f"Not written: {source} sets {key} = {value}",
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
        if "fit" in rec_settings:
            if "override_tensor" not in raw_overrides and current_cfg.override_tensor is not None:
                cleared_reasons["override_tensor"] = "Cleared so --fit can auto-size GPU layers"
            if (
                "cpu_moe" not in rec_settings
                and "cpu_moe" not in raw_overrides
                and current_cfg.cpu_moe is not None
            ):
                cleared_reasons["cpu_moe"] = "Cleared so --fit can auto-size GPU layers"
            if (
                "n_cpu_moe" not in rec_settings
                and "n_cpu_moe" not in raw_overrides
                and current_cfg.n_cpu_moe is not None
            ):
                cleared_reasons["n_cpu_moe"] = "Cleared so --fit can auto-size GPU layers"
        for cleared in rec.clear_keys:
            host_defaults.pop(cleared, None)

    default_reasons = _llama_default_reasons(hw)

    for key in rec.clear_keys if fit_on else ():
        if key in raw_overrides or key in rec_settings:
            continue
        if getattr(current_cfg, key, None) is not None:
            cleared_reasons[key] = (
                "Cleared so --fit can auto-size GPU layers"
                if key == "n_gpu_layers"
                else "Cleared to avoid conflicting with recommended settings"
            )
    # cpu_moe and n_cpu_moe conflict in either direction when one is recommended.
    if (
        rec_settings.get("cpu_moe") is True
        and "n_cpu_moe" not in raw_overrides
        and current_cfg.n_cpu_moe is not None
    ):
        cleared_reasons["n_cpu_moe"] = "Cleared because cpu_moe = True offloads all MoE experts"
    if (
        rec_settings.get("n_cpu_moe") is not None
        and "cpu_moe" not in raw_overrides
        and current_cfg.cpu_moe is not None
    ):
        cleared_reasons["cpu_moe"] = (
            "Cleared because n_cpu_moe offloads only overflowing MoE layers"
        )

    # When full MoE CPU offloading is not active (e.g. host cpu_moe = false, n_cpu_moe, or fit),
    # a full-VRAM MoE expert cache does not apply and any stale sidecar cache must be cleared.
    sidecar_cpu_moe = None if "cpu_moe" in cleared_reasons else sidecar_dict.get("cpu_moe")
    sidecar_n_cpu_moe = None if "n_cpu_moe" in cleared_reasons else sidecar_dict.get("n_cpu_moe")
    effective_cpu_moe = raw_overrides.get(
        "cpu_moe",
        rec_settings.get(
            "cpu_moe",
            kept["cpu_moe"][0]
            if "cpu_moe" in kept
            else (sidecar_cpu_moe if sidecar_cpu_moe is not None else global_dict.get("cpu_moe")),
        ),
    )
    effective_n_cpu_moe = raw_overrides.get(
        "n_cpu_moe",
        rec_settings.get(
            "n_cpu_moe",
            kept["n_cpu_moe"][0]
            if "n_cpu_moe" in kept
            else (
                sidecar_n_cpu_moe if sidecar_n_cpu_moe is not None else global_dict.get("n_cpu_moe")
            ),
        ),
    )
    if effective_cpu_moe is not True or effective_n_cpu_moe is not None:
        for cache_key in ("moe_cache_mib", "moe_cache_cpu_share"):
            rec_settings.pop(cache_key, None)
            rec_reasons.pop(cache_key, None)
            if cache_key not in raw_overrides and getattr(current_cfg, cache_key, None) is not None:
                cleared_reasons[cache_key] = (
                    "Cleared because full MoE CPU offloading (cpu_moe = true) is not active"
                )

    # Size the cache for the actual plan, including Flash Attention restrictions,
    # explicit cache types and any placement settings cleared above.
    effective = {
        **{k: v for k, v in llama_set.items() if v is not None},
        **global_dict,
        **{k: v for k, v in sidecar_dict.items() if k not in cleared_reasons},
        **rec_settings,
        **raw_overrides,
    }
    size_context = (
        not fit_on and "ctx_size" not in effective and "kv_unified_per_slot" not in effective
    )
    if size_context and vram is None and device != "none" and effective.get("n_gpu_layers") != 0:
        notes.append("Skipping ctx_size because GPU placement could not be determined.")
    draft = None
    draft_path = _draft_model_path(conf, primary, effective, raw_overrides)
    if size_context and effective.get("model_draft"):
        try:
            if draft_path is not None:
                draft = inspect_gguf_model(draft_path, models_dir=conf.models_dir)
        except OSError, ValueError:
            pass
        if draft is None:
            notes.append("Skipping ctx_size because the draft model could not be sized.")
        elif effective.get("device_draft", device) not in (device, "none"):
            notes.append("Skipping ctx_size because the draft uses a different GPU selection.")
    plan = recommend_workload(
        hw,
        profile,
        caps,
        effective,
        workload,
        simulated=simulated,
        devices_mib=devices,
        draft=draft,
        lock_weights=saved.lock_weights if saved is not None else None,
    )
    # When the model fits on a later target, release a tuner-selected --fit
    # along with its margins so the fixed context can take over again.
    managed = dict(plan.settings)
    if "fit" in rec_settings and "fit" not in sidecar_dict:
        managed["fit"] = rec_settings["fit"]
    rec_settings.update(plan.settings)
    rec_reasons.update(plan.reasons)
    for fkey in sorted(locked - pinned.keys()):
        rec_settings.pop(fkey, None)
        rec_reasons.pop(fkey, None)
        cleared_reasons.pop(fkey, None)
        if fkey not in sidecar_dict and fkey not in host_explicit and fkey not in host_defaults:
            notes.append(f"--fix {fkey}: not currently set; keeping it unset.")
    for fkey, fval in pinned.items():
        rec_settings[fkey] = fval
        rec_reasons[fkey] = "Pinned via --fix"
        cleared_reasons.pop(fkey, None)
    for fkey in locked:
        managed.pop(fkey, None)
    for key in sorted(previous - rec_settings.keys()):
        cleared_reasons[key] = "Remove previous tuning so inherited or runtime settings apply"

    # Shared by the header that starts a benchmark and the one that opens the plan.
    model_rows: list[tuple[str, object]] = [
        ("Architecture", _model_arch_summary(profile)),
        ("Model size", _model_size_summary(profile)),
        ("Target hardware", _hw_summary_label(hw)),
        ("Workload", workload),
    ]
    bench_report: BenchReport | None = None
    saved_name: str | None = None
    if bench_opts is not None and (bench_enabled or saved is not None):
        from drove.bench_results import Evidence

        b_opts = bench_opts
        resolved_server = shutil.which(selected) or (
            selected if Path(selected).expanduser().is_file() else None
        )
        if resolved_server is None:
            error(
                f"llama-server binary '{selected}' not found.",
                next_step="Install llama.cpp (make install-llama) or configure llama_server_bin.",
            )
            raise typer.Exit(1)
        if bench_enabled:
            from drove.cli.bench import print_bench_header as _print_bench_header
            from drove.cli.bench import wait_for_idle_server as _wait_for_idle_server

            _print_bench_header(
                console(),
                model_name,
                b_opts,
                pinned=locked,
                values=pinned,
                rows=[*model_rows, ("llama-server", resolved_server)],
            )
            if b_opts.wait_seconds:
                _wait_for_idle_server(conf, b_opts.wait_seconds)
        server_defaults = {
            **(host_defaults if conf.auto_tune else {}),
            **conf.llama_server.model_dump(exclude_none=True),
        }
        # Match resolve_llama_tuning_layer: fit clears the built-in layer
        # count but must preserve explicit placement in higher layers.
        if fit_on and server_defaults.get("n_gpu_layers") == -1:
            server_defaults.pop("n_gpu_layers")
        bench_baseline: dict[str, Any] = {
            **server_defaults,
            **global_dict,
            **{k: v for k, v in sidecar_dict.items() if k not in cleared_reasons},
            **rec_settings,
            **raw_overrides,
            **pinned,
        }
        # Honor --no-mmproj / --mmproj from extra_args since raw extra_args are not forwarded.
        if mmproj_path is None:
            bench_baseline.pop("mmproj", None)
        else:
            # The runner resolves relative paths against the model directory again.
            bench_baseline["mmproj"] = str(mmproj_path.absolute())
        # Only the parsed tuning overrides belong in reports. Raw server arguments
        # can include credentials and are never forwarded to the benchmark runner.
        bench_baseline.pop("extra_args", None)
        bench_locked = locked | raw_overrides.keys() | (host_explicit.keys() - sidecar_dict.keys())
        # Captured before measuring, so files replaced during the run count as changed.
        evidence: Evidence | OSError
        try:
            evidence = Evidence.capture(
                primary,
                [p for p in (mmproj_path, *ple_paths, draft_path) if p is not None],
                resolved_server,
                host_hw,
            )
        except OSError as exc:
            evidence = exc
    if bench_opts is not None and saved is not None:
        from drove.bench_results import portable_settings
        from drove.cli.bench import note_full_result, refuse_stale_result

        if isinstance(evidence, OSError):
            stale = [f"its files cannot be read ({evidence})"]
        else:
            stale = saved.evidence.changes(evidence)
        if not stale:
            if saved.winners_in(current_cfg):
                hint(
                    console(),
                    f"Already applied; {config_path_for_model(primary)} has the settings "
                    "this benchmark selected.",
                )
                return False
            portable = portable_settings(bench_baseline, primary, conf.models_dir)
            if keys := saved.changed_baseline(portable, bench_locked):
                stale = [f"the model's effective settings changed ({', '.join(keys)})"]
        if stale:
            refuse_stale_result(saved, stale, bench_opts.drove_command)
        note_full_result(saved, current_cfg)
        bench_report = saved.report
    elif bench_opts is not None and bench_enabled:
        from drove.bench import ServerStuckError

        # Tokenizing each rendered prompt can generate many HTTP requests per trial.
        http_logger = logging.getLogger("httpx")
        saved_level = http_logger.level
        try:
            if http_logger.getEffectiveLevel() == logging.INFO:
                http_logger.setLevel(logging.WARNING)
            bench_report = benchmark_model_settings(
                model_name=model_name,
                model_path=primary,
                profile=profile,
                hw=hw,
                caps=caps,
                workload=workload,
                baseline_settings=bench_baseline,
                llama_server_bin=resolved_server,
                models_dir=conf.models_dir,
                auto_tune=conf.auto_tune,
                prompt_cache=conf.prompt_cache,
                uses_swa=bool(uses_sliding_window_attention(primary)),
                fixed_keys=bench_locked,
                fixed_values=pinned,
                groups=b_opts.groups,
                n_prompt=b_opts.n_prompt,
                n_gen=b_opts.n_gen,
                repetitions=b_opts.repetitions,
                timeout_seconds=b_opts.timeout_seconds,
                progress_cb=info,
                drove_command=b_opts.drove_command,
            )
        except ServerStuckError as exc:
            error(
                f"Benchmark stopped for {model_name}: {exc}. No settings written.",
                next_step=f"Wait until process {exc.pid} is gone, then retry. "
                "If it never exits, restart the computer.",
            )
            # Unlike typer.Exit, this also ends --all: the stuck server still
            # holds memory, which would skew the remaining models' results.
            raise SystemExit(1) from None
        finally:
            http_logger.setLevel(saved_level)
        if bench_reports is not None:
            bench_reports.append(bench_report)
        if not bench_report.verified:
            if failure := bench_report.verification_failure:
                # Sweeps can share a failed launch. A fresh verification can
                # fail differently, so preserve each distinct cause once.
                for reason in dict.fromkeys(bench_report.sweep_failures.values()):
                    if reason != failure.reason:
                        warning(f"Earlier benchmark sweep failed: {reason}.")
                detail = f": {failure.reason}"
                if bench_report.baseline_score > 0:
                    detail = f": baseline passed, but the tuned settings failed ({failure.reason})"
                next_step = failure.hint
            else:
                for note in bench_report.notes:
                    warning(note)
                detail = ""
                next_step = "Check free memory and llama.cpp compatibility, then retry."
            error(
                f"Benchmark verification failed for {model_name}{detail}. No settings written.",
                next_step=next_step,
            )
            raise typer.Exit(1)
        from drove.cli.bench import save_verified_result

        saved_name = save_verified_result(
            conf,
            model_name,
            primary,
            b_opts,
            bench_report,
            evidence,
            current=current_cfg,
            kv_quant=kv_quant,
            lock_weights=bool({"mlock", "load_mode"} & plan.settings.keys()),
        )
    if bench_report is not None:
        notes.extend(bench_report.notes)
        for bkey, bval in bench_report.changed_settings.items():
            rec_settings[bkey] = bval
            rec_reasons[bkey] = bench_report.reasons.get(bkey, "Empirically faster on llama-server")
            cleared_reasons.pop(bkey, None)
            kept.pop(bkey, None)
            managed.pop(bkey, None)
        for ckey in bench_report.cleared_keys:
            rec_settings.pop(ckey, None)
            rec_reasons.pop(ckey, None)
            kept.pop(ckey, None)
            managed.pop(ckey, None)
            if getattr(current_cfg, ckey, None) is not None:
                cleared_reasons[ckey] = "Cleared by empirical benchmark plan"
        if bench_report.changed_settings.get("cpu_moe") is True or (
            bench_report.changed_settings.get("n_cpu_moe") is not None
        ):
            for fit_key in ("fit", "fit_target", "fit_ctx"):
                rec_settings.pop(fit_key, None)
                rec_reasons.pop(fit_key, None)
                kept.pop(fit_key, None)
                managed.pop(fit_key, None)
                if getattr(current_cfg, fit_key, None) is not None and fit_key not in raw_overrides:
                    cleared_reasons[fit_key] = (
                        "Cleared because empirical MoE offload conflicts with --fit"
                    )

    for key in (WORKLOAD_KEYS | host_defaults.keys()) & effective.keys():
        if key in rec_settings or key in kept or key in cleared_reasons:
            continue
        source = "sidecar"
        if key in raw_overrides or key not in sidecar_dict:
            source = host_explicit[key][0]
        kept[key] = (effective[key], f"Already set in {source}")

    kept_values = {k: v for k, (v, _) in kept.items() if v is not None}
    kept_reasons = {k: reason for k, (_, reason) in kept.items() if k in kept_values}
    combined: dict[str, Any] = {
        **host_defaults,
        **{k: None for k in cleared_reasons},
        **kept_values,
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
        **kept_reasons,
    }

    ordered_keys = [
        "n_gpu_layers",
        "cpu_moe",
        "n_cpu_moe",
        "moe_cache_mib",
        "moe_cache_cpu_share",
        "load_mode",
        "lazy_mode",
        "repack",
        "override_tensor",
        "fit",
        "fit_target",
        "fit_ctx",
        "tensor_split",
        "mlock",
        "ctx_size",
        "n_parallel",
        "ctx_checkpoints",
        "threads_batch",
        "cache_type_k",
        "cache_type_v",
        "spec_type",
        "draft_p_min",
        "threads",
        "cpu_mask",
        "cpu_strict",
        "poll",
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
    fields(out, [*model_rows, ("Sidecar config", sidecar_path)])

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
    if bench_report is not None:
        from drove.cli.bench import print_bench_summary as _print_bench_summary

        _print_bench_summary(out, bench_report, pinned=locked)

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

    pending_writes = {k: v for k, v in rec_settings.items() if getattr(current_cfg, k, None) != v}
    changed_profile = workload != current_cfg.workload
    pinned_unmanaged = bool(locked & current_cfg.tuned_keys)
    if not pending_writes and not cleared_reasons and not changed_profile and not pinned_unmanaged:
        if rec_settings:
            hint(out, f"Already tuned; {sidecar_path} matches all recommended settings.")
        else:
            hint(out, "No model-specific changes needed for this hardware profile.")
        return False
    if not apply:
        if bench_opts is not None and saved_name is not None:
            bench_opts.pending.append(saved_name)
        else:
            hint(out, f"Write the model-specific settings to {sidecar_path}: add --apply")
        return True

    updates: dict[str, Any] = {key: None for key in cleared_reasons}
    updates.update(pending_writes)
    try:
        updated = current_cfg.model_copy(update=updates)
        save_model_config(primary, updated, workload=workload, tuned=managed)
    except (ValueError, OSError) as exc:
        error(f"Could not write model configuration to {sidecar_path}: {exc}")
        raise typer.Exit(1) from exc

    summary = (
        f"Applied {len(pending_writes)} model-specific setting(s)"
        if pending_writes
        else f"Saved {workload} tuning"
    )
    if cleared_reasons:
        summary += f" and cleared {len(cleared_reasons)}"
    success(
        f"{summary} in {sidecar_path}.",
        next_step=f"Inspect with drove models config {model_name}.",
    )
    return True


def _has_saved_benchmark(conf: Config, name: str, *, full: bool) -> bool:
    from drove.bench_results import load_result

    try:
        saved = load_result(conf.benchmarks_dir, name)
    except OSError, ValueError:
        return True  # Let the model's own turn explain what is wrong with it.
    return saved is not None and (not full or saved.is_full or saved.full is not None)


def _tune_all_models(
    conf: Config,
    hw: HardwareProfile,
    *,
    simulated: bool,
    kv_quant: bool,
    workload: Workload | None,
    apply: bool,
    fixed_keys: set[str] | None = None,
    fixed_values: dict[str, Any] | None = None,
    bench_opts: _BenchOptions | None = None,
    bench_reports: list[BenchReport] | None = None,
) -> None:
    """Preview or apply per-model tuning across every installed GGUF and MLX model."""
    global_cfg = _load_global_cfg_or_exit(conf.models_dir)
    entries = ModelStore(conf.models_dir).list()
    out = console()
    if not entries:
        out.print("No models found.")
        hint(out, "Download a model: drove models download <org/repo[:QUANT]>")
        return

    tunable = 0
    changed = 0
    skipped_audio = 0
    failures = 0
    unsaved = 0
    apply_last = bench_opts is not None and bench_opts.apply_last
    benchmarking = bench_opts is not None and bench_opts.enabled
    device_cache: dict[str, dict[str, int]] = {}
    for entry in entries:
        try:
            cfg = load_model_config(entry.primary)
            effective_cfg = global_cfg.layered(cfg.to_dict())
            backend = detect_backend(entry.primary, effective_cfg)
        except (ValueError, OSError) as exc:
            warning(f"Skipping '{entry.name}': invalid model configuration ({exc}).")
            failures += 1
            continue
        if backend not in (BACKEND_LLAMA, BACKEND_MLX, BACKEND_CLEF):
            skipped_audio += 1
            continue
        if (
            bench_opts is not None
            and apply_last
            and not _has_saved_benchmark(conf, entry.name, full=bench_opts.apply_full)
        ):
            unsaved += 1
            continue
        tunable += 1
        # A benchmark only warns about Clef and MLX models, and a Clef plan
        # opens with its own blank line.
        quiet = backend == BACKEND_CLEF or (benchmarking and backend == BACKEND_MLX)
        if tunable > 1 and not quiet:
            out.print()
        try:
            if _tune_model(
                conf,
                hw,
                entry.name,
                simulated=simulated,
                kv_quant=kv_quant,
                workload=workload,
                apply=apply,
                fixed_keys=fixed_keys,
                fixed_values=fixed_values,
                bench_opts=bench_opts,
                bench_reports=bench_reports,
                resolved=(entry.primary, cfg, global_cfg, backend),
                device_cache=device_cache,
            ):
                changed += 1
        except typer.Exit:
            failures += 1

    if bench_opts is not None and apply_last and tunable == 0 and failures == 0:
        error(
            "No saved benchmarks for the installed models.",
            next_step=f"Run one first:\n  {bench_opts.drove_command} tune --all --bench",
        )
        raise typer.Exit(1)
    if tunable == 0 and failures == 0:
        warning("No GGUF or MLX models found to tune.")
        return

    verb = "Updated" if apply else "Recommended updates for"
    extra = f" ({skipped_audio} speech model(s) skipped)" if skipped_audio else ""
    hint(out, f"{verb} {changed} of {tunable} tunable model(s){extra}.")
    if unsaved:
        hint(out, f"Skipped {unsaved} model(s) without a saved benchmark.")
    if changed and not apply and not (bench_opts is not None and bench_opts.pending):
        hint(out, "Repeat the command with --apply to write all model settings.")
    if failures:
        error(
            f"{failures} model(s) could not be tuned.",
            next_step="Fix the errors above and rerun drove tune --all.",
        )
        raise typer.Exit(1)


def _benchmark_command(ctx: typer.Context) -> str:
    """Keep recovery commands on the same store after one-shot shell overrides."""
    config_path: Path = ctx.obj["config_path"]
    explicit_config = ctx.obj.get("config_file") is not None or os.environ.get("DROVE_CONFIG")
    command = _drove_command(config_path.absolute() if explicit_config else None)
    conf: Config = ctx.obj["config"]
    environment = {key.upper() for key in os.environ}
    for variable, path in (
        ("DROVE_BENCHMARKS_DIR", conf.benchmarks_dir),
        ("DROVE_MODELS_DIR", conf.models_dir),
    ):
        if not path.is_absolute() or variable in environment:
            command = f"{variable}={shlex.quote(str(path.absolute()))} {command}"
    return command


def _tune_usage_error(ctx: typer.Context, *, benchmark: bool, host_os: str) -> NoReturn:
    """Suggest a benchmark and a plan without --apply or --bench-output."""
    opts = ctx.params
    # A positional name supplied after '--' could become a flag in the example.
    if opts["model"] is not None:
        _valid_name(opts["model"])
    target = "--all" if opts["all_models"] else opts["model"]
    command = _benchmark_command(ctx)
    problems = []
    steps = []
    if target is None:
        option = "--bench" if benchmark else "--fix" if opts["fix"] else "--profile"
        problems.append(f"{option} requires a MODEL or --all.")
        kind = "GGUF model" if benchmark else "model"
        steps.append(f"Replace MODEL with a {kind} name or use --all.\n  {command} models list")
    if opts["keep_loaded"]:
        problems.append("Use --keep-loaded separately for host settings.")

    common = []
    hardware: dict[str, str] = {}
    target_platform = opts["target_platform"]
    if target_platform == {"Darwin": "macos", "Linux": "linux"}.get(host_os):
        common.extend(["--platform", target_platform])
    elif target_platform != "auto":
        hardware["--platform"] = target_platform
    for key in ("memory", "vram"):
        if opts[key] is not None:
            hardware[f"--{key}"] = opts[key]
    if opts["wired_limit_mb"] is not None and (
        target_platform == "macos" or (target_platform == "auto" and opts["vram"] is None)
    ):
        hardware["--wired-limit-mb"] = str(opts["wired_limit_mb"])

    if opts["workload"]:
        common.extend(["--profile", opts["workload"]])
    for pin in opts["fix"]:
        common.extend(["--fix", pin])
    if opts["kv_quant"]:
        common.append("--kv-quant")
    if opts["perf_cores"] is not None:
        common.extend(["--perf-cores", str(opts["perf_cores"])])

    if benchmark:
        if hardware:
            problems.append(f"Omit {', '.join(hardware)} because --bench measures live hardware.")
        args = [target or "MODEL", "--bench", *common]
        for key in ("wait", "vars", "prompt", "gen", "reps", "timeout"):
            if value := opts[f"bench_{key}"]:
                args.extend([f"--bench-{key}", str(value)])
        steps.append(f"Benchmark on this host\n  {command} tune {shlex.join(args)}")
    if not benchmark or hardware or opts["keep_loaded"]:
        plan = [target or "MODEL"] if target or opts["fix"] or opts["workload"] else []
        if not plan and opts["keep_loaded"]:
            plan.append("--keep-loaded")
        for flag, value in hardware.items():
            plan.extend([flag, value])
        plan.extend(common)
        steps.append(f"Preview settings\n  {command} tune {shlex.join(plan)}")
    error(" ".join(problems), next_step="\n".join(steps))
    raise typer.Exit(1)


def tune(
    ctx: typer.Context,
    model: Annotated[
        str | None,
        typer.Argument(
            help="Downloaded model name from 'drove models list'. Omit for host defaults.",
            autocompletion=complete_model_name,
        ),
    ] = None,
    memory: Annotated[
        str | None,
        typer.Option(
            "--memory",
            help=(
                "Simulate system or unified RAM (e.g. '128GiB') for planning. "
                "Keeps the detected OS. Incompatible with --bench."
            ),
        ),
    ] = None,
    vram: Annotated[
        str | None,
        typer.Option(
            "--vram",
            help="Simulate discrete GPU VRAM on Linux (e.g. '24GiB'). Incompatible with --bench.",
        ),
    ] = None,
    workload: Annotated[
        Workload | None,
        typer.Option(
            "--profile", help="Workload for MODEL or --all. Defaults to the saved profile or auto."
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
    all_models: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Preview or apply per-model tuning for GGUF, Clef and MLX models.",
        ),
    ] = False,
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
            help=(
                "Quantize KV caches to 8-bit (llama-server q8_0 or MLX --kv-bits 8; "
                "~50% less KV memory & bandwidth)."
            ),
        ),
    ] = False,
    fix: Annotated[
        list[str] | None,
        typer.Option(
            "--fix",
            "-F",
            help=(
                "Pin a parameter for MODEL or --all during tuning or benchmarking. "
                "Repeat for more keys (e.g. --fix ctx_size or --fix ctx_size=65536)."
            ),
        ),
    ] = None,
    bench: Annotated[
        bool,
        typer.Option(
            "--bench",
            help=(
                "Benchmark a GGUF MODEL or --all with llama-server on this host. "
                "Omit simulated hardware options such as --memory."
            ),
        ),
    ] = False,
    bench_wait: Annotated[
        int,
        typer.Option(
            "--bench-wait",
            min=0,
            metavar="SECONDS",
            help="Wait for Drove to release loaded models before benchmarking.",
        ),
    ] = 0,
    bench_vars: Annotated[
        str | None,
        typer.Option(
            "--bench-vars",
            help=(
                "Comma-separated variable groups to benchmark: "
                "moe, load, kv, batch, threads, moe_cache, spec, or all (default: all)."
            ),
        ),
    ] = None,
    bench_prompt: Annotated[
        int | None,
        typer.Option(
            "--bench-prompt",
            min=32,
            help="Target prompt token count for llama-server prefill measurement (default: 512).",
        ),
    ] = None,
    bench_gen: Annotated[
        int | None,
        typer.Option(
            "--bench-gen",
            min=16,
            help="Maximum output tokens for decode throughput measurement (default: 64).",
        ),
    ] = None,
    bench_reps: Annotated[
        int | None,
        typer.Option(
            "--bench-reps",
            min=1,
            help=(
                "Requests per trial (default: 3 when they are quick next to loading the "
                "model, otherwise 1; at least 3 during verification)."
            ),
        ),
    ] = None,
    bench_timeout: Annotated[
        int | None,
        typer.Option(
            "--bench-timeout",
            min=30,
            metavar="SECONDS",
            help="Timeout per benchmark subprocess invocation in seconds (default: 600).",
        ),
    ] = None,
    bench_output: Annotated[
        Path | None,
        typer.Option(
            "--bench-output",
            help="Optional path to write a JSON report of all empirical benchmark trials.",
        ),
    ] = None,
    apply_last: Annotated[
        bool,
        typer.Option(
            "--apply-last",
            help=(
                "Write the settings from the last verified --bench run of MODEL (or of every "
                "model with --all) without running the benchmark again."
            ),
        ),
    ] = False,
    apply_full: Annotated[
        bool,
        typer.Option(
            "--apply-full",
            help=(
                "Like --apply-last, but use the last --bench run that tested every group, "
                "even if a partial run came later."
            ),
        ),
    ] = False,
    apply: Annotated[
        bool,
        typer.Option(
            "--apply",
            help=(
                "Write recommended settings into config.toml, or into model sidecar TOML(s) "
                "when MODEL or --all is given."
            ),
        ),
    ] = False,
) -> None:
    """Recommend or apply high-throughput Apple Silicon or Linux settings."""
    conf: Config = ctx.obj["config"]
    cfg_path: Path = ctx.obj["config_path"]
    if model is not None and all_models:
        error(
            "Pass either a single MODEL or --all, not both.",
            next_step="Example: drove tune --all --apply",
        )
        raise typer.Exit(1)
    if (model is not None or all_models) and keep_loaded:
        error(
            "--keep-loaded sets the host-wide idle_timeout_seconds and cannot be combined "
            "with a model or --all.",
            next_step="Run it separately: drove tune --keep-loaded --apply",
        )
        raise typer.Exit(1)
    bench_enabled = (
        bench
        or bench_wait > 0
        or bench_vars is not None
        or bench_output is not None
        or bench_prompt is not None
        or bench_gen is not None
        or bench_reps is not None
        or bench_timeout is not None
    )

    if apply_last or apply_full:
        flag_name = "--apply-full" if apply_full else "--apply-last"
        if model is None and not all_models:
            error(
                f"{flag_name} requires a MODEL or --all.",
                next_step=f"Example: drove tune <model> {flag_name}",
            )
            raise typer.Exit(1)
        conflicts = {
            "--apply-last": apply_last and apply_full,
            "--bench and its options": bench_enabled,
            "--profile": workload is not None,
            "--fix": bool(fix),
            "--kv-quant": kv_quant,
            "--perf-cores": perf_cores is not None,
            "--memory": memory is not None,
            "--vram": vram is not None,
            "--platform": target_platform != "auto",
            "--wired-limit-mb": wired_limit_mb is not None,
        }
        if given := [flag for flag, used in conflicts.items() if used]:
            error(
                f"{flag_name} reuses the options and hardware of the saved benchmark and "
                f"cannot be combined with {', '.join(given)}.",
                next_step=f"Use {flag_name} alone, or run --bench again with the new options.",
            )
            raise typer.Exit(1)
        apply = True

    bench_opts: _BenchOptions | None = None
    fixed_keys: set[str] = set()
    fixed_values: dict[str, Any] = {}
    if apply_last or apply_full:
        from drove.cli.bench import BenchOptions as _BenchOptions

        bench_opts = _BenchOptions(
            apply_last=True, apply_full=apply_full, drove_command=_benchmark_command(ctx)
        )
    elif bench_enabled or fix or bench_vars is not None:
        from drove.bench import BENCH_GROUPS, parse_bench_groups, parse_fixed_params
        from drove.cli.bench import BenchOptions as _BenchOptions

        if fix:
            try:
                fixed_keys, fixed_values = parse_fixed_params(fix)
            except ValueError as exc:
                error(str(exc), next_step="Example: --fix ctx_size or --fix ctx_size=65536")
                raise typer.Exit(1) from None

        try:
            parsed_groups = parse_bench_groups(bench_vars)
        except ValueError as exc:
            error(str(exc), next_step=f"Valid groups: {', '.join(BENCH_GROUPS)}, all")
            raise typer.Exit(1) from None

        bench_opts = _BenchOptions(
            enabled=bench_enabled,
            wait_seconds=bench_wait,
            groups=parsed_groups,
            n_prompt=512 if bench_prompt is None else bench_prompt,
            n_gen=64 if bench_gen is None else bench_gen,
            repetitions=bench_reps,
            timeout_seconds=600.0 if bench_timeout is None else float(bench_timeout),
            drove_command=_benchmark_command(ctx),
            fix=tuple(fix or ()),
            perf_cores=perf_cores,
            arguments=tuple(
                arg
                for flag, value in (
                    ("--bench-wait", bench_wait or None),
                    ("--bench-vars", bench_vars),
                    ("--bench-prompt", bench_prompt),
                    ("--bench-gen", bench_gen),
                    ("--bench-reps", bench_reps),
                    ("--bench-timeout", bench_timeout),
                )
                if value is not None
                for arg in (flag, str(value))
            ),
        )

    target_bytes = None
    if memory is not None:
        try:
            target_bytes = parse_size(memory)
        except ValueError as exc:
            error(str(exc), next_step="Example: drove tune --memory 128GiB")
            raise typer.Exit(1) from None
        if target_bytes <= 0:
            error("--memory must be greater than zero.", next_step="Example: --memory 128GiB")
            raise typer.Exit(1)

    target_vram = None
    if vram is not None:
        try:
            target_vram = parse_size(vram)
        except ValueError as exc:
            error(str(exc), next_step="Example: drove tune --vram 24GiB")
            raise typer.Exit(1) from None

    # Validate retry arguments before probing GPUs or starting llama-server.
    needs_model = bench_enabled or bool(fix) or workload is not None
    simulated_memory = memory is not None or vram is not None
    if (needs_model and model is None and not all_models) or (bench_enabled and simulated_memory):
        _tune_usage_error(ctx, benchmark=bench_enabled, host_os=platform.system())

    banner()
    detected = detect_hardware(diagnostic_binary(conf))
    if target_bytes is None:
        target_bytes = detected.total_memory_bytes
    if target_vram is None:
        target_vram = detected.gpu_vram_bytes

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

    simulated = os_name != detected.os_name or simulated_memory or wired_limit_mb is not None
    if bench_enabled and simulated:
        _tune_usage_error(ctx, benchmark=True, host_os=detected.os_name)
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
        preferred_cpus=detected.preferred_cpus if not simulated else (),
        wired_limit_mb=wired_limit_mb if wired_limit_mb is not None else detected.wired_limit_mb,
        gpu_backend=gpu_backend,
        gpu_name=detected.gpu_name if not simulated else None,
        gpu_vram_bytes=target_vram,
        # A RAM-only override still inherits the detected aggregate VRAM.
        gpu_count=detected.gpu_count if vram is None and target_vram else int(target_vram > 0),
    )

    bench_reports: list[BenchReport] = []
    if all_models:
        try:
            _tune_all_models(
                conf,
                hw,
                simulated=simulated,
                kv_quant=kv_quant,
                workload=workload,
                apply=apply,
                fixed_keys=fixed_keys,
                fixed_values=fixed_values,
                bench_opts=bench_opts,
                bench_reports=bench_reports,
            )
        finally:
            if bench_opts is not None:
                from drove.cli.bench import finish_bench

                finish_bench(bench_opts, bench_output, bench_reports, multi=True)
        return

    if model is not None:
        # Per-model settings (PLE/Engram lazy loading in particular) depend only on
        # RAM and VRAM, so they apply on hosts without host-wide tuning too.
        try:
            _tune_model(
                conf,
                hw,
                model,
                simulated=simulated,
                kv_quant=kv_quant,
                workload=workload,
                apply=apply,
                fixed_keys=fixed_keys,
                fixed_values=fixed_values,
                bench_opts=bench_opts,
                bench_reports=bench_reports,
            )
        finally:
            if bench_opts is not None:
                from drove.cli.bench import finish_bench

                finish_bench(bench_opts, bench_output, bench_reports, multi=False)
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
