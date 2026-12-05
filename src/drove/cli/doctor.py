"""Hardware diagnostics (``drove doctor``) and tuning planner (``drove tune``)."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.text import Text

from drove.cli.output import console, error, fields, heading, hint, section, success, table, warning
from drove.config import Config, ConfigError, parse_size, set_config_value
from drove.hardware import HardwareProfile, detect_hardware

_GIB = 1024**3


def _fmt_gib(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "unknown"
    return f"{num_bytes / _GIB:.1f} GiB"


def _flatten_recommendations(
    hw: HardwareProfile,
    *,
    keep_loaded: bool = False,
    kv_quant: bool = False,
) -> list[tuple[str, Any, str]]:
    """Build (config_key, recommended_value, reason) rows for *hw*."""
    rows: list[tuple[str, Any, str]] = []
    overrides = hw.recommended_config_overrides()
    if "max_loaded_models" in overrides:
        rows.append(
            (
                "max_loaded_models",
                overrides["max_loaded_models"],
                "Keep chat, draft, ASR, and TTS models warm simultaneously",
            )
        )
    if "max_memory" in overrides:
        rows.append(
            (
                "max_memory",
                overrides["max_memory"],
                "Fit resident weights inside Metal wired memory (~10% KV headroom)",
            )
        )
    if keep_loaded:
        rows.append(
            (
                "idle_timeout_seconds",
                0,
                "Never unload idle models until memory budget evicts them",
            )
        )

    llama = dict(overrides.get("llama_server") or {})
    reasons = {
        "n_gpu_layers": "Offload all layers to Apple Silicon Metal GPU",
        "flash_attn": "Enable Metal Flash Attention for faster prefill & long contexts",
        "cache_reuse": "Shift & reuse KV blocks when agents edit mid-conversation",
        "cache_ram": "Keep multiple long-context prompt caches warm in unified RAM",
        "batch_size": "Larger Metal prefill batch throughput",
        "ubatch_size": "Larger Metal physical micro-batch size",
        "threads": "Pin CPU threads to P-cores (avoid macOS E-core stalls)",
        "no_warmup": "Skip redundant startup forward pass on unified memory",
    }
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


def _current_value(conf: Config, dotted_key: str) -> object:
    section_name, _, leaf = dotted_key.rpartition(".")
    if section_name == "llama_server":
        return getattr(conf.llama_server, leaf, None)
    return getattr(conf, leaf, None)


def doctor(ctx: typer.Context) -> None:
    """Inspect hardware, Apple Silicon Metal limits, and backend acceleration."""
    conf: Config = ctx.obj["config"]
    cfg_path: Path = ctx.obj["config_path"]
    hw = detect_hardware()

    out = console()
    heading(out, "Doctor", hw.chip_brand or f"{hw.os_name} {hw.arch}")

    hw_rows: list[tuple[str, object]] = [
        ("Platform", f"{hw.os_name} ({hw.arch})"),
        ("Total RAM", _fmt_gib(hw.total_memory_bytes)),
    ]
    if hw.perf_cores is not None:
        cores = f"{hw.perf_cores} performance"
        if hw.eff_cores is not None:
            cores += f" + {hw.eff_cores} efficiency"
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
    fields(
        out,
        [
            ("Config file", f"{cfg_path} ({'exists' if cfg_path.exists() else 'defaults'})"),
            ("auto_tune", conf.auto_tune),
            ("max_loaded_models", conf.max_loaded_models),
            ("max_memory", conf.max_memory),
            (
                "idle_timeout_seconds",
                f"{conf.idle_timeout_seconds}s"
                if conf.idle_timeout_seconds > 0
                else "0 (keep loaded)",
            ),
            ("prompt_cache", conf.prompt_cache),
        ],
    )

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
    if hw.is_apple_silicon:
        hint(out, "Preview or persist tuned settings: drove tune --apply")


def tune(
    ctx: typer.Context,
    memory: Annotated[
        str | None,
        typer.Option(
            "--memory",
            help="Target unified memory size (e.g. '128GiB') to plan for another Mac.",
        ),
    ] = None,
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
        typer.Option("--perf-cores", min=1, help="Override performance-core thread count."),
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
        typer.Option("--apply", help="Write recommended settings into config.toml."),
    ] = False,
) -> None:
    """Recommend or apply high-throughput Apple Silicon / unified-memory settings."""
    conf: Config = ctx.obj["config"]
    cfg_path: Path = ctx.obj["config_path"]
    detected = detect_hardware()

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

    # Allow planning a Mac Studio profile from any machine when --memory is given.
    is_target_apple = detected.is_apple_silicon or memory is not None
    hw = HardwareProfile(
        os_name="Darwin" if is_target_apple else detected.os_name,
        arch="arm64" if is_target_apple else detected.arch,
        total_memory_bytes=target_bytes,
        chip_brand=detected.chip_brand if detected.is_apple_silicon and memory is None else None,
        perf_cores=perf_cores if perf_cores is not None else detected.perf_cores,
        eff_cores=detected.eff_cores if memory is None else None,
        wired_limit_mb=wired_limit_mb if wired_limit_mb is not None else detected.wired_limit_mb,
    )

    if not hw.is_apple_silicon:
        warning(
            "Host is not Apple Silicon; pass --memory 128GiB to preview or generate a "
            "Mac Studio profile."
        )
        return

    rows = _flatten_recommendations(hw, keep_loaded=keep_loaded, kv_quant=kv_quant)
    out = console()
    subtitle = hw.chip_brand or f"Apple Silicon · {_fmt_gib(hw.total_memory_bytes)}"
    heading(out, "Tuning plan", subtitle)
    fields(
        out,
        [
            ("Unified memory", _fmt_gib(hw.total_memory_bytes)),
            ("Metal GPU ceiling", _fmt_gib(hw.effective_gpu_budget_bytes)),
            ("Model weight budget", hw.recommended_max_memory),
        ],
    )

    plan_table = table("KEY", "CURRENT", "RECOMMENDED", "WHY")
    plan_table.columns[0].style = "cyan"
    for key, recommended, reason in rows:
        current = _current_value(conf, key)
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

    if not apply:
        hint(out, f"Write these settings to {cfg_path}: add --apply")
        return

    try:
        for key, recommended, _ in rows:
            set_config_value(key, recommended, cfg_path)
    except (ConfigError, ValueError, OSError) as exc:
        error(f"Could not write tuned configuration: {exc}")
        raise typer.Exit(1) from exc

    success(
        f"Applied {len(rows)} tuned setting(s) to {cfg_path}.",
        next_step="Inspect with drove config or start drove serve.",
    )
