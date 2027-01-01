"""CLI subcommands for server management."""

from __future__ import annotations

import ipaddress
import math
import shlex
import shutil
import time
from pathlib import Path
from threading import TIMEOUT_MAX
from typing import Annotated

import click
import typer
from rich.console import Console
from rich.text import Text
from typer.core import TyperCommand

from drove.chat_http import chat_http_options
from drove.cli.logo import banner, render_banner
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
from drove.logo import choose_style
from drove.model_store import validate_model_name
from drove.runtimes import diagnostic_binary

server_app = typer.Typer(
    help="Manage the drove server.",
    invoke_without_command=True,
    no_args_is_help=False,
)


@server_app.callback()
def _server_default(
    ctx: typer.Context,
    host: Annotated[str | None, typer.Option(help="Listen host.")] = None,
    port: Annotated[int | None, typer.Option(help="Listen port.")] = None,
) -> None:
    """Start the drove proxy server (default when no subcommand is given)."""
    if ctx.invoked_subcommand is not None:
        return

    banner()
    from drove.proxy_binary import ProxyBinaryError, resolve_proxy_binary

    try:
        proxy_bin = resolve_proxy_binary()
    except ProxyBinaryError as e:
        error(str(e))
        raise typer.Exit(code=1) from e

    config = ctx.obj["config"]
    if host:
        config = config.model_copy(update={"listen_host": host})
    if port:
        config = config.model_copy(update={"listen_port": port})

    config.models_dir.mkdir(parents=True, exist_ok=True)

    selected = diagnostic_binary(config)
    if not selected:
        warning(f"Runtime {config.runtime!r} is unavailable. Run drove runtime doctor.")
    elif not shutil.which(selected):
        warning(
            f"llama-server binary not found: {config.llama_server_bin!r}. "
            "GGUF models using this binary need it installed on PATH "
            "(or set llama_server_bin in the config).",
        )

    cfg_path: Path = ctx.obj["config_path"]

    out = console()
    heading(out, "Starting server")
    info_fields: list[tuple[str, object]] = [
        ("Listen", f"{config.listen_host}:{config.listen_port}"),
        ("Endpoint", f"{_base_url(ctx, host, port)}/v1"),
        ("Models", config.models_dir),
        (
            "Idle timeout",
            _fmt_duration(config.idle_timeout_seconds)
            if config.idle_timeout_seconds > 0
            else "disabled (keep loaded)",
        ),
        ("Config", f"{cfg_path} (watching for changes)" if cfg_path.exists() else "defaults"),
    ]
    fields(out, info_fields)
    out.print()

    from drove.proxy_runner import run_go_proxy_server

    try:
        run_go_proxy_server(
            config,
            config_path=cfg_path if cfg_path.exists() else None,
            proxy_bin=proxy_bin,
            on_ready=lambda addr: info(f"Proxy listening on {addr}"),
        )
    except (ProxyBinaryError, RuntimeError) as e:
        error(str(e))
        raise typer.Exit(code=1) from e


def _complete_model_name(ctx: typer.Context, incomplete: str) -> list[str]:
    from drove.cli.models import complete_model_name

    return complete_model_name(ctx, incomplete)


def _base_url(ctx: typer.Context, host: str | None, port: int | None) -> str:
    """Build the base URL for the running drove server."""
    config = ctx.obj["config"]
    base = f"http://{host or config.listen_host}:{port or config.listen_port}"
    return base.replace("//0.0.0.0:", "//127.0.0.1:")


def _exposure_note(listen: str) -> str | None:
    """Describe a non-loopback bind address, or None when only this machine can connect."""
    host = listen.rpartition(":")[0].strip("[]")
    if host in ("", "0.0.0.0", "::"):
        return f"listening on all interfaces ({listen})"
    if host == "localhost":
        return None
    try:
        if ipaddress.ip_address(host).is_loopback:
            return None
    except ValueError:
        pass  # A hostname: assume it may be reachable from other machines.
    return f"listening on {listen}"


class _OptionalValueCommand(TyperCommand):
    """Allow ``--watch`` to be used as a bare flag or with a value.

    When ``--watch`` appears without a following numeric argument, the default
    value ``2.0`` is injected so Click sees ``--watch 2.0``.
    """

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        new_args = list(args)
        for i, arg in enumerate(new_args):
            if arg in ("--watch", "-w"):
                next_idx = i + 1
                if next_idx < len(new_args):
                    try:
                        float(new_args[next_idx])
                    except ValueError:
                        pass
                    else:
                        continue  # Negative numeric values belong to the option's validator.
                if next_idx >= len(new_args) or new_args[next_idx].startswith("-"):
                    new_args.insert(next_idx, "2.0")
        return super().parse_args(ctx, new_args)


def _validate_watch_interval(value: float | None) -> float | None:
    if value is not None and (not math.isfinite(value) or value <= 0):
        raise typer.BadParameter("Watch interval must be a finite number greater than zero.")
    if value is not None and value > TIMEOUT_MAX:
        raise typer.BadParameter(
            f"Watch interval is too large for this platform (maximum {TIMEOUT_MAX:g} seconds)."
        )
    return value


@server_app.command(cls=_OptionalValueCommand)
def status(
    ctx: typer.Context,
    host: Annotated[str | None, typer.Option(help="drove host (overrides config).")] = None,
    port: Annotated[int | None, typer.Option(help="drove port (overrides config).")] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-V", help="Show process, timing, and token details.")
    ] = False,
    watch: Annotated[
        float | None,
        typer.Option(
            "--watch",
            "-w",
            help=(
                "Refresh every N seconds; N must be positive, finite and fit the platform "
                "timeout (default 2)."
            ),
            callback=_validate_watch_interval,
        ),
    ] = None,
) -> None:
    """Show the status of the running drove server.

    Use --watch to continuously refresh. Examples:

        drove server status --watch        # refresh every 2s
        drove server status --watch 5      # refresh every 5s
    """
    base = _base_url(ctx, host, port)

    if watch is not None:
        out = console()
        # FORCE_COLOR can make Rich report a terminal even when stdout is a pipe.
        terminal = out.file.isatty() and out.is_terminal
        style = choose_style() if terminal and out.is_interactive else None
        first = True
        try:
            while True:
                if terminal:
                    click.clear()
                if style and out.height >= 20:
                    # Count the actual wrapped report before reserving space above it.
                    with out.capture() as capture:
                        _print_status(base, watch=True, verbose=verbose, report=out)
                    snapshot = capture.get()
                    if snapshot:
                        render_banner(out, style, animate=first, reserve=snapshot.count("\n"))
                        out.file.write(snapshot)
                        out.file.flush()
                        first = False
                else:
                    _print_status(base, watch=True, verbose=verbose)
                time.sleep(watch)
        except KeyboardInterrupt:
            pass
    else:
        _print_status(base, verbose=verbose)


@server_app.command()
def unload(
    ctx: typer.Context,
    model: Annotated[
        str | None,
        typer.Argument(
            help="Model to unload (omit to unload all loaded models).",
            autocompletion=_complete_model_name,
        ),
    ] = None,
    host: Annotated[str | None, typer.Option(help="drove host (overrides config).")] = None,
    port: Annotated[int | None, typer.Option(help="drove port (overrides config).")] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="Unload even if the model has active requests or is still starting.",
        ),
    ] = False,
) -> None:
    """Unload loaded model(s) from memory without stopping the server.

    Examples:

        drove server unload              # unload all idle loaded models
        drove server unload qwen         # unload one loaded model
        drove server unload --force      # unload even with active requests
    """
    if model is not None:
        try:
            model = validate_model_name(model)
        except ValueError as exc:
            error(str(exc), next_step="Check loaded models: drove server status")
            raise typer.Exit(1) from None

    base = _base_url(ctx, host, port)
    payload: dict[str, object] = {}
    if model is not None:
        payload["model"] = model
    if force:
        payload["force"] = True

    import httpx

    timeout = httpx.Timeout(connect=5.0, read=None, write=5.0, pool=5.0)
    try:
        resp = httpx.post(
            f"{base}/unload",
            json=payload,
            timeout=timeout,
            **chat_http_options(base),
        )
    except httpx.ConnectError:
        warning("Server is not running.", next_step="Start the server: drove server")
        raise typer.Exit(1) from None
    except httpx.HTTPError as e:
        error(
            f"Failed to connect: {e}",
            next_step="Check drove server status and the endpoint URL.",
        )
        raise typer.Exit(1) from None

    data: dict[str, object] | None = None
    try:
        parsed = resp.json()
        if isinstance(parsed, dict):
            data = parsed
    except ValueError:
        data = None

    if resp.status_code == 409:
        unloaded = _str_list(data.get("unloaded")) if data else []
        busy = _str_list(data.get("busy")) if data else []
        detail = _detail(data)
        if unloaded:
            success(f"Unloaded: {', '.join(unloaded)}")
        force_cmd = _unload_force_command(
            config_file=ctx.obj.get("config_file"), model=model, host=host, port=port
        )
        if len(busy) == 1:
            msg = f"Model '{busy[0]}' is busy and was not unloaded."
        elif busy:
            msg = f"Busy models were not unloaded: {', '.join(busy)}"
        else:
            msg = detail or "Model is busy and was not unloaded."
        error(msg, next_step=f"Wait for active requests to finish, or run:\n  {force_cmd}")
        raise typer.Exit(1)

    if resp.status_code in (404, 405):
        error(
            f"Server at {base} does not support unloading models (HTTP {resp.status_code}).",
            next_step="Restart the server after updating drove, or check the endpoint URL.",
        )
        raise typer.Exit(1)

    if resp.status_code >= 400:
        detail = _detail(data)
        error(
            f"Failed to unload: {detail or f'HTTP {resp.status_code}'}",
            next_step="Check drove server status and the endpoint URL.",
        )
        raise typer.Exit(1)

    if (
        data is None
        or not isinstance(data.get("unloaded"), list)
        or not isinstance(data.get("not_loaded"), list)
    ):
        error(
            "Server returned an unexpected response to /unload.",
            next_step="Check drove server status and the endpoint URL.",
        )
        raise typer.Exit(1)

    unloaded = _str_list(data.get("unloaded"))
    not_loaded = _str_list(data.get("not_loaded"))
    if unloaded:
        success(f"Unloaded: {', '.join(unloaded)}")
    elif not_loaded:
        info(f"Model '{not_loaded[0]}' is not loaded.")
    else:
        info("No models are loaded.")


def _detail(data: dict[str, object] | None) -> str | None:
    if data is None:
        return None
    raw = data.get("detail")
    return raw if isinstance(raw, str) else None


def _str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _unload_force_command(
    *,
    config_file: Path | None,
    model: str | None,
    host: str | None,
    port: int | None,
) -> str:
    parts = ["drove"]
    if config_file is not None:
        parts.extend(["--config", str(config_file)])
    parts.extend(["server", "unload"])
    if model is not None:
        parts.append(model)
    if host is not None:
        parts.extend(["--host", host])
    if port is not None:
        parts.extend(["--port", str(port)])
    parts.append("--force")
    return shlex.join(parts)


def _print_status(
    base: str, *, watch: bool = False, verbose: bool = False, report: Console | None = None
) -> None:
    """Fetch and print the server status.

    When *watch* is True, connection errors are printed but do not exit,
    so the caller can retry on the next refresh cycle.
    """
    import httpx

    try:
        resp = httpx.get(f"{base}/status", timeout=5.0)
        resp.raise_for_status()
    except httpx.ConnectError:
        out = console()
        heading(out, "Server status", base)
        warning("Server is not running.", next_step="Start the server: drove server")
        if not watch:
            raise typer.Exit(1)
        return
    except httpx.HTTPError as e:
        error(
            f"Failed to connect: {e}", next_step="Check drove server status and the endpoint URL."
        )
        if not watch:
            raise typer.Exit(1)
        return

    data = resp.json()

    # Only successful snapshots are buffered. Connection errors stay on their usual streams.
    out = report or console()
    server = data["server"]
    req = data["requests"]
    tok = data["tokens"]
    heading(out, "Server", f"{base}/v1")
    summary = Text(f"running · up {_fmt_duration(server['uptime_seconds'])}", style="green")
    summary.append(f" · {req['active']:,} active requests", style="bold" if req["active"] else "")
    if req["errors"]:
        summary.append(f" · {req['errors']:,} errors since startup", style="bold yellow")
    out.print(summary)
    exposure = _exposure_note(server.get("listen", ""))
    if exposure:
        out.print(Text(exposure))

    models = data.get("models", [])
    section(out, f"Loaded models · {len(models)}")
    if models:
        listing = table("MODEL", "ACTIVITY", "IDLE UNLOAD IN")
        if verbose:
            listing.add_column("LOADED", overflow="fold")
            listing.add_column("IDLE / LIMIT", overflow="fold")
        listing.columns[0].style = "cyan"
        for model in models:
            active = model.get("active_requests", 0)
            idle = model.get("idle_seconds", 0)
            timeout = model.get("idle_timeout_seconds")
            unload = (
                "—"
                if active or timeout is None or timeout <= 0
                else "due"
                if idle >= timeout
                else "~" + _fmt_duration(timeout - idle)
            )
            row = [
                Text(model["name"]),
                Text(f"{active} active" if active else "idle"),
                Text(unload),
            ]
            if verbose:
                loaded = model.get("loaded_seconds")
                limit_label = (
                    "never"
                    if timeout is not None and timeout <= 0
                    else _fmt_duration(timeout)
                    if timeout is not None
                    else "—"
                )
                row.extend(
                    [
                        Text(_fmt_duration(loaded) if loaded is not None else "—"),
                        Text(f"{_fmt_duration(idle)} / {limit_label}"),
                    ]
                )
            listing.add_row(*row)
        out.print(listing)
    else:
        hint(out, "No models loaded. Models start on the first request.")

    audio = data.get("audio", {})
    for key, label in [("transcriptions", "Transcription"), ("speech", "Speech")]:
        metrics = audio.get(key, {})
        if metrics.get("requests"):
            fields(
                out,
                [
                    (
                        label,
                        f"{metrics['requests']:,} requests · "
                        f"{metrics['audio_seconds']:.1f}s audio · "
                        f"{metrics['processing_seconds']:.1f}s processing",
                    )
                ],
            )

    if not verbose:
        if req["total"]:
            hint(out, f"{req['total']:,} requests since startup")
        hint(out, "Use --verbose for process, timing, and token details.")
        if watch:
            hint(out, "Watching · Ctrl+C to stop")
        return

    section(out, "Connection")
    fields(out, [("Listen", server["listen"])])
    proc = data.get("process")
    if proc:
        section(out, "Processes")
        processes = (
            {models[0]["name"] if len(models) == 1 else "backend": proc}
            if "memory_rss_bytes" in proc
            else proc
        )
        listing = table("PROCESS", "MEMORY (RSS)", "CPU")
        for name, stats in processes.items():
            if stats:
                listing.add_row(
                    Text(name), _fmt_bytes(stats["memory_rss_bytes"]), f"{stats['cpu_percent']}%"
                )
        out.print(listing)

    section(out, "Traffic since startup")
    traffic: list[tuple[str, object]] = [
        (
            "Requests",
            f"{req['total']:,} total · {req['active']:,} active · {req['errors']:,} errors",
        ),
        ("Tokens", f"{tok['prompt']:,} in · {tok['completion']:,} out · {tok['total']:,} total"),
    ]
    for label, metrics, last, avg, unit, precision in [
        ("Speed", tok.get("speed", {}), "last_tok_per_sec", "avg_tok_per_sec", "tok/s", 1),
        ("TTFT", tok.get("ttft", {}), "last_seconds", "avg_seconds", "s", 3),
    ]:
        if metrics.get(last) is not None:
            value = f"{metrics[last]:.{precision}f} {unit} last"
            if metrics.get(avg) is not None:
                value += f" · {metrics[avg]:.{precision}f} {unit} avg"
            traffic.append((label, value))
    fields(out, traffic)
    if watch:
        out.print()
        hint(out, "Watching · Ctrl+C to stop")


def _fmt_bytes(b: int) -> str:
    """Format bytes into a human-readable size string."""
    if b >= 1_073_741_824:
        return f"{b / 1_073_741_824:.1f} GB"
    if b >= 1_048_576:
        return f"{b / 1_048_576:.1f} MB"
    return f"{b / 1024:.0f} KB"


def _fmt_duration(seconds: float) -> str:
    """Format seconds into a human-readable duration string."""
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    h = s // 3600
    m = (s % 3600) // 60
    return f"{h}h {m}m"
