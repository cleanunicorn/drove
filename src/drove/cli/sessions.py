"""CLI subcommands for saved chat sessions."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from drove.cli.output import error, success

sessions_app = typer.Typer(help="Work with saved chat sessions.", no_args_is_help=True)


@sessions_app.command("export")
def export(
    ctx: typer.Context,
    session_id: Annotated[
        str, typer.Argument(metavar="ID", help="Session id, or a unique prefix of one.")
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="File to write (default: ./<title-slug>-<id>.<format>).",
        ),
    ] = None,
    fmt: Annotated[
        str | None,
        typer.Option(
            "--format",
            "-f",
            help="md or html (default: from the --output suffix, else md).",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Only match sessions of this model."),
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Export a saved chat session to Markdown or a self-contained HTML page.

    The export holds every message, thinking block, tool call and tool result.
    The chat shows a session's id under /info.

    Examples:

        drove sessions export 20261209-101500

        drove sessions export 20261209-101500 -o chat.html
    """
    from drove.session_export import (
        default_export_path,
        export_format_for,
        render_session,
        write_export,
    )
    from drove.sessions import find_session

    sessions_dir: Path = ctx.obj["config"].sessions_dir
    try:
        export_format = export_format_for(output, fmt)
    except ValueError as exc:
        error(str(exc))
        raise typer.Exit(2) from None
    try:
        session = find_session(sessions_dir, session_id, model=model)
    except LookupError as exc:
        error(str(exc), next_step="Copy the id from /info in drove chat, or pass --model.")
        raise typer.Exit(1) from None

    path = output.expanduser() if output else default_export_path(session, export_format, Path())
    try:
        write_export(path, render_session(session, export_format), force=force)
    except FileExistsError:
        error(f"{path} already exists.", next_step="Pass --force to overwrite, or choose -o PATH.")
        raise typer.Exit(1) from None
    except OSError as exc:
        error(f"Could not write {path}: {exc}", next_step="Check the path and permissions.")
        raise typer.Exit(1) from None
    success(f"Exported session {session.id} to {path}.")


@sessions_app.command("audit")
def audit(
    ctx: typer.Context,
    limit: Annotated[
        int,
        typer.Option("--last", "-n", min=1, help="Number of recent sessions to audit."),
    ] = 10,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Only include sessions of this model."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print machine-readable JSON."),
    ] = False,
) -> None:
    """Summarize token, KV-cache, compaction, and loop efficiency across recent sessions."""
    import json

    from rich.table import Table

    from drove.cli.output import console
    from drove.session_audit import audit_sessions

    sessions_dir: Path = ctx.obj["config"].sessions_dir
    audits = audit_sessions(sessions_dir, model=model, limit=limit)
    if json_output:
        typer.echo(json.dumps([item.to_dict() for item in audits], indent=2))
        return
    if not audits:
        console().print("No matching sessions with recorded requests.")
        return

    def _fmt_tokens(count: int) -> str:
        if count >= 1_000_000:
            return f"{count / 1_000_000:.1f}M"
        if count >= 10_000:
            return f"{count / 1_000:.1f}k"
        return f"{count:,}"

    def _fmt_sleep(seconds: float) -> str:
        if seconds >= 3600:
            return f"{seconds / 3600:.1f}h"
        if seconds >= 120:
            return f"{seconds / 60:.1f}m"
        return f"{seconds:.0f}s"

    table = Table(title=f"Session efficiency audit ({len(audits)} newest)")
    table.add_column("Session", no_wrap=True)
    table.add_column("Reqs", justify="right", no_wrap=True)
    table.add_column("Prompt", justify="right", no_wrap=True)
    table.add_column("KV hit", justify="right", no_wrap=True)
    table.add_column("Comps", justify="right", no_wrap=True)
    table.add_column("Tools (fail)", justify="right", no_wrap=True)
    table.add_column("1-call", justify="right", no_wrap=True)
    table.add_column("Sleep", justify="right", no_wrap=True)
    table.add_column("Dup/Ver", justify="right", no_wrap=True)
    for item in audits:
        kv = f"{item.cache_hit_pct:.0f}%" if item.cache_hit_pct is not None else "—"
        one_call = f"{item.single_call_pct:.0f}%" if item.single_call_pct is not None else "—"
        table.add_row(
            item.id[:15],
            str(item.requests),
            _fmt_tokens(item.prompt_tokens),
            kv,
            f"{item.compactions_tools}t/{item.compactions_summary}s",
            f"{item.tool_calls} ({item.tool_failures})",
            one_call,
            _fmt_sleep(item.sleep_seconds),
            f"{item.duplicate_reads}/{item.verification_nudges}",
        )
    console().print(table)
