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
