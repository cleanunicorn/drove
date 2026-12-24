"""CLI subcommands for saved chat sessions."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from rich.text import Text

from drove.cli.output import console, error, fields, heading, hint, info, success, table

if TYPE_CHECKING:
    from drove.session_audit import SessionAudit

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


#: The parts of a session's time in report order: the full label, and one for the list.
_TIME_LABELS = {
    "generation": ("Generation", "generation"),
    "prompt": ("Prompt processing", "prompt processing"),
    "waiting": ("Waiting for a slot or the model to load", "waiting"),
    "model_unsplit": ("Requests without a breakdown", "requests without a breakdown"),
    "approvals": ("Approvals", "approvals"),
    "tools": ("Tools", "tools"),
    "sleeps": ("Sleeps in shell commands", "sleeps"),
    "timeouts": ("Commands killed at their timeout", "killed commands"),
    "other": ("Other (summaries, failed requests, drove)", "other"),
}
_NOT_RECORDED = "not recorded"


def _duration(ms: int) -> str:
    seconds = ms / 1000
    if seconds < 60:
        return f"{seconds:.1f}s" if ms else "0s"
    minutes = round(seconds) // 60
    if minutes < 60:
        return f"{minutes}m {round(seconds) % 60:02d}s"
    return f"{minutes // 60}h {minutes % 60:02d}m"


def _reused_share(audit: SessionAudit) -> str | None:
    processed, reused = audit.prompt_processed, audit.prompt_reused
    if processed is None or reused is None or not processed + reused:
        return None
    return f"{100 * reused / (processed + reused):.0f}%"


def _coverage(audit: SessionAudit, part: str) -> str:
    """Which share of the session a time covers, when it is not all of it."""
    timed, total, unit = audit.timed_turns, audit.turns, "turns"
    if part in {"generation", "prompt", "waiting"}:
        timed, total, unit = audit.timed_requests, audit.requests, "requests"
    elif part in {"tools", "sleeps", "timeouts"}:
        timed, total, unit = audit.timed_tool_calls, audit.tool_calls, "calls"
    elif part == "model_unsplit":
        timed, total, unit = (
            audit.unsplit_requests,
            audit.requests - audit.timed_requests,
            "requests",
        )
    return f"{timed} of {total} {unit}" if timed < total else ""


def _outcomes(audit: SessionAudit) -> str:
    parts = []
    for outcome, count in audit.outcomes.items():
        errors = ", ".join(sorted(audit.errors)) if outcome == "error" else ""
        name = outcome.replace("_", " ")
        parts.append(f"{count} {name} ({errors})" if errors else f"{count} {name}")
    return ", ".join(parts)


def _print_audit(audit: SessionAudit) -> None:
    out = console()
    heading(out, "session audit", f"{audit.id} · {audit.model} · updated {audit.updated_at}")
    lower_bound = "" if audit.timed_turns == audit.turns else "≥ "
    fields(
        out,
        [
            ("Turns", f"{audit.turns}: {_outcomes(audit)}"),
            ("Requests", f"{audit.requests:,}"),
            ("Tool calls", f"{audit.tool_calls:,}"),
            ("Active time", f"{lower_bound}{_duration(audit.active_ms)}"),
        ],
    )
    out.print()
    times = table("Time", "Duration", "Share", "Recorded for")
    for part, (label, _) in _TIME_LABELS.items():
        ms = audit.time_ms[part]
        if ms is None:
            times.add_row(label, Text(_NOT_RECORDED, style="dim"), "", "")
            continue
        share = f"{100 * ms / audit.active_ms:.0f}%" if audit.active_ms else ""
        times.add_row(label, _duration(ms), share, _coverage(audit, part))
    out.print(times)
    out.print()
    processed, reused = audit.prompt_processed, audit.prompt_reused
    reused_share = _reused_share(audit)
    killed = f"{audit.timed_out} in the foreground, {audit.background_timed_out} in the background"
    fields(
        out,
        [
            ("Prompt tokens processed", _NOT_RECORDED if processed is None else f"{processed:,}"),
            (
                "Prompt tokens reused",
                _NOT_RECORDED
                if reused is None
                else f"{reused:,}" + (f" ({reused_share})" if reused_share else ""),
            ),
            ("Commands killed at their timeout", killed),
        ],
    )


def _summary(audit: SessionAudit) -> str:
    """One session in the list: its largest parts first, then what it does not say."""
    lower_bound = "" if audit.timed_turns == audit.turns else "≥ "
    turns = f"{audit.turns} turn{'s' if audit.turns != 1 else ''}"
    lines = [f"{lower_bound}{_duration(audit.active_ms)} · {turns}: {_outcomes(audit)}"]
    known = [
        (ms, short) for part, (_, short) in _TIME_LABELS.items() if (ms := audit.time_ms[part])
    ]
    known.sort(reverse=True)
    parts = [f"{short} {_duration(ms)}" for ms, short in known]
    if reused_share := _reused_share(audit):
        parts.append(f"{reused_share} of prompt tokens reused")
    if parts:
        lines.append(", ".join(parts))
    missing = [short for part, (_, short) in _TIME_LABELS.items() if audit.time_ms[part] is None]
    if missing:
        lines.append(f"{_NOT_RECORDED}: {', '.join(missing)}")
    return "\n".join(lines) + "\n"


def _print_audits(audits: list[SessionAudit]) -> None:
    out = console()
    count = "latest session" if len(audits) == 1 else f"{len(audits)} latest sessions"
    heading(out, "session audit", f"The {count}, newest first.")
    # Enough of each id to pass back to this command: the time, unless two chats share it.
    shared = Counter(audit.id[:15] for audit in audits)
    fields(
        out,
        [
            (audit.id[: 15 if shared[audit.id[:15]] == 1 else None], _summary(audit))
            for audit in audits
        ],
    )
    hint(out, "Pass a session id for its full report, or --json for exact values.")


@sessions_app.command("audit")
def audit(
    ctx: typer.Context,
    session_id: Annotated[
        str | None,
        typer.Argument(
            metavar="[SESSION]",
            help="Session id, or a unique prefix of one (default: the latest sessions).",
        ),
    ] = None,
    last: Annotated[
        int, typer.Option("--last", "-n", min=1, help="How many of the latest sessions to list.")
    ] = 10,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Only match sessions of this model."),
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print a JSON array with one object per session.")
    ] = False,
) -> None:
    """Show where the time of saved chat sessions went.

    Splits active time into generation, prompt processing, waiting, approvals, tools,
    sleeps and commands killed at their timeout. Also counts how turns ended and what share
    of the prompt tokens the server reused. Reads the saved sessions only, and prints none of
    their messages. Older sessions did not save every value: those show as not recorded.

    Examples:

        drove sessions audit

        drove sessions audit 20261209-101500

        drove sessions audit --last 50 --json
    """
    from drove.session_audit import audit_latest, audit_session
    from drove.sessions import find_session

    sessions_dir: Path = ctx.obj["config"].sessions_dir
    if session_id is not None:
        try:
            audits = [audit_session(find_session(sessions_dir, session_id, model=model))]
        except LookupError as exc:
            error(str(exc), next_step="Copy the id from /info in drove chat, or pass --model.")
            raise typer.Exit(1) from None
    else:
        audits = audit_latest(sessions_dir, last, model=model)
    if json_output:
        typer.echo(json.dumps([item.to_dict() for item in audits], indent=2))
    elif session_id is not None:
        _print_audit(audits[0])
    elif audits:
        _print_audits(audits)
    else:
        info("No saved sessions yet." if model is None else f"No saved sessions of {model}.")
