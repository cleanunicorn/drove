"""Render a chat session as Markdown or a self-contained HTML page, and write it safely."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Literal

from drove.atomic_write import write_text_atomic, write_text_new
from drove.chat_images import content_text
from drove.compaction import RESTATED, TOOL_OUTPUT_DROPPED
from drove.sessions import Session

ExportFormat = Literal["md", "html"]
EXPORT_FORMATS: tuple[ExportFormat, ...] = ("md", "html")

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_BACKTICKS_RE = re.compile(r"`+")


def title_slug(title: str, limit: int = 48) -> str:
    """Lowercase ASCII words joined by hyphens, or ``session`` when nothing is left."""
    slug = _SLUG_RE.sub("-", title.casefold()).strip("-")[:limit].strip("-")
    return slug or "session"


def default_export_path(session: Session, fmt: ExportFormat, directory: Path) -> Path:
    """``<directory>/<title-slug>-<id>.<fmt>``."""
    return directory / f"{title_slug(session.title)}-{session.id}.{fmt}"


def export_format_for(path: Path | None, fmt: str | None) -> ExportFormat:
    """Resolve the format: explicit *fmt*, else the path's ``.html``/``.htm`` suffix, else md."""
    if fmt is not None:
        normalized = fmt.lower().removeprefix(".")
        if normalized == "markdown":
            normalized = "md"
        if normalized not in EXPORT_FORMATS:
            raise ValueError(f"Unknown export format '{fmt}'. Use md or html.")
        return "html" if normalized == "html" else "md"
    if path is not None and path.suffix.lower() in {".html", ".htm"}:
        return "html"
    return "md"


def render_session(session: Session, fmt: ExportFormat) -> str:
    return export_html(session) if fmt == "html" else export_markdown(session)


def write_export(path: Path, text: str, *, force: bool = False) -> None:
    """Write *text* to *path* (private to the user); refuse to replace a file unless *force*."""
    if force:
        write_text_atomic(path, text)
    else:
        write_text_new(path, text)


def _tool_names(messages: list[dict[str, Any]]) -> dict[str, str]:
    names: dict[str, str] = {}
    for m in messages:
        for call in m.get("tool_calls", []) or []:
            if isinstance(call.get("id"), str):
                names[call["id"]] = call.get("function", {}).get("name", "") or ""
    return names


def _metadata(session: Session) -> list[tuple[str, str]]:
    rows = [("Session", session.id), ("Model", session.model)]
    if session.endpoint:
        rows.append(("Endpoint", session.endpoint))
    if session.cwd:
        rows.append(("Directory", session.cwd))
    rows += [("Created", session.created_at), ("Updated", session.updated_at)]
    return rows


# ── Markdown ────────────────────────────────────────────────────────────────────


def _fence(text: str, info: str = "") -> str:
    """A code block whose fence is longer than any backtick run inside *text*."""
    longest = max((len(run) for run in _BACKTICKS_RE.findall(text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{info}\n{text}\n{fence}"


def _inline_code(text: str) -> str:
    longest = max((len(run) for run in _BACKTICKS_RE.findall(text)), default=0)
    ticks = "`" * (longest + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{ticks}{pad}{text}{pad}{ticks}"


def full_conversation(session: Session) -> list[dict[str, Any]]:
    """The conversation as it happened, undoing what ``/compact`` did to the live history.

    Turns a summary replaced come back from the archive in their original place, and
    tool results ``/compact tools`` stubbed get their original output back. A user
    message a mid-turn summary carried is a copy of an archived one, so it is skipped.
    """
    live = session.messages
    head = live[:1] if live and live[0].get("role") == "system" else []
    archived = [
        message
        for record in session.compactions
        if record.get("kind") == "summary"
        for message in record["messages"]
    ]
    originals = {
        message.get("tool_call_id"): message
        for record in session.compactions
        if record.get("kind") == "tools"
        for message in record["messages"]
    }
    restored = []
    for message in [*head, *archived, *live[len(head) :]]:
        if message.get(RESTATED):
            continue
        original = originals.get(message.get("tool_call_id"))
        stubbed = message.get("role") == "tool" and message.get("content") == TOOL_OUTPUT_DROPPED
        restored.append(original if stubbed and original is not None else message)
    return restored


def export_markdown(session: Session) -> str:
    """Every message, thinking block, tool call and tool result, in conversation order.

    Compacted turns are included: see :func:`full_conversation`.
    """
    messages = full_conversation(session)
    names = _tool_names(messages)
    meta = "\n".join(f"- **{label}:** {_inline_code(value)}" for label, value in _metadata(session))
    blocks = [f"# {session.title}", meta]
    for m in messages:
        role = m["role"]
        content = content_text(m.get("content"))
        if role == "system":
            blocks += ["## System prompt", _fence(content)]
        elif role == "user":
            blocks += ["## User", content]
        elif role == "assistant":
            model = m.get("model") or session.model
            stopped = " (stopped)" if m.get("stopped") else ""
            blocks.append(f"## Assistant · {_inline_code(model)}{stopped}")
            if thinking := m.get("thinking"):
                # Thinking is fenced inside the block so its text cannot close <details>.
                blocks += ["<details><summary>Thinking</summary>", _fence(thinking), "</details>"]
            if content:
                blocks.append(content)
            for call in m.get("tool_calls", []) or []:
                function = call.get("function", {})
                name = function.get("name", "") or "(unnamed tool)"
                arguments = function.get("arguments", "") or ""
                blocks += [f"**Tool call:** {_inline_code(name)}", _fence(arguments, "json")]
        elif role == "tool":
            name = names.get(m.get("tool_call_id", ""), "") or "tool"
            blocks += [f"**Tool result:** {_inline_code(name)}", _fence(content)]
    return "\n\n".join(blocks) + "\n"


# ── HTML ────────────────────────────────────────────────────────────────────────

_CSS = """
body{font-family:system-ui,sans-serif;max-width:52rem;margin:2rem auto;padding:0 1rem;
color:#1f2328;background:#fff;line-height:1.5}
h1{font-size:1.5rem}dl{display:grid;grid-template-columns:max-content 1fr;gap:.2rem 1rem}
dt{font-weight:600}dd{margin:0;word-break:break-all}
section{border-left:3px solid #d0d7de;padding:.2rem 1rem;margin:1.2rem 0}
section.user{border-color:#0969da}section.assistant{border-color:#1a7f37}
section.tool,section.system{border-color:#8c959f}
h2{font-size:.95rem;margin:.3rem 0;color:#57606a}
pre{white-space:pre-wrap;word-wrap:break-word;background:#f6f8fa;padding:.6rem;margin:.4rem 0}
pre.text{background:none;padding:0;font-family:inherit}
@media (prefers-color-scheme:dark){body{color:#e6edf3;background:#0d1117}
pre{background:#161b22}h2{color:#8b949e}}
"""


def _pre(text: str, css_class: str = "") -> str:
    cls = f' class="{css_class}"' if css_class else ""
    return f"<pre{cls}>{html.escape(text)}</pre>"


def export_html(session: Session) -> str:
    """A self-contained page: no scripts or external resources, every value escaped."""
    esc = html.escape
    messages = full_conversation(session)
    names = _tool_names(messages)
    body: list[str] = [f"<h1>{esc(session.title)}</h1>", "<dl>"]
    body += [f"<dt>{esc(label)}</dt><dd>{esc(value)}</dd>" for label, value in _metadata(session)]
    body.append("</dl>")
    for m in messages:
        role = m["role"]
        content = content_text(m.get("content"))
        if role == "system":
            body.append(f'<section class="system"><h2>System prompt</h2>{_pre(content)}</section>')
        elif role == "user":
            body.append(f'<section class="user"><h2>User</h2>{_pre(content, "text")}</section>')
        elif role == "assistant":
            model = m.get("model") or session.model
            stopped = " (stopped)" if m.get("stopped") else ""
            parts = [f"<h2>Assistant · {esc(model)}{stopped}</h2>"]
            if thinking := m.get("thinking"):
                parts.append(f"<details><summary>Thinking</summary>{_pre(thinking)}</details>")
            if content:
                parts.append(_pre(content, "text"))
            for call in m.get("tool_calls", []) or []:
                function = call.get("function", {})
                name = function.get("name", "") or "(unnamed tool)"
                parts.append(f"<p><strong>Tool call:</strong> <code>{esc(name)}</code></p>")
                parts.append(_pre(function.get("arguments", "") or ""))
            body.append(f'<section class="assistant">{"".join(parts)}</section>')
        elif role == "tool":
            name = names.get(m.get("tool_call_id", ""), "") or "tool"
            body.append(
                f'<section class="tool"><h2>Tool result · {esc(name)}</h2>{_pre(content)}</section>'
            )
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "style-src 'unsafe-inline'\">"
        f"<title>{esc(session.title)}</title><style>{_CSS}</style></head>\n<body>\n"
        + "\n".join(body)
        + "\n</body></html>\n"
    )
