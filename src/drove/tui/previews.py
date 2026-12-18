"""Formatting, unified diffs, token helpers, and live tool-output tails for chat."""

from __future__ import annotations

import difflib
import json
import os
import re
import stat as stat_mod
import threading
from pathlib import Path
from typing import Any

from markdown_it import MarkdownIt

from drove.compaction import is_masked_tool_output
from drove.tool_policy import TOOL_OUTPUT_LIMIT, TRUNCATION_NOTICE, cap_prefix, join_tool_path
from drove.tools import _clamp_timeout, _Refused, apply_edits_to_text, parse_edit_specs
from drove.tui.pane import middle_truncate

TOOL_DENIED = "Error: Tool execution denied by user."
PERMISSIONS_OFF_LABEL = "⚠ permissions off"
PERMISSIONS_OFF_SHORT_LABEL = "UNSAFE"
PERMISSIONS_OFF_FULL_MIN_WIDTH = 80
PERMISSIONS_OFF_CONTROLS_MIN_WIDTH = 69
PERMISSIONS_OFF_TOOLTIP = (
    "--dangerously-skip-permissions: every tool call runs without asking, including"
    " shell commands, file writes and URL fetches. Restart without the flag to ask again."
)
#: Recent warning toasts kept for the Info panel.
WARNINGS_KEPT = 20
#: Most recent tool output kept for the live preview; the model always gets all of it.
TOOL_OUTPUT_TAIL_CHARS = 4096
#: Lines of that tail shown under a running tool.
TOOL_OUTPUT_LINES = 6
TOOL_ARGUMENTS_PREVIEW = 60
DIFF_MAX_FILE_BYTES = 256 * 1024
DIFF_MAX_LINES = 120


def _markdown_parser() -> MarkdownIt:
    """Use identical Markdown semantics for display and exact code copying."""
    return MarkdownIt("gfm-like", {"html": False})


def _compact_tokens(count: int) -> str:
    if count < 1000:
        return str(count)
    if count < 1_000_000:
        return f"{count / 1000:.1f}k"
    return f"{count / 1_000_000:.1f}M"


def _context_used(usage: dict[str, Any]) -> int | None:
    """Tokens in context after the last reply, or None unless both counts were reported."""
    counts = [usage.get("prompt_tokens"), usage.get("completion_tokens")]
    if not all(type(count) is int and count >= 0 for count in counts):
        return None
    return sum(counts)  # type: ignore[arg-type]


def _truncate(text: str, limit: int = TOOL_ARGUMENTS_PREVIEW) -> str:
    flat = " ".join(text.split())
    if len(flat) > limit:
        return flat[: limit - 1] + "…"
    return flat


def _preview_arguments(arguments: str) -> str:
    return _truncate(arguments, TOOL_ARGUMENTS_PREVIEW)


def shell_details(arguments: str) -> str:
    try:
        args = json.loads(arguments)
    except ValueError:
        return "Invalid arguments"
    if not isinstance(args, dict):
        return "Invalid arguments"
    mode = "background" if args.get("background") else "foreground"
    return f"{mode} · timeout {_clamp_timeout(args.get('timeout')):g}s"


def format_tool_target(name: str, arguments: str, *, diff_stat: str | None = None) -> str:
    """Summarize a tool call's target in CLI-native form; fall back to literal preview."""
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return _preview_arguments(arguments)
    if not isinstance(parsed, dict) or not parsed:
        return "" if parsed == {} else _preview_arguments(arguments)

    if name == "shell_execute" and isinstance(parsed.get("command"), str):
        cmd = _truncate(parsed["command"], TOOL_ARGUMENTS_PREVIEW)
        bg = " [bg]" if parsed.get("background") is True else ""
        return f"$ {cmd}{bg}" if cmd else _preview_arguments(arguments)

    if name == "write_file" and isinstance(parsed.get("path"), str):
        path = middle_truncate(" ".join(parsed["path"].split()), 44)
        if diff_stat:
            return f"{path} ({diff_stat})"
        content = parsed.get("content")
        if isinstance(content, str):
            lines = len(content.splitlines()) or (1 if content else 0)
            return f"{path} ({lines} lines)"
        return path

    if name == "edit_file" and isinstance(parsed.get("path"), str):
        path = middle_truncate(" ".join(parsed["path"].split()), 44)
        if diff_stat:
            return f"{path} ({diff_stat})"
        edits = parsed.get("edits")
        if isinstance(edits, list) and edits:
            return f"{path} ({len(edits)} edits)"
        return path

    if name == "read_file" and isinstance(parsed.get("path"), str):
        path = middle_truncate(" ".join(parsed["path"].split()), 48)
        start_line = parsed.get("start_line")
        end_line = parsed.get("end_line")
        if type(start_line) is int and start_line > 0:
            span = f":L{start_line}-{end_line}" if type(end_line) is int else f":L{start_line}…"
            return f"{path}{span}"
        offset = parsed.get("offset")
        limit = parsed.get("limit")
        if type(offset) is int and offset > 0:
            span = f":{offset}+{limit}" if type(limit) is int else f":{offset}…"
            return f"{path}{span}"
        return path

    if name == "list_files":
        raw_path = parsed.get("path")
        if isinstance(raw_path, str) and raw_path.strip():
            return middle_truncate(" ".join(raw_path.split()), 48)
        return "."

    if name == "search_files":
        parts: list[str] = []
        if isinstance(parsed.get("content_query"), str) and parsed["content_query"]:
            parts.append(f"/{_truncate(parsed['content_query'], 28)}/")
        if isinstance(parsed.get("pattern"), str) and parsed["pattern"]:
            parts.append(_truncate(parsed["pattern"], 24))
        if isinstance(parsed.get("path"), str) and parsed["path"] not in {"", "."}:
            parts.append(f"in {_truncate(parsed['path'], 24)}")
        if parts:
            return " ".join(parts)

    if name == "fetch_url" and isinstance(parsed.get("url"), str):
        return _truncate(parsed["url"], TOOL_ARGUMENTS_PREVIEW)

    if name == "todo_write" and isinstance(parsed.get("todos"), list):
        todos = [t for t in parsed["todos"] if isinstance(t, dict)]
        done = sum(1 for t in todos if t.get("status") == "completed")
        return f"{done}/{len(todos)} completed" if todos else "cleared"

    if name == "explore_codebase" and isinstance(parsed.get("question"), str):
        q = _truncate(parsed["question"], TOOL_ARGUMENTS_PREVIEW)
        if isinstance(parsed.get("path"), str) and parsed["path"] not in {"", "."}:
            return f"{q} (in {_truncate(parsed['path'], 24)})"
        return q

    return _preview_arguments(arguments)


def _read_safe_cwd_file(raw_path: str, cwd: Path) -> tuple[bool, list[str] | None]:
    """Safely read an existing UTF-8 regular file strictly inside *cwd* without symlinks.

    Returns ``(in_cwd, lines)``:
    - ``(False, None)`` when the target lies outside *cwd* or traverses any symlink, so
      unapproved out-of-tree paths are never probed or revealed before confirmation.
    - ``(True, None)`` when inside *cwd* and absent (new file) or binary/oversized.
    - ``(True, lines)`` when an existing UTF-8 regular file inside *cwd* was read.
    """
    try:
        root = cwd.resolve()
        candidate = join_tool_path(raw_path, root)
        # Reject '..' escapes before touching disk and reject any symlink component.
        rel = candidate.relative_to(root)
    except OSError, RuntimeError, ValueError:
        return False, None
    if ".." in rel.parts:
        return False, None
    cur = root
    for part in rel.parts[:-1]:
        cur = cur / part
        try:
            if cur.is_symlink():
                return False, None
        except OSError:
            return False, None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(candidate, flags)
    except FileNotFoundError:
        return True, None
    except OSError:
        # ELOOP (final symlink) or permission error: do not follow or probe further.
        return False, None
    try:
        st = os.fstat(fd)
        if not stat_mod.S_ISREG(st.st_mode) or st.st_size > DIFF_MAX_FILE_BYTES:
            return True, None
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            data = handle.read(DIFF_MAX_FILE_BYTES + 1)
        if len(data) > DIFF_MAX_FILE_BYTES:
            return True, None
        return True, data.decode("utf-8").splitlines(keepends=True)
    except OSError, UnicodeDecodeError:
        return True, None
    finally:
        if fd >= 0:
            os.close(fd)


def compute_write_diff(arguments: str, cwd: Path | None) -> tuple[str, str] | None:
    """Build a ``(stat, unified_diff)`` preview for ``write_file`` before disk mutation.

    Reads an existing file only when it resides strictly inside *cwd* with no symlink
    components, is a regular UTF-8 file up to ``DIFF_MAX_FILE_BYTES``, and is opened
    with ``O_NOFOLLOW | O_NONBLOCK``. Paths outside *cwd* show only the proposed content
    without probing disk existence.
    """
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    raw_path = parsed.get("path")
    content = parsed.get("content")
    if not isinstance(raw_path, str) or not raw_path.strip() or not isinstance(content, str):
        return None

    display = raw_path.strip()
    new_lines = content.splitlines(keepends=True)
    in_cwd = False
    old_lines: list[str] | None = None
    if cwd is not None:
        in_cwd, old_lines = _read_safe_cwd_file(raw_path, cwd)

    if not in_cwd:
        count = len(content.splitlines()) or (1 if content else 0)
        stat = f"{count} lines"
        header = [f"+++ b/{display}\n"]
        body = [f"+{line.rstrip('\r\n')}\n" for line in new_lines[:DIFF_MAX_LINES]]
        if len(new_lines) > DIFF_MAX_LINES:
            body.append(f"… (+{len(new_lines) - DIFF_MAX_LINES} more lines)\n")
        return stat, "".join(header + body).rstrip("\n")

    if old_lines is None:
        added = len(content.splitlines()) or (1 if content else 0)
        stat = f"+{added} new"
        header = ["--- /dev/null\n", f"+++ b/{display}\n"]
        body = [f"+{line.rstrip('\r\n')}\n" for line in new_lines[:DIFF_MAX_LINES]]
        if len(new_lines) > DIFF_MAX_LINES:
            body.append(f"… (+{len(new_lines) - DIFF_MAX_LINES} more lines)\n")
        return stat, "".join(header + body).rstrip("\n")

    diff_iter = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{display}",
            tofile=f"b/{display}",
            n=3,
        )
    )
    if not diff_iter:
        return "unchanged", f"--- a/{display}\n+++ b/{display}\n(no changes)"

    added = sum(1 for line in diff_iter if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff_iter if line.startswith("-") and not line.startswith("---"))
    stat = f"+{added} -{removed}"
    shown = [line if line.endswith("\n") else line + "\n" for line in diff_iter[:DIFF_MAX_LINES]]
    if len(diff_iter) > DIFF_MAX_LINES:
        shown.append(f"… (+{len(diff_iter) - DIFF_MAX_LINES} more diff lines)\n")
    return stat, "".join(shown).rstrip("\n")


def compute_edit_diff(arguments: str, cwd: Path | None) -> tuple[str, str] | None:
    """Build a ``(stat, unified_diff)`` preview for ``edit_file`` before disk mutation."""
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    raw_path = parsed.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    try:
        specs = parse_edit_specs(parsed)
    except _Refused:
        return None

    display = raw_path.strip()
    in_cwd = False
    old_lines: list[str] | None = None
    if cwd is not None:
        in_cwd, old_lines = _read_safe_cwd_file(raw_path, cwd)
    if not in_cwd or old_lines is None:
        body: list[str] = [f"+++ b/{display}\n"]
        for old, new, _ in specs:
            body.extend(f"-{ln}\n" for ln in old.splitlines())
            body.extend(f"+{ln}\n" for ln in new.splitlines())
        shown = body[:DIFF_MAX_LINES]
        if len(body) > DIFF_MAX_LINES:
            shown.append(f"… (+{len(body) - DIFF_MAX_LINES} more lines)\n")
        return f"{len(specs)} edit{'s' if len(specs) != 1 else ''}", "".join(shown).rstrip("\n")

    original = "".join(old_lines)
    try:
        updated = apply_edits_to_text(original, specs, display)
    except _Refused:
        return None

    diff_iter = list(
        difflib.unified_diff(
            old_lines,
            updated.splitlines(keepends=True),
            fromfile=f"a/{display}",
            tofile=f"b/{display}",
            n=3,
        )
    )
    if not diff_iter:
        return "unchanged", f"--- a/{display}\n+++ b/{display}\n(no changes)"
    added = sum(1 for line in diff_iter if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff_iter if line.startswith("-") and not line.startswith("---"))
    stat = f"+{added} -{removed}"
    shown = [line if line.endswith("\n") else line + "\n" for line in diff_iter[:DIFF_MAX_LINES]]
    if len(diff_iter) > DIFF_MAX_LINES:
        shown.append(f"… (+{len(diff_iter) - DIFF_MAX_LINES} more diff lines)\n")
    return stat, "".join(shown).rstrip("\n")


def read_outcome(result: str) -> str:
    """Count file content only, excluding pagination and truncation notices."""
    if is_masked_tool_output(result):
        return "removed"
    if result.endswith(TRUNCATION_NOTICE):
        return "truncated"
    content = re.sub(r"\n\[more lines: [^\]]+\]\Z", "", result)
    count = len(content.splitlines())
    return f"{count} line{'s' if count != 1 else ''}"


def summarize_result(name: str, result: str, *, diff_stat: str | None = None) -> str:
    """Produce a compact single-line summary of a tool's result."""
    if not result:
        return "ok"
    if name == "shell_execute":
        code_line = ""
        first_output = ""
        for raw in result.splitlines():
            stripped = raw.strip()
            if stripped.startswith("Return code:"):
                code = stripped.removeprefix("Return code:").strip()
                code_line = f"exit {code}"
            elif stripped and stripped not in {"STDOUT:", "STDERR:"} and not first_output:
                first_output = stripped
        if code_line and first_output:
            return _truncate(f"{code_line} · {first_output}", 80)
        if code_line:
            return code_line
    if name == "write_file" and diff_stat and result.startswith("Successfully"):
        return f"saved ({diff_stat})"
    if name == "edit_file" and diff_stat and result.startswith("Successfully"):
        return f"edited ({diff_stat})"
    flat = " ".join(result.splitlines()).strip()
    if len(flat) > 100:
        return flat[:99] + "…"
    return flat


def format_tool_body(
    arguments: str,
    result: str | None,
    *,
    diff: tuple[str, str] | None = None,
    output: str | None = None,
) -> str:
    """Build the literal expanded body of a tool call entry.

    *output* is what a running tool has printed so far; the result replaces it.
    """
    sections = [f"Arguments: {arguments}"]
    if diff is not None:
        sections.append(f"Diff ({diff[0]}):\n{diff[1]}")
    if result is not None:
        sections.append(f"Result:\n{result}")
    elif output:
        sections.append(f"Output so far:\n{output}")
    return "\n\n".join(sections)


class ToolOutputTail:
    """Thread-safe record of a running tool's output, read by the UI timer.

    Keeps a short tail for the folded preview and, for the expanded view, the output
    from its start up to the tool output cap, as the model will receive it.
    """

    def __init__(
        self, limit: int = TOOL_OUTPUT_TAIL_CHARS, full_limit: int = TOOL_OUTPUT_LIMIT
    ) -> None:
        self._limit = limit
        self._full_limit = full_limit
        self._lock = threading.Lock()
        self._text = ""
        self._trimmed = False
        self._full = ""
        self._full_bytes = 0
        self._full_cut = False
        self._dirty = False
        self._closed = False

    def append(self, text: str) -> None:
        """Called from the tool's worker thread; never touches widgets."""
        with self._lock:
            if self._closed:
                return
            self._text += text
            if len(self._text) > self._limit:
                self._text = self._text[-self._limit :]
                self._trimmed = True
            if not self._full_cut:
                self._full += text
                self._full_bytes += len(text.encode("utf-8", errors="surrogatepass"))
                if self._full_bytes > self._full_limit:
                    self._full = cap_prefix(self._full, self._full_limit)
                    self._full_cut = True
            self._dirty = True

    def take(self) -> str | None:
        """The text to show if it changed since the last call, else None."""
        with self._lock:
            if not self._dirty:
                return None
            self._dirty = False
            lines = self._text.rstrip("\n").split("\n")
            shown = "\n".join(lines[-TOOL_OUTPUT_LINES:])
            if self._trimmed or len(lines) > TOOL_OUTPUT_LINES:
                shown = "… earlier output omitted\n" + shown
            return shown

    def full(self) -> tuple[str, bool]:
        """Everything kept from the start, and whether the cap cut it."""
        with self._lock:
            return self._full, self._full_cut

    def close(self) -> None:
        with self._lock:
            self._closed = True
