"""Formatting, unified diffs, token helpers, and live tool-output tails for chat."""

from __future__ import annotations

import difflib
import json
import os
import re
import stat as stat_mod
import threading
import unicodedata
from pathlib import Path
from typing import Any

from drove.compaction import is_masked_tool_output
from drove.tool_policy import (
    TOOL_OUTPUT_LIMIT,
    TRUNCATION_NOTICE,
    cap_prefix,
    join_tool_path,
    valid_path,
)
from drove.tools import _clamp_timeout, _Refused, _valid_wait, apply_edits_to_text, parse_edit_specs
from drove.tui.pane import middle_truncate

TOOL_DENIED = "Error: Tool execution denied by user."
#: Recent warning toasts kept for the Info panel.
WARNINGS_KEPT = 20
#: Most recent tool output kept for the live preview.
TOOL_OUTPUT_TAIL_CHARS = 4096
#: Lines of that tail shown under a running tool.
TOOL_OUTPUT_LINES = 6
TOOL_ARGUMENTS_PREVIEW = 60
DIFF_MAX_FILE_BYTES = 256 * 1024
DIFF_MAX_LINES = 120

# Short explanations for people inspecting a call. The model's tool descriptions
# also contain usage instructions and option names that would crowd the row.
TOOL_HELP = {
    "read_file": "Reads a file or a range of lines and shows the line numbers.",
    "read_tool_output": "Finds text or lines in a saved result without running the tool again.",
    "write_file": "Creates a file or replaces all its contents, creating directories as needed.",
    "edit_file": "Replaces matching text in an existing file and shows the changes.",
    "list_files": "Lists files and folders, optionally including subfolders.",
    "search_files": "Finds files by name or searches their contents for matching lines.",
    "explore_codebase": "Asks a separate read-only agent to investigate the project.",
    "shell_execute": "Runs a shell command, which can change files and start other programs.",
    "check_background_task": "Checks a background command's status and latest output.",
    "fetch_url": "Downloads a page or data from a web address, following redirects.",
    "todo_write": "Updates the task checklist for this conversation.",
}


def _compact_tokens(count: int) -> str:
    if count < 1000:
        return str(count)
    if count < 1_000_000:
        return f"{count / 1000:.1f}k"
    return f"{count / 1_000_000:.1f}M"


def _context_used(usage: dict[str, Any]) -> int | None:
    """Tokens in context after the last reply, or None unless both counts were reported."""
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if type(prompt) is int and type(completion) is int and prompt >= 0 and completion >= 0:
        return prompt + completion
    return None


def _truncate(text: str, limit: int = TOOL_ARGUMENTS_PREVIEW) -> str:
    flat = " ".join(text.split())
    if len(flat) > limit:
        return flat[: limit - 1] + "…"
    return flat


def _preview_arguments(arguments: str) -> str:
    return _truncate(arguments, TOOL_ARGUMENTS_PREVIEW)


# Python calls these printable, but they draw nothing: fillers, blank letters and
# variation selectors. One U+FE0F after a symbol, or in a key such as 1️⃣, is an emoji.
_BLANK = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2800\u3164\ufe00-\ufe0e\uffa0"
    "\U00011d45\U00011d97\U00013441\U00013442\U00016fe4\U0001d159\U000e0100-\U000e01ef]"
    "|(?<![\u00a9\u00ae\u203c\u2049\u2122\u2139\u2190-\u2bff\u3030\u303d\u3297\u3299"
    "\U0001f000-\U0001faff])(?<![#*0-9](?=\ufe0f\u20e3))\ufe0f"
    # Skin tones and the sound marks of half-width kana. After anything else, each takes
    # a cell or two on some terminals and none on others, so a wall of them moves the rest.
    "|(?<![\u261d\u26f9\u270a-\u270d\U0001f300-\U0001f3fa\U0001f400-\U0001faff])"
    "[\U0001f3fb-\U0001f3ff]"
    "|(?<![\uff66-\uff9d])[\uff9e\uff9f]"
)
#: Accents one letter may carry. More are named, as they cover the lines above and below.
_ACCENTS = 4


def _code(char: str) -> str:
    return f"⟨U+{ord(char):04X}⟩"


def visible(text: str) -> str:
    """Show characters that could hide or reorder part of a request the user approves.

    Long gaps are named instead of drawn, so they cannot push text out of view.
    """
    chars = []
    accents = 0
    for char in _BLANK.sub(lambda blank: _code(blank[0]), text):
        accents = accents + 1 if unicodedata.category(char) in ("Mn", "Me") else 0
        plain = (char.isprintable() or char in "\n\t") and accents <= _ACCENTS
        chars.append(char if plain else _code(char))
    shown = "".join(chars)
    shown = re.sub(
        r"⟨(U\+[0-9A-F]+)⟩(?:⟨\1⟩){3,}",
        lambda run: f"⟨{run[0].count('⟨')} × {run[1]}⟩",
        shown,
    )
    shown = re.sub(r"[ \t]{40,}", lambda gap: f" ⟨{len(gap[0])} spaces⟩ ", shown)
    return re.sub(
        r"\n(?:[ \t]*\n){3,}", lambda gap: f"\n⟨{gap[0].count('\n') - 1} blank lines⟩\n", shown
    )


def _mark_lines(text: str) -> str:
    """Mark each further line, as the client only indents the rest of a wrapped one."""
    return text.replace("\n", "\n┆ ")


def _readable(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        return _mark_lines(visible(value))
    return visible(json.dumps(value, ensure_ascii=False))


def approval_title(name: str, arguments: str, *, diff_stat: str | None = None) -> str:
    """Ask about a tool call in plain words."""
    try:
        args = json.loads(arguments)
    except ValueError:
        args = None
    if name == "shell_execute":
        match args:
            case {"terminal": "handoff"}:
                return "Open the interactive shell for this command?"
            case {"terminal": "reuse"}:
                return "Run this command in the interactive shell?"
            case {"background": True}:
                return "Run this command in the background?"
        return "Run this command?"
    if name in ("write_file", "edit_file") and isinstance(args, dict):
        verb = "Write" if name == "write_file" else "Edit"
        return f"{verb} {visible(format_tool_target(name, arguments, diff_stat=diff_stat))}?"
    if name == "fetch_url" and isinstance(args, dict) and "origin" in args:
        return "Fetch from this site?"
    return {
        "read_file": "Read this file?",
        "list_files": "List these files?",
        "search_files": "Search these files?",
        "explore_codebase": "Explore this code?",
        "fetch_url": "Fetch this page?",
    }.get(name, f"Allow {visible(name)}?")


def _argument_name(key: str) -> str:
    """*key* for a prompt, quoted if it could pass for another argument or a line of a diff."""
    if key == "url":
        return "URL"
    if key.isidentifier() and key == key.lower():
        return visible(key).replace("_", " ").capitalize()
    return visible(json.dumps(key, ensure_ascii=False))


def approval_body(name: str, arguments: str, *, diff: str | None = None) -> str:
    """Everything a tool call will use, as text a person can check instead of JSON."""
    try:
        args = json.loads(arguments)
    except ValueError:
        return visible(arguments)
    if not isinstance(args, dict):
        return visible(arguments)
    lines = []
    shown: set[str] = set()
    if name == "shell_execute" and isinstance(args.get("command"), str):
        # The details line names the directory, the mode and the timeout.
        shown = {"command", "workdir", "timeout", "background", "terminal"}
        command = visible(args["command"].strip(" \t\n"))
        # A blank after a backslash makes the next line a command of its own.
        command = re.sub(
            r"(?<=\\)[ \t]+(?=\n)",
            lambda gap: f"⟨{len(gap[0])} space{'s' if len(gap[0]) > 1 else ''}⟩",
            command,
        )
        # Bash's own "> " would empty a file when copied with a line and run.
        lines.append("$ " + _mark_lines(command))
    elif diff is not None:
        shown = {"path", "content", "edits", "old_string", "new_string"}
    lines.extend(
        f"{_argument_name(key)}: {_readable(value)}"
        for key, value in args.items()
        if key not in shown
    )
    if diff is not None:
        lines.append(visible(diff.replace("\r\n", "\n")))
    return "\n".join(lines)


def shell_details(arguments: str) -> str:
    try:
        args = json.loads(arguments)
    except ValueError:
        return "Invalid arguments"
    match args:
        case {"terminal": "handoff"}:
            return "private handoff"
        case {"terminal": "reuse"}:
            return f"reuse Bash · timeout {_clamp_timeout(args.get('timeout')):g}s"
    if not isinstance(args, dict):
        return "Invalid arguments"
    background = args.get("background", False)
    if not isinstance(background, bool):
        return "Invalid arguments"
    mode = "background" if background else "foreground"
    return f"{mode} · timeout {_clamp_timeout(args.get('timeout'), background=background):g}s"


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
        workdir = parsed.get("workdir")
        where = ""
        if isinstance(workdir, str) and workdir.strip():
            where = f" (in {middle_truncate(' '.join(workdir.split()), 44)})"
        return f"$ {cmd}{bg}{where}" if cmd else _preview_arguments(arguments)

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

    if name == "read_tool_output" and isinstance(parsed.get("output_id"), str):
        target = _truncate(parsed["output_id"], 24)
        start, end = parsed.get("start_line", 1), parsed.get("end_line")
        if type(start) is int and ("start_line" in parsed or type(end) is int):
            target += f":L{start}-{end}" if type(end) is int else f":L{start}…"
        if isinstance(query := parsed.get("query"), str):
            target = f"“{_truncate(query, 32)}” in {target}"
        return target

    if name == "check_background_task" and isinstance(parsed.get("task_id"), str):
        target = _truncate(parsed["task_id"], 40)
        wait = parsed.get("wait")
        return f"{target} · wait {wait}s" if _valid_wait(wait) and wait else target

    if name == "list_files":
        raw_path = parsed.get("path")
        if isinstance(raw_path, str) and raw_path.strip():
            return middle_truncate(" ".join(raw_path.split()), 48)
        return "."

    if name == "search_files":
        parts: list[str] = []
        if isinstance(parsed.get("content_query"), str) and parsed["content_query"]:
            parts.append(f"/{_truncate(parsed['content_query'], 28)}/")
        pattern = parsed.get("name_pattern", parsed.get("pattern"))
        if isinstance(pattern, str) and pattern:
            parts.append(_truncate(pattern, 24))
        if isinstance(parsed.get("path"), str) and parsed["path"] not in {"", "."}:
            parts.append(f"in {_truncate(parsed['path'], 24)}")
        return " ".join(parts) or "."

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


def _shown_path(raw_path: str) -> str:
    """*raw_path* for a diff header, quoted if it could pass for another path or a diff line."""
    plain = raw_path == raw_path.strip() and raw_path.isprintable()
    return raw_path if plain else repr(raw_path)


def _read_safe_cwd_file(raw_path: str, cwd: Path) -> tuple[bool, list[str] | None]:
    """Safely read an existing UTF-8 regular file strictly inside *cwd* without symlinks.

    Returns ``(comparable, lines)``:
    - ``(False, None)`` when the target lies outside *cwd* or traverses any symlink, so
      unapproved out-of-tree paths are never probed or revealed before confirmation.
    - ``(False, None)`` also for files whose contents cannot be previewed safely.
    - ``(True, None)`` only when inside *cwd* and absent (new file).
    - ``(True, lines)`` when an existing UTF-8 regular file inside *cwd* was read.
    """
    if not valid_path(raw_path):
        return False, None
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
            return False, None
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            data = handle.read(DIFF_MAX_FILE_BYTES + 1)
        if len(data) > DIFF_MAX_FILE_BYTES:
            return False, None
        return True, data.decode("utf-8").splitlines(keepends=True)
    except OSError, UnicodeDecodeError:
        return False, None
    finally:
        if fd >= 0:
            os.close(fd)


def _cut_diff(lines: list[str], limit: int | None, what: str = "lines") -> list[str]:
    if limit is None or len(lines) <= limit:
        return lines
    return [*lines[:limit], f"… (+{len(lines) - limit} more {what})\n"]


def compute_write_diff(
    arguments: str, cwd: Path | None, limit: int | None = DIFF_MAX_LINES
) -> tuple[str, str] | None:
    """Build a ``(stat, unified_diff)`` preview for ``write_file`` before disk mutation.

    Reads an existing file only when it resides strictly inside *cwd* with no symlink
    components, is a regular UTF-8 file up to ``DIFF_MAX_FILE_BYTES``, and is opened
    with ``O_NOFOLLOW | O_NONBLOCK``. Paths outside *cwd* show only the proposed content
    without probing disk existence. An approval passes no *limit*, to show every line.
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

    display = _shown_path(raw_path)
    new_lines = content.splitlines(keepends=True)
    comparable = False
    old_lines: list[str] | None = None
    if cwd is not None:
        comparable, old_lines = _read_safe_cwd_file(raw_path, cwd)

    if not comparable:
        count = len(content.splitlines()) or (1 if content else 0)
        stat = f"{count} lines"
        header = [f"+++ b/{display}\n"]
        body = _cut_diff([f"+{line.rstrip('\r\n')}\n" for line in new_lines], limit)
        return stat, "".join(header + body).rstrip("\n")

    if old_lines is None:
        added = len(content.splitlines()) or (1 if content else 0)
        stat = f"+{added} new"
        header = ["--- /dev/null\n", f"+++ b/{display}\n"]
        body = _cut_diff([f"+{line.rstrip('\r\n')}\n" for line in new_lines], limit)
        return stat, "".join(header + body).rstrip("\n")

    return _format_unified_diff(old_lines, new_lines, display, limit)


def _format_unified_diff(
    old_lines: list[str], new_lines: list[str], display: str, limit: int | None
) -> tuple[str, str]:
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
    ended = [line if line.endswith("\n") else line + "\n" for line in diff_iter]
    shown = _cut_diff(ended, limit, "diff lines")
    return stat, "".join(shown).rstrip("\n")


def compute_edit_diff(
    arguments: str, cwd: Path | None, limit: int | None = DIFF_MAX_LINES
) -> tuple[str, str] | None:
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

    display = _shown_path(raw_path)
    comparable = False
    old_lines: list[str] | None = None
    if cwd is not None:
        comparable, old_lines = _read_safe_cwd_file(raw_path, cwd)
    if not comparable or old_lines is None:
        body: list[str] = [f"+++ b/{display}\n"]
        for old, new, replace_all in specs:
            if replace_all:
                body.append("@@ every match @@\n")
            body.extend(f"-{ln}\n" for ln in old.splitlines())
            body.extend(f"+{ln}\n" for ln in new.splitlines())
        shown = _cut_diff(body, limit)
        return f"{len(specs)} edit{'s' if len(specs) != 1 else ''}", "".join(shown).rstrip("\n")

    original = "".join(old_lines)
    try:
        updated = apply_edits_to_text(original, specs, display)
    except _Refused:
        return None

    return _format_unified_diff(old_lines, updated.splitlines(keepends=True), display, limit)


def read_outcome(result: str) -> str:
    """Count file content only, excluding pagination and truncation notices."""
    if is_masked_tool_output(result):
        return "removed"
    if TRUNCATION_NOTICE in result:
        return "truncated"
    content = re.sub(r"(?:^|\n)\[(?:more|total) lines: [^\]]+\]\Z", "", result)
    # read_file numbers LF-delimited lines, even in text containing U+2028.
    count = content.count("\n") + int(bool(content) and not content.endswith("\n"))
    return f"{count} line{'s' if count != 1 else ''}"


def summarize_result(name: str, result: str, *, diff_stat: str | None = None) -> str:
    """Produce a compact single-line summary of a tool's result."""
    if not result:
        return "ok"
    if name == "read_file" and (
        is_masked_tool_output(result)
        or TRUNCATION_NOTICE in result
        or result.rpartition("\n")[2].startswith(("[total lines: ", "[more lines: "))
    ):
        return read_outcome(result)
    if name == "read_tool_output" and re.match(r"\d+(?::\d+)?\| ", result):
        excerpts, more, _ = result.partition("\n[Continue with ")
        count = excerpts.count("\n") + 1
        if more:
            return f"{count} shown · more available"
        return f"{count} excerpt{'s' if count != 1 else ''}"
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


def _output_tail(output: str, *, trimmed: bool = False) -> str:
    """Last lines of live or completed output, marking any earlier truncation."""
    lines = output.rstrip("\n").split("\n")
    shown = "\n".join(lines[-TOOL_OUTPUT_LINES:])
    if trimmed or len(lines) > TOOL_OUTPUT_LINES:
        return "… earlier output omitted\n" + shown
    return shown


class ToolOutputTail:
    """Thread-safe record of a running tool's output, read by the UI timer.

    Keeps a short tail for the folded preview and, for the expanded view, the output
    from its start up to the tool output cap.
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
        """Called from the tool's worker thread; synchronizes via the internal lock."""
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
            return _output_tail(self._text, trimmed=self._trimmed)

    def full(self) -> tuple[str, bool]:
        """Everything kept from the start, and whether the cap cut it."""
        with self._lock:
            return self._full, self._full_cut

    def close(self) -> None:
        with self._lock:
            self._closed = True
