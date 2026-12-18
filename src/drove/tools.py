"""Tool definitions and execution for TUI function calling."""

from __future__ import annotations

import ast
import codecs
import difflib
import fnmatch
import io
import json
import math
import os
import re
import selectors
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import tomllib
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from typing import IO, Any

import httpx

from drove.tool_policy import (
    READ_TOOLS,
    TOOL_OUTPUT_LIMIT,
    TRUNCATION_NOTICE,
    canonical_origin,
    cap_middle_output,
    cap_output,
    cap_prefix,
    is_blocked_address,
    join_tool_path,
    normalize_command,
    url_port,
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read the contents of a file from disk with 1-based line numbers."
                " For large files, pass start_line/end_line (1-based) or offset/limit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative path to the file to read.",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Line offset to start from (0-based, default 0).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max lines to read (default: 200).",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line (alternative to offset).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive end line (alternative to limit).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create a new file or replace an entire file on disk. Creates parent directories"
                " automatically. Prefer edit_file when modifying part of an existing file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative path to the file to write.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Make surgical text replacements in an existing file. Pass old_string and"
                " new_string for one change, or edits for multiple changes in one call."
                " Returns a unified diff and any syntax warnings."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative path to the file to edit.",
                    },
                    "old_string": {
                        "type": "string",
                        "description": (
                            "Existing text to replace (include surrounding lines for uniqueness)."
                        ),
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace every occurrence of old_string (default: false).",
                    },
                    "edits": {
                        "type": "array",
                        "description": (
                            "Multiple sequential {old_string, new_string, replace_all?} edits."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_string": {"type": "string"},
                                "new_string": {"type": "string"},
                                "replace_all": {"type": "boolean"},
                            },
                            "required": ["old_string", "new_string"],
                        },
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files and directories in a given path."
                " Recursive listings skip .gitignore and build/cache folders by default."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The directory path to list (default: current directory).",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Whether to list subdirectories recursively.",
                    },
                    "include_ignored": {
                        "type": "boolean",
                        "description": "Include gitignored and cache/venv directories.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell_execute",
            "description": "Run a shell command and return its output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute.",
                    },
                    "background": {
                        "type": "boolean",
                        "description": "Run command in background (returns task ID).",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Execution timeout in seconds (1-600, default: 30).",
                    },
                    "workdir": {
                        "type": "string",
                        "description": (
                            "Directory to run the command in (relative to working directory or"
                            " absolute; default: working directory)."
                        ),
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch the content of an http(s) URL (HTTP GET, follows redirects).",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to fetch.",
                    }
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": (
                "Search files by glob name_pattern and/or regex/text content_query."
                " Returns path:line: match snippets and skips gitignored/cache dirs by default."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The directory to search in (default: current directory).",
                    },
                    "name_pattern": {
                        "type": "string",
                        "description": "Glob pattern for filenames (e.g. '*.py').",
                    },
                    "content_query": {
                        "type": "string",
                        "description": "Regex or literal text to find inside files.",
                    },
                    "regex": {
                        "type": "boolean",
                        "description": (
                            "Treat content_query strictly as regex (true) or literal (false)."
                            " Omit to auto-fallback to literal on invalid regex syntax."
                        ),
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Case-sensitive content match (default: true).",
                    },
                    "context_lines": {
                        "type": "integer",
                        "description": "Surrounding lines of context per match (0-5, default: 0).",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Whether to search recursively (default: true).",
                    },
                    "include_ignored": {
                        "type": "boolean",
                        "description": "Include gitignored and cache/venv directories.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_background_task",
            "description": "Check the status and output of a background task.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "string",
                        "description": "The ID of the task to check.",
                    }
                },
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todo_write",
            "description": (
                "Create or update a structured task checklist to track progress on multi-step"
                " coding tasks. Pass the full updated list each time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "description": "Ordered list of checklist items.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": {
                                    "type": "string",
                                    "description": "Short imperative description of the step.",
                                },
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed"],
                                },
                            },
                            "required": ["content", "status"],
                        },
                    }
                },
                "required": ["todos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explore_codebase",
            "description": (
                "Run a bounded, read-only exploration subagent to search and inspect files"
                " in an isolated context window, returning only a concise summary with file"
                " paths and line numbers. Use for broad repository questions so large raw"
                " file reads do not clutter the main conversation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Specific question to answer about the codebase.",
                    },
                    "path": {
                        "type": "string",
                        "description": (
                            "Directory or file path to focus exploration on"
                            " (default: working directory)."
                        ),
                    },
                },
                "required": ["question"],
            },
        },
    },
]

EXPLORE_READ_TOOL_NAMES = frozenset({"read_file", "list_files", "search_files"})
EXPLORE_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    d for d in TOOL_DEFINITIONS if d["function"]["name"] in EXPLORE_READ_TOOL_NAMES
]
PLAN_MODE_BLOCKED_TOOLS = frozenset({"write_file", "edit_file", "shell_execute"})
PLAN_MODE_NOTE = (
    "[Plan mode active — read-only] Explore the codebase using read_file, search_files,"
    " list_files, explore_codebase, and todo_write, then present a concrete step-by-step plan."
    " Do NOT call write_file, edit_file, or shell_execute until plan mode is turned off."
)
PLAN_MODE_DENIED = (
    "Error: Plan mode is active (read-only). File edits and shell commands are disabled; use"
    " read_file, search_files, list_files, explore_codebase, or todo_write to design the plan,"
    " or ask the user to run /plan off to implement."
)


def with_plan_mode_note(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a shallow copy of *messages* with the read-only plan mode note in system prompt."""
    if messages and messages[0].get("role") == "system":
        existing = messages[0].get("content") or ""
        updated_first = {**messages[0], "content": f"{existing}\n\n{PLAN_MODE_NOTE}".strip()}
        return [updated_first, *messages[1:]]
    return [{"role": "system", "content": PLAN_MODE_NOTE}, *messages]


#: Receives decoded output while a foreground shell command runs (on its worker thread).
OutputCallback = Callable[[str], None]
#: Asks the user, from the tool's worker thread, whether fetch_url may reach an origin
#: (scheme://host:port); the flag is set when the host resolves to an internal address.
OriginApproval = Callable[[str, bool], bool]

_READ_CHUNK = 4096
_READ_DEFAULT_LINES = 200
_READ_MAX_TOTAL_COUNT = 100_000
_SEARCH_MAX_FILE_BYTES = 1024 * 1024  # content queries skip larger files
_SEARCH_BINARY_SAMPLE = 8192  # a NUL byte in this prefix marks a file as binary
_SEARCH_LINE_MAX_CHARS = 300
_SEARCH_MAX_MATCHES_PER_FILE = 50
_GIT_LIST_TIMEOUT = 5.0
_SKIP_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
        "target",
        "site-packages",
    }
)
_LINE_NUM_PREFIX_RE = re.compile(r"^\s*\d+\|\s?(.*)$")
_SHELL_DEFAULT_TIMEOUT = 30
_SHELL_MAX_TIMEOUT = 600
# How often a stoppable command checks whether it was asked to stop.
_STOP_POLL_SECONDS = 0.05
# What a shell result keeps of each stream; both shares and the frame fit the output cap.
_STDOUT_LIMIT = 13 * 1024
_STDERR_LIMIT = 6 * 1024
_MAX_BACKGROUND_RUNNING = 4
_MAX_BACKGROUND_FINISHED = 16
_BACKGROUND_RETENTION_SECONDS = 600.0
_FETCH_MAX_REDIRECTS = 5
_FETCH_TIMEOUT = 30.0

#: Replaced by tests with a fake network; None means real connections.
_fetch_transport: httpx.BaseTransport | None = None


class ToolFailure(str):
    """A tool result that reports a failure; its text is sent to the model unchanged."""


class ToolStopped(ToolFailure):
    """A tool result for a command the user stopped while it ran."""


@dataclass
class ToolContext:
    """What the chat approved for one call. Direct callers may leave it out.

    *read_roots* limits the directories read tools open (None: no limit).
    *write_roots* limits editor-approved writes (None: per-call approval or Allow all).
    *approved_origins* are the scheme://host:port origins fetch_url may reach (None:
    any public one), and *internal_origins* those that may also resolve to internal
    addresses. *approve_origin* asks the user about any other origin met on the way.
    Setting *stop* kills a running shell command, which then returns what it printed.
    """

    cwd: Path = field(default_factory=Path.cwd)
    read_roots: tuple[Path, ...] | None = None
    write_roots: tuple[Path, ...] | None = None
    approved_origins: set[str] | None = None
    internal_origins: set[str] = field(default_factory=set)
    approve_origin: OriginApproval | None = None
    stop: threading.Event | None = None
    background_owner: str | None = None
    ruff_check: bool = False
    file_versions: dict[Path, tuple[int, int, int, int]] = field(default_factory=dict)


class _Refused(Exception):
    """Raised inside a tool to return its message as a ToolFailure."""


# Background tasks by ID, guarded by _background_lock
_background_tasks: dict[str, dict[str, Any]] = {}
_background_lock = threading.Lock()
_todos_by_owner: dict[str, list[dict[str, str]]] = {}
_todos_lock = threading.Lock()
_MAX_TODO_OWNERS = 64
_TODO_STATUS_GLYPHS = {"completed": "[x]", "in_progress": "[~]", "pending": "[ ]"}


class ToolLoopGuard:
    """Per-turn repetition circuit breaker for open-weight tool loops."""

    MAX_IDENTICAL_FAILURES = 2
    MAX_CONSECUTIVE_IDENTICAL = 3

    def __init__(self) -> None:
        self._failures: dict[tuple[str, str], int] = {}
        self._last_sig: tuple[str, str] | None = None
        self._streak = 0

    @staticmethod
    def _normalize(arguments: str) -> str:
        try:
            parsed = json.loads(arguments)
            return json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        except ValueError:
            return arguments.strip()

    def check(self, name: str, arguments: str) -> ToolFailure | None:
        sig = (name, self._normalize(arguments))
        fails = self._failures.get(sig, 0)
        if fails >= self.MAX_IDENTICAL_FAILURES:
            return ToolFailure(
                f"Error: Loop detected — {name} already failed {fails} times with these exact"
                " arguments. Stop repeating this call: inspect the error or surrounding file lines"
                " and try a different approach."
            )
        if (
            name in READ_TOOLS
            and self._last_sig == sig
            and self._streak >= self.MAX_CONSECUTIVE_IDENTICAL
        ):
            return ToolFailure(
                f"Error: Loop detected — {name} was called {self._streak} times in a row with"
                " identical arguments. Use the result already in context or advance to the next"
                " step."
            )
        return None

    def record(self, name: str, arguments: str, *, failed: bool) -> None:
        sig = (name, self._normalize(arguments))
        if self._last_sig == sig:
            self._streak += 1
        else:
            self._last_sig = sig
            self._streak = 1
        if failed:
            self._failures[sig] = self._failures.get(sig, 0) + 1
        else:
            self._failures.pop(sig, None)
            if name in {"write_file", "edit_file", "shell_execute"}:
                self._failures.clear()


def execute_tool(
    name: str,
    arguments: str,
    on_output: OutputCallback | None = None,
    *,
    context: ToolContext | None = None,
) -> str:
    """Execute a tool call and return the result, capped to the tool output limit.

    Failures come back as ToolFailure. *on_output* receives shell output as it arrives.
    """
    return cap_output(_dispatch(name, arguments, on_output, context or ToolContext()))


def _version(path: Path) -> tuple[int, int, int, int] | None:
    try:
        info = path.stat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
    except OSError:
        return None


def _file_call(name: str, args: dict[str, Any], context: ToolContext) -> str:
    path = _path_arg(args, context, "").absolute()
    if name == "read_file":
        _check_roots(path, context)
    else:
        _check_write_scope(path, context)
    before = _version(path)
    if name != "read_file" and context.file_versions.get(path, before) != before:
        return ToolFailure(
            f"Error: {path} changed since the last read or edit. "
            "Use read_file again before editing."
        )
    operation = {"read_file": _read_file, "edit_file": _edit_file, "write_file": _write_file}[name]
    result = operation(args, context)
    if not isinstance(result, ToolFailure):
        version = before if name == "read_file" else _version(path)
        if version is not None:
            context.file_versions[path] = version
    return result


def _dispatch(
    name: str, arguments: str, on_output: OutputCallback | None, context: ToolContext
) -> str:
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError:
        return ToolFailure(f"Error: invalid JSON arguments: {arguments}")
    if not isinstance(args, dict):
        return ToolFailure(f"Error: arguments must be a JSON object: {arguments}")

    try:
        if name in {"read_file", "write_file", "edit_file"}:
            return _file_call(name, args, context)
        elif name == "list_files":
            return _list_files(args, context)
        elif name == "shell_execute":
            return _shell_execute(args, context, on_output)
        elif name == "fetch_url":
            return _fetch_url(args, context)
        elif name == "search_files":
            return _search_files(args, context)
        elif name == "check_background_task":
            return _check_background_task(args, context.background_owner)
        elif name == "todo_write":
            return _todo_write(args, context)
        elif name == "explore_codebase":
            validated = validate_explore_args(arguments, context)
            if isinstance(validated, ToolFailure):
                return validated
            return ToolFailure("Error: explore_codebase requires an active chat session")
        else:
            return ToolFailure(f"Error: unknown tool '{name}'")
    except _Refused as refusal:
        return ToolFailure(str(refusal))


def _mark_truncated(text: str) -> str:
    """*text* within the output cap, always ending with the truncation notice."""
    return cap_prefix(text + TRUNCATION_NOTICE)


def _path_arg(args: dict[str, Any], context: ToolContext, default: str) -> Path:
    value = args.get("path", default)
    if not isinstance(value, str):
        raise _Refused("Error: path must be a string")
    return join_tool_path(value, context.cwd)


def _count_arg(args: dict[str, Any], key: str, default: int) -> int:
    value = args.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _Refused(f"Error: {key} must be a non-negative integer")
    return int(value)


def _within_roots(path: Path, roots: tuple[Path, ...]) -> bool:
    try:
        resolved = path.resolve()
    except OSError, RuntimeError:
        return False
    return any(resolved.is_relative_to(root) for root in roots)


def _check_roots(path: Path, context: ToolContext) -> None:
    """Refuse a target that resolves outside the directories approved for this call."""
    if context.read_roots is not None and not _within_roots(path, context.read_roots):
        raise _Refused(
            f"Error: {path} resolves outside the approved directories;"
            " it was not read. Call the tool on that path directly to ask the user."
        )


def _read_file(args: dict[str, Any], context: ToolContext) -> str:
    path = _path_arg(args, context, "")
    offset = _count_arg(args, "offset", 0)
    limit = _count_arg(args, "limit", _READ_DEFAULT_LINES)
    if args.get("start_line") is not None:
        start_line = _count_arg(args, "start_line", 1)
        if start_line < 1:
            raise _Refused("Error: start_line must be >= 1")
        offset = start_line - 1
    if args.get("end_line") is not None:
        end_line = _count_arg(args, "end_line", offset + 1)
        if end_line < offset + 1:
            raise _Refused("Error: end_line must be >= start_line")
        limit = end_line - offset
    numbered = args.get("numbered", True)
    if not isinstance(numbered, bool):
        raise _Refused("Error: numbered must be a boolean")

    _check_roots(path, context)  # first, so missing paths outside the roots are not revealed
    if not path.exists():
        return ToolFailure(f"Error: file not found: {path}")
    if not path.is_file():
        return ToolFailure(f"Error: not a file: {path}")

    lines: list[str] = []
    used = skipped = read = extra = 0
    truncated = False
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            while skipped < offset and _skip_line(f):
                skipped += 1
            while read < limit:
                prefix = f"{skipped + read + 1}| " if numbered else ""
                # Bound allocations even for a single multi-megabyte line.
                line = f.readline(TOOL_OUTPUT_LIMIT - used + 1)
                if not line:
                    break
                read += 1
                piece = prefix + line
                lines.append(piece)
                used += len(piece.encode("utf-8", errors="surrogatepass"))
                if used > TOOL_OUTPUT_LIMIT:
                    truncated = True
                    if not line.endswith("\n"):
                        _skip_line(f)
                    break
            while extra < _READ_MAX_TOTAL_COUNT and _skip_line(f):
                extra += 1
    except OSError as e:
        return ToolFailure(f"Error reading file: {e}")

    total = f"{skipped + read + extra}{'+' if extra == _READ_MAX_TOTAL_COUNT else ''}"
    text = "".join(lines)
    if extra and not truncated:
        footer = (
            f"\n[more lines: showing {skipped + 1}-{skipped + read} of {total}; "
            f"continue with offset={skipped + read}]"
        )
    else:
        footer = f"[total lines: {total}]"
        if text and not text.endswith("\n"):
            footer = "\n" + footer
    return cap_prefix(text, TOOL_OUTPUT_LIMIT - len(footer)) + footer


def _skip_line(f: IO[str]) -> bool:
    """Skip one line in bounded chunks; False at end of file."""
    while True:
        chunk = f.readline(_READ_CHUNK)
        if not chunk:
            return False
        if chunk.endswith("\n"):
            return True


def _check_write_scope(path: Path, context: ToolContext) -> None:
    if context.write_roots is not None and not _within_roots(path, context.write_roots):
        raise _Refused(f"Error: {path} resolves outside the approved write directories")


def _check_syntax(path: Path, content: str) -> str | None:
    """Validate syntax for Python, JSON, and TOML files; return a warning or None."""
    suffix = path.suffix.lower()
    if suffix in {".py", ".pyi"}:
        try:
            ast.parse(content, filename=str(path))
        except SyntaxError as exc:
            loc = f"line {exc.lineno}" if exc.lineno else "unknown line"
            return (
                f"Warning: syntax error in {path.name} ({loc}): {exc.msg}. Fix it before finishing."
            )
    elif suffix == ".json":
        try:
            json.loads(content)
        except json.JSONDecodeError as exc:
            return (
                f"Warning: syntax error in {path.name} (line {exc.lineno}, col {exc.colno}): "
                f"{exc.msg}. Fix it before finishing."
            )
    elif suffix == ".toml":
        try:
            tomllib.loads(content)
        except tomllib.TOMLDecodeError as exc:
            return f"Warning: syntax error in {path.name}: {exc}. Fix it before finishing."
    return None


def _edit_diagnostics(path: Path, content: str, context: ToolContext) -> str | None:
    warning = _check_syntax(path, content)
    if warning or not context.ruff_check or path.suffix.lower() not in {".py", ".pyi"}:
        return warning
    # Feed the exact edit on stdin. Ignore project configuration and never apply fixes.
    try:
        proc = subprocess.run(
            [
                "ruff",
                "check",
                "--isolated",
                "--no-cache",
                "--output-format=concise",
                "--stdin-filename",
                path.name,
                "-",
            ],
            input=content,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Ruff unavailable: {exc}"
    if proc.returncode:
        return "Ruff diagnostics:\n" + (proc.stdout or proc.stderr).strip()[:2000]
    return None


def check_file_syntax(path: Path) -> str | None:
    """Validate syntax of an existing on-disk file; None when valid or unchecked."""
    if not path.is_file():
        return None
    try:
        content = path.read_text(encoding="utf-8")
    except OSError, UnicodeDecodeError:
        return None
    return _check_syntax(path, content)


def resolve_edited_path(name: str, arguments: str, cwd: Path) -> Path | None:
    """Resolved path targeted by ``write_file`` or ``edit_file``, or None."""
    if name not in {"write_file", "edit_file"}:
        return None
    try:
        args = json.loads(arguments)
    except ValueError:
        return None
    if not isinstance(args, dict) or not isinstance(args.get("path"), str) or not args["path"]:
        return None
    try:
        return join_tool_path(args["path"], cwd).resolve()
    except OSError, RuntimeError:
        return None


def _write_file(args: dict[str, Any], context: ToolContext) -> str:
    path = _path_arg(args, context, "")
    content = args.get("content", "")
    if not isinstance(content, str):
        return ToolFailure("Error: content must be a string")

    _check_write_scope(path, context)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _check_write_scope(path, context)
        path.write_text(content, encoding="utf-8")
    except OSError as e:
        return ToolFailure(f"Error writing file: {e}")
    msg = f"Successfully wrote {len(content)} bytes to {path}"
    if warning := _edit_diagnostics(path, content, context):
        msg += f"\n{warning}"
    return msg


def parse_edit_specs(args: dict[str, Any]) -> list[tuple[str, str, bool]]:
    """Extract ``(old_string, new_string, replace_all)`` tuples from ``edit_file`` args."""
    raw_edits = args.get("edits")
    if raw_edits is not None:
        if not isinstance(raw_edits, list) or not raw_edits:
            raise _Refused(
                "Error: edits must be a non-empty list of {old_string, new_string} objects"
            )
        specs: list[tuple[str, str, bool]] = []
        for item in raw_edits:
            if not isinstance(item, dict):
                raise _Refused("Error: each entry in edits must be an object")
            old = item.get("old_string")
            new = item.get("new_string")
            rep = item.get("replace_all", False)
            if not isinstance(old, str) or not isinstance(new, str) or not isinstance(rep, bool):
                raise _Refused(
                    "Error: each edit needs string old_string/new_string and bool replace_all"
                )
            if not old:
                raise _Refused("Error: old_string in edits must not be empty")
            specs.append((old, new, rep))
        return specs

    old = args.get("old_string")
    new = args.get("new_string")
    rep = args.get("replace_all", False)
    if not isinstance(old, str) or not isinstance(new, str):
        raise _Refused("Error: edit_file requires old_string and new_string (or an edits list)")
    if not isinstance(rep, bool):
        raise _Refused("Error: replace_all must be a boolean")
    if not old:
        raise _Refused("Error: old_string must not be empty; use write_file to create a new file")
    return [(old, new, rep)]


def _leading_spaces(line: str) -> int:
    expanded = line.expandtabs(4)
    return len(expanded) - len(expanded.lstrip(" "))


def _dedent_block(lines: list[str]) -> tuple[int, list[str]]:
    indents = [_leading_spaces(ln) for ln in lines if ln.strip()]
    base = min(indents) if indents else 0
    out: list[str] = []
    for ln in lines:
        if not ln.strip():
            out.append("")
        else:
            expanded = ln.expandtabs(4).rstrip(" \t\r\n")
            out.append(expanded[base:])
    return base, out


def _reindent_lines(lines: list[str], delta: int) -> list[str]:
    if delta == 0:
        return lines
    adjusted: list[str] = []
    for ln in lines:
        if not ln.strip():
            adjusted.append("")
        elif delta > 0:
            adjusted.append((" " * delta) + ln)
        else:
            remove = min(-delta, len(ln) - len(ln.lstrip(" ")))
            adjusted.append(ln[remove:])
    return adjusted


def _ambiguous_error(display_path: str, line_numbers: list[int]) -> _Refused:
    shown = ", ".join(str(n) for n in line_numbers[:10])
    more = f" (+{len(line_numbers) - 10} more)" if len(line_numbers) > 10 else ""
    return _Refused(
        f"Error: old_string matched {len(line_numbers)} locations in {display_path} "
        f"(lines {shown}{more}). Include more surrounding lines to make it unique, "
        "or set replace_all=true."
    )


def _closest_snippet(file_lines: list[str], old_lines: list[str]) -> str:
    if not file_lines:
        return "(file is empty)"
    target = [ln.strip() for ln in old_lines if ln.strip()]
    if not target:
        end = min(len(file_lines), 10)
        body = "\n".join(f"{i + 1}| {file_lines[i].rstrip('\r\n')}" for i in range(end))
        return f"First lines (1-{end}):\n{body}"

    win_len = max(1, min(len(old_lines), len(file_lines)))
    file_stripped = [ln.strip() for ln in file_lines]
    # Narrow candidates on large files via exact stripped-line hits before SequenceMatcher.
    anchors = {ln for ln in target if len(ln) >= 4}
    candidates: list[int] = []
    if len(file_lines) > 400 and anchors:
        for idx, stripped in enumerate(file_stripped):
            if stripped in anchors:
                start = max(0, idx - win_len)
                stop = min(len(file_lines) - win_len + 1, idx + 2)
                candidates.extend(range(start, stop))
        candidates = sorted(set(candidates))
    if not candidates:
        step = max(1, (len(file_lines) - win_len + 1) // 400)
        candidates = list(range(0, max(1, len(file_lines) - win_len + 1), step))

    best_idx = 0
    best_score = -1.0
    needle = "\n".join(ln.strip() for ln in old_lines)
    for start in candidates:
        chunk = "\n".join(file_stripped[start : start + win_len])
        score = difflib.SequenceMatcher(None, needle, chunk).ratio()
        if score > best_score:
            best_score = score
            best_idx = start

    lo = max(0, best_idx - 2)
    hi = min(len(file_lines), best_idx + win_len + 2)
    body = "\n".join(f"{i + 1}| {file_lines[i].rstrip('\r\n')}" for i in range(lo, hi))
    return f"Closest section (lines {lo + 1}-{hi}):\n{body}"


def _strip_copied_line_numbers(text: str, old: str, new: str) -> tuple[str, str]:
    """Strip ``LINE| `` prefixes if the model copied numbered ``read_file`` lines into ``old``."""
    if old in text:
        return old, new
    old_lines = old.splitlines(keepends=True)
    non_empty_old = [ln for ln in old_lines if ln.strip()]
    if not non_empty_old or not all(_LINE_NUM_PREFIX_RE.match(ln) for ln in non_empty_old):
        return old, new
    # Never strip if the underlying file itself actually uses 'N| ' prefixes.
    sample_file = [ln for ln in text.splitlines()[:20] if ln.strip()]
    if sample_file and all(_LINE_NUM_PREFIX_RE.match(ln) for ln in sample_file):
        return old, new

    def strip_lines(raw: str) -> str:
        out: list[str] = []
        for ln in raw.splitlines(keepends=True):
            ending = "\r\n" if ln.endswith("\r\n") else ("\n" if ln.endswith("\n") else "")
            m = _LINE_NUM_PREFIX_RE.match(ln.rstrip("\r\n"))
            out.append((m.group(1) if m else ln.rstrip("\r\n")) + ending)
        return "".join(out)

    cleaned_old = strip_lines(old)
    new_lines = new.splitlines(keepends=True)
    non_empty_new = [ln for ln in new_lines if ln.strip()]
    cleaned_new = (
        strip_lines(new)
        if non_empty_new and all(_LINE_NUM_PREFIX_RE.match(ln) for ln in non_empty_new)
        else new
    )
    return cleaned_old, cleaned_new


def _apply_one_edit(text: str, old: str, new: str, replace_all: bool, display_path: str) -> str:
    old, new = _strip_copied_line_numbers(text, old, new)
    if old == new:
        raise _Refused(f"Error: old_string and new_string are identical in {display_path}")

    # Stage 1: Exact substring match.
    positions: list[int] = []
    pos = 0
    while (found := text.find(old, pos)) != -1:
        positions.append(found)
        pos = found + len(old)
    if positions:
        if len(positions) > 1 and not replace_all:
            lines = [text.count("\n", 0, p) + 1 for p in positions]
            raise _ambiguous_error(display_path, lines)
        return text.replace(old, new) if replace_all else text.replace(old, new, 1)

    crlf_count = text.count("\r\n")
    lf_only = text.count("\n") - crlf_count
    eol = "\r\n" if crlf_count > lf_only else "\n"

    file_lines = text.splitlines(keepends=True)
    old_norm = old.replace("\r\n", "\n")
    if old_norm.endswith("\n"):
        old_norm = old_norm[:-1]
    old_lines = old_norm.split("\n")
    new_norm = new.replace("\r\n", "\n")
    if new_norm.endswith("\n") and not old.replace("\r\n", "\n").endswith("\n"):
        pass
    elif new_norm.endswith("\n"):
        new_norm = new_norm[:-1]
    new_lines = new_norm.split("\n")
    win = len(old_lines)

    if win <= len(file_lines):
        # Stage 2: Line-ending and trailing-whitespace normalized match.
        old_rstripped = [ln.rstrip(" \t") for ln in old_lines]
        file_rstripped = [ln.rstrip(" \t\r\n") for ln in file_lines]
        stage2_hits: list[int] = []
        idx = 0
        while idx <= len(file_lines) - win:
            if file_rstripped[idx : idx + win] == old_rstripped:
                stage2_hits.append(idx)
                idx += win if replace_all else 1
            else:
                idx += 1
        if stage2_hits:
            if len(stage2_hits) > 1 and not replace_all:
                raise _ambiguous_error(display_path, [i + 1 for i in stage2_hits])
            result_lines = list(file_lines)
            for start in reversed(stage2_hits):
                tail_has_eol = result_lines[start + win - 1].endswith(("\n", "\r"))
                rep_block = [
                    ln + (eol if (k < len(new_lines) - 1 or tail_has_eol) else "")
                    for k, ln in enumerate(new_lines)
                ]
                result_lines[start : start + win] = rep_block
            return "".join(result_lines)

        # Stage 3: Indentation-shifted block match (relative block structure preserved).
        if any(ln.strip() for ln in old_lines):
            old_base, old_dedented = _dedent_block(old_lines)
            stage3_hits: list[tuple[int, int]] = []
            idx = 0
            while idx <= len(file_lines) - win:
                win_base, win_dedented = _dedent_block(file_lines[idx : idx + win])
                if win_dedented == old_dedented:
                    stage3_hits.append((idx, win_base - old_base))
                    idx += win if replace_all else 1
                else:
                    idx += 1
            if stage3_hits:
                if len(stage3_hits) > 1 and not replace_all:
                    raise _ambiguous_error(display_path, [i + 1 for i, _ in stage3_hits])
                result_lines = list(file_lines)
                for start, delta in reversed(stage3_hits):
                    tail_has_eol = result_lines[start + win - 1].endswith(("\n", "\r"))
                    shifted = _reindent_lines(new_lines, delta)
                    rep_block = [
                        ln + (eol if (k < len(shifted) - 1 or tail_has_eol) else "")
                        for k, ln in enumerate(shifted)
                    ]
                    result_lines[start : start + win] = rep_block
                return "".join(result_lines)

        # Stage 4: Unique trimmed-line anchor match (requires >=2 non-empty lines).
        if sum(1 for ln in old_lines if ln.strip()) >= 2:
            old_trimmed = [ln.strip() for ln in old_lines]
            file_trimmed = [ln.strip() for ln in file_lines]
            stage4_hits = [
                i
                for i in range(len(file_lines) - win + 1)
                if file_trimmed[i : i + win] == old_trimmed
            ]
            if len(stage4_hits) > 1:
                raise _ambiguous_error(display_path, [i + 1 for i in stage4_hits])
            if len(stage4_hits) == 1:
                start = stage4_hits[0]
                first_non_empty = next((k for k, ln in enumerate(old_lines) if ln.strip()), 0)
                delta = _leading_spaces(file_lines[start + first_non_empty]) - _leading_spaces(
                    old_lines[first_non_empty]
                )
                tail_has_eol = file_lines[start + win - 1].endswith(("\n", "\r"))
                shifted = _reindent_lines(new_lines, delta)
                rep_block = [
                    ln + (eol if (k < len(shifted) - 1 or tail_has_eol) else "")
                    for k, ln in enumerate(shifted)
                ]
                result_lines = list(file_lines)
                result_lines[start : start + win] = rep_block
                return "".join(result_lines)

    hint = _closest_snippet(file_lines, old_lines)
    raise _Refused(f"Error: old_string not found in {display_path}. {hint}")


def apply_edits_to_text(text: str, specs: list[tuple[str, str, bool]], display_path: str) -> str:
    """Apply one or more ``(old_string, new_string, replace_all)`` edits to *text*."""
    current = text
    for old, new, replace_all in specs:
        current = _apply_one_edit(current, old, new, replace_all, display_path)
    return current


def _format_edit_diff(
    original: str, updated: str, display_path: str, max_lines: int = 80
) -> tuple[str, str]:
    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{display_path}",
            tofile=f"b/{display_path}",
            n=3,
        )
    )
    added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
    stat = f"+{added} -{removed}"
    shown = [ln if ln.endswith("\n") else ln + "\n" for ln in diff_lines[:max_lines]]
    if len(diff_lines) > max_lines:
        shown.append(f"… (+{len(diff_lines) - max_lines} more diff lines)\n")
    return stat, "".join(shown).rstrip("\n")


def _edit_file(args: dict[str, Any], context: ToolContext) -> str:
    path = _path_arg(args, context, "")
    specs = parse_edit_specs(args)
    _check_write_scope(path, context)
    if not path.exists():
        return ToolFailure(f"Error: file not found: {path}")
    if not path.is_file():
        return ToolFailure(f"Error: not a file: {path}")

    try:
        raw = path.read_bytes()
    except OSError as e:
        return ToolFailure(f"Error reading file: {e}")
    try:
        original = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ToolFailure(f"Error: {path} is not valid UTF-8 text")

    display = args.get("path", str(path))
    updated = apply_edits_to_text(original, specs, str(display))
    try:
        _check_write_scope(path, context)
        path.write_bytes(updated.encode("utf-8"))
    except OSError as e:
        return ToolFailure(f"Error writing file: {e}")

    stat, patch = _format_edit_diff(original, updated, str(display))
    msg = f"Successfully edited {path} ({stat})\n{patch}"
    if warning := _edit_diagnostics(path, updated, context):
        msg += f"\n{warning}"
    return msg


def _git_unignored_files(path: Path) -> list[str] | None:
    """Relative file paths under *path* according to git (respecting .gitignore), or None."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=path,
            env=env,
            capture_output=True,
            timeout=_GIT_LIST_TIMEOUT,
            check=False,
        )
        if inside.returncode != 0 or inside.stdout.strip() != b"true":
            return None
        listing = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=path,
            env=env,
            capture_output=True,
            timeout=_GIT_LIST_TIMEOUT,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return None
    if listing.returncode != 0:
        return None
    rel_files: list[str] = []
    for raw in listing.stdout.split(b"\0"):
        if not raw:
            continue
        rel = os.fsdecode(raw)
        if any(part in _SKIP_DIRS for part in Path(rel).parts):
            continue
        rel_files.append(rel)
    return rel_files


def _list_files(args: dict[str, Any], context: ToolContext) -> str:
    path = _path_arg(args, context, ".")
    recursive = bool(args.get("recursive", False))
    include_ignored = bool(args.get("include_ignored", False))

    _check_roots(path, context)  # first, so missing paths outside the roots are not revealed
    if not path.exists():
        return ToolFailure(f"Error: path not found: {path}")
    if not path.is_dir():
        return ToolFailure(f"Error: not a directory: {path}")

    entries: list[str] = []
    used = 0
    try:
        for entry in _walk_entries(path, recursive, include_ignored=include_ignored):
            entries.append(entry)
            used += len(entry) + 1
            if used > TOOL_OUTPUT_LIMIT:
                return _mark_truncated("\n".join(sorted(entries)))
        return "\n".join(sorted(entries))
    except Exception as e:
        return ToolFailure(f"Error listing files: {e}")


def _shallow_entries(path: Path, include_ignored: bool) -> Iterator[Path]:
    """Filter immediate children without enumerating every file in the repo."""
    if include_ignored:
        yield from path.iterdir()
        return
    entries = [p for p in path.iterdir() if p.name not in _SKIP_DIRS]
    ignored: set[bytes] = set()
    if entries:
        try:
            proc = subprocess.run(
                ["git", "check-ignore", "--stdin", "-z"],
                cwd=path,
                env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
                input=b"".join(os.fsencode(p.name) + b"\0" for p in entries),
                capture_output=True,
                timeout=_GIT_LIST_TIMEOUT,
            )
            if proc.returncode == 0:
                ignored.update(proc.stdout.split(b"\0"))
        except OSError, subprocess.TimeoutExpired:
            pass
    yield from (p for p in entries if os.fsencode(p.name) not in ignored)


def _walk_entries(path: Path, recursive: bool, *, include_ignored: bool = False) -> Iterator[str]:
    if not recursive:
        for entry in _shallow_entries(path, include_ignored):
            yield entry.name + ("/" if entry.is_dir() else "")
        return
    if not include_ignored and (git_files := _git_unignored_files(path)) is not None:
        seen_dirs: set[str] = set()
        for rel in git_files:
            parts = Path(rel).parts
            for depth in range(1, len(parts)):
                d_str = "/".join(parts[:depth]) + "/"
                if d_str not in seen_dirs:
                    seen_dirs.add(d_str)
                    yield d_str
            if (path / rel).exists() or (path / rel).is_symlink():
                yield rel
        return
    for root, dirs, files in os.walk(path):
        if not include_ignored:
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        root_path = Path(root)
        for d in dirs:
            yield str((root_path / d).relative_to(path)) + "/"
        for f in files:
            yield str((root_path / f).relative_to(path))


def _clamp_timeout(value: object) -> float:
    """A shell timeout within 1..600 seconds; anything not a finite number gives 30."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return _SHELL_DEFAULT_TIMEOUT
    if isinstance(value, float) and not math.isfinite(value):
        return _SHELL_DEFAULT_TIMEOUT
    return min(max(value, 1), _SHELL_MAX_TIMEOUT)


def _resolve_workdir(args: dict[str, Any], context: ToolContext) -> Path:
    raw = args.get("workdir")
    if raw is None:
        return context.cwd
    if not isinstance(raw, str) or not raw.strip():
        raise _Refused("Error: workdir must be a non-empty string")
    target = join_tool_path(raw, context.cwd)
    if not target.exists():
        raise _Refused(f"Error: workdir not found: {target}")
    if not target.is_dir():
        raise _Refused(f"Error: workdir is not a directory: {target}")
    return target.resolve()


def _shell_execute(
    args: dict[str, Any], context: ToolContext, on_output: OutputCallback | None = None
) -> str:
    command = args.get("command", "")
    if isinstance(command, str):
        command = normalize_command(command)
    timeout = _clamp_timeout(args.get("timeout"))

    if not command or not isinstance(command, str):
        return ToolFailure("Error: no command provided")
    run_cwd = _resolve_workdir(args, context)

    if args.get("background", False):
        return _start_background(command, timeout, run_cwd, context.background_owner)

    seen = _OutputSoFar(on_output, spill=True)
    try:
        stdout, stderr, returncode = _run_streaming(command, timeout, seen, run_cwd, context.stop)
    except CommandStopped:
        partial = (seen.text() or "(no output)") + seen.log_note()
        return ToolStopped(f"Error: the user stopped the command.\nOutput so far:\n{partial}")
    except subprocess.TimeoutExpired:
        return ToolFailure(f"Error: command timed out after {timeout:g} seconds" + seen.log_note())
    except Exception as e:
        return ToolFailure(f"Error executing command: {e}" + seen.log_note())
    output = f"STDOUT:\n{cap_middle_output(stdout, _STDOUT_LIMIT)}"
    if stderr:
        output += f"\nSTDERR:\n{cap_middle_output(stderr, _STDERR_LIMIT)}"
    output += seen.log_note(keep=TRUNCATION_NOTICE in output)
    output += f"\nReturn code: {returncode}"
    return output if returncode == 0 else ToolFailure(output)


class CommandStopped(Exception):
    """Raised by a stoppable command run once the user asked it to stop."""


class _OutputSoFar:
    """An output callback that keeps the interleaved output, to report a stopped command.

    Forwards each chunk to *forward*; stops keeping once past the stdout cap.
    """

    def __init__(self, forward: OutputCallback | None = None, *, spill: bool = False) -> None:
        self._spill = spill
        self._log: IO[str] | None = None
        self._log_size = 0
        self._incomplete = False
        self._forward = forward
        self._chunks: list[str] = []
        self._size = 0

    def __call__(self, text: str) -> None:
        if self._spill and not self._incomplete:
            self._log_size += len(text.encode("utf-8"))
            try:
                if self._log_size > 64 * 1024 * 1024:
                    self._incomplete = True
                elif self._log is not None:
                    self._log.write(text)
                elif self._log_size > _STDERR_LIMIT:
                    self._log = tempfile.NamedTemporaryFile(
                        mode="w", encoding="utf-8", prefix="drove-", suffix=".log", delete=False
                    )
                    self._log.writelines(self._chunks)
                    self._log.write(text)
            except OSError:
                self._incomplete = True
        if self._size <= _STDOUT_LIMIT:
            self._chunks.append(text)
            self._size += len(text)
        if self._forward is not None:
            self._forward(text)

    def log_note(self, *, keep: bool = True) -> str:
        if self._log is None:
            return "\n[Log unavailable]" if self._incomplete else ""
        try:
            self._log.close()
            if not keep:
                Path(self._log.name).unlink(missing_ok=True)
                return ""
        except OSError:
            self._incomplete = True
        label = "Partial" if self._incomplete else "Full"
        return f"\n[{label} log: {self._log.name}]"

    def text(self) -> str:
        return cap_prefix("".join(self._chunks), _STDOUT_LIMIT)


#: What one user command keeps of its output, leaving room for its framing in the cap.
USER_COMMAND_OUTPUT_LIMIT = _STDOUT_LIMIT + _STDERR_LIMIT
#: A user command ends after this long, like the longest shell_execute call.
USER_COMMAND_TIMEOUT = _SHELL_MAX_TIMEOUT


@dataclass(frozen=True)
class UserCommandResult:
    """A command the user ran from the chat (``!cmd``), with its interleaved output.

    *returncode* is None when the command did not exit on its own; *status* then says why.
    """

    command: str
    output: str
    returncode: int | None
    status: str  # "exited", "stopped", "timed out" or "failed"
    timeout: float = USER_COMMAND_TIMEOUT

    @property
    def ok(self) -> bool:
        return self.status == "exited" and self.returncode == 0

    def outcome(self) -> str:
        """A short end state: "exit 0", "stopped", "timed out after 600s" or "failed"."""
        if self.status == "exited":
            return f"exit {self.returncode}"
        if self.status == "timed out":
            return f"timed out after {self.timeout:g}s"
        return self.status

    def as_context(self) -> str:
        """The command and its output as text for the model, capped to the tool output limit."""
        output = self.output or "(no output)"
        if not output.endswith("\n"):
            output += "\n"
        return cap_output(
            f"I ran this command in my shell ({self.outcome()}):\n$ {self.command}\n{output}"
        )


def run_user_command(
    command: str,
    cwd: Path,
    *,
    on_output: OutputCallback | None = None,
    stop: threading.Event | None = None,
    timeout: float = USER_COMMAND_TIMEOUT,
) -> UserCommandResult:
    """Run a command the user typed in the chat with ``/bin/sh -c`` in *cwd*.

    No approval: the user typed it. It shares the shell tool's runner (own process group,
    killed on exit, stop or timeout; closed stdin) and keeps stdout and stderr interleaved
    as they arrived, capped, including what came before a stop or timeout.
    """
    chunks: list[str] = []
    kept = 0

    def collect(text: str) -> None:
        nonlocal kept
        if kept <= USER_COMMAND_OUTPUT_LIMIT:  # one byte past the cap marks truncation
            chunks.append(text)
            kept += len(text.encode("utf-8", errors="surrogatepass"))
        if on_output is not None:
            on_output(text)

    def result(returncode: int | None, status: str, note: str = "") -> UserCommandResult:
        output = cap_prefix("".join(chunks), USER_COMMAND_OUTPUT_LIMIT) + note
        return UserCommandResult(command, output, returncode, status, timeout)

    try:
        _, _, returncode = _run_streaming(command, timeout, collect, cwd, stop)
    except CommandStopped:
        return result(None, "stopped")
    except subprocess.TimeoutExpired:
        return result(None, "timed out")
    except Exception as error:
        return result(None, "failed", f"Error running command: {error}\n")
    return result(returncode, "exited")


def _start_background(command: str, timeout: float, cwd: Path, owner: str | None) -> str:
    with _background_lock:
        _prune_background()
        running = sum(1 for task in _background_tasks.values() if task["status"] == "running")
        if running >= _MAX_BACKGROUND_RUNNING:
            return ToolFailure(
                f"Error: {running} background tasks are already running;"
                " wait for one to finish (check_background_task) before starting another"
            )
        task_id = uuid.uuid4().hex[:8]
        _background_tasks[task_id] = {
            "owner": owner,
            "command": command,
            "status": "running",
            "output": "",
            "error": "",
            "stop": threading.Event(),
        }
        stop = _background_tasks[task_id]["stop"]
    threading.Thread(
        target=_run_background, args=(task_id, command, timeout, cwd, stop), daemon=True
    ).start()
    return f"Started background task with ID: {task_id}"


def background_tasks_running() -> bool:
    """Whether any background command is still running."""
    with _background_lock:
        return any(task["status"] == "running" for task in _background_tasks.values())


def stop_background_tasks(owner: str | None = None) -> int:
    """Stop background commands for one session or all sessions and return the count.

    Each one ends with status "stopped" and keeps the output it printed so far.
    """
    with _background_lock:
        running = [
            t
            for t in _background_tasks.values()
            if t["status"] == "running" and (owner is None or t.get("owner") == owner)
        ]
        for task in running:
            task["stop"].set()
    return len(running)


def _run_background(
    task_id: str, command: str, timeout: float, cwd: Path, stop: threading.Event
) -> None:
    update: dict[str, Any]
    seen = _OutputSoFar(spill=True)
    try:
        stdout, stderr, returncode = _run_streaming(command, timeout, seen, cwd, stop)
        update = {
            "status": "finished",
            "output": cap_middle_output(stdout, _STDOUT_LIMIT),
            "error": cap_middle_output(stderr, _STDERR_LIMIT),
            "returncode": returncode,
        }
    except CommandStopped:
        update = {
            "status": "stopped",
            "output": seen.text(),
            "error": "Error: the user stopped the command",
        }
    except subprocess.TimeoutExpired:
        update = {
            "status": "timed out",
            "error": f"Error: command timed out after {timeout:g} seconds",
        }
    except Exception as e:
        update = {"status": "failed", "error": str(e)}
    truncated = any(TRUNCATION_NOTICE in update.get(k, "") for k in ("output", "error"))
    note = seen.log_note(keep=truncated or update["status"] != "finished")
    if note:
        update["output"] = update.get("output", "") + note
    update["finished_at"] = time.monotonic()
    with _background_lock:
        if task_id in _background_tasks:
            _background_tasks[task_id].update(update)


def _prune_background() -> None:
    """Forget finished tasks past their retention, and all but the newest few.

    The caller holds _background_lock; running tasks are never dropped.
    """
    now = time.monotonic()
    finished = sorted(
        (
            (task["finished_at"], task_id)
            for task_id, task in _background_tasks.items()
            if "finished_at" in task
        ),
        reverse=True,
    )
    for index, (finished_at, task_id) in enumerate(finished):
        expired = now - finished_at > _BACKGROUND_RETENTION_SECONDS
        if expired or index >= _MAX_BACKGROUND_FINISHED:
            del _background_tasks[task_id]


def _run_streaming(
    command: str,
    timeout: float,
    on_output: OutputCallback | None,
    cwd: Path,
    stop: threading.Event | None = None,
) -> tuple[str, str, int]:
    """Run *command*, draining stdout and stderr together until it exits or *timeout* passes.

    Reads raw chunks rather than lines, so output without a newline still streams. The
    command runs in its own process group, which is killed when it ends or times out, so
    no descendant outlives it. Only the first part of each stream is kept.

    Programs block-buffer output to a pipe, which would hold it back until they exit, so
    the command runs line-buffered: Python through PYTHONUNBUFFERED, and C stdio programs
    through coreutils stdbuf where it exists. Unlike a terminal, this keeps colour codes,
    pagers and progress redraws out of the result. Stdin is closed, so a command that
    waits for input ends instead of reading the chat's terminal.

    Setting *stop* kills the command and raises :class:`CommandStopped`.
    """
    deadline = time.monotonic() + timeout
    stdbuf = shutil.which("stdbuf")
    proc = subprocess.Popen(
        [stdbuf, "-oL", "-eL", "/bin/sh", "-c", command] if stdbuf else command,
        shell=stdbuf is None,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    assert proc.stdout is not None and proc.stderr is not None
    streams: dict[IO[bytes], _BoundedHeadTail] = {
        proc.stdout: _BoundedHeadTail(),
        proc.stderr: _BoundedHeadTail(),
    }
    decoders = {
        stream: io.IncrementalNewlineDecoder(
            codecs.getincrementaldecoder("utf-8")(errors="replace"), translate=True
        )
        for stream in streams
    }
    try:
        with selectors.DefaultSelector() as selector:
            for stream in streams:
                selector.register(stream, selectors.EVENT_READ, stream)
            while selector.get_map():
                remaining = _time_left(command, timeout, deadline, stop)
                for key, _ in selector.select(remaining):
                    source: IO[bytes] = key.data
                    chunk = os.read(key.fd, _READ_CHUNK)
                    if not chunk:
                        selector.unregister(source)
                    text = decoders[source].decode(chunk, final=not chunk)
                    if text:
                        # Keep draining past the limit so the command never blocks on a pipe.
                        streams[source].append(text)
                        if on_output is not None:
                            on_output(text)
        while (returncode := proc.poll()) is None:
            # The command let go of its pipes but has not exited yet.
            wait = _time_left(command, timeout, deadline, stop)  # raises at the deadline
            try:
                proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        _kill_group(proc)
        proc.wait()
        raise
    finally:
        _kill_group(proc)  # descendants that let go of the pipes but are still running
        proc.stdout.close()
        proc.stderr.close()
    return streams[proc.stdout].text(), streams[proc.stderr].text(), returncode


class _BoundedHeadTail:
    """Keep the first and most recent *window* bytes of a stream with bounded memory."""

    def __init__(self, window: int = TOOL_OUTPUT_LIMIT) -> None:
        self._window = window
        self._head: list[str] = []
        self._head_bytes = 0
        self._tail: deque[tuple[str, int]] = deque()
        self._tail_bytes = 0

    def append(self, text: str) -> None:
        size = len(text.encode("utf-8", errors="surrogatepass"))
        if self._head_bytes < self._window:
            self._head.append(text)
            self._head_bytes += size
            return
        self._tail.append((text, size))
        self._tail_bytes += size
        while len(self._tail) > 1 and self._tail_bytes - self._tail[0][1] >= self._window:
            _, dropped = self._tail.popleft()
            self._tail_bytes -= dropped

    def text(self) -> str:
        head = "".join(self._head)
        if not self._tail:
            return head
        return head + "".join(chunk for chunk, _ in self._tail)


def _time_left(
    command: str, timeout: float, deadline: float, stop: threading.Event | None
) -> float:
    """Seconds to block before checking again; raises once stopped or past the deadline."""
    if stop is not None and stop.is_set():
        raise CommandStopped(command)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired(command, timeout)
    return min(remaining, _STOP_POLL_SECONDS) if stop is not None else remaining


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError, PermissionError:
        pass


def _resolve(host: str, port: int) -> list[str]:
    """Every address *host* resolves to, in resolver order (replaced by tests)."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(str(info[4][0]) for info in infos))


def _fetch_url(args: dict[str, Any], context: ToolContext) -> str:
    url = args.get("url", "")
    if not url or not isinstance(url, str):
        return ToolFailure("Error: no URL provided")
    try:
        current = httpx.URL(url)
    except httpx.InvalidURL as e:
        return ToolFailure(f"Error: invalid URL: {e}")

    approved = None if context.approved_origins is None else set(context.approved_origins)
    internal = set(context.internal_origins)
    try:
        # trust_env=False: an environment proxy would connect on our behalf, unchecked.
        with httpx.Client(
            timeout=_FETCH_TIMEOUT, trust_env=False, transport=_fetch_transport
        ) as client:
            for _ in range(_FETCH_MAX_REDIRECTS + 1):
                host, address = _vet_hop(current, approved, internal, context)
                response = client.send(_pinned_request(client, current, host, address), stream=True)
                try:
                    if response.is_redirect:
                        current = current.join(response.headers["location"])
                        continue
                    if response.is_error:
                        return ToolFailure(
                            f"Error fetching URL: HTTP {response.status_code} from {current}"
                        )
                    return _read_body(response)
                finally:
                    response.close()
    except _Refused:
        raise
    except Exception as e:
        return ToolFailure(f"Error fetching URL: {e}")
    return ToolFailure(f"Error fetching URL: too many redirects (more than {_FETCH_MAX_REDIRECTS})")


def _vet_hop(
    url: httpx.URL, approved: set[str] | None, internal: set[str], context: ToolContext
) -> tuple[str, str]:
    """Check one hop and return its host and the vetted address to connect to.

    Every DNS answer must be public unless the user allowed internal access to that
    origin, and an origin not yet approved (a redirect to another host, scheme or port)
    must be approved now.
    """
    if url.scheme not in {"http", "https"}:
        raise _Refused(f"Error: fetch_url supports http and https URLs only, not {str(url)!r}")
    if url.userinfo:
        raise _Refused("Error: fetch_url does not accept credentials in the URL")
    parsed = canonical_origin(str(url))
    if parsed is None:
        raise _Refused(f"Error: invalid URL: {url}")
    origin, host = parsed
    try:
        addresses = [host] if _is_ip(host) else _resolve(host, url_port(url))
    except OSError as e:
        raise _Refused(f"Error fetching URL: cannot resolve {host}: {e}") from e
    if not addresses:
        raise _Refused(f"Error fetching URL: cannot resolve {host}")

    blocked = [address for address in addresses if is_blocked_address(address)]
    needs_origin = approved is not None and origin not in approved
    needs_internal = bool(blocked) and origin not in internal
    if needs_origin or needs_internal:
        if context.approve_origin is None or not context.approve_origin(origin, bool(blocked)):
            if blocked:
                raise _Refused(
                    f"Error: {host} resolves to an internal address ({blocked[0]});"
                    " fetch_url refuses private, loopback and link-local addresses"
                    " unless the user approves that origin"
                )
            raise _Refused(f"Error: fetching from {origin} (a redirect target) was not approved")
        if approved is not None:
            approved.add(origin)
        if blocked:
            internal.add(origin)
    return host, addresses[0]


def _is_ip(host: str) -> bool:
    try:
        is_blocked_address(host)
    except ValueError:
        return False
    return True


def _pinned_request(client: httpx.Client, url: httpx.URL, host: str, address: str) -> httpx.Request:
    """A request to *address* that still presents *host*: in Host, SNI and certificate checks.

    Connecting to the vetted address (rather than resolving again) closes the DNS
    rebinding gap between the check and the connection.
    """
    return client.build_request(
        "GET",
        url.copy_with(host=address),
        headers={"Host": url.netloc.decode("ascii")},
        extensions={"sni_hostname": host},
    )


def _read_body(response: httpx.Response) -> str:
    data = bytearray()
    truncated = False
    for chunk in response.iter_bytes():
        data += chunk
        if len(data) > TOOL_OUTPUT_LIMIT:
            truncated = True
            break
    try:
        text = data.decode(response.charset_encoding or "utf-8", errors="replace")
    except LookupError:
        text = data.decode("utf-8", errors="replace")
    return _mark_truncated(text) if truncated else text


def _iter_search_candidates(
    path: Path, *, recursive: bool, include_ignored: bool
) -> Iterator[Path]:
    if not recursive:
        yield from sorted(_shallow_entries(path, include_ignored), key=lambda p: p.name)
        return
    if not include_ignored and (git_files := _git_unignored_files(path)) is not None:
        for rel in sorted(git_files):
            yield path / rel
        return
    found: list[Path] = []
    for root, dirs, files in os.walk(path):
        if not include_ignored:
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        else:
            dirs.sort()
        root_path = Path(root)
        for name in sorted(files):
            found.append(root_path / name)
    yield from found


def _compile_content_matcher(
    query: str, *, regex_mode: bool | None, case_sensitive: bool
) -> re.Pattern[str]:
    flags = 0 if case_sensitive else re.IGNORECASE
    if regex_mode is False:
        return re.compile(re.escape(query), flags)
    try:
        return re.compile(query, flags)
    except re.error as exc:
        if regex_mode is True:
            raise _Refused(f"Error: invalid regular expression {query!r}: {exc}") from exc
        return re.compile(re.escape(query), flags)


def _clip_search_line(line: str) -> str:
    return line[:_SEARCH_LINE_MAX_CHARS] + "…" if len(line) > _SEARCH_LINE_MAX_CHARS else line


def _format_file_matches(
    rel: str, content: str, pattern: re.Pattern[str], context_lines: int
) -> list[str]:
    lines = content.splitlines()
    hit_indices = [idx for idx, line in enumerate(lines) if pattern.search(line)]
    if not hit_indices:
        return []
    extra = max(0, len(hit_indices) - _SEARCH_MAX_MATCHES_PER_FILE)
    kept = hit_indices[:_SEARCH_MAX_MATCHES_PER_FILE]
    if context_lines <= 0:
        out = [f"{rel}:{idx + 1}: {_clip_search_line(lines[idx])}" for idx in kept]
    else:
        hit_set = set(kept)
        shown_indices: set[int] = set()
        for idx in kept:
            for k in range(max(0, idx - context_lines), min(len(lines), idx + context_lines + 1)):
                shown_indices.add(k)
        out = []
        prev = -2
        for idx in sorted(shown_indices):
            if prev >= 0 and idx > prev + 1:
                out.append("--")
            sep = ":" if idx in hit_set else "-"
            out.append(f"{rel}{sep}{idx + 1}{sep} {_clip_search_line(lines[idx])}")
            prev = idx
    if extra:
        out.append(f"{rel}: … (+{extra} more matches in file)")
    return out


def _rg_matches(files: list[Path], pattern: re.Pattern[str]) -> set[Path] | None:
    """Prefilter approved files in batches. Python formats and verifies the hits."""
    if len(files) < 16 or not shutil.which("rg") or pattern.flags & re.IGNORECASE:
        return None
    # Fall back for Python-specific constructs or non-line-local expressions.
    if any(token in pattern.pattern for token in ("(?", "\\", "\n", "\r", "^", "$")):
        return None
    try:
        proc = subprocess.run(
            [
                "rg",
                "--no-config",
                "--files-with-matches",
                "--null",
                "--text",
                "--max-filesize",
                str(_SEARCH_MAX_FILE_BYTES),
                "-e",
                pattern.pattern,
                "--",
                *(str(p) for p in files),
            ],
            capture_output=True,
            timeout=_GIT_LIST_TIMEOUT,
        )
    except OSError, ValueError, subprocess.TimeoutExpired:
        return None
    if proc.returncode not in (0, 1):
        return None
    return {Path(os.fsdecode(raw)) for raw in proc.stdout.split(b"\0") if raw}


def _search_files(args: dict[str, Any], context: ToolContext) -> str:
    path = _path_arg(args, context, ".")
    name_pattern = args.get("name_pattern")
    content_query = args.get("content_query")
    recursive = bool(args.get("recursive", True))
    include_ignored = bool(args.get("include_ignored", False))
    case_sensitive = args.get("case_sensitive", True)
    regex_mode = args.get("regex")
    context_lines = min(_count_arg(args, "context_lines", 0), 5)

    for key, value in (("name_pattern", name_pattern), ("content_query", content_query)):
        if value is not None and not isinstance(value, str):
            return ToolFailure(f"Error: {key} must be a string")
    if not isinstance(case_sensitive, bool):
        return ToolFailure("Error: case_sensitive must be a boolean")
    if regex_mode is not None and not isinstance(regex_mode, bool):
        return ToolFailure("Error: regex must be a boolean")

    _check_roots(path, context)  # first, so missing paths outside the roots are not revealed
    if not path.exists():
        return ToolFailure(f"Error: path not found: {path}")

    matcher = (
        _compile_content_matcher(
            content_query, regex_mode=regex_mode, case_sensitive=case_sensitive
        )
        if content_query
        else None
    )

    results: list[str] = []
    used = skipped = outside = 0
    truncated = False
    try:
        candidates = _iter_search_candidates(
            path, recursive=recursive, include_ignored=include_ignored
        )

        def approved() -> Iterator[Path]:
            nonlocal outside
            for candidate in candidates:
                if name_pattern and not fnmatch.fnmatch(candidate.name, name_pattern):
                    continue
                if (
                    matcher
                    and context.read_roots is not None
                    and not _within_roots(candidate, context.read_roots)
                ):
                    outside += 1
                    continue
                if candidate.is_file():
                    yield candidate

        def matching() -> Iterator[Path]:
            if matcher is None:
                yield from approved()
                return
            for batch in batched(approved(), 128):
                hits = _rg_matches(list(batch), matcher)
                yield from (p for p in batch if hits is None or p in hits)

        for p in matching():
            rel = str(p.relative_to(path))
            if matcher is not None:
                content = _searchable_text(p)
                if content is None:
                    skipped += 1
                    continue
                entries = _format_file_matches(rel, content, matcher, context_lines)
                if not entries:
                    continue
            else:
                entries = [rel]
            for entry in entries:
                results.append(entry)
                used += len(entry.encode("utf-8", errors="surrogatepass")) + 1
                if used > TOOL_OUTPUT_LIMIT:
                    truncated = True
                    break
            if truncated:
                break
    except Exception as e:
        return ToolFailure(f"Error searching files: {e}")

    text = "\n".join(results) if results else "No matches found."
    if skipped:
        text += f"\n[skipped {skipped} binary, oversized or undecodable files]"
    if outside:
        text += (
            f"\n[skipped {outside} files outside the approved directories;"
            " search them directly to ask the user]"
        )
    return _mark_truncated(text) if truncated else text


def _searchable_text(path: Path) -> str | None:
    """The text of a small UTF-8 file, or None for a large, binary or undecodable one."""
    try:
        if path.stat().st_size > _SEARCH_MAX_FILE_BYTES:
            return None
        with path.open("rb") as f:
            data = f.read(_SEARCH_MAX_FILE_BYTES + 1)  # the file may have grown since
    except OSError:
        return None
    if len(data) > _SEARCH_MAX_FILE_BYTES or b"\0" in data[:_SEARCH_BINARY_SAMPLE]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _check_background_task(args: dict[str, Any], owner: str | None) -> str:
    task_id = args.get("task_id", "")
    with _background_lock:
        _prune_background()
        task = dict(_background_tasks[task_id]) if task_id in _background_tasks else None
    if task is None or task.get("owner") != owner:
        return ToolFailure(f"Error: task ID '{task_id}' not found")

    status = task["status"]
    res = f"Task {task_id} status: {status}\nCommand: {task['command']}\n"
    if status != "running":
        res += f"Output:\n{task['output']}\n"
        if task["error"]:
            res += f"Error:\n{task['error']}\n"
        if "returncode" in task:
            res += f"Return code: {task['returncode']}\n"
    return res


def _todo_write(args: dict[str, Any], context: ToolContext) -> str:
    raw_todos = args.get("todos")
    if not isinstance(raw_todos, list):
        return ToolFailure("Error: todos must be a list of {content, status} objects")
    validated: list[dict[str, str]] = []
    for index, item in enumerate(raw_todos, start=1):
        if not isinstance(item, dict):
            return ToolFailure(f"Error: todo item {index} must be an object")
        content = item.get("content")
        status = item.get("status")
        if not isinstance(content, str) or not content.strip():
            return ToolFailure(f"Error: todo item {index} needs a non-empty content string")
        if not isinstance(status, str) or status not in _TODO_STATUS_GLYPHS:
            return ToolFailure(
                f"Error: todo item {index} status must be pending, in_progress, or completed"
            )
        validated.append({"content": content.strip(), "status": status})

    owner = context.background_owner or str(context.cwd)
    with _todos_lock:
        if owner not in _todos_by_owner and len(_todos_by_owner) >= _MAX_TODO_OWNERS:
            _todos_by_owner.pop(next(iter(_todos_by_owner)))
        _todos_by_owner[owner] = validated

    if not validated:
        return "Todo list cleared (0 items)."
    done = sum(1 for item in validated if item["status"] == "completed")
    lines = [f"Todo list updated ({done}/{len(validated)} completed):"]
    for index, item in enumerate(validated, start=1):
        glyph = _TODO_STATUS_GLYPHS[item["status"]]
        lines.append(f"- {glyph} {index}. {item['content']}")
    return "\n".join(lines)


def validate_explore_args(arguments: str, context: ToolContext) -> tuple[str, Path] | ToolFailure:
    """Validate ``explore_codebase`` arguments and enforce ``context.read_roots``."""
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError:
        return ToolFailure(f"Error: invalid JSON arguments: {arguments}")
    if not isinstance(args, dict):
        return ToolFailure(f"Error: arguments must be a JSON object: {arguments}")
    question = args.get("question")
    if not isinstance(question, str) or not question.strip():
        return ToolFailure("Error: question must be a non-empty string")
    try:
        target = _path_arg(args, context, ".")
        _check_roots(target, context)
    except _Refused as refusal:
        return ToolFailure(str(refusal))
    if not target.exists():
        return ToolFailure(f"Error: path not found: {target}")
    return question.strip(), target
