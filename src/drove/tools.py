"""Tool definitions and execution for TUI function calling."""

from __future__ import annotations

import ast
import codecs
import fnmatch
import html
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
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser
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
    split_leading_cd,
    url_port,
)
from drove.tools_edit import (
    _format_edit_diff as _format_edit_diff,
)
from drove.tools_edit import (
    _Refused as _Refused,
)
from drove.tools_edit import (
    apply_edits_to_text as apply_edits_to_text,
)
from drove.tools_edit import (
    parse_edit_specs as parse_edit_specs,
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
                        "description": "Max lines to read (default: 400).",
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
                        "description": (
                            "Run command in background (returns task ID; default timeout 600s,"
                            " max 3600s)."
                        ),
                    },
                    "timeout": {
                        "type": "integer",
                        "description": (
                            "Execution timeout in seconds (foreground: 1-600, default 30;"
                            " background: 1-3600, default 600)."
                        ),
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
            "description": (
                "Fetch the content of an http(s) URL (HTTP GET, follows redirects)."
                " HTML pages are converted to readable text with links by default; pass"
                " raw=true to keep raw HTML."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to fetch.",
                    },
                    "raw": {
                        "type": "boolean",
                        "description": "Return raw HTML without stripping markup (default: false).",
                    },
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
            "description": (
                "Check the status and output of a background task. Pass wait_seconds (up to 120)"
                " to wait for completion without calling sleep; while running, returns the recent"
                " output tail. Pass stop=true to terminate a running task."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "string",
                        "description": "The ID of the task to check.",
                    },
                    "wait_seconds": {
                        "type": "integer",
                        "description": (
                            "Seconds to wait for the task to finish (0-120, default: 0)."
                            " Returns early as soon as the task exits."
                        ),
                    },
                    "stop": {
                        "type": "boolean",
                        "description": "Terminate the background task if it is still running.",
                    },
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
                " paths and line numbers. Use only for broad questions across large repos;"
                " for small repos or known files, call read_file/search_files directly."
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
_READ_DEFAULT_LINES = 400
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
_SHELL_DEFAULT_TIMEOUT = 30
_SHELL_MAX_TIMEOUT = 600
_BACKGROUND_DEFAULT_TIMEOUT = 600
_BACKGROUND_MAX_TIMEOUT = 3600
_BACKGROUND_MAX_WAIT_SECONDS = 120
_BACKGROUND_LIVE_TAIL_BYTES = 2 * 1024
# How often a stoppable command checks whether it was asked to stop.
_STOP_POLL_SECONDS = 0.05
# What a shell result keeps of each stream; both shares and the frame fit the output cap.
_STDOUT_LIMIT = 13 * 1024
_STDERR_LIMIT = 6 * 1024
_MAX_BACKGROUND_RUNNING = 4
_MAX_BACKGROUND_FINISHED = 64
_BACKGROUND_RETENTION_SECONDS = 3600.0
_BACKGROUND_ID_CHARS = 8
_BACKGROUND_STARTED = "Started background task with ID: "
_FETCH_MAX_REDIRECTS = 5
_FETCH_TIMEOUT = 30.0
_FETCH_HTML_MAX_BYTES = 512 * 1024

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


# Background tasks by ID, guarded by _background_lock
_background_tasks: dict[str, dict[str, Any]] = {}
_background_lock = threading.Lock()
_TODO_STATUS_GLYPHS = {"completed": "[x]", "in_progress": "[~]", "pending": "[ ]"}


class ToolLoopGuard:
    """Per-turn repetition circuit breaker for open-weight tool loops."""

    MAX_IDENTICAL_FAILURES = 2
    MAX_CONSECUTIVE_IDENTICAL = 3
    MAX_REPEAT_READS = 3
    MAX_CYCLE_IDENTICAL = 4
    #: Tools whose consecutive byte-identical repeats are a loop worth breaking, even
    #: when every call succeeds: reads, repeated shell probes and repeated searches.
    CONSECUTIVE_LOOP_TOOLS = READ_TOOLS | {"shell_execute"}
    _READONLY_SHELL_RE = re.compile(
        r"^(?:ls|cat|head|tail|grep|egrep|fgrep|rg|find|wc|pwd|id|uname|which|stat|file"
        r"|df|free|lsblk|ps|pgrep|swapon\s+--show|findmnt|env|printenv"
        r"|sed\s+-n|git\s+(?:status|diff|log|show|rev-parse|ls-files))\b"
        r"|^git\s+branch(?:\s+(?:-a|--all|-l|--list|-r|--remotes|-v|-vv|--show-current))*$"
    )
    _SHELL_CHAIN_RE = re.compile(r"(?:&&|\|\||[;\n`]|[$]\()")
    _HARMLESS_STDERR_RE = re.compile(r"\b2>(?:&1|/dev/null)\b")
    _SHELL_MUTATE_RE = re.compile(
        r"(?:>>?|\btee\b|\bsed\s+-i|\brm\b|\bmv\b|\bcp\b|\bchmod\b|\bmkdir\b|\btouch\b"
        r"|(?:\s|^)-(?:delete|exec|execdir|ok|okdir)\b)"
    )

    def __init__(self, *, cwd: Path | None = None) -> None:
        self._cwd = cwd
        self._failures: dict[tuple[str, str], int] = {}
        self._read_counts: dict[tuple[str, str], int] = {}
        self._cycle_counts: dict[tuple[str, str], tuple[str, int]] = {}
        self._terminal_bg_tasks: dict[str, str] = {}
        self._last_sig: tuple[str, str] | None = None
        self._last_output: str | None = None
        self._streak = 0

    def _normalize(self, arguments: str, *, name: str = "") -> str:
        try:
            parsed = json.loads(arguments)
        except ValueError:
            return arguments.strip()
        if isinstance(parsed, dict) and name in READ_TOOLS and isinstance(parsed.get("path"), str):
            raw_path = parsed["path"]
            if raw_path:
                if self._cwd is not None:
                    try:
                        canon = str(join_tool_path(raw_path, self._cwd).resolve())
                    except OSError, RuntimeError:
                        canon = os.path.normpath(os.path.expanduser(raw_path))
                else:
                    canon = os.path.normpath(os.path.expanduser(raw_path))
                parsed = {**parsed, "path": canon}
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"))

    @classmethod
    def signature(cls, name: str, arguments: str) -> tuple[str, str]:
        """What makes two calls identical: the tool and its arguments, however spelled."""
        try:
            parsed = json.loads(arguments)
            normalized = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
        except ValueError:
            normalized = arguments.strip()
        return name, normalized

    def _sig(self, name: str, arguments: str) -> tuple[str, str]:
        return name, self._normalize(arguments, name=name)

    @classmethod
    def is_readonly_shell(cls, arguments: str) -> bool:
        """Whether a foreground shell_execute call is clearly a read-only probe."""
        try:
            parsed = json.loads(arguments)
        except ValueError:
            return False
        if not isinstance(parsed, dict) or parsed.get("background"):
            return False
        command = parsed.get("command")
        if not isinstance(command, str):
            return False
        stripped = normalize_command(command)
        if not stripped or cls._SHELL_CHAIN_RE.search(stripped):
            return False
        sanitized = cls._HARMLESS_STDERR_RE.sub("", stripped)
        if cls._SHELL_MUTATE_RE.search(sanitized):
            return False
        segments = [seg.strip() for seg in sanitized.split("|")]
        return all(seg and cls._READONLY_SHELL_RE.match(seg) is not None for seg in segments)

    def check(
        self, name: str, arguments: str, *, compare_content: bool = False
    ) -> ToolFailure | None:
        sig = self._sig(name, arguments)
        if name == "check_background_task":
            task_id = self._background_task_id(arguments)
            if task_id and (terminal := self._terminal_bg_tasks.get(task_id)) is not None:
                return ToolFailure(
                    f"Error: Loop detected — background task '{task_id}' already ended"
                    f" ({terminal}) and its final output is already in context."
                    " Stop polling this task ID; inspect the earlier result or start a new command."
                )
        fails = self._failures.get(sig, 0)
        if fails >= self.MAX_IDENTICAL_FAILURES:
            return ToolFailure(
                f"Error: Loop detected — {name} already failed {fails} times with these exact"
                " arguments. Stop repeating this call: inspect the error or surrounding file lines"
                " and try a different approach."
            )
        if compare_content and name == "read_file":
            return None  # Compare fresh results in model order after authorization.
        if (
            name in self.CONSECUTIVE_LOOP_TOOLS
            and self._last_sig == sig
            and self._streak >= self.MAX_CONSECUTIVE_IDENTICAL
        ):
            return ToolFailure(
                f"Error: Loop detected — {name} was called {self._streak} times in a row with"
                " identical arguments and the same result. Use the result already in context or"
                " change your approach."
            )
        if name in self.CONSECUTIVE_LOOP_TOOLS:
            cycle = self._cycle_counts.get(sig)
            if cycle is not None and cycle[1] >= self.MAX_CYCLE_IDENTICAL:
                return ToolFailure(
                    f"Error: Loop detected — {name} already returned the exact same output"
                    f" {cycle[1]} times this turn with no intervening file edits."
                    " Use the existing output or try a different approach."
                )
        if name in READ_TOOLS:
            reads = self._read_counts.get(sig, 0)
            if reads >= self.MAX_REPEAT_READS:
                return ToolFailure(
                    f"Error: Loop detected — {name} already succeeded {reads} times this turn"
                    " with identical arguments and no intervening changes. The result is already"
                    " in context; advance to the next step."
                )
        return None

    @staticmethod
    def _background_task_id(arguments: str) -> str | None:
        try:
            parsed = json.loads(arguments)
        except ValueError:
            return None
        if isinstance(parsed, dict):
            task_id = parsed.get("task_id")
            if isinstance(task_id, str):
                return task_id
        return None

    @staticmethod
    def _is_transient_capacity_error(name: str, result: str) -> bool:
        return name == "shell_execute" and "background tasks are already running" in result

    def record(self, name: str, arguments: str, *, failed: bool, result: str = "") -> None:
        sig = self._sig(name, arguments)
        if name == "check_background_task" and not failed:
            task_id = self._background_task_id(arguments)
            if task_id:
                for terminal in ("finished", "timed out", "stopped", "failed"):
                    if f"status: {terminal}" in result:
                        self._terminal_bg_tasks[task_id] = terminal
                        break
        # A shell command repeated with identical arguments is only a stuck loop when it
        # also returns identical output. A deliberate poll (a health-check curl, `ps`,
        # `git status` during a build) reuses the same command to watch changing output,
        # so fresh output resets the consecutive-repeat streak and never trips the breaker.
        output_changed = name == "shell_execute" and result != self._last_output
        if self._last_sig == sig and not output_changed:
            self._streak += 1
        else:
            self._streak = 1
        self._last_sig = sig
        self._last_output = result
        if failed:
            if not self._is_transient_capacity_error(name, result):
                self._failures[sig] = self._failures.get(sig, 0) + 1
        else:
            self._failures.pop(sig, None)
            if name in self.CONSECUTIVE_LOOP_TOOLS and result:
                prev = self._cycle_counts.get(sig)
                if prev is not None and prev[0] == result:
                    self._cycle_counts[sig] = (result, prev[1] + 1)
                else:
                    self._cycle_counts[sig] = (result, 1)
            if name in READ_TOOLS:
                self._read_counts[sig] = self._read_counts.get(sig, 0) + 1
            elif name in {"write_file", "edit_file"}:
                self._failures.clear()
                self._read_counts.clear()
                self._cycle_counts.clear()
            elif name == "shell_execute" and not self.is_readonly_shell(arguments):
                self._failures.clear()
                self._read_counts.clear()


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
    path = _path_arg(args, context, "")
    if name == "read_file":
        _check_roots(path, context)
    else:
        _check_write_scope(path, context)
    try:
        cache_key = path.resolve()
    except OSError, RuntimeError:
        cache_key = path.absolute()
    before = _version(path)
    if before is None and name == "read_file":
        context.file_versions.pop(cache_key, None)
    if (
        name != "read_file"
        and (name == "edit_file" or before is not None)
        and context.file_versions.get(cache_key, before) != before
    ):
        return ToolFailure(
            f"Error: {path} changed since the last read or edit. "
            "Use read_file again before editing."
        )
    operation = {"read_file": _read_file, "edit_file": _edit_file, "write_file": _write_file}[name]
    result = operation(args, context)
    if not isinstance(result, ToolFailure):
        version = before if name == "read_file" else _version(path)
        if version is not None:
            context.file_versions[cache_key] = version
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
            return _check_background_task(args, context.background_owner, stop=context.stop)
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
    if "\x00" in value:
        raise _Refused("Error: path must not contain NUL bytes")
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


def read_range(args: dict[str, Any]) -> tuple[int, int, bool]:
    """Normalize equivalent offset/limit and inclusive line requests."""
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

    return offset, limit, numbered


def _read_file(args: dict[str, Any], context: ToolContext) -> str:
    path = _path_arg(args, context, "")
    offset, limit, numbered = read_range(args)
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
            f"continue with start_line={skipped + read + 1}]"
        )
    else:
        footer = f"[total lines: {total}]"
        if text and not text.endswith("\n"):
            footer = "\n" + footer
    return cap_prefix(text, TOOL_OUTPUT_LIMIT - len(footer)) + footer


def _skip_line(f: IO[str]) -> bool:
    """Skip one line in bounded chunks; False at end of file."""
    saw_any = False
    while True:
        chunk = f.readline(_READ_CHUNK)
        if not chunk:
            return saw_any
        saw_any = True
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
    elif suffix in {".sh", ".bash"}:
        first_line = content.splitlines()[0].strip() if content else ""
        prefer_posix = suffix == ".sh" and bool(
            re.match(r"^#!\s*(?:/usr/bin/env\s+sh\b|(?:/usr)?/bin/sh\b)", first_line)
        )
        shell_bin = (
            (shutil.which("sh") or shutil.which("bash"))
            if prefer_posix
            else (shutil.which("bash") or shutil.which("sh"))
        )
        if shell_bin:
            try:
                proc = subprocess.run(
                    [shell_bin, "-n"],
                    input=content,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=2,
                )
            except OSError, subprocess.TimeoutExpired:
                return None
            if proc.returncode:
                detail = (proc.stderr or proc.stdout).strip().splitlines()
                msg = detail[0] if detail else f"exit {proc.returncode}"
                return f"Warning: syntax error in {path.name}: {msg}. Fix it before finishing."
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


def _clamp_timeout(
    value: object,
    *,
    default: float = _SHELL_DEFAULT_TIMEOUT,
    maximum: float = _SHELL_MAX_TIMEOUT,
) -> float:
    """A shell timeout within 1..*maximum* seconds; anything not a finite number gives *default*."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return default
    if isinstance(value, float) and not math.isfinite(value):
        return default
    return min(max(value, 1), maximum)


def _resolve_workdir(args: dict[str, Any], context: ToolContext) -> Path:
    raw = args.get("workdir")
    if raw is None:
        return context.cwd
    if not isinstance(raw, str) or not raw.strip():
        raise _Refused("Error: workdir must be a non-empty string")
    if "\x00" in raw:
        raise _Refused("Error: workdir must not contain NUL bytes")
    target = join_tool_path(raw, context.cwd)
    if not target.exists():
        raise _Refused(f"Error: workdir not found: {target}")
    if not target.is_dir():
        raise _Refused(f"Error: workdir is not a directory: {target}")
    return target.resolve()


def normalize_cd_workdir(name: str, arguments: str) -> str:
    """Rewrite a ``shell_execute`` ``cd <path> && <rest>`` command into an explicit workdir.

    Small models habitually prefix shell commands with ``cd <path> &&``. Collapsing that
    into the ``workdir`` argument is done here, where the call is recorded, so the stored
    history, the permission grant and the outgoing prompt all carry the stable
    ``{command: rest, workdir: path}`` form: repeated commands become byte-identical
    (preserving the prefix KV cache) and per-directory grants stop fragmenting. Execution
    already honours ``workdir``. Only the simple, unambiguous form is rewritten; *arguments*
    is returned unchanged for any other tool, non-object arguments, an explicit ``workdir``,
    or a command that is not exactly ``cd <single-token-path> && <non-empty rest>``.
    """
    if name != "shell_execute":
        return arguments
    try:
        args = json.loads(arguments)
    except ValueError:
        return arguments
    if not isinstance(args, dict) or args.get("workdir") is not None:
        return arguments
    command = args.get("command")
    if not isinstance(command, str):
        return arguments
    split = split_leading_cd(normalize_command(command))
    if split is None:
        return arguments
    path, rest = split
    return json.dumps({**args, "command": rest, "workdir": path})


# CSI (colors, cursor), string sequences such as OSC titles and links, and short escapes.
_ANSI_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]"
    r"|[\]PX^_][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|[ -/]+[0-~]"
    r"|[0-OQ-WYZ\\`-~])"
)
# The start of any of those at the end of a chunk, which the next chunk may complete.
_ANSI_PARTIAL_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*|[\]PX^_][^\x07\x1b]*\x1b?|[ -/]*)\Z")
# Room for sequences with a payload, such as inline images and clipboard writes.
_ANSI_PARTIAL_LIMIT = 64 * 1024


class _AnsiStripper:
    """Remove terminal escape sequences from streamed text, even when split across chunks."""

    def __init__(self) -> None:
        self._held = ""

    def feed(self, text: str, *, final: bool = False) -> str:
        text = _ANSI_RE.sub("", self._held + text)
        self._held = ""
        if final:
            return text
        partial = _ANSI_PARTIAL_RE.search(text)
        # An unterminated one also holds back the lines after it, so stop at the limit.
        if partial and len(partial[0]) <= _ANSI_PARTIAL_LIMIT:
            self._held = partial[0]
            return text[: partial.start()]
        return text


def _shell_execute(
    args: dict[str, Any], context: ToolContext, on_output: OutputCallback | None = None
) -> str:
    command = args.get("command", "")
    if isinstance(command, str):
        command = normalize_command(command)
    is_background = bool(args.get("background", False))
    timeout = _clamp_timeout(
        args.get("timeout"),
        default=_BACKGROUND_DEFAULT_TIMEOUT if is_background else _SHELL_DEFAULT_TIMEOUT,
        maximum=_BACKGROUND_MAX_TIMEOUT if is_background else _SHELL_MAX_TIMEOUT,
    )

    if not command or not isinstance(command, str):
        return ToolFailure("Error: no command provided")
    run_cwd = _resolve_workdir(args, context)

    if is_background:
        return _start_background(command, timeout, run_cwd, context.background_owner)

    seen = _OutputSoFar(on_output, spill=True)
    try:
        try:
            stdout, stderr, returncode = _run_streaming(
                command, timeout, seen, run_cwd, context.stop
            )
        except CommandStopped:
            partial = (seen.text() or "(no output)") + seen.log_note()
            return ToolStopped(f"Error: the user stopped the command.\nOutput so far:\n{partial}")
        except subprocess.TimeoutExpired:
            partial = seen.text()
            note = seen.log_note()
            msg = f"Error: command timed out after {timeout:g} seconds"
            if partial:
                msg += f"\nOutput so far:\n{partial}"
            return ToolFailure(msg + note)
        except Exception as e:
            return ToolFailure(f"Error executing command: {e}" + seen.log_note())
        output = f"STDOUT:\n{cap_middle_output(stdout, _STDOUT_LIMIT)}"
        if stderr:
            output += f"\nSTDERR:\n{cap_middle_output(stderr, _STDERR_LIMIT)}"
        output += seen.log_note(keep=TRUNCATION_NOTICE in output)
        output += f"\nReturn code: {returncode}"
        return output if returncode == 0 else ToolFailure(output)
    finally:
        seen.close_if_open()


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
        self._finalized = False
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
        self._finalized = True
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

    def close_if_open(self) -> None:
        if self._log is None or self._finalized:
            return
        self._finalized = True
        try:
            self._log.close()
        except OSError:
            pass
        try:
            Path(self._log.name).unlink(missing_ok=True)
        except OSError:
            pass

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
        task_id = uuid.uuid4().hex[:_BACKGROUND_ID_CHARS]
        done = threading.Event()
        stop = threading.Event()
        _background_tasks[task_id] = {
            "owner": owner,
            "command": command,
            "status": "running",
            "output": "",
            "live_tail": deque(),
            "live_tail_bytes": 0,
            "error": "",
            "stop": stop,
            "done": done,
            "started": time.monotonic(),
            "timeout": timeout,
        }
    threading.Thread(
        target=_run_background, args=(task_id, command, timeout, cwd, stop, done), daemon=True
    ).start()
    return f"{_BACKGROUND_STARTED}{task_id}"


@dataclass(frozen=True)
class BackgroundRun:
    """How long a background command has run, and how it ended once it has."""

    status: str  # "running", "finished", "stopped", "timed out" or "failed"
    seconds: float
    returncode: int | None = None

    @property
    def state(self) -> str:
        """The tool-call state that matches how the command is doing."""
        if self.status == "finished":
            return "done" if self.returncode == 0 else "failed"
        return {"running": "running", "stopped": "interrupted"}.get(self.status, "failed")


def _background_seconds(task: dict[str, Any]) -> float:
    end: float = task.get("finished_at", time.monotonic())
    return max(0.0, end - float(task["started"]))


def launched_task(result: str) -> str | None:
    """The ID of the background task that a ``shell_execute`` *result* reports starting."""
    if not result.startswith(_BACKGROUND_STARTED):
        return None
    return result.removeprefix(_BACKGROUND_STARTED)[:_BACKGROUND_ID_CHARS]


def background_run(task_id: str) -> BackgroundRun | None:
    """How *task_id* is doing, or None when this process does not remember it."""
    with _background_lock:
        task = _background_tasks.get(task_id)
        if task is None:
            return None
        return BackgroundRun(task["status"], _background_seconds(task), task.get("returncode"))


def background_tasks_running() -> bool:
    """Whether any background command is still running."""
    with _background_lock:
        return any(task["status"] == "running" for task in _background_tasks.values())


def running_background_tasks() -> frozenset[str]:
    """IDs of the background commands still running."""
    with _background_lock:
        return frozenset(
            i
            for i, t in _background_tasks.items()
            if t["status"] == "running" and not t["stop"].is_set()
        )


def stop_background_tasks(owner: str | None = None, *, keep: frozenset[str] = frozenset()) -> int:
    """Stop background commands for one session or all sessions and return the count.

    Task IDs in *keep* are left running. Each stopped one ends with status "stopped" and
    keeps the output it printed so far.
    """
    with _background_lock:
        running = [
            t
            for task_id, t in _background_tasks.items()
            if t["status"] == "running"
            and not t["stop"].is_set()
            and task_id not in keep
            and (owner is None or t.get("owner") == owner)
        ]
        for task in running:
            task["stop"].set()
    return len(running)


def _append_live_tail(task_id: str, text: str) -> None:
    size = len(text.encode("utf-8", errors="surrogatepass"))
    with _background_lock:
        task = _background_tasks.get(task_id)
        if task is None or task.get("status") != "running":
            return
        tail: deque[tuple[str, int]] = task["live_tail"]
        tail.append((text, size))
        total = int(task["live_tail_bytes"]) + size
        while len(tail) > 1 and total - tail[0][1] >= _BACKGROUND_LIVE_TAIL_BYTES:
            _, dropped = tail.popleft()
            total -= dropped
        task["live_tail_bytes"] = total


def _live_tail_text(task: dict[str, Any]) -> str:
    tail = task.get("live_tail")
    if not tail:
        return ""
    raw = "".join(chunk for chunk, _ in tail)
    data = raw.encode("utf-8", errors="surrogatepass")
    if len(data) <= _BACKGROUND_LIVE_TAIL_BYTES:
        return raw
    trimmed = data[-_BACKGROUND_LIVE_TAIL_BYTES:]
    start = 0
    while start < len(trimmed) and 0x80 <= trimmed[start] < 0xC0:
        start += 1
    return trimmed[start:].decode("utf-8", errors="ignore")


def _run_background(
    task_id: str,
    command: str,
    timeout: float,
    cwd: Path,
    stop: threading.Event,
    done: threading.Event,
) -> None:
    update: dict[str, Any]
    seen = _OutputSoFar(forward=lambda chunk: _append_live_tail(task_id, chunk), spill=True)
    try:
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
                "output": seen.text(),
                "error": (
                    f"Error: background command timed out after {timeout:g} seconds and was"
                    " terminated (do not poll this task ID again; re-run with a larger timeout"
                    " if needed)"
                ),
            }
        except Exception as e:
            update = {"status": "failed", "error": str(e)}
        truncated = any(TRUNCATION_NOTICE in update.get(k, "") for k in ("output", "error"))
        try:
            note = seen.log_note(keep=truncated or update["status"] != "finished")
        except OSError:
            note = ""
        if note:
            update["output"] = update.get("output", "") + note
        update["finished_at"] = time.monotonic()
        update["live_tail"] = deque()
        update["live_tail_bytes"] = 0
        with _background_lock:
            if task_id in _background_tasks:
                _background_tasks[task_id].update(update)
    finally:
        done.set()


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
    through coreutils stdbuf where it exists. Unlike a terminal, this keeps pagers and
    progress redraws out of the result. Colour is turned off through the environment, and
    escape sequences from programs that ignore that are removed before anything sees the
    output: the result, *on_output*, and so the chat and saved logs.
    Stdin is closed, so a command that waits for input ends instead of reading the chat's
    terminal.

    Setting *stop* kills the command and raises :class:`CommandStopped`.
    """
    deadline = time.monotonic() + timeout
    shell_bin = shutil.which("bash") or "/bin/sh"
    stdbuf = shutil.which("stdbuf")
    argv = (
        [stdbuf, "-oL", "-eL", shell_bin, "-c", command] if stdbuf else [shell_bin, "-c", command]
    )
    proc = subprocess.Popen(
        argv,
        shell=False,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        env={
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "NO_COLOR": "1",
            "FORCE_COLOR": "0",
        },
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
    strippers = {stream: _AnsiStripper() for stream in streams}

    def emit(source: IO[bytes], text: str, *, final: bool) -> None:
        text = strippers[source].feed(text, final=final)
        if text:
            # Keep draining past the limit so the command never blocks on a pipe.
            streams[source].append(text)
            if on_output is not None:
                on_output(text)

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
                    emit(source, text, final=not chunk)
        while (returncode := proc.poll()) is None:
            # The command let go of its pipes but has not exited yet.
            wait = _time_left(command, timeout, deadline, stop)  # raises at the deadline
            try:
                proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                pass
    except BaseException as error:
        _kill_group(proc)
        proc.wait()
        if isinstance(error, (CommandStopped, subprocess.TimeoutExpired)):
            for stream in streams:
                emit(stream, "", final=True)  # text held back for an unfinished sequence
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
    raw = bool(args.get("raw", False))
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
                    return _read_body(response, raw=raw)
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


_HTML_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
_HTML_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "header",
        "footer",
        "nav",
        "aside",
        "li",
        "ul",
        "ol",
        "tr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "pre",
        "blockquote",
        "hr",
        "br",
        "dt",
        "dd",
        "title",
    }
)


class _ReadableHTMLParser(HTMLParser):
    """Extract readable text and meaningful links from HTML without external dependencies."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._skip_depth = 0
        self._parts: list[str] = []
        self._link_href: str | None = None
        self._link_text: list[str] = []

    def _flush_link(self) -> None:
        if self._link_href is None:
            return
        label = " ".join("".join(self._link_text).split())
        href = self._link_href
        self._link_href = None
        self._link_text = []
        if label and label != href:
            self._parts.append(f"{label} ({href})")
        elif label or href:
            self._parts.append(label or href)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _HTML_SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in _HTML_BLOCK_TAGS:
            if self._link_href is not None:
                self._link_text.append(" ")
            else:
                self._parts.append("\n")
        elif tag == "a":
            self._flush_link()
            href = dict(attrs).get("href")
            if isinstance(href, str) and href.startswith(("http://", "https://", "mailto:")):
                self._link_href = href
                self._link_text = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _HTML_SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag == "a" and self._link_href is not None:
            self._flush_link()
        elif tag in _HTML_BLOCK_TAGS:
            if self._link_href is not None:
                self._link_text.append(" ")
            else:
                self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._link_href is not None:
            self._link_text.append(data)
        else:
            self._parts.append(data)

    def handle_entityref(self, name: str) -> None:
        self.handle_data(html.unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        self.handle_data(html.unescape(f"&#{name};"))

    def text(self) -> str:
        self._flush_link()
        raw = "".join(self._parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        collapsed: list[str] = []
        for line in lines:
            if line:
                collapsed.append(line)
            elif collapsed and collapsed[-1] != "":
                collapsed.append("")
        return "\n".join(collapsed).strip()


def _extract_html_text(markup: str) -> str:
    parser = _ReadableHTMLParser()
    parser.feed(markup)
    parser.close()
    return parser.text()


def _read_body(response: httpx.Response, *, raw: bool = False) -> str:
    content_type = response.headers.get("content-type", "").lower()
    is_html = not raw and ("text/html" in content_type or "application/xhtml+xml" in content_type)
    byte_cap = _FETCH_HTML_MAX_BYTES if is_html else TOOL_OUTPUT_LIMIT
    data = bytearray()
    truncated = False
    for chunk in response.iter_bytes():
        data += chunk
        if len(data) > byte_cap:
            truncated = True
            break
    try:
        text = data.decode(response.charset_encoding or "utf-8", errors="replace")
    except LookupError:
        text = data.decode("utf-8", errors="replace")
    if is_html:
        extracted = _extract_html_text(text)
        if extracted:
            if len(extracted.encode("utf-8", errors="surrogatepass")) > TOOL_OUTPUT_LIMIT:
                return _mark_truncated(extracted)
            return _mark_truncated(extracted) if truncated else extracted
    if truncated or len(text.encode("utf-8", errors="surrogatepass")) > TOOL_OUTPUT_LIMIT:
        return _mark_truncated(text)
    return text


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
        is_single_file = path.is_file()
        candidates: Iterable[Path] = (
            [path]
            if is_single_file
            else _iter_search_candidates(path, recursive=recursive, include_ignored=include_ignored)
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
            rel = path.name if is_single_file else str(p.relative_to(path))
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


def _clamp_wait_seconds(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    if isinstance(value, float) and not math.isfinite(value):
        return 0.0
    return float(min(max(value, 0.0), _BACKGROUND_MAX_WAIT_SECONDS))


def _check_background_task(
    args: dict[str, Any], owner: str | None, *, stop: threading.Event | None = None
) -> str:
    task_id = args.get("task_id", "")
    wait_seconds = _clamp_wait_seconds(args.get("wait_seconds"))
    request_stop = bool(args.get("stop", False))
    with _background_lock:
        _prune_background()
        live = _background_tasks.get(task_id)
        if live is None or live.get("owner") != owner:
            return ToolFailure(f"Error: task ID '{task_id}' not found")
        task_stop: threading.Event | None = live.get("stop")
        done: threading.Event | None = live.get("done")
        is_running = live["status"] == "running"

    if request_stop and is_running and task_stop is not None:
        task_stop.set()
        wait_seconds = max(wait_seconds, 2.0)

    if wait_seconds > 0 and is_running and done is not None:
        deadline = time.monotonic() + wait_seconds
        while not done.is_set():
            if stop is not None and stop.is_set():
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            done.wait(min(remaining, _STOP_POLL_SECONDS))

    with _background_lock:
        live = _background_tasks.get(task_id)
        if live is None or live.get("owner") != owner:
            return ToolFailure(f"Error: task ID '{task_id}' not found")
        task = dict(live)
        live_tail = _live_tail_text(live) if live["status"] == "running" else ""

    status = task["status"]
    word = "for" if status == "running" else "after"
    clock = f"{word} {_background_seconds(task):.1f}s"
    res = f"Task {task_id} status: {status} {clock}\nCommand: {task['command']}\n"
    if status == "running":
        if live_tail:
            res += f"Live output (tail):\n{live_tail}\n"
    else:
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
