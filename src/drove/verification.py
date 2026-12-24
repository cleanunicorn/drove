"""One verification decision at the end of each tool-using turn."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from drove.snapshots import SnapshotError, SnapshotStore
from drove.tools import (
    ToolFailure,
    background_run,
    check_file_syntax,
    launched_task,
    resolve_edited_path,
)

type _Version = dict[str, tuple[int, int, int, int]]

_NON_CODE_NAMES = frozenset(
    {
        ".gitignore",
        ".dockerignore",
        ".npmignore",
        ".editorconfig",
    }
)
_NON_CODE_SUFFIXES = frozenset({".md", ".txt", ".rst", ".log"})


_CHECK = re.compile(
    r"(?:uv run |poetry run |npx |bunx |python[0-9.]* -m )?"
    r"(?:pytest|unittest|ruff check|mypy|pyright|flake8|vitest|jest|tsc|eslint"
    r"|go test|cargo (?:test|check)|make (?:test|check|lint)"
    r"|(?:npm|pnpm|yarn) (?:run )?(?:test|lint|build)|git diff --check"
    r"|python[0-9.]* [^\s]*test[^\s]*)(?=[\s<>&)]|$)"
)
# Never ends, so waiting for its result would only block the turn.
_WATCH = re.compile(r"\s--watch(?:All)?(?![-=\w])|\btsc\s(?:.*\s)?-w\b")
_HEREDOC = re.compile(r"(<<-?[ \t]*(['\"]?)(\w+)\2[^\n]*\n).*?^\t*\3$", re.DOTALL | re.MULTILINE)
_SHELL_TOKEN = re.compile(
    r"""\\.|'[^']*'|"(?:\\.|[^"\\])*"   # escapes and quoted text
    |(?<![^\s;&|])\#[^\n]*               # comments
    |&>>?|[<>]+[&|]?                     # redirections such as 2>&1
    |(?P<operator>&&(?:\s|\\\n)*|\|\||\|&|[;&|\n])
    |(?P<unbalanced>['"])
    """,
    re.DOTALL | re.VERBOSE,
)


def _needs_verification(path: Path) -> bool:
    name = path.name
    lower_name = name.lower()
    if lower_name in _NON_CODE_NAMES or path.suffix.lower() in _NON_CODE_SUFFIXES:
        return False
    if (
        name.startswith("LICENSE")
        or lower_name == "license"
        or lower_name.startswith(("license-", "license_"))
    ):
        return False
    return True


def _shell_commands(script: str) -> tuple[list[str], set[str]] | None:
    """Split *script* into its commands and the operators between them.

    Quoted text, comments, here-document bodies and redirections are not operators.
    Returns None for unbalanced quotes.
    """
    script = _HEREDOC.sub(r"\1", script).strip()
    commands: list[str] = []
    operators: set[str] = set()
    start = 0
    for token in _SHELL_TOKEN.finditer(script):
        if token["unbalanced"]:
            return None
        if token["operator"]:
            commands.append(script[start : token.start()].strip())
            operators.add(token["operator"].strip("\\\n\t\r "))
            start = token.end()
    commands.append(script[start:].strip())
    return commands, operators


_CheckKind = Literal["direct", "chain", "compound"]


def _verification_command(call: dict[str, str]) -> _CheckKind | None:
    """How far the exit status of a shell call that runs a check can be trusted.

    ``direct`` is the check's own status. A ``chain`` joined only by ``&&`` proves the
    check passed when it succeeds, but a failure may come from another command.
    ``compound`` proves nothing.
    """
    if call["name"] != "shell_execute":
        return None
    try:
        args = json.loads(call["arguments"])
    except ValueError:
        return None
    if not isinstance(args, dict):
        return None
    parsed = _shell_commands(str(args.get("command", "")))
    if parsed is None:
        return None
    commands, operators = parsed
    if not any(_CHECK.match(command) for command in commands):
        return None
    if not operators:
        return "direct"
    return "chain" if operators == {"&&"} else "compound"


def _checked_task(call: dict[str, str]) -> str | None:
    """The background task that a ``check_background_task`` *call* asks about."""
    if call["name"] != "check_background_task":
        return None
    try:
        args = json.loads(call["arguments"])
    except ValueError:
        return None
    task_id = args.get("task_id") if isinstance(args, dict) else None
    return task_id if isinstance(task_id, str) else None


def _watches(call: dict[str, str]) -> bool:
    return _WATCH.search(str(json.loads(call["arguments"]).get("command", ""))) is not None


def _code_changed(before: _Version, after: _Version) -> bool:
    """Whether files that need a check differ. A log that a running check writes does not."""
    return any(
        before.get(path) != after.get(path) and _needs_verification(Path(path))
        for path in before.keys() | after.keys()
    )


async def _workspace(snapshots: SnapshotStore | None) -> _Version | None:
    """The state of the workspace files, or None when it cannot be compared."""
    if snapshots is None or snapshots.disabled:
        return None
    try:
        return await asyncio.to_thread(snapshots.workspace_version)
    except SnapshotError, OSError:
        return None


@dataclass
class _BackgroundCheck:
    """A check still running in the background, or whose result the model has not read."""

    kind: _CheckKind
    # Whether files had changed by the time it started. If not, nobody has to read it.
    covers_changes: bool
    # Files changed after it started, so its result does not cover them.
    stale: bool = False
    # Another check failed after it started. Its own pass does not make up for that.
    overtaken: bool = False


@dataclass
class TurnVerification:
    touched: set[Path] = field(default_factory=set)
    needs_check: bool = False
    outcome: str = "not_run"
    # Whether the last check covered file changes. Checks alone need no reminder.
    checked_changes: bool = False
    background: dict[str, _BackgroundCheck] = field(default_factory=dict)

    def _changed(self, *, code: bool = True) -> None:
        """Files changed. Without *code*, running checks still cover everything that matters."""
        self.needs_check = True
        self.outcome = "unverified"
        for check in self.background.values():
            check.stale |= code

    def _checked(self, kind: _CheckKind, returncode: int | None) -> None:
        """Record a check that ran. *returncode* is None when it ran out of time."""
        if returncode is None or kind == "compound" or (returncode != 0 and kind == "chain"):
            self.outcome = "inconclusive"
        else:
            self.outcome = "passed" if returncode == 0 else "failed"
        if self.outcome != "passed":
            for check in self.background.values():
                check.overtaken = True
        self.checked_changes |= self.needs_check
        self.needs_check = False

    def _read_background(self, task_id: str, result: str) -> None:
        """Count a background check once the model has been told how it ended."""
        check = self.background.get(task_id)
        if check is None:
            return
        run = background_run(task_id)
        # The text decides: the task may have ended just after it was written. A wait that
        # the user stopped says nothing either, but a task already forgotten never will.
        if run is not None and (
            isinstance(result, ToolFailure) or result.startswith(f"Task {task_id} status: running")
        ):
            return
        del self.background[task_id]
        # As in the foreground, a stopped check or one that could not start proves nothing.
        if run is None or run.status not in {"finished", "timed out"} or check.stale:
            return
        if check.overtaken and not (check.kind == "direct" and run.returncode):
            return
        self._checked(check.kind, run.returncode)

    async def execute(
        self,
        call: dict[str, str],
        run: Callable[[], Awaitable[str]],
        cwd: Path,
        snapshots: SnapshotStore | None,
    ) -> str:
        """Observe only approved operations, in their actual execution order."""
        if call["name"] != "shell_execute":
            result = await run()
            if not isinstance(result, ToolFailure):
                path = resolve_edited_path(call["name"], call["arguments"], cwd)
                if path is not None and _needs_verification(path):
                    self.touched.add(path)
                    self._changed()
            if task_id := _checked_task(call):
                self._read_background(task_id, result)
            return result
        if check := _verification_command(call):
            # A check can change files too (--fix, or sed before it), which matters only to
            # the checks already running.
            older = [entry for entry in self.background.values() if not entry.stale]
            before = await _workspace(snapshots) if older else None
            result = await run()
            if before is not None and (after := await _workspace(snapshots)) is not None:
                if _code_changed(before, after):
                    for entry in older:
                        entry.stale = True
            if task_id := launched_task(result):
                if not _watches(call):
                    covers = self.needs_check or self.checked_changes
                    self.background[task_id] = _BackgroundCheck(check, covers)
                return result
            # A failing or timed-out test ran too. Permission errors and invalid arguments did not.
            if not isinstance(result, ToolFailure):
                self._checked(check, 0)
            elif result.startswith("Error: command timed out after "):
                self._checked(check, None)
            elif ended := re.search(r"\nReturn code: (-?\d+)\Z", result):
                self._checked(check, int(ended[1]))
            return result
        # Another change matters only to a background check that it makes out of date.
        settled = self.needs_check and all(check.stale for check in self.background.values())
        before = None if settled else await _workspace(snapshots)
        result = await run()
        if before is not None and (after := await _workspace(snapshots)) is not None:
            if before != after:
                self._changed(code=_code_changed(before, after))
        return result

    def _unread(self) -> str | None:
        """The newest background check of the changes whose result can still be read."""
        for task_id, check in reversed(self.background.items()):
            if check.covers_changes and not check.stale and background_run(task_id) is not None:
                return task_id
        return None

    async def reminder(self, *, can_run_shell: bool = True) -> str | None:
        if self.touched:
            errors = await asyncio.to_thread(
                lambda: [
                    error for path in sorted(self.touched) if (error := check_file_syntax(path))
                ]
            )
            if errors:
                return "[Automated syntax check] " + " ".join(errors)
        if not can_run_shell:
            return None
        unread = self._unread()
        if self.checked_changes and self.outcome in {"failed", "inconclusive"}:
            also = f" Read the result of background check {unread} too." if unread else ""
            return (
                f"[Verification] Last check was {self.outcome}. Diagnose and rerun if appropriate "
                f"or report what remains unresolved.{also}"
            )
        if unread:
            return (
                f"[Verification] Your background check {unread} has not finished, or you have not"
                " read its result. Call check_background_task with wait, or explain what remains"
                " unverified."
            )
        if self.needs_check:
            return (
                "[Verification] Files changed without a subsequent check. "
                "Run a focused check if permitted, or explain what remains unverified."
            )
        return None
