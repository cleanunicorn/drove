"""One verification decision at the end of each tool-using turn."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from drove.snapshots import SnapshotError, SnapshotStore
from drove.tool_policy import normalize_command, resolve_path
from drove.tools import ToolFailure, check_file_syntax, resolve_edited_path

_NON_CODE_NAMES = frozenset(
    {
        ".gitignore",
        ".dockerignore",
        ".npmignore",
        ".editorconfig",
    }
)
_NON_CODE_SUFFIXES = frozenset({".md", ".txt", ".rst"})


_CHECK = re.compile(
    r"(?:uv run |poetry run |npx |bunx |python[0-9.]* -m )?"
    r"(?:pytest|unittest|ruff check|mypy|pyright|flake8|vitest|jest|tsc|eslint"
    r"|go test|cargo (?:test|check)|make (?:test|check|lint)"
    r"|(?:npm|pnpm|yarn) (?:run )?(?:test|lint|build)|git diff --check"
    r"|python[0-9.]* [^\s]*test[^\s]*)(?=[\s<>&)]|$)"
)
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


@dataclass(frozen=True)
class _Check:
    command: str
    directory: Path | None
    interactive: bool
    kind: Literal["direct", "chain", "compound"]


def _verification_command(call: dict[str, str], cwd: Path) -> _Check | None:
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
    # A handoff returns the initial command's status even if the user then edits files.
    if not isinstance(args, dict) or args.get("background") or args.get("terminal") == "handoff":
        return None
    command = args.get("command")
    if not isinstance(command, str):
        return None
    command = normalize_command(command)
    parsed = _shell_commands(command)
    if parsed is None:
        return None
    commands, operators = parsed
    if not any(_CHECK.match(command) for command in commands):
        return None
    workdir = args.get("workdir") or "."
    if not isinstance(workdir, str):
        return None
    interactive = args.get("terminal") == "reuse"
    try:
        # A live terminal can report an unavailable cwd. Never resolve its
        # placeholder against Drove's own directory and clear an unrelated failure.
        directory = None if interactive and not cwd.is_absolute() else resolve_path(workdir, cwd)
    except OSError, RuntimeError, ValueError:
        directory = None
    return _Check(
        command,
        directory,
        interactive,
        "direct" if not operators else "chain" if operators == {"&&"} else "compound",
    )


@dataclass(frozen=True)
class _Result:
    call_id: str
    outcome: str
    revision: int


@dataclass
class TurnVerification:
    touched: set[Path] = field(default_factory=set)
    needs_check: bool = False
    outcome: str = "not_run"
    _revision: int = field(init=False, default=0)
    _checks: dict[_Check, _Result] = field(init=False, default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.needs_check:
            self._changed()

    def _changed(self) -> None:
        self._revision += 1
        self.needs_check = True
        self.outcome = "unverified"

    def unresolved(self) -> list[dict[str, str | bool]]:
        """Keep commands and private working directories out of progress records."""
        return [
            {
                "id": check.call_id,
                "outcome": check.outcome,
                "stale": check.revision != self._revision,
            }
            for check in self._checks.values()
        ]

    def warning(self) -> str | None:
        problems = self.unresolved()
        if not problems or not self._revision:
            return None
        failed = sum(item["outcome"] == "failed" for item in problems)
        stale = sum(bool(item["stale"]) for item in problems)
        return f"Unresolved checks: {failed} failed, {len(problems) - failed} inconclusive." + (
            f" Results before the latest edit: {stale}." if stale else ""
        )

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
            return result
        if check := _verification_command(call, cwd):
            result = await run()
            # A failing or timed-out test ran too. Permission errors and invalid arguments did not.
            failed = isinstance(result, ToolFailure)
            timed_out = failed and result.startswith("Error: command timed out after ")
            if failed and not timed_out and not re.search(r"\nReturn code: -?\d+\Z", result):
                return result
            if timed_out or check.kind == "compound" or (failed and check.kind == "chain"):
                outcome = "inconclusive"
            else:
                outcome = "failed" if failed else "passed"
            if outcome != "passed":
                self._checks[check] = _Result(call.get("id", ""), outcome, self._revision)
            elif check.directory is not None:
                self._checks.pop(check, None)
            self.needs_check = False
            outcomes = {r.outcome for r in self._checks.values()}
            self.outcome = (
                "failed"
                if "failed" in outcomes
                else "inconclusive"
                if "inconclusive" in outcomes
                else outcome
            )
            return result
        if self.needs_check or snapshots is None or snapshots.disabled:
            return await run()
        try:
            before = await asyncio.to_thread(snapshots.workspace_version)
        except SnapshotError, OSError:
            return await run()
        result = await run()
        try:
            self.needs_check = before != await asyncio.to_thread(snapshots.workspace_version)
        except SnapshotError, OSError:
            pass
        if self.needs_check:
            self._changed()
        return result

    async def reminder(self, *, can_run_shell: bool = True) -> str | None:
        if self.touched:
            errors = await asyncio.to_thread(
                lambda: [
                    error for path in sorted(self.touched) if (error := check_file_syntax(path))
                ]
            )
            if errors:
                return "[Automated syntax check] " + " ".join(errors)
        if can_run_shell and (warning := self.warning()):
            return (
                f"[Verification] {warning} Diagnose and rerun the affected checks if permitted "
                "or report what remains unresolved."
            )
        if self.needs_check and can_run_shell:
            return (
                "[Verification] Files changed without a subsequent check. "
                "Run a focused check if permitted, or explain what remains unverified."
            )
        return None
