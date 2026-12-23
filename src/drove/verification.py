"""One verification decision at the end of each tool-using turn."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from drove.efficiency import enabled
from drove.snapshots import SnapshotError, SnapshotStore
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
_STATE_CHECK = re.compile(r"(?:test|\[)\s+(?:!\s+)?-[defs]\s+\S")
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


def _verification_command(
    call: dict[str, str], *, standalone: bool = False
) -> Literal["direct", "chain", "compound"] | None:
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
    if not isinstance(args, dict) or args.get("background"):
        return None
    parsed = _shell_commands(str(args.get("command", "")))
    if parsed is None:
        return None
    commands, operators = parsed
    recovery = enabled("recovery")
    checks = [
        command
        for command in commands
        if _CHECK.match(command)
        or (recovery and standalone and not operators and _STATE_CHECK.match(command))
    ]
    if not checks:
        return None
    if recovery and all(command.startswith("git diff --check") for command in checks):
        return "compound"  # Whitespace alone cannot verify behavior.
    if not operators:
        return "direct"
    return "chain" if operators == {"&&"} else "compound"


@dataclass
class TurnVerification:
    touched: set[Path] = field(default_factory=set)
    needs_check: bool = False
    outcome: str = "not_run"
    # Whether the last check covered file changes. Checks alone need no reminder.
    checked_changes: bool = False
    _checked: tuple[dict[str, str], str] | None = None
    _unavailable: bool = False
    _failed_checks: set[tuple[str, str]] = field(default_factory=set)

    def hint(self, call: dict[str, str], status: str, *, can_run_shell: bool) -> str | None:
        """Report what this operation established without declaring the task solved."""
        if (not can_run_shell and self.needs_check) or (
            status == "denied" and _verification_command(call, standalone=True)
        ):
            if self.outcome in {"not_run", "unverified"}:
                self.outcome = "unavailable"
            if self._unavailable:
                return None
            self._unavailable = True
            why = "Check denied" if status == "denied" else "Checks unavailable"
            return f"[Verification] {why}. State what remains unverified."
        # IDs can repeat, and a rejected retry didn't run a check.
        if not self._checked or self._checked[0] is not call:
            return None
        outcome = self._checked[1]
        self._checked = None
        if outcome == "passed":
            if self._failed_checks:
                return "[Verification] This check passed. A different failed check remains."
            return "[Verification] Check passed. Finish if all requested outcomes are covered."
        return f"[Verification] Check {outcome}. Diagnose or report the remaining gap."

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
                    self.needs_check = True
                    self.outcome = "unverified"
            return result
        standalone = not self.needs_check and not self.touched and not self.checked_changes
        if check := _verification_command(call, standalone=standalone):
            result = await run()
            # A failing or timed-out test ran too. Permission errors and invalid arguments did not.
            failed = isinstance(result, ToolFailure)
            timed_out = failed and result.startswith("Error: command timed out after ")
            if failed and not timed_out and not re.search(r"\nReturn code: -?\d+\Z", result):
                return result
            if timed_out or check == "compound" or (failed and check == "chain"):
                outcome = "inconclusive"
            else:
                outcome = "failed" if failed else "passed"
            if enabled("recovery"):
                self._checked = (call, outcome)
                self._unavailable = False
                # Retrying with a longer timeout is fine. A different command or
                # working directory cannot clear an earlier failure.
                args = json.loads(call["arguments"])
                key = (str(args.get("workdir") or "."), str(args["command"]).strip(" \t\n"))
                if outcome == "failed":
                    self._failed_checks.add(key)
                elif outcome == "passed":
                    self._failed_checks.discard(key)
                if self._failed_checks:
                    outcome = "failed"
            self.outcome = outcome
            self.checked_changes |= self.needs_check
            self.needs_check = False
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
            self.outcome = "unverified"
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
        if self._unavailable:
            return None
        unresolved = self.checked_changes and self.outcome in {"failed", "inconclusive"}
        if unresolved and can_run_shell:
            return (
                f"[Verification] Last check was {self.outcome}. Diagnose and rerun if appropriate "
                "or report what remains unresolved."
            )
        if self.needs_check and can_run_shell:
            return (
                "[Verification] Files changed without a subsequent check. "
                "Run a focused check if permitted, or explain what remains unverified."
            )
        return None
