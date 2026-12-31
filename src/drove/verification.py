"""One verification decision at the end of each tool-using turn."""

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from drove.checks import Check, CheckScript, read_check_script, wider_run_covers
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
_NO_TESTS = re.compile(
    r"^=*\s*(?:no tests ran|\d+ deselected) in |\nReturn code: 5\Z", re.MULTILINE
)
#: How many unresolved checks a reminder names.
_NAMED_CHECKS = 5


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


@dataclass(frozen=True)
class _Result:
    call_id: str
    outcome: str
    revision: int
    script: str
    #: Whether pytest selected no tests. A run of other tests then proves nothing.
    selected_none: bool


@dataclass
class TurnVerification:
    touched: set[Path] = field(default_factory=set)
    needs_check: bool = False
    outcome: str = "not_run"
    _revision: int = field(init=False, default=0)
    _checks: dict[Check, _Result] = field(init=False, default_factory=dict, repr=False)
    #: Whether ``git stash`` has set the edits aside, usually to test without them.
    _stashed: bool = field(init=False, default=False)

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

    def _named_checks(self) -> str:
        """List failures first, for the model only. Saved progress and warning() omit commands."""
        checks = sorted(self._checks.items(), key=lambda item: item[1].outcome != "failed")
        lines = [f"- {r.outcome}: {check.label()}" for check, r in checks[:_NAMED_CHECKS]]
        if len(checks) > _NAMED_CHECKS:
            lines.append(f"- and {len(checks) - _NAMED_CHECKS} more")
        return "\n".join(lines)

    def _outcome_of(self, check: Check) -> str | None:
        result = self._checks.get(check)
        return result.outcome if result else None

    async def _settle(self, check: Check, script: CheckScript) -> None:
        """Drop the earlier results that a pass of *check* within *script* settles."""
        if check.directory is None or check in script.without_edits:
            return
        earlier = self._checks.get(check)
        if check in script.outdated:
            # The script changed files after the check passed, so that settles only
            # the result of running this same script before.
            if earlier and earlier.script == script.text:
                del self._checks[check]
            return
        self._checks.pop(check, None)
        for other, result in list(self._checks.items()):
            if not result.selected_none and await asyncio.to_thread(wider_run_covers, check, other):
                self._checks.pop(other, None)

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
                    self._stashed = False  # Work goes on from here, not from the stash.
                    self._changed()
            return result
        script = read_check_script(call, cwd, stashed=self._stashed)
        if script and script.checks:
            result = await run()
            # A failing or timed-out test ran too. Permission errors and invalid arguments did not.
            failed = isinstance(result, ToolFailure)
            timed_out = failed and result.startswith("Error: command timed out after ")
            code = re.search(r"\nReturn code: (-?\d+)\Z", result) if failed else None
            if failed and not timed_out and code is None:
                return result
            self._note_stash(script, result)
            # The shell could not start a command, so the check may not have run.
            if script.kind != "compound" and code and code[1] in ("126", "127"):
                return result
            if timed_out or script.kind == "compound" or (failed and script.kind == "chain"):
                outcome = "inconclusive"
            else:
                outcome = "failed" if failed else "passed"
            checks = [c for c in script.checks if outcome == "passed" or not c.did_not_run(result)]
            if not checks:
                return result
            for check in checks:
                if outcome == "passed":
                    await self._settle(check, script)
                elif outcome == "failed" or self._outcome_of(check) != "failed":
                    # An unclear result never replaces a definite failure.
                    self._checks[check] = _Result(
                        call.get("id", ""),
                        outcome,
                        self._revision,
                        script.text,
                        selected_none=_NO_TESTS.search(result) is not None,
                    )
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
        result = await self._run_and_detect_edits(run, snapshots)
        if script:
            self._note_stash(script, result)
        return result

    def _note_stash(self, script: CheckScript, result: str) -> None:
        ran = not isinstance(result, ToolFailure) or "\nReturn code: " in result
        saved = "Saved working directory" in result or "No local changes to save" not in result
        if ran and saved:
            self._stashed = script.stashed

    async def _run_and_detect_edits(
        self, run: Callable[[], Awaitable[str]], snapshots: SnapshotStore | None
    ) -> str:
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
                f"[Verification] {warning} Diagnose and rerun these checks on their own in "
                "the foreground if permitted, or report what remains unresolved.\n"
                + self._named_checks()
            )
        if self.needs_check and can_run_shell:
            return (
                "[Verification] Files changed without a subsequent check. "
                "Run a focused check if permitted, or explain what remains unverified."
            )
        return None
