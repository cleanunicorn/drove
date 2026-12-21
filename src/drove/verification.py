"""One verification decision at the end of each tool-using turn."""

import asyncio
import json
import re
import shlex
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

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


def _verification_command(call: dict[str, str]) -> Literal["direct", "compound"] | None:
    if call["name"] != "shell_execute":
        return None
    try:
        args = json.loads(call["arguments"])
    except ValueError:
        return None
    if not isinstance(args, dict) or args.get("background"):
        return None
    command = str(args.get("command", "")).strip()
    match = re.search(
        r"(?:^|[;&|\n])\s*(?:uv run |poetry run |npx |bunx |python[0-9.]* -m )?"
        r"(?:pytest|unittest|ruff check|mypy|pyright|flake8|vitest|jest|tsc|eslint"
        r"|go test|cargo (?:test|check)|make (?:test|check|lint)"
        r"|(?:npm|pnpm|yarn) (?:run )?(?:test|lint|build)|git diff --check"
        r"|python[0-9.]* [^\s]*test[^\s]*)(?=[\s;&|<>]|$)",
        command,
    )
    if not match:
        return None
    # A shell list can skip a check or report another command's exit code.
    # Respect quoted arguments and redirections such as 2>&1.
    if "\n" in command:
        return "compound"
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";|&<>")
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        if any(re.fullmatch(r"[;|&][;|&<>]*", token) for token in lexer):
            return "compound"
    except ValueError:
        return "compound"
    # A match inside an argument such as echo 'x; pytest -q' is not a check.
    return "direct" if match.start() == 0 else None


@dataclass
class TurnVerification:
    touched: set[Path] = field(default_factory=set)
    needs_check: bool = False
    outcome: str = "not_run"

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
        if check := _verification_command(call):
            result = await run()
            # A failing or timed-out test ran too. Permission errors and invalid arguments did not.
            failed = isinstance(result, ToolFailure)
            timed_out = failed and result.startswith("Error: command timed out after ")
            if failed and not timed_out and not re.search(r"\nReturn code: -?\d+\Z", result):
                return result
            if timed_out or check == "compound":
                self.outcome = "inconclusive"
            else:
                self.outcome = "failed" if failed else "passed"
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
        if self.outcome in {"failed", "inconclusive"} and can_run_shell:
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
