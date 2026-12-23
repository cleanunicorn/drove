"""Project context for ``drove chat``: environment facts and instruction files.

Discovery happens once, before the chat starts, so the TUI only decides whether
to include what was found. Project instruction files (``AGENTS.md``, or
``CLAUDE.md`` where a directory has no ``AGENTS.md``) come from the repository
and are untrusted input: the chat asks before sending them unless the user
remembered a choice for this folder. The user's own instructions file and the
environment block are always included when present or enabled.
"""

from __future__ import annotations

import platform
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from drove.chat_extensions import (
    CustomCommand,
    Skill,
    discover_commands,
    discover_skills,
    merge_by_name,
    project_commands,
    project_skills,
    skills_section,
)
from drove.config import ProjectContextChoice

INSTRUCTION_NAMES = ("AGENTS.md", "CLAUDE.md")
# Total bytes of instruction text sent to the model, matching the tool output cap.
INSTRUCTIONS_LIMIT = 64 * 1024
TRUNCATED_NOTICE = "\n… [instructions truncated]"

CODING_GUIDELINES = "\n".join(
    [
        "# Coding guidelines",
        "- If the task is ambiguous in a way that changes the result, ask before editing.",
        "",
        (
            "- Locate before reading: prefer `search_files` (regex/text with line numbers),"
            " `list_files`, `read_file` (with `start_line`/`end_line`), and `fetch_url` over"
            " `shell_execute` (`rg`/`grep`/`find`/`cat`/`sed -n`), and batch independent"
            " read-only calls (reads, searches, fetches) in one turn to avoid redundant"
            " round-trips."
        ),
        (
            "- Wait cleanly on background jobs: use `check_background_task` with `wait_seconds`"
            " instead of running `sleep` loops in `shell_execute`, and never re-poll a task ID"
            " whose status is already finished, stopped, or timed out."
        ),
        (
            "- Read before editing: always inspect the relevant lines of an existing file with"
            " `read_file` before modifying it. Never copy `LINE| ` prefixes into `edit_file` or"
            " `write_file`."
        ),
        (
            "- Surgical edits: prefer `edit_file` (with enough surrounding lines to keep"
            " `old_string` unique, or `edits` for multiple hunks) over rewriting whole files;"
            " reserve `write_file` for new or tiny files."
        ),
        (
            "- Self-heal on errors: if `edit_file` or `write_file` reports a syntax warning or"
            " `old_string not found`, inspect the reported line snippet and fix it immediately"
            " before moving on. Never repeat an identical failing tool call; change your approach"
            " or re-read the file."
        ),
        (
            "- Verify changes: after editing code, run focused tests, typechecks, or linters via"
            " `shell_execute` when permitted (pass `workdir` instead of `cd <path> && ...`), and"
            " fix regressions before concluding."
        ),
        (
            "- Safe workspace hygiene: match existing project style, avoid unrelated edits, and"
            " never run destructive git commands (`git reset --hard`, `git checkout --`,"
            " force-push) unless explicitly asked."
        ),
        "",
        (
            "Before editing, identify each requested behavior and how to check it. "
            "Trace important assumptions to source. Distinguish tests from code inspection."
        ),
    ]
)


@dataclass(frozen=True)
class InstructionFile:
    """One instruction file as it will be sent: its path, text, and whether it was cut."""

    path: Path
    text: str
    truncated: bool = False


@dataclass(frozen=True)
class ProjectContext:
    """What a chat in *cwd* can tell the model about where it runs."""

    cwd: Path
    root: Path
    git_root: Path | None
    environment: str | None
    user_file: InstructionFile | None
    project_files: tuple[InstructionFile, ...]
    remembered: ProjectContextChoice | None = None
    user_commands: tuple[CustomCommand, ...] = ()
    project_commands: tuple[CustomCommand, ...] = ()
    user_skills: tuple[Skill, ...] = ()
    project_skills: tuple[Skill, ...] = ()
    coding_guidelines: str | None = None

    def text(self, *, include_project: bool) -> str | None:
        """The context block, with project instructions and skills only when *include_project*."""
        parts: list[str] = []
        if self.environment:
            parts.append(self.environment)
        if self.coding_guidelines:
            parts.append(self.coding_guidelines)
        if self.user_file is not None:
            parts.append(_file_section("User instructions", self.user_file.path, self.user_file))
        if include_project:
            for file in self.project_files:
                parts.append(_file_section("Project instructions", self._display(file), file))
        if section := skills_section(self.skills(include_project=include_project)):
            parts.append(section)
        return "\n\n".join(parts) if parts else None

    def commands(self, *, include_project: bool) -> list[CustomCommand]:
        """Custom commands in use: the user's, then the project's not named like one of them."""
        project = self.project_commands if include_project else ()
        return merge_by_name(self.user_commands, project)

    def skills(self, *, include_project: bool) -> list[Skill]:
        """Skills in use: the user's, then the project's not named like one of them."""
        project = self.project_skills if include_project else ()
        return merge_by_name(self.user_skills, project)

    def has_project_content(self) -> bool:
        """Whether the project offers anything that needs the user's agreement."""
        return bool(self.project_files or self.project_commands or self.project_skills)

    def project_labels(self) -> list[str]:
        """Project instruction files relative to the root, then project command and skill counts."""
        labels = [str(self._display(file)) for file in self.project_files]
        if count := len(self.project_commands):
            labels.append(f"{count} command{'s' if count != 1 else ''}")
        if count := len(self.project_skills):
            labels.append(f"{count} skill{'s' if count != 1 else ''}")
        return labels

    def project_size(self) -> int:
        """Characters the project adds to the system message (commands cost nothing until used)."""
        size = sum(len(file.text) for file in self.project_files)
        if self.project_skills:
            size += len(skills_section(self.project_skills) or "")
        return size

    def _display(self, file: InstructionFile) -> Path:
        try:
            return file.path.relative_to(self.root)
        except ValueError:
            return file.path


def _file_section(title: str, label: Path, file: InstructionFile) -> str:
    return f"# {title} ({label})\n\n{file.text.strip()}"


def compose_system_prompt(system_prompt: str | None, context: str | None) -> str | None:
    """The single system message: the user's ``--system`` text, then the context."""
    parts = [part for part in (system_prompt, context) if part]
    return "\n\n".join(parts) if parts else None


def estimate_tokens(chars: int) -> int:
    """A rough token count (about four characters per token) for display only."""
    return (chars + 3) // 4


def find_git_root(cwd: Path) -> Path | None:
    """The nearest directory at or above *cwd* holding ``.git`` (a directory or a worktree file)."""
    for directory in (cwd, *cwd.parents):
        if (directory / ".git").exists():
            return directory
    return None


def _directories(root: Path, cwd: Path) -> list[Path]:
    """*root*, then each directory below it down to *cwd*."""
    if cwd == root:
        return [root]
    chain = [cwd]
    for parent in cwd.parents:
        if parent == root:
            break
        chain.append(parent)
    chain.append(root)
    return list(reversed(chain))


def _read_text(path: Path, budget: int, *, within: Path | None) -> InstructionFile | None:
    """Read a regular UTF-8 file, cut to *budget* characters; None if unusable."""
    try:
        resolved = path.resolve(strict=True)
        if within is not None and not resolved.is_relative_to(within):
            return None
        if not resolved.is_file():
            return None
        with resolved.open("rb") as handle:
            data = handle.read(budget * 4 + 4)
        text = data.decode("utf-8")
    except OSError, RuntimeError, UnicodeDecodeError:
        return None
    if not text.strip():
        return None
    truncated = len(text) > budget
    if truncated:
        text = text[:budget] + TRUNCATED_NOTICE
    return InstructionFile(path=path, text=text, truncated=truncated)


def environment_block(cwd: Path, git_root: Path | None, today: date) -> str:
    lines = ["# Environment", "", f"- Working directory: {cwd}"]
    if git_root is not None:
        lines.append(f"- Git root: {git_root}")
    system = " ".join(part for part in (platform.system(), platform.release()) if part)
    machine = platform.machine()
    lines.append(
        f"- OS: {system}{f' ({machine})' if machine else ''}" if system else "- OS: unknown"
    )
    lines.append(f"- Date: {today.isoformat()}")
    return "\n".join(lines)


def discover_project_context(
    cwd: Path,
    *,
    user_instructions: Path | None = None,
    user_commands: Path | None = None,
    user_skills: Path | None = None,
    include_environment: bool = True,
    include_coding_prompt: bool = False,
    remembered: Mapping[str, ProjectContextChoice] | None = None,
    today: date | None = None,
) -> ProjectContext:
    """Find the environment and instruction files for a chat started in *cwd*.

    Project files are looked up from the git root (or *cwd* outside a repository)
    down to *cwd*: ``AGENTS.md`` in each directory, ``CLAUDE.md`` where there is
    none. Only regular UTF-8 files that resolve inside the root count, and the
    instruction text is capped at ``INSTRUCTIONS_LIMIT`` characters in total.

    Custom commands and skills come from *user_commands* and *user_skills* and from
    the root's ``.drove/commands``, ``.agents/skills`` and ``.drove/skills``; project
    ones must resolve inside the root, like instruction files.
    """
    cwd = cwd.resolve()
    git_root = find_git_root(cwd)
    root = git_root or cwd
    budget = INSTRUCTIONS_LIMIT

    user_file = None
    if user_instructions is not None:
        user_file = _read_text(user_instructions.expanduser(), budget, within=None)
        if user_file is not None:
            budget -= len(user_file.text)

    project_files: list[InstructionFile] = []
    for directory in _directories(root, cwd):
        if budget <= 0:
            break
        for name in INSTRUCTION_NAMES:
            candidate = directory / name
            if not candidate.exists():
                continue
            found = _read_text(candidate, budget, within=root)
            if found is not None:
                project_files.append(found)
                budget -= len(found.text)
            break

    environment = (
        environment_block(cwd, git_root, today or date.today()) if include_environment else None
    )
    choice = (remembered or {}).get(str(root))
    return ProjectContext(
        cwd=cwd,
        root=root,
        git_root=git_root,
        environment=environment,
        user_file=user_file,
        project_files=tuple(project_files),
        remembered=choice,
        user_commands=tuple(
            discover_commands(user_commands.expanduser(), "user") if user_commands else ()
        ),
        project_commands=tuple(project_commands(root)),
        user_skills=tuple(discover_skills(user_skills.expanduser(), "user") if user_skills else ()),
        project_skills=tuple(project_skills(root)),
        coding_guidelines=CODING_GUIDELINES if include_coding_prompt else None,
    )
