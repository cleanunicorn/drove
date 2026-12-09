"""Custom slash commands and skills for ``drove chat``.

A custom command is a Markdown file whose stem becomes ``/name``; using it sends
the file's text with ``$ARGUMENTS`` replaced by what follows the command. A skill
is a directory holding ``SKILL.md`` (Agent Skills format: front matter with
``name`` and ``description``); the model is told each skill's name, description
and path in one line and reads the file itself when the skill is relevant.

Discovery happens once, before the chat starts, alongside the project context.
Project commands and skills come from the repository and are untrusted input:
they must resolve inside the project root, and the chat offers them only when
project instructions are loaded. Command files are read again at use time, so
edits apply without restarting the chat.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

Source = Literal["user", "project"]

#: Names usable as ``/name``: lowercase letters, digits, ``-`` and ``_``.
NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
#: Bytes of a command file sent to the model, matching the instructions cap.
COMMAND_LIMIT = 64 * 1024
#: Bytes read from a ``SKILL.md`` to find its front matter.
SKILL_HEADER_LIMIT = 16 * 1024
#: Characters of a description kept, the Agent Skills format's own maximum.
DESCRIPTION_LIMIT = 1024
#: Characters of a description shown in autocomplete.
AUTOCOMPLETE_DESCRIPTION_LIMIT = 100
#: Skills listed per directory, so a huge folder cannot flood the system prompt.
MAX_SKILLS = 100
SKILL_FILE = "SKILL.md"
ARGUMENTS = "$ARGUMENTS"

PROJECT_COMMAND_DIRS = (Path(".drove") / "commands",)
PROJECT_SKILL_DIRS = (Path(".agents") / "skills", Path(".drove") / "skills")


@dataclass(frozen=True)
class CustomCommand:
    """A Markdown file used as ``/name``."""

    name: str
    path: Path
    description: str
    source: Source
    within: Path | None = None  # project files must still resolve inside this at use time


@dataclass(frozen=True)
class Skill:
    """A ``SKILL.md`` the model reads when the skill is relevant."""

    name: str
    description: str
    path: Path  # resolved SKILL.md
    source: Source

    @property
    def directory(self) -> Path:
        return self.path.parent


def valid_name(name: str) -> bool:
    return NAME_PATTERN.fullmatch(name) is not None


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split ``---`` front matter from *text*: simple ``key: value`` pairs and the body.

    Values may be quoted, or continue on indented lines (YAML block scalars such
    as ``description: >``), which are joined with spaces. Text without front
    matter is returned unchanged with no fields.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text
    fields: dict[str, str] = {}
    key: str | None = None
    for index, line in enumerate(lines[1:], start=1):
        stripped = line.strip()
        if stripped == "---":
            body = "".join(lines[index + 1 :])
            return {k: _unquote(v) for k, v in fields.items()}, body.lstrip("\r\n")
        if line[:1] in {" ", "\t"} and key is not None:
            fields[key] = f"{fields[key]} {stripped}".strip()
            continue
        name, sep, value = line.partition(":")
        if sep and name.strip() and not name.startswith("#"):
            key = name.strip()
            value = value.strip()
            fields[key] = "" if value in {">", "|", ">-", "|-"} else value
        else:
            key = None
    return {}, text  # no closing delimiter: not front matter


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def one_line(text: str, limit: int = DESCRIPTION_LIMIT) -> str:
    """Collapse whitespace and cut to *limit* characters with an ellipsis."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _read(path: Path, limit: int, within: Path | None) -> str | None:
    """A regular UTF-8 file cut to *limit* bytes, or None if unusable or outside *within*."""
    try:
        resolved = path.resolve(strict=True)
        if within is not None and not resolved.is_relative_to(within):
            return None
        if not resolved.is_file():
            return None
        with resolved.open("rb") as handle:
            data = handle.read(limit)
        return data.decode("utf-8", errors="ignore")
    except OSError, RuntimeError:
        return None


def _children(directory: Path, within: Path | None) -> list[Path]:
    try:
        resolved = directory.resolve(strict=True)
        if within is not None and not resolved.is_relative_to(within):
            return []
        return sorted(resolved.iterdir())
    except OSError, RuntimeError:
        return []


def discover_commands(
    directory: Path, source: Source, *, within: Path | None = None
) -> list[CustomCommand]:
    """Every ``*.md`` in *directory* with a valid stem, sorted by name."""
    commands: list[CustomCommand] = []
    for path in _children(directory, within):
        if path.suffix != ".md":
            continue
        if not valid_name(path.stem):
            logger.info("Ignored command %s: names use a-z, 0-9, - and _", path)
            continue
        text = _read(path, SKILL_HEADER_LIMIT, within)
        if text is None:
            continue
        fields, _ = parse_front_matter(text)
        commands.append(
            CustomCommand(
                name=path.stem,
                path=path,
                description=one_line(fields.get("description", "")),
                source=source,
                within=within,
            )
        )
    return commands


def discover_skills(directory: Path, source: Source, *, within: Path | None = None) -> list[Skill]:
    """Every ``<dir>/SKILL.md`` in *directory* with a valid ``name`` and a ``description``."""
    skills: list[Skill] = []
    for child in _children(directory, within):
        if len(skills) >= MAX_SKILLS:
            logger.info("Listed the first %d skills in %s", MAX_SKILLS, directory)
            break
        skill_file = child / SKILL_FILE
        text = _read(skill_file, SKILL_HEADER_LIMIT, within)
        if text is None:
            continue
        fields, _ = parse_front_matter(text)
        name, description = fields.get("name", "").strip(), one_line(fields.get("description", ""))
        if not valid_name(name) or not description:
            logger.info(
                "Ignored skill %s: front matter needs a valid name and a description", child
            )
            continue
        skills.append(Skill(name, description, skill_file.resolve(), source))
    return skills


def project_commands(root: Path) -> list[CustomCommand]:
    return _first_by_name(
        cmd
        for rel in PROJECT_COMMAND_DIRS
        for cmd in discover_commands(root / rel, "project", within=root)
    )


def project_skills(root: Path) -> list[Skill]:
    return _first_by_name(
        skill
        for rel in PROJECT_SKILL_DIRS
        for skill in discover_skills(root / rel, "project", within=root)
    )


def _first_by_name[T: (CustomCommand, Skill)](items: Iterable[T]) -> list[T]:
    seen: dict[str, T] = {}
    for item in items:
        seen.setdefault(item.name, item)
    return list(seen.values())


def merge_by_name[T: (CustomCommand, Skill)](user: Iterable[T], project: Iterable[T]) -> list[T]:
    """User items first; a project item with a user item's name is dropped."""
    return _first_by_name(chain(user, project))


def expand_command(command: CustomCommand, arguments: str) -> str | None:
    """The command's text to send, re-read now; None when the file is gone or empty.

    Front matter is removed. ``$ARGUMENTS`` is replaced by *arguments*; without the
    placeholder, non-empty *arguments* are appended after a blank line.
    """
    text = _read(command.path, COMMAND_LIMIT, command.within)
    if text is None:
        return None
    _, body = parse_front_matter(text)
    body = body.strip()
    if ARGUMENTS in body:
        body = body.replace(ARGUMENTS, arguments)
    elif arguments:
        body = f"{body}\n\n{arguments}" if body else arguments
    return body.strip() or None


def takes_arguments(command: CustomCommand) -> bool:
    """Whether the command's text, re-read now, uses ``$ARGUMENTS``."""
    text = _read(command.path, COMMAND_LIMIT, command.within)
    return text is not None and ARGUMENTS in parse_front_matter(text)[1]


def skill_message(skill: Skill, arguments: str) -> str:
    """The user message ``/<skill> [args]`` sends."""
    message = (
        f'Use the "{skill.name}" skill. Read its instructions at {skill.path} with read_file '
        "and follow them."
    )
    return f"{message}\n\n{arguments}" if arguments else message


def skills_section(skills: Iterable[Skill]) -> str | None:
    """The ``# Skills`` block of the system message: one line per skill."""
    lines = [f"- {skill.name}: {skill.description} ({skill.path})" for skill in skills]
    if not lines:
        return None
    intro = (
        "Skills hold instructions for specific tasks. When a task matches a skill's "
        "description, read its SKILL.md with read_file before acting, and read other files "
        "in that skill's directory only as it directs."
    )
    return "\n".join(["# Skills", "", intro, "", *lines])
