"""Conversation-only editor rules and dialog state for chat tool approvals."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from drove.tool_policy import (
    ASKS_WITH,
    READ_TOOLS,
    TERMINAL,
    TOOL_CATEGORIES,
    Access,
    Grant,
    PolicyContext,
    canonical_origin,
    tool_access,
)

TOOLS = (
    ("Read file", "read_file"),
    ("List files", "list_files"),
    ("Search files", "search_files"),
    ("Explore codebase", "explore_codebase"),
    ("Write file", "write_file"),
    ("Edit file", "edit_file"),
    ("Shell command", "shell_execute"),
    ("Fetch URL", "fetch_url"),
)
TOOL_LABELS = dict((value, label) for label, value in TOOLS)
ALLOW_ALL_LABEL = "Allow all tools"
CATEGORY_LABELS = {
    "read_files": "Read files",
    "edit_files": "Edit files",
    "shell_execute": "Shell commands",
    TERMINAL: "Interactive shell",
    "fetch_url": "Web pages",
}


@dataclass(frozen=True)
class Permissions:
    """What the editor applies. *save* also makes it the default for new conversations."""

    rules: frozenset[Grant]
    allow_all: bool
    access: Mapping[str, Access] = field(default_factory=dict)
    save: bool = False


def access_choices(key: str) -> tuple[tuple[Access, str], ...]:
    """The choices the editor offers for a tool or category, the default first."""
    follow = "Follow Allow all" if key in TOOL_CATEGORIES else "Follow category"
    choices: list[tuple[Access, str]] = [("default", follow), ("allow", "Allow")]
    if key == TERMINAL:
        choices.append(("once", "Ask once per shell"))
    return (*choices, ("ask", "Ask every time"))


def parse_access(data: Any) -> dict[str, Access]:
    """Validate chosen access levels, dropping those that only follow the next level up."""
    if not isinstance(data, dict):
        raise ValueError("Invalid permission setting.")
    chosen: dict[str, Access] = {}
    keys = {*TOOL_CATEGORIES, *(tool for tools in TOOL_CATEGORIES.values() for tool in tools)}
    for key, value in data.items():
        offered: dict[Any, Access] = (
            {access: access for access, _ in access_choices(key)} if key in keys else {}
        )
        if not isinstance(value, str) or value not in offered:
            raise ValueError("Invalid permission setting.")
        if value != "default":
            chosen[key] = offered[value]
    return chosen


def access_summary(allow_all: bool, access: Mapping[str, Access]) -> str:
    """What the status line says beyond the standard checks, or "" when there is nothing."""
    ctx = PolicyContext(Path(), False, allow_all=allow_all, access=access)

    def named(allowed: bool) -> str:
        names = []
        for key, tools in TOOL_CATEGORIES.items():
            found = [t for t in tools or (key,) if (tool_access(t, ctx) == "allow") == allowed]
            if len(found) == len(tools or (key,)):
                names.append(CATEGORY_LABELS[key])
            else:
                names.extend(TOOL_LABELS[t] for t in found)
        return ", ".join(names)

    if ctx.allow_all:
        asking = named(False)
        return f"Allow all tools except {asking}" if asking else ALLOW_ALL_LABEL
    allowed = named(True)
    return f"Allow {allowed}" if allowed else ""


def make_rule(tool: str, scope: str, cwd: Path, internal: bool = False) -> Grant:
    """Validate readable editor fields, without parsing serialized configuration tokens."""
    if tool not in TOOL_LABELS or not scope.strip():
        raise ValueError("Choose a tool and enter its scope.")
    if tool == "fetch_url":
        origin = canonical_origin(scope.strip())
        if origin is None:
            raise ValueError("Enter an http or https origin, for example https://example.com:443.")
        return Grant(tool, origin=origin[0], internal=internal)
    if tool == "shell_execute":
        return Grant(tool, directory=str(cwd), command=scope.strip())
    try:
        directory = Path(scope.strip()).expanduser()
        if not directory.is_absolute():
            directory = cwd / directory
        directory = directory.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError("Could not resolve that directory.") from exc
    if directory.exists() and not directory.is_dir():
        raise ValueError("Enter a directory, not a file.")
    return Grant(tool, directory=str(directory))


class PermissionsModal:
    """A private draft: opening, editing, or cancelling never mutates chat policy."""

    def __init__(
        self,
        grants: frozenset[Grant],
        allow_all: bool,
        cwd: Path,
        remote: bool,
        configured: frozenset[Grant] = frozenset(),
        *,
        access: Mapping[str, Access] | None = None,
        accept_edits: bool = False,
        skip: bool = False,
        shell_trusted: bool = False,
    ) -> None:
        self._allow_all = allow_all
        self._cwd = cwd
        self._remote = remote
        self._configured = configured
        self.access = dict(access or {})
        self._accept_edits = accept_edits
        self._skip = skip
        self._shell_trusted = shell_trusted
        self.rules = sorted(grants, key=self._row)

    def _standard(self, category: str) -> str:
        """What a category does when nothing else is chosen and Allow all is off."""
        match category:
            case "read_files" if self._remote:
                return "asks every time, the model is remote"
            case "read_files":
                return "asks outside the working directory"
            case "edit_files" if self._accept_edits and not self._remote:
                return "asks outside the working directory"
            case "shell_execute":
                return "asks for each new command"
            case "fetch_url":
                return "asks for each new site"
            case "terminal" if self._shell_trusted:
                return "allowed until this shell closes"
        return "asks every time"

    def settings(self) -> list[dict[str, Any]]:
        """Categories, each followed by its tools, as the Go client shows them."""
        rows = []
        for category, tools in TOOL_CATEGORIES.items():
            for key in (category, *tools):
                rows.append(
                    {
                        "ID": key,
                        "Label": TOOL_LABELS[key] if key in tools else CATEGORY_LABELS[key],
                        "Parent": category if key in tools else "",
                        "Value": self.access.get(key, "default"),
                        "Standard": self._standard(category),
                        "AsksWith": list(ASKS_WITH.get(key, ())),
                        "Approved": key == TERMINAL and self._shell_trusted,
                        "NoRules": key == TERMINAL or (self._remote and category == "read_files"),
                        "Choices": [
                            {"ID": access, "Label": label} for access, label in access_choices(key)
                        ],
                    }
                )
        return rows

    def _row(self, grant: Grant) -> str:
        scope = (
            f"{grant.command!r} in {grant.directory}"
            if grant.command is not None
            else grant.directory or grant.origin or ""
        )
        if grant.internal:
            scope += " (including private addresses)"
        lifetime = "saved default" if grant in self._configured else "this conversation"
        inactive = (
            " — inactive: remote reads always ask"
            if self._remote and grant.tool in READ_TOOLS
            else ""
        )
        label = TOOL_LABELS.get(grant.tool, grant.tool)
        return f"{label} · {scope} · {lifetime}{inactive}"
