"""Conversation-only editor rules and dialog state for chat tool approvals."""

from __future__ import annotations

from pathlib import Path

from drove.tool_policy import READ_TOOLS, Grant, canonical_origin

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
    ) -> None:
        self.rules = sorted(grants, key=lambda g: g.describe())
        self._allow_all = allow_all
        self._cwd = cwd
        self._remote = remote
        self._configured = configured

    def _row(self, grant: Grant) -> str:
        scope = (
            f"exact {grant.command!r}, cwd {grant.directory}"
            if grant.command is not None
            else grant.directory or grant.origin or ""
        )
        if grant.internal:
            scope += " (including private addresses)"
        lifetime = (
            "saved default; override this conversation"
            if grant in self._configured
            else "this conversation"
        )
        inactive = (
            " — inactive: remote reads always ask"
            if self._remote and grant.tool in READ_TOOLS
            else ""
        )
        label = TOOL_LABELS.get(grant.tool, grant.tool)
        return f"{label} | {scope} | {lifetime}{inactive}"
