"""Dialog state descriptors rendered by the Go chat client."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from drove.sessions import Session


@dataclass(frozen=True)
class DetailsBody:
    """Plain dialog text with an optional context-meter row marker for Go rendering."""

    text: str
    context_bar_row: int | None = None
    context_bar_percent: bool = False


class ThemePicker:
    """Choose a theme; Go previews each highlighted entry live and restores on Esc."""

    def __init__(self, themes: list[str], current: str) -> None:
        self._themes = themes
        self._original = current


def _short_dir(path: str | None) -> str:
    if path is None:
        return "—"
    try:
        home = str(Path.home())
    except RuntimeError:
        return path
    if path == home:
        return "~"
    if path.startswith(home + "/"):
        return "~" + path[len(home) :]
    return path


class SessionPicker:
    """Cross-model searchable session browser state: load, rename, delete, filter by directory."""

    def __init__(
        self,
        sessions: list[Session],
        *,
        current_model: str | None = None,
        sessions_dir: Path | None = None,
        active_session_id: str | None = None,
        cwd: str | None = None,
        rename_active: Callable[[str | None], None] | None = None,
    ) -> None:
        self._sessions = list(sessions)
        self._current_model = current_model
        self._sessions_dir = sessions_dir
        self._active_session_id = active_session_id
        self._cwd = cwd
        # Renames the open conversation itself: the copy listed here goes stale while a
        # reply runs, and saving it would drop that reply.
        self.rename_active = rename_active
        self.renamed: dict[tuple[str, str], str | None] = {}


class HistorySearch:
    """Search sent messages, newest first."""

    def __init__(self, entries: list[str]) -> None:
        self._entries = list(reversed(entries))


class RenameSession:
    """Edit a conversation's name; an empty name restores the derived title."""

    def __init__(self, name: str) -> None:
        self._initial = name


class LegacySessionConfirmation:
    """Require an explicit destination for a conversation saved before endpoint tracking."""

    def __init__(self, endpoint: str) -> None:
        self._endpoint = endpoint


class ChatDetails:
    """Connection, context, plan, and session-stats diagnostics."""

    def __init__(
        self,
        details: str | DetailsBody | Callable[[], str | DetailsBody],
        *,
        title: str = "Chat info",
        plan_view: bool = False,
        plan_mode: Callable[[], bool] | None = None,
    ) -> None:
        self.heading = title
        self.details = details
        self.plan_view = plan_view
        self.plan_mode = plan_mode

    def _text(self) -> str | DetailsBody:
        return self.details() if callable(self.details) else self.details


class DiffViewer:
    """Scrollable, literal view of file changes recorded by chat snapshots (/diff)."""

    def __init__(self, title: str, diff: str) -> None:
        self.title_text = title
        self.diff = diff
