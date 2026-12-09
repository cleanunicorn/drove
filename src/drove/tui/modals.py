"""Modal dialogs: sessions, legacy assignment, code blocks, history, info, and diffs."""

from __future__ import annotations

from pathlib import Path

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Input, Label, OptionList
from textual.widgets.option_list import Option

from drove.sessions import Session, delete_session


class CodePicker(ModalScreen[str | None]):
    """Choose parsed code from the current raw source, including unfinished fences."""

    BINDINGS = [Binding("escape", "dismiss_none", "Cancel")]

    def __init__(self, blocks: list[tuple[str, str]]) -> None:
        super().__init__()
        self._blocks = blocks

    def compose(self) -> ComposeResult:
        with Vertical(id="code-dialog"):
            yield Label("Copy code block", id="code-title", markup=False)
            yield DataTable(id="code-table", cursor_type="row")
            yield Label("↑/↓ choose · Enter copy · Esc cancel", id="code-hint", markup=False)

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_columns("#", "Language", "Preview")
        for index, (language, code) in enumerate(self._blocks, 1):
            preview = code.splitlines()[0] if code else "(empty)"
            table.add_row(str(index), Text(language or "plain"), Text(preview[:70]))
        table.focus()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.dismiss(self._blocks[event.cursor_row][1])

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


class SessionPicker(ModalScreen[Session | None]):
    """Cross-model searchable session browser with keyboard navigation and deletion."""

    BINDINGS = [
        Binding("escape,ctrl+c", "dismiss_none", "Cancel", priority=True),
        Binding("up", "previous", "Previous", priority=True),
        Binding("down", "next", "Next", priority=True),
        Binding("enter", "select", "Load", priority=True),
        Binding("ctrl+x", "delete_selected", "Delete", priority=True),
    ]

    def __init__(
        self,
        sessions: list[Session],
        *,
        current_model: str | None = None,
        sessions_dir: Path | None = None,
        active_session_id: str | None = None,
    ) -> None:
        super().__init__()
        self._sessions = list(sessions)
        self._visible: list[Session] = []
        self._current_model = current_model
        self._sessions_dir = sessions_dir
        self._active_session_id = active_session_id

    def compose(self) -> ComposeResult:
        with Vertical(id="session-dialog"):
            yield Label("Saved conversations — all models", classes="title", markup=False)
            yield Input(placeholder="Filter by message, model, or date…", id="session-search")
            table: DataTable[Text | str] = DataTable(id="session-table", cursor_type="row")
            yield table
            yield Label("", id="session-hint", markup=False)

    def on_mount(self) -> None:
        table = self.query_one("#session-table", DataTable)
        table.add_columns("Updated", "Model", "Turns", "First message")
        self._filter("")
        self.query_one("#session-search", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "session-search":
            self._filter(event.value)

    def _filter(self, query: str) -> None:
        needle = query.strip().casefold()
        table = self.query_one("#session-table", DataTable)
        prev_key: tuple[str, str] | None = None
        if 0 <= table.cursor_row < len(self._visible):
            cur = self._visible[table.cursor_row]
            prev_key = (cur.model, cur.id)

        self._visible = [
            s
            for s in self._sessions
            if not needle
            or needle in s.title.casefold()
            or needle in s.model.casefold()
            or needle in s.updated_at.casefold()
        ]
        table.clear()
        for s in self._visible:
            date = s.updated_at[:16].replace("T", " ")
            model_label = f"● {s.model}" if s.model == self._current_model else s.model
            title = s.title
            if s.endpoint is None:
                title = f"{title} [legacy]"
            table.add_row(date, Text(model_label), str(s.message_count), Text(title))

        if self._visible and prev_key is not None:
            idx = next(
                (i for i, s in enumerate(self._visible) if (s.model, s.id) == prev_key),
                0,
            )
            table.move_cursor(row=idx)
        self._update_hint()

    def _update_hint(self) -> None:
        delete_hint = " · Ctrl+X delete" if self._sessions_dir is not None else ""
        text = (
            f"↑/↓ choose · Enter resume (switches model if needed){delete_hint} · Esc cancel"
            if self._visible
            else "No matching conversations · Esc cancel"
        )
        self.query_one("#session-hint", Label).update(text)

    def action_previous(self) -> None:
        self.query_one("#session-table", DataTable).action_cursor_up()

    def action_next(self) -> None:
        self.query_one("#session-table", DataTable).action_cursor_down()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        idx = event.cursor_row
        if 0 <= idx < len(self._visible):
            self.dismiss(self._visible[idx])

    def action_dismiss_none(self) -> None:
        self.dismiss(None)

    def action_select(self) -> None:
        table = self.query_one("#session-table", DataTable)
        idx = table.cursor_row
        if 0 <= idx < len(self._visible):
            self.dismiss(self._visible[idx])

    def action_delete_selected(self) -> None:
        if self._sessions_dir is None:
            return
        table = self.query_one("#session-table", DataTable)
        idx = table.cursor_row
        if not (0 <= idx < len(self._visible)):
            return
        target = self._visible[idx]
        if target.id == self._active_session_id and target.model == self._current_model:
            self.notify("Cannot delete the currently open conversation.", severity="warning")
            return
        try:
            delete_session(self._sessions_dir, target)
        except OSError, ValueError:
            self.notify("Could not delete session file.", severity="error")
            return
        self._sessions = [
            s for s in self._sessions if not (s.id == target.id and s.model == target.model)
        ]
        query = self.query_one("#session-search", Input).value
        self._filter(query)
        if not self._sessions:
            self.dismiss(None)


def _history_preview(text: str, width: int = 100) -> str:
    """One-line preview of a sent message: lines joined with ⏎, truncated with …."""
    flat = " ⏎ ".join(line.strip() for line in text.strip().splitlines())
    return flat if len(flat) <= width else f"{flat[: width - 1]}…"


class HistorySearch(ModalScreen[str | None]):
    """Search sent messages, newest first; Enter returns the pick, Esc cancels."""

    BINDINGS = [
        Binding("escape,ctrl+c", "dismiss_none", "Cancel", priority=True),
        Binding("up", "previous", "Previous", priority=True),
        Binding("down", "next", "Next", priority=True),
        Binding("enter", "select", "Use", priority=True),
    ]

    def __init__(self, entries: list[str]) -> None:
        super().__init__()
        self._entries = list(reversed(entries))  # newest first
        self._visible: list[str] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="history-dialog"):
            yield Input(placeholder="Search sent messages…", id="history-search")
            yield OptionList(id="history-list")
            yield Label("", id="history-hint", markup=False)

    def on_mount(self) -> None:
        self._filter("")
        self.query_one("#history-search", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "history-search":
            self._filter(event.value)

    def _filter(self, query: str) -> None:
        needle = query.strip().casefold()
        self._visible = [e for e in self._entries if not needle or needle in e.casefold()]
        options = self.query_one("#history-list", OptionList)
        options.clear_options()
        options.add_options(Option(Text(_history_preview(e))) for e in self._visible)
        if self._visible:
            options.highlighted = 0
        self.query_one("#history-hint", Label).update(
            "↑/↓ choose · Enter use · Esc cancel"
            if self._visible
            else "No matching messages · Esc cancel"
        )

    def action_previous(self) -> None:
        self.query_one("#history-list", OptionList).action_cursor_up()

    def action_next(self) -> None:
        self.query_one("#history-list", OptionList).action_cursor_down()

    def action_select(self) -> None:
        index = self.query_one("#history-list", OptionList).highlighted
        if index is not None and 0 <= index < len(self._visible):
            self.dismiss(self._visible[index])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if 0 <= event.option_index < len(self._visible):
            self.dismiss(self._visible[event.option_index])

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


class LegacySessionConfirmation(ModalScreen[bool]):
    """Require an explicit destination for a conversation saved before endpoint tracking."""

    BINDINGS = [
        Binding("escape,n", "cancel", "Cancel", priority=True),
        Binding("y", "assign", "Assign and load", priority=True),
    ]

    def __init__(self, endpoint: str) -> None:
        super().__init__()
        self._endpoint = endpoint

    def compose(self) -> ComposeResult:
        with Vertical(id="legacy-session-dialog"):
            yield Label("Assign saved conversation", classes="title")
            with ScrollableContainer(id="legacy-session-explanation"):
                yield Label(
                    "This older conversation has no saved endpoint. Loading it assigns it to "
                    f"{self._endpoint}. Future messages send its history to this endpoint.",
                    markup=False,
                )
            with Horizontal(id="legacy-session-actions"):
                yield Button("Cancel · Esc", id="cancel-legacy", compact=True)
                yield Button("Assign · y", id="assign-legacy", compact=True)

    def on_mount(self) -> None:
        self.query_one("#cancel-legacy", Button).focus()

    def action_cancel(self) -> None:
        self.dismiss(False)

    def action_assign(self) -> None:
        self.dismiss(True)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(event.button.id == "assign-legacy")


class ChatDetails(ModalScreen[None]):
    """Connection and last-reply diagnostics, shown only on request."""

    BINDINGS = [Binding("escape,enter", "close", "Close")]

    def __init__(self, details: str) -> None:
        super().__init__()
        self.details = details

    def compose(self) -> ComposeResult:
        with Vertical(id="details-dialog"):
            yield Label("Chat info", id="details-title")
            with ScrollableContainer(id="details-scroll"):
                yield Label(self.details, id="details-content", markup=False)
            yield Button("Close · Esc", id="close-details", compact=True)

    def action_close(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.action_close()


class DiffViewer(ModalScreen[None]):
    """Scrollable, literal view of file changes recorded by chat snapshots (/diff)."""

    BINDINGS = [Binding("escape,enter", "close", "Close")]

    def __init__(self, title: str, diff: str) -> None:
        super().__init__()
        self.title_text = title
        self.diff = diff

    def compose(self) -> ComposeResult:
        with Vertical(id="diff-dialog"):
            yield Label(self.title_text, id="diff-title", markup=False)
            with ScrollableContainer(id="diff-scroll"):
                yield Label(self.diff, id="diff-content", markup=False)
            yield Button("Close · Esc", id="close-diff", compact=True)

    def action_close(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.action_close()
