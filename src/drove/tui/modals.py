"""Modal dialogs: sessions (rename), legacy assignment, code blocks, history, info, diffs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Input, Label, OptionList
from textual.widgets.option_list import Option

from drove.sessions import (
    MAX_SESSION_NAME,
    Session,
    delete_session,
    save_session,
    validate_session_name,
)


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
            table.add_row(str(index), Text(language or "plain"), Text(preview[:150]))
        table.focus()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.dismiss(self._blocks[event.cursor_row][1])

    def action_dismiss_none(self) -> None:
        self.dismiss(None)


class ThemePicker(ModalScreen[str | None]):
    """Choose a theme, applying each highlighted one live; Esc restores the original.

    The screen behind stays undimmed and the dialog sits at the side, so the chat itself
    shows what the highlighted theme looks like.
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, themes: list[str], current: str) -> None:
        super().__init__()
        self._themes = themes
        self._original = current

    def compose(self) -> ComposeResult:
        options = [
            Option(f"{name}  (current)" if name == self._original else name, id=name)
            for name in self._themes
        ]
        with Vertical(id="theme-dialog"):
            yield Label("Theme", id="theme-title", markup=False)
            yield OptionList(*options, id="theme-list")
            yield Label("↑/↓ preview · Enter apply · Esc cancel", id="theme-hint", markup=False)

    def on_mount(self) -> None:
        options = self.query_one(OptionList)
        if self._original in self._themes:
            options.highlighted = self._themes.index(self._original)
        options.focus()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option.id is not None and event.option.id != self.app.theme:
            self.app.theme = event.option.id

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_cancel(self) -> None:
        self.app.theme = self._original
        self.dismiss(None)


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


class SessionPicker(ModalScreen[Session | None]):
    """Cross-model searchable session browser: load, rename, delete, filter by directory.

    With *cwd*, it opens on conversations started in that directory (plus older
    ones that never recorded a directory); Ctrl+T toggles all directories.
    ``renamed`` maps ``(model, id)`` to each new name given here, so the caller
    can keep its open conversation in step.
    """

    BINDINGS = [
        Binding("escape,ctrl+c", "dismiss_none", "Cancel", priority=True),
        Binding("up", "previous", "Previous", priority=True),
        Binding("down", "next", "Next", priority=True),
        Binding("enter", "select", "Load", priority=True),
        Binding("ctrl+x", "delete_selected", "Delete", priority=True),
        Binding("ctrl+r", "rename_selected", "Rename", priority=True),
        Binding("ctrl+t", "toggle_directories", "All directories", priority=True),
    ]

    def __init__(
        self,
        sessions: list[Session],
        *,
        current_model: str | None = None,
        sessions_dir: Path | None = None,
        active_session_id: str | None = None,
        cwd: str | None = None,
    ) -> None:
        super().__init__()
        self._sessions = list(sessions)
        self._visible: list[Session] = []
        self._current_model = current_model
        self._sessions_dir = sessions_dir
        self._active_session_id = active_session_id
        self._cwd = cwd
        self._all_directories = cwd is None
        self.renamed: dict[tuple[str, str], str | None] = {}
        # (model, id) of the conversation the first Ctrl+X asked about; a second Ctrl+X
        # on the same row deletes it. Any move, filter or scope change disarms it.
        self._pending_delete: tuple[str, str] | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="session-dialog"):
            yield Label("", id="session-title", classes="title", markup=False)
            yield Input(
                placeholder="Filter by name, message, model, directory or date…",
                id="session-search",
            )
            table: DataTable[Text | str] = DataTable(id="session-table", cursor_type="row")
            yield table
            yield Label("", id="session-hint", markup=False)

    def on_mount(self) -> None:
        self._show_columns()
        self.query_one("#session-search", Input).focus()

    def _show_columns(self) -> None:
        table = self.query_one("#session-table", DataTable)
        table.clear(columns=True)
        # The title is what people scan for: it comes right after the date.
        table.add_columns("Updated", "Conversation", "Model", "Turns")
        if self._all_directories:
            table.add_column("Directory")
        scope = "all directories" if self._all_directories else "this directory"
        self.query_one("#session-title", Label).update(f"Saved conversations — all models, {scope}")
        self._filter(self.query_one("#session-search", Input).value)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "session-search":
            self._filter(event.value)

    def _in_scope(self, session: Session) -> bool:
        return self._all_directories or session.cwd is None or session.cwd == self._cwd

    def _filter(self, query: str) -> None:
        needle = query.strip().casefold()
        self._pending_delete = None
        table = self.query_one("#session-table", DataTable)
        prev_key: tuple[str, str] | None = None
        if 0 <= table.cursor_row < len(self._visible):
            cur = self._visible[table.cursor_row]
            prev_key = (cur.model, cur.id)

        self._visible = [
            s
            for s in self._sessions
            if self._in_scope(s)
            and (
                not needle
                or needle in s.title.casefold()
                or needle in s.derived_title.casefold()
                or needle in s.model.casefold()
                or needle in s.updated_at.casefold()
                or needle in (s.cwd or "").casefold()
            )
        ]
        table.clear()
        for s in self._visible:
            date = s.updated_at[:16].replace("T", " ")
            # The provider path costs the title its room; the filter still matches it.
            short = s.model.rsplit("/", 1)[-1]
            model_label = f"● {short}" if s.model == self._current_model else short
            title = s.title
            if s.endpoint is None:
                title = f"{title} [legacy]"
            row: list[Text | str] = [date, Text(title), Text(model_label), str(s.message_count)]
            if self._all_directories:
                row.append(Text(_short_dir(s.cwd)))
            table.add_row(*row)

        if self._visible and prev_key is not None:
            idx = next(
                (i for i, s in enumerate(self._visible) if (s.model, s.id) == prev_key),
                0,
            )
            table.move_cursor(row=idx)
        self._update_hint()

    def _update_hint(self) -> None:
        hint = self.query_one("#session-hint", Label)
        pending = self._pending_target()
        if pending is not None:
            hint.update(f"Delete “{pending.title}”?\nCtrl+X delete · Esc keep")
            hint.add_class("-confirm")
            return
        hint.remove_class("-confirm")
        scope = ""
        if self._cwd is not None:
            scope = "Ctrl+T this dir · " if self._all_directories else "Ctrl+T all dirs · "
        if self._visible:
            # The toggle leads so it stays visible when a narrow dialog truncates the hint.
            edit = " · Ctrl+R rename · Ctrl+X delete" if self._sessions_dir is not None else ""
            text = f"{scope}Enter resume{edit} · Esc cancel"
        elif not self._all_directories and any(not self._in_scope(s) for s in self._sessions):
            text = "None from this directory · Ctrl+T show all directories · Esc cancel"
        else:
            text = "No matching conversations · Esc cancel"
        hint.update(text)

    def _pending_target(self) -> Session | None:
        target = self._selected()
        if target is None or self._pending_delete != (target.model, target.id):
            return None
        return target

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if self._pending_delete is not None and self._pending_target() is None:
            self._pending_delete = None
            self._update_hint()

    def _selected(self) -> Session | None:
        idx = self.query_one("#session-table", DataTable).cursor_row
        return self._visible[idx] if 0 <= idx < len(self._visible) else None

    def action_previous(self) -> None:
        self.query_one("#session-table", DataTable).action_cursor_up()

    def action_next(self) -> None:
        self.query_one("#session-table", DataTable).action_cursor_down()

    def action_toggle_directories(self) -> None:
        if self._cwd is None:
            return
        self._all_directories = not self._all_directories
        self._show_columns()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        idx = event.cursor_row
        if 0 <= idx < len(self._visible):
            self.dismiss(self._visible[idx])

    def action_dismiss_none(self) -> None:
        if self._pending_delete is not None:
            # Esc first takes back an armed delete; the next Esc closes the picker.
            self._pending_delete = None
            self._update_hint()
            return
        self.dismiss(None)

    def action_select(self) -> None:
        if (target := self._selected()) is not None:
            self.dismiss(target)

    def action_rename_selected(self) -> None:
        target = self._selected()
        if self._sessions_dir is None or target is None:
            return
        self._pending_delete = None
        self._update_hint()
        sessions_dir = self._sessions_dir

        def renamed(name: str | None) -> None:
            if name is None:
                return
            previous = target.name
            target.name = name or None
            try:
                # A rename is not new activity: keep the conversation's place in the list.
                save_session(sessions_dir, target, touch=False)
            except OSError, ValueError:
                target.name = previous
                self.notify("Could not rename the conversation.", severity="error")
                return
            self.renamed[(target.model, target.id)] = target.name
            self._filter(self.query_one("#session-search", Input).value)

        self.app.push_screen(RenameSession(target.name or ""), renamed)

    def action_delete_selected(self) -> None:
        if self._sessions_dir is None:
            return
        target = self._selected()
        if target is None:
            return
        if target.id == self._active_session_id and target.model == self._current_model:
            self.notify("Cannot delete the currently open conversation.", severity="warning")
            return
        if self._pending_delete != (target.model, target.id):
            # Deleting removes the file for good: name the target and ask once more.
            self._pending_delete = (target.model, target.id)
            self._update_hint()
            return
        self._pending_delete = None
        try:
            delete_session(self._sessions_dir, target)
        except OSError, ValueError:
            self._update_hint()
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


class RenameSession(ModalScreen[str | None]):
    """Edit a conversation's name; an empty name restores the derived title."""

    BINDINGS = [Binding("escape", "cancel", "Cancel", priority=True)]

    def __init__(self, name: str) -> None:
        super().__init__()
        self._initial = name

    def compose(self) -> ComposeResult:
        with Vertical(id="rename-session-dialog"):
            yield Label("Rename conversation", classes="title", markup=False)
            yield Input(
                self._initial,
                placeholder="Name (empty uses the first message)",
                id="rename-session-input",
                max_length=MAX_SESSION_NAME,
            )
            yield Label("Enter save · Esc cancel", id="rename-session-hint", markup=False)

    def on_mount(self) -> None:
        self.query_one("#rename-session-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        try:
            name = validate_session_name(event.value)
        except ValueError as exc:
            self.notify(str(exc), severity="warning")
            return
        self.dismiss(name)

    def action_cancel(self) -> None:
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

    BINDINGS = [Binding("escape,enter,f2", "close", "Close")]

    def __init__(
        self,
        details: str | Callable[[], str | Content],
        *,
        title: str = "Chat info",
        classes: str | None = None,
        plan_view: bool = False,
        plan_mode: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(classes=classes)
        self.heading = title
        self.details = details
        self.plan_view = plan_view
        self.plan_mode = plan_mode

    def _text(self) -> str | Content:
        return self.details() if callable(self.details) else self.details

    def refresh_details(self) -> None:
        for label in self.query("#details-content").results(Label):
            label.update(self._text())

    def compose(self) -> ComposeResult:
        with Vertical(id="details-dialog"):
            yield Label(self.heading, id="details-title")
            with ScrollableContainer(id="details-scroll"):
                yield Label(self._text(), id="details-content", markup=False)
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
