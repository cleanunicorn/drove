"""Find in conversation: the one-row find bar and its transcript search for drove chat."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.message import Message as TextualMessage
from textual.widget import Widget
from textual.widgets import Input, Label

from drove.tui.widgets import Message, ToolCallEntry, Transcript

FindPart = Literal["text", "thinking", "tool"]
FIND_CURRENT = "find-current"


@dataclass(frozen=True, eq=False)
class FindMatch:
    """One matching part of a transcript message: its text, its thinking, or a tool call."""

    message: Message
    part: FindPart
    entry: ToolCallEntry | None = None

    def same_as(self, other: FindMatch | None) -> bool:
        return (
            other is not None
            and other.message is self.message
            and other.part == self.part
            and other.entry is self.entry
        )


def find_matches(transcript: Widget, query: str) -> list[FindMatch]:
    """Every message part containing *query* (case-insensitive), oldest first.

    Searches user messages, replies, errors and notes, reasoning, and each tool call's
    name, arguments, diff and result. A part counts once however often it matches.
    """
    needle = query.casefold()
    if not needle.strip():
        return []
    matches: list[FindMatch] = []
    for message in transcript.children:
        if not isinstance(message, Message):
            continue
        if needle in message.source_text.casefold():
            matches.append(FindMatch(message, "text"))
        if needle in message.thinking.casefold():
            matches.append(FindMatch(message, "thinking"))
        for entry in message.query(ToolCallEntry):
            if needle in entry.search_text().casefold():
                matches.append(FindMatch(message, "tool", entry))
    return matches


class FindInput(Input):
    """The query field: Enter/F3 older, Shift+Enter/Shift+F3 newer, Esc closes."""

    BINDINGS = [
        Binding("enter", "step(-1)", "Older match", priority=True, show=False),
        Binding("f3", "step(-1)", "Older match", show=False),
        Binding("shift+enter", "step(1)", "Newer match", priority=True, show=False),
        Binding("shift+f3", "step(1)", "Newer match", show=False),
        Binding("escape", "close", "Close find", show=False),
    ]

    def action_step(self, direction: int) -> None:
        bar = self.parent
        if isinstance(bar, FindBar):
            bar.step(direction)

    def action_close(self) -> None:
        bar = self.parent
        if isinstance(bar, FindBar):
            bar.close()


class FindBar(Horizontal):
    """One-row find bar: a query field and an `i/n` counter, hidden until Ctrl+F."""

    class Closed(TextualMessage):
        """The bar closed; the app returns focus to the composer (or a pending approval)."""

    def __init__(self) -> None:
        super().__init__(id="find-bar")
        self._matches: list[FindMatch] = []
        self._current: FindMatch | None = None

    def compose(self) -> ComposeResult:
        yield Label("find ", id="find-glyph", markup=False)
        yield FindInput(placeholder="Find in conversation…", id="find-input", compact=True)
        yield Label("", id="find-count", markup=False)

    @property
    def is_open(self) -> bool:
        return self.has_class("visible")

    @property
    def matches(self) -> list[FindMatch]:
        return list(self._matches)

    @property
    def current(self) -> FindMatch | None:
        return self._current

    def open(self) -> None:
        """Show and focus the bar; a query kept from last time is selected and searched again."""
        self.add_class("visible")
        field = self.query_one(FindInput)
        field.focus()
        field.select_all()
        if field.value:
            self._search(field.value)

    def close(self) -> None:
        self._set_current(None)
        self._matches = []
        self.remove_class("visible")
        self.post_message(self.Closed())

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        if self.is_open:
            self._search(event.value)

    def _transcript(self) -> Transcript:
        return self.app.query_one(Transcript)

    def _search(self, query: str) -> None:
        """Search as the query changes: keep the current match if it still matches, else
        start from the newest one."""
        self._matches = find_matches(self._transcript(), query)
        kept = next((m for m in self._matches if m.same_as(self._current)), None)
        self._show(kept or (self._matches[-1] if self._matches else None))

    def step(self, direction: int) -> None:
        """Move to the next older (-1) or newer (+1) match, wrapping at either end."""
        self._matches = find_matches(self._transcript(), self.query_one(FindInput).value)
        if not self._matches:
            self._show(None)
            return
        index = next((i for i, m in enumerate(self._matches) if m.same_as(self._current)), None)
        if index is None:
            self._show(self._matches[-1])
        else:
            self._show(self._matches[(index + direction) % len(self._matches)])

    def _set_current(self, match: FindMatch | None) -> None:
        previous, self._current = self._current, match
        if previous is not None and (match is None or previous.message is not match.message):
            previous.message.remove_class(FIND_CURRENT)
        if match is not None:
            match.message.add_class(FIND_CURRENT)

    def _show(self, match: FindMatch | None) -> None:
        self._set_current(match)
        self._update_count()
        if match is None:
            return
        target: Widget = match.message
        if match.part == "thinking":
            target = match.message.reveal_thinking() or target
        elif match.entry is not None:
            match.entry.unfold()
            target = match.entry
        # An expanded section has no layout yet: scroll once it does.
        self.call_after_refresh(self._reveal, target)

    def _reveal(self, target: Widget) -> None:
        if not target.is_mounted:
            return
        transcript = self._transcript()
        transcript.release_anchor()
        transcript.scroll_to_widget(target, animate=False, top=True, immediate=True)

    def _update_count(self) -> None:
        count = self.query_one("#find-count", Label)
        query = self.query_one(FindInput).value
        empty = bool(query.strip()) and not self._matches
        count.set_class(empty, "-empty")
        if not query.strip():
            count.update("")
        elif empty:
            count.update("no matches")
        else:
            index = next((i for i, m in enumerate(self._matches) if m.same_as(self._current)), None)
            shown = "–" if index is None else str(index + 1)
            count.update(f"{shown}/{len(self._matches)}")
