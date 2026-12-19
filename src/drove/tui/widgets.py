"""Transcript, message, tool-call, queued-prompt, and input widgets for drove chat."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.cells import cell_len
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import ScrollableContainer, Vertical
from textual.content import Content
from textual.css.query import NoMatches
from textual.geometry import Region, Size
from textual.layout import DockArrangeResult
from textual.message import Message as TextualMessage
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Button, Collapsible, Label, Markdown, Static, TextArea
from textual.widgets.markdown import MarkdownStream

from drove.chat_images import ImageAttachment, dropped_image_paths
from drove.tools import USER_COMMAND_TIMEOUT
from drove.tui.modals import CodePicker
from drove.tui.pane import middle_truncate
from drove.tui.previews import (
    TOOL_DENIED,
    _markdown_parser,
    _preview_arguments,
    _truncate,
    format_tool_body,
    format_tool_target,
    read_outcome,
    shell_details,
    summarize_result,
)

#: Below this many transcript items, keep native layout even for offscreen controls.
TRANSCRIPT_WINDOW_THRESHOLD = 16
FIND_CURRENT = "find-current"

#: Seconds between redraws of an expanded running tool's full output.
LIVE_OUTPUT_INTERVAL = 0.5


def _monotonic() -> float:
    import drove.tui as _tui

    return float(_tui.time.monotonic())


class ChatInput(TextArea):
    """TextArea that sends Enter as submit and Shift+Enter as newline."""

    BINDINGS = [
        Binding("enter", "submit", "Send", priority=True, show=False),
        Binding("ctrl+r", "app.search_history", "Search sent messages", show=False),
    ]

    def action_submit(self) -> None:
        self.post_message(self.Submitted(self))

    class Submitted(TextArea.Changed):
        pass

    class NewlineInserted(TextArea.Changed):
        pass

    class ImagesPasted(TextualMessage):
        """A paste named only image files, as terminals paste dropped files."""

        def __init__(self, paths: list[Path]) -> None:
            super().__init__()
            self.paths = paths

    async def _on_paste(self, event: events.Paste) -> None:
        # Textual runs _on_paste for every class in the MRO; prevent_default skips
        # TextArea's, which would otherwise insert the paths as text.
        paths = dropped_image_paths(event.text, Path.cwd())
        if paths:
            self.post_message(self.ImagesPasted(paths))
            event.prevent_default()
            event.stop()

    def _on_key(self, event: events.Key) -> None:  # type: ignore[override]
        if event.key == "shift+enter":
            self.insert("\n")
            self.post_message(self.NewlineInserted(self))
            event.prevent_default()
            event.stop()


class ToolCollapsible(Collapsible):
    """A tool entry's fold that can open or close without scrolling itself into view.

    Collapsible scrolls into view whenever it toggles: right for Enter on one entry, but
    Ctrl+O toggles every entry at once and the transcript should keep its place.
    """

    def __init__(self, *children: Widget, **kwargs: Any) -> None:
        super().__init__(*children, **kwargs)
        # One per queued in-place toggle: rapid Ctrl+O presses queue several scrolls.
        self._skip_scrolls = 0

    def set_collapsed_in_place(self, collapsed: bool) -> None:
        if collapsed == self.collapsed:
            return
        if self.is_mounted:
            self._skip_scrolls += 1
        self.collapsed = collapsed

    def scroll_visible(self, *args: Any, **kwargs: Any) -> None:
        if self._skip_scrolls:
            self._skip_scrolls -= 1
            return
        super().scroll_visible(*args, **kwargs)


def format_duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds_left = divmod(int(seconds), 60)
    return f"{minutes}m {seconds_left:02d}s"


class ToolCallEntry(Vertical):
    """One tool call, shown while the model writes it and updated in place until it ends.

    *preparing* entries are still receiving their arguments from the model. *expanded*
    entries open with their full arguments and output; folded ones build that body only
    when first opened, so long transcripts stay cheap to mount.
    """

    def __init__(
        self,
        name: str,
        arguments: str,
        result: str | None = None,
        *,
        preparing: bool = False,
        diff: tuple[str, str] | None = None,
        expanded: bool = False,
    ) -> None:
        super().__init__(classes="tool-call")
        self.tool_name = name
        self.arguments = arguments
        self.result = result
        self.diff = diff
        self.started: float | None = None
        self.started_at: datetime | None = None
        self.ended_at: datetime | None = None
        self.duration_ms: int | None = None
        self.last_output_at: datetime | None = None
        self.expanded = expanded
        self._live_output: str | None = None
        self._live_shown = 0.0
        self._live_stale = False
        self._shown_title: Content | None = None
        self._shown_body: str | None = None
        self.set_class(expanded, "-open")
        if preparing:
            self.state = "preparing"
        elif result is None:
            self.state = "pending"
        else:
            self.state = "denied" if result == TOOL_DENIED else "finished"
        self.add_class(f"-{self.state}")

    def compose(self) -> ComposeResult:
        body = self._body_text() if self.expanded else ""
        self._shown_body = body
        yield ToolCollapsible(
            Static("", markup=False, classes="tool-timing"),
            Label(body, markup=False),
            # Collapsible forwards Content to its title renderer despite its str annotation.
            title=Content(self._title_text()),
            collapsed_symbol="+",
            expanded_symbol="−",
            collapsed=not self.expanded,
            classes="tool-call-section",
        )
        yield Label("", markup=False, classes="tool-output")

    def elapsed(self) -> int:
        if self.duration_ms is not None:
            return self.duration_ms // 1000
        return max(0, int(_monotonic() - self.started)) if self.started is not None else 0

    def run_record(self) -> dict[str, Any] | None:
        if self.started_at is None or self.ended_at is None:
            return None
        return {
            "start": self.started_at.isoformat(timespec="seconds"),
            "end": self.ended_at.isoformat(timespec="seconds"),
            "duration_ms": self.duration_ms,
            "state": self.state,
        }

    def restore_run(self, data: object) -> None:
        """Old sessions have only a result. Ignore incomplete or malformed clocks."""
        if not isinstance(data, dict):
            return
        duration = data.get("duration_ms")
        state = data.get("state")
        if type(duration) is not int or not 0 <= duration < 10**15:
            return
        if state not in ("done", "failed", "interrupted"):
            return
        try:
            start = datetime.fromisoformat(data["start"])
            end = datetime.fromisoformat(data["end"])
        except KeyError, TypeError, ValueError:
            return
        self.started_at, self.ended_at, self.duration_ms = start, end, duration
        self._set_state(state)
        if self.expanded:
            self._refresh_body()

    def _timing(self) -> str:
        if self.started_at is None:
            return ""
        end = self.ended_at
        fmt = "%Y-%m-%d %H:%M:%S" if end and end.date() != self.started_at.date() else "%H:%M:%S"
        parts = [f"Started {self.started_at.strftime(fmt)}"]
        if end and self.duration_ms is not None:
            parts.extend([f"ended {end.strftime(fmt)}", format_duration(self.duration_ms / 1000)])
        if self.tool_name == "shell_execute":
            if isinstance(self, ShellCommandEntry):
                parts.append(f"timeout {USER_COMMAND_TIMEOUT:g}s")
                parts.append("shared on next send" if self.shared else "not shared")
            else:
                parts.append(shell_details(self.arguments).removeprefix("foreground · "))
        if self.last_output_at:
            parts.append(f"last output {self.last_output_at:%H:%M:%S}")
        details = " · ".join(parts)
        return f"{details}\n$ {self.command}" if isinstance(self, ShellCommandEntry) else details

    def _row(self) -> Content:
        """Reserve room for the outcome and duration before shortening the target."""
        if not self.started_at:
            title = self._title_text()
            if self.state in {"preparing", "pending"} and self.content_size.width:
                # The changing character count must stay visible as arguments grow.
                left, sep, status = title.rpartition(" · ")
                room = self.content_size.width - 4 - cell_len(sep + status)
                title = middle_truncate(left, room) + sep + status
            return Content(title)
        start = f"{self.started_at:%H:%M:%S}  " if self.app.size.width >= 80 else ""
        duration = (
            format_duration(self.duration_ms / 1000)
            if self.duration_ms is not None
            else f"{self.elapsed()}s"
        )
        target = self._target()
        mark = {"done": "✓", "failed": "✗", "running": "⟳"}.get(self.state, "⊘")
        name = {
            "shell_execute": "Run",
            "read_file": "Read",
            "write_file": "Edit",
            "edit_file": "Edit",
            "list_files": "List",
            "search_files": "Find",
            "todo_write": "Plan",
        }.get(self.tool_name, self.tool_name)
        outcome = {
            "running": "running",
            "interrupted": "stopped",
            "stopped": "stopped",
            "failed": "failed",
            "done": "ok",
        }.get(self.state, "")
        if isinstance(self, ShellCommandEntry):
            name = "!" if self.shared else "!!"
            if self.result:
                outcome = "timeout" if self.result.startswith("timed out") else self.result
            if not self.shared:
                outcome += " · not shared"
        elif self.tool_name == "shell_execute":
            if target.endswith(" [bg]"):
                duration = "launch " + duration
            # Partial output from an interrupted command can itself contain
            # "Return code:". Only completed runs have a status trailer.
            if self.state in {"done", "failed"} and self.result:
                _, separator, code = self.result.rpartition("\nReturn code: ")
                if separator and code.strip().removeprefix("-").isdigit():
                    outcome = f"exit {code.strip()}"
                elif self.result.startswith("Error: command timed out"):
                    outcome = "timeout"
        elif self.state == "done" and self.diff:
            outcome = self.diff[0]
            target = target.removesuffix(f" ({outcome})")
        elif self.state == "done" and self.tool_name == "read_file":
            outcome = read_outcome(self.result or "")
        prefix = f"{start}{mark} {name:<4}  "
        suffix = f" {outcome}  {duration:>6}"
        # The fold glyph and the left inset use four cells.
        room = self.content_size.width - 4 - cell_len(prefix) - cell_len(suffix)
        if room < 4:
            prefix = f"{mark} "
            room = self.content_size.width - 4 - cell_len(prefix) - cell_len(suffix)
        target = middle_truncate(target, room)
        style = {"failed": "$text-error", "done": "$text-success", "running": "$text-accent"}.get(
            self.state, "$text-warning"
        )
        return (
            Content(prefix)
            .stylize("$text-muted")
            .stylize("bold " + style, prefix.index(mark), prefix.index(mark) + 1)
            + Content(target + " " * max(0, room - cell_len(target))).stylize("$foreground")
            + Content(suffix)
            .stylize(style, 0, 1 + len(outcome))
            .stylize("$foreground", 1 + len(outcome))
        )

    def on_resize(self) -> None:
        if self.started_at or self.state in {"preparing", "pending"}:
            self.refresh_title()

    def _target(self) -> str:
        if self.state == "preparing":
            return _preview_arguments(self.arguments)
        stat = self.diff[0] if self.diff is not None else None
        return format_tool_target(self.tool_name, self.arguments, diff_stat=stat)

    def _title_text(self) -> str:
        name = self.tool_name
        target = self._target()
        spaced = f"  {target}" if target else ""
        if self.state == "preparing":
            return f"⋯ {name}{spaced} · preparing {len(self.arguments):,} chars"
        if self.state == "pending":
            return f"? {name}{spaced} · pending"
        if self.state == "running":
            return f"⟳ {name}{spaced} · running {self.elapsed()}s"
        if self.state == "denied":
            return f"⊘ {name} denied{spaced}"
        if self.state == "stopped":
            return f"⊘ {name} not run{spaced}"
        if self.state == "interrupted":
            return f"⊘ {name} stopped{spaced}"
        stat = self.diff[0] if self.diff is not None else None
        preview = summarize_result(name, self.result or "", diff_stat=stat)
        mark = {"done": "✓ ", "failed": "✗ "}.get(self.state, "⚙ ")
        failed = " failed" if self.state == "failed" else ""
        return f"{mark}{name}{failed}{spaced} → {preview}"

    def _body_text(self) -> str:
        # A plain shell invocation reads like a terminal. Keep raw arguments
        # for approvals, incomplete calls and anything with extra options.
        if self.tool_name == "shell_execute" and self.started_at and not self.diff:
            try:
                args = json.loads(self.arguments)
            except ValueError:
                args = None
            if isinstance(args, dict) and len(args) == 1 and isinstance(args.get("command"), str):
                command = f"$ {args['command']}"
                output = self.result if self.result is not None else self._live_output
                return f"{command}\n{output}" if output else command
        return format_tool_body(
            self.arguments, self.result, diff=self.diff, output=self._live_output
        )

    def _set_state(self, state: str) -> None:
        self.remove_class(f"-{self.state}")
        self.state = state
        self.add_class(f"-{state}")
        self.refresh_title()

    def set_diff(self, diff: tuple[str, str] | None) -> None:
        self.diff = diff
        self.refresh_title()
        if self.expanded:
            self._refresh_body()

    def set_expanded(self, expanded: bool) -> None:
        """Show the full arguments and output, or fold them under the title."""
        if not self.is_mounted:
            self.expanded = expanded
            self.set_class(expanded, "-open")
            return
        self.query_one(ToolCollapsible).set_collapsed_in_place(not expanded)

    def refresh_title(self) -> None:
        if not self.is_mounted:
            return
        if self.started_at:
            self.query_one(".tool-timing", Static).update(self._timing())
            self.add_class("-timed")
        text = self._row()
        if text == self._shown_title:
            return
        self._shown_title = text
        self.query_one("CollapsibleTitle").tooltip = Content(self._title_text())
        self.query_one(Collapsible).title = text  # type: ignore[assignment]

    def _refresh_body(self) -> None:
        if not self.is_mounted:
            return
        text = self._body_text()
        if text == self._shown_body:
            return
        self._shown_body = text
        self.query_one(".tool-call-section Label", Label).update(text)

    def follow_arguments(self) -> None:
        """Redraw the title, and the arguments when expanded, as the model writes them."""
        self.refresh_title()
        if self.expanded:
            self._refresh_body()

    def on_collapsible_expanded(self, event: Collapsible.Expanded) -> None:
        event.stop()
        self.expanded = True
        self.add_class("-open")
        self._live_stale = False
        self._refresh_body()

    def on_collapsible_collapsed(self, event: Collapsible.Collapsed) -> None:
        event.stop()
        self.expanded = False
        self.remove_class("-open")

    def search_text(self) -> str:
        """The raw text find searches: tool name, arguments, diff, and result."""
        diff = self.diff[1] if self.diff is not None else ""
        return "\n".join((self.tool_name, self.arguments, diff, self.result or ""))

    def unfold(self) -> None:
        """Unfold the arguments and result, as find does when a match is inside them."""
        if self.is_mounted:
            self.query_one(Collapsible).collapsed = False

    def ready(self) -> None:
        """The model finished writing the call: it now waits for approval and its turn."""
        self._refresh_body()
        self._set_state("pending")

    def start(self) -> None:
        self.started_at = datetime.now()
        self.started = _monotonic()
        self._set_state("running")
        if self.expanded:
            self._refresh_body()

    def show_output(self, text: str, full: str | None = None, *, cut: bool = False) -> None:
        """Show a running tool's latest lines, and all of *full* when expanded.

        Expanded, the full output replaces the short tail unless the cap *cut* it, when the
        tail still shows the latest progress beyond what the model will receive.
        """
        if not self.is_mounted:
            return
        if self.state == "running":
            self.last_output_at = datetime.now()
        self.query_one(".tool-output", Label).update(text)
        self.add_class("-streaming")
        self.set_class(cut, "-cut")
        if full is not None and full is not self._live_output:
            self._live_output = full
            self._live_stale = True
        self.follow_live_output()

    def follow_live_output(self) -> None:
        """Redraw an expanded running tool's output, at most a few times a second.

        Laying out up to 64 KiB on every UI tick would slow typing while a command floods.
        """
        if not (self._live_stale and self.expanded):
            return
        now = _monotonic()
        if now - self._live_shown < LIVE_OUTPUT_INTERVAL:
            return
        self._live_shown = now
        self._live_stale = False
        self._refresh_body()

    def finish(self, result: str | None, state: str) -> None:
        if self.started is not None and self.ended_at is None:
            self.duration_ms = max(0, round((_monotonic() - self.started) * 1000))
            self.ended_at = datetime.now()
        self.result = result
        if result is not None:
            # The result replaces the live output; a stopped tool keeps what it printed.
            self._live_output = None
        self.remove_class("-streaming", "-cut")
        self._refresh_body()
        self._set_state(state)


class ShellCommandEntry(ToolCallEntry):
    """A command the user ran with ``!cmd``: its live output, then its result and exit state.

    Unlike a model's tool call it starts running at once and keeps the last lines of its
    output in view after it ends. *shared* says whether it goes with the next message.
    """

    def __init__(self, command: str, *, shared: bool) -> None:
        super().__init__("shell_execute", json.dumps({"command": command}))
        self.command = command
        self.shared = shared
        self.output = ""
        self.add_class("shell-command")

    @property
    def virtual_region(self) -> Region:
        if isinstance(self.parent, Transcript) and self.parent.item_regions:
            return self.parent.item_regions.get(self, Region())
        return super().virtual_region

    def _title_text(self) -> str:
        target = format_tool_target(self.tool_name, self.arguments)
        note = "" if self.shared else " · not shared"
        if self.state in {"pending", "running"}:
            return f"⟳ {target} · running {self.elapsed()}s{note}"
        if self.state == "stopped":
            return f"⊘ {target} · stopped{note}"
        mark = "✓" if self.state == "done" else "✗"
        return f"{mark} {target} → {_truncate(self.result or '', 80)}{note}"

    def _body_text(self) -> str:
        return self.output or "(no output)"

    def finish_command(self, summary: str, output: str, tail: str | None, state: str) -> None:
        """End the run: *summary* goes in the title, the full *output* in the expandable
        body, and *tail*, its last lines, stays in view."""
        self.output = output
        self.finish(summary, state)
        if tail:
            self.show_output(tail)


class Message(Static, can_focus=True):
    # Reachable with Tab for Ctrl+Y / Ctrl+B, but a click keeps the composer focused.
    FOCUS_ON_CLICK = False

    BINDINGS = [
        Binding("ctrl+y", "copy_message", "Copy message"),
        Binding("ctrl+b", "copy_code", "Copy code block"),
    ]

    def __init__(
        self,
        role: str,
        content: str = "",
        *,
        stopped: bool = False,
        model: str | None = None,
        thinking_display: str = "fold",
        timestamp: datetime | None = None,
        continuation: bool = False,
    ) -> None:
        super().__init__()
        self._role = role
        self.timestamp = timestamp
        self.set_class(continuation, "continuation")
        self._thinking_display = thinking_display
        self._stopped = stopped
        self._model = model
        self._content = content
        self._thinking = ""
        self._has_thinking_widget = False
        self._markdown_stream: MarkdownStream | None = None
        self.add_class("message", role)

    @property
    def virtual_region(self) -> Region:
        # Prompt jumps and Tab order need positions even outside the compositor's window.
        if isinstance(self.parent, Transcript) and self.parent.item_regions:
            return self.parent.item_regions.get(self, Region())
        return super().virtual_region

    @property
    def role(self) -> str:
        return self._role

    @property
    def source_text(self) -> str:
        """The message's original text (Markdown source for replies)."""
        return self._content

    @property
    def thinking(self) -> str:
        return self._thinking

    def reveal_thinking(self) -> Collapsible | None:
        """Unfold the reasoning section, returning it, as find does for a match inside it."""
        try:
            section = self.query_one(".thinking-section", Collapsible)
        except NoMatches:
            return None
        section.collapsed = False
        return section

    def _heading_text(self) -> str:
        if self._role == "user":
            heading = "› You"
        elif self._role == "assistant":
            label = self._model or "Assistant"
            heading = f"● {label}"
        elif self._role == "error":
            heading = "! Error"
        elif self._role == "system-note":
            heading = "─ Note"
        else:
            heading = self._role
        if self._stopped:
            # Before the label: a long model id is cut at the end, the state must not be.
            marker, _, label = heading.partition(" ")
            heading = f"{marker} Stopped · {label}"
        return heading

    def _heading(self) -> Content:
        heading = Content(self._heading_text()).stylize("bold")
        if self.timestamp:
            heading += Content(f"  {self.timestamp:%H:%M:%S}").stylize("$text-muted")
        return heading

    def compose(self) -> ComposeResult:
        yield Label(self._heading(), classes="message-header", markup=False)
        if self._role == "assistant":
            yield Markdown(
                self._content,
                parser_factory=_markdown_parser,
                open_links=False,
                classes="message-body",
                id=f"body-{id(self)}",
            )
        else:
            yield Label(self._content, markup=False, classes="message-body", id=f"body-{id(self)}")

    def mark_stopped(self) -> None:
        self._stopped = True
        self.remove_class("continuation")
        self.query_one(".message-header", Label).update(self._heading())

    async def append_text(self, chunk: str) -> None:
        self._content += chunk
        if self._role == "assistant":
            if self._markdown_stream is None:
                body = self.query_one(f"#body-{id(self)}", Markdown)
                self._markdown_stream = Markdown.get_stream(body)
            await self._markdown_stream.write(chunk)
        else:
            self.query_one(f"#body-{id(self)}", Label).update(self._content)

    async def finish_text(self) -> None:
        """Flush the final fragment and release the buffered Markdown updater."""
        stream, self._markdown_stream = self._markdown_stream, None
        if stream is not None:
            await stream.stop()

    async def on_unmount(self) -> None:
        await self.finish_text()

    def action_copy_message(self) -> None:
        self.app.copy_to_clipboard(self._content)
        self.notify("Message sent to terminal clipboard.")

    def action_copy_code(self) -> None:
        blocks = [
            (token.info, token.content)
            for token in _markdown_parser().parse(self._content)
            if token.type in {"fence", "code_block"}
        ]
        if not blocks:
            self.notify("This message has no code blocks.")
            return

        def copy_selected(code: str | None) -> None:
            if code is not None:
                self.app.copy_to_clipboard(code)
                self.notify("Code block sent to terminal clipboard.")
            self.focus()

        self.app.push_screen(CodePicker(blocks), copy_selected)

    async def append_thinking(self, chunk: str) -> None:
        self._thinking += chunk
        if not self._has_thinking_widget:
            self._has_thinking_widget = True
            collapsible = Collapsible(
                Label(self._thinking, id=f"thinking-{id(self)}", markup=False),
                title="◌ thinking…",
                collapsed=self._thinking_display != "show",
                classes="thinking-section",
            )
            # Hidden thinking is still kept (and saved by the caller), just not shown.
            collapsible.display = self._thinking_display != "hide"
            try:
                body = self.query_one(f"#body-{id(self)}")
                await self.mount(collapsible, before=body)
            except NoMatches:
                await self.mount(collapsible)
        else:
            try:
                self.query_one(f"#thinking-{id(self)}", Label).update(self._thinking)
            except NoMatches:
                pass

    def finish_thinking(self) -> None:
        """Update the collapsible title to show final state."""
        if self._has_thinking_widget:
            try:
                collapsible = self.query_one(".thinking-section", Collapsible)
                collapsible.title = f"◌ thought ({len(self._thinking):,} chars)"
            except NoMatches:
                pass

    def set_thinking_display(self, mode: str) -> None:
        """Show this message's thinking in full ("show"), folded ("fold") or not ("hide")."""
        self._thinking_display = mode
        for collapsible in self.query(".thinking-section").results(Collapsible):
            collapsible.display = mode != "hide"
            collapsible.collapsed = mode != "show"

    async def append_tool_call(
        self,
        name: str,
        arguments: str,
        result: str | None = None,
        *,
        preparing: bool = False,
        diff: tuple[str, str] | None = None,
        expanded: bool = False,
    ) -> ToolCallEntry:
        """Add a tool call section after the body: pending without a result, else finished."""
        entry = ToolCallEntry(
            name, arguments, result, preparing=preparing, diff=diff, expanded=expanded
        )
        await self.mount(entry)
        return entry


class BrandLabel(Label):
    """The header's model label; reports its width so the app can fit the text to it."""

    class Resized(TextualMessage):
        pass

    def on_resize(self, event: events.Resize) -> None:
        self.post_message(self.Resized())


class Transcript(ScrollableContainer):
    """The message list: Tab still focuses it for keyboard scrolling, a click does not.

    Follow mode is explicit: while the view sits at the end, new output keeps it there;
    once the user scrolls back, new output never drags them down, and ``new_below``
    (set by ``note_output``) stays on until they return to the end or call ``follow``.
    """

    FOCUS_ON_CLICK = False

    #: Notify the status row only when leaving or reaching the end.
    scrolled_back: reactive[bool] = reactive(False, repaint=False)

    #: New output arrived below a view the user scrolled away from.
    new_below: reactive[bool] = reactive(False)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.item_regions: dict[Widget, Region] = {}

    def on_hide(self) -> None:
        # Clearing the chat hides the transcript before its next arrangement.
        self.item_regions.clear()

    def arrange(self, size: Size, optimal: bool = False) -> DockArrangeResult:
        """Keep the entire scroll range, but only compose the visible message trees."""
        full = super().arrange(size, optimal)
        if optimal or not size:
            return full
        if len(full.placements) < TRANSCRIPT_WINDOW_THRESHOLD:
            self.item_regions.clear()
            return full

        # Textual applies the anchor *after* arrange. Use the new height so that a
        # growing reply or a resize shows the right window on this very frame.
        end = max(0, full.total_region.bottom - size.height)
        top = end if self.is_anchored and self.following else min(self.scroll_offset.y, end)
        window = Region(0, top, size.width, size.height)
        placements = full.get_visible_placements(window)
        self.item_regions = {p.widget: p.region for p in full.placements}

        # Find and keyboard focus may target a nested control in an offscreen item.
        # It needs geometry before scroll_to_widget can bring it into view.
        focused = self.screen.focused
        ancestors = set(focused.ancestors_with_self) if focused else set()
        for p in full.placements:
            if (p.widget in ancestors or p.widget.has_class(FIND_CURRENT)) and p not in placements:
                placements.append(p)

        # get_visible_placements populated the full spatial map. Share it for
        # scrolling and anchoring, without modifying Textual's cached arrangement.
        return replace(full, placements=placements)

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        if self.item_regions and not event.widget.virtual_region:
            self.refresh(layout=True)
            self.call_after_refresh(self._reveal_focus, event.widget)

    def _reveal_focus(self, target: Widget) -> None:
        if self.screen.focused is target:
            self.scroll_to_widget(target, animate=False, immediate=True)

    @property
    def following(self) -> bool:
        """Whether new output keeps the view pinned to the end."""
        if self.is_anchored:
            # Textual's private release flag (a user scroll sets it); read defensively so
            # a Textual upgrade that renames it degrades to "anchored means following".
            return not getattr(self, "_anchor_released", False)
        return self.scroll_y >= self.max_scroll_y

    def follow(self) -> None:
        """Return to the end and keep following new output."""
        self.new_below = False
        self.anchor()
        self.scrolled_back = False

    def on_resize(self) -> None:
        # A resize can bring the end to us without changing scroll_y.
        if self.scrolled_back and self.scroll_y >= self.max_scroll_y:
            self.follow()

    def note_output(self) -> None:
        """Record that output was appended; unfolding or resizing does not count."""
        # The new content's height is known only after layout.
        self.call_after_refresh(self._check_unseen)

    def _check_unseen(self) -> None:
        if not self.following:
            self.scrolled_back = True
            self.new_below = True

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        self.scrolled_back = not self.following
        if self.new_below and not self.scrolled_back:
            self.new_below = False


class AttachmentChip(Button):
    """One pending image in the composer strip; Enter, Delete or a click removes it."""

    BINDINGS = [
        Binding("delete", "press", "Remove", show=False),
        Binding("backspace", "press", "Remove", show=False),
    ]

    def __init__(self, attachment_id: int, name: str) -> None:
        super().__init__(
            Content(f"▣ {name} ×"),
            id=f"remove-image-{attachment_id}",
            compact=True,
            tooltip=f"Remove {name} · Delete",
            classes="attachment-chip",
        )


class QueuedMessage(Static):
    def __init__(self, prompt_id: int, text: str) -> None:
        super().__init__(classes="message queued")
        self.prompt_id = prompt_id
        self.text = text

    def compose(self) -> ComposeResult:
        yield Label("› You · queued", classes="message-header")
        yield Label(self.text, markup=False, classes="message-body")
        yield Button("× cancel queued", id=f"cancel-queued-{self.prompt_id}")


@dataclass
class QueuedPrompt:
    id: int
    text: str
    bubble: QueuedMessage
    typed: str = ""  # what the user typed (``//`` escape kept); restored when taken back
    images: tuple[ImageAttachment, ...] = field(default=())
