"""Inline tool-call approval bar (and standalone modal wrapper)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label

from drove.tui.previews import format_tool_target, shell_details
from drove.update_check import UpdateInfo

# Tool approval choices that grant beyond one call, and every choice that allows it.
_SCOPED_CHOICES = frozenset({"allow-session", "allow-always"})
_ALLOW_CHOICES = _SCOPED_CHOICES | {"allow-once"}


class InlineToolApproval(Vertical, can_focus=True):
    """Compact inline approval prompt docked above the composer while transcript stays visible."""

    BINDINGS = [
        Binding("y", "choose('allow-once')", "Allow once", priority=True),
        Binding("n", "choose('deny-once')", "Deny once", priority=True),
        Binding("escape", "choose('deny-once')", "Deny once", show=False, priority=True),
        Binding("s", "choose('allow-session')", "Allow for session", priority=True),
        Binding("a", "choose('allow-always')", "Allow always", priority=True),
        Binding("g", "choose('allow-all')", "Allow all tools for this chat", priority=True),
    ]

    def __init__(
        self,
        tool_name: str,
        arguments: str,
        *,
        reason: str = "",
        destination: str = "",
        scope: str = "",
        per_call: bool = False,
        diff: tuple[str, str] | None = None,
        on_decide: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__()
        self._tool_name = tool_name
        self._arguments = arguments
        self._reason = reason
        self._destination = destination
        self._scope = scope
        self._per_call = per_call
        self._diff = diff
        self._on_decide = on_decide
        self._future: asyncio.Future[str] | None = None

    def attach_future(self, future: asyncio.Future[str]) -> None:
        self._future = future

    def _resolve(self, choice: str) -> None:
        if self._future is not None and not self._future.done():
            self._future.set_result(choice)
        if self._on_decide is not None:
            self._on_decide(choice)

    def action_choose(self, choice: str) -> None:
        if self._per_call and choice in _SCOPED_CHOICES:
            return
        self._resolve(choice)

    def compose(self) -> ComposeResult:
        target = format_tool_target(
            self._tool_name,
            self._arguments,
            diff_stat=self._diff[0] if self._diff is not None else None,
        )
        suffix = f"  {target}" if target else ""
        yield Label(
            f"⚡ Approve {self._tool_name}{suffix}",
            id="approval-header",
            classes="message",
            markup=False,
        )
        if self._reason:
            yield Label(self._reason, classes="message", id="tool-reason", markup=False)
        if self._scope and not self._per_call:
            yield Label(
                f"Session and Always allow {self._scope}.",
                classes="message",
                id="tool-scope",
                markup=False,
            )
        with ScrollableContainer(id="tool-arguments-scroll"):
            if self._destination:
                detail = self._destination
                if self._tool_name == "shell_execute":
                    detail += " · " + shell_details(self._arguments)
                yield Label(detail, markup=False)
            if self._diff is not None:
                yield Label(self._diff[1], id="tool-diff", markup=False)
            yield Label(self._arguments, id="tool-arguments", markup=False)
        with Horizontal(id="approval-actions", classes="buttons"):
            yield Button("y·allow", id="allow-once", compact=True)
            yield Button("n·deny", id="deny-once", compact=True)
            if not self._per_call:
                yield Button("s·sess", id="allow-session", compact=True)
                yield Button("a·always", id="allow-always", compact=True)
            yield Button("g·all", id="allow-all", compact=True)

    def on_mount(self) -> None:
        self.focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id:
            self.action_choose(event.button.id)


class ToolConfirmationModal(ModalScreen[str]):
    """Standalone modal wrapper around ``InlineToolApproval`` for isolated callers."""

    def __init__(
        self,
        tool_name: str,
        arguments: str,
        *,
        reason: str = "",
        scope: str = "",
        per_call: bool = False,
        diff: tuple[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._tool_name = tool_name
        self._arguments = arguments
        self._reason = reason
        self._scope = scope
        self._per_call = per_call
        self._diff = diff

    def compose(self) -> ComposeResult:
        with Vertical(id="tool-dialog"):
            yield InlineToolApproval(
                self._tool_name,
                self._arguments,
                reason=self._reason,
                scope=self._scope,
                per_call=self._per_call,
                diff=self._diff,
                on_decide=self.dismiss,
            )


class ProjectContextPrompt(Vertical, can_focus=True):
    """Inline question: send this folder's instruction files (AGENTS.md…) to the model?"""

    BINDINGS = [
        Binding("y", "choose('load-once')", "Load", priority=True),
        Binding("n", "choose('skip-once')", "Skip", priority=True),
        Binding("escape", "choose('skip-once')", "Skip", show=False, priority=True),
        Binding("a", "choose('load-always')", "Always load here", priority=True),
        Binding("x", "choose('skip-always')", "Never load here", priority=True),
    ]

    def __init__(
        self, labels: list[str], tokens: int, on_decide: Callable[[str], Any] | None = None
    ) -> None:
        super().__init__()
        self._labels = labels
        self._tokens = tokens
        self._on_decide = on_decide
        self._decided = False

    def action_choose(self, choice: str) -> None:
        if self._decided:
            return
        self._decided = True
        if self._on_decide is not None:
            self._on_decide(choice)

    def compose(self) -> ComposeResult:
        size = f"{self._tokens / 1000:.1f}k" if self._tokens >= 1000 else str(self._tokens)
        yield Label(
            f"Load project instructions?  {', '.join(self._labels)}  ·  ~{size} tokens",
            id="project-context-header",
            classes="message",
            markup=False,
        )
        yield Label(
            "They are sent to the model as instructions. Load only folders you trust.",
            id="project-context-reason",
            classes="message",
            markup=False,
        )
        with Horizontal(id="project-context-actions", classes="buttons"):
            yield Button("y·load", id="load-once", compact=True)
            yield Button("n·skip", id="skip-once", compact=True)
            yield Button("a·always here", id="load-always", compact=True)
            yield Button("x·never here", id="skip-always", compact=True)

    def on_mount(self) -> None:
        self.focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id:
            self.action_choose(event.button.id)


class UpdatePrompt(Vertical, can_focus=True):
    """Inline startup prompt: exit chat and run ``drove upgrade``?"""

    BINDINGS = [
        Binding("y", "choose('upgrade')", "Upgrade", priority=True),
        Binding("n", "choose('later')", "Later", priority=True),
        Binding("escape", "choose('later')", "Later", show=False, priority=True),
        Binding("x", "choose('disable')", "Don't check", priority=True),
    ]

    def __init__(
        self,
        info: UpdateInfo,
        on_decide: Callable[[str], Any] | None = None,
        *,
        autofocus: bool = True,
    ) -> None:
        super().__init__()
        self._info = info
        self._on_decide = on_decide
        self._autofocus = autofocus
        self._decided = False

    def action_choose(self, choice: str) -> None:
        if self._decided:
            return
        self._decided = True
        if self._on_decide is not None:
            self._on_decide(choice)

    def compose(self) -> ComposeResult:
        yield Label(
            f"Update available: drove {self._info.current_version} → {self._info.latest_version}",
            id="update-prompt-header",
            classes="message",
            markup=False,
        )
        yield Label(
            "Exit chat and run drove upgrade now?",
            id="update-prompt-reason",
            classes="message",
            markup=False,
        )
        with Horizontal(id="update-prompt-actions", classes="buttons"):
            yield Button("y·upgrade", id="upgrade", compact=True)
            yield Button("n·later", id="later", compact=True)
            yield Button("x·don't check", id="disable", compact=True)

    def on_mount(self) -> None:
        if self._autofocus:
            self.focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id:
            self.action_choose(event.button.id)
