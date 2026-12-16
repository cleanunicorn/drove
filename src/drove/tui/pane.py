"""drove chat's side pane: context gauge and live conversation facts on wide terminals.

Read-only and never focused, so typing always stays in the composer. The app builds a
``PaneState`` snapshot; the pane only renders it (no I/O, no app state).
"""

from __future__ import annotations

from dataclasses import dataclass

from rich.cells import cell_len
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Label

#: Terminals narrower than this keep the pane hidden (a wanted pane reappears on widen).
PANE_MIN_WIDTH = 120
#: Text cells inside the pane (width 34 less padding, border and scrollbar).
PANE_TEXT_CELLS = 30
#: Cells the context gauge's bar takes inside the pane.
GAUGE_CELLS = 24
#: Fraction of the context at which the gauge turns to the warning colour.
GAUGE_WARN_FRACTION = 0.8
_EIGHTHS = " ▏▎▍▌▋▊▉"


def gauge_bar(fraction: float, cells: int = GAUGE_CELLS) -> str:
    """A bar *cells* wide filled to *fraction*, to an eighth of a cell; ░ marks the rest."""
    eighths = round(max(0.0, min(1.0, fraction)) * cells * 8)
    full, part = divmod(eighths, 8)
    bar = "█" * full
    if full < cells:
        bar += (_EIGHTHS[part] if part else "░") + "░" * (cells - full - 1)
    return bar


@dataclass
class PaneState:
    model: str
    reasoning: str = ""
    context_used: int | None = None
    #: The use is estimated after a compaction, not reported by the endpoint.
    context_estimated: bool = False
    context_total: int | None = None
    auto_compact: str = "off"
    title: str = ""
    messages: int = 0
    queued: int = 0
    allow_all: bool = False
    #: "Ended|Stopped|Failed|Tool calls HH:MM:SS", or None before the first reply.
    #: "Tool calls" is a request that ended in tool calls while its turn runs on.
    last_reply_at: str | None = None
    ttft: str | None = None
    speed: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    warnings: int = 0


def middle_truncate(text: str, width: int) -> str:
    """Shorten *text* to *width* cells by cutting its middle, keeping both ends readable."""
    if width < 3 or cell_len(text) <= width:
        return text
    keep = width - 1
    head = text[: (keep + 1) // 2]
    tail = text[len(text) - keep // 2 :]
    while cell_len(head) + 1 + cell_len(tail) > width and head:
        head = head[:-1]
    return f"{head}…{tail}"


def _tokens(count: int) -> str:
    return f"{count:,}"


class SidePane(VerticalScroll, can_focus=False):
    """Context gauge, model, conversation and last-reply facts; F2 or /pane toggles it."""

    def compose(self) -> ComposeResult:
        yield Label("── Context ──", classes="pane-heading", markup=False)
        yield Label("", id="pane-gauge", markup=False)
        yield Label("", id="pane-context", markup=False)
        yield Label("── Model ──", classes="pane-heading", markup=False)
        yield Label("", id="pane-model", markup=False)
        yield Label("── Conversation ──", classes="pane-heading", markup=False)
        yield Label("", id="pane-conversation", markup=False)
        yield Label("── Last reply ──", classes="pane-heading", markup=False)
        yield Label("", id="pane-reply", markup=False)
        yield Label("", id="pane-notes", markup=False)

    def show(self, state: PaneState) -> None:
        used, total = state.context_used, state.context_total
        approx = "~" if state.context_estimated else ""
        gauge = self.query_one("#pane-gauge", Label)
        if used is not None and total:
            fraction = used / total
            # The bar carries the level; the percentage and counts say it without hue.
            gauge.update(f"{gauge_bar(fraction)} {fraction:.0%}")
            gauge.display = True
            gauge.set_class(fraction >= GAUGE_WARN_FRACTION, "-warn")
            context = f"{approx}{_tokens(used)} / {_tokens(total)} tokens"
        elif used is not None:
            gauge.display = False
            context = f"{approx}{_tokens(used)} tokens · size unknown"
        elif total:
            gauge.display = False
            context = f"Not reported yet\nWindow {_tokens(total)} tokens"
        else:
            gauge.display = False
            context = "Not reported yet"
        if approx and used is not None:
            context += "\nEstimated after compaction"
        self.query_one("#pane-context", Label).update(
            f"{context}\nAuto-compact {state.auto_compact}"
        )

        # Model ids have no spaces to wrap at: drop the provider (the header shows the full
        # id) and cut the middle, so the quantization suffix stays in view.
        width = self.scrollable_content_region.width or PANE_TEXT_CELLS
        name = middle_truncate(state.model.rsplit("/", 1)[-1], width)
        model = name + (f"\n{state.reasoning}" if state.reasoning else "")
        self.query_one("#pane-model", Label).update(model)

        plural = "" if state.messages == 1 else "s"
        conversation = [state.title or "New conversation", f"{state.messages} message{plural}"]
        if state.queued:
            conversation.append(f"{state.queued} queued")
        if state.allow_all:
            conversation.append("Allow all tools: on")
        self.query_one("#pane-conversation", Label).update("\n".join(conversation))

        if state.last_reply_at is None:
            reply = "None yet"
        else:
            reply_lines = [state.last_reply_at]
            if state.ttft is not None:
                reply_lines.append(f"First token {state.ttft}")
            if state.speed is not None:
                reply_lines.append(state.speed)
            if state.prompt_tokens is not None or state.completion_tokens is not None:
                sent = "?" if state.prompt_tokens is None else _tokens(state.prompt_tokens)
                got = "?" if state.completion_tokens is None else _tokens(state.completion_tokens)
                reply_lines.append(f"{sent} in · {got} out tokens")
            reply = "\n".join(reply_lines)
        self.query_one("#pane-reply", Label).update(reply)

        notes: list[str] = []
        if state.warnings:
            plural = "" if state.warnings == 1 else "s"
            notes.append(f"{state.warnings} warning{plural} · see Info")
        label = self.query_one("#pane-notes", Label)
        label.update("\n".join(notes))
        label.display = bool(notes)
