"""drove chat's side pane: context gauge and live conversation facts on wide terminals.

Read-only and never focused, so typing always stays in the composer. The app builds a
``PaneState`` snapshot; the pane only renders it (no I/O, no app state).
"""

from __future__ import annotations

from dataclasses import dataclass

from rich.cells import cell_len, chop_cells
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.content import Content
from textual.widgets import Label

from drove.chat_commands import _format_threshold
from drove.compaction import threshold_tokens

#: Terminals narrower than this keep the pane hidden (a wanted pane reappears on widen).
PANE_MIN_WIDTH = 120
#: Text cells inside the pane (width 34 less padding, border and scrollbar).
PANE_TEXT_CELLS = 30
#: Cells the context gauge's bar takes inside the pane.
GAUGE_CELLS = 24

_EIGHTHS = " ▏▎▍▌▋▊▉"


def gauge_bar(fraction: float, cells: int = GAUGE_CELLS) -> str:
    """A bar *cells* wide filled to *fraction*, to an eighth of a cell; ░ marks the rest."""
    eighths = round(max(0.0, min(1.0, fraction)) * cells * 8)
    full, part = divmod(eighths, 8)
    bar = "█" * full
    if full < cells:
        bar += (_EIGHTHS[part] if part else "░") + "░" * (cells - full - 1)
    return bar


def near_threshold(fraction: float, threshold: float | None) -> bool:
    """Warn within five percentage points of compaction or the full window."""
    return fraction + 0.05 >= (threshold if threshold is not None else 1.0)


@dataclass
class PaneState:
    model: str
    reasoning: str = ""
    context_used: int | None = None
    #: The use is estimated after a compaction, not reported by the endpoint.
    context_estimated: bool = False
    resumed: bool = False
    context_total: int | None = None
    threshold: float | None = None
    compact_status: str = ""
    location: str = ""
    generated: str = "0 tok"
    since_fork: bool = False
    turns: int = 0
    compactions: int = 0
    snapshots: bool = False
    files: int | None = None
    unsafe: bool = False
    title: str = ""
    messages: int = 0
    queued: int = 0
    allow_all: bool = False
    #: "Ended|Stopped|Failed|Tool calls HH:MM:SS", or None before the first reply.
    #: "Tool calls" is a request that ended in tool calls while its turn runs on.
    last_reply_at: str | None = None
    ttft: str | None = None
    speed: str | None = None
    completion_tokens: int | None = None
    warnings: int = 0

    @property
    def warning(self) -> bool:
        if self.context_used is None or not self.context_total:
            return False
        return near_threshold(self.context_used / self.context_total, self.threshold)

    @property
    def distance(self) -> str:
        if self.compact_status:
            return self.compact_status
        if self.context_used is None or not self.context_total:
            return ""
        prefix = "~" if self.context_estimated else ""
        if self.threshold is None:
            return f"{prefix}{max(0, self.context_total - self.context_used):,} tok free in window"
        left = threshold_tokens(self.context_total, self.threshold) - self.context_used
        if left <= 0:
            return "Est. threshold reached" if prefix else "Threshold reached"
        return f"{prefix}{left:,} tok to threshold"

    def context_lines(self) -> str:
        prefix = "~" if self.context_estimated else ""
        if self.context_used is None:
            text = "Not reported yet"
            if self.context_total:
                text += f"\nWindow {self.context_total:,} tokens"
        elif not self.context_total:
            text = f"{prefix}{self.context_used:,} tokens · size unknown"
        else:
            text = f"{prefix}{self.context_used:,} / {self.context_total:,} tokens"
        if prefix and self.context_used is not None:
            text += "\nEstimated after compaction" if not self.resumed else "\nEstimated on resume"
        setting = _format_threshold(self.threshold) if self.threshold is not None else "off"
        return text + "\n" + pair("Auto-compact", setting)

    def gauge(self) -> str:
        if self.context_used is None or not self.context_total:
            return ""
        fraction = self.context_used / self.context_total
        bar = gauge_bar(fraction)
        if self.threshold is not None:
            marker = min(GAUGE_CELLS - 1, round(self.threshold * GAUGE_CELLS))
            bar = bar[:marker] + "┃" + bar[marker + 1 :]
        return f"{bar} {'~' if self.context_estimated else ''}{fraction:.0%}"

    def reply(self) -> Content:
        if self.last_reply_at is None:
            reply = Content("None yet")
        else:
            reply = Content(self.last_reply_at).stylize("$text-muted")
            if self.speed is not None:
                rate = self.speed if "chunks" in self.speed else pair("Generation", self.speed)
                reply += Content("\n" + rate).stylize("bold $text-accent")
            if self.completion_tokens is not None:
                reply += Content("\n" + pair("Output", f"{self.completion_tokens:,} tok"))
            if self.ttft is not None:
                reply += Content("\n" + pair("First token of turn", self.ttft))
        return reply

    def workspace(self) -> str:
        access = "Off · UNSAFE" if self.unsafe else "Allow all" if self.allow_all else "By rule"
        workspace = [pair("Snapshots", "On" if self.snapshots else "Off")]
        if self.files is not None:
            workspace.insert(0, pair("Last turn files", str(self.files)))
        workspace.append(pair("Permissions", access))
        return "\n".join(workspace)


def middle_truncate(text: str, width: int) -> str:
    """Keep both ends by terminal cells, including double-width path components."""
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return text
    head = chop_cells(text, width // 2)[0] if width >= 2 else ""
    tail = chop_cells(text[::-1], (width - 1) // 2)[0][::-1] if width >= 3 else ""
    return f"{head}…{tail}"


def pair(label: str, value: str) -> str:
    return label + " " * max(1, PANE_TEXT_CELLS - cell_len(label) - cell_len(value)) + value


def heading(title: str) -> str:
    return title + " " + "─" * (PANE_TEXT_CELLS - len(title) - 1)


class SidePane(VerticalScroll, can_focus=False):
    """The same read-only readings appear in the small-terminal F2 dialog."""

    def compose(self) -> ComposeResult:
        yield Label("", id="pane-conversation", markup=False)
        yield Label("", id="pane-location", markup=False)
        yield Label(heading("Context"), classes="pane-heading")
        yield Label("", id="pane-gauge", markup=False)
        yield Label("", id="pane-context", markup=False)
        yield Label("", id="pane-distance", markup=False)
        yield Label(heading("Session"), classes="pane-heading")
        yield Label("", id="pane-generated", markup=False)
        yield Label("", id="pane-counts", markup=False)
        yield Label(heading("Latest chat request"), classes="pane-heading")
        yield Label("", id="pane-reply", markup=False)
        yield Label(heading("Workspace"), classes="pane-heading")
        yield Label("", id="pane-workspace", markup=False)
        yield Label("", id="pane-notes", markup=False)

    def show(self, state: PaneState) -> None:
        def update(key: str, value: str | Content) -> Label:
            label = self.query_one("#pane-" + key, Label)
            label.display = bool(value)
            if value:
                label.update(value)
            return label

        title = " ".join(state.title.split()) or "New conversation"
        title = middle_truncate(title, PANE_TEXT_CELLS * 2)
        update(
            "conversation", Content("\n".join(chop_cells(title, PANE_TEXT_CELLS))).stylize("bold")
        )
        update("location", middle_truncate(state.location, PANE_TEXT_CELLS))
        update("gauge", state.gauge()).set_class(state.warning, "-warn")
        update("context", state.context_lines())
        update("distance", state.distance).set_class(
            state.warning or bool(state.compact_status), "-warn"
        )
        update(
            "generated", pair("Since fork" if state.since_fork else "Generated", state.generated)
        )
        counts = [
            pair("In context", f"{state.messages} message{'s' if state.messages != 1 else ''}"),
            pair("Turns", str(state.turns)),
            pair("Compactions", str(state.compactions)),
        ]
        if state.queued:
            counts.append(pair("Queued", str(state.queued)))
        update("counts", "\n".join(counts))

        update("reply", state.reply())
        update("workspace", state.workspace())
        plural = "" if state.warnings == 1 else "s"
        update("notes", f"{state.warnings} warning{plural} · see Info" if state.warnings else "")
