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
    #: "Tool calls" is a request that ended in tool calls while its turn runs on.
    outcome: str = "Ended"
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

    def metrics(self) -> Content:
        """Keep session output and the latest request rate together, even in a short split."""
        label = "Since fork" if self.since_fork else "Generated"
        speed = self.speed or "—"
        total_style = "$text-muted" if self.generated == "Not reported" else "bold $text-success"
        speed_style = "bold $text-primary" if self.speed else "$text-muted"
        if cell_len(self.generated) + cell_len(speed) + 2 > PANE_TEXT_CELLS:
            # Keep long counts and the "chunks/s received" fallback intact.
            return (
                pair(label, self.generated, total_style)
                + Content("\n")
                + pair("Speed", speed, speed_style)
            )
        return (
            pair(label, "Last speed", "$text-muted")
            + Content("\n")
            + pair(self.generated, speed, speed_style, label_style=total_style)
        )

    def usage(self, *, show_percent: bool = True) -> Content:
        prefix = "~" if self.context_estimated else ""
        if self.context_used is None:
            usage = Content("Not reported yet")
            if self.context_total:
                usage += Content(f"\nWindow {self.context_total:,} tokens")
        elif not self.context_total:
            usage = Content(f"{prefix}{self.context_used:,} tokens · size unknown")
        else:
            counts = f"{prefix}{self.context_used:,} / {self.context_total:,}"
            if show_percent:
                percent = f"{self.context_used / self.context_total:.0%}"
                usage = pair(
                    counts, percent, "bold $text-warning" if self.warning else "bold $foreground"
                )
            else:
                usage = Content(counts + " tokens")
        if prefix and self.context_used is not None:
            usage += Content(
                "\nEstimated on resume" if self.resumed else "\nEstimated after compaction"
            )
        return usage

    def setting(self) -> Content:
        setting = _format_threshold(self.threshold) if self.threshold is not None else "off"
        return pair("Auto-compact", setting)

    def context_lines(self) -> str:
        return self.usage(show_percent=False).plain + "\n" + self.setting().plain

    def _mark_threshold(self, bar: Content) -> Content:
        if self.threshold is None:
            return bar
        marker = min(len(bar) - 1, round(self.threshold * len(bar)))
        return bar[:marker] + Content("┃").stylize("$foreground") + bar[marker + 1 :]

    def bar(self) -> Content:
        """A segmented meter with a distinct empty glyph for monochrome terminals."""
        if self.context_used is None or not self.context_total:
            return Content("")
        filled = round(PANE_TEXT_CELLS * max(0, min(1, self.context_used / self.context_total)))
        style = "$text-warning" if self.warning else "$text-success"
        bar = Content("▮" * filled).stylize(style)
        bar += Content("▯" * (PANE_TEXT_CELLS - filled)).stylize("$text-muted")
        return self._mark_threshold(bar)

    def gauge(self) -> str:
        if self.context_used is None or not self.context_total:
            return ""
        fraction = self.context_used / self.context_total
        bar = self._mark_threshold(Content(gauge_bar(fraction)))
        return f"{bar.plain} {'~' if self.context_estimated else ''}{fraction:.0%}"

    def reply(self) -> Content:
        if self.last_reply_at is None:
            reply = Content("None yet")
        else:
            style = {"Stopped": "$text-warning", "Failed": "$text-error"}.get(
                self.outcome, "$text-muted"
            )
            reply = pair(self.outcome, self.last_reply_at, label_style=style)
            if self.completion_tokens is not None:
                reply += Content("\n") + pair("Output", f"{self.completion_tokens:,} tok")
            if self.ttft is not None:
                reply += Content("\n") + pair("First token of turn", self.ttft)
        return reply

    def session_heading(self) -> Content:
        return heading("Session", f"{self.turns} turn{'s' if self.turns != 1 else ''}")

    def counts(self) -> Content:
        rows = [
            pair("In context", f"{self.messages} message{'s' if self.messages != 1 else ''}"),
            pair("Compactions", str(self.compactions)),
        ]
        if self.queued:
            rows.append(pair("Queued", str(self.queued), "$text-warning"))
        return Content("\n").join(rows)

    def workspace(self) -> Content:
        access = "Off · UNSAFE" if self.unsafe else "Allow all" if self.allow_all else "By rule"
        workspace = [pair("Snapshots", "On" if self.snapshots else "Off")]
        if self.files is not None:
            workspace.insert(0, pair("Last turn files", str(self.files)))
        workspace.append(pair("Permissions", access))
        return Content("\n").join(workspace)


def middle_truncate(text: str, width: int) -> str:
    """Keep both ends by terminal cells, including double-width path components."""
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return text
    head = chop_cells(text, width // 2)[0] if width >= 2 else ""
    tail = chop_cells(text[::-1], (width - 1) // 2)[0][::-1] if width >= 3 else ""
    return f"{head}…{tail}"


def pair(
    label: str, value: str, style: str = "$foreground", *, label_style: str = "$text-muted"
) -> Content:
    gap = max(1, PANE_TEXT_CELLS - cell_len(label) - cell_len(value))
    return Content(label + " " * gap).stylize(label_style) + Content(value).stylize(style)


def heading(title: str, detail: str = "") -> Content:
    suffix = " " + detail if detail else ""
    rule = "─" * max(0, PANE_TEXT_CELLS - len(title) - 1 - len(suffix))
    return (
        Content(title.upper() + " ").stylize("bold $text-muted")
        + Content(rule).stylize("$panel")
        + Content(suffix).stylize("$foreground")
    )


class SidePane(VerticalScroll, can_focus=False):
    """The same read-only readings appear in the small-terminal F2 dialog."""

    def compose(self) -> ComposeResult:
        yield Label("", id="pane-conversation", markup=False)
        yield Label("", id="pane-location", markup=False)
        yield Label("", id="pane-metrics", markup=False)
        yield Label(heading("Context"), classes="pane-heading")
        yield Label("", id="pane-context", markup=False)
        yield Label("", id="pane-gauge", markup=False)
        yield Label("", id="pane-setting", markup=False)
        yield Label("", id="pane-distance", markup=False)
        yield Label(heading("Last request"), classes="pane-heading")
        yield Label("", id="pane-reply", markup=False)
        yield Label("", id="pane-session", classes="pane-heading", markup=False)
        yield Label("", id="pane-counts", markup=False)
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
        update("metrics", state.metrics())
        update("context", state.usage())
        update("gauge", state.bar()).set_class(state.warning, "-warn")
        update("setting", state.setting())
        update("distance", state.distance).set_class(
            state.warning or bool(state.compact_status), "-warn"
        )
        update("session", state.session_heading())
        update("counts", state.counts())
        update("reply", state.reply())
        update("workspace", state.workspace())
        plural = "" if state.warnings == 1 else "s"
        update("notes", f"{state.warnings} warning{plural} · see Info" if state.warnings else "")
