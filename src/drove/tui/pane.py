"""drove chat's side pane: context gauge and live conversation facts on wide terminals.

Read-only and never focused, so typing always stays in the composer. The app builds a
``PaneState`` snapshot; the pane only renders it (no I/O, no app state).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rich.cells import cell_len, chop_cells
from textual import events
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.content import Content
from textual.message import Message
from textual.widgets import Label

from drove.chat_commands import _format_threshold
from drove.compaction import threshold_tokens
from drove.sessions import PlanItem, ToolStats

#: Terminals narrower than this keep the pane hidden (a wanted pane reappears on widen).
PANE_MIN_WIDTH = 120
#: Text cells inside the pane (width 34 less padding, border and scrollbar).
PANE_TEXT_CELLS = 30
#: Cells the context gauge's bar takes inside the pane.
GAUGE_CELLS = 24

_EIGHTHS = " ▏▎▍▌▋▊▉"


def format_duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds_left = divmod(int(seconds), 60)
    return f"{minutes}m {seconds_left:02d}s"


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
    input_tokens: str = ""
    total_tokens: str = ""
    cost_usd: str | None = None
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
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    last_cost_usd: str | None = None
    tool_stats: ToolStats = field(default_factory=ToolStats)
    plan: tuple[PlanItem, ...] = ()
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

    def token_cost(self) -> Content:
        """Cumulative token spend (in + out) and dollar cost when known."""
        rows: list[Content] = []
        if self.cost_usd is not None:
            rows.append(pair("Token cost", self.cost_usd, "bold $text-accent"))
            if self.total_tokens:
                rows.append(pair("Total spent", self.total_tokens))
        elif self.total_tokens:
            rows.append(pair("Token cost", self.total_tokens, "bold $foreground"))
        if self.input_tokens:
            rows.append(pair("Input", self.input_tokens))
        if rows and self.generated:
            rows.append(pair("Output", self.generated))
        return Content("\n").join(rows) if rows else Content("")

    def reply(self) -> Content:
        if self.last_reply_at is None:
            reply = Content("None yet")
        else:
            style = {"Stopped": "$text-warning", "Failed": "$text-error"}.get(
                self.outcome, "$text-muted"
            )
            reply = pair(self.outcome, self.last_reply_at, label_style=style)
            if self.prompt_tokens is not None and self.completion_tokens is not None:
                combined = f"{self.prompt_tokens:,} / {self.completion_tokens:,} tok"
                if cell_len("In / out") + cell_len(combined) + 1 <= PANE_TEXT_CELLS:
                    reply += Content("\n") + pair("In / out", combined)
                else:
                    reply += Content("\n") + pair("Input", f"{self.prompt_tokens:,} tok")
                    reply += Content("\n") + pair("Output", f"{self.completion_tokens:,} tok")
            elif self.prompt_tokens is not None:
                reply += Content("\n") + pair("Input", f"{self.prompt_tokens:,} tok")
            elif self.completion_tokens is not None:
                reply += Content("\n") + pair("Output", f"{self.completion_tokens:,} tok")
            if self.last_cost_usd is not None:
                reply += Content("\n") + pair("Cost", self.last_cost_usd, "$text-accent")
            if self.ttft is not None:
                reply += Content("\n") + pair("First token of turn", self.ttft)
        return reply

    def tools_heading(self, *, collapsed: bool | None = None) -> Content:
        if not self.tool_stats.calls:
            return Content("")
        n = self.tool_stats.calls
        detail_style = "$text-error" if self.tool_stats.failed else "$foreground"
        return heading(
            "Tools",
            f"{n} call{'s' if n != 1 else ''}",
            collapsed=collapsed,
            detail_style=detail_style,
        )

    def tools(self) -> Content:
        stats = self.tool_stats
        if not stats.calls:
            return Content("")
        rows: list[Content] = []
        if stats.timed:
            rows.append(pair("Total time", format_duration(stats.total_ms / 1000)))
            avg = format_duration((stats.avg_ms or 0.0) / 1000)
            last = format_duration((stats.last_ms or 0) / 1000)
            avg_last = f"{avg} · {last}"
            if cell_len("Avg / last") + cell_len(avg_last) + 1 <= PANE_TEXT_CELLS:
                rows.append(pair("Avg / last", avg_last))
            else:
                rows.append(pair("Avg time", avg))
                rows.append(pair("Last tool", last))
        if stats.failed:
            rows.append(pair("Failed", str(stats.failed), "$text-error"))
        if not rows:
            rows.append(pair("Timing", "Not recorded", "$text-muted"))
        return Content("\n").join(rows)

    def plan_heading(self, *, collapsed: bool | None = None) -> Content:
        if not self.plan:
            return Content("")
        done = sum(1 for item in self.plan if item.status == "completed")
        detail_style = "$text-success" if done == len(self.plan) else "$foreground"
        return heading(
            "Plan", f"{done}/{len(self.plan)}", collapsed=collapsed, detail_style=detail_style
        )

    def plan_items(self) -> Content:
        if not self.plan:
            return Content("")
        glyphs = {
            "completed": ("✓", "$text-success", "$text-muted"),
            "in_progress": ("▸", "bold $text-primary", "bold $foreground"),
            "pending": ("○", "$text-muted", "$foreground"),
        }
        rows: list[Content] = []
        max_text = max(1, PANE_TEXT_CELLS - 2)
        for item in self.plan:
            glyph, glyph_style, text_style = glyphs.get(
                item.status, ("○", "$text-muted", "$foreground")
            )
            wrapped = _wrap_cells(" ".join(item.content.split()), max_text)
            rows.append(
                Content(glyph + " ").stylize(glyph_style) + Content(wrapped[0]).stylize(text_style)
            )
            for cont in wrapped[1:]:
                rows.append(Content("  " + cont).stylize(text_style))
        return Content("\n").join(rows)

    def session_heading(self, *, collapsed: bool | None = None) -> Content:
        return heading(
            "Session", f"{self.turns} turn{'s' if self.turns != 1 else ''}", collapsed=collapsed
        )

    def context_summary(self) -> str:
        if self.context_used is None:
            return ""
        prefix = "~" if self.context_estimated else ""
        if self.context_total:
            return f"{prefix}{self.context_used / self.context_total:.0%}"
        return f"{prefix}{self.context_used:,} tok"

    def reply_summary(self) -> str:
        return self.last_reply_at or ""

    def workspace_summary(self) -> str:
        if self.unsafe:
            return "UNSAFE"
        if self.allow_all:
            return "Allow all"
        return ""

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


def _wrap_cells(text: str, width: int) -> list[str]:
    """Word-wrap *text* within *width* terminal cells, breaking long words cleanly."""
    if width <= 0 or not text:
        return [""]
    lines: list[str] = []
    current = ""
    for word in text.split():
        if current and cell_len(current) + 1 + cell_len(word) <= width:
            current += " " + word
            continue
        if current:
            lines.append(current)
        if cell_len(word) <= width:
            current = word
        else:
            chunks = chop_cells(word, width)
            lines.extend(chunks[:-1])
            current = chunks[-1]
    if current or not lines:
        lines.append(current)
    return lines


def heading(
    title: str,
    detail: str = "",
    *,
    collapsed: bool | None = None,
    detail_style: str = "$foreground",
) -> Content:
    prefix = "" if collapsed is None else ("▸ " if collapsed else "▾ ")
    label = prefix + title.upper() + " "
    suffix = " " + detail if detail else ""
    rule = "─" * max(0, PANE_TEXT_CELLS - cell_len(label) - cell_len(suffix))
    return (
        Content(label).stylize("bold $text-muted")
        + Content(rule).stylize("$panel")
        + Content(suffix).stylize(detail_style)
    )


class PaneHeading(Label, can_focus=False):
    """Clickable side-pane section heading that toggles its section without stealing focus."""

    ALLOW_SELECT = False

    def __init__(self, section: str, content: str | Content = "", **kwargs: Any) -> None:
        super().__init__(content, markup=False, **kwargs)
        self.section = section


class PlanLink(Label, can_focus=False):
    """Clickable /plan shortcut inside the side pane."""

    ALLOW_SELECT = False


class SidePane(VerticalScroll, can_focus=False):
    """The same read-only readings appear in the small-terminal F2 dialog."""

    class OpenPlan(Message):
        """Posted when the user clicks the side pane's full-plan link."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._collapsed: set[str] = set()
        self._state: PaneState | None = None

    def is_collapsed(self, section: str) -> bool:
        return section in self._collapsed

    def toggle_section(self, section: str) -> None:
        if section in self._collapsed:
            self._collapsed.remove(section)
        else:
            self._collapsed.add(section)
        if self._state is not None:
            self.show(self._state)

    def on_click(self, event: events.Click) -> None:
        if isinstance(event.widget, PaneHeading):
            event.stop()
            self.toggle_section(event.widget.section)
        elif isinstance(event.widget, PlanLink):
            event.stop()
            self.post_message(self.OpenPlan())

    def compose(self) -> ComposeResult:
        yield Label("", id="pane-conversation", markup=False)
        yield Label("", id="pane-location", markup=False)
        yield Label("", id="pane-metrics", markup=False)
        yield Label("", id="pane-token-cost", markup=False)
        yield PaneHeading(
            "context",
            heading("Context", collapsed=False),
            id="pane-context-heading",
            classes="pane-heading",
        )
        yield Label("", id="pane-context", markup=False)
        yield Label("", id="pane-gauge", markup=False)
        yield Label("", id="pane-setting", markup=False)
        yield Label("", id="pane-distance", markup=False)
        yield PaneHeading(
            "last_request",
            heading("Last request", collapsed=False),
            id="pane-reply-heading",
            classes="pane-heading",
        )
        yield Label("", id="pane-reply", markup=False)
        yield PaneHeading("plan", "", id="pane-plan-heading", classes="pane-heading")
        yield Label("", id="pane-plan", markup=False)
        yield PlanLink("↗ Full plan · /plan", id="pane-plan-open", markup=False)
        yield PaneHeading("tools", "", id="pane-tools-heading", classes="pane-heading")
        yield Label("", id="pane-tools", markup=False)
        yield PaneHeading("session", "", id="pane-session", classes="pane-heading")
        yield Label("", id="pane-counts", markup=False)
        yield PaneHeading(
            "workspace",
            heading("Workspace", collapsed=False),
            id="pane-workspace-heading",
            classes="pane-heading",
        )
        yield Label("", id="pane-workspace", markup=False)
        yield Label("", id="pane-notes", markup=False)

    def show(self, state: PaneState) -> None:
        self._state = state

        def update(key: str, value: str | Content, *, visible: bool = True) -> Label:
            label = self.query_one("#pane-" + key, Label)
            shown = visible and bool(value)
            label.display = shown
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
        update("token-cost", state.token_cost())

        prev_collapsed = False

        def set_heading(key: str, section: str, content: Content, *, first: bool = False) -> bool:
            nonlocal prev_collapsed
            label = update(key, content)
            if content:
                label.set_class(not first and prev_collapsed, "-tight")
                prev_collapsed = section in self._collapsed
            return section not in self._collapsed

        ctx_open = set_heading(
            "context-heading",
            "context",
            heading(
                "Context",
                state.context_summary() if "context" in self._collapsed else "",
                collapsed="context" in self._collapsed,
                detail_style="$text-warning" if state.warning else "$foreground",
            ),
            first=True,
        )
        update("context", state.usage(), visible=ctx_open)
        update("gauge", state.bar(), visible=ctx_open).set_class(state.warning, "-warn")
        update("setting", state.setting(), visible=ctx_open)
        update("distance", state.distance, visible=ctx_open).set_class(
            state.warning or bool(state.compact_status), "-warn"
        )

        reply_style = {"Failed": "$text-error", "Stopped": "$text-warning"}.get(
            state.outcome, "$foreground"
        )
        reply_open = set_heading(
            "reply-heading",
            "last_request",
            heading(
                "Last request",
                state.reply_summary() if "last_request" in self._collapsed else "",
                collapsed="last_request" in self._collapsed,
                detail_style=reply_style,
            ),
        )
        update("reply", state.reply(), visible=reply_open)

        plan_open = set_heading(
            "plan-heading",
            "plan",
            state.plan_heading(collapsed="plan" in self._collapsed),
        )
        update("plan", state.plan_items(), visible=plan_open)
        self.query_one("#pane-plan-open", Label).display = bool(state.plan) and plan_open

        tools_open = set_heading(
            "tools-heading",
            "tools",
            state.tools_heading(collapsed="tools" in self._collapsed),
        )
        update("tools", state.tools(), visible=tools_open)

        session_open = set_heading(
            "session",
            "session",
            state.session_heading(collapsed="session" in self._collapsed),
        )
        update("counts", state.counts(), visible=session_open)

        ws_style = (
            "$text-error" if state.unsafe else "$text-warning" if state.allow_all else "$foreground"
        )
        workspace_open = set_heading(
            "workspace-heading",
            "workspace",
            heading(
                "Workspace",
                state.workspace_summary() if "workspace" in self._collapsed else "",
                collapsed="workspace" in self._collapsed,
                detail_style=ws_style,
            ),
        )
        update("workspace", state.workspace(), visible=workspace_open)

        plural = "" if state.warnings == 1 else "s"
        update("notes", f"{state.warnings} warning{plural} · see Info" if state.warnings else "")
