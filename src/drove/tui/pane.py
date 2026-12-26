"""drove chat's side-pane snapshot and plain-text diagnostics formatting.

The controller builds a ``PaneState`` snapshot; the Go client renders the live side
pane from its serialized fields, while narrow-terminal F2 stats and /context reuse
its formatted sections.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rich.cells import cell_len, chop_cells

from drove.chat_commands import _format_threshold
from drove.compaction import threshold_tokens
from drove.sessions import PlanItem, ToolStats

#: Terminals narrower than this keep the pane hidden (a wanted pane reappears on widen).
PANE_MIN_WIDTH = 120
#: Text cells used when formatting compact pane summaries and context meters.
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
    allow_limits: bool = False  # Allow all is on, but some tools still ask.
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

    def metrics(self) -> str:
        """Keep session output and the latest request rate together, even in a short split."""
        label = "Since fork" if self.since_fork else "Generated"
        speed = self.speed or "—"
        if cell_len(self.generated) + cell_len(speed) + 2 > PANE_TEXT_CELLS:
            # Keep long counts and the "chunks/s received" fallback intact.
            return f"{pair(label, self.generated)}\n{pair('Speed', speed)}"
        return f"{pair(label, 'Last speed')}\n{pair(self.generated, speed)}"

    def usage(self, *, show_percent: bool = True) -> str:
        prefix = "~" if self.context_estimated else ""
        if self.context_used is None:
            usage = "Not reported yet"
            if self.context_total:
                usage += f"\nWindow {self.context_total:,} tokens"
        elif not self.context_total:
            usage = f"{prefix}{self.context_used:,} tokens · size unknown"
        else:
            counts = f"{prefix}{self.context_used:,} / {self.context_total:,}"
            if show_percent:
                percent = f"{self.context_used / self.context_total:.0%}"
                usage = pair(counts, percent)
            else:
                usage = counts + " tokens"
        if prefix and self.context_used is not None:
            usage += "\nEstimated on resume" if self.resumed else "\nEstimated after compaction"
        return usage

    def setting(self) -> str:
        setting = _format_threshold(self.threshold) if self.threshold is not None else "off"
        return pair("Auto-compact", setting)

    def context_lines(self) -> str:
        return self.usage(show_percent=False) + "\n" + self.setting()

    def _mark_threshold(self, bar: str) -> str:
        if self.threshold is None:
            return bar
        marker = min(len(bar) - 1, round(self.threshold * len(bar)))
        return bar[:marker] + "┃" + bar[marker + 1 :]

    def bar(self) -> str:
        """A segmented meter with a distinct empty glyph for monochrome terminals."""
        if self.context_used is None or not self.context_total:
            return ""
        filled = round(PANE_TEXT_CELLS * max(0, min(1, self.context_used / self.context_total)))
        return self._mark_threshold("▮" * filled + "▯" * (PANE_TEXT_CELLS - filled))

    def gauge(self) -> str:
        if self.context_used is None or not self.context_total:
            return ""
        fraction = self.context_used / self.context_total
        bar = self._mark_threshold(gauge_bar(fraction))
        return f"{bar} {'~' if self.context_estimated else ''}{fraction:.0%}"

    def token_cost(self) -> str:
        """Cumulative token spend (in + out) and dollar cost when known."""
        rows: list[str] = []
        if self.cost_usd is not None:
            rows.append(pair("Token cost", self.cost_usd))
            if self.total_tokens:
                rows.append(pair("Total spent", self.total_tokens))
        elif self.total_tokens:
            rows.append(pair("Token cost", self.total_tokens))
        if self.input_tokens:
            rows.append(pair("Input", self.input_tokens))
        if rows and self.generated:
            rows.append(pair("Output", self.generated))
        return "\n".join(rows)

    def reply(self) -> str:
        if self.last_reply_at is None:
            return "None yet"
        rows = [pair(self.outcome, self.last_reply_at)]
        if self.prompt_tokens is not None and self.completion_tokens is not None:
            combined = f"{self.prompt_tokens:,} / {self.completion_tokens:,} tok"
            if cell_len("In / out") + cell_len(combined) + 1 <= PANE_TEXT_CELLS:
                rows.append(pair("In / out", combined))
            else:
                rows.append(pair("Input", f"{self.prompt_tokens:,} tok"))
                rows.append(pair("Output", f"{self.completion_tokens:,} tok"))
        elif self.prompt_tokens is not None:
            rows.append(pair("Input", f"{self.prompt_tokens:,} tok"))
        elif self.completion_tokens is not None:
            rows.append(pair("Output", f"{self.completion_tokens:,} tok"))
        if self.last_cost_usd is not None:
            rows.append(pair("Cost", self.last_cost_usd))
        if self.ttft is not None:
            rows.append(pair("First token of turn", self.ttft))
        return "\n".join(rows)

    def tools_heading(self, *, collapsed: bool | None = None) -> str:
        if not self.tool_stats.calls:
            return ""
        n = self.tool_stats.calls
        return heading("Tools", f"{n} call{'s' if n != 1 else ''}", collapsed=collapsed)

    def tools(self) -> str:
        stats = self.tool_stats
        if not stats.calls:
            return ""
        rows: list[str] = []
        if stats.timed:
            rows.append(pair("Total time", format_duration(stats.total_ms / 1000)))
            avg = format_duration((stats.avg_ms or 0.0) / 1000)
            last = format_duration((stats.last_ms or 0.0) / 1000)
            avg_last = f"{avg} · {last}"
            if cell_len("Avg / last") + cell_len(avg_last) + 1 <= PANE_TEXT_CELLS:
                rows.append(pair("Avg / last", avg_last))
            else:
                rows.append(pair("Avg time", avg))
                rows.append(pair("Last tool", last))
        if stats.failed:
            rows.append(pair("Failed", str(stats.failed)))
        if not rows:
            rows.append(pair("Timing", "Not recorded"))
        return "\n".join(rows)

    def plan_heading(self, *, collapsed: bool | None = None) -> str:
        if not self.plan:
            return ""
        done = sum(1 for item in self.plan if item.status == "completed")
        return heading("Plan", f"{done}/{len(self.plan)}", collapsed=collapsed)

    def plan_items(self) -> str:
        if not self.plan:
            return ""
        glyphs = {"completed": "✓", "in_progress": "▸", "pending": "○"}
        rows: list[str] = []
        max_text = max(1, PANE_TEXT_CELLS - 2)
        for item in self.plan:
            glyph = glyphs.get(item.status, "○")
            wrapped = _wrap_cells(" ".join(item.content.split()), max_text)
            rows.append(f"{glyph} {wrapped[0]}")
            for cont in wrapped[1:]:
                rows.append(f"  {cont}")
        return "\n".join(rows)

    def session_heading(self, *, collapsed: bool | None = None) -> str:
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
            return "Allow most" if self.allow_limits else "Allow all"
        return ""

    def counts(self) -> str:
        rows = [
            pair("In context", f"{self.messages} message{'s' if self.messages != 1 else ''}"),
            pair("Compactions", str(self.compactions)),
        ]
        if self.queued:
            rows.append(pair("Queued", str(self.queued)))
        return "\n".join(rows)

    def workspace(self) -> str:
        access = "Off · UNSAFE" if self.unsafe else self.workspace_summary() or "By rule"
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
    gap = max(1, PANE_TEXT_CELLS - cell_len(label) - cell_len(value))
    return f"{label}{' ' * gap}{value}"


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


def heading(title: str, detail: str = "", *, collapsed: bool | None = None) -> str:
    prefix = "" if collapsed is None else ("▸ " if collapsed else "▾ ")
    label = prefix + title.upper() + " "
    suffix = " " + detail if detail else ""
    rule = "─" * max(0, PANE_TEXT_CELLS - cell_len(label) - cell_len(suffix))
    return f"{label}{rule}{suffix}"
