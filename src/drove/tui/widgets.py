"""Transcript item, tool-call, shell-command, and queued-prompt models for drove chat."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from drove.chat_images import ImageAttachment
from drove.tools import USER_COMMAND_TIMEOUT, BackgroundRun, background_run, launched_task
from drove.tui.pane import format_duration
from drove.tui.previews import (
    TOOL_DENIED,
    _preview_arguments,
    _truncate,
    format_tool_body,
    format_tool_target,
    shell_details,
    summarize_result,
)


def _monotonic() -> float:
    import drove.tui as _tui

    return float(_tui.time.monotonic())


@dataclass
class TurnSummary:
    """Mutable footer text attached to a completed assistant turn."""

    text: str


class ToolCallEntry:
    """One tool call, updated in place from preparation through completion."""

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
        self.tool_name = name
        self.arguments = arguments
        self.result = result
        self.diff = diff
        self.started: float | None = None
        self.started_at: datetime | None = None
        self.ended_at: datetime | None = None
        self.duration_ms: int | None = None
        self.last_output_at: datetime | None = None
        # Time the user took to answer this call's permission question, if it asked one.
        self.approval_ms: int | None = None
        self.expanded = expanded
        self._live_output: str | None = None
        # Calls of one reply that ran at the same time share a number.
        self.batch: int | None = None
        # The command this call launched in the background, as last polled.
        self.background: BackgroundRun | None = None
        if preparing:
            self.state = "preparing"
        elif result is None:
            self.state = "pending"
        else:
            self.state = "denied" if result == TOOL_DENIED else "finished"

    def elapsed(self) -> int:
        if self.duration_ms is not None:
            return self.duration_ms // 1000
        return max(0, int(_monotonic() - self.started)) if self.started is not None else 0

    def elapsed_ms(self) -> int:
        if self.duration_ms is not None:
            return self.duration_ms
        if self.started is None:
            return 0
        return max(0, round((_monotonic() - self.started) * 1000))

    def launched_task(self) -> str | None:
        """The ID of the background task this call started, if it started one."""
        return launched_task(self.result or "") if self.tool_name == "shell_execute" else None

    def poll_background(self) -> None:
        """Refresh the launched command's clock. Its last known state outlives the task."""
        if self.background is not None and self.background.status != "running":
            return
        if (task_id := self.launched_task()) is not None:
            self.background = background_run(task_id) or self.background

    def shown_state(self) -> str:
        """The state to display: a launch takes that of the command it started."""
        return self.state if self.background is None else self.background.state

    def shown_seconds(self) -> float | None:
        """The final run time to display, or None while there is none."""
        if self.background is not None:
            return None if self.background.status == "running" else self.background.seconds
        return self.duration_ms / 1000 if self.duration_ms is not None else None

    def answered(self, seconds: float) -> None:
        """Count time the user took to answer a permission question, apart from the run."""
        self.approval_ms = (self.approval_ms or 0) + round(seconds * 1000)
        if self.started is not None:
            self.started += seconds  # fetch_url asked about a redirect while it ran

    def run_record(self) -> dict[str, Any] | None:
        asked = {} if self.approval_ms is None else {"approval_ms": self.approval_ms}
        if self.started_at is None or self.ended_at is None:
            return {"state": self.state, **asked} if asked else None
        if (task_id := self.launched_task()) is not None:
            # The command is still going: settle_background_run() adds how it ends.
            return {
                "start": self.started_at.isoformat(timespec="seconds"),
                "state": "running",
                "background": {"id": task_id},
                # How long the chat waited before the command went on in the background.
                "launch_ms": self.duration_ms or 0,
                **asked,
            }
        record = {
            "start": self.started_at.isoformat(timespec="seconds"),
            "end": self.ended_at.isoformat(timespec="seconds"),
            "duration_ms": self.duration_ms,
            "state": self.state,
            **asked,
        }
        if self.batch is not None:
            record["batch"] = self.batch
        return record

    def restore_run(self, data: object) -> None:
        """Old sessions have only a result. Ignore incomplete or malformed clocks."""
        if not isinstance(data, dict):
            return
        # Headless runs of older versions saved the batch without clocks.
        if type(batch := data.get("batch")) is int:
            self.batch = batch
        task = data.get("background")
        if self.launched_task() is not None and not (isinstance(task, dict) and "status" in task):
            # Only the launch was recorded. Its few milliseconds and success are not the
            # command's, so show when it started and nothing about how it ended.
            try:
                self.started_at = datetime.fromisoformat(data["start"])
            except KeyError, TypeError, ValueError:
                pass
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
        self.state = state
        if isinstance(task, dict) and isinstance(status := task.get("status"), str):
            code = task.get("returncode")
            self.background = BackgroundRun(
                status, duration / 1000, code if type(code) is int else None
            )

    def _timing(self) -> str:
        if self.started_at is None:
            return ""
        end, seconds = self.ended_at, self.shown_seconds()
        if self.background is not None:
            end = self.started_at + timedelta(seconds=seconds) if seconds is not None else None
        fmt = "%Y-%m-%d %H:%M:%S" if end and end.date() != self.started_at.date() else "%H:%M:%S"
        parts = [f"Started {self.started_at.strftime(fmt)}"]
        if end and seconds is not None:
            parts.extend([f"ended {end.strftime(fmt)}", format_duration(seconds)])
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

    def _target(self) -> str:
        if self.state == "preparing":
            return _preview_arguments(self.arguments)
        stat = self.diff[0] if self.diff is not None else None
        return format_tool_target(self.tool_name, self.arguments, diff_stat=stat)

    def _title_text(self) -> str:
        name = self.tool_name
        target = self._target()
        spaced = f"  {target}" if target else ""
        if (run := self.background) is not None:
            mark = {"running": "⟳", "done": "✓", "failed": "✗"}.get(self.shown_state(), "⊘")
            outcome = run.status
            if outcome == "running":
                outcome += f" {int(run.seconds)}s"
            elif run.returncode is not None:
                outcome = f"exit {run.returncode}"
            failed = " failed" if self.shown_state() == "failed" else ""
            return f"{mark} {name}{failed}{spaced} → {outcome}"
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

    def set_diff(self, diff: tuple[str, str] | None) -> None:
        self.diff = diff

    def search_text(self) -> str:
        """The raw text find searches: tool name, arguments, diff, and result."""
        diff = self.diff[1] if self.diff is not None else ""
        return "\n".join((self.tool_name, self.arguments, diff, self.result or ""))

    def ready(self) -> None:
        """The model finished writing the call: it now waits for approval and its turn."""
        self.state = "pending"

    def start(self) -> None:
        self.started_at = datetime.now()
        self.started = _monotonic()
        self.state = "running"

    def finish(self, result: str | None, state: str) -> None:
        if self.started is not None and self.ended_at is None:
            self.duration_ms = max(0, round((_monotonic() - self.started) * 1000))
            self.ended_at = datetime.now()
        self.result = result
        if result is not None:
            # The result replaces the live output; a stopped tool keeps what it printed.
            self._live_output = None
        self.state = state


def batch_state(tools: Sequence[ToolCallEntry]) -> str:
    """One state for calls that ran together: unfinished work first, then the worst outcome."""
    states = {tool.state for tool in tools}
    if states & {"preparing", "pending", "running"}:
        return "running"
    for state in ("failed", "interrupted", "stopped", "denied", "finished"):
        if state in states:
            return state
    return "done"


def batch_title(tools: Sequence[ToolCallEntry]) -> str:
    """``⟳ 3 in parallel · 1 done, 2 running · 2s``, or the outcome and longest duration."""
    state = batch_state(tools)
    mark = {"running": "⟳", "done": "✓", "failed": "✗", "finished": "⚙"}.get(state, "⊘")
    counts = Counter(
        "running" if tool.state in {"preparing", "pending"} else tool.state for tool in tools
    )
    parts = [f"{mark} {len(tools)} in parallel"]
    if state not in {"done", "finished"}:
        order = ("done", "failed", "denied", "interrupted", "stopped", "running")
        parts.append(", ".join(f"{counts[name]} {name}" for name in order if counts[name]))
    if state == "running":
        parts.append(f"{max(tool.elapsed() for tool in tools)}s")
    elif durations := [tool.duration_ms for tool in tools if tool.duration_ms is not None]:
        parts.append(format_duration(max(durations) / 1000))
    return " · ".join(parts)


class ShellCommandEntry(ToolCallEntry):
    """A command the user ran with ``!cmd``: its live output, then its result and exit state."""

    def __init__(self, command: str, *, shared: bool) -> None:
        super().__init__("shell_execute", json.dumps({"command": command}))
        self.command = command
        self.shared = shared
        self.output = ""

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

    def finish_command(self, summary: str, output: str, state: str) -> None:
        self.output = output
        self.finish(summary, state)


class Message:
    """Transcript message retaining source text, thinking, tool calls, and turn summary."""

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
        self._role = role
        self.timestamp = timestamp
        self.continuation = continuation
        self.tool_only = False
        self._thinking_display = thinking_display
        self._stopped = stopped
        self._model = model
        self._content = content
        self._thinking = ""
        self.tools: list[ToolCallEntry] = []
        self.summary: TurnSummary | None = None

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

    def mark_stopped(self) -> None:
        self._stopped = True
        self.continuation = False

    async def append_text(self, chunk: str) -> None:
        self._content += chunk

    async def finish_text(self) -> None:
        pass

    async def append_thinking(self, chunk: str) -> None:
        self._thinking += chunk

    def finish_thinking(self) -> None:
        pass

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
        entry = ToolCallEntry(
            name, arguments, result, preparing=preparing, diff=diff, expanded=expanded
        )
        self.tools.append(entry)
        return entry


@dataclass
class QueuedPrompt:
    id: int
    text: str
    typed: str = ""  # what the user typed (``//`` escape kept); restored when taken back
    images: tuple[ImageAttachment, ...] = field(default=())
