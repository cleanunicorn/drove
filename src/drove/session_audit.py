"""Where the time of a saved chat session went, from the metadata saved with its messages.

Reads nothing but times, counts and outcomes, so a report never holds message content.
Sessions saved before drove recorded a value give None for it, never an estimate.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from drove.progress import TURN_OUTCOMES
from drove.session_export import full_conversation
from drove.sessions import Session, list_all_sessions

#: What a turn's time is split into. The parts do not overlap, so they add up.
TIME_PARTS = (
    "generation",
    "prompt",
    "waiting",
    "model_unsplit",
    "approvals",
    "tools",
    "sleeps",
    "timeouts",
    "other",
)

# A number right before < or > is a file descriptor, as in "sleep 30 2>/dev/null".
_SLEEP_RE = re.compile(r"(?<![\w./-])sleep((?:[ \t]+(?:\d+(?:\.\d+)?|\.\d+)[smhd]?(?![\w.<>]))+)")
_SLEEP_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_ERROR_KIND_RE = re.compile(r"[a-z]+(?:_[a-z0-9]+)*")
_TIMED_OUT = "Error: command timed out after "
_NOT_RUN = "Error: Tool not executed"
_TASK_TIMED_OUT_RE = re.compile(r"Task (\w+) status: timed out ")


@dataclass
class SessionAudit:
    """Totals for one session. A None means that the session does not say."""

    id: str
    model: str
    updated_at: str
    turns: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)
    errors: Counter[str] = field(default_factory=Counter)
    #: Turns that say how long they took. Without all of them, active_ms is a lower bound.
    timed_turns: int = 0
    active_ms: int = 0
    requests: int = 0
    timed_requests: int = 0
    #: Requests that only say how long they took in all.
    unsplit_requests: int = 0
    prompt_processed: int | None = None
    prompt_reused: int | None = None
    #: Calls that ran. Denied ones are not counted.
    tool_calls: int = 0
    timed_tool_calls: int = 0
    #: Foreground and background commands that were killed at their time limit.
    timed_out: int = 0
    background_timed_out: int = 0
    time_ms: dict[str, int | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "updated_at": self.updated_at,
            "turns": {
                "total": self.turns,
                "timed": self.timed_turns,
                "outcomes": dict(self.outcomes),
                "errors": dict(self.errors),
            },
            "requests": {
                "total": self.requests,
                "timed": self.timed_requests,
                "unsplit": self.unsplit_requests,
            },
            "prompt_tokens": {"processed": self.prompt_processed, "reused": self.prompt_reused},
            "tool_calls": {
                "total": self.tool_calls,
                "timed": self.timed_tool_calls,
                "timed_out": self.timed_out,
                "background_timed_out": self.background_timed_out,
            },
            "active_ms": self.active_ms,
            "time_ms": self.time_ms,
        }


def literal_sleep_seconds(command: str) -> float:
    """Seconds of ``sleep N`` written out in *command*. One inside a loop counts once."""
    return sum(
        float(value.rstrip("smhd")) * _SLEEP_UNITS.get(value[-1], 1)
        for match in _SLEEP_RE.finditer(command)
        for value in match[1].split()
    )


def _count(data: Any, key: str) -> int | None:
    value = data.get(key) if isinstance(data, dict) else None
    return value if type(value) is int and value >= 0 else None


def _command(call: Any) -> str | None:
    """The command of a foreground ``shell_execute`` *call*."""
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or function.get("name") != "shell_execute":
        return None
    try:
        args = json.loads(function.get("arguments") or "")
    except ValueError:
        return None
    if not isinstance(args, dict) or args.get("background"):
        return None
    command = args.get("command")
    return command if isinstance(command, str) else None


class _Tally:
    """Adds up one session, keeping what was absent apart from what was zero."""

    def __init__(self, session: Session) -> None:
        self.audit = SessionAudit(session.id, session.model, session.updated_at)
        self.time: Counter[str] = Counter()
        self.seen: set[str] = set()  # the parts that any message recorded
        self.killed: set[str] = set()  # background tasks, which several checks can report

    def add(self, part: str, ms: int) -> None:
        self.time[part] += ms
        self.seen.add(part)

    def reply(self, message: dict[str, Any]) -> None:
        """One request. The note that ends a paused turn was not one."""
        progress = message.get("progress")
        if isinstance(progress, dict) and progress.get("paused"):
            return
        request_ms = _count(progress, "request_ms")
        if request_ms is None and not any(
            message.get(key) for key in ("content", "thinking", "tool_calls")
        ):
            return  # stopped before it was sent
        self.audit.requests += 1
        prompt, generation = _count(progress, "prompt_ms"), _count(progress, "predicted_ms")
        if prompt is None or generation is None:
            if request_ms is not None:
                self.audit.unsplit_requests += 1
                self.add("model_unsplit", request_ms)
            return
        self.audit.timed_requests += 1
        self.add("prompt", prompt)
        self.add("generation", generation)
        if (waited := _count(progress, "wait_ms")) is not None:
            self.add("waiting", waited)
        for name, key in (("prompt_processed", "prompt_n"), ("prompt_reused", "cache_n")):
            if (tokens := _count(progress, key)) is not None:
                setattr(self.audit, name, (getattr(self.audit, name) or 0) + tokens)

    def tools(self, message: dict[str, Any], results: list[dict[str, Any]]) -> None:
        calls = message.get("tool_calls")
        runs = message.get("tool_runs")
        batches: dict[int, int] = {}
        for index, call in enumerate(calls if isinstance(calls, list) else ()):
            run = runs[index] if isinstance(runs, list) and index < len(runs) else None
            result = results[index].get("content") if index < len(results) else None
            result = result if isinstance(result, str) else ""
            if killed := _TASK_TIMED_OUT_RE.match(result):
                self.killed.add(killed[1])
            if (asked := _count(run, "approval_ms")) is not None:
                self.add("approvals", asked)
            if isinstance(runs, list):
                # A call stopped while it ran has no result of its own, but it has a clock.
                ran = isinstance(run, dict) and run.get("state") not in ("denied", "stopped")
            else:
                ran = not result.startswith(_NOT_RUN)
            if not ran:
                continue
            self.audit.tool_calls += 1
            timed_out = result.startswith(_TIMED_OUT)
            self.audit.timed_out += timed_out
            if not isinstance(run, dict) or "start" not in run:
                continue
            self.audit.timed_tool_calls += 1
            duration = _count(run, "duration_ms") or 0
            if isinstance(task := run.get("background"), dict):
                if task.get("status") == "timed out":
                    self.killed.add(str(task.get("id")))
                duration = 0
            # A background command runs beside the chat. Its time is the chat's only for as
            # long as the call itself took, which is a minute for one that was handed over.
            if (launch := _count(run, "launch_ms")) is not None:
                duration = launch
            if type(batch := run.get("batch")) is int:
                batches[batch] = max(batches.get(batch, 0), duration)
                continue
            slept = 0
            if (command := _command(call)) is not None:
                slept = min(duration, round(literal_sleep_seconds(command) * 1000))
            self.add("sleeps", slept)
            self.add("timeouts" if timed_out else "tools", duration - slept)
        for duration in batches.values():
            self.add("tools", duration)

    def turn(self, messages: list[dict[str, Any]]) -> None:
        """A user message and everything up to the next one."""
        before = self.time.total()
        for index, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            self.reply(message)
            results = []
            for result in messages[index + 1 :]:
                if result.get("role") != "tool":
                    break
                results.append(result)
            self.tools(message, results)
        spent = self.time.total() - before

        self.audit.turns += 1
        ended = messages[0].get("progress")
        outcome = ended.get("outcome") if isinstance(ended, dict) else None
        if outcome not in TURN_OUTCOMES:
            # The clocks of this version without its outcome: the turn is still running, or
            # drove was killed. Older sessions have neither.
            clocks = [m.get("progress") for m in messages if m.get("role") == "assistant"]
            outcome = (
                "unfinished"
                if any(_count(clock, "wait_ms") is not None for clock in clocks)
                else "not_recorded"
            )
        self.audit.outcomes[outcome] += 1
        if outcome == "error":
            assert isinstance(ended, dict)
            kind = ended.get("error")
            known = isinstance(kind, str) and _ERROR_KIND_RE.fullmatch(kind)
            self.audit.errors[str(kind) if known else "other"] += 1
        if (turn_ms := _count(ended, "turn_ms")) is not None:
            self.audit.timed_turns += 1
            self.add("other", max(0, turn_ms - spent))
            self.add("approvals", 0)  # an asked question would have been recorded
        self.audit.active_ms += max(turn_ms or 0, spent)

    def finish(self) -> SessionAudit:
        audit = self.audit
        audit.background_timed_out = len(self.killed)
        # Nothing to record is a zero. Something without a record is unknown.
        possible = {
            "generation": audit.requests,
            "prompt": audit.requests,
            "waiting": audit.requests,
            "model_unsplit": audit.requests - audit.timed_requests,
            "approvals": audit.turns,
            "tools": audit.tool_calls,
            "sleeps": audit.tool_calls,
            "timeouts": audit.tool_calls,
            "other": audit.turns,
        }
        if audit.timed_tool_calls:
            self.seen |= {"tools", "sleeps", "timeouts"}
        audit.time_ms = {
            part: self.time[part] if part in self.seen or not possible[part] else None
            for part in TIME_PARTS
        }
        return audit


def audit_session(session: Session) -> SessionAudit:
    """Add up *session*, including the turns that compactions archived."""
    tally = _Tally(session)
    turns: list[list[dict[str, Any]]] = []
    for message in full_conversation(session):
        if message.get("role") == "user" and not message.get("automated_check"):
            turns.append([message])
        elif turns:
            turns[-1].append(message)
    for turn in turns:
        tally.turn(turn)
    return tally.finish()


def audit_latest(sessions_dir: Path, count: int, *, model: str | None = None) -> list[SessionAudit]:
    """Audit the *count* most recently updated sessions, newest first."""
    sessions = [s for s in list_all_sessions(sessions_dir) if model is None or s.model == model]
    return [audit_session(session) for session in sessions[:count]]
