"""Efficiency audit metrics for saved ``drove chat`` sessions."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from drove.compaction import RESTATED, restore_tool_outputs
from drove.sessions import Session, list_all_sessions

_SLEEP_RE = re.compile(r"\bsleep\s+(\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class SessionAudit:
    """Efficiency summary for one saved session."""

    id: str
    model: str
    updated_at: str
    requests: int
    prompt_tokens: int
    completion_tokens: int
    compactions_tools: int
    compactions_summary: int
    tool_calls: int
    tool_failures: int
    single_call_steps: int
    multi_call_steps: int
    duplicate_reads: int
    recoveries: int
    verification_nudges: int
    sleep_seconds: float
    read_truncations: int
    cache_tokens: int
    evaluated_prompt_tokens: int

    @property
    def single_call_pct(self) -> float | None:
        total = self.single_call_steps + self.multi_call_steps
        return round(100.0 * self.single_call_steps / total, 1) if total else None

    @property
    def cache_hit_pct(self) -> float | None:
        total = self.cache_tokens + self.evaluated_prompt_tokens
        return round(100.0 * self.cache_tokens / total, 1) if total else None

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "single_call_pct": self.single_call_pct,
            "cache_hit_pct": self.cache_hit_pct,
        }


def audit_session(session: Session) -> SessionAudit:
    """Compute efficiency KPIs across archived and live turns of *session*."""
    messages = [
        m
        for record in session.compactions
        if record.get("kind") == "summary"
        for m in record.get("messages", [])
        if not m.get(RESTATED)
    ]
    messages.extend(m for m in session.messages if not m.get(RESTATED))
    messages = restore_tool_outputs(messages, session.compactions)

    compactions_tools = sum(1 for c in session.compactions if c.get("kind") == "tools")
    compactions_summary = sum(1 for c in session.compactions if c.get("kind") == "summary")

    tool_calls = tool_failures = single_call_steps = multi_call_steps = 0
    duplicate_reads = repeat_read_events = recoveries = verification_nudges = read_truncations = 0
    turn_dups = turn_recs = 0
    cache_tokens = evaluated_prompt_tokens = 0
    sleep_seconds = 0.0

    # Verification nudges are marked both automated_check and restated, so inspect raw stream too.
    all_raw = [
        m
        for record in session.compactions
        if record.get("kind") == "summary"
        for m in record.get("messages", [])
    ] + list(session.messages)
    for m in all_raw:
        if (
            m.get("role") == "user"
            and m.get("automated_check")
            and "[Verification]" in str(m.get("content", ""))
        ):
            verification_nudges += 1

    call_names: dict[str, str] = {}
    for msg in messages:
        role = msg.get("role")
        if role == "user" and not msg.get("automated_check"):
            duplicate_reads += turn_dups
            recoveries += turn_recs
            turn_dups = turn_recs = 0
        elif role == "assistant":
            progress = msg.get("progress")
            if isinstance(progress, dict):
                if type(progress.get("cache_n")) is int:
                    cache_tokens += progress["cache_n"]
                if type(progress.get("prompt_n")) is int:
                    evaluated_prompt_tokens += progress["prompt_n"]
                if type(progress.get("duplicate_reads")) is int:
                    turn_dups = max(turn_dups, progress["duplicate_reads"])
                if type(progress.get("recoveries")) is int:
                    turn_recs = max(turn_recs, progress["recoveries"])
            calls = msg.get("tool_calls") or []
            runs = msg.get("tool_runs") or []
            if len(calls) == 1:
                single_call_steps += 1
            elif len(calls) > 1:
                multi_call_steps += 1
            for idx, call in enumerate(calls):
                if not isinstance(call, dict):
                    continue
                tool_calls += 1
                if idx < len(runs) and isinstance(runs[idx], dict):
                    if runs[idx].get("state") == "failed":
                        tool_failures += 1
                fn = call.get("function", {})
                if not isinstance(fn, dict):
                    continue
                name = str(fn.get("name", ""))
                cid = call.get("id")
                if isinstance(cid, str):
                    call_names[cid] = name
                if name == "shell_execute":
                    try:
                        args = json.loads(str(fn.get("arguments", "")))
                    except ValueError:
                        args = None
                    if isinstance(args, dict) and isinstance(args.get("command"), str):
                        for match in _SLEEP_RE.findall(args["command"]):
                            sleep_seconds += float(match)
        elif role == "tool":
            cid = msg.get("tool_call_id")
            content = str(msg.get("content", ""))
            if isinstance(cid, str) and call_names.get(cid) == "read_file":
                if "[more lines:" in content:
                    read_truncations += 1
            progress = msg.get("progress")
            if isinstance(progress, dict) and progress.get("repeat_read"):
                repeat_read_events += 1

    duplicate_reads += turn_dups
    recoveries += turn_recs

    return SessionAudit(
        id=session.id,
        model=session.model,
        updated_at=session.updated_at,
        requests=session.generation.requests,
        prompt_tokens=session.generation.prompt_tokens,
        completion_tokens=session.generation.tokens,
        compactions_tools=compactions_tools,
        compactions_summary=compactions_summary,
        tool_calls=tool_calls,
        tool_failures=tool_failures,
        single_call_steps=single_call_steps,
        multi_call_steps=multi_call_steps,
        duplicate_reads=max(duplicate_reads, repeat_read_events),
        recoveries=recoveries,
        verification_nudges=verification_nudges,
        sleep_seconds=round(sleep_seconds, 1),
        read_truncations=read_truncations,
        cache_tokens=cache_tokens,
        evaluated_prompt_tokens=evaluated_prompt_tokens,
    )


def audit_sessions(
    sessions_dir: Path,
    *,
    model: str | None = None,
    limit: int = 10,
    min_requests: int = 1,
) -> list[SessionAudit]:
    """Audit the newest saved sessions (newest first) matching the filters."""
    audits: list[SessionAudit] = []
    for session in list_all_sessions(sessions_dir):
        if model is not None and session.model != model:
            continue
        if session.generation.requests < min_requests:
            continue
        audits.append(audit_session(session))
        if limit > 0 and len(audits) >= limit:
            break
    return audits
