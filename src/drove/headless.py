"""Headless ``drove chat -p TASK``: one task, the chat's tool loop, no TUI and no prompts.

The final assistant reply goes to stdout and progress (tool starts and ends, denials,
errors) to stderr, or, with ``--json``, one JSON event per line on stdout. A tool call
that the TUI would ask about is denied, because nobody can answer: only saved
``allowed_tools`` grants or ``--dangerously-skip-permissions`` let it run. Every run is
saved as a normal chat session, so ``-r`` continues it in the TUI or headlessly.

With auto-compaction on (``tui_auto_compact``, shared with the TUI), the run compacts
its history as the TUI does inside a reply: past the threshold after a round of tool
calls, and once when the endpoint rejects a request as longer than the context.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from drove.chat_images import payload_messages, referenced_assets
from drove.chat_models import fetch_context_length
from drove.compaction import (
    apply_summary,
    past_threshold,
    pending_tokens,
    summary_request,
    turn_summary_span,
    worth_summarising,
)
from drove.sessions import Session, new_session, read_asset, save_session, session_endpoint
from drove.tool_policy import (
    Grant,
    PolicyContext,
    cap_output,
    cap_tool_messages,
    decide,
    fetch_origins,
    is_local_endpoint,
    read_roots,
)
from drove.tools import (
    OriginApproval,
    ToolContext,
    ToolFailure,
    execute_tool,
    stop_background_tasks,
)
from drove.tui.previews import _context_used
from drove.tui.stream import ContextOverflowError, _chat_error, stream_chat_events

#: Version of the ``--json`` event stream, sent in the first (``session``) event.
SCHEMA_VERSION = 1

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2  # could not start: bad arguments, no model, no task, no session to resume
EXIT_INTERRUPTED = 130

HEADLESS_DENIED = (
    "Error: Tool call denied. drove chat is running non-interactively (-p), so nobody "
    "can approve this call; it needs a saved allowed_tools grant or "
    "--dangerously-skip-permissions. Continue without it."
)
_NOT_RUN = "Error: Tool not executed because the reply was stopped."
_PREVIEW_CHARS = 200


@dataclass
class HeadlessRun:
    """Everything one headless run needs; the CLI builds it from flags and config."""

    base_url: str
    model: str
    task: str
    sessions_dir: Path
    api_key: str | None = None
    system_prompt: str | None = None
    resume_session: Session | None = None
    grants: frozenset[Grant] = frozenset()
    skip_permissions: bool = False
    json_output: bool = False
    auto_compact: bool = False
    auto_compact_threshold: float = 0.8
    cwd: Path = field(default_factory=lambda: Path.cwd().resolve())


class _Output:
    """Writes plain progress to stderr, or JSON events to stdout, flushing each line."""

    def __init__(self, json_output: bool, stdout: TextIO, stderr: TextIO) -> None:
        self.json = json_output
        self._stdout = stdout
        self._stderr = stderr

    def event(self, kind: str, **data: Any) -> None:
        if self.json:
            self._stdout.write(json.dumps({"type": kind, **data}, ensure_ascii=False) + "\n")
            self._stdout.flush()

    def progress(self, message: str) -> None:
        """Human progress on stderr; silent in JSON mode, where events carry it."""
        if not self.json:
            self.note(message)

    def note(self, message: str) -> None:
        """Always on stderr: denials and errors must be visible in either mode."""
        self._stderr.write(f"drove: {message}\n")
        self._stderr.flush()

    def reply(self, text: str) -> None:
        if not self.json:
            self._stdout.write(text if text.endswith("\n") or not text else text + "\n")
            self._stdout.flush()


def _preview(arguments: str) -> str:
    text = " ".join(arguments.split())
    return text if len(text) <= _PREVIEW_CHARS else text[: _PREVIEW_CHARS - 1] + "…"


def _origin_approver(run: HeadlessRun, out: _Output) -> OriginApproval:
    """Approve an origin met mid-fetch (a redirect) only if saved grants or the flag allow it.

    Called from the tool's worker thread; it never blocks waiting for anyone.
    """

    def approve(origin: str, internal: bool) -> bool:
        if run.skip_permissions:
            return True
        if any(
            g.tool == "fetch_url" and g.origin == origin and (not internal or g.internal)
            for g in run.grants
        ):
            return True
        out.note(f"denied fetch_url redirect to {origin}: needs approval (headless)")
        return False

    return approve


class _Agent:
    def __init__(self, run: HeadlessRun, out: _Output) -> None:
        self.run = run
        self.out = out
        endpoint = session_endpoint(run.base_url)
        if run.resume_session is not None:
            session = run.resume_session
            if session.model != run.model:
                raise ValueError("Saved conversation belongs to a different model.")
            if session.endpoint not in {None, endpoint}:
                raise ValueError("Saved conversation belongs to a different endpoint.")
            session.endpoint = endpoint
            self.history = cap_tool_messages(session.messages)
        else:
            session = new_session(run.model, run.system_prompt, endpoint=endpoint, cwd=run.cwd)
            self.history = list(session.messages)
        self.session = session
        self.policy = PolicyContext(
            run.cwd, not is_local_endpoint(run.base_url), run.grants, False, False
        )
        self.record: dict[str, Any] = {}
        self.committed = False
        self.reply = ""
        self.usage: dict[str, int] = {}
        # The latest reply's usage, for the auto-compaction threshold.
        self.last_usage: dict[str, int] = {}
        self.context_length: int | None = None
        # A failed or empty summary turns auto-compaction off for the rest of the run.
        self.compact_failed = False
        self.interrupted = False

    def _new_record(self) -> None:
        self.record = {"role": "assistant", "content": ""}
        # Compacted replies count too: a summary may have replaced every labelled one.
        archived = (m for r in self.session.compactions for m in r["messages"])
        if any("model" in msg for msg in [*self.history, *archived]):
            self.record["model"] = self.run.model
        self.committed = False

    def _commit(self) -> None:
        if not self.committed:
            self.history.append(self.record)
            self.committed = True

    def _finish_tool_history(self) -> None:
        """Give every tool call of the last assistant message a result, so the history
        stays a valid request when the session is resumed."""
        if not self.committed:
            return
        start = next(i for i, msg in enumerate(self.history) if msg is self.record)
        done = {m.get("tool_call_id") for m in self.history[start + 1 :] if m["role"] == "tool"}
        for call in self.record.get("tool_calls", []):
            if call["id"] not in done:
                self.history.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": _NOT_RUN}
                )

    def save(self) -> None:
        self.session.messages = list(self.history)
        save_session(self.run.sessions_dir, self.session)

    async def _stream(self) -> dict[int, dict[str, str]]:
        tool_calls: dict[int, dict[str, str]] = {}
        usage: dict[str, int] = {}
        messages: list[dict[str, Any]] = self.history
        if referenced_assets(messages):
            # A resumed session's images are references to files beside it; send their data.
            session, sessions_dir = self.session, self.run.sessions_dir
            messages = await asyncio.to_thread(
                payload_messages,
                messages,
                lambda asset: read_asset(sessions_dir, session, asset),
            )
        stream = stream_chat_events(
            base_url=self.run.base_url,
            model=self.run.model,
            messages=messages,
            api_key=self.run.api_key,
        )
        async with aclosing(stream) as events:
            async for event in events:
                kind = event["kind"]
                if kind == "usage":
                    usage = event["usage"]
                elif kind == "thinking":
                    self.record["thinking"] = self.record.get("thinking", "") + event["chunk"]
                    self.out.event("thinking", delta=event["chunk"])
                elif kind == "content":
                    self.record["content"] += event["chunk"]
                    self.out.event("text", delta=event["chunk"])
                elif kind == "tool_call":
                    call = tool_calls.setdefault(
                        event["index"], {"id": "", "name": "", "arguments": ""}
                    )
                    for key in ("id", "name"):
                        if event.get(key):
                            call[key] = event[key]
                    call["arguments"] += event.get("arguments", "")
        self.last_usage = usage
        if usage:
            for key, value in usage.items():
                self.usage[key] = self.usage.get(key, 0) + value
            self.out.event("usage", **usage)
        return tool_calls

    async def _run_tool(self, call: dict[str, str]) -> tuple[str, str]:
        """Run or deny one call; returns its result text and status."""
        name, arguments = call["name"], call["arguments"]
        self.out.event("tool_start", id=call["id"], name=name, arguments=arguments)
        decision = decide(name, arguments, self.policy)
        if decision.prompt and not self.run.skip_permissions:
            why = f" ({decision.reason})" if decision.reason else ""
            self.out.note(f"denied {name} {_preview(arguments)}: needs approval{why}")
            self.out.event("tool_end", id=call["id"], name=name, status="denied")
            return HEADLESS_DENIED, "denied"
        self.out.progress(f"running {name} {_preview(arguments)}")
        grant = decision.grant
        origins, internal_origins = fetch_origins(self.policy, grant)
        stop = threading.Event()
        context = ToolContext(
            cwd=self.run.cwd,
            read_roots=read_roots(name, self.policy, grant),
            write_roots=(Path(grant.directory),)
            if name == "write_file" and grant is not None and grant.directory is not None
            else None,
            approved_origins=origins,
            internal_origins=internal_origins,
            approve_origin=_origin_approver(self.run, self.out),
            stop=stop,
        )
        # A started tool cannot be undone: on interrupt, kill a running shell command,
        # wait for the tool and keep its real result, as the TUI does, so a resumed
        # session never misstates what ran.
        task = asyncio.ensure_future(
            asyncio.to_thread(execute_tool, name, arguments, context=context)
        )
        try:
            while True:
                try:
                    result = await asyncio.shield(task)
                    break
                except asyncio.CancelledError:
                    if task.done() and task.cancelled():
                        raise
                    stop.set()
                    if not self.interrupted:
                        self.out.note(f"interrupted; waiting for {name} to finish")
                    self.interrupted = True
        except BaseException:
            self.out.event("tool_end", id=call["id"], name=name, status="failed")
            raise
        status = "failed" if isinstance(result, ToolFailure) else "done"
        self.out.progress(f"{name} {status}")
        self.out.event("tool_end", id=call["id"], name=name, status=status)
        return str(result), status

    async def _compact(self, *, forced: bool = False) -> bool:
        """Summarise all but the latest tool call, carrying the task; True if it did.

        *forced* (the endpoint rejected the request as too long) summarises the latest
        call too, for the most room, and never skips; otherwise it is skipped when that
        would free too little to matter.
        """
        cut = turn_summary_span(self.history, keep_latest=not forced)
        if cut is None or not (forced or worth_summarising(self.history, cut.span)):
            return False
        self.out.progress("compacting the conversation")
        chunks: list[str] = []
        try:
            stream = stream_chat_events(
                base_url=self.run.base_url,
                model=self.run.model,
                messages=summary_request(self.history, cut.span),
                api_key=self.run.api_key,
                tools=False,
            )
            async with aclosing(stream) as events:
                async for event in events:
                    if event["kind"] == "content":
                        chunks.append(event["chunk"])
        except Exception as exc:
            reason = f"Could not compact: {_chat_error(exc, self.run.base_url)}"
            return self._compact_failed(reason)
        summary = "".join(chunks).strip()
        if not summary:
            return self._compact_failed("The model returned an empty summary.")
        result = apply_summary(self.history, cut.span, summary, cut.carried)
        self.history = result.history
        self.session.compactions.append(
            {
                "kind": "summary",
                "at": datetime.now().isoformat(timespec="seconds"),
                "summary": summary,
                "messages": result.archived,
            }
        )
        self.last_usage = {}
        count = len(result.archived)
        self.out.progress(f"compacted {count} messages into a summary")
        self.out.event("compaction", messages=count)
        return True

    def _compact_failed(self, reason: str) -> bool:
        self.out.note(f"{reason} Auto-compaction is off for the rest of this run.")
        self.compact_failed = True
        return False

    async def _reply(self) -> dict[int, dict[str, str]]:
        """Stream one reply; a request rejected as too long is compacted and resent once."""
        try:
            return await self._stream()
        except ContextOverflowError:
            if not self.run.auto_compact or not await self._compact(forced=True):
                raise
        return await self._stream()

    async def turn(self) -> None:
        if self.run.auto_compact:
            self.context_length = await fetch_context_length(
                self.run.base_url, self.run.api_key, self.run.model
            )
        self.history.append({"role": "user", "content": self.run.task})
        while True:
            self._new_record()
            tool_calls = await self._reply()
            if not tool_calls:
                self._commit()
                self.reply = self.record["content"]
                return
            order = sorted(tool_calls)
            calls = [tool_calls[index] for index in order]
            self.record["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
                for call in calls
            ]
            self._commit()
            for call in calls:
                result, _status = await self._run_tool(call)
                self.history.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": cap_output(result)}
                )
                if self.interrupted:
                    raise asyncio.CancelledError
            self.save()
            if (
                self.run.auto_compact
                and not self.compact_failed
                and past_threshold(
                    _context_used(self.last_usage),
                    pending_tokens(self.history),
                    self.context_length,
                    self.run.auto_compact_threshold,
                )
            ):
                await self._compact()


async def run_headless(
    run: HeadlessRun, *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> int:
    """Run *run.task* to its final reply and return the process exit code."""
    out = _Output(run.json_output, stdout or sys.stdout, stderr or sys.stderr)
    try:
        agent = _Agent(run, out)
    except ValueError as exc:
        out.note(str(exc))
        return EXIT_USAGE
    out.event(
        "session",
        schema=SCHEMA_VERSION,
        session_id=agent.session.id,
        model=run.model,
        endpoint=agent.session.endpoint,
        cwd=str(run.cwd),
        resumed=run.resume_session is not None,
        skip_permissions=run.skip_permissions,
    )
    status, code, message = "success", EXIT_OK, None
    try:
        await agent.turn()
    except asyncio.CancelledError, KeyboardInterrupt:
        status, code, message = "interrupted", EXIT_INTERRUPTED, "Interrupted."
        stop_background_tasks()  # in their own process groups, they would outlive the run
    except Exception as exc:
        status, code, message = "error", EXIT_ERROR, _chat_error(exc, run.base_url)
    if code != EXIT_OK:
        if status == "interrupted":
            agent.record["stopped"] = True
            agent._commit()
        elif agent.record.get("content") or agent.record.get("thinking"):
            agent._commit()
        agent._finish_tool_history()
    try:
        agent.save()
    except Exception as exc:
        out.note(f"Could not save the session: {exc}")
        if code == EXIT_OK:
            status, code, message = "error", EXIT_ERROR, f"Could not save the session: {exc}"
    if message is not None:
        out.note(message)
    if code == EXIT_OK:
        out.reply(agent.reply)
    out.event(
        "result",
        status=status,
        reply=agent.reply,
        session_id=agent.session.id,
        usage=agent.usage,
        error=message if status == "error" else None,
        exit_code=code,
    )
    return code
