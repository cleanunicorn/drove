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
import signal
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, TextIO

from drove.agent_loop import HEADLESS_DENIED as HEADLESS_DENIED
from drove.agent_loop import AgentLoop, AgentRun
from drove.agent_loop import _origin_approver as _origin_approver
from drove.chat_models import fetch_context_length
from drove.tools import execute_tool, stop_background_tasks
from drove.tui.stream import _chat_error, stream_chat_events

HeadlessRun = AgentRun

#: Version of the ``--json`` event stream, sent in the first (``session``) event.
SCHEMA_VERSION = 1

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2  # could not start: bad arguments, no model, no task, no session to resume
EXIT_INTERRUPTED = 130


class _Output:
    """Writes plain progress to stderr, or JSON events to stdout, flushing each line."""

    def __init__(self, json_output: bool, stdout: TextIO, stderr: TextIO) -> None:
        self.json = json_output
        self._stdout = stdout
        self._stderr = stderr

    async def event(self, kind: str, **data: Any) -> None:
        # Preserve the versioned headless schema. Tool output stays in history.
        if self.json and kind != "tool_running":
            data.pop("output", None)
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


@contextmanager
def _termination() -> Iterator[list[int]]:
    """Let SIGTERM and SIGHUP cancel this task, as asyncio does for Ctrl+C.

    By default they end the process at once, and the commands it started live on. Yields the
    signals received. One that is ignored, as SIGHUP is under nohup, stays ignored.
    """
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    assert task is not None
    received: list[int] = []
    handled: list[signal.Signals] = []

    def cancel(number: int) -> None:
        received.append(number)
        task.cancel()

    for number in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(number) != signal.SIG_DFL:
            continue
        try:
            loop.add_signal_handler(number, cancel, number)
        except ValueError, RuntimeError, NotImplementedError:
            continue  # not in the main thread
        handled.append(number)
    try:
        yield received
    finally:
        for number in handled:
            loop.remove_signal_handler(number)


async def _stop_commands(owner: str) -> tuple[int, bool]:
    """Stop this run's background commands and wait until they are gone.

    They run in sessions of their own and would outlive the run, while the threads that
    kill them end with it. So an interrupt does not cut the wait short; the result has the
    number stopped and whether there was one.
    """
    cleanup = asyncio.ensure_future(asyncio.to_thread(stop_background_tasks, owner, wait=True))
    interrupted = False
    while True:
        try:
            return await asyncio.shield(cleanup), interrupted
        except asyncio.CancelledError:
            if cleanup.cancelled():
                raise
            interrupted = True


async def run_headless(
    run: HeadlessRun, *, stdout: TextIO | None = None, stderr: TextIO | None = None
) -> int:
    """Run *run.task* to its final reply and return the process exit code."""
    out = _Output(run.json_output, stdout or sys.stdout, stderr or sys.stderr)
    try:
        agent = AgentLoop(
            run,
            out,
            stream=stream_chat_events,
            execute=execute_tool,
            context_size=fetch_context_length,
        )
    except ValueError as exc:
        out.note(str(exc))
        return EXIT_USAGE
    await out.event(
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
    with _termination() as signals:
        try:
            await agent.prompt(run.task)
            if agent.paused:
                status, code, message = "error", EXIT_ERROR, agent.reply
        except asyncio.CancelledError, KeyboardInterrupt:
            status, code, message = "interrupted", EXIT_INTERRUPTED, "Interrupted."
        except Exception as exc:
            status, code, message = "error", EXIT_ERROR, _chat_error(exc, run.base_url)
        finally:
            stopped, interrupted = await _stop_commands(agent.background_owner)
            if interrupted:
                status, code, message = "interrupted", EXIT_INTERRUPTED, "Interrupted."
    if status == "interrupted" and signals:
        code = 128 + signals[0]
    if stopped:
        plural = "" if stopped == 1 else "s"
        out.note(f"stopped {stopped} background command{plural} still running at the end")
    try:
        agent.save()
    except Exception as exc:
        out.note(f"Could not save the session: {exc}")
        if code == EXIT_OK:
            status, code, message = "error", EXIT_ERROR, f"Could not save the session: {exc}"
    if message is not None:
        out.note(message)
    if not agent.paused:
        out.reply(agent.reply)  # an answer is complete even if a request after it failed
    await out.event(
        "result",
        status=status,
        reply=agent.reply,
        session_id=agent.session.id,
        usage=agent.usage,
        error=message if status == "error" else None,
        exit_code=code,
    )
    return code
