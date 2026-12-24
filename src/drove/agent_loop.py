"""Shared multi-turn chat loop for the TUI, headless and ACP clients."""

import asyncio
import concurrent.futures
import threading
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

import httpx

from drove.chat_images import payload_messages, referenced_assets
from drove.chat_models import fetch_context_length
from drove.compaction import (
    MIN_AUTO_MASK_SHARE,
    RESTATED,
    Compaction,
    apply_summary,
    automatic_mask,
    cached_summary_options,
    drop_tool_outputs,
    has_elided_argument,
    is_tool_call_text,
    masking_threshold,
    past_threshold,
    pending_tokens,
    summary_request,
    summary_span,
    turn_summary_span,
    with_summary_prompt,
    worth_summarising,
)
from drove.progress import TurnProgress, adaptive_options, turn_outcome
from drove.resend import MODEL_LOST_ERRORS, Resend
from drove.sessions import Session, new_session, read_asset, save_session, session_endpoint
from drove.snapshots import SnapshotStore
from drove.tool_policy import (
    READ_TOOLS,
    WRITE_TOOLS,
    Decision,
    Grant,
    PolicyContext,
    cap_output,
    cap_tool_messages,
    command_grants,
    decide,
    fetch_origins,
    is_local_endpoint,
    origin_decision,
    read_roots,
)
from drove.tools import (
    EXPLORE_READ_TOOL_NAMES,
    EXPLORE_TOOL_DEFINITIONS,
    PLAN_MODE_DENIED,
    TOOL_DEFINITIONS,
    OriginApproval,
    OutputCallback,
    ToolBusy,
    ToolContext,
    ToolFailure,
    ToolLoopGuard,
    ToolStopped,
    blocked_in_plan_mode,
    execute_tool,
    launched_task,
    normalize_cd_workdir,
    validate_explore_args,
    with_plan_mode_note,
)
from drove.tui.previews import _context_used
from drove.tui.stream import ContextOverflowError, _chat_error, error_kind, stream_chat_events
from drove.verification import TurnVerification

HEADLESS_DENIED = (
    "Error: Tool call denied. drove chat is running non-interactively (-p), so nobody "
    "can approve this call; it needs a saved allowed_tools grant or "
    "--dangerously-skip-permissions. Continue without it."
)
ELIDED_ARGUMENT_DENIED = (
    "Error: Not run. The arguments contain a '[… characters left out of context]' placeholder"
    " copied from an earlier call. Send the full text; read the file first if you need it."
)
_NOT_RUN = "Error: Tool not executed because the reply was stopped."
_EMPTY_REPLY_NUDGE = (
    "[Empty response] Your previous reply after the tool result was empty. "
    "Continue the task or summarize what happened."
)
_PREVIEW_CHARS = 200
# What each reply cost, as reported by the endpoint. Only llama-server sends all the timings.
_REPLY_USAGE = ("prompt_tokens", "completion_tokens")
_REPLY_TIMINGS = ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms", "wait_ms")


@dataclass
class AgentRun:
    """Chat settings and initial session state."""

    base_url: str
    model: str
    task: str
    sessions_dir: Path
    api_key: str | None = None
    system_prompt: str | None = None
    context: str | None = None
    resume_session: Session | None = None
    grants: frozenset[Grant] = frozenset()
    skill_roots: tuple[Path, ...] = ()
    request_options: dict[str, Any] = field(default_factory=dict)
    snapshots_dir: Path | None = None
    skip_permissions: bool = False
    accept_edits: bool = False
    ruff_check: bool = False
    command_groups: tuple[str, ...] = ()
    plan_mode: bool = False
    json_output: bool = False
    auto_compact: bool = False
    auto_compact_threshold: float = 0.85
    cwd: Path = field(default_factory=lambda: Path.cwd().resolve())


type Call = dict[str, str]
type Approval = Literal["once", "session", "always", "deny"]
type Approve = Callable[[Call, Decision], Awaitable[Approval]]


def accumulate_delta(record: dict[str, Any], calls: dict[int, Call], event: dict[str, Any]) -> None:
    """Merge a partial assistant response, including fragmented tool arguments."""
    kind = event["kind"]
    if kind in {"content", "thinking"}:
        record[kind] = record.get(kind, "") + event["chunk"]
    elif kind == "tool_call":
        call = calls.setdefault(event["index"], {"id": "", "name": "", "arguments": ""})
        for key in ("id", "name"):
            if event.get(key):
                call[key] = event[key]
        call["arguments"] += event.get("arguments", "")


class TurnState(Protocol):
    verification: TurnVerification
    committed: bool
    history: list[dict[str, Any]]
    record: dict[str, Any]


class Output(Protocol):
    async def event(self, kind: str, **data: Any) -> None: ...
    def progress(self, message: str) -> None: ...
    def note(self, message: str) -> None: ...


class ExternalTools(Protocol):
    definitions: list[dict[str, Any]]

    def server(self, name: str) -> str | None: ...
    async def call(self, name: str, arguments: str) -> str: ...


def _preview(arguments: str) -> str:
    text = " ".join(arguments.split())
    return text if len(text) <= _PREVIEW_CHARS else text[: _PREVIEW_CHARS - 1] + "…"


def _origin_approver(run: AgentRun, out: Output) -> OriginApproval:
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


class AgentLoop:
    def __init__(
        self,
        run: AgentRun,
        out: Output,
        *,
        approve: Approve | None = None,
        external: ExternalTools | None = None,
        stream: Callable[..., Any] = stream_chat_events,
        execute: Callable[..., str] = execute_tool,
        context_size: Callable[..., Awaitable[int | None]] = fetch_context_length,
    ) -> None:
        self.run = run
        self.file_versions: dict[Path, tuple[int, int, int, int]] = {}
        self.approve = approve
        self.external = external
        self.stream = stream
        self.execute = execute
        self.context_size = context_size
        self.out = out
        endpoint = session_endpoint(run.base_url)
        if run.resume_session is not None:
            session = run.resume_session
            if approve is None and session.model != run.model:
                raise ValueError("Saved conversation belongs to a different model.")
            if session.endpoint not in {None, endpoint}:
                raise ValueError("Saved conversation belongs to a different endpoint.")
            session.endpoint = endpoint
            self.history = cap_tool_messages(session.messages)
        else:
            session = new_session(
                run.model,
                run.system_prompt,
                endpoint=endpoint,
                context=run.context,
                cwd=run.cwd,
            )
            self.history = list(session.messages)
        self.session = session
        # ACP addresses background commands by session. Separate headless runs can resume the
        # same session, and must not stop each other's.
        self.background_owner = session.id if approve is not None else uuid4().hex
        remote = not is_local_endpoint(run.base_url)
        self.policy = PolicyContext(
            run.cwd,
            remote,
            run.grants | command_grants(run.cwd, run.command_groups, remote),
            False,
            False,
            skill_roots=run.skill_roots,
            accept_edits=run.accept_edits,
        )
        self.plan_mode = run.plan_mode
        self.record: dict[str, Any] = {}
        self.committed = False
        self.reply = ""
        self.paused = False
        self.usage: dict[str, int] = {}
        # The latest reply's usage, for the auto-compaction threshold.
        self.last_usage: dict[str, int] = {}
        self.context_length: int | None = None
        self.request_options: dict[str, Any] = dict(run.request_options)
        # A failed or empty summary turns auto-compaction off for the rest of the run.
        self.compact_failed = False
        self.interrupted = False
        self.snapshots = SnapshotStore(run.snapshots_dir, run.cwd) if run.snapshots_dir else None
        self.verification = TurnVerification()
        self.resend = Resend(self._resending)
        # Clocks of the calls being run, by id() of the call: call IDs can repeat.
        self.clocks: dict[int, dict[str, Any]] = {}

    def _new_record(self) -> None:
        self.record = {"role": "assistant", "content": ""}
        # Compacted replies count too: a summary may have replaced every labelled one.
        archived = (m for r in self.session.compactions for m in r["messages"])
        if self.approve or any("model" in msg for msg in [*self.history, *archived]):
            self.record["model"] = self.run.model
        self.committed = False

    def _commit(self) -> None:
        if not self.committed:
            self.history.append(self.record)
            self.committed = True

    @staticmethod
    def finish_tool_history(state: TurnState) -> None:
        """Give every tool call of the last assistant message a result, so the history
        stays a valid request when the session is resumed."""
        if not state.committed:
            return
        start = next(i for i, msg in enumerate(state.history) if msg is state.record)
        done = {m.get("tool_call_id") for m in state.history[start + 1 :] if m["role"] == "tool"}
        for call in state.record.get("tool_calls", []):
            if call["id"] not in done:
                state.history.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": _NOT_RUN}
                )

    def save(self) -> None:
        self.session.messages = list(self.history)
        save_session(self.run.sessions_dir, self.session)

    @staticmethod
    async def consume_stream(
        stream: Any,
        record: dict[str, Any],
        session: Session,
        present: Callable[[dict[str, Any], dict[int, Call]], Awaitable[None]],
        *,
        cost_fn: Callable[[dict[str, Any]], float | None] | None = None,
    ) -> tuple[dict[int, Call], dict[str, Any], str]:
        """Accumulate one request, including usage for interrupted generations."""
        calls: dict[int, Call] = {}
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        started = time.monotonic()
        reason = "end_turn"
        received = False
        session.context_tokens = None
        try:
            async with aclosing(stream) as events:
                async for event in events:
                    kind = event["kind"]
                    accumulate_delta(record, calls, event)
                    if kind in {"content", "thinking", "tool_call", "usage"}:
                        received = True
                    if kind == "usage":
                        usage.update(event["usage"])
                    elif kind == "timings":
                        timings.update(event["timings"])
                    elif kind == "stop_reason":
                        reason = event["reason"]
                    await present(event, calls)
            received = True
            session.context_tokens = _context_used(usage)
        finally:
            record["progress"] = {
                **{key: usage[key] for key in _REPLY_USAGE if type(usage.get(key)) is int},
                **{key: timings[key] for key in _REPLY_TIMINGS if key in timings},
                "request_ms": round((time.monotonic() - started) * 1000),
            }
            if received:
                cost = cost_fn(usage) if cost_fn is not None else usage.get("cost")
                session.generation.record(
                    usage.get("completion_tokens"),
                    usage.get("prompt_tokens"),
                    cost=cost
                    if isinstance(cost, int | float) and not isinstance(cost, bool)
                    else None,
                )
        return calls, usage, reason

    @staticmethod
    async def prepare_messages(
        history: list[dict[str, Any]],
        plan_mode: bool,
        session: Session,
        sessions_dir: Path,
    ) -> list[dict[str, Any]]:
        messages = with_plan_mode_note(history) if plan_mode else history
        if not referenced_assets(messages):
            return messages
        return await asyncio.to_thread(
            payload_messages, messages, lambda asset: read_asset(sessions_dir, session, asset)
        )

    async def _messages(self) -> list[dict[str, Any]]:
        return await self.prepare_messages(
            self.history, self.plan_mode, self.session, self.run.sessions_dir
        )

    def _options(self) -> dict[str, Any]:
        """The reasoning and tool fields of the next ordinary request."""
        options = adaptive_options(self.run.model, self.history, dict(self.request_options))
        if not self.plan_mode and self.external and self.external.definitions:
            options["tools"] = [*TOOL_DEFINITIONS, *self.external.definitions]
        return options

    async def _stream(self, *, allow_tools: bool = True) -> dict[int, Call]:
        messages = await self._messages()
        options = self._options()
        if not allow_tools:
            options.pop("tools", None)
        stream = self.stream(
            base_url=self.run.base_url,
            model=self.run.model,
            messages=messages,
            **({} if allow_tools else {"tools": False}),
            **({"request_options": options} if options else {}),
            api_key=self.run.api_key,
        )

        async def present(event: dict[str, Any], calls: dict[int, Call]) -> None:
            kind = event["kind"]
            if kind == "context_length":
                self.context_length = event["context_length"]
            elif kind in {"thinking", "content"}:
                await self.out.event("text" if kind == "content" else kind, delta=event["chunk"])

        tool_calls, usage, self.stop_reason = await self.consume_stream(
            stream, self.record, self.session, present
        )
        self.last_usage = usage
        if usage:
            for key, value in usage.items():
                self.usage[key] = self.usage.get(key, 0) + value
            await self.out.event("usage", **usage)
        return tool_calls

    async def _allowed(self, call: Call, decision: Decision) -> bool:
        if self.run.skip_permissions or not decision.prompt:
            return True
        if self.approve is None:
            return False
        asked = time.monotonic()
        try:
            choice = await self.approve(call, decision)
        finally:
            run = self.clocks.setdefault(id(call), {})
            waited = round((time.monotonic() - asked) * 1000)
            run["approval_ms"] = run.get("approval_ms", 0) + waited
        if choice in ("session", "always") and decision.grant:
            self.policy = replace(self.policy, grants=self.policy.grants | {decision.grant})
        return choice != "deny"

    def _redirect(self, call: Call, stop: threading.Event) -> OriginApproval:
        if self.approve is None:
            return _origin_approver(self.run, self.out)
        loop = asyncio.get_running_loop()

        def approve(origin: str, internal: bool) -> bool:
            origins, private = fetch_origins(self.policy, None)
            if self.run.skip_permissions or origin in (private if internal else origins):
                return True
            future = asyncio.run_coroutine_threadsafe(
                self._allowed(call, origin_decision(origin, internal)), loop
            )
            while not stop.is_set():
                try:
                    return future.result(timeout=0.1)
                except TimeoutError:
                    if future.done():
                        return future.result()
                except concurrent.futures.CancelledError:
                    self.interrupted = True
                    return False
            future.cancel()
            return False

        return approve

    @staticmethod
    async def dispatch(
        call: Call,
        guard: ToolLoopGuard | None,
        plan_mode: bool,
        authorize: Callable[[], Awaitable[bool]],
        run: Callable[[], Awaitable[str]],
        *,
        verification: TurnVerification,
        cwd: Path,
        snapshots: SnapshotStore | None,
        external: bool = False,
        denied: str,
    ) -> tuple[str, str]:
        """Apply the same guard, plan restrictions and outcome accounting in every client."""
        name, args = call["name"], call["arguments"]
        if guard and (blocked := guard.check(name, args, compare_content=True)) is not None:
            return blocked, "failed"
        # A read cannot save the placeholder anywhere, and may well be searching for it.
        if name not in READ_TOOLS and has_elided_argument(name, args):
            result, status = ELIDED_ARGUMENT_DENIED, "failed"
        elif plan_mode and (external or blocked_in_plan_mode(name, args)):
            result, status = PLAN_MODE_DENIED, "failed"
        elif not await authorize():
            result, status = denied, "denied"
        else:
            result = cap_output(await verification.execute(call, run, cwd, snapshots))
            status = (
                "interrupted"
                if isinstance(result, ToolStopped)
                else ("failed" if isinstance(result, ToolFailure) else "done")
            )
        if guard and isinstance(result, ToolBusy):
            result = guard.busy(result)
        elif guard:
            guard.record(name, args, failed=status != "done", result=str(result))
        return str(result), status

    @staticmethod
    async def execute_local(
        name: str,
        arguments: str,
        *,
        policy: PolicyContext,
        grant: Grant | None,
        versions: dict[Path, tuple[int, int, int, int]],
        ruff_check: bool,
        approve_origin: OriginApproval,
        stop: threading.Event,
        base_url: str,
        model: str,
        api_key: str | None,
        options: dict[str, Any],
        stream: Callable[..., Any],
        execute: Callable[..., str],
        interrupted: Callable[[], None],
        resend: Resend | None = None,
        owner: str | None = None,
        on_output: OutputCallback | None = None,
        track: Callable[[asyncio.Task[str] | None], None] | None = None,
    ) -> str:
        origins, internal = fetch_origins(policy, grant)
        context = ToolContext(
            cwd=policy.cwd,
            ruff_check=ruff_check,
            file_versions=versions,
            read_roots=None if policy.allow_all else read_roots(name, policy, grant),
            write_roots=(Path(grant.directory),)
            if name in WRITE_TOOLS and grant is not None and grant.directory is not None
            else None,
            approved_origins=origins,
            internal_origins=internal,
            approve_origin=approve_origin,
            stop=stop,
            background_owner=owner,
        )
        if name == "explore_codebase":
            explore_task = asyncio.create_task(
                run_explore_subagent(
                    arguments,
                    context,
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    request_options=options,
                    stream=stream,
                    execute=execute,
                    resend=resend,
                )
            )
            if track:
                track(explore_task)
            try:
                return await explore_task
            finally:
                if track:
                    track(None)
        task = asyncio.create_task(
            asyncio.to_thread(
                execute,
                name,
                arguments,
                context=context,
                **({"on_output": on_output} if on_output else {}),
            )
        )
        if track:
            track(task)
        try:
            # Keep the actual result even when a client interrupts a running tool.
            while True:
                try:
                    return await asyncio.shield(task)
                except asyncio.CancelledError:
                    if task.cancelled():
                        raise
                    stop.set()
                    interrupted()
        finally:
            if track:
                track(None)

    async def _timed(self, call: Call, run: Callable[[], Awaitable[str]]) -> str:
        """Run a call and save its clock, without the time any question took to answer."""
        clock = self.clocks.setdefault(id(call), {})
        answered = clock.get("approval_ms", 0)
        start, began = datetime.now(), time.monotonic()
        result = ""
        try:
            result = await run()
            return result
        finally:
            clock["start"] = start.isoformat(timespec="seconds")
            asked = clock.get("approval_ms", 0) - answered  # fetch_url met a redirect
            took = max(0, round((time.monotonic() - began) * 1000) - asked)
            if launched_task(result) is None:
                clock["end"] = datetime.now().isoformat(timespec="seconds")
                clock["duration_ms"] = took
            else:  # the command goes on: how long the chat itself waited for it
                clock["launch_ms"] = took

    async def _run_tool(
        self, call: Call, loop_guard: ToolLoopGuard | None = None
    ) -> tuple[str, str]:
        name, arguments = call["name"], call["arguments"]
        await self.out.event("tool_start", id=call["id"], name=name, arguments=arguments)
        server = self.external.server(name) if self.external else None
        grant = None
        running = False

        async def authorize() -> bool:
            nonlocal grant
            decision = decide(name, arguments, self.policy, mcp_server=server)
            grant = decision.grant
            if await self._allowed(call, decision):
                return True
            why = f" ({decision.reason})" if decision.reason else ""
            self.out.note(f"denied {name} {_preview(arguments)}: needs approval{why}")
            return False

        def interrupted() -> None:
            if not self.interrupted:
                self.out.note(f"interrupted; waiting for {name} to finish")
            self.interrupted = True

        async def run() -> str:
            nonlocal running
            running = True
            await self.out.event("tool_running", id=call["id"])
            if server is not None and self.external:
                return await self.external.call(name, arguments)
            self.out.progress(f"running {name} {_preview(arguments)}")
            stop = threading.Event()
            return await self.execute_local(
                name,
                arguments,
                policy=self.policy,
                grant=grant,
                versions=self.file_versions,
                ruff_check=self.run.ruff_check,
                approve_origin=self._redirect(call, stop),
                stop=stop,
                base_url=self.run.base_url,
                model=self.run.model,
                api_key=self.run.api_key,
                options=self.request_options,
                stream=self.stream,
                execute=self.execute,
                interrupted=interrupted,
                resend=self.resend,
                owner=self.background_owner,
            )

        try:
            result, status = await self.dispatch(
                call,
                loop_guard,
                self.plan_mode,
                authorize,
                lambda: self._timed(call, run),
                external=server is not None,
                cwd=self.run.cwd,
                snapshots=self.snapshots,
                verification=self.verification,
                denied="Error: Tool call denied by user." if self.approve else HEADLESS_DENIED,
            )
        except Exception:
            await self.out.event("tool_end", id=call["id"], name=name, status="failed")
            raise
        if status == "denied":
            await self.out.event("tool_end", id=call["id"], name=name, status=status)
            return result, status
        if not running:
            # Blocked before it could run, which took no time rather than an unknown one.
            now = datetime.now().isoformat(timespec="seconds")
            self.clocks[id(call)] = {"start": now, "end": now, "duration_ms": 0}
            await self.out.event("tool_running", id=call["id"])
        return await self._tool_result(call, result, status)

    async def _tool_result(self, call: Call, result: str, status: str) -> tuple[str, str]:
        name = call["name"]
        self.out.progress(f"{name} {status}")
        await self.out.event(
            "tool_end",
            id=call["id"],
            name=name,
            status=status,
            output=cap_output(result),
        )
        return str(result), status

    async def try_mask(self, min_share: float = MIN_AUTO_MASK_SHARE) -> bool:
        masked = automatic_mask(
            self.history,
            _context_used(self.last_usage),
            self.context_length,
            self.run.auto_compact_threshold,
            min_share=min_share,
            keep_reasoning=not self.policy.remote_endpoint,
        )
        if masked is None:
            return False
        count = self._archive(masked, None)
        self.out.progress(f"masked {count} older tool outputs")
        await self.out.event("compaction", messages=count)
        return True

    @staticmethod
    async def compact_turn(
        history: list[dict[str, Any]],
        *,
        forced: bool,
        try_mask: Callable[[float], Awaitable[bool]],
        above_threshold: Callable[[], bool],
        summarise: Callable[[slice, int | None], Awaitable[bool]],
        keep_reasoning: bool,
    ) -> bool:
        """Prefer local masking. On overflow include the last tool batch in the summary."""
        if not forced:
            if await try_mask(MIN_AUTO_MASK_SHARE):
                return True
            if not above_threshold():
                return False
        cut = turn_summary_span(history, keep_latest=not forced)
        if cut is None or not (
            forced or worth_summarising(history, cut.span, keep_reasoning=keep_reasoning)
        ):
            # The latest calls fill the context. Free what little there is rather than let
            # the next request overflow, which would summarise those calls away too.
            return not forced and await try_mask(0)
        return await summarise(cut.span, cut.carried)

    async def _compact(self, *, forced: bool = False) -> bool:
        return await self.compact_turn(
            self.history,
            forced=forced,
            try_mask=self.try_mask,
            above_threshold=lambda: past_threshold(
                _context_used(self.last_usage),
                pending_tokens(self.history),
                self.context_length,
                self.run.auto_compact_threshold,
            ),
            summarise=partial(self._summarise_turn, overflowed=forced),
            keep_reasoning=not self.policy.remote_endpoint,
        )

    async def _summarise_turn(
        self, span: slice, carried: int | None, *, overflowed: bool = False
    ) -> bool:
        try:
            result, summary = await self._summarise(span, carried, overflowed=overflowed)
        except Exception as exc:
            return self._compact_failed(f"Could not compact: {_chat_error(exc, self.run.base_url)}")
        count = self._archive(result, summary)
        self.out.progress(f"compacted {count} messages into a summary")
        await self.out.event("compaction", messages=count)
        return True

    async def compact(self, *, tools_only: bool = False) -> int:
        """Compact between turns. Keep the original history on failure or cancellation."""
        if tools_only:
            result = drop_tool_outputs(self.history)
            if not result.archived:
                return 0
            return self._archive(result, None)
        span = summary_span(self.history)
        if span is None:
            return 0
        result, summary = await self._summarise(span)
        return self._archive(result, summary)

    @staticmethod
    async def collect_summary(events: Any, set_context: Callable[[int], None]) -> str:
        chunks: list[str] = []
        async for event in events:
            if event["kind"] == "context_length":
                set_context(event["context_length"])
            elif event["kind"] == "stop_reason":
                raise ValueError("The model could not finish the summary.")
            elif event["kind"] == "tool_call":
                raise ValueError("The model called a tool instead of writing the summary.")
            elif event["kind"] == "content":
                chunks.append(event["chunk"])
        return "".join(chunks).strip()

    @staticmethod
    async def write_summary(
        history: list[dict[str, Any]],
        span: slice,
        cached_options: dict[str, Any] | None,
        *,
        messages: Callable[[], Awaitable[list[dict[str, Any]]]],
        stream: Callable[..., Any],
        set_context: Callable[[int], None],
        resend: Resend,
    ) -> str:
        """The model's summary of ``history[span]``; empty if it wrote nothing.

        With *cached_options* (see :func:`cached_summary_options`) it is first asked for at
        the end of the ordinary request *messages*, which the server has cached. If that does
        not produce a complete summary, the separate request does: it is shorter, because
        long items are clipped, and has no tools to call.
        """
        separate = False  # whether that one was sent

        async def request() -> str:
            nonlocal cached_options, separate
            if cached_options is not None:
                # Once only: a model that died takes its cache with it.
                options, cached_options = cached_options, None
                try:
                    ordinary = with_summary_prompt(await messages())
                    async with aclosing(stream(ordinary, cached_options=options)) as events:
                        summary = await AgentLoop.collect_summary(events, set_context)
                except MODEL_LOST_ERRORS:
                    raise  # resent below, in the shorter form
                except httpx.HTTPError, RuntimeError, ValueError:
                    # Rejected, for example as too long, or cut off, or a tool call. A
                    # timeout too: the shorter request may still get through.
                    pass
                else:
                    if summary and not is_tool_call_text(summary):
                        return summary
            separate = True
            async with aclosing(stream(summary_request(history, span))) as events:
                return await AgentLoop.collect_summary(events, set_context)

        try:
            return await resend.run(request)
        except MODEL_LOST_ERRORS:
            if separate:
                raise
            # Too soon after an earlier death to be resent, but this is another request,
            # and a much smaller one.
            return await request()

    def _stream_summary(
        self, messages: list[dict[str, Any]], cached_options: dict[str, Any] | None = None
    ) -> Any:
        if cached_options is None:
            options = {k: v for k, v in self.request_options.items() if k != "tools"}
        else:
            options = self._options() | cached_options
        return self.stream(
            base_url=self.run.base_url,
            model=self.run.model,
            messages=messages,
            api_key=self.run.api_key,
            **({"tools": False} if cached_options is None else {}),
            **({"request_options": options} if options else {}),
        )

    async def _summarise(
        self, span: slice, carried: int | None = None, *, overflowed: bool = False
    ) -> tuple[Compaction, str]:
        self.out.progress("compacting the conversation")
        cached_options = None
        if not overflowed and not self.policy.remote_endpoint:
            used = _context_used(self.last_usage)
            cached_options = cached_summary_options(
                self.history,
                used if used is not None else self.session.context_tokens,
                self.context_length,
                self.run.model,
            )
        summary = await self.write_summary(
            self.history,
            span,
            cached_options,
            messages=self._messages,
            stream=self._stream_summary,
            set_context=lambda size: setattr(self, "context_length", size),
            resend=self.resend,
        )
        if not summary:
            raise ValueError("The model returned an empty summary.")
        return apply_summary(self.history, span, summary, carried), summary

    def _archive(self, result: Compaction, summary: str | None) -> int:
        self.history = result.history
        self.session.record_compaction("summary" if summary else "tools", result.archived, summary)
        self.last_usage = {}
        self.session.context_tokens = None
        return len(result.archived)

    def _compact_failed(self, reason: str) -> bool:
        self.out.note(f"{reason} Auto-compaction is off for the rest of this run.")
        self.compact_failed = True
        return False

    @staticmethod
    async def with_overflow_retry(
        request: Callable[[], Awaitable[dict[int, Call]]],
        recover: Callable[[], Awaitable[bool]],
    ) -> dict[int, Call]:
        try:
            return await request()
        except ContextOverflowError:
            if not await recover():
                raise
        return await request()

    async def _reply(self) -> dict[int, Call]:
        async def recover() -> bool:
            return self.run.auto_compact and await self._compact(forced=True)

        return await self.with_overflow_retry(
            lambda: self.resend.run(self._stream, self._discard_reply), recover
        )

    async def _discard_reply(self) -> bool:
        """Forget a reply whose model died, and say whether any of it was shown."""
        shown = bool(self.record.get("content") or self.record.get("thinking"))
        self._new_record()
        return shown

    async def _resending(self, notice: str, discard: bool) -> None:
        self.out.note(notice)
        await self.out.event("resend", reason=notice, discard=discard)

    async def prompt(self, content: str | list[dict[str, str]]) -> None:
        self.stop_reason = "end_turn"
        self.interrupted = False
        self.compact_failed = False
        self.reply = ""
        self.paused = False
        self.usage = {}
        message: dict[str, Any] = {"role": "user", "content": content}
        self.history.append(message)
        self._new_record()
        started = time.monotonic()
        stopped, error = False, None
        try:
            await self._turn()
        except BaseException as exc:
            stopped = isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
            error = error_kind(exc)
            if isinstance(exc, MODEL_LOST_ERRORS):
                self.last_usage = {}  # its prompt cache is gone, so /compact must not rely on it
            if stopped:
                self.record["stopped"] = True
                self._commit()
            elif self.record.get("content") or self.record.get("thinking"):
                self._commit()
            self.finish_tool_history(self)
            raise
        finally:
            # A summary can archive the message mid-turn. The archive holds this same dict.
            message["progress"] = turn_outcome(
                self.record,
                time.monotonic() - started,
                stopped=stopped,
                error=error,
                stop_reason=self.stop_reason,
            )

    def _can_parallelize_read(self, call: Call) -> bool:
        """Only parallelize read-only calls that will not trigger an interactive approval prompt."""
        if call["name"] not in READ_TOOLS:
            return False
        if self.approve is None or self.run.skip_permissions or self.policy.allow_all:
            return True
        server = self.external.server(call["name"]) if self.external else None
        return not decide(call["name"], call["arguments"], self.policy, mcp_server=server).prompt

    def _can_run_shell(self) -> bool:
        if self.plan_mode:
            return False
        return (
            self.approve is not None
            or self.run.skip_permissions
            or self.policy.allow_all
            or any(g.tool == "shell_execute" for g in self.policy.grants)
        )

    async def _turn(self) -> None:
        if self.context_length is None and (self.run.auto_compact or self.approve):
            self.context_length = await self.context_size(
                self.run.base_url, self.run.api_key, self.run.model
            )
        # A headless run stops its commands when it ends, which is when the model answers.
        self.verification = TurnVerification(ends_commands=self.approve is None)
        guard = ToolLoopGuard()

        async def execute(index: int, call: Call) -> tuple[str, str]:
            return await self._run_tool(call, guard)

        async def advance() -> None:
            self.save()
            self._new_record()
            if (
                self.run.auto_compact
                and not self.compact_failed
                and past_threshold(
                    _context_used(self.last_usage),
                    pending_tokens(self.history),
                    self.context_length,
                    masking_threshold(self.run.auto_compact_threshold),
                )
            ):
                if await self._compact():
                    self.save()

        def commit() -> None:
            self._commit()
            if not self.record.get("tool_calls"):
                # Complete, even if an automated question follows and its request fails.
                self.reply = self.record["content"]

        async def paused(text: str) -> None:
            self.paused = True
            await self.out.event("text", delta=text)

        await self.drive_turn(
            self,
            reply=self._reply,
            commit=commit,
            execute=execute,
            advance=advance,
            stopped=lambda: self.interrupted,
            finished=lambda: self.stop_reason != "end_turn",
            can_run_shell=self._can_run_shell(),
            can_parallelize=self._can_parallelize_read,
            paused=paused,
            clock=lambda call: self.clocks.pop(id(call), {}),
        )
        self.reply = self.record["content"]

    @staticmethod
    async def drive_turn(
        state: TurnState,
        *,
        reply: Callable[[], Awaitable[dict[int, Call]]],
        commit: Callable[[], None],
        execute: Callable[[int, Call], Awaitable[tuple[str, str]]],
        advance: Callable[[], Awaitable[None]],
        stopped: Callable[[], bool],
        finished: Callable[[], bool],
        can_run_shell: bool = True,
        can_parallelize: Callable[[Call], bool] | None = None,
        paused: Callable[[str], Awaitable[None]] | None = None,
        batched: Callable[[int, list[int]], None] | None = None,
        clock: Callable[[Call], dict[str, Any]] | None = None,
    ) -> None:
        """Own call ordering, history and verification across all chat front ends.

        ``batched`` receives a number, unique within the reply, and the call indexes
        of each group just before its calls start together. ``clock`` returns the times
        to save with a finished call, for clients that do not save ``tool_runs`` themselves.
        """

        def parallel_read(call: Call) -> bool:
            return (
                can_parallelize is not None and call["name"] in READ_TOOLS and can_parallelize(call)
            )

        progress = TurnProgress()
        nudged = False
        empty_retried = False
        while True:
            calls = await reply()
            metrics: dict[str, Any] = state.record.get("progress", {})
            if calls or progress.calls:
                metrics.update(progress.totals())
                metrics["verification"] = state.verification.outcome
                state.record["progress"] = metrics
            if finished():
                commit()
                return
            if not calls:
                if (
                    not empty_retried
                    and not str(state.record.get("content") or "").strip()
                    and state.history
                    and state.history[-1].get("role") == "tool"
                ):
                    empty_retried = True
                    state.history.append(
                        {
                            "role": "user",
                            "content": _EMPTY_REPLY_NUDGE,
                            "automated_check": True,
                            RESTATED: True,
                        }
                    )
                    await advance()
                    continue
                commit()
                reminder = state.verification.unfinished_command()
                if reminder is None:
                    if nudged:
                        return
                    reminder = await state.verification.reminder(can_run_shell=can_run_shell)
                    if not reminder:
                        return
                    nudged = True
                state.history.append(
                    {
                        "role": "user",
                        "content": reminder,
                        "automated_check": True,
                        RESTATED: True,
                    }
                )
            else:
                # Normalize `cd X && cmd` into an explicit workdir before the call is
                # recorded, graded for permission and sent back in the prompt, so the
                # stored and transmitted form is the stable `{command, workdir}` one.
                for call in calls.values():
                    call["arguments"] = normalize_cd_workdir(call["name"], call["arguments"])
                ordered = sorted(calls.items())
                state.record["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments"]},
                    }
                    for _, call in ordered
                ]
                commit()
                progress.begin_batch()
                metrics["batch_size"] = len(ordered)
                if all(call["name"] in READ_TOOLS for _, call in ordered):
                    metrics["next_effort"] = "low"
                runs: list[dict[str, Any] | None] = []
                batches = 0

                def append_result(
                    call: Call, result: str, status: str, group: int | None = None
                ) -> None:
                    # Preserve TUI clocks. Other clients save results in model
                    # order as they arrive, even if the batch is interrupted.
                    run = {**(clock(call) if clock else {}), "state": status}
                    runs.append(run if group is None else {**run, "batch": group})
                    state.record.setdefault("tool_runs", runs)
                    state.history.append(
                        progress.observe(call, cap_output(result), status, metrics)
                    )
                    metrics.update(progress.totals())
                    metrics["verification"] = state.verification.outcome

                def append_unfinished(
                    call: Call, error: BaseException, group: int | None = None
                ) -> None:
                    """Keep the times of a call that raised, and its place in the saved order."""
                    run = clock(call) if clock else {}
                    if not run:
                        runs.append(None)
                        return
                    if "start" not in run:
                        run["state"] = "stopped"  # cancelled instead of answering the question
                    elif isinstance(error, asyncio.CancelledError):
                        run["state"] = "interrupted"
                    else:
                        run["state"] = "failed"
                    runs.append(run if group is None else {**run, "batch": group})
                    state.record.setdefault("tool_runs", runs)

                pos = 0
                while pos < len(ordered):
                    if stopped():
                        raise asyncio.CancelledError
                    if parallel_read(ordered[pos][1]):
                        # A repeat waits for the next batch: the loop guard can only
                        # count calls whose result is already recorded.
                        end, seen = pos, set[tuple[str, str]]()
                        while end < len(ordered) and (end == pos or parallel_read(ordered[end][1])):
                            candidate = ordered[end][1]
                            sig = ToolLoopGuard.signature(candidate["name"], candidate["arguments"])
                            if sig in seen:
                                break
                            seen.add(sig)
                            end += 1
                        batch = ordered[pos:end]
                        pos = end
                    else:
                        batch = [ordered[pos]]
                        pos += 1
                    if len(batch) == 1:
                        index, call = batch[0]
                        try:
                            outcome = await execute(index, call)
                        except BaseException as error:
                            append_unfinished(call, error)
                            raise
                        append_result(call, *outcome)
                        if stopped():
                            raise asyncio.CancelledError
                    else:
                        batches += 1
                        if batched is not None:
                            batched(batches, [index for index, _ in batch])

                        async def _run_call(index: int, call: Call) -> tuple[str, str]:
                            return await execute(index, call)

                        tasks: list[asyncio.Task[tuple[str, str]]] = [
                            asyncio.create_task(_run_call(index, call)) for index, call in batch
                        ]
                        pending = asyncio.gather(*tasks, return_exceptions=True)
                        while True:
                            try:
                                outcomes = await asyncio.shield(pending)
                                break
                            except asyncio.CancelledError:
                                for task in tasks:
                                    if not task.done():
                                        task.cancel()
                        first_error: BaseException | None = None
                        for (_, call), ended in zip(batch, outcomes, strict=True):
                            if isinstance(ended, BaseException):
                                append_unfinished(call, ended, batches)
                                if first_error is None:
                                    first_error = ended
                                continue
                            append_result(call, *ended, group=batches)
                        if first_error is not None:
                            raise first_error
                        if stopped():
                            raise asyncio.CancelledError
                if progress.stalls >= 3:
                    await advance()
                    state.record["content"] = (
                        "Paused after repeated unchanged file reads. "
                        "I couldn't make further progress. Last verification status: "
                        + state.verification.outcome
                        + "."
                    )
                    state.record["progress"] = {
                        **progress.totals(),
                        "paused": True,
                        "verification": state.verification.outcome,
                    }
                    commit()
                    if paused:
                        await paused(state.record["content"])
                    return
            await advance()


_EXPLORE_MAX_STEPS = 8
_EXPLORE_SYSTEM_PROMPT = (
    "You are a fast, read-only codebase exploration subagent. Answer the question using"
    " search_files, list_files, and read_file. Be concise and cite exact file paths, line"
    " numbers, and symbol names so the parent agent does not need to re-read whole files."
)


async def run_explore_subagent(
    arguments: str,
    context: ToolContext,
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    request_options: dict[str, Any] | None = None,
    stream: Callable[..., Any] = stream_chat_events,
    execute: Callable[..., str] = execute_tool,
    resend: Resend | None = None,
) -> str:
    """Run an isolated read-only subagent turn and return only its final findings.

    *resend* is the chat's own, so a model that dies here counts toward the chat's limit
    and the notice appears in the chat.
    """
    validated = validate_explore_args(arguments, context)
    if isinstance(validated, ToolFailure):
        return validated
    question, target = validated
    scope_note = (
        f"Focus on `{target}` (working directory: `{context.cwd}`)."
        if target.resolve() != context.cwd.resolve()
        else f"Working directory: `{context.cwd}`."
    )
    run = AgentRun(
        base_url=base_url,
        model=model,
        task=f"{scope_note}\n\nQuestion: {question}",
        cwd=context.cwd,
        sessions_dir=context.cwd,  # The child never persists its session.
        api_key=api_key,
        system_prompt=_EXPLORE_SYSTEM_PROMPT,
        auto_compact=True,
        request_options={**(request_options or {}), "tools": EXPLORE_TOOL_DEFINITIONS},
    )
    child = _ExploreLoop(run, _SilentOutput(), stream=stream, execute=execute)
    if resend is not None:
        child.resend = resend
    child.context = ToolContext(
        cwd=context.cwd, read_roots=context.read_roots, stop=context.stop, write_roots=()
    )
    try:
        await child.prompt(run.task)
    except Exception as exc:
        return ToolFailure(f"Error: explore_codebase failed: {_chat_error(exc, base_url)}")
    return child.reply.strip() or "(Subagent finished without returning findings.)"


class _SilentOutput:
    async def event(self, kind: str, **data: Any) -> None:
        pass

    def progress(self, message: str) -> None:
        pass

    def note(self, message: str) -> None:
        pass


class _ExploreLoop(AgentLoop):
    """Ephemeral child with a strict read allowlist and one final answer request."""

    context: ToolContext
    steps = 0

    def save(self) -> None:
        pass

    async def _reply(self) -> dict[int, Call]:
        self.steps += 1
        if self.steps <= _EXPLORE_MAX_STEPS:
            return await super()._reply()
        self.history.append(
            {
                "role": "user",
                "content": "Limit reached. Summarise findings with file paths and lines.",
                "automated_check": True,
            }
        )
        await self.resend.run(lambda: self._stream(allow_tools=False), self._discard_reply)
        return {}

    async def _discard_reply(self) -> bool:
        await super()._discard_reply()
        return False  # a subagent's replies are never shown

    async def _run_tool(
        self, call: Call, loop_guard: ToolLoopGuard | None = None
    ) -> tuple[str, str]:
        name, args = call["name"], call["arguments"]
        if name not in EXPLORE_READ_TOOL_NAMES:
            return f"Error: subagent is read-only and cannot call '{name}'", "failed"
        if loop_guard and (blocked := loop_guard.check(name, args)):
            return blocked, "failed"
        result = await asyncio.to_thread(self.execute, name, args, context=self.context)
        failed = isinstance(result, ToolFailure)
        if loop_guard:
            loop_guard.record(name, args, failed=failed)
        return result, "failed" if failed else "done"
