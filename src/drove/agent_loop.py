"""Shared multi-turn chat loop for the TUI, headless and ACP clients."""

import asyncio
import concurrent.futures
import re
import threading
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

from drove.chat_images import payload_messages, referenced_assets
from drove.chat_models import fetch_context_length
from drove.compaction import (
    RESTATED,
    THRESHOLD_CHECKS_PAUSED,
    Compaction,
    apply_summary,
    automatic_mask,
    drop_tool_outputs,
    masking_threshold,
    past_threshold,
    pending_tokens,
    summary_request,
    summary_span,
    turn_summary_span,
    worth_summarising,
)
from drove.progress import TurnProgress, adaptive_options
from drove.sessions import Session, new_session, read_asset, save_session, session_endpoint
from drove.snapshots import SnapshotStore
from drove.tool_output import read_tool_output
from drove.tool_policy import (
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
    tool_access,
)
from drove.tools import (
    EXPLORE_READ_TOOL_NAMES,
    EXPLORE_TOOL_DEFINITIONS,
    PLAN_MODE_BLOCKED_TOOLS,
    PLAN_MODE_DENIED,
    PLAN_MODE_NOTE,
    READ_ONLY_TOOLS,
    TOOL_DEFINITIONS,
    FileVersions,
    OriginApproval,
    OutputCallback,
    ToolBusy,
    ToolContext,
    ToolFailure,
    ToolLoopGuard,
    ToolStopped,
    execute_tool,
    normalize_cd_workdir,
    plan_tools,
    validate_explore_args,
    with_system_note,
)
from drove.tui.previews import _context_used, format_tool_target, visible
from drove.tui.stream import ContextOverflowError, _chat_error, stream_chat_events
from drove.verification import TurnVerification

_REPLY_TIMINGS = ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms")

HEADLESS_DENIED = (
    "Error: Tool call denied. drove chat is running non-interactively (-p), so nobody "
    "can approve this call; it needs a saved allowed_tools grant or "
    "--dangerously-skip-permissions. Continue without it."
)
_NOT_RUN = "Error: Tool not executed because the reply was stopped."
_EMPTY_REPLY_NUDGE = (
    "[Empty response] Your previous reply after the tool result was empty. "
    "Continue the task or summarize what happened."
)
_PREVIEW_CHARS = 200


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


def _preview(name: str, arguments: str) -> str:
    text = " ".join(visible(format_tool_target(name, arguments)).split())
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
        self.file_versions: FileVersions = {}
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
        # ACP addresses jobs by session. Separate headless invocations can
        # resume the same saved session and must never stop each other's jobs.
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
        # Suspend threshold checks after failure until overflow recovery or a new turn.
        self.compact_failed = False
        self.interrupted = False
        self.snapshots = SnapshotStore(run.snapshots_dir, run.cwd) if run.snapshots_dir else None
        self.verification = TurnVerification()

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
        timings: dict[str, int] = {}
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
                        for key in _REPLY_TIMINGS:
                            if type(value := event["timings"].get(key)) is int and value >= 0:
                                timings[key] = value
                    elif kind == "stop_reason":
                        reason = event["reason"]
                    await present(event, calls)
            received = True
            session.context_tokens = _context_used(usage)
        finally:
            if received:
                for key in ("prompt_tokens", "completion_tokens"):
                    if type(value := usage.get(key)) is int and value >= 0:
                        timings[key] = value
                if timings:
                    record["progress"] = timings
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
        messages = with_system_note(history, PLAN_MODE_NOTE) if plan_mode else history
        if not referenced_assets(messages):
            return messages
        return await asyncio.to_thread(
            payload_messages, messages, lambda asset: read_asset(sessions_dir, session, asset)
        )

    def _unavailable_tools(self) -> set[str]:
        """Headless runs cannot answer an approval prompt or inherit a live job."""
        if self.approve is not None:
            return set()
        if self.run.skip_permissions or self.policy.allow_all:
            return {"check_background_task"} if self.plan_mode else set()
        hidden: set[str] = set()
        grants = {grant.tool for grant in self.policy.grants}
        if self.policy.remote_endpoint:
            hidden.update(READ_ONLY_TOOLS - {"read_tool_output"})
        if self.policy.remote_endpoint or not self.policy.accept_edits:
            hidden.update(WRITE_TOOLS)
        if "fetch_url" not in grants:
            hidden.add("fetch_url")
        if "shell_execute" not in grants or self.plan_mode:
            hidden.update(("shell_execute", "check_background_task"))
        return hidden

    async def _stream(self, *, allow_tools: bool = True) -> dict[int, Call]:
        messages = await self.prepare_messages(
            self.history, self.plan_mode, self.session, self.run.sessions_dir
        )
        options = adaptive_options(self.run.model, self.history, dict(self.request_options))
        if not allow_tools:
            options.pop("tools", None)
        else:
            definitions = options.get("tools", TOOL_DEFINITIONS)
            if self.plan_mode:
                definitions = plan_tools(definitions)
            elif self.external and self.external.definitions and "tools" not in options:
                definitions = [*definitions, *self.external.definitions]
            hidden: set[str] = set() if "tools" in options else self._unavailable_tools()
            if hidden:
                if not self.plan_mode and hidden & WRITE_TOOLS:
                    messages = with_system_note(
                        messages,
                        "Headless run: file edits need approval and are unavailable. "
                        "Report any work you cannot perform.",
                    )
                definitions = [t for t in definitions if t["function"]["name"] not in hidden]
            if definitions is not TOOL_DEFINITIONS:
                options["tools"] = definitions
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
        choice = await self.approve(call, decision)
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
        terminal_directory: Callable[[], str | None] | None = None,
        denied: str,
    ) -> tuple[str, str]:
        """Apply the same guard, plan restrictions and outcome accounting in every client."""
        name, args = call["name"], call["arguments"]
        if guard and (blocked := guard.check(name, args, compare_content=True)) is not None:
            return blocked, "failed"
        if plan_mode and (name in PLAN_MODE_BLOCKED_TOOLS or external):
            result, status = PLAN_MODE_DENIED, "failed"
        elif not await authorize():
            result, status = denied, "denied"
        else:
            if terminal_directory and (directory := terminal_directory()):
                cwd = Path(directory)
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
        history: list[dict[str, Any]],
        compactions: list[dict[str, Any]],
        policy: PolicyContext,
        grant: Grant | None,
        versions: FileVersions,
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
        owner: str | None = None,
        on_output: OutputCallback | None = None,
        track: Callable[[asyncio.Task[str] | None], None] | None = None,
    ) -> str:
        if name == "read_tool_output":
            return await asyncio.to_thread(read_tool_output, arguments, history, compactions)
        origins, internal = fetch_origins(policy, grant)
        context = ToolContext(
            cwd=policy.cwd,
            ruff_check=ruff_check,
            file_versions=versions,
            read_roots=None
            if tool_access(name, policy) == "allow"
            else read_roots(name, policy, grant),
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
            self.out.note(f"denied {name} {_preview(name, arguments)}: needs approval{why}")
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
            self.out.progress(f"running {name} {_preview(name, arguments)}")
            stop = threading.Event()
            return await self.execute_local(
                name,
                arguments,
                history=self.history,
                compactions=self.session.compactions,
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
                owner=self.background_owner,
            )

        try:
            result, status = await self.dispatch(
                call,
                loop_guard,
                self.plan_mode,
                authorize,
                run,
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
        return result, status

    async def try_mask(self) -> bool:
        masked = automatic_mask(
            self.history,
            _context_used(self.last_usage),
            self.context_length,
            self.run.auto_compact_threshold,
        )
        if masked is None:
            return False
        await self._commit_auto_compaction(masked, forced=False)
        return True

    @staticmethod
    async def compact_turn(
        history: list[dict[str, Any]],
        *,
        forced: bool,
        used: int | None,
        total: int | None,
        threshold: float,
        summarise: Callable[[slice], Awaitable[str | None]],
    ) -> Compaction | None:
        """Choose a rewrite for the client to archive, or None on a stop or no change.

        On overflow the one retry needs as much room as possible. Include the latest
        tool batch in the summary, falling back to /compact tools only if it fails.
        """
        if not forced:
            masked = automatic_mask(history, used, total, threshold)
            if masked is not None:
                return masked
            if not past_threshold(used, pending_tokens(history), total, threshold):
                return None
        cut = turn_summary_span(history, keep_latest=not forced)
        if cut is None or not (forced or worth_summarising(history, cut.span)):
            return None
        try:
            summary = await summarise(cut.span)
            if summary is None:  # The user stopped the summary.
                return None
            if not summary:
                raise ValueError("The model returned an empty summary.")
        except Exception:
            if forced:
                dropped = drop_tool_outputs(history)
                if dropped.archived:
                    return dropped
            raise
        return apply_summary(history, cut.span, summary, cut.carried)

    async def _compact(self, *, forced: bool = False) -> bool:
        try:
            result = await self.compact_turn(
                self.history,
                forced=forced,
                used=_context_used(self.last_usage),
                total=self.context_length,
                threshold=self.run.auto_compact_threshold,
                summarise=self._summarise,
            )
        except Exception as exc:
            self.compact_failed = True
            reason = f"Could not compact: {_chat_error(exc, self.run.base_url)}"
            self.out.note(reason if forced else f"{reason} {THRESHOLD_CHECKS_PAUSED}")
            return False
        if result is None:
            return False
        await self._commit_auto_compaction(result, forced=forced)
        return True

    async def _commit_auto_compaction(self, result: Compaction, *, forced: bool) -> None:
        count = self._archive(result)
        self.compact_failed = False
        if result.kind == "summary":
            self.out.progress(f"compacted {count} messages into a summary")
        elif forced:
            self.out.progress(f"dropped {count} older tool outputs to recover from overflow")
        else:
            self.out.progress(f"masked {count} older tool outputs")
        await self.out.event("compaction", messages=count)

    async def compact(self, *, tools_only: bool = False) -> int:
        """Compact between turns. Keep the original history on failure or cancellation."""
        if tools_only:
            result = drop_tool_outputs(self.history)
            if not result.archived:
                return 0
            return self._archive(result)
        span = summary_span(self.history)
        if span is None:
            return 0
        summary = await self._summarise(span)
        if not summary:
            raise ValueError("The model returned an empty summary.")
        return self._archive(apply_summary(self.history, span, summary))

    @staticmethod
    async def collect_summary(events: Any, set_context: Callable[[int], None]) -> str:
        """Only a cleanly completed, tool-free response may replace live history."""
        chunks: list[str] = []
        complete = False
        async for event in events:
            if event["kind"] == "context_length":
                set_context(event["context_length"])
            elif event["kind"] == "done":
                complete = True
            elif event["kind"] in {"error", "stop_reason", "tool_call"}:
                raise ValueError("The model could not finish the summary.")
            elif event["kind"] == "content":
                chunks.append(event["chunk"])
        if not complete:
            raise ValueError("The summary stream ended without confirming completion.")
        return "".join(chunks).strip()

    async def _summarise(self, span: slice) -> str:
        self.out.progress("compacting the conversation")
        options = {k: v for k, v in self.request_options.items() if k != "tools"}
        options["cache_prompt"] = False
        stream = self.stream(
            base_url=self.run.base_url,
            model=self.run.model,
            messages=summary_request(self.history, span),
            api_key=self.run.api_key,
            tools=False,
            report_completion=True,
            request_options=options,
        )
        async with aclosing(stream) as events:
            return await self.collect_summary(
                events, lambda size: setattr(self, "context_length", size)
            )

    def _archive(self, result: Compaction) -> int:
        self.history = result.history
        self.session.messages = self.history
        self.session.record_compaction(result.kind, result.archived, result.summary)
        self.last_usage = {}
        self.session.context_tokens = None
        return len(result.archived)

    @staticmethod
    async def with_overflow_retry(
        state: TurnState,
        request: Callable[[], Awaitable[dict[int, Call]]],
        recover: Callable[[], Awaitable[bool]],
    ) -> dict[int, Call]:
        # A stream may overflow after sending partial text, reasoning or usage.
        # Discard that draft only if we can actually retry the request.
        draft = state.record.copy()
        try:
            return await request()
        except ContextOverflowError:
            if not await recover():
                raise
        state.record = draft
        return await request()

    async def _reply(self) -> dict[int, Call]:
        async def recover() -> bool:
            return self.run.auto_compact and await self._compact(forced=True)

        return await self.with_overflow_retry(self, self._stream, recover)

    async def prompt(self, content: str | list[dict[str, str]]) -> None:
        self.stop_reason = "end_turn"
        self.interrupted = False
        self.compact_failed = False
        self.reply = ""
        self.paused = False
        self.usage = {}
        self.history.append({"role": "user", "content": content})
        self._new_record()
        try:
            await self._turn()
        except BaseException as exc:
            if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)):
                self.record["stopped"] = True
                self._commit()
            elif self.record.get("content") or self.record.get("thinking"):
                self._commit()
            self.finish_tool_history(self)
            raise

    def _can_parallelize_read(self, call: Call) -> bool:
        """Only parallelize read-only calls that will not trigger an interactive approval prompt."""
        if call["name"] not in READ_ONLY_TOOLS:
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
        self.verification = TurnVerification()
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

        async def paused(text: str) -> None:
            self.paused = True
            await self.out.event("text", delta=text)

        await self.drive_turn(
            self,
            model=self.run.model,
            cwd=self.run.cwd,
            reply=self._reply,
            commit=self._commit,
            execute=execute,
            advance=advance,
            stopped=lambda: self.interrupted,
            finished=lambda: self.stop_reason != "end_turn",
            can_run_shell=self._can_run_shell(),
            can_parallelize=self._can_parallelize_read,
            paused=paused,
        )
        self.reply = self.record["content"]

    @staticmethod
    async def drive_turn(
        state: TurnState,
        *,
        model: str,
        cwd: Path,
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
    ) -> None:
        """Own call ordering, history and verification across all chat front ends.

        ``batched`` receives a number, unique within the reply, and the call indexes
        of each group just before its calls start together.
        """

        def parallel_read(call: Call) -> bool:
            return (
                can_parallelize is not None
                and call["name"] in READ_ONLY_TOOLS
                and can_parallelize(call)
            )

        progress = TurnProgress(model, cwd)
        blocked_batches = 0
        nudged = False
        empty_retried = False
        while True:
            started = time.monotonic()
            calls = await reply()
            metrics: dict[str, Any] = state.record.get("progress", {})
            if calls or progress.calls:
                metrics.update(progress.totals())
                metrics["verification"] = state.verification.outcome
                if not calls and (unresolved := state.verification.unresolved()):
                    metrics["unresolved_checks"] = unresolved
            if metrics:
                metrics["request_ms"] = round((time.monotonic() - started) * 1000)
                state.record["progress"] = metrics
            if finished():
                commit()
                return
            if not calls:
                blocked_batches = 0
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
                blocked_before = progress.blocked_calls
                metrics["batch_size"] = len(ordered)
                if all(call["name"] in READ_ONLY_TOOLS for _, call in ordered):
                    metrics["next_effort"] = "low"
                runs: list[dict[str, Any] | None] = []
                batches = 0

                def append_result(
                    call: Call, result: str, status: str, group: int | None = None
                ) -> None:
                    # Preserve TUI clocks. Other clients save results in model
                    # order as they arrive, even if the batch is interrupted.
                    runs.append(
                        {"state": status} if group is None else {"state": status, "batch": group}
                    )
                    state.record.setdefault("tool_runs", runs)
                    state.history.append(
                        progress.observe(call, cap_output(result), status, metrics)
                    )
                    metrics.update(progress.totals())
                    metrics["verification"] = state.verification.outcome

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
                        append_result(call, *await execute(index, call))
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
                        for (_, call), outcome in zip(batch, outcomes, strict=True):
                            if isinstance(outcome, BaseException):
                                runs.append(None)
                                if first_error is None:
                                    first_error = outcome
                                continue
                            append_result(call, *outcome, group=batches)
                        if first_error is not None:
                            raise first_error
                        if stopped():
                            raise asyncio.CancelledError
                # Count responses, not individual calls. Even a large batch of
                # duplicates gives the model a chance to act on the feedback.
                if progress.blocked_calls - blocked_before == len(ordered):
                    blocked_batches += 1
                else:
                    blocked_batches = 0
                if progress.stalls >= 3 or blocked_batches >= 3:
                    await advance()
                    reason = (
                        "three replies containing only blocked repeat calls"
                        if blocked_batches >= 3
                        else "repeated unchanged file reads"
                    )
                    state.record["content"] = (
                        f"Paused after {reason}. "
                        "I couldn't make further progress. Last verification status: "
                        + state.verification.outcome
                        + "."
                    )
                    state.record["progress"] = {
                        **progress.totals(),
                        "paused": True,
                        "unresolved_checks": state.verification.unresolved(),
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
    " search_files, list_files, and narrow read_file ranges. Use read_tool_output for"
    " specific matches or lines missing from a preview. Be concise and cite exact file"
    " paths, line numbers, and symbol names so the parent agent need not re-read whole files."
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
) -> str:
    """Run an isolated read-only subagent turn and return only its final findings."""
    validated = validate_explore_args(arguments, context)
    if isinstance(validated, ToolFailure):
        return validated
    question, target = validated
    scope_note = (
        f"Focus on `{target}` (working directory: `{context.cwd}`)."
        if target.resolve() != context.cwd.resolve()
        else f"Working directory: `{context.cwd}`."
    )
    roots = context.read_roots
    if roots is not None and not any(context.cwd.resolve().is_relative_to(r) for r in roots):
        scope_note += f" Only `{target}` can be read, so always pass a path inside it."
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
    child.context = ToolContext(
        cwd=context.cwd, read_roots=context.read_roots, stop=context.stop, write_roots=()
    )
    try:
        await child.prompt(run.task)
        if child.paused and not await child.answer_after_pause():
            return ToolFailure(
                "Error: explore_codebase kept repeating the same calls and returned no findings."
                " Ask a narrower question or search directly."
            )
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
        await self._final_answer()
        return {}

    async def answer_after_pause(self) -> str:
        """Nobody can resume a child, so ask for what it found instead of its pause notice."""
        self.history.pop()  # The notice. Its record was the last thing committed.
        self._new_record()
        await self._final_answer()
        self.reply = self.record["content"]
        return self.reply

    async def _final_answer(self) -> None:
        self.history.append(
            {
                "role": "user",
                "content": "Limit reached. Summarise findings with file paths and lines.",
                "automated_check": True,
            }
        )
        await self._stream(allow_tools=False)
        # Without tools, a model that still tries to call one sends the markup as text.
        text = re.sub(r"<tool_call>.*?(?:</tool_call>|\Z)", "", self.record["content"], flags=re.S)
        self.record["content"] = text.strip()

    async def _run_tool(
        self, call: Call, loop_guard: ToolLoopGuard | None = None
    ) -> tuple[str, str]:
        name, args = call["name"], call["arguments"]
        if name not in EXPLORE_READ_TOOL_NAMES:
            return f"Error: subagent is read-only and cannot call '{name}'", "failed"
        if loop_guard and (blocked := loop_guard.check(name, args)):
            return blocked, "failed"
        if name == "read_tool_output":
            result = await asyncio.to_thread(
                read_tool_output, args, self.history, self.session.compactions
            )
        else:
            result = await asyncio.to_thread(self.execute, name, args, context=self.context)
        failed = isinstance(result, ToolFailure)
        if loop_guard:
            loop_guard.record(name, args, failed=failed)
        return result, "failed" if failed else "done"
