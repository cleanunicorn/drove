"""Shared multi-turn chat loop for headless and ACP clients."""

import asyncio
import concurrent.futures
import threading
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from drove.chat_images import payload_messages, referenced_assets
from drove.chat_models import fetch_context_length
from drove.compaction import (
    RESTATED,
    Compaction,
    apply_summary,
    drop_tool_outputs,
    mask_old_observations,
    past_threshold,
    pending_tokens,
    summary_request,
    summary_span,
    threshold_tokens,
    turn_summary_span,
    worth_summarising,
)
from drove.sessions import Session, new_session, read_asset, save_session, session_endpoint
from drove.tool_policy import (
    WRITE_TOOLS,
    Decision,
    Grant,
    PolicyContext,
    cap_output,
    cap_tool_messages,
    decide,
    fetch_origins,
    is_local_endpoint,
    origin_decision,
    read_roots,
)
from drove.tools import (
    EXPLORE_READ_TOOL_NAMES,
    EXPLORE_TOOL_DEFINITIONS,
    PLAN_MODE_BLOCKED_TOOLS,
    PLAN_MODE_DENIED,
    TOOL_DEFINITIONS,
    OriginApproval,
    ToolContext,
    ToolFailure,
    ToolLoopGuard,
    check_file_syntax,
    execute_tool,
    resolve_edited_path,
    validate_explore_args,
    with_plan_mode_note,
)
from drove.tui.previews import _context_used
from drove.tui.stream import ContextOverflowError, _chat_error, stream_chat_events

HEADLESS_DENIED = (
    "Error: Tool call denied. drove chat is running non-interactively (-p), so nobody "
    "can approve this call; it needs a saved allowed_tools grant or "
    "--dangerously-skip-permissions. Continue without it."
)
_NOT_RUN = "Error: Tool not executed because the reply was stopped."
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
    skip_permissions: bool = False
    accept_edits: bool = False
    plan_mode: bool = False
    json_output: bool = False
    auto_compact: bool = False
    auto_compact_threshold: float = 0.8
    cwd: Path = field(default_factory=lambda: Path.cwd().resolve())


type Call = dict[str, str]
type Approval = Literal["once", "session", "always", "deny"]
type Approve = Callable[[Call, Decision], Awaitable[Approval]]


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
        self.policy = PolicyContext(
            run.cwd,
            not is_local_endpoint(run.base_url),
            run.grants,
            False,
            False,
            skill_roots=run.skill_roots,
            accept_edits=run.accept_edits,
        )
        self.plan_mode = run.plan_mode
        self.record: dict[str, Any] = {}
        self.committed = False
        self.reply = ""
        self.usage: dict[str, int] = {}
        # The latest reply's usage, for the auto-compaction threshold.
        self.last_usage: dict[str, int] = {}
        self.context_length: int | None = None
        self.request_options: dict[str, Any] = dict(run.request_options)
        # A failed or empty summary turns auto-compaction off for the rest of the run.
        self.compact_failed = False
        self.interrupted = False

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
        messages: list[dict[str, Any]] = (
            with_plan_mode_note(self.history) if self.plan_mode else self.history
        )
        if referenced_assets(messages):
            # A resumed session's images are references to files beside it; send their data.
            session, sessions_dir = self.session, self.run.sessions_dir
            messages = await asyncio.to_thread(
                payload_messages,
                messages,
                lambda asset: read_asset(sessions_dir, session, asset),
            )
        options = dict(self.request_options)
        if self.external and self.external.definitions:
            options["tools"] = [*TOOL_DEFINITIONS, *self.external.definitions]
        stream = self.stream(
            base_url=self.run.base_url,
            model=self.run.model,
            messages=messages,
            **({"request_options": options} if options else {}),
            api_key=self.run.api_key,
        )
        # These sessions also open in the TUI. Keep one report per chat request,
        # including partial responses, but skip a rejection before any output.
        received = False
        self.session.context_tokens = None
        try:
            async with aclosing(stream) as events:
                async for event in events:
                    kind = event["kind"]
                    if kind in {"content", "thinking", "tool_call", "usage"}:
                        received = True
                    if kind == "context_length":
                        self.context_length = event["context_length"]
                    elif kind == "usage":
                        usage.update(event["usage"])
                    elif kind == "stop_reason":
                        self.stop_reason = event["reason"]
                    elif kind == "thinking":
                        self.record["thinking"] = self.record.get("thinking", "") + event["chunk"]
                        await self.out.event("thinking", delta=event["chunk"])
                    elif kind == "content":
                        self.record["content"] += event["chunk"]
                        await self.out.event("text", delta=event["chunk"])
                    elif kind == "tool_call":
                        call = tool_calls.setdefault(
                            event["index"], {"id": "", "name": "", "arguments": ""}
                        )
                        for key in ("id", "name"):
                            if event.get(key):
                                call[key] = event[key]
                        call["arguments"] += event.get("arguments", "")
            received = True
            self.session.context_tokens = _context_used(usage)
        finally:
            if received:
                self.session.generation.record(usage.get("completion_tokens"))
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

    async def _run_tool(
        self, call: dict[str, str], loop_guard: ToolLoopGuard | None = None
    ) -> tuple[str, str]:
        """Run or deny one call; returns its result text and status."""
        name, arguments = call["name"], call["arguments"]
        await self.out.event("tool_start", id=call["id"], name=name, arguments=arguments)
        if loop_guard is not None and (blocked := loop_guard.check(name, arguments)) is not None:
            await self.out.event("tool_running", id=call["id"])
            return await self._tool_result(call, blocked)
        if self.plan_mode and name in PLAN_MODE_BLOCKED_TOOLS:
            await self.out.event("tool_running", id=call["id"])
            if loop_guard is not None:
                loop_guard.record(name, arguments, failed=True)
            return await self._tool_result(call, ToolFailure(PLAN_MODE_DENIED))
        server = self.external.server(name) if self.external else None
        decision = decide(name, arguments, self.policy, mcp_server=server)
        if not await self._allowed(call, decision):
            why = f" ({decision.reason})" if decision.reason else ""
            self.out.note(f"denied {name} {_preview(arguments)}: needs approval{why}")
            await self.out.event("tool_end", id=call["id"], name=name, status="denied")
            if loop_guard is not None:
                loop_guard.record(name, arguments, failed=True)
            return (
                "Error: Tool call denied by user." if self.approve else HEADLESS_DENIED
            ), "denied"
        await self.out.event("tool_running", id=call["id"])
        if server is not None and self.external:
            result = await self.external.call(name, arguments)
            text, status = await self._tool_result(call, result)
            if loop_guard is not None:
                loop_guard.record(name, arguments, failed=(status != "done"))
            return text, status
        self.out.progress(f"running {name} {_preview(arguments)}")
        grant = decision.grant
        origins, internal_origins = fetch_origins(self.policy, grant)
        stop = threading.Event()
        context = ToolContext(
            cwd=self.run.cwd,
            read_roots=read_roots(name, self.policy, grant),
            write_roots=(Path(grant.directory),)
            if name in WRITE_TOOLS and grant is not None and grant.directory is not None
            else None,
            approved_origins=origins,
            internal_origins=internal_origins,
            approve_origin=self._redirect(call, stop),
            stop=stop,
            background_owner=self.session.id if self.approve else None,
        )
        if name == "explore_codebase":
            result = await run_explore_subagent(
                arguments,
                context,
                base_url=self.run.base_url,
                model=self.run.model,
                api_key=self.run.api_key,
                request_options=self.request_options,
                stream=self.stream,
                execute=self.execute,
            )
            text, status = await self._tool_result(call, result)
            if loop_guard is not None:
                loop_guard.record(name, arguments, failed=(status != "done"))
            return text, status
        # A started tool cannot be undone: on interrupt, kill a running shell command,
        # wait for the tool and keep its real result, as the TUI does, so a resumed
        # session never misstates what ran.
        task = asyncio.ensure_future(
            asyncio.to_thread(self.execute, name, arguments, context=context)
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
            await self.out.event("tool_end", id=call["id"], name=name, status="failed")
            raise
        text, status = await self._tool_result(call, result)
        if loop_guard is not None:
            loop_guard.record(name, arguments, failed=(status != "done"))
        return text, status

    async def _tool_result(self, call: Call, result: str) -> tuple[str, str]:
        name = call["name"]
        status = "failed" if isinstance(result, ToolFailure) else "done"
        self.out.progress(f"{name} {status}")
        await self.out.event(
            "tool_end",
            id=call["id"],
            name=name,
            status=status,
            output=cap_output(result),
        )
        return str(result), status

    async def _compact(self, *, forced: bool = False) -> bool:
        """Compact mid-turn: Tier-1 observation masking first, else Tier-2 LLM summary.

        *forced* (the endpoint rejected the request as too long) summarises the latest
        call too, for the most room, and never skips; otherwise lightweight observation
        masking runs first when masking older tool results drops context below the
        threshold without an extra LLM summary call.
        """
        if not forced and self.context_length is not None and self.context_length > 0:
            masked, saved_tokens = mask_old_observations(self.history)
            used_now = (_context_used(self.last_usage) or 0) + pending_tokens(self.history)
            limit = threshold_tokens(self.context_length, self.run.auto_compact_threshold)
            if masked.archived and saved_tokens > 0 and used_now - saved_tokens < limit:
                count = self._archive(masked, None)
                self.out.progress(f"masked {count} older tool outputs")
                await self.out.event("compaction", messages=count)
                return True

        cut = turn_summary_span(self.history, keep_latest=not forced)
        if cut is None or not (forced or worth_summarising(self.history, cut.span)):
            return False
        try:
            result, summary = await self._summarise(cut.span, cut.carried)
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

    async def _summarise(self, span: slice, carried: int | None = None) -> tuple[Compaction, str]:
        self.out.progress("compacting the conversation")
        chunks: list[str] = []
        stream = self.stream(
            base_url=self.run.base_url,
            model=self.run.model,
            messages=summary_request(self.history, span),
            api_key=self.run.api_key,
            tools=False,
            **({"request_options": self.request_options} if self.request_options else {}),
        )
        async with aclosing(stream) as events:
            async for event in events:
                if event["kind"] == "context_length":
                    self.context_length = event["context_length"]
                elif event["kind"] == "stop_reason":
                    raise ValueError("The model could not finish the summary.")
                if event["kind"] == "content":
                    chunks.append(event["chunk"])
        summary = "".join(chunks).strip()
        if not summary:
            raise ValueError("The model returned an empty summary.")
        return apply_summary(self.history, span, summary, carried), summary

    def _archive(self, result: Compaction, summary: str | None) -> int:
        self.history = result.history
        self.session.compactions.append(
            {
                "kind": "summary" if summary else "tools",
                "at": datetime.now().isoformat(timespec="seconds"),
                **({"summary": summary} if summary else {}),
                "messages": result.archived,
            }
        )
        self.last_usage = {}
        self.session.context_tokens = None
        return len(result.archived)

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

    async def prompt(self, content: str | list[dict[str, str]]) -> None:
        self.stop_reason = "end_turn"
        self.interrupted = False
        self.compact_failed = False
        self.reply = ""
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
            self._finish_tool_history()
            raise

    async def _turn(self) -> None:
        if self.context_length is None and (self.run.auto_compact or self.approve):
            self.context_length = await self.context_size(
                self.run.base_url, self.run.api_key, self.run.model
            )
        loop_guard = ToolLoopGuard()
        touched_files: list[Path] = []
        syntax_nudged = False
        while True:
            tool_calls = await self._reply()
            if not tool_calls or self.stop_reason != "end_turn":
                if not tool_calls and self.stop_reason == "end_turn" and not syntax_nudged:
                    errors = [
                        err
                        for path in touched_files
                        if (err := check_file_syntax(path)) is not None
                    ]
                    if errors:
                        syntax_nudged = True
                        self._commit()
                        self.history.append(
                            {
                                "role": "user",
                                "content": "[Automated syntax check] " + " ".join(errors),
                                RESTATED: True,
                            }
                        )
                        self.save()
                        self._new_record()
                        continue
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
                result, status = await self._run_tool(call, loop_guard)
                if status == "done":
                    edited = resolve_edited_path(call["name"], call["arguments"], self.run.cwd)
                    if edited is not None and edited not in touched_files:
                        touched_files.append(edited)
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
            self._new_record()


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
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _EXPLORE_SYSTEM_PROMPT},
        {"role": "user", "content": f"{scope_note}\n\nQuestion: {question}"},
    ]
    child_ctx = ToolContext(cwd=context.cwd, read_roots=context.read_roots, stop=context.stop)
    guard = ToolLoopGuard()
    base_opts = dict(request_options or {})

    for step in range(_EXPLORE_MAX_STEPS + 1):
        allow_tools = step < _EXPLORE_MAX_STEPS
        if not allow_tools:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Exploration step limit reached. Summarise your findings concisely with"
                        " exact file paths and line numbers."
                    ),
                }
            )
        opts = {**base_opts, "tools": EXPLORE_TOOL_DEFINITIONS} if allow_tools else dict(base_opts)
        chunks: list[str] = []
        thinking_chunks: list[str] = []
        tool_calls: dict[int, dict[str, str]] = {}
        events_gen = stream(
            base_url=base_url,
            model=model,
            messages=messages,
            api_key=api_key,
            **({"tools": False} if not allow_tools else {}),
            **({"request_options": opts} if opts else {}),
        )
        async with aclosing(events_gen) as events:
            async for event in events:
                kind = event["kind"]
                if kind == "content":
                    chunks.append(event["chunk"])
                elif kind == "thinking":
                    thinking_chunks.append(event["chunk"])
                elif kind == "tool_call" and allow_tools:
                    tc = tool_calls.setdefault(
                        event["index"], {"id": "", "name": "", "arguments": ""}
                    )
                    for key in ("id", "name"):
                        if event.get(key):
                            tc[key] = event[key]
                    tc["arguments"] += event.get("arguments", "")

        text = "".join(chunks).strip()
        if not tool_calls or not allow_tools:
            return text or "(Subagent finished without returning findings.)"

        ordered = [tool_calls[idx] for idx in sorted(tool_calls)]
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(chunks),
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for tc in ordered
            ],
        }
        if thinking_chunks:
            assistant_msg["thinking"] = "".join(thinking_chunks)
        messages.append(assistant_msg)

        for tc in ordered:
            t_name, t_args = tc["name"], tc["arguments"]
            if t_name not in EXPLORE_READ_TOOL_NAMES:
                obs: str = ToolFailure(f"Error: subagent is read-only and cannot call '{t_name}'")
            elif (blocked := guard.check(t_name, t_args)) is not None:
                obs = blocked
            else:
                obs = await asyncio.to_thread(execute, t_name, t_args, context=child_ctx)
                guard.record(t_name, t_args, failed=isinstance(obs, ToolFailure))
            messages.append(
                {"role": "tool", "tool_call_id": tc["id"], "content": cap_output(str(obs))}
            )

    return "(Subagent finished without returning findings.)"
