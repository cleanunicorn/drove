"""One automatic resend when the model dies before its reply is complete."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from drove import resend as resend_module
from drove.acp import Conversation
from drove.agent_loop import AgentLoop, AgentRun
from drove.compaction import SUMMARY_PROMPT, summary_span
from drove.config import Config
from drove.headless import HeadlessRun, run_headless
from drove.resend import ModelLostError, Resend
from drove.sessions import latest_session, new_session
from drove.startup_errors import MODEL_LOST_FIELD, MODEL_LOST_HEADER, OUT_OF_MEMORY
from drove.tui import GoChat
from drove.tui.stream import ContextOverflowError, stream_chat_events
from tests.chat_helpers import idle, messages, notes, shutdown_chat, submit, tools, until

Reply = list[dict[str, Any] | Exception]

OOM = ModelLostError(OUT_OF_MEMORY.message("m"))
CUT = httpx.ReadError("gone")
REFUSED = httpx.ConnectError("refused")
OOM_NOTICE = "The model stopped (out of memory). Restarting it and sending the request again."


def text(chunk: str) -> dict[str, Any]:
    return {"kind": "content", "chunk": chunk}


def call(name: str, arguments: str, index: int = 0) -> dict[str, Any]:
    return {
        "kind": "tool_call",
        "index": index,
        "id": f"c{index}",
        "name": name,
        "arguments": arguments,
    }


USAGE = {"kind": "usage", "usage": {"prompt_tokens": 50, "completion_tokens": 5}}
# Text, reasoning and a whole tool call arrive, then the model dies.
PARTIAL: Reply = [
    {"kind": "thinking", "chunk": "half a thought"},
    text("half a reply"),
    call("list_files", '{"path": "."}'),
]
DONE: Reply = [text("Done"), USAGE]


class Script:
    """A fake stream: one reply per request. An exception in a reply ends it there."""

    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict[str, Any]]] = []

    def __call__(self, history: Any = None, *_: Any, **kwargs: Any) -> AsyncGenerator[Any]:
        sent = kwargs.get("messages", history)
        self.requests.append(json.loads(json.dumps(sent)))
        return self._events(self.replies.pop(0))

    async def _events(self, reply: Reply) -> AsyncGenerator[Any]:
        for event in reply:
            if isinstance(event, Exception):
                raise event
            yield event


class Recorder:
    """An AgentLoop output that records what a front end is told."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.notes: list[str] = []

    async def event(self, kind: str, **data: Any) -> None:
        self.events.append({"type": kind, **data})

    def progress(self, message: str) -> None: ...

    def note(self, message: str) -> None:
        self.notes.append(message)


def agent(tmp_path: Path, script: Script, **options: Any) -> AgentLoop:
    run = AgentRun("http://test", "m", "", tmp_path, cwd=tmp_path, skip_permissions=True)
    return AgentLoop(run, Recorder(), stream=script, **options)


# ── AgentLoop: headless and ACP ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("error", "notice"),
    [
        (OOM, OOM_NOTICE),
        (ModelLostError("gone"), OOM_NOTICE.replace(" (out of memory)", "")),
        (CUT, "Lost the connection to the server. Reconnecting to send the request again."),
        (httpx.RemoteProtocolError("incomplete chunked read"), "Lost the connection"),
    ],
)
async def test_headless_resends_the_same_messages_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, notice: str
) -> None:
    script = Script([*PARTIAL, error], DONE)
    execute = MagicMock()
    monkeypatch.setattr("drove.headless.stream_chat_events", script)
    monkeypatch.setattr("drove.headless.execute_tool", execute)
    run = HeadlessRun("http://test", "m", "hi", tmp_path, cwd=tmp_path, json_output=True)
    stdout, stderr = io.StringIO(), io.StringIO()
    assert await run_headless(run, stdout=stdout, stderr=stderr) == 0

    execute.assert_not_called()  # the partial reply asked for a tool
    assert len(script.requests) == 2 and script.requests[0] == script.requests[1]
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    resends = [e for e in events if e["type"] == "resend"]
    assert len(resends) == 1 and resends[0]["discard"] is True
    assert resends[0]["reason"].startswith(notice)
    assert stderr.getvalue().count(notice) == 1
    assert events[-1]["reply"] == "Done"
    assert events[-1]["usage"]["completion_tokens"] == 5
    session = latest_session(tmp_path, "m")
    assert session is not None
    assert [(m["role"], m["content"]) for m in session.messages] == [
        ("user", "hi"),
        ("assistant", "Done"),
    ]
    assert "half" not in json.dumps(session.messages)
    # Two requests ran and one reported its tokens, so the total is a lower bound.
    assert (session.generation.requests, session.generation.display) == (2, "≥ 5 tok")


async def test_a_model_that_always_dies_is_resent_once(tmp_path: Path) -> None:
    script = Script([text("one"), OOM], [text("two"), OOM], [text("three"), OOM])
    loop = agent(tmp_path, script)
    with pytest.raises(ModelLostError):
        await loop.prompt("hi")
    assert len(script.requests) == 2
    # The next prompt within the window gets no resend at all.
    with pytest.raises(ModelLostError):
        await loop.prompt("again")
    assert len(script.requests) == 3
    assert loop.out.notes == [OOM_NOTICE]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Request failed (HTTP 404): no such model"),
        RuntimeError("Request failed (HTTP 503): not enough memory to start"),
        ContextOverflowError("Request failed (HTTP 400): too long"),
        RuntimeError("the model server reported an error"),
        httpx.ReadTimeout("slow"),
        REFUSED,  # never connected in this chat
        asyncio.CancelledError(),
    ],
)
async def test_other_failures_are_not_resent(tmp_path: Path, error: BaseException) -> None:
    script = Script([text("half"), error], DONE)  # type: ignore[list-item]
    if isinstance(error, asyncio.CancelledError):
        script._events = _cancelled  # type: ignore[method-assign]
    loop = agent(tmp_path, script)
    with pytest.raises(type(error)):
        await loop.prompt("hi")
    assert len(script.requests) == 1
    assert not loop.out.notes  # type: ignore[attr-defined]


async def _cancelled(reply: Reply) -> AsyncGenerator[Any]:
    yield reply[0]
    raise asyncio.CancelledError


async def test_a_stop_during_the_wait_prevents_the_resend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(resend_module, "RESEND_DELAY_SECONDS", 30.0)
    script = Script([*PARTIAL, OOM], DONE)
    loop = agent(tmp_path, script)
    task = asyncio.create_task(loop.prompt("hi"))
    await until(lambda: loop.out.notes)  # type: ignore[attr-defined]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(script.requests) == 1
    assert "half" not in json.dumps(loop.history)


async def test_a_resend_waits_for_a_restarting_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(resend_module, "RECONNECT_SECONDS", 60.0)
    script = Script([text("half"), CUT], [REFUSED], [REFUSED], DONE)
    loop = agent(tmp_path, script)
    await loop.prompt("hi")
    assert loop.reply == "Done"
    assert len(loop.out.notes) == 1  # type: ignore[attr-defined]

    # A server that went away between two replies is waited for as well, until the deadline.
    monkeypatch.setattr(resend_module, "DEATH_WINDOW_SECONDS", 0.0)
    monkeypatch.setattr(resend_module, "RECONNECT_SECONDS", 0.0)
    script.replies = [[REFUSED], [REFUSED], DONE]
    with pytest.raises(httpx.ConnectError):
        await loop.prompt("again")
    assert script.replies == [DONE]


@pytest.mark.parametrize("steps", [12, 0])  # with 0, the only request is the final summary
async def test_explore_subagents_share_the_limit_of_the_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, steps: int
) -> None:
    monkeypatch.setattr("drove.agent_loop._EXPLORE_MAX_STEPS", steps)
    explore = call("explore_codebase", '{"question": "where?"}')
    script = Script([explore], [text("half"), OOM], [text("found it")], [text("half"), OOM])
    loop = agent(tmp_path, script)
    with pytest.raises(ModelLostError):
        await loop.prompt("hi")
    assert script.requests[1] == script.requests[2]
    assert next(m for m in loop.history if m["role"] == "tool")["content"] == "found it"
    assert not script.replies  # the second death was not followed by a resend
    # The subagent's reply was never shown, so there is nothing to void.
    resends = [e for e in loop.out.events if e["type"] == "resend"]  # type: ignore[attr-defined]
    assert [e["discard"] for e in resends] == [False]


async def test_a_model_that_dies_in_a_cached_summary_is_asked_in_the_short_form(
    tmp_path: Path,
) -> None:
    """Its cache died with it, so repeating the whole conversation would only take longer."""
    script = Script([text("half a summary"), OOM], [text("the gist")])
    run = AgentRun("http://127.0.0.1:1", "m", "", tmp_path, cwd=tmp_path)  # a local server
    loop = AgentLoop(run, Recorder(), stream=script)
    loop.history += [
        {"role": "user" if n % 2 == 0 else "assistant", "content": f"{n} " + "x" * 4000}
        for n in range(8)
    ]
    loop.context_length = 100_000
    loop.last_usage = {"prompt_tokens": 9000, "completion_tokens": 10, "total_tokens": 9010}
    span = summary_span(loop.history)
    assert span is not None
    _, summary = await loop._summarise(span)
    assert summary == "the gist"
    cached, short = script.requests
    assert cached[-1]["content"] == SUMMARY_PROMPT and len(cached) == len(loop.history) + 1
    assert len(short) == 2


@pytest.mark.parametrize("separate", [[text("the gist")], [OOM]])
async def test_an_earlier_death_does_not_prevent_the_short_form(
    tmp_path: Path, separate: Reply
) -> None:
    script = Script([OOM], DONE, [CUT], separate)
    run = AgentRun("http://127.0.0.1:1", "m", "", tmp_path, cwd=tmp_path)  # a local server
    loop = AgentLoop(run, Recorder(), stream=script)
    loop.context_length = 100_000
    await loop.prompt("x" * 9000)  # resent once, so the limit is reached
    assert len(script.requests) == 2
    if separate == [OOM]:
        with pytest.raises(ModelLostError):
            await loop.compact()
    else:
        assert await loop.compact()
        assert "the gist" in json.dumps(loop.history)
    cached, short = script.requests[2:]
    assert cached[-1]["content"] == SUMMARY_PROMPT
    assert "Summarise this conversation" in short[-1]["content"]


async def test_compacting_after_the_model_died_twice_uses_the_short_form(tmp_path: Path) -> None:
    script = Script(DONE, [OOM], [OOM], [text("the gist")])
    run = AgentRun("http://127.0.0.1:1", "m", "", tmp_path, cwd=tmp_path)  # a local server
    loop = AgentLoop(run, Recorder(), stream=script)
    loop.context_length = 100_000
    await loop.prompt("x" * 9000)
    with pytest.raises(ModelLostError):
        await loop.prompt("more")
    assert await loop.compact()
    assert "Summarise this conversation" in script.requests[3][-1]["content"]


async def test_a_summary_is_resent(tmp_path: Path) -> None:
    script = Script([text("half a summary"), OOM], [text("the gist")])
    loop = agent(tmp_path, script)
    loop.history += [
        {"role": "user" if n % 2 == 0 else "assistant", "content": f"{n} " + "x" * 4000}
        for n in range(8)
    ]
    assert await loop._compact(forced=True)
    assert script.requests[0] == script.requests[1]
    assert "the gist" in json.dumps(loop.history)
    assert "half a summary" not in json.dumps(loop.history)


@pytest.mark.parametrize(
    ("partial", "kind", "told"),
    [
        ([text("half")], "agent_message_chunk", f"\n\n[{OOM_NOTICE} The reply starts over.]\n\n"),
        ([], "agent_thought_chunk", OOM_NOTICE),
    ],
)
async def test_acp_says_that_the_text_it_sent_is_void(
    tmp_path: Path, partial: Reply, kind: str, told: str
) -> None:
    conn = MagicMock(send_notification=AsyncMock())
    run = AgentRun("http://test", "m", "", tmp_path, cwd=tmp_path)
    chat = Conversation(conn, run, tmp_path, {"m": None}, Config(sessions_dir=tmp_path))
    chat.agent.stream = Script([*partial, OOM], [text("Done")])
    chat.agent.context_size = AsyncMock(return_value=None)
    await chat.agent.prompt("hi")
    updates = [c.args[1]["update"] for c in conn.send_notification.await_args_list]
    sent = [(u["sessionUpdate"], u["content"]["text"]) for u in updates if "content" in u]
    before = [("agent_message_chunk", "half")] if partial else []
    assert sent == [*before, (kind, told), ("agent_message_chunk", "Done")]


# ── The limit ──────────────────────────────────────────────────────────────────


def failing(*outcomes: Exception | str) -> Callable[[], Awaitable[str]]:
    pending = list(outcomes)

    async def request() -> str:
        outcome = pending.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return request


async def test_a_resend_is_allowed_again_after_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(resend_module.time, "monotonic", lambda: now[0])
    notify = AsyncMock()
    resend = Resend(notify)
    assert await resend.run(failing(OOM, "ok")) == "ok"
    now[0] += resend_module.DEATH_WINDOW_SECONDS - 1
    with pytest.raises(ModelLostError):
        await resend.run(failing(OOM, "ok"))
    now[0] += resend_module.DEATH_WINDOW_SECONDS
    assert await resend.run(failing(OOM, "ok")) == "ok"
    assert notify.await_count == 2


async def test_a_death_during_the_resend_extends_the_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [1000.0]
    monkeypatch.setattr(resend_module.time, "monotonic", lambda: now[0])

    async def dies_after_a_long_load() -> str:
        now[0] += resend_module.DEATH_WINDOW_SECONDS * 0.6
        raise OOM

    resend = Resend(AsyncMock())
    with pytest.raises(ModelLostError):
        await resend.run(dies_after_a_long_load)
    now[0] += resend_module.DEATH_WINDOW_SECONDS * 0.6  # the first death is too old to count
    with pytest.raises(ModelLostError):
        await resend.run(failing(OOM, "ok"))


async def test_requests_lost_in_the_same_death_count_once() -> None:
    notify = AsyncMock()
    resend = Resend(notify)
    died = asyncio.Event()

    def sharing(name: str) -> Callable[[], Awaitable[str]]:
        tries = 0

        async def request() -> str:
            nonlocal tries
            tries += 1
            if tries == 1:
                await died.wait()
                raise OOM
            return name

        return request

    both = asyncio.gather(resend.run(sharing("a")), resend.run(sharing("b")))
    await asyncio.sleep(0)
    died.set()
    assert await both == ["a", "b"]
    notify.assert_awaited_once_with(OOM_NOTICE, False)
    with pytest.raises(ModelLostError):
        await resend.run(failing(OOM, "ok"))


# ── What the client makes of each failure ──────────────────────────────────────


# A tool call without a finish reason or [DONE]: its arguments may be incomplete.
CUT_OFF_CALL = (
    'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c0", '
    '"function": {"name": "list_files", "arguments": "{}"}}]}}]}\n\n'
)


def _event(error: dict[str, Any]) -> str:
    chunk = {"choices": [{"delta": {"content": "half"}}]}
    return f"data: {json.dumps(chunk)}\n\ndata: {json.dumps({'error': error})}\n\n"


@pytest.mark.parametrize(
    ("response", "lost"),
    [
        (httpx.Response(200, text=_event({"message": "why", MODEL_LOST_FIELD: True})), True),
        (httpx.Response(200, text=_event({"message": "why"})), False),
        (httpx.Response(200, text=CUT_OFF_CALL), True),
        (httpx.Response(502, json={"detail": "why"}, headers={MODEL_LOST_HEADER: "true"}), True),
        (httpx.Response(502, json={"detail": "why"}), False),
        (httpx.Response(503, json={"detail": "why"}), False),
        (httpx.Response(404, json={"detail": "why"}), False),
    ],
)
async def test_only_a_marked_error_means_the_model_is_gone(
    response: httpx.Response, lost: bool
) -> None:
    def factory(**kwargs: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response), **kwargs)

    with pytest.raises(RuntimeError, match="why|cut off during a tool call") as caught:
        async for _ in stream_chat_events(
            base_url="http://test", model="m", messages=[], client_factory=factory
        ):
            pass
    assert isinstance(caught.value, ModelLostError) is lost


# ── The TUI, which has its own streaming and summaries ─────────────────────────


@asynccontextmanager
async def open_chat(tmp_path: Path, script: Script, **options: Any) -> AsyncGenerator[GoChat]:
    chat = GoChat("http://localhost:8080", "m", tmp_path, None, **options)
    chat._stream_chat = script  # type: ignore[method-assign, assignment]
    await chat.start()
    await idle(chat)
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


async def test_tui_replaces_the_partial_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    execute = MagicMock()
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    script = Script([*PARTIAL, OOM], DONE)
    async with open_chat(tmp_path, script) as chat:
        frame = await submit(chat, "hi")
        execute.assert_not_called()
        assert script.requests[0] == script.requests[1] and len(script.requests) == 2
        assert [m.source_text for m in messages(chat, "assistant")] == ["Done"]
        assert not tools(chat) and "half" not in json.dumps(frame)
        assert notes(chat) == [OOM_NOTICE]
        assert not messages(chat, "error")
        assert [m["content"] for m in chat._history if m["role"] != "system"] == ["hi", "Done"]
        assert frame["Pane"]["context_used"] == 55
        generation = chat._session.generation
        assert (generation.requests, generation.display) == (2, "≥ 5 tok")


async def test_tui_reports_the_second_death(tmp_path: Path) -> None:
    script = Script([text("one"), OOM], [text("two"), OOM], [OOM])
    async with open_chat(tmp_path, script) as chat:
        await submit(chat, "hi")
        assert len(script.requests) == 2
        assert [m.source_text for m in messages(chat, "error")] == [str(OOM)]
        assert "one" not in json.dumps(chat._history)
        await submit(chat, "again")
        assert len(script.requests) == 3
        assert notes(chat) == [OOM_NOTICE]


async def test_tui_subagents_share_the_limit_of_the_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = Script(
        [call("explore_codebase", '{"question": "where?"}')],
        [text("half"), OOM],
        [text("found it")],
        [OOM],
    )
    monkeypatch.setattr("drove.tui.app.stream_chat_events", script)  # what a subagent uses
    async with open_chat(tmp_path, script) as chat:
        await submit(chat, "hi")
        assert notes(chat) == [OOM_NOTICE]
        assert [m["content"] for m in chat._history if m["role"] == "tool"] == ["found it"]
        assert not script.replies  # the second death was not followed by a resend
        assert [m.source_text for m in messages(chat, "error")] == [str(OOM)]


async def test_tui_stop_during_the_wait_prevents_the_resend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(resend_module, "RESEND_DELAY_SECONDS", 30.0)
    script = Script([*PARTIAL, OOM], DONE)
    async with open_chat(tmp_path, script) as chat:
        await chat.handle({"Kind": "submit", "Value": "hi"})
        await until(lambda: notes(chat))
        assert "Cold start: loading the model" in json.dumps(chat.frame(), ensure_ascii=False)
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert len(script.requests) == 1
        assert "half" not in json.dumps(chat._history)
        assert not messages(chat, "error")


async def test_tui_resends_a_summary_but_not_a_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = new_session("m", None, endpoint="http://localhost:8080")
    for n in range(8):
        role = "user" if n % 2 == 0 else "assistant"
        session.messages.append({"role": role, "content": f"{n} " + "x" * 4000})
    summary = Script([text("half"), OOM], [text("the gist")])
    async with open_chat(tmp_path, Script(), resume_session=session) as chat:
        monkeypatch.setattr(chat, "_stream_summary", summary)
        await submit(chat, "/compact")
        assert len(summary.requests) == 2
        assert "the gist" in json.dumps(chat._history)
        assert OOM_NOTICE in notes(chat)

        chat._resends.clear()
        summary.replies = [[OOM], [text("A title")]]
        with pytest.raises(ModelLostError):
            await chat._collect_title()
        assert len(summary.requests) == 3
