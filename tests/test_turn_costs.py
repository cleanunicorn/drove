"""What each request, question and turn cost, as saved with the conversation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from unittest.mock import ANY

import httpx
import pytest

from drove.agent_loop import AgentLoop, AgentRun
from drove.compaction import outgoing_messages
from drove.resend import ModelLostError
from drove.sessions import Session, load_session, session_tool_stats
from drove.tool_policy import Grant, origin_decision
from drove.tools import execute_tool
from drove.tui import GoChat
from drove.tui.stream import ContextOverflowError, error_kind, stream_chat_events
from tests.chat_helpers import answer, idle, shutdown_chat, submit, until

TIMINGS = {
    "prompt_n": 400,
    "cache_n": 3600,
    "prompt_ms": 900,
    "predicted_n": 20,
    "predicted_ms": 500,
    "wait_ms": 1200,
}
USAGE = {"kind": "usage", "usage": {"prompt_tokens": 4000, "completion_tokens": 20}}
MEASURED = [USAGE, {"kind": "timings", "timings": {**TIMINGS, "predicted_per_second": 40.0}}]
SAVED = {"prompt_tokens": 4000, "completion_tokens": 20, **TIMINGS, "request_ms": ANY}


def _call(name: str, **arguments: Any) -> dict[str, Any]:
    return {
        "kind": "tool_call",
        "index": 0,
        "id": "c1",
        "name": name,
        "arguments": json.dumps(arguments),
    }


def _text(chunk: str) -> dict[str, Any]:
    return {"kind": "content", "chunk": chunk}


class Stream:
    """One scripted reply per request. An exception in a script is raised there."""

    def __init__(self, *scripts: list[Any]) -> None:
        self.scripts = list(scripts)

    async def __call__(self, *_: Any, **__: Any) -> AsyncGenerator[dict[str, Any]]:
        for event in self.scripts.pop(0):
            if isinstance(event, BaseException):
                raise event
            yield event


def _loop(tmp_path: Path, stream: Stream, **kwargs: Any) -> AgentLoop:
    class Quiet:
        async def event(self, kind: str, **data: Any) -> None: ...
        def progress(self, message: str) -> None: ...
        def note(self, message: str) -> None: ...

    options = {k: kwargs.pop(k) for k in ("skip_permissions", "auto_compact") if k in kwargs}
    run = AgentRun("http://127.0.0.1:1", "m", "", tmp_path / "sessions", cwd=tmp_path, **options)
    return AgentLoop(run, Quiet(), stream=stream, **kwargs)


def _saved(loop: AgentLoop) -> Session:
    loop.save()
    [path] = loop.run.sessions_dir.rglob("*.json")
    return load_session(path)


# ── Reading llama-server's timings ──────────────────────────────────────────────


async def _events(timings: dict[str, Any], delay: float = 0) -> list[dict[str, Any]]:
    chunks = [
        {"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]},
        {"choices": [], "timings": timings},
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(delay)
        return httpx.Response(200, text=body)

    transport = httpx.MockTransport(handler)
    return [
        event["timings"]
        async for event in stream_chat_events(
            base_url="http://localhost:1",
            model="m",
            messages=[],
            client_factory=lambda **kwargs: httpx.AsyncClient(transport=transport, **kwargs),
        )
        if event["kind"] == "timings"
    ]


async def test_stream_reads_counts_and_times_and_separates_the_wait():
    raw = {
        "cache_n": 236,
        "prompt_n": 1,
        "prompt_ms": 10.4,
        "predicted_n": 35,
        "predicted_ms": 661.06,
        "prompt_per_second": 32.7,
    }
    [timings] = await _events(raw, delay=0.08)
    assert timings.pop("wait_ms") >= 60  # loading and queueing, without the 10 ms prompt
    assert timings == {**raw, "prompt_ms": 10, "predicted_ms": 661}
    # A clock that disagrees with the server's never makes the wait negative.
    # The MLX worker does not say how much of the prompt it had cached.
    [timings] = await _events({"prompt_n": 900, "predicted_n": 5, "predicted_per_second": 9.0})
    assert timings == {"predicted_n": 5, "predicted_per_second": 9.0}

    [timings] = await _events({"prompt_ms": 60_000})
    assert timings == {"prompt_ms": 60_000, "wait_ms": 0}


async def test_stream_drops_malformed_timings():
    bad = {
        "prompt_n": -1,
        "cache_n": 2.5,
        "predicted_n": True,
        "prompt_ms": "1",
        "predicted_ms": -3,
    }
    assert await _events(bad) == []


# ── Every front end saves them, for final answers too ───────────────────────────


async def test_shared_loop_saves_the_cost_of_tool_calls_and_answers(tmp_path):
    stream = Stream([_call("list_files", path="."), *MEASURED], [_text("done"), *MEASURED])
    loop = _loop(tmp_path, stream)
    await loop.prompt("go")
    replies = [m["progress"] for m in _saved(loop).messages if m["role"] == "assistant"]
    assert len(replies) == 2
    for progress in replies:
        assert {key: progress.get(key) for key in SAVED} == SAVED


async def test_an_endpoint_without_timings_saves_only_what_it_reports(tmp_path):
    loop = _loop(tmp_path, Stream([_text("hi"), USAGE]))
    await loop.prompt("go")
    assert _saved(loop).messages[-1]["progress"] == {
        "prompt_tokens": 4000,
        "completion_tokens": 20,
        "request_ms": ANY,
    }


async def test_costs_and_outcomes_never_reach_the_model(tmp_path):
    loop = _loop(tmp_path, Stream([_text("hi"), *MEASURED]))
    await loop.prompt("go")
    assert outgoing_messages(_saved(loop).messages) == [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "hi"},
    ]


async def test_tui_saves_the_cost_of_an_answer(tmp_path, monkeypatch):
    chat = GoChat("http://localhost:1", "m", tmp_path, None)
    monkeypatch.setattr(chat, "_stream_chat", Stream([_text("hi"), *MEASURED]))
    await submit(chat, "go")
    [path] = tmp_path.rglob("*.json")
    user, reply = load_session(path).messages
    assert reply["progress"] == SAVED
    assert user["progress"] == {"outcome": "answered", "turn_ms": ANY}
    await shutdown_chat(chat)


# ── Tool clocks and approvals ───────────────────────────────────────────────────


async def test_approval_wait_is_kept_apart_from_the_run(tmp_path):
    async def approve(call: Any, decision: Any) -> str:
        await asyncio.sleep(0.08)
        return "once"

    stream = Stream([_call("shell_execute", command="echo hi")], [_text("done")])
    loop = _loop(tmp_path, stream, approve=approve, execute=lambda *a, **k: "ran")
    await loop.prompt("go")
    saved = _saved(loop)
    [run] = saved.messages[1]["tool_runs"]
    assert run == {
        "start": ANY,
        "end": ANY,
        "duration_ms": ANY,
        "state": "done",
        "approval_ms": ANY,
    }
    assert run["approval_ms"] >= 70 > run["duration_ms"]
    assert session_tool_stats(saved).timed == 1


async def test_question_about_a_redirect_does_not_count_as_tool_time(tmp_path):
    async def approve(call: Any, decision: Any) -> str:
        await asyncio.sleep(0.15 if "elsewhere" in str(decision.grant) else 0)
        return "once"

    def fetch(name: str, arguments: str, *, context: Any) -> str:
        assert context.approve_origin("https://elsewhere.test:443", False)
        return "page"

    assert "elsewhere" in str(origin_decision("https://elsewhere.test:443", False).grant)
    stream = Stream([_call("fetch_url", url="https://example.test/")], [_text("done")])
    loop = _loop(tmp_path, stream, approve=approve, execute=fetch)
    await loop.prompt("go")
    [run] = _saved(loop).messages[1]["tool_runs"]
    assert run["approval_ms"] >= 140 > run["duration_ms"]


@pytest.mark.parametrize("cancel", [False, True])
async def test_a_question_that_is_denied_or_cancelled_keeps_its_wait(tmp_path, cancel):
    async def approve(call: Any, decision: Any) -> str:
        await asyncio.sleep(0.05)
        if cancel:
            raise asyncio.CancelledError
        return "deny"

    stream = Stream([_call("shell_execute", command="echo hi")], [_text("ok")])
    loop = _loop(tmp_path, stream, approve=approve)
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await loop.prompt("go")
    else:
        await loop.prompt("go")
    saved = _saved(loop)
    [run] = saved.messages[1]["tool_runs"]
    assert run == {"state": "stopped" if cancel else "denied", "approval_ms": ANY}
    assert run["approval_ms"] >= 40
    assert session_tool_stats(saved).calls == 0  # nothing ran
    assert saved.messages[0]["progress"]["outcome"] == ("stopped" if cancel else "answered")


@pytest.mark.parametrize("asks", [False, True])
@pytest.mark.parametrize("stops", [False, True])
async def test_a_call_that_never_returned_still_saves_its_run(tmp_path, asks, stops):
    class Server:
        definitions: list[dict[str, Any]] = []

        def server(self, name: str) -> str:
            return "docs"

        async def call(self, name: str, arguments: str) -> str:
            await asyncio.sleep(0.05)
            raise asyncio.CancelledError if stops else OSError("gone")

    async def approve(call: Any, decision: Any) -> str:
        return "once"

    allowed: dict[str, Any] = {"approve": approve} if asks else {"skip_permissions": True}
    loop = _loop(tmp_path, Stream([_call("mcp__docs__find")]), external=Server(), **allowed)
    with pytest.raises(asyncio.CancelledError if stops else OSError):
        await loop.prompt("go")
    saved = _saved(loop)
    [run] = saved.messages[1]["tool_runs"]
    assert run["state"] == ("interrupted" if stops else "failed") and run["duration_ms"] >= 40
    assert ("approval_ms" in run) == asks
    assert session_tool_stats(saved).timed == 1


async def test_stopped_parallel_calls_keep_their_own_places(tmp_path):
    (tmp_path / "a.txt").write_text("a\n")
    explored = asyncio.Event()

    async def stream(**kwargs: Any) -> AsyncGenerator[dict[str, Any]]:
        if kwargs["messages"][-1]["content"] == "go":
            yield {**_call("explore_codebase", question="where?"), "id": "slow"}
            yield {**_call("read_file", path="a.txt"), "index": 1}
        else:
            explored.set()
            await asyncio.Event().wait()

    loop = _loop(tmp_path, stream, skip_permissions=True, execute=execute_tool)
    turn = asyncio.create_task(loop.prompt("go"))
    await asyncio.wait_for(explored.wait(), 3)
    await asyncio.sleep(0.05)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    runs = _saved(loop).messages[1]["tool_runs"]
    assert [(run["state"], run["batch"]) for run in runs] == [("interrupted", 1), ("done", 1)]
    assert runs[0]["duration_ms"] >= 40


async def test_a_call_blocked_before_it_ran_took_no_time(tmp_path):
    stream = Stream([_call("write_file", path="a.txt", content="x")], [_text("ok")])
    loop = _loop(tmp_path, stream, skip_permissions=True)
    loop.plan_mode = True
    await loop.prompt("go")
    [run] = _saved(loop).messages[1]["tool_runs"]
    assert run == {"start": ANY, "end": ANY, "duration_ms": 0, "state": "failed"}


async def test_background_launch_is_not_timed_as_the_command(tmp_path):
    launch = _call("shell_execute", command="exit 0", background=True)
    loop = _loop(tmp_path, Stream([launch], [_text("ok")]), skip_permissions=True)
    await loop.prompt("go")
    [run] = _saved(loop).messages[1]["tool_runs"]
    assert run == {"start": ANY, "launch_ms": ANY, "state": "done"}


async def test_the_wait_before_a_hand_over_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr("drove.tools._HAND_OVER_SECONDS", 0.2)
    command = _call("shell_execute", command="sleep 0.6", timeout=5)
    loop = _loop(tmp_path, Stream([command], [_text("ok")], [_text("ok")]), skip_permissions=True)
    await loop.prompt("go")
    saved = _saved(loop)
    [run] = saved.messages[1]["tool_runs"]
    assert "STILL RUNNING" in saved.messages[2]["content"]
    assert "duration_ms" not in run and run["launch_ms"] >= 200


@pytest.mark.parametrize("choice", ["allow-once", "deny-once"])
async def test_tui_saves_the_approval_wait(tmp_path, monkeypatch, choice):
    chat = GoChat("http://localhost:1", "m", tmp_path, None)
    stream = Stream([_call("shell_execute", command="echo hi")], [_text("ok")])
    monkeypatch.setattr(chat, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *a, **k: "ran")
    chat._start_turn("go")
    await until(lambda: chat.frame()["Dialog"])
    await asyncio.sleep(0.08)
    await answer(chat, chat.frame()["Dialog"], choice)
    [path] = tmp_path.rglob("*.json")
    saved = load_session(path)
    [run] = saved.messages[1]["tool_runs"]
    assert run["approval_ms"] >= 70
    if choice == "allow-once":
        assert run["state"] == "done" and run["duration_ms"] < 70
    else:
        assert run == {"state": "denied", "approval_ms": ANY}
        assert session_tool_stats(saved).calls == 0
    await shutdown_chat(chat)


async def test_tui_question_during_a_run_does_not_count_as_tool_time(tmp_path, monkeypatch):
    chat = GoChat("http://localhost:1", "m", tmp_path, None)
    chat._session_allowed_tools.add(Grant("fetch_url", origin="https://example.test:443").token())
    stream = Stream([_call("fetch_url", url="https://example.test/")], [_text("ok")])
    monkeypatch.setattr(chat, "_stream_chat", stream)

    def fetch(name: str, arguments: str, *, context: Any, **_: Any) -> str:
        assert context.approve_origin("https://elsewhere.test:443", False)
        return "page"

    monkeypatch.setattr("drove.tui.execute_tool", fetch)
    chat._start_turn("go")
    await until(lambda: chat.frame()["Dialog"])
    await asyncio.sleep(0.35)
    await answer(chat, chat.frame()["Dialog"], "allow-once")
    [path] = tmp_path.rglob("*.json")
    [run] = load_session(path).messages[1]["tool_runs"]
    # The worker thread polls for the answer every 0.2 s, which is the tool's own time.
    assert run["approval_ms"] >= 340 > run["duration_ms"]
    await shutdown_chat(chat)


# ── How turns end ───────────────────────────────────────────────────────────────

DIED = RuntimeError("Model 'm' stopped before it finished replying: it ran out of memory. Retry.")


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ([_text("done")], {"outcome": "answered"}),
        ([{"kind": "thinking", "chunk": "hmm"}], {"outcome": "empty"}),
        ([_text("par"), DIED], {"outcome": "error", "error": "backend_died"}),
        ([ContextOverflowError("too long")], {"outcome": "error", "error": "overflow"}),
        ([httpx.ConnectError("refused")], {"outcome": "error", "error": "connection"}),
        (
            [_text("par"), {"kind": "stop_reason", "reason": "max_tokens"}],
            {"outcome": "error", "error": "max_tokens"},
        ),
    ],
)
@pytest.mark.parametrize("client", ["loop", "tui"])
async def test_each_turn_saves_how_it_ended(tmp_path, monkeypatch, client, script, expected):
    if client == "tui":
        chat = GoChat("http://localhost:1", "m", tmp_path / "sessions", None)
        monkeypatch.setattr(chat, "_stream_chat", Stream(script))
        await submit(chat, "go")
        [path] = tmp_path.rglob("*.json")
        messages = load_session(path).messages
        await shutdown_chat(chat)
    else:
        loop = _loop(tmp_path, Stream(script))
        try:
            await loop.prompt("go")
        except Exception:
            assert expected["outcome"] == "error"
        messages = _saved(loop).messages
    assert messages[0]["progress"] == {**expected, "turn_ms": ANY}


async def test_a_stopped_tui_turn_says_so(tmp_path, monkeypatch):
    streaming = asyncio.Event()

    async def stream(messages: Any) -> AsyncGenerator[dict[str, Any]]:
        yield _text("par")
        streaming.set()
        await asyncio.Event().wait()

    chat = GoChat("http://localhost:1", "m", tmp_path, None)
    monkeypatch.setattr(chat, "_stream_chat", stream)
    chat._start_turn("go")
    await asyncio.wait_for(streaming.wait(), 3)
    await chat.handle({"Kind": "stop"})
    await idle(chat)
    [path] = tmp_path.rglob("*.json")
    assert load_session(path).messages[0]["progress"]["outcome"] == "stopped"
    await shutdown_chat(chat)


async def test_a_turn_paused_by_the_loop_guard_says_so(tmp_path):
    (tmp_path / "a.txt").write_text("same\n")
    read = [_call("read_file", path="a.txt")]
    loop = _loop(tmp_path, Stream(*[read] * 60), execute=execute_tool)
    await loop.prompt("go")
    assert loop.paused
    assert _saved(loop).messages[0]["progress"]["outcome"] == "paused"


async def test_outcome_stays_on_the_original_when_a_summary_replaces_it(tmp_path):
    usage = {"kind": "usage", "usage": {"prompt_tokens": 900, "completion_tokens": 10}}
    stream = Stream(
        [_call("list_files", path="."), usage],
        [_call("list_files", path="."), usage],
        [_text("the gist")],
        [_text("done")],
    )
    loop = _loop(tmp_path, stream, auto_compact=True, execute=lambda *a, **k: "r" * 4000)
    loop.context_length = 1000
    await loop.prompt("go")
    saved = _saved(loop)
    assert [record["kind"] for record in saved.compactions] == ["summary"]
    assert saved.compactions[0]["messages"][0]["progress"]["outcome"] == "answered"
    [copy] = [m for m in saved.messages if m["role"] == "user"]
    assert copy["restated"] and "progress" not in copy


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (RuntimeError("Request failed (HTTP 503): starting failed. Check it."), "http_503"),
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.RemoteProtocolError("gone"), "connection"),
        (RuntimeError("The reply was cut off during a tool call, so ..."), "connection"),
        (RuntimeError("private detail"), "other"),
        (ModelLostError("the model is gone"), "backend_died"),
        (ModelLostError("The reply was cut off during a tool call"), "connection"),
    ],
)
def test_error_kinds_are_fixed_labels(error, kind):
    assert error_kind(error) == kind


def test_backend_death_is_recognised_from_the_message_both_proxies_send():
    from drove.startup_errors import OUT_OF_MEMORY, lost_backend_message

    for diagnosis in (None, OUT_OF_MEMORY):
        assert error_kind(RuntimeError(lost_backend_message("m", diagnosis))) == "backend_died"
    go = Path(__file__).parents[1] / "go/internal/proxy/proxy.go"
    assert "Lost the connection to the model before it finished replying." in go.read_text()
