"""Reported usage and timings saved with each reply."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from unittest.mock import ANY

import httpx

from drove.agent_loop import AgentLoop, AgentRun
from drove.compaction import outgoing_messages
from drove.sessions import Session, load_session
from drove.tui import GoChat
from drove.tui.stream import stream_chat_events
from tests.chat_helpers import shutdown_chat, submit

TIMINGS = {
    "prompt_n": 400,
    "cache_n": 3600,
    "prompt_ms": 900,
    "predicted_n": 20,
    "predicted_ms": 500,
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


def _loop(tmp_path: Path, stream: Stream) -> AgentLoop:
    class Quiet:
        async def event(self, kind: str, **data: Any) -> None: ...
        def progress(self, message: str) -> None: ...
        def note(self, message: str) -> None: ...

    run = AgentRun("http://127.0.0.1:1", "m", "", tmp_path / "sessions", cwd=tmp_path)
    return AgentLoop(run, Quiet(), stream=stream)


def _saved(loop: AgentLoop) -> Session:
    loop.save()
    [path] = loop.run.sessions_dir.rglob("*.json")
    return load_session(path)


# ── Reading llama-server's timings ──────────────────────────────────────────────


async def _events(timings: dict[str, Any]) -> list[dict[str, Any]]:
    chunks = [
        {"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]},
        {"choices": [], "timings": timings},
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"

    async def handler(request: httpx.Request) -> httpx.Response:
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


async def test_stream_reads_counts_and_times():
    raw = {
        "cache_n": 236,
        "prompt_n": 1,
        "prompt_ms": 10.4,
        "predicted_n": 35,
        "predicted_ms": 661.06,
        "prompt_per_second": 32.7,
    }
    [timings] = await _events(raw)

    assert timings == {**raw, "prompt_ms": 10, "predicted_ms": 661}

    # The MLX worker does not say how much of the prompt it had cached.
    [timings] = await _events({"prompt_n": 900, "predicted_n": 5, "predicted_per_second": 9.0})
    assert timings == {"predicted_n": 5, "predicted_per_second": 9.0}

    [timings] = await _events({"prompt_ms": 60_000})
    assert timings == {"prompt_ms": 60_000}


async def test_stream_drops_malformed_timings():
    bad = {
        "prompt_n": -1,
        "cache_n": 2.5,
        "predicted_n": True,
        "prompt_ms": "1",
        "predicted_ms": -3,
    }
    assert await _events(bad) == []
    assert await _events({"prompt_ms": 10**400, "predicted_ms": float("inf")}) == []


# ── Every front end saves them, for final answers too ───────────────────────────


async def test_shared_loop_saves_usage_for_tool_calls_and_answers(tmp_path):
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


async def test_reply_metrics_never_reach_the_model(tmp_path):
    loop = _loop(tmp_path, Stream([_text("hi"), *MEASURED]))
    await loop.prompt("go")
    assert outgoing_messages(_saved(loop).messages) == [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "hi"},
    ]


async def test_tui_saves_usage_for_an_answer(tmp_path, monkeypatch):
    chat = GoChat("http://localhost:1", "m", tmp_path, None)
    monkeypatch.setattr(chat, "_stream_chat", Stream([_text("hi"), *MEASURED]))
    await submit(chat, "go")
    [path] = tmp_path.rglob("*.json")
    _, reply = load_session(path).messages
    assert reply["progress"] == SAVED
    await shutdown_chat(chat)
