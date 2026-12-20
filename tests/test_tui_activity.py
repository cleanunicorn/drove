"""The activity row reports real progress: phase, elapsed time, and whether data arrives."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from drove.tui.app import QUIET_AFTER_SECONDS
from drove.tui.go_client import GoChat
from tests.chat_helpers import idle, shutdown_chat, submit, until


@asynccontextmanager
async def chat_with_stream(
    tmp_path: Path,
) -> AsyncIterator[tuple[GoChat, list[asyncio.Event], asyncio.Event]]:
    """A reply that sends one event per step: thinking, then two content chunks."""
    chat = GoChat("http://localhost:8080", "m", tmp_path, None)
    steps = [asyncio.Event() for _ in range(3)]
    hold = asyncio.Event()

    async def stream(messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, str]]:
        await steps[0].wait()
        yield {"kind": "thinking", "chunk": "Considering."}
        await steps[1].wait()
        yield {"kind": "content", "chunk": "One. "}
        await steps[2].wait()
        yield {"kind": "content", "chunk": "Two."}
        await hold.wait()

    chat._stream_chat = stream  # type: ignore[method-assign]
    try:
        yield chat, steps, hold
    finally:
        for step in steps:
            step.set()
        hold.set()
        await shutdown_chat(chat)


async def test_phases_and_pulse_track_stream_progress(tmp_path: Path) -> None:
    async with chat_with_stream(tmp_path) as (chat, steps, hold):
        await chat.handle({"Kind": "submit", "Value": "Hello"})
        await until(lambda: chat.is_generating)
        waiting = chat.frame()
        assert waiting["Busy"] is True
        assert waiting["Phase"] == "waiting"
        assert waiting["Activity"] == "Waiting for the first token…"
        assert waiting["Pulse"] == 0
        assert waiting["Quiet"] == 0

        steps[0].set()
        await until(lambda: chat._turn is not None and chat._turn.phase == "thinking")
        thinking = chat.frame()
        assert thinking["Phase"] == "thinking"
        assert thinking["Activity"] == "Thinking…"
        assert thinking["Pulse"] == 1

        steps[1].set()
        await until(lambda: chat._turn is not None and chat._turn.phase == "replying")
        replying = chat.frame()
        assert replying["Phase"] == "replying"
        assert replying["Activity"] == "Replying…"
        assert replying["Pulse"] == 2

        steps[2].set()
        await until(lambda: chat._turn is not None and chat._turn.pulse == 3)
        assert chat.frame()["Pulse"] == 3

        hold.set()
        await idle(chat)
        done = chat.frame()
        assert done["Busy"] is False
        assert done["Phase"] == ""
        assert done["Activity"] == ""
        assert done["Pulse"] == 0
        assert done["Elapsed"] == 0
        assert done["Quiet"] == 0


async def test_waiting_after_tool_reports_phase_and_quiet_duration(tmp_path: Path) -> None:
    async with chat_with_stream(tmp_path) as (chat, steps, hold):
        await chat.handle({"Kind": "submit", "Value": "Hello"})
        steps[0].set()
        await until(lambda: chat._turn is not None and chat._turn.phase == "thinking")
        turn = chat._turn
        assert turn is not None and turn.last_event_at is not None
        turn.phase = "waiting_after_tool"
        turn.last_event_at -= QUIET_AFTER_SECONDS + 1
        frame = chat.frame()
        assert frame["Phase"] == "waiting_after_tool"
        assert frame["Activity"] == "Waiting for model after tool…"
        assert frame["Quiet"] >= QUIET_AFTER_SECONDS + 1
        for step in steps:
            step.set()
        hold.set()
        await idle(chat)


async def test_elapsed_time_counts_and_a_stalled_stream_reports_quiet(tmp_path: Path) -> None:
    async with chat_with_stream(tmp_path) as (chat, steps, hold):
        await chat.handle({"Kind": "submit", "Value": "Hello"})
        steps[0].set()
        await until(lambda: chat._turn is not None and chat._turn.phase == "thinking")
        turn = chat._turn
        assert turn is not None and turn.last_event_at is not None
        turn.created_at -= 42
        turn.last_event_at -= QUIET_AFTER_SECONDS + 1
        stalled = chat.frame()
        assert stalled["Elapsed"] >= 42
        assert stalled["Quiet"] >= QUIET_AFTER_SECONDS + 1

        steps[1].set()
        await until(lambda: chat._turn is not None and chat._turn.phase == "replying")
        resumed = chat.frame()
        assert resumed["Activity"] == "Replying…"
        assert resumed["Quiet"] < QUIET_AFTER_SECONDS
        for step in steps:
            step.set()
        hold.set()
        await idle(chat)


@pytest.mark.parametrize(
    ("loaded", "label"), [(False, "Cold start"), (True, "Waiting"), (None, "Waiting")]
)
async def test_cold_start_is_reported_only_when_the_catalog_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loaded: bool | None, label: str
) -> None:
    probed = asyncio.Event()

    async def fetch(base_url: str, api_key: str | None, model: str) -> bool | None:
        assert model == "m"
        probed.set()
        return loaded

    monkeypatch.setattr("drove.tui.fetch_model_loaded", fetch)
    async with chat_with_stream(tmp_path) as (chat, steps, hold):
        await chat.handle({"Kind": "submit", "Value": "Hello"})
        await until(
            lambda: probed.is_set() and all(group == "generation" for group in chat.jobs.values())
        )
        frame = chat.frame()
        assert frame["Phase"] == "waiting"
        assert frame["Activity"].startswith(label)

        steps[0].set()
        # The first token ends the cold start, whatever the earlier answer was.
        await until(lambda: chat._turn is not None and chat._turn.phase == "thinking")
        assert chat.frame()["Activity"] == "Thinking…"
        for step in steps:
            step.set()
        hold.set()
        await idle(chat)


async def test_a_late_catalog_answer_does_not_rewrite_a_later_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer_ready = asyncio.Event()

    async def fetch(base_url: str, api_key: str | None, model: str) -> bool:
        await answer_ready.wait()
        return False

    monkeypatch.setattr("drove.tui.fetch_model_loaded", fetch)
    async with chat_with_stream(tmp_path) as (chat, steps, hold):
        await chat.handle({"Kind": "submit", "Value": "Hello"})
        steps[0].set()
        await until(lambda: chat._turn is not None and chat._turn.phase == "thinking")
        answer_ready.set()
        await until(lambda: all(group == "generation" for group in chat.jobs.values()))
        assert chat._turn is not None and not chat._turn.cold
        assert chat.frame()["Activity"] == "Thinking…"
        for step in steps:
            step.set()
        hold.set()
        await idle(chat)


async def test_a_model_that_just_answered_is_not_probed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probes: list[str] = []

    async def loaded(base_url: str, api_key: str | None, model: str) -> bool:
        probes.append(model)
        return True

    monkeypatch.setattr("drove.tui.fetch_model_loaded", loaded)
    chat = GoChat("http://localhost:8080", "m", tmp_path, None)

    async def stream(messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, str]]:
        yield {"kind": "content", "chunk": "ok"}

    chat._stream_chat = stream  # type: ignore[method-assign]
    try:
        for _ in range(2):
            await submit(chat, "Hello")
        assert probes == ["m"]
        # After a quiet spell the model may have been unloaded: ask again.
        chat._model_warm_at["m"] -= 61
        await submit(chat, "Hello")
        assert probes == ["m", "m"]
    finally:
        await shutdown_chat(chat)
