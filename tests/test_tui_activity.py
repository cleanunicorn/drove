"""The activity row reports real progress: phase, elapsed time, and whether data arrives."""

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Label

from drove.tui import ChatApp
from drove.tui.app import PULSE_FRAMES, PULSE_IDLE, QUIET_AFTER_SECONDS


async def until(pilot, condition) -> None:
    for _ in range(200):
        if condition():
            return
        await pilot.pause(0.01)
    raise AssertionError("condition not met")


def text(app: ChatApp, selector: str) -> str:
    return app.query_one(selector, Label).render().plain


def app_with_stream(tmp_path: Path) -> tuple[ChatApp, list[asyncio.Event], asyncio.Event]:
    """A reply that sends one event per step: thinking, then two content chunks."""
    app = ChatApp("http://localhost:8080", "m", tmp_path, None)
    steps = [asyncio.Event() for _ in range(3)]
    hold = asyncio.Event()

    async def stream(messages):
        await steps[0].wait()
        yield {"kind": "thinking", "chunk": "Considering."}
        await steps[1].wait()
        yield {"kind": "content", "chunk": "One. "}
        await steps[2].wait()
        yield {"kind": "content", "chunk": "Two."}
        await hold.wait()

    app._stream_chat = stream  # type: ignore[method-assign]
    return app, steps, hold


async def finish(app: ChatApp, pilot, hold: asyncio.Event, steps=()) -> None:
    for step in steps:
        step.set()
    hold.set()
    await until(pilot, lambda: not app.is_generating)


async def test_phases_follow_the_stream_and_the_pulse_moves_only_on_data(tmp_path):
    app, steps, hold = app_with_stream(tmp_path)
    async with app.run_test() as pilot:
        app._start_turn("Hello")
        await until(pilot, lambda: app.is_generating)
        await pilot.pause()
        assert text(app, "#activity-label") == "Waiting for the first token…"
        assert text(app, "#activity-pulse") == PULSE_IDLE
        assert text(app, "#activity-elapsed") == "0s"

        steps[0].set()
        await until(pilot, lambda: text(app, "#activity-label") == "Thinking…")
        first = text(app, "#activity-pulse")
        assert first in PULSE_FRAMES
        # No new data: the clock ticks the seconds, but the pulse stays put.
        await pilot.pause(1.2)
        assert text(app, "#activity-pulse") == first

        steps[1].set()
        await until(pilot, lambda: text(app, "#activity-label") == "Replying…")
        second = text(app, "#activity-pulse")
        steps[2].set()
        await until(pilot, lambda: app._turn is not None and app._turn.pulse == 3)
        assert text(app, "#activity-pulse") != second
        await finish(app, pilot, hold, steps)
        assert not app.query_one("#activity-pulse").display
        assert not app.query_one("#activity-elapsed").display


async def test_elapsed_time_counts_and_a_stalled_stream_says_so(tmp_path):
    app, steps, hold = app_with_stream(tmp_path)
    async with app.run_test() as pilot:
        app._start_turn("Hello")
        steps[0].set()
        await until(pilot, lambda: text(app, "#activity-label") == "Thinking…")
        turn = app._turn
        assert turn is not None and turn.last_event_at is not None
        turn.created_at -= 42
        turn.last_event_at -= QUIET_AFTER_SECONDS + 1
        app._update_activity_meta()  # what the next 1 s tick does, without racing it
        assert text(app, "#activity-elapsed") == f"42s · no data {QUIET_AFTER_SECONDS + 1}s"
        steps[1].set()
        await until(pilot, lambda: text(app, "#activity-label") == "Replying…")
        assert "no data" not in text(app, "#activity-elapsed")
        await finish(app, pilot, hold, steps)


@pytest.mark.parametrize(
    ("loaded", "label"), [(False, "Cold start"), (True, "Waiting"), (None, "Waiting")]
)
async def test_cold_start_is_reported_only_when_the_catalog_says_so(
    tmp_path, monkeypatch, loaded, label
):
    async def fetch(base_url, api_key, model):
        assert model == "m"
        return loaded

    monkeypatch.setattr("drove.tui.fetch_model_loaded", fetch)
    app, steps, hold = app_with_stream(tmp_path)
    async with app.run_test() as pilot:
        app._start_turn("Hello")
        await until(pilot, lambda: text(app, "#activity-label").startswith(label))
        steps[0].set()
        # The first token ends the cold start, whatever the earlier answer was.
        await until(pilot, lambda: text(app, "#activity-label") == "Thinking…")
        await finish(app, pilot, hold, steps)


async def test_a_late_catalog_answer_does_not_rewrite_a_later_phase(tmp_path, monkeypatch):
    answer = asyncio.Event()

    async def fetch(base_url, api_key, model):
        await answer.wait()
        return False

    monkeypatch.setattr("drove.tui.fetch_model_loaded", fetch)
    app, steps, hold = app_with_stream(tmp_path)
    async with app.run_test() as pilot:
        app._start_turn("Hello")
        steps[0].set()
        await until(pilot, lambda: text(app, "#activity-label") == "Thinking…")
        answer.set()
        await pilot.pause(0.1)
        assert app._turn is not None and not app._turn.cold
        assert text(app, "#activity-label") == "Thinking…"
        await finish(app, pilot, hold, steps)


async def test_reduced_motion_keeps_the_pulse_still(tmp_path):
    app, steps, hold = app_with_stream(tmp_path)
    async with app.run_test() as pilot:
        app.animation_level = "none"
        app._start_turn("Hello")
        for step in steps:
            step.set()
        await until(pilot, lambda: app._turn is not None and app._turn.pulse == 3)
        await pilot.pause()
        assert text(app, "#activity-pulse") == PULSE_FRAMES[0]
        await finish(app, pilot, hold, steps)


async def test_the_elapsed_timer_runs_only_while_a_phase_is_shown(tmp_path):
    app, steps, hold = app_with_stream(tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        timer = app._activity_timer
        assert timer is not None
        state: list[str] = []
        pause, resume = timer.pause, timer.resume

        def paused() -> None:
            state.append("paused")
            pause()

        def resumed() -> None:
            state.append("running")
            resume()

        timer.pause, timer.resume = paused, resumed  # type: ignore[method-assign]
        app._update_status()
        assert state[-1] == "paused"  # idle: nothing to count
        app._start_turn("Hello")
        await until(pilot, lambda: app.is_generating)
        await pilot.pause()
        assert state[-1] == "running"
        await finish(app, pilot, hold, steps)
        await pilot.pause()
        assert state[-1] == "paused"


async def test_a_model_that_just_answered_is_not_probed_again(tmp_path, monkeypatch):
    probes: list[str] = []

    async def loaded(base_url, api_key, model):
        probes.append(model)
        return True

    monkeypatch.setattr("drove.tui.fetch_model_loaded", loaded)
    app = ChatApp("http://localhost:8080", "m", tmp_path, None)

    async def stream(messages):
        yield {"kind": "content", "chunk": "ok"}

    app._stream_chat = stream  # type: ignore[method-assign]
    async with app.run_test() as pilot:
        for _ in range(2):
            app._start_turn("Hello")
            await until(pilot, lambda: app.is_generating)
            await until(pilot, lambda: not app.is_generating)
        assert probes == ["m"]
        # After a quiet spell the model may have been unloaded: ask again.
        app._model_warm_at["m"] -= 61
        app._start_turn("Hello")
        await until(pilot, lambda: app.is_generating)
        await until(pilot, lambda: not app.is_generating)
        await pilot.pause()
        assert probes == ["m", "m"]
