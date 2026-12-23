"""The side pane: F2 and /pane toggle it, wide terminals only, remembered, labelled gauge."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from drove.config import load_config
from drove.sessions import PlanItem, ToolStats
from drove.tui import GoChat, TerminalSize
from drove.tui.pane import (
    PANE_MIN_WIDTH,
    PaneState,
    gauge_bar,
    middle_truncate,
)
from drove.tui.stream import stream_chat_events
from tests.chat_helpers import answer, idle, notes, open_dialog, shutdown_chat, submit, toasts

WIDE = (140, 32)
NARROW = (100, 32)


def chat_app(tmp_path: Path, config_path: Path | None = None) -> GoChat:
    return GoChat("http://localhost:8080", "unsloth/Some-Model-GGUF:Q4_K_M", tmp_path, config_path)


@asynccontextmanager
async def running(chat: GoChat, *, size: tuple[int, int] = WIDE):
    chat.terminal = TerminalSize(*size)
    await chat.start()
    await idle(chat)
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


def test_gauge_bar_fills_to_an_eighth_of_a_cell():
    assert gauge_bar(0, 4) == "░░░░"
    assert gauge_bar(1, 4) == "████"
    assert gauge_bar(0.5, 4) == "██░░"
    assert gauge_bar(1 / 32, 4) == "▏░░░"  # one eighth of one cell
    assert gauge_bar(2.0, 4) == "████"  # over the context still draws a full bar
    assert gauge_bar(-1, 4) == "░░░░"
    assert all(len(gauge_bar(f / 100, 24)) == 24 for f in range(0, 101))


def test_middle_truncate_keeps_both_ends():
    assert middle_truncate("short", 10) == "short"
    cut = middle_truncate("Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M", 20)
    assert len(cut) == 20 and cut.startswith("Qwen3") and cut.endswith("Q4_K_M")
    assert "…" in cut


def test_metrics_fit_large_totals_and_distinguish_partial_reports():
    state = PaneState(
        model="m", generated="≥ 123,456,789 tok", speed="3.0 chunks/s received", since_fork=True
    )
    rows = state.metrics().splitlines()
    assert len(rows) == 2 and all(len(row) == 30 for row in rows)
    assert rows[0].startswith("Since fork") and rows[0].endswith("≥ 123,456,789 tok")
    assert rows[1].endswith("3.0 chunks/s received")
    state.speed = None
    assert state.metrics().endswith("—")


async def test_stats_populate_pane_state_and_toggle_on_wide_terminal(tmp_path):
    app = chat_app(tmp_path)
    async with running(app, size=(132, 30)):
        app._session.name = "Retry rate-limited uploads"
        app._session.generation.record(12533)
        app._last_gen_tps = 46.2
        app._set_context_length(32768)
        app._record_usage({"prompt_tokens": 24832, "completion_tokens": 128})
        app._last_files = 2
        app._update_status()
        frame = app.frame()
        assert frame["ShowPane"] is False
        assert frame["Pane"]["generated"] == "12,533 tok"
        assert frame["Pane"]["speed"] == "46.2 tok/s"
        assert frame["Pane"]["files"] == 2

        await app.handle({"Kind": "pane"})
        frame = app.frame()
        assert frame["ShowPane"] is True
        assert frame["Dialog"] is None
        state = app._pane_state()
        assert state.metrics().splitlines()[1].split() == [
            "12,533",
            "tok",
            "46.2",
            "tok/s",
        ]
        workspace = state.workspace()
        assert "Last turn files" in workspace and workspace.splitlines()[0].endswith("2")


async def test_pane_is_hidden_by_default_and_f2_shows_it_on_wide_terminals(tmp_path):
    app = chat_app(tmp_path)
    async with running(app, size=WIDE):
        assert app.frame()["ShowPane"] is False
        assert not app._pane_wanted
        await app.handle({"Kind": "pane"})
        frame = app.frame()
        assert frame["ShowPane"] is True
        assert app._pane_wanted
        assert frame["Dialog"] is None
        await app.handle({"Kind": "pane"})
        frame = app.frame()
        assert frame["ShowPane"] is False
        assert not app._pane_wanted


async def test_narrow_terminal_keeps_a_wanted_pane_hidden_until_it_widens(tmp_path):
    app = chat_app(tmp_path)
    async with running(app, size=NARROW):
        frame = await submit(app, "/pane on")
        assert app._pane_wanted and frame["ShowPane"] is True
        toast_text = " ".join(toasts(frame))
        assert f"appears at {PANE_MIN_WIDTH}+ columns" in toast_text
        assert "this terminal has 100" in toast_text
        # A toast, not a transcript note, so it never lands inside a reply.
        assert not any("Side pane" in n for n in notes(app))

        # F2 on a narrow terminal opens Session stats without changing the pane preference.
        await app.handle({"Kind": "pane"})
        dialog = app.frame()["Dialog"]
        assert dialog is not None
        assert dialog["Kind"] == "details" and dialog["Title"] == "Session stats"
        assert app._pane_wanted
        await answer(app, dialog, "")

        # Widening switches F2 back to toggling the live side pane.
        await app.handle({"Kind": "resize", "Value": f"{WIDE[0]}x{WIDE[1]}"})
        assert app.size.width == WIDE[0] and app._pane_wanted
        await app.handle({"Kind": "pane"})
        frame = app.frame()
        assert not app._pane_wanted and frame["ShowPane"] is False and frame["Dialog"] is None
        await app.handle({"Kind": "pane"})
        await app.handle({"Kind": "resize", "Value": f"{NARROW[0]}x{NARROW[1]}"})
        assert app.size.width == NARROW[0] and app._pane_wanted


async def test_pane_command_toggles_and_rejects_other_arguments(tmp_path):
    app = chat_app(tmp_path)
    async with running(app, size=WIDE):
        frame = await submit(app, "/pane")
        assert app._pane_wanted and frame["ShowPane"] is True
        frame = await submit(app, "/pane on")
        assert app._pane_wanted and frame["ShowPane"] is True
        frame = await submit(app, "/pane off")
        assert not app._pane_wanted and frame["ShowPane"] is False
        await submit(app, "/pane wide")
        assert "Use /pane to toggle the side pane, or /pane on or /pane off." in notes(app)[-1]
        assert not app._pane_wanted


async def test_pane_choice_is_saved_and_restored(tmp_path):
    config_path = tmp_path / "config.toml"
    app = chat_app(tmp_path, config_path)
    async with running(app, size=WIDE):
        await app.handle({"Kind": "pane"})
        assert app._pane_wanted
    assert load_config(config_path).tui_side_pane is True

    again = chat_app(tmp_path, config_path)
    async with running(again, size=WIDE):
        assert again._pane_wanted and again.frame()["ShowPane"] is True
        await submit(again, "/pane off")
        assert not again._pane_wanted
    assert load_config(config_path).tui_side_pane is False


async def test_gauge_states_unknown_and_warning(tmp_path, monkeypatch):
    async def size(base_url, api_key, model):
        return 1000

    monkeypatch.setattr("drove.tui.fetch_context_length", size)
    app = chat_app(tmp_path)

    async def stream(messages):
        yield {"kind": "content", "chunk": "ok"}
        yield {"kind": "usage", "usage": {"prompt_tokens": 850, "completion_tokens": 40}}

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        state = app._pane_state()
        assert state.usage().startswith("Not reported yet\nWindow 1,000 tokens")
        assert state.gauge() == "" and state.bar() == ""
        assert state.reply() == "None yet"

        frame = await submit(app, "hi")
        state = app._pane_state()
        assert state.warning
        assert len(state.bar()) == 30
        assert state.bar().index("┃") == 26
        assert state.usage().split() == ["890", "/", "1,000", "89%"]
        assert "40 tok" in state.reply()
        assert "2 messages" in state.counts()
        assert state.reply().startswith("Ended ")
        assert frame["Pane"]["context_used"] == 890
        assert frame["Pane"]["context_total"] == 1000

        # A new conversation clears every last-reply fact, not just the gauge.
        await submit(app, "/new")
        state = app._pane_state()
        assert state.usage().startswith("Not reported yet")
        assert state.reply() == "None yet"
        assert "0 messages" in state.counts()


async def test_a_failed_reply_is_labelled_failed(tmp_path, monkeypatch):
    app = chat_app(tmp_path)

    async def stream(messages):
        yield {"kind": "content", "chunk": "par"}
        raise RuntimeError("connection dropped")

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        frame = await submit(app, "hi")
        assert app._pane_state().reply().startswith("Failed ")
        assert frame["Pane"]["outcome"] == "Failed"


def test_one_message_is_singular():
    counts = PaneState(model="m", messages=1).counts()
    assert "1 message\n" in counts + "\n"
    assert "1 messages" not in counts


@pytest.mark.parametrize(
    ("used", "total", "expected"),
    [(None, None, "Not reported yet"), (1234, None, "1,234 tokens · size unknown")],
)
def test_gauge_without_a_known_size_says_so(used, total, expected):
    state = PaneState(model="m", context_used=used, context_total=total)
    assert state.usage().startswith(expected)
    assert state.gauge() == "" and state.bar() == ""


async def test_repeating_the_current_choice_does_not_rewrite_the_config(tmp_path, monkeypatch):
    config_path = tmp_path / "config.toml"
    app = chat_app(tmp_path, config_path)
    writes: list[tuple[str, object]] = []
    real = app._save_config_value

    def record(key, value):
        writes.append((key, value))
        return real(key, value)

    monkeypatch.setattr(app, "_save_config_value", record)
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        await submit(app, "/pane on")
        await submit(app, "/pane off")
        await submit(app, "/pane off")
    assert writes == [("tui_side_pane", True), ("tui_side_pane", False)]


async def test_warning_immediately_updates_open_side_pane(tmp_path):
    app = chat_app(tmp_path)
    async with running(app, size=WIDE):
        frame = await submit(app, "/pane on")
        assert frame["Pane"]["warnings"] == 0
        app._warn("Could not save input history.")
        assert app.changed.is_set()
        frame = app.frame()
        assert frame["Pane"]["warnings"] == 1
        assert "Could not save input history." in toasts(frame)
        assert "Could not save input history." in app._details_text()


async def test_stream_chat_events_parses_timings():
    events = [
        {"choices": [{"delta": {"content": "Hi"}}]},
        {
            "choices": [],
            "timings": {
                "prompt_per_second": 312.4,
                "predicted_per_second": 42.5,
                "ignored": 99,
            },
        },
        {
            "choices": [],
            "timings": {
                "prompt_per_second": True,
                "predicted_per_second": 0,
            },
        },
        {
            "choices": [],
            "timings": {
                "prompt_per_second": -5.0,
                "predicted_per_second": "fast",
            },
        },
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    collected = [
        event
        async for event in stream_chat_events(
            base_url="http://localhost:8080",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            client_factory=lambda **kwargs: httpx.AsyncClient(transport=transport, **kwargs),
        )
    ]
    timing_events = [e for e in collected if e["kind"] == "timings"]
    assert timing_events == [
        {"kind": "timings", "timings": {"predicted_per_second": 42.5, "prompt_per_second": 312.4}}
    ]


async def test_stream_chat_events_parses_kv_cache_timings():
    import httpx

    from drove.tui.stream import stream_chat_events

    chunk = {
        "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
        "timings": {
            "prompt_per_second": 250.0,
            "predicted_per_second": 40.0,
            "cache_n": 1800,
            "prompt_n": 200,
        },
    }
    body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
    real = httpx.AsyncClient
    events = [
        e
        async for e in stream_chat_events(
            base_url="http://127.0.0.1:8080",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            client_factory=lambda **kw: real(
                transport=httpx.MockTransport(lambda req: httpx.Response(200, text=body)), **kw
            ),
        )
    ]
    timing_events = [e for e in events if e["kind"] == "timings"]
    assert timing_events == [
        {
            "kind": "timings",
            "timings": {
                "predicted_per_second": 40.0,
                "prompt_per_second": 250.0,
                "cache_n": 1800,
                "prompt_n": 200,
            },
        }
    ]


async def test_side_pane_shows_server_reported_prompt_and_generation_tok_per_second(
    tmp_path, monkeypatch
):
    app = chat_app(tmp_path)

    async def stream(messages):
        yield {"kind": "content", "chunk": "ok"}
        yield {"kind": "usage", "usage": {"prompt_tokens": 850, "completion_tokens": 40}}
        yield {
            "kind": "timings",
            "timings": {"prompt_per_second": 312.4, "predicted_per_second": 42.5},
        }

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        frame = await submit(app, "hi")

        metrics = app._pane_state().metrics()
        assert "42.5 tok/s" in metrics
        assert "chunks/s" not in metrics
        assert frame["Pane"]["speed"] == "42.5 tok/s"
        assert "Last reply speed: 312.4 in · 42.5 out tok/s" in app._details_text()
        assert "Generation speed reported by the endpoint" in app._details_text()

        await submit(app, "/new")
        assert app._last_prompt_tps is None and app._last_gen_tps is None
        assert app._pane_state().reply() == "None yet"


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        (
            [
                {"kind": "content", "chunk": "ok"},
                {"kind": "timings", "timings": {"predicted_per_second": 58.2}},
            ],
            "58.2 tok/s",
        ),
        (
            [
                {"kind": "content", "chunk": "ok"},
                {"kind": "usage", "usage": {"prompt_tokens": 100, "completion_tokens": 40}},
            ],
            "20.0 tok/s",
        ),
    ],
)
async def test_side_pane_shows_generation_only_tok_per_second(
    tmp_path, monkeypatch, events, expected
):
    clock = Mock(monotonic=Mock(side_effect=[10.0, 11.0, 13.0, 14.0]))
    monkeypatch.setattr("drove.tui.time", clock)
    app = chat_app(tmp_path)

    async def stream(messages):
        for event in events:
            yield event

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        await submit(app, "hi")

        metrics = app._pane_state().metrics()
        assert expected in metrics
        assert "chunks/s" not in metrics


async def test_side_pane_falls_back_to_chunks_per_second_without_tokens_or_timings(
    tmp_path, monkeypatch
):
    clock = Mock(monotonic=Mock(side_effect=[10.0, 11.0, 12.0, 13.0]))
    monkeypatch.setattr("drove.tui.time", clock)
    app = chat_app(tmp_path)

    async def stream(messages):
        yield {"kind": "content", "chunk": "a"}
        yield {"kind": "content", "chunk": "b"}
        yield {"kind": "content", "chunk": "c"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        await submit(app, "hi")

        metrics = app._pane_state().metrics()
        # The three chunks arrived in one second. Exclude the second spent saving.
        assert "3.0 chunks/s received" in metrics
        assert "tok/s" not in metrics


async def test_failed_reply_clears_previous_tok_per_second(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    attempt = 0

    async def stream(messages):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            yield {"kind": "content", "chunk": "ok"}
            yield {
                "kind": "timings",
                "timings": {"prompt_per_second": 200.0, "predicted_per_second": 50.0},
            }
            return
        yield {"kind": "content", "chunk": "partial"}
        raise RuntimeError("connection dropped")

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        await submit(app, "first")
        assert "50.0 tok/s" in app._pane_state().metrics()

        await submit(app, "second")
        assert app._last_prompt_tps is None and app._last_gen_tps is None
        assert "tok/s" not in app._pane_state().metrics()


async def test_tool_turn_without_post_tool_text_does_not_use_tool_wait_as_gen_elapsed(
    tmp_path, monkeypatch
):
    app = chat_app(tmp_path)
    step = 0

    async def stream(messages):
        nonlocal step
        step += 1
        if step == 1:
            yield {"kind": "content", "chunk": "checking"}
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "call_1",
                "name": "read_file",
                "arguments": "{}",
            }
            return
        # Post-tool response reports usage but no thinking/content chunks or timings.
        yield {"kind": "usage", "usage": {"prompt_tokens": 120, "completion_tokens": 10}}

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "ok")
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        await submit(app, "go")
        assert app._last_gen_tps is None
        assert "tok/s" not in app._pane_state().metrics()


async def test_tool_turn_shows_generation_speed_without_cached_prompt_speed(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    step = 0

    async def stream(messages):
        nonlocal step
        step += 1
        if step == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "call_1",
                "name": "read_file",
                "arguments": "{}",
            }
            return
        # The final request's prompt is mostly cached; its prompt speed is not the reply's.
        yield {"kind": "content", "chunk": "done"}
        yield {
            "kind": "timings",
            "timings": {"prompt_per_second": 9.0, "predicted_per_second": 50.0},
        }

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "ok")
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        await submit(app, "go")
        metrics = app._pane_state().metrics()
        assert app._last_prompt_tps is None
        assert "50.0 tok/s" in metrics
        assert " in " not in metrics


async def test_tool_call_request_shows_its_stats_while_the_turn_runs(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    waiting, release = asyncio.Event(), asyncio.Event()

    async def stream(messages):
        if messages[-1]["role"] == "tool":
            waiting.set()
            await release.wait()
            yield {"kind": "content", "chunk": "done"}
            yield {"kind": "usage", "usage": {"prompt_tokens": 900, "completion_tokens": 5}}
            yield {"kind": "timings", "timings": {"predicted_per_second": 30.0}}
            return
        yield {"kind": "tool_call", "index": 0, "id": "c1", "name": "read_file", "arguments": "{}"}
        yield {"kind": "usage", "usage": {"prompt_tokens": 800, "completion_tokens": 20}}
        yield {
            "kind": "timings",
            "timings": {"prompt_per_second": 400.0, "predicted_per_second": 45.0},
        }

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "ok")
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        app._start_turn("go")
        try:
            async with asyncio.timeout(3):
                await waiting.wait()
            # The tool-call request's own figures, before the model's next request answers.
            state = app._pane_state()
            reply = state.reply()
            assert reply.startswith("Tool calls ")
            assert "45.0 tok/s" in state.metrics()
            assert "20 tok" in reply
            assert app.is_generating
        finally:
            release.set()
            await idle(app)
        state = app._pane_state()
        reply = state.reply()
        assert reply.startswith("Ended ")
        metrics = state.metrics()
        assert "Last speed" in metrics
        assert metrics.endswith("30.0 tok/s")
        assert "5 tok" in reply


class StreamClock:
    """A monotonic clock the scripted stream sets: reads take whatever time it last set.

    Independent of how many times the app reads the clock, unlike a list of ticks.
    """

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def monotonic(self) -> float:
        return self.now


async def run_tool_rounds(app: GoChat, waiting: asyncio.Event, release: asyncio.Event) -> str:
    """Start a turn, return the pane's reply text while the last round waits, then finish."""
    await submit(app, "/pane on")
    app._start_turn("go")
    try:
        async with asyncio.timeout(3):
            await waiting.wait()
        state = app._pane_state()
        return state.reply() + "\n" + state.metrics()
    finally:
        release.set()
        await idle(app)


def tool_call(call_id: str = "c1") -> dict:
    return {"kind": "tool_call", "index": 0, "id": call_id, "name": "read_file", "arguments": "{}"}


async def test_tool_call_only_request_measures_generation_from_its_first_token(
    tmp_path, monkeypatch
):
    clock = StreamClock(10.0)
    monkeypatch.setattr("drove.tui.time", clock)
    app = chat_app(tmp_path)
    waiting, release = asyncio.Event(), asyncio.Event()

    async def stream(messages):
        if messages[-1]["role"] == "tool":
            waiting.set()
            await release.wait()
            yield {"kind": "content", "chunk": "done"}
            return
        clock.now = 12.0
        yield tool_call()
        clock.now = 14.0
        yield {"kind": "usage", "usage": {"prompt_tokens": 100, "completion_tokens": 40}}

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "ok")
    async with running(app, size=WIDE):
        reply = await run_tool_rounds(app, waiting, release)
    assert "20.0 tok/s" in reply
    assert "First token of turn" in reply and "2.00s" in reply


async def test_tool_call_sent_in_one_burst_claims_no_generation_speed(tmp_path, monkeypatch):
    # A server that parses tool calls after generating sends them at once at the end:
    # 60 tokens over a 2 ms span is not a speed.
    clock = StreamClock(10.0)
    monkeypatch.setattr("drove.tui.time", clock)
    app = chat_app(tmp_path)
    waiting, release = asyncio.Event(), asyncio.Event()

    async def stream(messages):
        if messages[-1]["role"] == "tool":
            waiting.set()
            await release.wait()
            yield {"kind": "content", "chunk": "done"}
            return
        clock.now = 13.0
        yield tool_call()
        clock.now = 13.002
        yield {"kind": "usage", "usage": {"prompt_tokens": 100, "completion_tokens": 60}}

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "ok")
    async with running(app, size=WIDE):
        reply = await run_tool_rounds(app, waiting, release)
    assert reply.startswith("Tool calls ")
    assert "tok/s" not in reply
    assert "60 tok" in reply


async def test_interim_chunk_rate_covers_only_its_own_request(tmp_path, monkeypatch):
    # No usage or timings: the chunks/s fallback. Round 1 streams 4 chunks, the tool runs
    # for 20s, round 2 streams 2 chunks over 1s: its rate is 2/s, not 6 over the turn.
    clock = StreamClock(10.0)
    monkeypatch.setattr("drove.tui.time", clock)
    app = chat_app(tmp_path)
    waiting, release = asyncio.Event(), asyncio.Event()
    rounds = 0

    async def stream(messages):
        nonlocal rounds
        rounds += 1
        if rounds == 3:
            waiting.set()
            await release.wait()
            yield {"kind": "content", "chunk": "done"}
            return
        if rounds == 1:
            clock.now = 11.0
            for chunk in "abcd":
                yield {"kind": "content", "chunk": chunk}
            yield tool_call("c1")
            clock.now = 12.0
            return
        clock.now = 32.0
        yield {"kind": "thinking", "chunk": "x"}
        yield {"kind": "content", "chunk": "y"}
        yield tool_call("c2")
        clock.now = 33.0

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "ok")
    async with running(app, size=WIDE):
        reply = await run_tool_rounds(app, waiting, release)
    assert "2.0 chunks/s received" in reply


async def test_later_tool_round_hides_cached_prompt_speed(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    waiting, release = asyncio.Event(), asyncio.Event()
    rounds = 0
    seen: list[str] = []

    async def stream(messages):
        nonlocal rounds
        rounds += 1
        if rounds == 3:
            waiting.set()
            await release.wait()
            yield {"kind": "content", "chunk": "done"}
            return
        yield tool_call(f"c{rounds}")
        yield {"kind": "usage", "usage": {"prompt_tokens": 100 * rounds, "completion_tokens": 9}}
        yield {
            "kind": "timings",
            "timings": {"prompt_per_second": 400.0, "predicted_per_second": 40.0 + rounds},
        }

    def execute(*args, **kwargs):
        # Each tool runs after its request's stats were published.
        seen.append(app._pane_state().metrics())
        return "ok"

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app, size=WIDE):
        reply = await run_tool_rounds(app, waiting, release)
    assert "41.0 tok/s" in seen[0]
    # Round 2's prompt is mostly the cached round 1 prompt: its prompt speed is not shown.
    assert "42.0 tok/s" in seen[1] and "400.0" not in seen[1]
    assert "9 tok" in reply


async def test_failure_after_a_tool_round_clears_its_interim_stats(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    rounds = 0

    async def stream(messages):
        nonlocal rounds
        rounds += 1
        if rounds == 2:
            yield {"kind": "content", "chunk": "par"}
            raise RuntimeError("connection dropped")
        yield {"kind": "content", "chunk": "checking"}
        yield tool_call()
        yield {"kind": "usage", "usage": {"prompt_tokens": 800, "completion_tokens": 20}}
        yield {"kind": "timings", "timings": {"predicted_per_second": 45.0}}

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "ok")
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        await submit(app, "go")
        state = app._pane_state()
        reply = state.reply()
        assert reply.startswith("Failed ")
        assert "tok/s" not in state.metrics() and "Output" not in reply


async def test_stop_after_a_tool_round_clears_its_interim_stats(tmp_path, monkeypatch):
    # A turn that does not end cleanly reports no speeds, as for any failed or stopped reply.
    app = chat_app(tmp_path)
    waiting = asyncio.Event()

    async def stream(messages):
        if messages[-1]["role"] == "tool":
            waiting.set()
            await asyncio.Event().wait()
        yield tool_call()
        yield {"kind": "usage", "usage": {"prompt_tokens": 800, "completion_tokens": 20}}
        yield {"kind": "timings", "timings": {"predicted_per_second": 45.0}}

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "ok")
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        app._start_turn("go")
        async with asyncio.timeout(3):
            await waiting.wait()
        assert "45.0 tok/s" in app._pane_state().metrics()

        await app.handle({"Kind": "stop"})
        await idle(app)
        state = app._pane_state()
        reply = state.reply()
        assert reply.startswith("Stopped ")
        assert "/s" not in state.metrics() and "Output" not in reply


def test_gauge_marks_an_estimate_after_compaction():
    state = PaneState(model="m", context_used=300, context_estimated=True, context_total=1000)
    count, note = state.usage().splitlines()
    assert count.split() == ["~300", "/", "1,000", "30%"]
    assert note == "Estimated after compaction"
    assert state.gauge() and state.bar()


def test_threshold_and_estimates_follow_the_same_trigger_as_auto_compaction():
    from drove.compaction import past_threshold

    state = PaneState(model="m", context_used=24960, context_total=32768, threshold=0.80)
    assert state.distance == "1,255 tok to threshold"
    assert state.warning and "┃" in state.gauge()
    assert not past_threshold(24960, 1254, 32768, 0.8)
    assert past_threshold(24960, 1255, 32768, 0.8)
    state.threshold = 0.95
    assert not state.warning
    state.threshold = None
    assert state.distance == "7,808 tok free in window" and "┃" not in state.gauge()
    state.threshold = 0.8
    state.context_estimated = True
    assert state.distance.startswith("~") and "~76%" in state.gauge()
    state.context_used = 26214
    assert state.distance == "~1 tok to threshold"
    state.context_used = 26215
    assert state.distance == "Est. threshold reached"
    state.context_used = None
    assert not state.distance and not state.gauge()


async def test_narrow_stats_leave_preference_and_context_dialog_literal(tmp_path):
    app = chat_app(tmp_path)
    async with running(app, size=(72, 22)):
        app._set_context_length(32768)
        app._session.generation.record(128)
        app._last_gen_tps = 46.2
        app._record_usage({"prompt_tokens": 24832, "completion_tokens": 128})
        await app.handle({"Kind": "pane"})
        dialog = app.frame()["Dialog"]
        assert dialog is not None
        assert dialog["Kind"] == "details" and dialog["Title"] == "Session stats"
        body = dialog["Body"]
        assert "128 tok" in body and "46.2 tok/s" in body
        assert app._pane_state().bar() in body
        assert "2,893 tok to threshold" in body

        app._record_usage({"prompt_tokens": 27853, "completion_tokens": 0})
        app._update_status()
        assert "Threshold reached" in app.frame()["Dialog"]["Body"]

        await answer(app, dialog, "")
        assert app.frame()["Dialog"] is None
        assert not app._pane_wanted

        await app.handle({"Kind": "pane"})
        dialog2 = app.frame()["Dialog"]
        assert dialog2 is not None and dialog2["Kind"] == "details"
        await answer(app, dialog2, "")
        assert not app._pane_wanted

        app._history.append(
            {"role": "system", "content": "", "summary": "Keep [bold]literal[/bold] constraints"}
        )
        ctx_dialog = await open_dialog(app, "/context", "details")
        assert "Threshold at 27,853" in ctx_dialog["Body"]
        assert "Keep [bold]literal[/bold] constraints" in ctx_dialog["Body"]
        await answer(app, ctx_dialog, "")


async def test_request_totals_survive_resume_and_undo_but_reset_on_fork(tmp_path, monkeypatch):
    from drove.sessions import fork_session, load_session

    app = chat_app(tmp_path)
    calls = 0

    async def stream(messages):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield tool_call()
            for count in (4, 7, 7):
                yield {"kind": "usage", "usage": {"completion_tokens": count}}
        else:
            yield {"kind": "content", "chunk": "done"}
            if calls == 2:
                yield {"kind": "usage", "usage": {"prompt_tokens": 100}}
                yield {"kind": "usage", "usage": {"completion_tokens": 5}}

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *a, **kw: "file")
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        await submit(app, "first")
        assert "12 tok" in app._pane_state().metrics()
        assert app._context_shown() == 105
        await submit(app, "second")
        assert "≥ 12 tok" in app._pane_state().metrics()
        assert "2/3 chat requests reported" in app._details_text()
        assert app._context_shown() is None
        await app._undo(1)
        assert app._session.generation.display == "≥ 12 tok"
        saved = load_session(next(tmp_path.rglob("*.json")))
        assert saved.generation == app._session.generation
        fork = fork_session(saved)
        assert fork.generation.since_fork and fork.generation.display == "0 tok"
        await submit(app, "/clear")
        assert app._session.generation.display == "0 tok"


async def test_stream_chat_events_parses_usage_cost():
    payload = (
        b'data: {"choices":[{"delta":{"content":"hi"}}],"usage":{"prompt_tokens":100,'
        b'"completion_tokens":20,"total_tokens":120,"cost":0.0025}}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(handler)
    events = [
        e
        async for e in stream_chat_events(
            base_url="http://localhost:8080",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            client_factory=lambda **kw: httpx.AsyncClient(transport=transport),
        )
    ]
    usage_events = [e["usage"] for e in events if e["kind"] == "usage"]
    assert usage_events == [
        {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0.0025}
    ]


async def test_side_pane_shows_token_cost_input_output_tools_and_plan(tmp_path, monkeypatch):
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[chat_model_costs."unsloth/Some-Model-GGUF:Q4_K_M"]\ninput = 1.0\noutput = 3.0\n',
        encoding="utf-8",
    )
    app = chat_app(tmp_path, config_path)
    calls = 0

    async def stream(messages):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "plan_1",
                "name": "todo_write",
                "arguments": json.dumps(
                    {
                        "todos": [
                            {"content": "Inspect harness", "status": "completed"},
                            {"content": "Render metrics", "status": "in_progress"},
                            {"content": "Verify tests", "status": "pending"},
                        ]
                    }
                ),
            }
            yield {"kind": "usage", "usage": {"prompt_tokens": 1000, "completion_tokens": 200}}
        else:
            yield {"kind": "content", "chunk": "All set."}
            yield {
                "kind": "usage",
                "usage": {"prompt_tokens": 2000, "completion_tokens": 300, "cost": 0.005},
            }

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app, size=WIDE):
        await submit(app, "/pane on")
        frame = await submit(app, "plan and run")
        state = app._pane_state()

        # Cumulative token cost: req 1 = (1000*1 + 200*3)/1e6 = $0.0016, req 2 = $0.005 -> $0.0066
        token_cost = state.token_cost()
        assert "$0.0066" in token_cost
        assert "3,500 tok" in token_cost
        assert "3,000 tok" in token_cost
        assert "500 tok" in token_cost
        assert frame["Pane"]["cost_usd"] == "$0.0066"

        # Last request shows In / out and Cost
        reply = state.reply()
        assert "2,000 / 300 tok" in reply
        assert "$0.0050" in reply

        # Plan section shows progress and items
        assert "1/3" in state.plan_heading()
        plan_text = state.plan_items()
        assert "✓ Inspect harness" in plan_text
        assert "▸ Render metrics" in plan_text
        assert "○ Verify tests" in plan_text

        # Tools section shows call count and timings
        assert "1 call" in state.tools_heading()
        tools_text = state.tools()
        assert "Total time" in tools_text
        assert "Avg / last" in tools_text

        # /info and F2 stats include the new details
        details = app._details_text()
        assert "$0.0066" in details
        assert "input: 3,000 tok, output: 500 tok" in details
        assert "Tools: 1 call" in details
        assert "1/3 completed" in details
        stats_plain = app._stats_text().text
        assert "$0.0066" in stats_plain
        assert "Inspect harness" in stats_plain
        assert "1 call" in stats_plain

        # When side pane is hidden, the frame still carries the dollar cost for the compact strip.
        frame = await submit(app, "/pane off")
        assert frame["ShowPane"] is False
        assert frame["Pane"]["cost_usd"] == "$0.0066"


async def test_plan_command_opens_full_plan_and_wraps_in_side_pane(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    long_step = (
        "Refactor the side panel rendering so long plan items wrap cleanly across multiple lines"
    )
    calls = 0

    async def stream(messages):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "plan_wrap",
                "name": "todo_write",
                "arguments": json.dumps(
                    {
                        "todos": [
                            {"content": "Inspect side panel layout", "status": "completed"},
                            {"content": long_step, "status": "in_progress"},
                            {"content": "Run full test suite", "status": "pending"},
                        ]
                    }
                ),
            }
        else:
            yield {"kind": "content", "chunk": "Ready."}

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app, size=WIDE):
        await submit(app, "/pane on")

        # Bare /plan with no active plan still opens the Plan modal without toggling plan mode.
        dialog = await open_dialog(app, "/plan", "details")
        assert dialog["Title"] == "Plan"
        assert dialog["PlanView"] is True
        assert dialog["Value"] == "off"
        assert not app._plan_mode
        assert "No active plan yet." in dialog["Body"]
        assert "Plan mode: off" in dialog["Body"]
        await answer(app, dialog, "")

        # /plan on and /plan off control read-only planning mode.
        await submit(app, "/plan on")
        assert app._plan_mode
        assert "Plan mode is on" in notes(app)[-1]
        await submit(app, "/plan off")
        assert not app._plan_mode
        assert "Plan mode is off" in notes(app)[-1]

        # Populate a plan with a long item; PaneState wraps it instead of truncating with "…".
        await submit(app, "make a plan")
        plan_text = app._pane_state().plan_items()
        assert "…" not in plan_text
        assert " ".join(plan_text.split()).find(long_step) != -1
        assert "\n  " in plan_text

        # Running /plan opens the full Plan dialog with progress and unwrapped item text.
        dialog = await open_dialog(app, "/plan", "details")
        assert dialog["Title"] == "Plan"
        assert dialog["PlanView"] is True
        assert "1/3 completed" in dialog["Body"]
        assert "1 in progress" in dialog["Body"]
        assert "1 pending" in dialog["Body"]
        assert long_step in dialog["Body"]
        await answer(app, dialog, "")


def test_pane_state_headings_and_summaries_for_collapsed_and_expanded_sections():
    state = PaneState(
        model="m",
        title="Collapsible check",
        context_used=890,
        context_total=1000,
        threshold=0.85,
        last_reply_at="12:34:56",
        turns=4,
        messages=8,
        unsafe=True,
        warnings=1,
        tool_stats=ToolStats(calls=2, timed=2, total_ms=300, last_ms=120),
        plan=(
            PlanItem("Done step", "completed"),
            PlanItem("Current step", "in_progress"),
        ),
    )
    assert state.context_summary() == "89%"
    assert state.reply_summary() == "12:34:56"
    assert state.workspace_summary() == "UNSAFE"
    assert state.plan_heading(collapsed=False).startswith("▾ ")
    assert state.plan_heading(collapsed=True).startswith("▸ ")
    assert "1/2" in state.plan_heading(collapsed=True)
    assert state.tools_heading(collapsed=False).startswith("▾ ")
    assert state.tools_heading(collapsed=True).startswith("▸ ")
    assert "2 calls" in state.tools_heading(collapsed=True)
    assert state.session_heading(collapsed=False).startswith("▾ ")
    assert state.session_heading(collapsed=True).startswith("▸ ")
    assert "4 turns" in state.session_heading(collapsed=True)
