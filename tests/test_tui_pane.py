"""The side pane: F2 and /pane toggle it, wide terminals only, remembered, labelled gauge."""

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from textual.widgets import Label, TextArea

from drove.config import load_config
from drove.tui import ChatApp
from drove.tui.pane import (
    PANE_MIN_WIDTH,
    PaneState,
    SidePane,
    gauge_bar,
    middle_truncate,
)
from drove.tui.stream import stream_chat_events

WIDE = (140, 32)
NARROW = (100, 32)


def chat_app(tmp_path: Path, config_path: Path | None = None) -> ChatApp:
    return ChatApp("http://localhost:8080", "unsloth/Some-Model-GGUF:Q4_K_M", tmp_path, config_path)


def pane(app: ChatApp) -> SidePane:
    return app.query_one(SidePane)


def text(app: ChatApp, selector: str) -> str:
    return app.query_one(selector, Label).render().plain


def notes(app: ChatApp) -> str:
    return "\n".join(
        label.render().plain for label in app.query(".system-note .message-body").results(Label)
    )


async def settle(pilot) -> None:
    for _ in range(3):
        await pilot.pause()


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
    rows = state.metrics().plain.splitlines()
    assert len(rows) == 2 and all(len(row) == 30 for row in rows)
    assert rows[0].startswith("Since fork") and rows[0].endswith("≥ 123,456,789 tok")
    assert rows[1].endswith("3.0 chunks/s received")
    state.speed = None
    assert state.metrics().plain.endswith("—")


async def test_stats_fit_a_wide_terminal_and_move_to_the_strip_when_hidden(tmp_path):
    app = chat_app(tmp_path)
    async with app.run_test(size=(132, 30)) as pilot:
        app._session.name = "Retry rate-limited uploads"
        app._session.generation.record(12533)
        app._last_gen_tps = 46.2
        app._set_context_length(32768)
        app._record_usage({"prompt_tokens": 24832, "completion_tokens": 128})
        app._update_status()
        await settle(pilot)
        assert "12,533 tok" in text(app, "#session-rate")
        assert "46.2 tok/s" in text(app, "#session-rate")
        await pilot.press("f2")
        state = app._pane_state()
        state.last_reply_at = "14:09:25"
        state.ttft = "0.63s"
        state.completion_tokens = 128
        state.files = 2
        pane(app).show(state)
        await settle(pilot)
        assert not app.query_one("#session-strip").display
        assert text(app, "#pane-metrics").splitlines()[1].split() == [
            "12,533",
            "tok",
            "46.2",
            "tok/s",
        ]
        assert app.query_one("#pane-metrics").region.bottom <= app.query_one("#pane-gauge").region.y
        assert pane(app).max_scroll_y == 0


async def test_pane_is_hidden_by_default_and_f2_shows_it_on_wide_terminals(tmp_path):
    app = chat_app(tmp_path)
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        assert not pane(app).display
        await pilot.press("f2")
        await settle(pilot)
        assert pane(app).display
        assert pane(app).region.width == 34
        assert pane(app).region.right == app.size.width
        # Typing still goes to the composer: the pane never takes focus.
        assert isinstance(app.focused, TextArea)
        await pilot.press("f2")
        await settle(pilot)
        assert not pane(app).display


async def test_narrow_terminal_keeps_a_wanted_pane_hidden_until_it_widens(tmp_path):
    app = chat_app(tmp_path)
    async with app.run_test(size=NARROW) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        await settle(pilot)
        assert app._pane_wanted and not pane(app).display
        toasts = " ".join(str(n.message) for n in app._notifications)
        assert f"appears at {PANE_MIN_WIDTH}+ columns" in toasts
        assert "this terminal has 100" in toasts
        # A toast, not a transcript note, so it never lands inside a reply.
        assert "Side pane" not in notes(app)
        await pilot.resize_terminal(*WIDE)
        await settle(pilot)
        assert pane(app).display
        await pilot.resize_terminal(*NARROW)
        await settle(pilot)
        assert not pane(app).display and app._pane_wanted


async def test_pane_command_toggles_and_rejects_other_arguments(tmp_path):
    app = chat_app(tmp_path)
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane")
        await settle(pilot)
        assert pane(app).display
        await app._dispatch_command("/pane on")
        await settle(pilot)
        assert pane(app).display
        await app._dispatch_command("/pane off")
        await settle(pilot)
        assert not pane(app).display
        app.query_one("#user-input", TextArea).text = "/pane wide"
        await pilot.press("enter")
        await settle(pilot)
        assert "Use /pane to toggle the side pane, or /pane on or /pane off." in notes(app)
        assert not pane(app).display


async def test_pane_choice_is_saved_and_restored(tmp_path):
    config_path = tmp_path / "config.toml"
    app = chat_app(tmp_path, config_path)
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await pilot.press("f2")
        await settle(pilot)
    assert load_config(config_path).tui_side_pane is True

    again = chat_app(tmp_path, config_path)
    async with again.run_test(size=WIDE) as pilot:
        await settle(pilot)
        assert pane(again).display
        await again._dispatch_command("/pane off")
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
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        await settle(pilot)
        assert text(app, "#pane-context").startswith("Not reported yet\nWindow 1,000 tokens")
        assert not app.query_one("#pane-gauge").display
        assert text(app, "#pane-reply") == "None yet"

        app._start_turn("hi")
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)

        gauge = app.query_one("#pane-gauge", Label)
        assert gauge.display and gauge.has_class("-warn")
        assert len(text(app, "#pane-gauge")) == 30
        assert text(app, "#pane-gauge").index("┃") == 26
        assert text(app, "#pane-context").split() == ["890", "/", "1,000", "89%"]
        assert "40 tok" in text(app, "#pane-reply")
        assert "2 messages" in text(app, "#pane-counts")
        assert text(app, "#pane-reply").startswith("Ended ")

        # The pane carries the full gauge; the compact header meter steps aside.
        meter = app.query_one("#ctx-meter")
        assert meter.has_class("visible") and not meter.display
        await app._dispatch_command("/pane off")
        await settle(pilot)
        assert meter.display
        await app._dispatch_command("/pane on")
        await settle(pilot)

        # A new conversation clears every last-reply fact, not just the gauge.
        await app._dispatch_command("/new")
        await settle(pilot)
        assert text(app, "#pane-context").startswith("Not reported yet")
        assert text(app, "#pane-reply") == "None yet"
        assert "0 messages" in text(app, "#pane-counts")


async def test_a_failed_reply_is_labelled_failed(tmp_path, monkeypatch):
    app = chat_app(tmp_path)

    async def stream(messages):
        yield {"kind": "content", "chunk": "par"}
        raise RuntimeError("connection dropped")

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        app._start_turn("hi")
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)
        assert text(app, "#pane-reply").startswith("Failed ")


async def test_one_message_is_singular(tmp_path):
    app = chat_app(tmp_path)
    async with app.run_test(size=WIDE) as pilot:
        await app._dispatch_command("/pane on")
        await settle(pilot)
        pane(app).show(PaneState(model="m", messages=1))
        await settle(pilot)
        assert "1 message\n" in text(app, "#pane-counts") + "\n"
        assert "1 messages" not in text(app, "#pane-counts")


@pytest.mark.parametrize(
    ("used", "total", "expected"),
    [(None, None, "Not reported yet"), (1234, None, "1,234 tokens · size unknown")],
)
async def test_gauge_without_a_known_size_says_so(tmp_path, used, total, expected):
    app = chat_app(tmp_path)
    async with app.run_test(size=WIDE) as pilot:
        await app._dispatch_command("/pane on")
        await settle(pilot)
        pane(app).show(PaneState(model="m", context_used=used, context_total=total))
        await settle(pilot)
        assert text(app, "#pane-context").startswith(expected)
        assert not app.query_one("#pane-gauge").display


async def test_repeating_the_current_choice_does_not_rewrite_the_config(tmp_path, monkeypatch):
    config_path = tmp_path / "config.toml"
    app = chat_app(tmp_path, config_path)
    writes: list[tuple[str, object]] = []
    real = app._save_config_value

    def record(key, value):
        writes.append((key, value))
        return real(key, value)

    monkeypatch.setattr(app, "_save_config_value", record)
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        await app._dispatch_command("/pane on")
        await app._dispatch_command("/pane off")
        await app._dispatch_command("/pane off")
    assert writes == [("tui_side_pane", True), ("tui_side_pane", False)]


async def test_header_pane_button_shows_only_on_wide_terminals_and_keeps_composer_focus(tmp_path):
    app = chat_app(tmp_path)
    async with app.run_test(size=NARROW) as pilot:
        await settle(pilot)
        btn = app.query_one("#toggle-pane")
        assert not btn.display
        await pilot.resize_terminal(*WIDE)
        await settle(pilot)
        assert btn.display
        assert await pilot.click("#toggle-pane")
        await settle(pilot)
        assert pane(app).display
        assert isinstance(app.focused, TextArea)
        assert await pilot.click("#toggle-pane")
        await settle(pilot)
        assert not pane(app).display
        assert isinstance(app.focused, TextArea)


async def test_warning_immediately_updates_open_side_pane(tmp_path):
    app = chat_app(tmp_path)
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        await settle(pilot)
        assert not app.query_one("#pane-notes").display
        app._warn("Could not save input history.")
        await settle(pilot)
        assert app.query_one("#pane-notes").display
        assert text(app, "#pane-notes") == "1 warning · see Info"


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
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        app._start_turn("hi")
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)

        reply = text(app, "#pane-metrics")
        assert "42.5 tok/s" in reply
        assert "chunks/s" not in reply
        assert "Last reply speed: 312.4 in · 42.5 out tok/s" in app._details_text()
        assert "Generation speed reported by the endpoint" in app._details_text()

        await app._dispatch_command("/new")
        await settle(pilot)
        assert app._last_prompt_tps is None and app._last_gen_tps is None
        assert text(app, "#pane-reply") == "None yet"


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
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        app._start_turn("hi")
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)

        reply = text(app, "#pane-metrics")
        assert expected in reply
        assert "chunks/s" not in reply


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
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        app._start_turn("hi")
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)

        reply = text(app, "#pane-metrics")
        # The three chunks arrived in one second. Exclude the second spent saving.
        assert "3.0 chunks/s received" in reply
        assert "tok/s" not in reply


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
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        app._start_turn("first")
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)
        assert "50.0 tok/s" in text(app, "#pane-metrics")

        app._start_turn("second")
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)
        assert app._last_prompt_tps is None and app._last_gen_tps is None
        assert "tok/s" not in text(app, "#pane-metrics")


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
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        app._start_turn("go")
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)
        assert app._last_gen_tps is None
        assert "tok/s" not in text(app, "#pane-metrics")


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
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        app._start_turn("go")
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)
        reply = text(app, "#pane-metrics")
        assert app._last_prompt_tps is None
        assert "50.0 tok/s" in reply
        assert " in " not in reply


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
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        app._start_turn("go")
        try:
            async with asyncio.timeout(3):
                await waiting.wait()
            await settle(pilot)
            # The tool-call request's own figures, before the model's next request answers.
            reply = text(app, "#pane-reply")
            assert reply.startswith("Tool calls ")
            assert "45.0 tok/s" in text(app, "#pane-metrics")
            assert "20 tok" in reply
            assert app.is_generating
        finally:
            release.set()
            async with asyncio.timeout(3):
                while app.is_generating:
                    await pilot.pause()
        await settle(pilot)
        reply = text(app, "#pane-reply")
        assert reply.startswith("Ended ")
        metrics = text(app, "#pane-metrics")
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


async def run_tool_rounds(app, pilot, waiting, release) -> str:
    """Start a turn, return the pane's reply text while the last round waits, then finish."""
    await settle(pilot)
    await app._dispatch_command("/pane on")
    app._start_turn("go")
    try:
        async with asyncio.timeout(3):
            await waiting.wait()
        await settle(pilot)
        return text(app, "#pane-reply") + "\n" + text(app, "#pane-metrics")
    finally:
        release.set()
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()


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
    async with app.run_test(size=WIDE) as pilot:
        reply = await run_tool_rounds(app, pilot, waiting, release)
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
    async with app.run_test(size=WIDE) as pilot:
        reply = await run_tool_rounds(app, pilot, waiting, release)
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
    async with app.run_test(size=WIDE) as pilot:
        reply = await run_tool_rounds(app, pilot, waiting, release)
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
        seen.append(text(app, "#pane-metrics"))
        return "ok"

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with app.run_test(size=WIDE) as pilot:
        reply = await run_tool_rounds(app, pilot, waiting, release)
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
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        app._start_turn("go")
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)
        reply = text(app, "#pane-reply")
        assert reply.startswith("Failed ")
        assert "tok/s" not in text(app, "#pane-metrics") and "Output" not in reply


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
    async with app.run_test(size=WIDE) as pilot:
        await settle(pilot)
        await app._dispatch_command("/pane on")
        app._start_turn("go")
        async with asyncio.timeout(3):
            await waiting.wait()
        await settle(pilot)
        assert "45.0 tok/s" in text(app, "#pane-metrics")

        app.action_stop_generation()
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await settle(pilot)
        reply = text(app, "#pane-reply")
        assert reply.startswith("Stopped ")
        assert "/s" not in text(app, "#pane-metrics") and "Output" not in reply


async def test_gauge_marks_an_estimate_after_compaction(tmp_path):
    app = chat_app(tmp_path)
    async with app.run_test(size=WIDE) as pilot:
        await app._dispatch_command("/pane on")
        await settle(pilot)
        state = PaneState(model="m", context_used=300, context_estimated=True, context_total=1000)
        pane(app).show(state)
        await settle(pilot)
        count, note = text(app, "#pane-context").splitlines()
        assert count.split() == ["~300", "/", "1,000", "30%"]
        assert note == "Estimated after compaction"
        assert app.query_one("#pane-gauge").display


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


async def test_narrow_stats_leave_preference_and_draft_untouched(tmp_path):
    app = chat_app(tmp_path)
    async with app.run_test(size=(72, 22)) as pilot:
        area = app.query_one(TextArea)
        area.insert("not sent yet")
        await pilot.pause()
        app._set_context_length(32768)
        app._session.generation.record(128)
        app._last_gen_tps = 46.2
        app._record_usage({"prompt_tokens": 24832, "completion_tokens": 128})
        await pilot.press("f2")
        details = app.screen.query_one("#details-content", Label)
        assert "128 tok" in details.render().plain and "46.2 tok/s" in details.render().plain
        assert app._pane_state().bar().plain in details.render().plain
        assert "2,893 tok to threshold" in details.render().plain
        app._record_usage({"prompt_tokens": 27853, "completion_tokens": 0})
        app._update_status()
        assert "Threshold reached" in details.render().plain
        await pilot.press("escape")
        assert app.focused is area and area.text == "not sent yet"
        assert not app._pane_wanted
        await pilot.press("f2", "f2")
        assert app.focused is area and not app._pane_wanted
        app._history.append(
            {"role": "system", "content": "", "summary": "Keep [bold]literal[/bold] constraints"}
        )
        await app._dispatch_command("/context")
        await pilot.pause()
        info = app.screen.query_one("#details-content", Label).render().plain
        assert "Threshold at 27,853" in info
        assert "Keep [bold]literal[/bold] constraints" in info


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
    async with app.run_test(size=WIDE) as pilot:
        await app._dispatch_command("/pane on")
        app._start_turn("first")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "12 tok" in text(app, "#pane-metrics")
        assert app._context_shown() == 105
        app._start_turn("second")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "≥ 12 tok" in text(app, "#pane-metrics")
        assert "2/3 chat requests reported" in app._details_text()
        assert app._context_shown() is None
        await app._undo(1)
        assert app._session.generation.display == "≥ 12 tok"
        saved = load_session(next(tmp_path.rglob("*.json")))
        assert saved.generation == app._session.generation
        fork = fork_session(saved)
        assert fork.generation.since_fork and fork.generation.display == "0 tok"
        await app._dispatch_command("/clear")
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
    async with app.run_test(size=WIDE) as pilot:
        await app._dispatch_command("/pane on")
        await settle(pilot)
        app._start_turn("plan and run")
        await app.workers.wait_for_complete()
        await settle(pilot)

        # Cumulative token cost: req 1 = (1000*1 + 200*3)/1e6 = $0.0016, req 2 = $0.005 -> $0.0066
        token_cost = text(app, "#pane-token-cost")
        assert "$0.0066" in token_cost
        assert "3,500 tok" in token_cost
        assert "3,000 tok" in token_cost
        assert "500 tok" in token_cost

        # Last request shows In / out and Cost
        reply = text(app, "#pane-reply")
        assert "2,000 / 300 tok" in reply
        assert "$0.0050" in reply

        # Plan section shows progress and items
        assert "1/3" in text(app, "#pane-plan-heading")
        plan_text = text(app, "#pane-plan")
        assert "✓ Inspect harness" in plan_text
        assert "▸ Render metrics" in plan_text
        assert "○ Verify tests" in plan_text

        # Tools section shows call count and timings
        assert "1 call" in text(app, "#pane-tools-heading")
        tools_text = text(app, "#pane-tools")
        assert "Total time" in tools_text
        assert "Avg / last" in tools_text

        # /info and F2 stats include the new details
        details = app._details_text()
        assert "$0.0066" in details
        assert "input: 3,000 tok, output: 500 tok" in details
        assert "Tools: 1 call" in details
        assert "1/3 completed" in details
        stats_plain = app._stats_text().plain
        assert "$0.0066" in stats_plain
        assert "Inspect harness" in stats_plain
        assert "1 call" in stats_plain

        # When side pane is hidden, #session-rate includes the dollar cost
        await app._dispatch_command("/pane off")
        await settle(pilot)
        assert "$0.0066" in text(app, "#session-rate")


async def test_plan_command_opens_full_plan_and_wraps_in_side_pane(tmp_path, monkeypatch):
    from drove.tui.modals import ChatDetails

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
    async with app.run_test(size=WIDE) as pilot:
        await app._dispatch_command("/pane on")
        await settle(pilot)

        # Bare /plan with no active plan still opens the Plan modal without toggling plan mode.
        await app._dispatch_command("/plan")
        await settle(pilot)
        assert isinstance(app.screen, ChatDetails)
        assert not app._plan_mode
        empty_body = app.screen.query_one("#details-content", Label).render().plain
        assert "No active plan yet." in empty_body
        assert "Plan mode: off" in empty_body
        await pilot.press("escape")
        await settle(pilot)

        # /plan on and /plan off control read-only planning mode.
        await app._dispatch_command("/plan on")
        await settle(pilot)
        assert app._plan_mode
        assert "Plan mode is on" in notes(app)
        await app._dispatch_command("/plan off")
        await settle(pilot)
        assert not app._plan_mode
        assert "Plan mode is off" in notes(app)

        # Populate a plan with a long item; side pane wraps it instead of truncating with "…".
        app._start_turn("make a plan")
        await app.workers.wait_for_complete()
        await settle(pilot)
        plan_text = text(app, "#pane-plan")
        assert "…" not in plan_text
        assert " ".join(plan_text.split()).find(long_step) != -1
        assert "\n  " in plan_text

        # Clicking the side pane's Full plan link opens the Plan modal.
        assert await pilot.click("#pane-plan-open")
        await settle(pilot)
        assert isinstance(app.screen, ChatDetails)
        full_body = app.screen.query_one("#details-content", Label).render().plain
        assert "1/3 completed" in full_body
        assert "1 in progress" in full_body
        assert "1 pending" in full_body
        assert long_step in full_body
        await pilot.press("escape")
        await settle(pilot)

        # Running /plan directly also opens the full Plan modal.
        await app._dispatch_command("/plan")
        await settle(pilot)
        assert isinstance(app.screen, ChatDetails)
        assert long_step in app.screen.query_one("#details-content", Label).render().plain
        await pilot.press("escape")
        await settle(pilot)


async def test_side_pane_sections_collapse_and_expand_without_stealing_focus(tmp_path):
    from drove.sessions import PlanItem, ToolStats

    app = chat_app(tmp_path)
    async with app.run_test(size=(140, 44)) as pilot:
        await app._dispatch_command("/pane on")
        await settle(pilot)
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
        pane(app).show(state)
        await settle(pilot)

        checks = [
            ("#pane-context-heading", "#pane-context", "89%"),
            ("#pane-reply-heading", "#pane-reply", "12:34:56"),
            ("#pane-plan-heading", "#pane-plan", "1/2"),
            ("#pane-tools-heading", "#pane-tools", "2 calls"),
            ("#pane-session", "#pane-counts", "4 turns"),
            ("#pane-workspace-heading", "#pane-workspace", "UNSAFE"),
        ]
        for heading_sel, body_sel, summary in checks:
            assert app.query_one(body_sel).display
            assert text(app, heading_sel).startswith("▾ ")
            assert await pilot.click(heading_sel)
            await settle(pilot)
            assert not app.query_one(body_sel).display
            assert text(app, heading_sel).startswith("▸ ")
            assert summary in text(app, heading_sel)
            assert isinstance(app.focused, TextArea)

        # Warnings remain visible even when Workspace is collapsed.
        assert app.query_one("#pane-notes").display
        assert not app.query_one("#pane-plan-open").display

        # Clicking each heading again expands its section back.
        for heading_sel, body_sel, _ in checks:
            assert not app.query_one(heading_sel).allow_select
            assert await pilot.click(heading_sel)
            await settle(pilot)
            assert app.query_one(body_sel).display
            assert text(app, heading_sel).startswith("▾ ")
            assert isinstance(app.focused, TextArea)
        assert app.query_one("#pane-plan-open").display
        assert not app.query_one("#pane-plan-open").allow_select
