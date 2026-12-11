"""The side pane: F2 and /pane toggle it, wide terminals only, remembered, labelled gauge."""

import asyncio
from pathlib import Path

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
        assert text(app, "#pane-gauge").endswith(" 89%")
        assert text(app, "#pane-context").startswith("890 / 1,000 tokens")
        assert "850 in · 40 out tokens" in text(app, "#pane-reply")
        assert "2 messages" in text(app, "#pane-conversation")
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
        assert "0 messages" in text(app, "#pane-conversation")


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
        assert "1 message\n" in text(app, "#pane-conversation") + "\n"
        assert "1 messages" not in text(app, "#pane-conversation")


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
