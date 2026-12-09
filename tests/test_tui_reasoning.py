"""Chat reasoning controls: /effort, /thinking, thinking display, and per-model memory."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from textual.widgets import Collapsible, Label, OptionList

from drove.chat_models import ChatModel
from drove.config import load_config
from drove.sessions import load_session, new_session
from drove.tui import ChatApp, ChatInput, Message

_SSE = (
    'data: {"choices":[{"delta":{"reasoning_content":"pondering"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n'
    "data: [DONE]\n\n"
)


@pytest.fixture
def bodies(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture every real chat request body sent through httpx."""
    captured: list[dict[str, Any]] = []
    client_class = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=_SSE.encode())

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs)
    )
    return captured


def _app(tmp_path: Path, config: Path | None = None, model: str = "m") -> ChatApp:
    return ChatApp("http://127.0.0.1:8080", model, tmp_path / "sessions", config)


async def _reply(app: ChatApp, text: str = "hi") -> None:
    app._start_turn(text)
    assert app._generation_worker is not None
    await app._generation_worker.wait()


def _note(app: ChatApp) -> str:
    return list(app.query(Message))[-1]._content


def _brand(app: ChatApp) -> str:
    return app.query_one("#brand", Label).render().plain


async def test_default_request_body_is_unchanged(tmp_path, bodies):
    app = _app(tmp_path)
    async with app.run_test():
        await _reply(app)
    assert set(bodies[0]) == {"model", "messages", "stream", "stream_options", "tools"}


async def test_effort_changes_the_next_request_and_off_removes_it(tmp_path, bodies):
    app = _app(tmp_path)
    async with app.run_test():
        await app._dispatch_command("/effort low")
        await _reply(app)
        await app._dispatch_command("/effort OFF")
        await _reply(app, "again")
    assert bodies[0]["reasoning_effort"] == "low"
    assert "chat_template_kwargs" not in bodies[0]
    assert "reasoning_effort" not in bodies[1]


async def test_thinking_off_asks_the_template_and_wins_over_effort(tmp_path, bodies):
    app = _app(tmp_path)
    async with app.run_test():
        await app._dispatch_command("/effort high")
        await app._dispatch_command("/thinking off")
        assert "reply without thinking" in _note(app)
        await _reply(app)
        await app._dispatch_command("/thinking on")
        await _reply(app, "again")
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in bodies[0]
    assert bodies[1]["reasoning_effort"] == "high"
    assert "chat_template_kwargs" not in bodies[1]


@pytest.mark.parametrize("draft", ["/effort extreme", "/effort low high", "/thinking maybe"])
async def test_invalid_reasoning_arguments_keep_the_draft(tmp_path, bodies, draft):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.load_text(draft)
        await pilot.press("enter")
        await pilot.pause()
        assert field.text == draft
        assert app._reasoning == {}
        assert list(app.query(Message))[-1]._role == "system-note"
    assert bodies == []


async def test_commands_without_arguments_report_the_current_choice(tmp_path):
    app = _app(tmp_path)
    async with app.run_test():
        await app._dispatch_command("/effort")
        assert "Reasoning effort for m: off (not sent)" in _note(app)
        await app._dispatch_command("/effort medium")
        await app._dispatch_command("/effort")
        assert "Reasoning effort for m: medium" in _note(app)
        await app._dispatch_command("/thinking")
        assert "Thinking for m: on" in _note(app) and "Display: fold" in _note(app)


async def test_header_and_info_show_the_reasoning_choice(tmp_path):
    app = _app(tmp_path)
    async with app.run_test():
        assert _brand(app) == "drove · m"
        assert "Reasoning effort: Not set" in app._details_text()
        await app._dispatch_command("/effort high")
        await app._dispatch_command("/thinking off")
        assert _brand(app) == "drove · m · effort high · thinking off"
        details = app._details_text()
        assert "Reasoning effort: high" in details
        assert "Reasoning effort: high (not sent while thinking is off)" in details
        assert "Thinking: off (enable_thinking=false) · display fold" in details


async def _thinking_section(app: ChatApp) -> Collapsible:
    return list(app.query("Message.assistant"))[-1].query_one(".thinking-section", Collapsible)


async def test_hidden_thinking_is_not_shown_but_still_saved(tmp_path, bodies):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        await app._dispatch_command("/thinking hide")
        await _reply(app)
        await pilot.pause()
        section = await _thinking_section(app)
        assert not section.display
        saved = load_session(tmp_path / "sessions" / "m" / f"{app._session.id}.json")
        assert saved.messages[-1]["thinking"] == "pondering"
        assert app._history[-1]["thinking"] == "pondering"

        await app._dispatch_command("/thinking show")
        assert section.display and not section.collapsed
        await app._dispatch_command("/thinking fold")
        assert section.display and section.collapsed


async def test_show_display_expands_new_and_replayed_thinking(tmp_path, bodies):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        await app._dispatch_command("/thinking show")
        await _reply(app)
        await pilot.pause()
        assert not (await _thinking_section(app)).collapsed

        await app._load_session(app._session)
        await pilot.pause()
        replayed = await _thinking_section(app)
        assert not replayed.collapsed


async def test_choices_persist_per_model_and_follow_model_switches(tmp_path, bodies):
    config = tmp_path / "config.toml"
    config.write_text("")
    app = _app(tmp_path, config)
    async with app.run_test():
        await app._dispatch_command("/effort low")
        await app._dispatch_command("/thinking hide")
        assert "Not saved" not in _note(app)
        other = new_session("other", None, endpoint=app._endpoint)
        await app._load_session(other)
        assert _brand(app) == "drove · other"
        await app._dispatch_command("/thinking off")
        await _reply(app)
        await app._load_session(new_session("m", None, endpoint=app._endpoint))
        assert _brand(app) == "drove · m · effort low"
        await _reply(app)
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert bodies[1]["reasoning_effort"] == "low"

    saved = load_config(config)
    assert saved.tui_reasoning == {"m": {"effort": "low"}, "other": {"thinking": False}}
    assert saved.tui_thinking_display == "hide"

    restored = _app(tmp_path, config, model="other")
    async with restored.run_test():
        assert restored._thinking_display == "hide"
        assert _brand(restored) == "drove · other · thinking off"
        await restored._dispatch_command("/thinking on")
    assert load_config(config).tui_reasoning == {"m": {"effort": "low"}}


async def test_choices_without_a_config_file_apply_for_this_run(tmp_path, bodies):
    app = _app(tmp_path)
    async with app.run_test():
        await app._dispatch_command("/effort medium")
        assert "Not saved: no config file was supplied." in _note(app)
        await _reply(app)
    assert bodies[0]["reasoning_effort"] == "medium"


async def test_model_picker_switch_applies_the_new_models_choices(tmp_path, bodies):
    app = _app(tmp_path)
    app._reasoning = {"b": {"effort": "high"}}
    with patch("drove.tui.fetch_models_async", return_value=[ChatModel("m"), ChatModel("b")]):
        async with app.run_test() as pilot:
            await app._dispatch_command("/effort low")
            worker = app.run_worker(app._dispatch_command("/model"))
            await pilot.pause()
            await pilot.press("down", "enter")
            await worker.wait()
            assert app._model == "b"
            assert _brand(app) == "drove · b · effort high"
            assert "Reasoning effort: high" in app._details_text()
            await _reply(app)
    assert bodies[0]["model"] == "b"
    assert bodies[0]["reasoning_effort"] == "high"


@pytest.mark.parametrize("size", [(44, 20), (80, 24)])
async def test_long_header_keeps_controls_visible(tmp_path, size):
    app = ChatApp(
        "http://localhost:8080",
        "org/a-long-model-name:Q4_K_M",
        tmp_path,
        None,
        skip_permissions=True,
    )
    async with app.run_test(size=size) as pilot:
        await app._dispatch_command("/effort medium")
        await app._dispatch_command("/thinking off")
        await pilot.pause()
        assert "effort medium · thinking off" in app._brand_text()
        for selector in ("#brand", "#chat-details", "#new-chat"):
            control = app.query_one(selector)
            assert control.region.area > 0, selector
            assert app.screen.region.contains_region(control.region), selector


async def test_autocomplete_lists_the_new_commands_literally(tmp_path):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        app.query_one(ChatInput).load_text("/eff")
        await pilot.pause()
        options = app.query_one("#autocomplete", OptionList)
        assert options.option_count == 1
        assert "/effort [low|medium|high|off]" in options.render_line(0).text
