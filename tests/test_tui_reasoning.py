"""Chat reasoning controls: /effort, /thinking, thinking display, and per-model memory."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from drove.chat_models import ChatModel
from drove.config import load_config
from drove.sessions import load_session, new_session
from drove.tui.go_client import GoChat
from tests.chat_helpers import answer, idle, messages, notes, open_dialog, shutdown_chat, submit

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


@asynccontextmanager
async def _open_chat(
    tmp_path: Path, config: Path | None = None, model: str = "m"
) -> AsyncIterator[GoChat]:
    chat = GoChat("http://127.0.0.1:8080", model, tmp_path / "sessions", config)
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


async def test_default_request_body_is_unchanged(tmp_path: Path, bodies: list[dict[str, Any]]):
    async with _open_chat(tmp_path) as chat:
        await submit(chat, "hi")
    assert set(bodies[0]) == {"model", "messages", "stream", "stream_options", "tools"}


async def test_effort_changes_the_next_request_and_off_removes_it(
    tmp_path: Path, bodies: list[dict[str, Any]]
):
    async with _open_chat(tmp_path) as chat:
        await submit(chat, "/effort low")
        await submit(chat, "hi")
        await submit(chat, "/effort OFF")
        await submit(chat, "again")
    assert bodies[0]["reasoning_effort"] == "low"
    assert "chat_template_kwargs" not in bodies[0]
    assert "reasoning_effort" not in bodies[1]


async def test_thinking_off_asks_the_template_and_wins_over_effort(
    tmp_path: Path, bodies: list[dict[str, Any]]
):
    async with _open_chat(tmp_path) as chat:
        await submit(chat, "/effort high")
        await submit(chat, "/thinking off")
        assert "reply without thinking" in notes(chat)[-1]
        await submit(chat, "hi")
        await submit(chat, "/thinking on")
        await submit(chat, "again")
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in bodies[0]
    assert bodies[1]["reasoning_effort"] == "high"
    assert "chat_template_kwargs" not in bodies[1]


@pytest.mark.parametrize("draft", ["/effort extreme", "/effort low high", "/thinking maybe"])
async def test_invalid_reasoning_arguments_keep_the_draft(
    tmp_path: Path, bodies: list[dict[str, Any]], draft: str
):
    async with _open_chat(tmp_path) as chat:
        frame = await submit(chat, draft)
        assert {"Kind": "draft", "Value": draft} in frame["Events"]
        assert chat._reasoning == {}
        assert messages(chat)[-1].role == "system-note"
    assert bodies == []


async def test_commands_without_arguments_report_the_current_choice(tmp_path: Path):
    async with _open_chat(tmp_path) as chat:
        await submit(chat, "/effort")
        assert "Reasoning effort for m: off (not sent)" in notes(chat)[-1]
        await submit(chat, "/effort medium")
        await submit(chat, "/effort")
        assert "Reasoning effort for m: medium" in notes(chat)[-1]
        await submit(chat, "/thinking")
        assert "Thinking for m: on" in notes(chat)[-1] and "Display: fold" in notes(chat)[-1]


async def test_header_and_info_show_the_reasoning_choice(tmp_path: Path):
    async with _open_chat(tmp_path) as chat:
        initial = chat.frame()
        assert initial["Model"] == "m"
        assert initial["Reasoning"] == ""
        assert initial["Pane"]["reasoning"] == ""
        assert "Reasoning effort: Not set" in chat._details_text()

        await submit(chat, "/effort high")
        frame = await submit(chat, "/thinking off")
        assert frame["Model"] == "m"
        assert frame["Reasoning"] == "effort high · thinking off"
        assert frame["Pane"]["reasoning"] == "effort high · thinking off"
        details = chat._details_text()
        assert "Reasoning effort: high" in details
        assert "Reasoning effort: high (not sent while thinking is off)" in details
        assert "Thinking: off (enable_thinking=false) · display fold" in details


async def test_hidden_thinking_is_not_shown_but_still_saved(
    tmp_path: Path, bodies: list[dict[str, Any]]
):
    async with _open_chat(tmp_path) as chat:
        await submit(chat, "/thinking hide")
        frame = await submit(chat, "hi")
        assert frame["Thinking"] == "hide"
        saved = load_session(tmp_path / "sessions" / "m" / f"{chat._session.id}.json")
        assert saved.messages[-1]["thinking"] == "pondering"
        assert chat._history[-1]["thinking"] == "pondering"
        assert messages(chat, "assistant")[-1].thinking == "pondering"

        assert (await submit(chat, "/thinking show"))["Thinking"] == "show"
        assert (await submit(chat, "/thinking fold"))["Thinking"] == "fold"


async def test_show_display_expands_new_and_replayed_thinking(
    tmp_path: Path, bodies: list[dict[str, Any]]
):
    async with _open_chat(tmp_path) as chat:
        await submit(chat, "/thinking show")
        frame = await submit(chat, "hi")
        assert frame["Thinking"] == "show"
        assert messages(chat, "assistant")[-1]._thinking_display == "show"
        assert messages(chat, "assistant")[-1].thinking == "pondering"

        await chat._load_session(chat._session)
        await idle(chat)
        replayed = chat.frame()
        assert replayed["Thinking"] == "show"
        assert messages(chat, "assistant")[-1]._thinking_display == "show"
        assert messages(chat, "assistant")[-1].thinking == "pondering"
        assert any(
            e["Role"] == "assistant" and e["Thinking"] == "pondering" for e in replayed["Entries"]
        )


async def test_choices_persist_per_model_and_follow_model_switches(
    tmp_path: Path, bodies: list[dict[str, Any]]
):
    config = tmp_path / "config.toml"
    config.write_text("")
    async with _open_chat(tmp_path, config) as chat:
        await submit(chat, "/effort low")
        await submit(chat, "/thinking hide")
        assert "Not saved" not in notes(chat)[-1]
        other = new_session("other", None, endpoint=chat._endpoint)
        await chat._load_session(other)
        await idle(chat)
        frame = chat.frame()
        assert frame["Model"] == "other" and frame["Reasoning"] == ""
        await submit(chat, "/thinking off")
        await submit(chat, "hi")
        await chat._load_session(new_session("m", None, endpoint=chat._endpoint))
        await idle(chat)
        frame = chat.frame()
        assert frame["Model"] == "m" and frame["Reasoning"] == "effort low"
        await submit(chat, "hi")
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert bodies[1]["reasoning_effort"] == "low"

    saved = load_config(config)
    assert saved.tui_reasoning == {"m": {"effort": "low"}, "other": {"thinking": False}}
    assert saved.tui_thinking_display == "hide"

    async with _open_chat(tmp_path, config, model="other") as restored:
        frame = restored.frame()
        assert restored._thinking_display == "hide" and frame["Thinking"] == "hide"
        assert frame["Model"] == "other" and frame["Reasoning"] == "thinking off"
        await submit(restored, "/thinking on")
    assert load_config(config).tui_reasoning == {"m": {"effort": "low"}}


async def test_choices_without_a_config_file_apply_for_this_run(
    tmp_path: Path, bodies: list[dict[str, Any]]
):
    async with _open_chat(tmp_path) as chat:
        await submit(chat, "/effort medium")
        assert "Not saved: no config file was supplied." in notes(chat)[-1]
        await submit(chat, "hi")
    assert bodies[0]["reasoning_effort"] == "medium"


async def test_model_picker_switch_applies_the_new_models_choices(
    tmp_path: Path, bodies: list[dict[str, Any]]
):
    with patch("drove.tui.fetch_models_async", return_value=[ChatModel("m"), ChatModel("b")]):
        async with _open_chat(tmp_path) as chat:
            chat._reasoning = {"b": {"effort": "high"}}
            await submit(chat, "/effort low")
            dialog = await open_dialog(chat, "/model", "model")
            frame = await answer(chat, dialog, "b")
            assert chat._model == "b"
            assert frame["Model"] == "b" and frame["Reasoning"] == "effort high"
            assert "Reasoning effort: high" in chat._details_text()
            await submit(chat, "hi")
    assert bodies[0]["model"] == "b"
    assert bodies[0]["reasoning_effort"] == "high"


async def test_autocomplete_lists_the_new_commands_literally(tmp_path: Path):
    async with _open_chat(tmp_path) as chat:
        commands = {cmd["Name"]: cmd["Description"] for cmd in chat.frame()["Commands"]}
        assert "/effort [low|medium|high|off]" in commands["/effort"]
        assert "/thinking [on|off|show|fold|hide]" in commands["/thinking"]
