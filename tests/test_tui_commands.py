"""Slash command validation keeps drafts and supports literal slash-prefixed prompts."""

from unittest.mock import Mock

import pytest

from drove.tui import GoChat
from tests.chat_helpers import messages, notes, shutdown_chat, submit


@pytest.mark.parametrize(
    "draft",
    [
        "/tmp/example",
        "/new implementation plan",
        "/clear extra",
        "/continue extra",
        "/blocks invalid",
        "/blocks expand extra",
        "/save extra",
        "/sessions extra",
        "/model other",
        "/help extra",
        "/theme two names",
        "/theme does-not-exist",
        "/tips invalid",
        "/compact everything",
        "/compact tools now",
        "/autocompact maybe",
        "/autocompact 0",
        "/autocompact 1.5",
        "/autocompact 80",
        "/autocompact 0%",
        "/autocompact 101%",
        "/autocompact off 0.8",
        "/autocompact on 0.8 extra",
    ],
)
async def test_invalid_command_keeps_draft_and_current_conversation(tmp_path, monkeypatch, draft):
    chat = GoChat("http://localhost:8080", "m", tmp_path, None)
    previous = chat._session
    history = [{"role": "user", "content": "keep this conversation"}]
    chat._history = list(history)
    start = Mock()
    monkeypatch.setattr(chat, "_start_turn", start)
    try:
        frame = await submit(chat, draft)
        assert {"Kind": "draft", "Value": draft} in frame["Events"]
        assert chat._session is previous
        assert chat._history == history
        assert messages(chat)[-1].role == "system-note"
        start.assert_not_called()
    finally:
        await shutdown_chat(chat)


@pytest.mark.parametrize(
    "draft,expected",
    [
        ("//tmp/example", "/tmp/example"),
        ("//new plan", "/new plan"),
        ("///tmp", "//tmp"),
        ("//", "/"),
        ("//path\nsecond line", "/path\nsecond line"),
    ],
)
async def test_escaped_slash_is_sent_as_an_ordinary_message(tmp_path, monkeypatch, draft, expected):
    chat = GoChat("http://localhost:8080", "m", tmp_path, None)
    requests = []

    async def stream(msgs):
        requests.append([dict(message) for message in msgs])
        yield {"kind": "content", "chunk": "reply"}

    monkeypatch.setattr(chat, "_stream_chat", stream)
    try:
        original = chat._session
        frame = await submit(chat, draft)
        assert not any(event["Kind"] == "draft" for event in frame["Events"])
        assert chat._session is original
        assert requests[0][-1] == {"role": "user", "content": expected}
        assert chat._history[-1]["content"] == "reply"
    finally:
        await shutdown_chat(chat)


async def test_escaped_slash_joins_the_followup_queue(tmp_path):
    chat = GoChat("http://localhost:8080", "m", tmp_path, None)
    try:
        chat.is_generating = True
        await chat.handle({"Kind": "submit", "Value": "//new plan"})
        frame = chat.frame()
        assert not any(event["Kind"] == "draft" for event in frame["Events"])
        assert [prompt.text for prompt in chat._queue] == ["/new plan"]
        chat.is_generating = False
    finally:
        chat.is_generating = False
        await shutdown_chat(chat)


async def test_direct_command_dispatch_also_rejects_unexpected_arguments(tmp_path):
    chat = GoChat("http://localhost:8080", "m", tmp_path, None)
    try:
        original = chat._session
        await chat._dispatch_command("/new plan")
        assert chat._session is original
        assert "takes no arguments" in notes(chat)[-1]
    finally:
        await shutdown_chat(chat)
