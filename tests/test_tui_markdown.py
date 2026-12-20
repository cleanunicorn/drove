"""Chat transcript source preservation, HTTP/transport errors, speed metrics, and themes."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from drove.sessions import Session, load_session
from drove.theme import DROVE_THEME
from drove.tui import ChatApp, GoChat, Message, _http_error
from tests.chat_helpers import (
    answer,
    idle,
    messages,
    notes,
    open_dialog,
    shutdown_chat,
    submit,
    until,
)


@pytest.fixture
async def chat(tmp_path: Path) -> AsyncIterator[GoChat]:
    controller = GoChat("http://127.0.0.1:8080", "model", tmp_path / "sessions", None)
    await controller.start()
    await idle(controller)
    try:
        yield controller
    finally:
        await shutdown_chat(controller)


def assistant(chat: GoChat) -> Message:
    return messages(chat, "assistant")[-1]


async def test_stream_preserves_source_before_eof_and_matches_replay(chat, monkeypatch):
    waiting = asyncio.Event()
    release = asyncio.Event()
    source = "# Heading\n\n- first\n- second\n\n```python\na[i] = '[red]literal[/red]'  \n```\n"

    async def stream(self, history):
        yield {"kind": "thinking", "chunk": "a[i] [/x]"}
        for chunk in (
            "# Heading\n\n- first\n- second\n\n`",
            "``python\na[i] = '",
            "[red]literal[/red]'  \n```\n",
        ):
            yield {"kind": "content", "chunk": chunk}
        waiting.set()
        await release.wait()

    monkeypatch.setattr(ChatApp, "_stream_chat", stream)
    await chat.handle({"Kind": "submit", "Value": "explain a[i]"})
    await asyncio.wait_for(waiting.wait(), 5)
    bubble = assistant(chat)
    assert bubble.source_text == source
    assert bubble.thinking == "a[i] [/x]"
    live_entry = [e for e in chat.frame()["Entries"] if e["Role"] == "assistant"][-1]
    assert live_entry["Body"] == source
    assert live_entry["Thinking"] == "a[i] [/x]"
    assert live_entry["Active"] is True
    release.set()
    await idle(chat)

    saved = load_session(next(chat._sessions_dir.rglob("*.json")))
    assert saved.messages[-1]["content"] == source
    await chat._load_session(saved)
    replay = assistant(chat)
    assert replay.source_text == source
    assert replay.thinking == "a[i] [/x]"
    replayed_entry = [e for e in chat.frame()["Entries"] if e["Role"] == "assistant"][-1]
    assert replayed_entry["Body"] == source


@pytest.mark.parametrize("finish", ["error", "cancel"])
async def test_stream_cleanup_on_failure_or_cancellation(chat, monkeypatch, finish):
    waiting = asyncio.Event()
    release = asyncio.Event()

    async def stream(self, history):
        yield {"kind": "content", "chunk": "# Partial\n\n```python\na[i]"}
        waiting.set()
        await release.wait()
        raise httpx.ReadError("connection [lost]")

    monkeypatch.setattr(ChatApp, "_stream_chat", stream)
    await chat.handle({"Kind": "submit", "Value": "go"})
    await asyncio.wait_for(waiting.wait(), 5)
    if finish == "cancel":
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert chat._history[-1]["stopped"] is True
    else:
        release.set()
        await idle(chat)
        assert "connection [lost]" in messages(chat, "error")[-1].source_text
    bubble = assistant(chat)
    assert bubble.source_text.endswith("a[i]")
    assert not chat.is_generating


async def test_empty_assistant_and_thinking_only_response(chat, monkeypatch):
    async def stream(self, history):
        yield {"kind": "thinking", "chunk": "[bold]x[/bold] [/x]"}

    monkeypatch.setattr(ChatApp, "_stream_chat", stream)
    frame = await submit(chat, "think")
    bubble = assistant(chat)
    assert bubble.source_text == ""
    assert bubble.thinking == "[bold]x[/bold] [/x]"
    entry = [e for e in frame["Entries"] if e["Role"] == "assistant"][-1]
    assert entry["Body"] == ""
    assert entry["Thinking"] == "[bold]x[/bold] [/x]"


async def test_tool_loop_flushes_each_assistant_body(chat, monkeypatch):
    count = 0

    async def stream(self, history):
        nonlocal count
        count += 1
        if count == 1:
            yield {"kind": "content", "chunk": "# Before tool"}
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "id",
                "name": "read_file",
                "arguments": "{}",
            }
        else:
            yield {"kind": "content", "chunk": "# After tool"}

    monkeypatch.setattr(ChatApp, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "safe result")
    await submit(chat, "go")
    assert [b.source_text for b in messages(chat, "assistant")] == ["# Before tool", "# After tool"]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"detail":"Model [red]missing[/red]"}', "Model [red]missing[/red]"),
        (b'{"error":{"message":"Model load failed"}}', "Model load failed"),
        (b'{"error":"bad input"}', "bad input"),
        (b'{"message":"try later"}', "try later"),
        (b'{"detail":[{"secret":"hidden"}]}', None),
        (b'{"error":{"secret":"hidden"}}', None),
        (b"<html>hidden</html>", None),
        (b"[]", None),
        (b'"hidden"', None),
        (b"", None),
    ],
)
async def test_proxy_errors_show_message_not_envelope(chat, monkeypatch, body, expected):
    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(503, content=body))
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs)
    )
    await submit(chat, "go")
    error = messages(chat, "error")[-1].source_text
    assert "HTTP 503" in error and "drove server status" in error
    assert "hidden" not in error
    if expected:
        assert expected in error
    assert not chat.is_generating


@pytest.mark.parametrize(
    "detail",
    [
        "Model 'm' failed to start: it ran out of memory. Stop other loaded models.",
        "Model 'm' not found. Run 'drove models list' to see available models.",
        "invalid model config for 'm'. Fix it with 'drove models config m'.",
    ],
)
def test_http_error_keeps_the_proxys_own_next_step(detail):
    body = json.dumps({"detail": detail}).encode()
    assert _http_error(503, body) == f"Request failed (HTTP 503): {detail}"


@pytest.mark.parametrize("status", [401, 403, 404, 500])
def test_http_error_advice(status):
    error = _http_error(status, b"not json")
    assert "not json" not in error
    expected = (
        "API key" if status in (401, 403) else "models list" if status == 404 else "server status"
    )
    assert expected in error


@pytest.mark.parametrize(
    "exception",
    [httpx.ConnectError("raw transport"), httpx.ReadTimeout("raw timeout"), RuntimeError("")],
)
async def test_transport_errors_are_actionable(chat, monkeypatch, exception):
    async def stream(self, history):
        raise exception
        yield  # pragma: no cover

    monkeypatch.setattr(ChatApp, "_stream_chat", stream)
    chat._last_speed = 10
    await submit(chat, "go")
    error = messages(chat, "error")[-1].source_text
    assert "drove server status" in error
    assert "\n" not in error
    assert "raw transport" not in error and "raw timeout" not in error
    assert not chat.is_generating and chat._last_speed is None


@pytest.mark.parametrize("elapsed", [0, 2])
async def test_speed_is_received_chunk_rate_not_tokens(chat, monkeypatch, elapsed):
    clock = Mock(monotonic=Mock(side_effect=[10.0, 11.0, 11.0 + elapsed, 11.0 + elapsed]))
    monkeypatch.setattr("drove.tui.time", clock)

    async def stream(self, history):
        yield {"kind": "thinking", "chunk": "many tokens in one chunk"}
        yield {"kind": "content", "chunk": "several more words"}
        yield {"kind": "content", "chunk": "last"}

    monkeypatch.setattr(ChatApp, "_stream_chat", stream)
    await submit(chat, "go")
    status = chat._details_text()
    assert "tok/s" not in status
    if elapsed:
        assert chat._last_speed == 1.5
        assert "1.5 chunks/s (received)" in status
    else:
        assert chat._last_speed is None


@pytest.mark.parametrize("failure", ["load", "save", "none", "session"])
async def test_theme_feedback_matches_persistence(chat, monkeypatch, tmp_path, failure):
    chat._config_path = None if failure == "session" else tmp_path / "config.toml"
    if failure == "load":
        monkeypatch.setattr("drove.config.read_config_file", Mock(side_effect=OSError("denied")))
    elif failure == "save":
        monkeypatch.setattr("drove.config._write_config_file", Mock(side_effect=OSError("denied")))
    await submit(chat, "/theme textual-light")
    note = notes(chat)[-1]
    assert chat.theme == "textual-light"
    if failure in ("load", "save"):
        assert "Warning:" in note and "this session" in note
        assert "and saved" not in note
    elif failure == "session":
        assert "not saved" in note
    else:
        assert "and saved" in note
        assert 'tui_theme = "textual-light"' in chat._config_path.read_text()


async def test_replayed_message_preserves_original_source(chat):
    source = "# Stored\n\n```text\ntrailing  \n```\n"
    session = Session(
        "model",
        "saved",
        [{"role": "user", "content": "go"}, {"role": "assistant", "content": source}],
    )
    await chat._load_session(session)
    bubble = assistant(chat)
    assert bubble.source_text == source
    entry = [e for e in chat.frame()["Entries"] if e["Role"] == "assistant"][-1]
    assert entry["Body"] == source


async def test_tool_only_events_do_not_claim_content_throughput(chat, monkeypatch):
    count = 0

    async def stream(self, history):
        nonlocal count
        count += 1
        if count == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "id",
                "name": "read_file",
                "arguments": "{}",
            }

    monkeypatch.setattr(ChatApp, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "safe result")
    await submit(chat, "go")
    assert chat._last_speed is None
    assert "chunks/s" not in chat._details_text()


async def test_invalid_theme_retains_existing_selection(chat):
    original = chat.theme
    frame = await submit(chat, "/theme does-not-exist")
    assert chat.theme == original
    assert "Unknown theme" in notes(chat)[-1]
    assert {"Kind": "draft", "Value": "/theme does-not-exist"} in frame["Events"]


async def test_drove_is_default_across_terminal_apps(chat, tmp_path):
    from drove.cli.quant_picker import QuantPicker
    from drove.config import load_config
    from drove.observe_tui import ObserveApp

    chat._config_path = tmp_path / "config.toml"
    assert chat.theme == "drove"
    assert chat.frame()["Palettes"]["drove"]["Background"].lower() == "#11141a"
    await submit(chat, "/theme textual-light")
    await submit(chat, "/theme drove")
    saved = load_config(chat._config_path).tui_theme
    assert saved == "drove"
    reloaded = GoChat("http://127.0.0.1:8080", "model", tmp_path, None, theme=saved)
    try:
        assert reloaded.theme == "drove"
        assert reloaded.available_themes[reloaded.theme] == DROVE_THEME
    finally:
        await shutdown_chat(reloaded)
    for screen in (QuantPicker([], None), ObserveApp(tmp_path)):
        assert screen.current_theme == DROVE_THEME


async def test_theme_save_writes_only_theme(chat, monkeypatch, tmp_path):
    import tomllib

    chat._config_path = tmp_path / "config.toml"
    chat._config_path.write_text('listen_port = 7000\nunknown = "kept"\n')
    monkeypatch.setenv("DROVE_LISTEN_PORT", "9000")
    monkeypatch.setenv("DROVE_IDLE_TIMEOUT_SECONDS", "5")
    await chat.handle({"Kind": "command", "Value": "/theme textual-light"})
    await idle(chat)
    assert tomllib.loads(chat._config_path.read_text()) == {
        "listen_port": 7000,
        "unknown": "kept",
        "tui_theme": "textual-light",
    }


async def test_theme_picker_cancel_restores_theme_without_saving(chat, tmp_path):
    chat._config_path = tmp_path / "config.toml"
    original = chat.theme
    await chat.handle({"Kind": "command", "Value": "/theme"})
    await until(lambda: chat.dialogs)
    dialog = chat.frame()["Dialog"]
    assert dialog is not None and dialog["Kind"] == "theme"
    assert dialog["Value"] == original
    assert [row["ID"] for row in dialog["Rows"]] == sorted(chat.available_themes)
    assert [row["ID"] for row in dialog["Rows"] if row["Selected"]] == [original]
    frame = await answer(chat, dialog, "")
    assert frame["Dialog"] is None
    assert chat.theme == original
    assert not chat._config_path.exists()


async def test_theme_picker_selection_applies_and_saves_theme(chat, tmp_path):
    chat._config_path = tmp_path / "config.toml"
    themes = sorted(chat.available_themes)
    expected = themes[(themes.index(chat.theme) + 1) % len(themes)]
    dialog = await open_dialog(chat, "/theme", "theme")
    frame = await answer(chat, dialog, expected)
    assert frame["Dialog"] is None
    assert chat.theme == expected
    assert frame["Theme"] == expected
    assert "and saved" in notes(chat)[-1]
    assert f'tui_theme = "{expected}"' in chat._config_path.read_text()
