"""Client selection, private transport, and failure recovery for Go chat."""

import asyncio
import json
import os
import socket
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from drove import tools
from drove.chat_binary import BuildUnavailable
from drove.cli.main import app
from drove.tui.go_client import GoChat
from drove.tui.go_transport import ClientError, _drive, _receiver, _shutdown, binary_path


def test_go_picker_and_chat_share_a_single_resolved_client(monkeypatch, tmp_path):
    monkeypatch.setattr("drove.cli.main.sys", MagicMock())
    client = tmp_path / "drove-chat"
    with (
        patch("drove.chat_models.fetch_models", return_value=[]),
        patch("drove.tui.go_transport.binary_path", return_value=client) as resolve,
        patch("drove.tui.go_transport.pick_model", return_value="chosen") as picker,
        patch("drove.tui.go_transport.run_client") as run,
    ):
        result = CliRunner().invoke(app, ["chat"])
    assert result.exit_code == 0, result.output
    resolve.assert_called_once_with()
    assert picker.call_args.args[0] == client
    chat, binary = run.call_args.args
    assert binary == client and isinstance(chat, GoChat) and chat._model == "chosen"


def test_missing_go_toolchain_errors_with_install_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DROVE_CHAT_BIN", raising=False)
    monkeypatch.setattr("drove.tui.go_transport.sys", MagicMock())
    with patch(
        "drove.tui.go_transport.bundled_client", side_effect=BuildUnavailable("Missing Go.")
    ):
        result = CliRunner().invoke(app, ["chat", "model"])
    assert result.exit_code == 2
    assert "Missing Go." in result.output
    assert "make install-go" in result.output


def test_client_runtime_error_exits_nonzero(monkeypatch, tmp_path):
    with (
        patch("drove.tui.go_transport.binary_path", return_value=tmp_path / "drove-chat"),
        patch("drove.tui.go_transport.run_client", side_effect=ClientError("Client stopped.")),
    ):
        result = CliRunner().invoke(app, ["chat", "model"])
    assert result.exit_code == 1 and "Client stopped." in result.output


def test_standalone_client_and_absolute_override_take_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DROVE_CHAT_BIN", raising=False)
    standalone = tmp_path / ".local/bin/drove-chat"
    standalone.parent.mkdir(parents=True)
    override = tmp_path / "other"
    for path in (standalone, override):
        path.touch(mode=0o755)
    with patch("drove.tui.go_transport.bundled_client") as build:
        assert binary_path() == standalone
        monkeypatch.setenv("DROVE_CHAT_BIN", str(override))
        assert binary_path() == override
        build.assert_not_called()


@pytest.mark.parametrize("override", ["./fake", ""])
def test_relative_binary_override_is_rejected(monkeypatch, override):
    monkeypatch.setenv("DROVE_CHAT_BIN", override)
    result = CliRunner().invoke(app, ["chat", "model"])
    assert result.exit_code == 2
    assert "DROVE_CHAT_BIN" in result.output
    assert "Install Go 1.25+" not in result.output


def test_headless_task_bypasses_terminal_selection(monkeypatch):
    monkeypatch.setenv("DROVE_CHAT_BIN", "./fake")
    with patch("drove.cli.main._chat_headless") as runner:
        result = CliRunner().invoke(app, ["chat", "model", "-p", "hello"])
        assert result.exit_code == 0
        runner.assert_called_once()


async def test_bad_handshake_starts_no_jobs(tmp_path):
    chat = GoChat("http://localhost:9000", "test", tmp_path, None)
    reader = asyncio.StreamReader()
    reader.feed_data(b'{"Kind":"ready","Value":"1"}\n')
    with pytest.raises(ClientError, match="Incompatible"):
        await _drive(chat, reader, None, None)
    assert not chat.jobs and not chat.items


async def test_quit_waits_for_immediately_preceding_undo(tmp_path, monkeypatch):
    chat = GoChat("http://localhost:9000", "test", tmp_path, None)
    started, release = asyncio.Event(), asyncio.Event()

    async def restore(count):
        started.set()
        await release.wait()

    monkeypatch.setattr(chat, "_undo", restore)
    reader = asyncio.StreamReader()
    reader.feed_data(b'{"Kind":"submit","Value":"/undo"}\n{"Kind":"quit"}\n')
    async with asyncio.timeout(3):
        receiving = asyncio.create_task(_receiver(chat, reader))
        await started.wait()
        assert not chat.closed.is_set()
        release.set()
        await receiving
        assert chat.closed.is_set()
        assert chat._restore_task is None


async def test_stop_during_image_lookup_retains_unsent_draft(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x02" * 32)
    chat = GoChat("http://localhost:9000", "test", tmp_path, None)
    started, release = asyncio.Event(), asyncio.Event()

    async def fetch(*args):
        started.set()
        await release.wait()
        return []

    monkeypatch.setattr("drove.tui.fetch_models_async", fetch)
    reader = asyncio.StreamReader()
    reader.feed_data(b'{"Kind":"paste","Value":"photo.png","ID":"1"}\n')
    async with asyncio.timeout(3):
        receiving = asyncio.create_task(_receiver(chat, reader))
        await started.wait()
        assert {"Kind": "paste-result", "Value": "", "ID": "1"} in chat.events
        reader.feed_data(b'{"Kind":"submit","Value":"caption","ID":"2"}\n')
        # A burst of resize notifications must not block cancellation.
        reader.feed_data(b'{"Kind":"resize","Value":"120x32"}\n' * 100)
        reader.feed_data(b'{"Kind":"stop"}\n')
        while not chat.stop_count:
            await asyncio.sleep(0)
        release.set()
        while not any(e["Kind"] == "submitted" for e in chat.events):
            await asyncio.sleep(0)
        assert {"Kind": "draft", "Value": "caption"} in chat.events
        assert not chat._has_turns() and len(chat._attachments) == 1
        reader.feed_data(b'{"Kind":"quit"}\n')
        await receiving


async def test_client_disconnect_cancels_stream_and_saves_once(tmp_path, monkeypatch):
    chat = GoChat("http://localhost:9000", "test", tmp_path, None, api_key="private-api-key")
    stream_count = 0

    async def stream(messages):
        nonlocal stream_count
        stream_count += 1
        yield {"kind": "content", "chunk": "partial"}
        await asyncio.Event().wait()

    async def no_server():
        pass

    monkeypatch.setattr(chat, "_stream_chat", stream)
    monkeypatch.setattr(chat, "_refresh_context_length", no_server)

    parent, child = socket.socketpair()
    reader, writer = await asyncio.open_connection(sock=parent)
    rx, tx = await asyncio.open_connection(sock=child)
    task = asyncio.create_task(_drive(chat, reader, writer, None))
    try:
        async with asyncio.timeout(5):
            tx.write(b'{"Kind":"ready","Value":"2"}\n')
            initial = await rx.readline()
            assert b"private-api-key" not in initial
            assert json.loads(initial)["Version"] == 2
            tx.write(b'{"Kind":"submit","Value":"a question"}\n')
            while b"partial" not in await rx.readline():
                assert not rx.at_eof()
            tx.close()
            await tx.wait_closed()
            with pytest.raises((ClientError, ConnectionError)):
                await task
            await _shutdown(chat)
    finally:
        tx.close()
        writer.close()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert stream_count == 1
    assert all(t.done() for t in chat.jobs)
    assert chat._session.messages[-1]["content"] == "partial"
    assert chat._session.messages[-1]["stopped"]
    assert len(list(tmp_path.rglob("*.json"))) == 1


async def test_quitting_waits_until_background_commands_are_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_STOP_GRACE_SECONDS", 0.2)
    monkeypatch.setattr(tools, "_background_tasks", {})
    tools._start_background(
        "trap '' TERM; echo $$ > pid; while :; do sleep 0.02; done", 60, tmp_path, None
    )
    async with asyncio.timeout(5):
        while not (tmp_path / "pid").exists() or not (tmp_path / "pid").read_text().strip():
            await asyncio.sleep(0.02)
    chat = GoChat("http://localhost:9000", "test", tmp_path, None)
    await _shutdown(chat)
    assert chat.closed.is_set()
    with pytest.raises(ProcessLookupError):  # its worker reaped it
        os.kill(int((tmp_path / "pid").read_text()), 0)
