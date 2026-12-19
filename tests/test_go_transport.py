"""Client selection, private transport, and failure recovery for native chat."""

import asyncio
import json
import socket
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from drove.cli.main import app
from drove.tui.go_client import GoChat
from drove.tui.go_transport import ClientError, _drive, _receiver, _shutdown


def test_select_go_needs_absolute_binary_and_never_implicitly_runs_python(monkeypatch):
    monkeypatch.setenv("DROVE_CHAT_BIN", "./fake")
    monkeypatch.setenv("DROVE_CHAT_UI", "go")
    with patch("drove.tui.ChatApp") as built_in:
        result = CliRunner().invoke(app, ["chat", "model"])
        assert result.exit_code == 2
        assert "DROVE_CHAT_BIN" in result.output
        built_in.assert_not_called()
        result = CliRunner().invoke(app, ["chat", "model", "--ui", "python"])
        assert result.exit_code == 0
        built_in.return_value.run.assert_called_once()


def test_headless_task_bypasses_terminal_selection(monkeypatch):
    monkeypatch.setenv("DROVE_CHAT_UI", "go")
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
    with chat._context():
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
    with chat._context():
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
    with chat._context():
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
