"""Both chat clients must finish saving an answered turn before exiting."""

import asyncio

import pytest

from drove.sessions import load_session
from drove.tui import ChatApp
from drove.tui.go_client import GoChat
from drove.tui.go_transport import _shutdown


async def start_reply(app, monkeypatch):
    async def stream(messages):
        yield {"kind": "content", "chunk": "completed reply"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    app._start_turn("question")
    # Hold the snapshot result independently of git and thread timings.
    snapshot = asyncio.get_running_loop().create_future()
    turn = app._turn
    turn.snapshot_task = snapshot
    async with asyncio.timeout(3):
        while not turn.committed:
            await asyncio.sleep(0.005)
    assert app._status_parts()[0] == "Saving conversation…"
    app._enqueue("queued")
    return snapshot


def check_saved(app, directory):
    [path] = directory.rglob("*.json")
    user, reply = load_session(path).messages
    assert user["content"] == "question" and user["snapshot"] == "a" * 40
    assert reply == {"role": "assistant", "content": "completed reply"}
    assert app._last_reply_outcome == "Ended"
    assert app._queue_paused and len(app._queue) == 1


@pytest.mark.parametrize("reason", ["quit", "disconnect", "stop"])
async def test_go_chat_saves_completed_reply_during_shutdown(tmp_path, monkeypatch, reason):
    app = GoChat("http://localhost:9000", "bench", tmp_path, None)
    with app._context():
        snapshot = await start_reply(app, monkeypatch)
        worker = app._generation_worker
        if reason == "disconnect":
            shutdown = asyncio.create_task(_shutdown(app))
            await asyncio.sleep(0)
        else:
            await app.handle({"Kind": reason})
        snapshot.set_result(("a" * 40, None))
        await asyncio.wait_for(worker, 3)
        if reason == "disconnect":
            await asyncio.wait_for(shutdown, 3)
        assert app.closed.is_set() == (reason != "stop")
        check_saved(app, tmp_path)


@pytest.mark.parametrize("key", ["ctrl+q", "escape"])
async def test_textual_saves_completed_reply_during_shutdown(tmp_path, monkeypatch, key):
    app = ChatApp("http://localhost:9000", "bench", tmp_path, None)
    async with app.run_test() as pilot:
        snapshot = await start_reply(app, monkeypatch)
        await pilot.press(key)
        snapshot.set_result(("a" * 40, None))
        async with asyncio.timeout(3):
            while app.is_generating:
                await pilot.pause()
        await pilot.pause()
        assert app.is_running == (key == "escape")
        check_saved(app, tmp_path)
