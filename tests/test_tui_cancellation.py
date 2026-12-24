"""Generation cancellation, queued prompts, tool stopping, and quit settlement."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from drove import tools as tools_module
from drove.sessions import load_session, new_session
from drove.tools import ToolStopped
from drove.tui import (
    GoChat,
    InlineToolApproval,
    SessionPicker,
)
from tests.chat_helpers import (
    answer,
    idle,
    messages,
    notes,
    open_dialog,
    shutdown_chat,
    submit,
    toasts,
    tools,
    until,
)


@asynccontextmanager
async def open_chat(tmp_path: Path, **kwargs) -> AsyncIterator[GoChat]:
    chat = GoChat("http://localhost:8080", "test-model", tmp_path, None, **kwargs)
    await chat.start()
    await idle(chat)
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


async def test_escape_stops_stream_and_saves_partial(tmp_path, monkeypatch):
    streamed = asyncio.Event()
    closed = asyncio.Event()

    async def stream(history):
        try:
            yield {"kind": "content", "chunk": "partial reply"}
            streamed.set()
            await asyncio.Event().wait()
        finally:
            closed.set()

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(streamed.wait(), 2)
        await chat.handle({"Kind": "stop"})
        await asyncio.wait_for(closed.wait(), 2)
        await idle(chat)
        assert chat.is_running
        assert not chat.is_generating
        assert chat._history[-1] == {
            "role": "assistant",
            "content": "partial reply",
            "stopped": True,
        }
        saved = json.loads(next(tmp_path.rglob("*.json")).read_text())
        assert saved["messages"] == chat._history
        assert {"Kind": "focus", "Value": ""} in chat.frame()["Events"]


async def test_idle_escape_does_not_quit(tmp_path):
    async with open_chat(tmp_path) as chat:
        await chat.handle({"Kind": "stop"})
        assert chat.is_running


@pytest.mark.parametrize("kind", ["empty", "thinking", "tool_call"])
async def test_stop_retains_draft_and_discards_incomplete_tools(tmp_path, monkeypatch, kind):
    ready = asyncio.Event()
    closed = asyncio.Event()
    executed = []

    async def stream(history):
        try:
            if kind == "thinking":
                yield {"kind": "thinking", "chunk": "partial thought"}
            elif kind == "tool_call":
                yield {
                    "kind": "tool_call",
                    "index": 0,
                    "id": "c1",
                    "name": "read_file",
                    "arguments": "{",
                }
            ready.set()
            await asyncio.Event().wait()
        finally:
            closed.set()

    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: executed.append(args))
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "stop"})
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert closed.is_set()
        record = chat._history[-1]
        assert record["stopped"] is True
        assert "tool_calls" not in record
        assert record["content"] == ""
        if kind == "thinking":
            assert record["thinking"] == "partial thought"
        assert not executed
        bubble = messages(chat)[-1]
        assert bubble._stopped
        assistant_entry = [e for e in chat.frame()["Entries"] if e["Role"] == "assistant"][-1]
        assert assistant_entry["Stopped"] is True


async def test_stopped_reply_replays_and_next_reply_succeeds(tmp_path, monkeypatch):
    ready = asyncio.Event()
    requests = []

    async def stream(history):
        requests.append(list(history))
        yield {"kind": "content", "chunk": "first" if len(requests) == 1 else "second"}
        if len(requests) == 1:
            ready.set()
            await asyncio.Event().wait()

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "one"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        await submit(chat, "two")
        assert [m["content"] for m in chat._history] == ["one", "first", "two", "second"]
        saved = load_session(next(tmp_path.rglob("*.json")))

    async with open_chat(tmp_path, resume_session=saved) as resumed:
        assistants = messages(resumed, "assistant")
        assert [m._stopped for m in assistants] == [True, False]
        assert [m.source_text for m in assistants] == ["first", "second"]
        entries = [e for e in resumed.frame()["Entries"] if e["Role"] == "assistant"]
        assert [e["Stopped"] for e in entries] == [True, False]


async def test_real_http_stream_closes_and_omits_local_metadata(tmp_path, monkeypatch):
    ready, closed = asyncio.Event(), asyncio.Event()
    payloads = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            ready.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    def response(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, stream=Body())

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(response), **kwargs),
    )
    async with open_chat(tmp_path) as chat:
        chat._history.append({"role": "assistant", "content": "old", "stopped": True})
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert closed.is_set()
        assert payloads[0]["messages"][0] == {"role": "assistant", "content": "old"}
        assert all("stopped" not in msg for msg in payloads[0]["messages"])


async def test_explicit_quit_action_closes_controller(tmp_path):
    async with open_chat(tmp_path) as chat:
        await chat.handle({"Kind": "quit"})
        assert not chat.is_running


async def test_escape_session_picker_closes_without_quitting(tmp_path):
    async with open_chat(tmp_path) as chat:
        chat._open_dialog(SessionPicker([]))
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "sessions"
        # A stop event while a dialog is open never closes the app or bypasses the dialog.
        await chat.handle({"Kind": "stop"})
        assert chat.is_running and chat.dialogs
        frame = await answer(chat, dialog, "")
        assert chat.is_running
        assert frame["Dialog"] is None


async def test_dialog_escape_denies_without_stopping_turn(tmp_path, monkeypatch):
    requests, executed = [], []
    monkeypatch.setattr("drove.config.load_config", lambda _: SimpleNamespace(allowed_tools=[]))
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: executed.append(args))

    async def stream(history):
        requests.append(list(history))
        if len(requests) == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "c1",
                "name": "shell_execute",
                "arguments": "{}",
            }
        else:
            yield {"kind": "content", "chunk": "denied"}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        dialog = await open_dialog(chat, "tool", "approval")
        await answer(chat, dialog, "")
        assert not executed
        assert len(requests) == 2
        assert requests[1][-1]["content"] == "Error: Tool execution denied by user."
        assert all(not msg.get("stopped") for msg in chat._history)


async def test_cancelled_dialog_wait_dismisses_owned_dialog(tmp_path):
    async with open_chat(tmp_path) as chat:
        waiter = asyncio.create_task(chat.push_screen_wait(InlineToolApproval("tool", "args")))
        await until(lambda: chat.dialogs)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert not chat.dialogs
        assert chat.frame()["Dialog"] is None
        assert chat.is_running


async def test_stop_waits_for_running_tool_and_pairs_remaining_calls(tmp_path, monkeypatch):
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    executed, requests = [], []

    def execute(name, args, on_output=None, **kwargs):
        executed.append(name)
        loop.call_soon_threadsafe(started.set)
        assert release.wait(3)
        return "real tool result"

    async def stream(history):
        requests.append(list(history))
        # The shell call cannot join the read, so it is still waiting at the stop.
        for idx, name in enumerate(("read_file", "shell_execute")):
            yield {
                "kind": "tool_call",
                "index": idx,
                "id": f"c{idx}",
                "name": name,
                "arguments": "{}",
            }

    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        try:
            await chat.handle({"Kind": "submit", "Value": "tool"})
            await asyncio.wait_for(started.wait(), 2)
            await chat.handle({"Kind": "stop"})
            await chat.handle({"Kind": "stop"})
            assert chat.is_generating
            assert "waiting for running tool" in chat.frame()["Status"]
            await chat.handle({"Kind": "submit", "Value": "queued"})
            assert len(chat._queue) == 1
        finally:
            release.set()
        await idle(chat)
        assert executed == ["read_file"]
        assert len(requests) == 1
        assert chat._history[1]["stopped"]
        assert [m["tool_call_id"] for m in chat._history if m["role"] == "tool"] == ["c0", "c1"]
        assert chat._history[2]["content"] == "real tool result"
        assert "not executed" in chat._history[3]["content"]
        assert chat._queue_paused
        assert chat._turn is None
        saved = load_session(next(tmp_path.rglob("*.json")))
        assert saved.messages == chat._history


async def test_escape_stops_a_running_shell_command(tmp_path, monkeypatch):
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    stops = []

    def execute(name, args, on_output=None, *, context):
        stops.append(context.stop)
        loop.call_soon_threadsafe(started.set)
        # Stands in for a long script: only the stop signal ends it.
        assert context.stop.wait(3)
        return ToolStopped("Error: the user stopped the command.")

    async def stream(history):
        yield {
            "kind": "tool_call",
            "index": 0,
            "id": "c1",
            "name": "shell_execute",
            "arguments": '{"command": "sleep 30"}',
        }

    monkeypatch.setattr("drove.tui.execute_tool", execute)
    background = []
    monkeypatch.setattr(
        "drove.tui.app.stop_background_tasks", lambda **kw: background.append(kw) or 0
    )
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        chat._allow_all = True
        try:
            await chat.handle({"Kind": "submit", "Value": "run it"})
            await asyncio.wait_for(started.wait(), 2)
            await chat.handle({"Kind": "stop"})
            await idle(chat)
        finally:
            for stop in stops:
                stop.set()
        assert stops[0].is_set()
        assert background  # background commands are stopped with the reply
        assert chat._history[1]["stopped"]
        assert chat._history[2]["content"] == "Error: the user stopped the command."
        entry = tools(chat)[-1]
        assert entry.state == "interrupted"
        assert "shell_execute stopped" in entry._title_text()


def start_background(cwd, owner=None):
    result = tools_module._start_background("sleep 30", 60, cwd, owner)
    return result.rsplit(" ", 1)[1]


@pytest.fixture
def background(monkeypatch):
    monkeypatch.setattr(tools_module, "_background_tasks", {})
    yield
    tools_module.stop_background_tasks(wait=True)


async def test_idle_escape_twice_quickly_stops_background_commands(tmp_path, background):
    async with open_chat(tmp_path) as chat:
        ids = {start_background(tmp_path), start_background(tmp_path)}
        await chat.handle({"Kind": "stop"})
        chat._last_stop_at -= 60  # a slow second press is another first one
        await chat.handle({"Kind": "stop"})
        assert ids <= tools_module.running_background_tasks()
        assert all("2 background commands still running" in t for t in toasts(chat.frame()))
        await chat.handle({"Kind": "stop"})
        assert not ids & tools_module.running_background_tasks()
        assert toasts(chat.frame()) == ["Stopped 2 background commands"]
        await chat.handle({"Kind": "stop"})  # none left: nothing to say
        assert toasts(chat.frame()) == []
        assert chat.is_running


async def test_escape_spares_earlier_background_commands(tmp_path, monkeypatch, background):
    ready = asyncio.Event()

    async def stream(history):
        ready.set()
        await asyncio.Event().wait()
        yield {}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        server = start_background(tmp_path)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(ready.wait(), 2)
        mine = start_background(tmp_path)
        await chat.handle({"Kind": "stop"})
        running = tools_module.running_background_tasks()
        assert server in running and mine not in running
        assert "1 background command still running" in toasts(chat.frame())[0]
        await idle(chat)
        await chat.handle({"Kind": "stop"})
        assert server not in tools_module.running_background_tasks()


async def test_escape_during_a_wait_keeps_the_awaited_command(tmp_path, monkeypatch, background):
    requests = []

    def call(name, **arguments):
        arguments = json.dumps(arguments)
        return {"kind": "tool_call", "index": 0, "id": "c1", "name": name, "arguments": arguments}

    async def stream(history):
        requests.append(history[-1]["content"])
        if len(requests) <= 2:
            yield call("shell_execute", command="sleep 30", background=True)
        elif len(requests) == 3:
            task_id = tools_module.launched_task(requests[2])
            yield call("check_background_task", task_id=task_id, wait=60)
        elif len(requests) == 4:
            task_id = tools_module.launched_task(requests[2])
            yield call("check_background_task", task_id=task_id)
        else:
            yield {"kind": "content", "chunk": "still building"}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        chat._allow_all = True
        await chat.handle({"Kind": "submit", "Value": "build it"})
        async with asyncio.timeout(5):
            while not (chat._turn and chat._turn.awaited_tasks()):
                await asyncio.sleep(0.01)
        other, build = (tools_module.launched_task(r) for r in requests[1:3])
        assert tools_module.running_background_tasks() == {other, build}
        await chat.handle({"Kind": "stop"})
        assert tools_module.running_background_tasks() == {build}
        [toast] = toasts(chat.frame())
        assert toast.startswith("Stopped waiting · 1 background command still running")
        await idle(chat)  # the turn is over
        assert chat._history[-1]["content"].endswith(f"task {build}, which was still running.")

        chat._last_stop_at -= 60
        await chat.handle({"Kind": "submit", "Value": "how is it going?"})
        await idle(chat)
        assert f"Task {build} status: running" in requests[-1]
        # The next turn did not start it, so one press spares it and two do not.
        await chat.handle({"Kind": "stop"})
        assert build in tools_module.running_background_tasks()
        await chat.handle({"Kind": "stop"})
        assert not tools_module.running_background_tasks()


async def test_escape_twice_during_a_wait_stops_the_awaited_command(
    tmp_path, monkeypatch, background
):
    async def stream(history):
        yield {
            "kind": "tool_call",
            "index": 0,
            "id": "c1",
            "name": "check_background_task",
            "arguments": json.dumps({"task_id": task_id, "wait": 60}),
        }

    async with open_chat(tmp_path) as chat:
        task_id = start_background(tmp_path, chat._session.id)
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "wait for it"})
        async with asyncio.timeout(5):
            while not (chat._turn and chat._turn.awaited_tasks()):
                await asyncio.sleep(0.01)
        await chat.handle({"Kind": "stop"})
        await chat.handle({"Kind": "stop"})
        assert task_id not in tools_module.running_background_tasks()
        await idle(chat)


async def test_new_chat_cannot_read_another_chats_job(tmp_path, monkeypatch, background):
    async def stream(history):
        if history[-1]["role"] == "tool":
            yield {"kind": "content", "chunk": "done"}
            return
        if history[-1]["content"] == "start":
            name, args = "shell_execute", {"command": "echo private; sleep 30", "background": True}
        else:
            name, args = "check_background_task", {"task_id": task_id, "wait": 0.1}
        yield dict(kind="tool_call", index=0, id="c1", name=name, arguments=json.dumps(args))

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        chat._allow_all = True
        await submit(chat, "start")
        task_id = tools_module.launched_task(chat._history[-2]["content"])
        assert task_id in tools_module.running_background_tasks()
        await until(lambda: tools_module._background_tasks[task_id].get("tail"))
        await submit(chat, "check")
        assert "Latest output:\nprivate" in chat._history[-2]["content"]
        await submit(chat, "/new")
        await submit(chat, "check")
        result = chat._history[-2]["content"]
        assert "not found" in result and "private" not in result


async def test_escape_before_background_registration_cancels_launch(
    tmp_path, monkeypatch, background
):
    resolving = threading.Event()
    release = threading.Event()

    def resolve(args, context):
        resolving.set()
        assert release.wait(5)
        return tmp_path

    async def stream(history):
        yield {
            "kind": "tool_call",
            "index": 0,
            "id": "c1",
            "name": "shell_execute",
            "arguments": json.dumps({"command": "sleep 30", "background": True}),
        }

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(tools_module, "_resolve_workdir", resolve)
        monkeypatch.setattr(chat, "_stream_chat", stream)
        chat._allow_all = True
        await chat.handle({"Kind": "submit", "Value": "start"})
        try:
            await until(resolving.is_set)
            await chat.handle({"Kind": "stop"})
            await asyncio.sleep(0)
        finally:
            release.set()
        await idle(chat)
        assert not tools_module._background_tasks
        assert "before it started" in chat._history[-1]["content"]


async def test_queue_is_visible_removable_and_resumes_fifo(tmp_path, monkeypatch):
    ready = asyncio.Event()
    requests = []

    async def stream(history):
        requests.append(history[-1]["content"])
        yield {"kind": "content", "chunk": "reply"}
        if len(requests) == 1:
            ready.set()
            await asyncio.Event().wait()

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "first"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "submit", "Value": "duplicate"})
        await chat.handle({"Kind": "submit", "Value": "duplicate"})
        await chat.handle({"Kind": "submit", "Value": "last"})
        queued = [e for e in chat.frame()["Entries"] if e["Role"] == "queue"]
        assert [q["Body"] for q in queued] == ["duplicate", "duplicate", "last"]
        assert len(chat._history) == 1
        await chat.handle({"Kind": "cancel-queue", "ID": queued[1]["ID"]})
        assert [q.id for q in chat._queue] == [1, 3]
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert requests == ["first"]
        await chat.handle({"Kind": "submit", "Value": "after stop"})
        assert requests == ["first"]
        await chat.handle({"Kind": "resume"})
        await idle(chat)
        assert requests == ["first", "duplicate", "last", "after stop"]
        assert not chat._queue
        assert not any(e["Role"] == "queue" for e in chat._entries())
        assert [m["content"] for m in chat._history if m["role"] == "user"] == requests


async def test_takeback_restores_last_queued_prompt_to_draft(tmp_path, monkeypatch):
    ready, release = asyncio.Event(), asyncio.Event()
    requests = []

    async def stream(history):
        requests.append(history[-1]["content"])
        if len(requests) == 1:
            ready.set()
            await release.wait()
        yield {"kind": "content", "chunk": "reply"}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "first"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "submit", "Value": "keep this"})
        await chat.handle({"Kind": "submit", "Value": "//escaped"})
        await chat.handle({"Kind": "takeback"})
        frame = chat.frame()
        assert {"Kind": "draft", "Value": "//escaped"} in frame["Events"]
        assert [q.text for q in chat._queue] == ["keep this"]
        release.set()
        await idle(chat)
        assert requests == ["first", "keep this"]


async def test_queue_drains_after_success_and_busy_session_changes_are_rejected(
    tmp_path, monkeypatch
):
    ready, release = asyncio.Event(), asyncio.Event()
    requests = []

    async def stream(history):
        requests.append(history[-1]["content"])
        if len(requests) == 1:
            ready.set()
            await release.wait()
        yield {"kind": "content", "chunk": "reply"}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "first"})
        await asyncio.wait_for(ready.wait(), 2)
        original = chat._session
        for idx, cmd in enumerate(("/new", "/clear", "/sessions"), start=1):
            await chat.handle({"Kind": "submit", "Value": cmd})
            await until(lambda count=idx: len(notes(chat)) == count)
        assert chat._session is original
        # Two sequential submissions must not cancel or overwrite one another.
        await chat.handle({"Kind": "submit", "Value": "second"})
        await chat.handle({"Kind": "submit", "Value": "third"})
        release.set()
        await idle(chat)
        assert requests == ["first", "second", "third"]
        assert not any(e["Role"] == "queue" for e in chat._entries())


async def test_save_snapshots_draft_without_duplicate_assistant(tmp_path, monkeypatch):
    ready, release = asyncio.Event(), asyncio.Event()

    async def stream(history):
        yield {"kind": "content", "chunk": "partial"}
        ready.set()
        await release.wait()
        yield {"kind": "content", "chunk": " complete"}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "submit", "Value": "/save"})
        await until(lambda: any("Session saved" in n for n in notes(chat)))
        saved = load_session(next(tmp_path.rglob("*.json")))
        assert saved.messages[-1]["content"] == "partial"
        release.set()
        await idle(chat)
        assert len(chat._history) == 2
        assert (
            load_session(next(tmp_path.rglob("*.json"))).messages[-1]["content"]
            == "partial complete"
        )


async def test_save_error_does_not_leave_busy_or_drain_queue(tmp_path, monkeypatch):
    ready = asyncio.Event()

    async def stream(history):
        yield {"kind": "content", "chunk": "partial"}
        ready.set()
        await asyncio.Event().wait()

    def fail_save(*args):
        raise OSError("disk full")

    monkeypatch.setattr("drove.tui.save_session", fail_save)
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "submit", "Value": "queued"})
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert chat._history[-1]["content"] == "partial"
        assert chat._queue_paused and len(chat._queue) == 1
        assert any("Could not save" in m.source_text for m in messages(chat, "error"))
        assert {"Kind": "focus", "Value": ""} in chat.frame()["Events"]


async def test_session_reset_clears_paused_queue_entries(tmp_path, monkeypatch):
    ready = asyncio.Event()

    async def stream(history):
        ready.set()
        await asyncio.Event().wait()
        yield {}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "submit", "Value": "queued"})
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        await chat._load_session(new_session("test-model"))
        assert not chat._queue
        assert not any(e["Role"] == "queue" for e in chat._entries())
        assert not chat._queue_paused
        # The message is handed back rather than lost.
        events = chat.frame()["Events"]
        assert [e["Value"] for e in events if e["Kind"] == "draft"] == ["queued"]


async def test_new_returns_every_queued_message_as_one_literal_draft(tmp_path):
    async with open_chat(tmp_path) as chat:
        for text in ("/tmp is full", "second"):
            chat._enqueue(text)
        chat._queue_paused = True
        frame = await submit(chat, "/new")
        drafts = [e["Value"] for e in frame["Events"] if e["Kind"] == "draft"]
        assert drafts == ["//tmp is full\n\nsecond"]
        assert not chat._queue


async def test_stop_before_worker_starts_finalizes_once(tmp_path, monkeypatch):
    called = []

    async def stream(history):
        called.append(True)
        yield {}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        chat._start_turn("hello")
        chat.action_stop_generation()
        chat.action_stop_generation()
        await idle(chat)
        assert not called
        assert len(chat._history) == 2
        assert chat._history[-1] == {"role": "assistant", "content": "", "stopped": True}
        assert any(m._stopped for m in messages(chat))
        assert load_session(next(tmp_path.rglob("*.json"))).messages == chat._history


async def test_escape_after_completion_does_not_append_stopped_draft(tmp_path, monkeypatch):
    async def stream(history):
        yield {"kind": "content", "chunk": "done"}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await submit(chat, "hello")
        await chat.handle({"Kind": "stop"})
        await chat.handle({"Kind": "stop"})
        assert len(chat._history) == 2
        assert "stopped" not in chat._history[-1]
        assert chat.is_running


async def test_stream_error_keeps_partial_and_pauses_queue(tmp_path, monkeypatch):
    ready, fail = asyncio.Event(), asyncio.Event()

    async def stream(history):
        yield {"kind": "content", "chunk": "partial"}
        ready.set()
        await fail.wait()
        raise RuntimeError("network error")

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "submit", "Value": "queued"})
        fail.set()
        await idle(chat)
        assert chat._history[-1]["content"] == "partial"
        assert len(chat._queue) == 1 and chat._queue_paused
        assert messages(chat, "error")
        assert load_session(next(tmp_path.rglob("*.json"))).messages == chat._history


async def test_stopping_owned_approval_pairs_tool_history(tmp_path, monkeypatch):
    executed = []
    monkeypatch.setattr("drove.config.load_config", lambda _: SimpleNamespace(allowed_tools=[]))
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: executed.append(args))

    async def stream(history):
        yield {
            "kind": "tool_call",
            "index": 0,
            "id": "c1",
            "name": "shell_execute",
            "arguments": "{}",
        }

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await open_dialog(chat, "hello", "approval")
        chat.action_stop_generation()
        await idle(chat)
        assert not chat.dialogs
        assert not executed
        assert chat._history[1]["stopped"]
        assert chat._history[2]["tool_call_id"] == "c1"
        assert "not executed" in chat._history[2]["content"]


async def test_explicit_save_error_during_generation_is_reported(tmp_path, monkeypatch):
    ready = asyncio.Event()

    async def stream(history):
        yield {"kind": "content", "chunk": "partial"}
        ready.set()
        await asyncio.Event().wait()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr("drove.tui.save_session", fail)
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "submit", "Value": "/save"})
        await until(lambda: any("Could not save" in n for n in notes(chat)))
        assert chat.is_running and chat.is_generating
        assert not any("Session saved" in n for n in notes(chat))
        await chat.handle({"Kind": "stop"})
        await idle(chat)


async def test_quit_settles_running_tool_before_exiting(tmp_path, monkeypatch):
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def execute(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(3)
        return "completed before quit"

    async def stream(history):
        yield {"kind": "tool_call", "index": 0, "id": "c1", "name": "read_file", "arguments": "{}"}

    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        try:
            await chat.handle({"Kind": "submit", "Value": "tool"})
            await asyncio.wait_for(started.wait(), 2)
            await chat.handle({"Kind": "quit"})
            assert chat.is_running and chat.is_generating
        finally:
            release.set()
        await idle(chat)
        assert not chat.is_running
        saved = load_session(next(tmp_path.rglob("*.json")))
        assert saved.messages[-1]["content"] == "completed before quit"


async def test_quit_closes_stream_and_saves_partial(tmp_path, monkeypatch):
    ready, closed = asyncio.Event(), asyncio.Event()

    async def stream(history):
        try:
            yield {"kind": "content", "chunk": "partial"}
            ready.set()
            await asyncio.Event().wait()
        finally:
            closed.set()

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(ready.wait(), 2)
        await chat.handle({"Kind": "quit"})
        await idle(chat)
        assert not chat.is_running
        assert closed.is_set()
        assert load_session(next(tmp_path.rglob("*.json"))).messages[-1]["content"] == "partial"


@pytest.mark.parametrize("reused_id", ["c1", "c2"])
async def test_stopped_tool_batch_pairs_reused_ids_in_saved_and_next_history(
    tmp_path, monkeypatch, reused_id
):
    requests = []
    monkeypatch.setattr("drove.config.load_config", lambda _: SimpleNamespace(allowed_tools=[]))
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "current result")

    async def stream(history):
        requests.append(list(history))
        if len(requests) == 1:
            if reused_id == "c2":
                yield {
                    "kind": "tool_call",
                    "index": 0,
                    "id": "c1",
                    "name": "read_file",
                    "arguments": "{}",
                }
            yield {
                "kind": "tool_call",
                "index": 1,
                "id": reused_id,
                "name": "shell_execute",
                "arguments": "{}",
            }
        else:
            yield {"kind": "content", "chunk": "next answer"}

    async with open_chat(tmp_path) as chat:
        chat._history.extend(
            [
                {"role": "user", "content": "earlier"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": reused_id,
                            "type": "function",
                            "function": {"name": "shell_execute", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": reused_id, "content": "earlier result"},
                {"role": "assistant", "content": "earlier answer"},
            ]
        )
        chat._session.messages = chat._history
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await open_dialog(chat, "current", "approval")
        chat.action_stop_generation()
        await idle(chat)
        saved = load_session(next(tmp_path.rglob("*.json"))).messages
        current_assistant = next(i for i, msg in enumerate(saved) if msg.get("stopped"))
        results = saved[current_assistant + 1 :]
        assert results[-1]["tool_call_id"] == reused_id
        assert "not executed because the reply was stopped" in results[-1]["content"]
        assert len(results) == (2 if reused_id == "c2" else 1)
        if reused_id == "c2":
            assert results[0]["content"] == "current result"
        assert saved[2]["content"] == "earlier result"
        await submit(chat, "next")
        assert requests[1][current_assistant + 1 : -1] == results
