"""drove chat /undo and /diff: per-turn file snapshots, conversation rewind, and refusals."""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event

import httpx
import pytest

import drove.tui.app as app_module
from drove.sessions import load_session
from drove.tui import GoChat
from drove.tui.stream import ContextOverflowError, stream_chat_events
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


@pytest.fixture(autouse=True)
def _contained_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep git from discovering a repository above the test directory (/tmp may hold one)."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    for key in list(os.environ):
        if key.startswith("GIT_") and key != "GIT_CEILING_DIRECTORIES":
            monkeypatch.delenv(key)


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "work"
    path.mkdir()
    (path / "a.txt").write_text("old\n")
    monkeypatch.chdir(path)
    return path


@asynccontextmanager
async def open_chat(tmp_path: Path, **kwargs) -> AsyncIterator[GoChat]:
    kwargs.setdefault("snapshots_dir", tmp_path / "snapshots")
    chat = GoChat(
        "http://localhost:8080",
        "test-model",
        tmp_path / "sessions",
        None,
        skip_permissions=True,
        **kwargs,
    )
    await chat.start()
    await idle(chat)
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


def writes(requests: list, path: str = "a.txt", content: str = "new\n"):
    """A model that writes one file, then answers."""

    async def stream(history):
        requests.append([dict(m) for m in history])
        if history[-1]["role"] == "user" and not history[-1].get("automated_check"):
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": f"c{len(requests)}",
                "name": "write_file",
                "arguments": json.dumps({"path": path, "content": content}),
            }
        else:
            yield {"kind": "content", "chunk": "Done"}

    return stream


async def test_undo_restores_files_rewinds_conversation_and_refills_composer(
    tmp_path, work, monkeypatch
):
    requests: list = []
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes(requests))
        await submit(chat, "please edit a.txt")
        assert (work / "a.txt").read_text() == "new\n"
        user = next(m for m in chat._history if m["role"] == "user")
        assert len(user["snapshot"]) == 40
        saved = load_session(
            tmp_path / "sessions" / "test-model" / f"{chat._session.id}.json"
        ).messages
        assert saved[0]["snapshot"] == user["snapshot"]

        frame = await submit(chat, "/undo")

        assert (work / "a.txt").read_text() == "old\n"
        assert chat._history == []
        assert chat._session.messages == []
        assert {"Kind": "draft", "Value": "please edit a.txt"} in frame["Events"]
        assert "Rewound your last message" in notes(chat)[-1]
        assert "restored 1 file" in notes(chat)[-1]
        on_disk = load_session(tmp_path / "sessions" / "test-model" / f"{chat._session.id}.json")
        assert on_disk.messages == []


async def test_undo_removes_created_files_and_rewinds_n_turns(tmp_path, work, monkeypatch):
    requests: list = []
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes(requests, "a.txt", "first\n"))
        await submit(chat, "one")
        monkeypatch.setattr(chat, "_stream_chat", writes(requests, "made/b.txt", "b\n"))
        await submit(chat, "two")
        assert (work / "made" / "b.txt").exists()

        frame = await submit(chat, "/undo 2")

        assert (work / "a.txt").read_text() == "old\n"
        assert not (work / "made").exists()
        assert [m for m in chat._history if m["role"] == "user"] == []
        assert {"Kind": "draft", "Value": "one"} in frame["Events"]


async def test_undo_one_turn_keeps_the_earlier_turn(tmp_path, work, monkeypatch):
    requests: list = []
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes(requests, "a.txt", "first\n"))
        await submit(chat, "one")
        monkeypatch.setattr(chat, "_stream_chat", writes(requests, "a.txt", "second\n"))
        await submit(chat, "two")

        frame = await submit(chat, "/undo")

        assert (work / "a.txt").read_text() == "first\n"
        assert [
            m["content"]
            for m in chat._history
            if m["role"] == "user" and not m.get("automated_check")
        ] == ["one"]
        assert chat._history[-1]["content"] == "Done"
        assert {"Kind": "draft", "Value": "two"} in frame["Events"]


async def test_diff_shows_changes_since_last_message_and_all(tmp_path, work, monkeypatch):
    requests: list = []
    async with open_chat(tmp_path) as chat:
        await submit(chat, "/diff")
        assert "No file snapshot" in notes(chat)[-1]

        monkeypatch.setattr(chat, "_stream_chat", writes(requests, "a.txt", "first\n"))
        await submit(chat, "one")
        monkeypatch.setattr(chat, "_stream_chat", writes(requests, "b.txt", "bee\n"))
        await submit(chat, "two")

        dialog = await open_dialog(chat, "/diff", "diff")
        assert dialog["Title"].startswith("Changes since your last message · 1 file")
        assert "+bee" in dialog["Body"] and "a.txt" not in dialog["Body"]
        await answer(chat, dialog, "")

        dialog = await open_dialog(chat, "/diff all", "diff")
        assert "-old\n+first" in dialog["Body"] and "+bee" in dialog["Body"]
        await answer(chat, dialog, "")

        await submit(chat, "/undo")
        dialog = await open_dialog(chat, "/diff", "diff")
        assert "-old\n+first" in dialog["Body"] and "bee" not in dialog["Body"]
        await answer(chat, dialog, "")


async def test_undo_works_after_the_session_is_resumed(tmp_path, work, monkeypatch):
    async with open_chat(tmp_path) as first:
        monkeypatch.setattr(first, "_stream_chat", writes([]))
        await submit(first, "edit it")
        session_id = first._session.id
    path = tmp_path / "sessions" / "test-model" / f"{session_id}.json"
    assert (work / "a.txt").read_text() == "new\n"

    async with open_chat(tmp_path, resume_session=load_session(path)) as resumed:
        assert [m.source_text for m in messages(resumed, "user")] == ["edit it"]
        frame = await submit(resumed, "/undo")
        assert (work / "a.txt").read_text() == "old\n"
        assert {"Kind": "draft", "Value": "edit it"} in frame["Events"]


async def test_old_sessions_without_snapshots_still_rewind_the_conversation(tmp_path, work):
    async with open_chat(tmp_path) as chat:
        chat._history = [
            {"role": "user", "content": "/tmp is full"},
            {"role": "assistant", "content": "ok"},
        ]
        chat._session.messages = chat._history
        frame = await submit(chat, "/undo")
        assert chat._history == []
        # Re-escaped so pressing Enter sends it as text, not as a command.
        assert {"Kind": "draft", "Value": "//tmp is full"} in frame["Events"]
        assert "No file snapshot was recorded" in notes(chat)[-1]
        assert (work / "a.txt").read_text() == "old\n"


async def test_undo_is_refused_while_generating(tmp_path, work, monkeypatch):
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes([]))
        await submit(chat, "edit it")
        history = list(chat._history)
        chat.is_generating = True
        try:
            await chat._dispatch_command("/undo")
            assert "Stop the reply" in notes(chat)[-1]
            assert chat._history == history
            assert (work / "a.txt").read_text() == "new\n"
        finally:
            chat.is_generating = False


async def test_snapshots_are_off_in_the_home_directory(tmp_path, work, monkeypatch):
    monkeypatch.setenv("HOME", str(work))
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes([]))
        await submit(chat, "edit it")
        assert "snapshot" not in chat._history[0]
        assert not (tmp_path / "snapshots").exists()
        await submit(chat, "/diff")
        assert "home directory" in notes(chat)[-1]
        await submit(chat, "/undo")
        assert "home directory" in notes(chat)[-1] and "Files were not changed" in notes(chat)[-1]
        assert (work / "a.txt").read_text() == "new\n"
        assert "home directory" in chat._details_text()


async def test_snapshots_off_without_a_store(tmp_path, work, monkeypatch):
    async with open_chat(tmp_path, snapshots_dir=None) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes([]))
        await submit(chat, "edit it")
        assert chat._history[0] == {"role": "user", "content": "edit it"}
        await submit(chat, "/diff")
        assert "snapshots = false" in notes(chat)[-1]


async def test_first_tool_call_waits_for_the_snapshot(tmp_path, work, monkeypatch):
    order: list[str] = []
    real = app_module._take_snapshot

    def slow_snapshot(store):
        time.sleep(0.3)
        result = real(store)
        order.append("snapshot")
        return result

    def execute(name, arguments, **kwargs):
        order.append("tool")
        from drove.tools import execute_tool

        return execute_tool(name, arguments, **kwargs)

    monkeypatch.setattr(app_module, "_take_snapshot", slow_snapshot)
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes([]))
        await submit(chat, "edit it")
        assert order == ["snapshot", "tool"]
        await submit(chat, "/undo")
        assert (work / "a.txt").read_text() == "old\n"


async def test_a_reply_without_tools_still_saves_its_snapshot(tmp_path, work, monkeypatch):
    async def reply(history):
        yield {"kind": "content", "chunk": "hi"}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", reply)
        await submit(chat, "hello")
        saved = load_session(tmp_path / "sessions" / "test-model" / f"{chat._session.id}.json")
        assert len(saved.messages[0]["snapshot"]) == 40
        await submit(chat, "/diff")
        assert "No file changes since your last message" in notes(chat)[-1]


async def test_a_failed_snapshot_is_reported_and_the_turn_continues(tmp_path, work, monkeypatch):
    monkeypatch.setattr(app_module, "_take_snapshot", lambda store: (None, "git broke"))
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes([]))
        await submit(chat, "edit it")
        assert (work / "a.txt").read_text() == "new\n"
        assert "snapshot" not in chat._history[0]
        assert any("git broke" in note for note in notes(chat))


@pytest.mark.parametrize(
    "command,error",
    [
        ("/undo x", "Use /undo"),
        ("/undo 0", "Use /undo"),
        ("/diff everything", "Use /diff"),
    ],
)
async def test_bad_arguments_are_rejected(tmp_path, work, command, error):
    async with open_chat(tmp_path) as chat:
        await submit(chat, command)
        assert error in notes(chat)[-1]


async def test_undo_more_than_the_conversation_has(tmp_path, work):
    async with open_chat(tmp_path) as chat:
        await submit(chat, "/undo")
        assert "Nothing to undo" in notes(chat)[-1]
        chat._history = [{"role": "user", "content": "x"}]
        await submit(chat, "/undo 3")
        assert "Only 1 message" in notes(chat)[-1]


async def test_help_lists_undo_and_diff(tmp_path, work):
    async with open_chat(tmp_path) as chat:
        await submit(chat, "/help")
        assert "/undo" in notes(chat)[-1] and "/diff" in notes(chat)[-1]


async def test_the_snapshot_id_is_never_sent_to_the_endpoint():
    seen = []

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, text="data: [DONE]\n\n")

    def client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(reply), **kwargs)

    # "typed" (what /undo restores when `!` output was shared) is local too.
    history = [{"role": "user", "content": "hi", "snapshot": "a" * 40, "typed": "h"}]
    events = [
        e
        async for e in stream_chat_events(
            base_url="http://x.test", model="m", messages=history, client_factory=client
        )
    ]
    assert events == []
    assert seen[0]["messages"] == [{"role": "user", "content": "hi"}]


async def test_undo_restores_files_of_a_turn_compacted_on_its_first_request(
    tmp_path, work, monkeypatch
):
    """An overflow compacts before any tool ran: the snapshot id must survive the copy."""
    requests: list = []

    def write(content: str) -> dict:
        arguments = json.dumps({"path": "a.txt", "content": content})
        call_id = f"c{len(requests)}"
        return {
            "kind": "tool_call",
            "index": 0,
            "id": call_id,
            "name": "write_file",
            "arguments": arguments,
        }

    async def stream(history, model=None):
        requests.append([dict(m) for m in history])
        step = len(requests)
        if step == 3:
            raise ContextOverflowError("Request failed (HTTP 400): too long.")
        if step in (1, 4):
            yield write("new\n" if step == 1 else "newer\n")
        else:
            yield {"kind": "content", "chunk": "Done"}

    async def summary(history, model=None):
        yield {"kind": "content", "chunk": "gist"}
        yield {"kind": "done"}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        monkeypatch.setattr(chat, "_stream_summary", summary)
        chat._auto_compact = True
        await submit(chat, "first edit")
        await submit(chat, "second edit")
        assert (work / "a.txt").read_text() == "newer\n"
        assert chat._session.compactions and chat._history[1].get("restated")

        frame = await submit(chat, "/undo")

        assert (work / "a.txt").read_text() == "new\n"
        assert "restored 1 file" in notes(chat)[-1]
        assert {"Kind": "draft", "Value": "second edit"} in frame["Events"]
        assert [
            m["content"]
            for m in chat._history
            if m["role"] == "user" and not m.get("automated_check")
        ] == ["first edit"]
        assert chat._session.compactions == []


async def test_review_actions_after_summary_keep_the_last_snapshot(tmp_path, work, monkeypatch):
    async def summary(history, model=None):
        yield {"kind": "content", "chunk": "Edited a.txt"}
        yield {"kind": "done"}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes([], "a.py", "x = 1\n"))
        monkeypatch.setattr(chat, "_stream_summary", summary)
        await submit(chat, "/pane on")
        await submit(chat, "/tips off")
        await submit(chat, "Edit a.py")
        assert chat._last_files == 1
        turn_summary = messages(chat, "assistant")[-1].summary
        assert turn_summary is not None and "1 file changed" in turn_summary.text

        await submit(chat, "/compact")
        assert chat._session.compactions
        # Includes verification, excludes the summary.
        assert chat._session.generation.requests == 3

        context = await open_dialog(chat, "/context", "details")
        assert "Edited a.txt" in context["Body"]
        await answer(chat, context, "")

        diff = await open_dialog(chat, "/diff", "diff")
        assert "+x = 1" in diff["Body"]
        await answer(chat, diff, "")


async def test_queued_turn_skips_redundant_workspace_scan(tmp_path, work, monkeypatch):
    requests, comparisons = [], []

    def compare(base):
        comparisons.append(base)
        return 0

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes(requests))
        monkeypatch.setattr(chat._snapshots, "changed_count", compare)
        chat._start_turn("write")
        chat._start_turn("write again")
        await idle(chat)
        assert len(requests) == 4
        snapshots = [
            m["snapshot"]
            for m in chat._history
            if m["role"] == "user" and not m.get("automated_check")
        ]
        assert len(snapshots) == 2
        assert comparisons == [snapshots[-1]]
        assert chat._last_files == 0


async def test_turn_summary_updates_with_late_file_count(tmp_path, work, monkeypatch):
    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes([]))
        frame = await submit(chat, "Edit a.txt")
        assert chat._last_files == 1
        turn_summary = messages(chat, "assistant")[-1].summary
        assert turn_summary is not None
        assert turn_summary.text.startswith("✓ Finished")
        assert turn_summary.text.endswith("1 file changed")
        summary_entry = [e for e in frame["Entries"] if e["Role"] == "summary"][-1]
        assert summary_entry["Title"] == turn_summary.text


async def test_pending_file_count_does_not_block_or_overwrite_next_turn(
    tmp_path, work, monkeypatch
):
    started, release, finished = Event(), Event(), Event()

    def compare(base):
        started.set()
        release.wait(10)
        finished.set()
        return 1

    async def reply(history):
        yield {"kind": "content", "chunk": "OK"}

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes([]))
        monkeypatch.setattr(chat._snapshots, "changed_count", compare)
        try:
            chat._start_turn("write")
            await until(lambda: started.is_set() and not chat.is_generating)
            assert not chat.is_generating
            turn_summary = messages(chat, "assistant")[-1].summary
            assert turn_summary is not None and "1 tool" in turn_summary.text
            monkeypatch.setattr(chat, "_stream_chat", reply)
            await chat.handle({"Kind": "submit", "Value": "next"})
            await until(
                lambda: (
                    bool(chat._history)
                    and chat._history[-1].get("content") == "OK"
                    and not chat.is_generating
                )
            )
            assert not finished.is_set()
        finally:
            release.set()
        await until(finished.is_set)
        await idle(chat)
        assert chat._last_files is None
        assert "file changed" not in turn_summary.text


async def test_quit_during_optional_file_count(tmp_path, work, monkeypatch):
    started, release = Event(), Event()

    def compare(base):
        started.set()
        release.wait(5)
        return 1

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", writes([]))
        monkeypatch.setattr(chat._snapshots, "changed_count", compare)
        try:
            chat._start_turn("write")
            await until(started.is_set)
            await chat.handle({"Kind": "quit"})
        finally:
            release.set()
        await idle(chat)
        assert not chat.is_running


async def test_shell_after_check_only_requires_reverification_for_new_changes(
    tmp_path, work, monkeypatch
):
    (work / "test_check.py").write_text(
        "import unittest\nclass Check(unittest.TestCase):\n    def test_ok(self): pass\n"
    )
    commands = iter(["echo changed > a.txt", "python -m unittest", "cat a.txt"])
    requests = []

    async def stream(history):
        requests.append(history[-1])
        command = next(commands, None)
        if command is None:
            yield {"kind": "content", "chunk": "Done"}
        else:
            yield {
                "kind": "tool_call",
                "index": 0,
                "name": "shell_execute",
                "id": f"c{len(requests)}",
                "arguments": json.dumps({"command": command}),
            }

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await submit(chat, "Edit and verify")
        assert requests[-1]["role"] == "tool"
        assert "changed" in requests[-1]["content"]
        assert len(requests) == 4
        await submit(chat, "/undo")
        assert (work / "a.txt").read_text() == "old\n"
