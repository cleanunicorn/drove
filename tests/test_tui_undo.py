"""drove chat /undo and /diff: per-turn file snapshots, conversation rewind, and refusals."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from threading import Event

import httpx
import pytest
from textual.widgets import Label

import drove.tui.app as app_module
from drove.sessions import load_session
from drove.tui import ChatApp, ChatInput, Message
from drove.tui.modals import DiffViewer
from drove.tui.stream import ContextOverflowError, stream_chat_events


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


def make_app(tmp_path: Path, **kwargs) -> ChatApp:
    kwargs.setdefault("snapshots_dir", tmp_path / "snapshots")
    return ChatApp(
        "http://localhost:8080",
        "test-model",
        tmp_path / "sessions",
        None,
        skip_permissions=True,
        **kwargs,
    )


def writes(requests: list, path: str = "a.txt", content: str = "new\n"):
    """A model that writes one file, then answers."""

    async def stream(messages):
        requests.append([dict(m) for m in messages])
        if messages[-1]["role"] == "user" and not messages[-1].get("automated_check"):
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


async def until(pilot, condition) -> None:
    async with asyncio.timeout(10):
        while not condition():
            await pilot.pause()


async def send(app: ChatApp, pilot, text: str) -> None:
    app.query_one(ChatInput).load_text(text)
    await pilot.press("enter")
    await pilot.pause()
    await until(pilot, lambda: not app.is_generating)


def last_note(app: ChatApp) -> str:
    notes = [m for m in app.query(Message) if m._role == "system-note"]
    return notes[-1]._content if notes else ""


async def test_undo_restores_files_rewinds_conversation_and_refills_composer(
    tmp_path, work, monkeypatch
):
    app = make_app(tmp_path)
    requests: list = []
    monkeypatch.setattr(app, "_stream_chat", writes(requests))
    async with app.run_test() as pilot:
        await send(app, pilot, "please edit a.txt")
        assert (work / "a.txt").read_text() == "new\n"
        user = next(m for m in app._history if m["role"] == "user")
        assert len(user["snapshot"]) == 40
        saved = load_session(
            tmp_path / "sessions" / "test-model" / f"{app._session.id}.json"
        ).messages
        assert saved[0]["snapshot"] == user["snapshot"]

        await app._dispatch_command("/undo")
        await pilot.pause()

        assert (work / "a.txt").read_text() == "old\n"
        assert app._history == []
        assert app._session.messages == []
        assert app.query_one(ChatInput).text == "please edit a.txt"
        assert "Rewound your last message" in last_note(app)
        assert "restored 1 file" in last_note(app)
        on_disk = load_session(tmp_path / "sessions" / "test-model" / f"{app._session.id}.json")
        assert on_disk.messages == []


async def test_undo_removes_created_files_and_rewinds_n_turns(tmp_path, work, monkeypatch):
    app = make_app(tmp_path)
    requests: list = []
    async with app.run_test() as pilot:
        monkeypatch.setattr(app, "_stream_chat", writes(requests, "a.txt", "first\n"))
        await send(app, pilot, "one")
        monkeypatch.setattr(app, "_stream_chat", writes(requests, "made/b.txt", "b\n"))
        await send(app, pilot, "two")
        assert (work / "made" / "b.txt").exists()

        await app._dispatch_command("/undo 2")
        await pilot.pause()

        assert (work / "a.txt").read_text() == "old\n"
        assert not (work / "made").exists()
        assert [m for m in app._history if m["role"] == "user"] == []
        assert app.query_one(ChatInput).text == "one"


async def test_undo_one_turn_keeps_the_earlier_turn(tmp_path, work, monkeypatch):
    app = make_app(tmp_path)
    requests: list = []
    async with app.run_test() as pilot:
        monkeypatch.setattr(app, "_stream_chat", writes(requests, "a.txt", "first\n"))
        await send(app, pilot, "one")
        monkeypatch.setattr(app, "_stream_chat", writes(requests, "a.txt", "second\n"))
        await send(app, pilot, "two")

        await app._dispatch_command("/undo")
        await pilot.pause()

        assert (work / "a.txt").read_text() == "first\n"
        assert [
            m["content"]
            for m in app._history
            if m["role"] == "user" and not m.get("automated_check")
        ] == ["one"]
        assert app._history[-1]["content"] == "Done"
        assert app.query_one(ChatInput).text == "two"


async def test_diff_shows_changes_since_last_message_and_all(tmp_path, work, monkeypatch):
    app = make_app(tmp_path)
    requests: list = []
    async with app.run_test() as pilot:
        await app._dispatch_command("/diff")
        assert "No file snapshot" in last_note(app)

        monkeypatch.setattr(app, "_stream_chat", writes(requests, "a.txt", "first\n"))
        await send(app, pilot, "one")
        monkeypatch.setattr(app, "_stream_chat", writes(requests, "b.txt", "bee\n"))
        await send(app, pilot, "two")

        await app._dispatch_command("/diff")
        await pilot.pause()
        assert isinstance(app.screen, DiffViewer)
        assert app.screen.title_text.startswith("Changes since your last message · 1 file")
        assert "+bee" in app.screen.diff and "a.txt" not in app.screen.diff
        await pilot.press("escape")
        await pilot.pause()

        await app._dispatch_command("/diff all")
        await pilot.pause()
        assert isinstance(app.screen, DiffViewer)
        assert "-old\n+first" in app.screen.diff and "+bee" in app.screen.diff
        await pilot.press("escape")
        await pilot.pause()

        await app._dispatch_command("/undo")
        await pilot.pause()
        await app._dispatch_command("/diff")
        await pilot.pause()
        assert isinstance(app.screen, DiffViewer)
        assert "-old\n+first" in app.screen.diff and "bee" not in app.screen.diff


async def test_undo_works_after_the_session_is_resumed(tmp_path, work, monkeypatch):
    first = make_app(tmp_path)
    monkeypatch.setattr(first, "_stream_chat", writes([]))
    async with first.run_test() as pilot:
        await send(first, pilot, "edit it")
    path = tmp_path / "sessions" / "test-model" / f"{first._session.id}.json"
    assert (work / "a.txt").read_text() == "new\n"

    resumed = make_app(tmp_path, resume_session=load_session(path))
    async with resumed.run_test() as pilot:
        await pilot.pause()
        assert [m._content for m in resumed.query(Message) if m._role == "user"] == ["edit it"]
        await resumed._dispatch_command("/undo")
        await pilot.pause()
        assert (work / "a.txt").read_text() == "old\n"
        assert resumed.query_one(ChatInput).text == "edit it"


async def test_old_sessions_without_snapshots_still_rewind_the_conversation(tmp_path, work):
    app = make_app(tmp_path)
    app._history = [
        {"role": "user", "content": "/tmp is full"},
        {"role": "assistant", "content": "ok"},
    ]
    app._session.messages = app._history
    async with app.run_test() as pilot:
        await app._dispatch_command("/undo")
        await pilot.pause()
        assert app._history == []
        # Re-escaped so pressing Enter sends it as text, not as a command.
        assert app.query_one(ChatInput).text == "//tmp is full"
        assert "No file snapshot was recorded" in last_note(app)
        assert (work / "a.txt").read_text() == "old\n"


async def test_undo_is_refused_while_generating(tmp_path, work, monkeypatch):
    app = make_app(tmp_path)
    monkeypatch.setattr(app, "_stream_chat", writes([]))
    async with app.run_test() as pilot:
        await send(app, pilot, "edit it")
        history = list(app._history)
        app.is_generating = True
        await app._dispatch_command("/undo")
        assert "Stop the reply" in last_note(app)
        assert app._history == history
        assert (work / "a.txt").read_text() == "new\n"
        app.is_generating = False


async def test_snapshots_are_off_in_the_home_directory(tmp_path, work, monkeypatch):
    monkeypatch.setenv("HOME", str(work))
    app = make_app(tmp_path)
    monkeypatch.setattr(app, "_stream_chat", writes([]))
    async with app.run_test() as pilot:
        await send(app, pilot, "edit it")
        assert "snapshot" not in app._history[0]
        assert not (tmp_path / "snapshots").exists()
        await app._dispatch_command("/diff")
        assert "home directory" in last_note(app)
        await app._dispatch_command("/undo")
        await pilot.pause()
        assert "home directory" in last_note(app) and "Files were not changed" in last_note(app)
        assert (work / "a.txt").read_text() == "new\n"
        assert "home directory" in app._details_text()


async def test_snapshots_off_without_a_store(tmp_path, work, monkeypatch):
    app = make_app(tmp_path, snapshots_dir=None)
    monkeypatch.setattr(app, "_stream_chat", writes([]))
    async with app.run_test() as pilot:
        await send(app, pilot, "edit it")
        assert app._history[0] == {"role": "user", "content": "edit it"}
        await app._dispatch_command("/diff")
        assert "snapshots = false" in last_note(app)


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
    app = make_app(tmp_path)
    monkeypatch.setattr(app, "_stream_chat", writes([]))
    async with app.run_test() as pilot:
        await send(app, pilot, "edit it")
        assert order == ["snapshot", "tool"]
        await app._dispatch_command("/undo")
        await pilot.pause()
        assert (work / "a.txt").read_text() == "old\n"


async def test_a_reply_without_tools_still_saves_its_snapshot(tmp_path, work, monkeypatch):
    app = make_app(tmp_path)

    async def answer(messages):
        yield {"kind": "content", "chunk": "hi"}

    monkeypatch.setattr(app, "_stream_chat", answer)
    async with app.run_test() as pilot:
        await send(app, pilot, "hello")
        saved = load_session(tmp_path / "sessions" / "test-model" / f"{app._session.id}.json")
        assert len(saved.messages[0]["snapshot"]) == 40
        await app._dispatch_command("/diff")
        assert "No file changes since your last message" in last_note(app)


async def test_a_failed_snapshot_is_reported_and_the_turn_continues(tmp_path, work, monkeypatch):
    monkeypatch.setattr(app_module, "_take_snapshot", lambda store: (None, "git broke"))
    app = make_app(tmp_path)
    monkeypatch.setattr(app, "_stream_chat", writes([]))
    async with app.run_test() as pilot:
        await send(app, pilot, "edit it")
        assert (work / "a.txt").read_text() == "new\n"
        assert "snapshot" not in app._history[0]
        notes = [m._content for m in app.query(Message) if m._role == "system-note"]
        assert any("git broke" in note for note in notes)


@pytest.mark.parametrize(
    "command,error",
    [
        ("/undo x", "Use /undo"),
        ("/undo 0", "Use /undo"),
        ("/diff everything", "Use /diff"),
    ],
)
async def test_bad_arguments_are_rejected(tmp_path, work, command, error):
    app = make_app(tmp_path)
    async with app.run_test():
        await app._dispatch_command(command)
        assert error in last_note(app)


async def test_undo_more_than_the_conversation_has(tmp_path, work):
    app = make_app(tmp_path)
    async with app.run_test():
        await app._dispatch_command("/undo")
        assert "Nothing to undo" in last_note(app)
        app._history = [{"role": "user", "content": "x"}]
        await app._dispatch_command("/undo 3")
        assert "Only 1 message" in last_note(app)


async def test_help_lists_undo_and_diff(tmp_path, work):
    app = make_app(tmp_path)
    async with app.run_test():
        await app._dispatch_command("/help")
        assert "/undo" in last_note(app) and "/diff" in last_note(app)


async def test_the_snapshot_id_is_never_sent_to_the_endpoint():
    seen = []

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, text="data: [DONE]\n\n")

    def client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(reply), **kwargs)

    # "typed" (what /undo restores when `!` output was shared) is local too.
    messages = [{"role": "user", "content": "hi", "snapshot": "a" * 40, "typed": "h"}]
    events = [
        e
        async for e in stream_chat_events(
            base_url="http://x.test", model="m", messages=messages, client_factory=client
        )
    ]
    assert events == []
    assert seen[0]["messages"] == [{"role": "user", "content": "hi"}]


async def test_undo_restores_files_of_a_turn_compacted_on_its_first_request(
    tmp_path, work, monkeypatch
):
    """An overflow compacts before any tool ran: the snapshot id must survive the copy."""
    app = make_app(tmp_path)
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

    async def stream(messages, model=None):
        requests.append([dict(m) for m in messages])
        step = len(requests)
        if step == 4:
            raise ContextOverflowError("Request failed (HTTP 400): too long.")
        if step in (1, 5):
            yield write("new\n" if step == 1 else "newer\n")
        else:
            yield {"kind": "content", "chunk": "Done"}

    async def summary(messages, model=None):
        yield {"kind": "content", "chunk": "gist"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr(app, "_stream_summary", summary)
    async with app.run_test() as pilot:
        app._auto_compact = True
        await send(app, pilot, "first edit")
        await send(app, pilot, "second edit")
        assert (work / "a.txt").read_text() == "newer\n"
        assert app._session.compactions and app._history[1].get("restated")

        await app._dispatch_command("/undo")
        await pilot.pause()

        assert (work / "a.txt").read_text() == "new\n"
        assert "restored 1 file" in last_note(app)
        assert app.query_one(ChatInput).text == "second edit"
        assert [
            m["content"]
            for m in app._history
            if m["role"] == "user" and not m.get("automated_check")
        ] == ["first edit"]
        assert app._session.compactions == []


async def test_review_actions_after_summary_keep_the_last_snapshot(tmp_path, work, monkeypatch):
    app = make_app(tmp_path)

    async def summary(messages, model=None):
        yield {"kind": "content", "chunk": "Edited a.txt"}

    monkeypatch.setattr(app, "_stream_chat", writes([]))
    monkeypatch.setattr(app, "_stream_summary", summary)
    async with app.run_test(size=(128, 32)) as pilot:
        await app._dispatch_command("/pane on")
        await app._dispatch_command("/tips off")
        await send(app, pilot, "Edit a.txt")
        await until(pilot, lambda: app._last_files == 1)
        assert "1 file changed" in app.query_one(".turn-summary", Label).render().plain
        await app._dispatch_command("/compact")
        await pilot.pause()
        assert app._session.compactions
        assert app._session.generation.requests == 3  # Includes verification, excludes the summary.
        assert await pilot.click("#review-context")
        await pilot.pause()
        assert "Edited a.txt" in app.screen.query_one("#details-content").render().plain
        await pilot.press("escape")
        assert await pilot.click("#review-diff")
        await until(pilot, lambda: isinstance(app.screen, DiffViewer))
        assert "-old\n+new" in app.screen.diff


async def test_queued_turn_skips_redundant_workspace_scan(tmp_path, work, monkeypatch):
    app = make_app(tmp_path)
    requests, comparisons = [], []

    def compare(base):
        comparisons.append(base)
        return 0

    monkeypatch.setattr(app, "_stream_chat", writes(requests))
    monkeypatch.setattr(app._snapshots, "changed_count", compare)
    async with app.run_test() as pilot:
        app._start_turn("write")
        app._start_turn("write again")
        await until(pilot, lambda: len(requests) == 6 and not app.is_generating)
        await app.workers.wait_for_complete()
        snapshots = [
            m["snapshot"]
            for m in app._history
            if m["role"] == "user" and not m.get("automated_check")
        ]
        assert len(snapshots) == 2
        assert comparisons == [snapshots[-1]]
        assert app._last_files == 0


async def test_turn_summary_wraps_after_a_late_file_count(tmp_path, work, monkeypatch):
    app = make_app(tmp_path)
    monkeypatch.setattr(app, "_stream_chat", writes([]))
    async with app.run_test(size=(50, 20)) as pilot:
        await send(app, pilot, "Edit a.txt")
        await until(pilot, lambda: app._last_files == 1)
        await pilot.pause()
        summary = app.query_one(".turn-summary", Label)
        assert summary.render().plain.startswith("✓ Finished")
        assert summary.render().plain.endswith("1 file changed")
        assert summary.region.height > 1
        assert app.query_one("#messages").content_region.contains_region(summary.region)


async def test_pending_file_count_does_not_block_or_overwrite_next_turn(
    tmp_path, work, monkeypatch
):
    app = make_app(tmp_path)
    started, release, finished = Event(), Event(), Event()

    def compare(base):
        started.set()
        release.wait(10)
        finished.set()
        return 1

    async def reply(messages):
        yield {"kind": "content", "chunk": "OK"}

    monkeypatch.setattr(app, "_stream_chat", writes([]))
    monkeypatch.setattr(app._snapshots, "changed_count", compare)
    async with app.run_test() as pilot:
        try:
            app._start_turn("write")
            await until(pilot, started.is_set)
            assert not app.is_generating
            summary = app.query_one(".turn-summary", Label)
            assert "1 tool" in summary.render().plain
            monkeypatch.setattr(app, "_stream_chat", reply)
            await send(app, pilot, "next")
            assert app._history[-1]["content"] == "OK"
            assert not finished.is_set()
        finally:
            release.set()
        await until(pilot, finished.is_set)
        await app.workers.wait_for_complete()
        assert app._last_files is None
        assert "file changed" not in summary.render().plain


async def test_quit_during_optional_file_count(tmp_path, work, monkeypatch):
    app = make_app(tmp_path)
    started, release = Event(), Event()

    def compare(base):
        started.set()
        release.wait(5)
        return 1

    monkeypatch.setattr(app, "_stream_chat", writes([]))
    monkeypatch.setattr(app._snapshots, "changed_count", compare)
    async with app.run_test() as pilot:
        try:
            app._start_turn("write")
            await until(pilot, started.is_set)
            await pilot.press("ctrl+q")
        finally:
            release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert not app.is_running


async def test_shell_after_check_only_requires_reverification_for_new_changes(
    tmp_path, work, monkeypatch
):
    app = make_app(tmp_path)
    commands = iter(["echo changed > a.txt", "python -m unittest", "cat a.txt"])
    requests = []

    async def stream(messages):
        requests.append(messages[-1])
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

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test() as pilot:
        await send(app, pilot, "Edit and verify")
        assert requests[-1]["role"] == "tool"
        assert "changed" in requests[-1]["content"]
        assert len(requests) == 4
        await app._dispatch_command("/undo")
        assert (work / "a.txt").read_text() == "old\n"
