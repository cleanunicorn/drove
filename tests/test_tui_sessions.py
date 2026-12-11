"""Chat session commands: directory tracking, /rename, /fork, /export and the picker filter."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from textual.widgets import DataTable, Input

from drove.sessions import (
    latest_session,
    list_all_sessions,
    list_sessions,
    new_session,
    save_session,
)
from drove.tui import ChatApp, ChatInput, Message, RenameSession, SessionPicker

ENDPOINT = "https://example.test"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "project"
    directory.mkdir()
    monkeypatch.chdir(directory)
    return directory.resolve()


def started(sessions: Path, text: str = "first question") -> ChatApp:
    """A chat in the current directory with one saved exchange."""
    app = ChatApp(ENDPOINT, "m", sessions, None)
    app._history += [
        {"role": "user", "content": text},
        {"role": "assistant", "content": "first answer"},
    ]
    app._session.messages = app._history
    save_session(sessions, app._session)
    return app


async def replayed(app: ChatApp, pilot) -> None:
    """Wait for the saved exchange to replay, so later notes are the last messages."""
    async with asyncio.timeout(3):
        while len(app.query(Message)) < 2:
            await pilot.pause()


def last_note(app: ChatApp) -> str:
    return app.query(Message).last()._content


async def send(app: ChatApp, pilot, text: str) -> None:
    async def stream(messages):
        yield {"kind": "content", "chunk": f"reply to {text}"}

    app._stream_chat = stream  # type: ignore[method-assign]
    field = app.query_one(ChatInput)
    field.load_text(text)
    await pilot.press("enter")
    async with asyncio.timeout(3):
        while not app._history or app._history[-1].get("content") != f"reply to {text}":
            await pilot.pause()
        while app.is_generating:
            await pilot.pause()


async def test_new_conversations_record_the_chat_directory(tmp_path: Path, project: Path):
    app = ChatApp(ENDPOINT, "m", tmp_path / "sessions", None)
    assert app._session.cwd == str(project)
    async with app.run_test():
        await app._dispatch_command("/new")
        assert app._session.cwd == str(project)


async def test_rename_persists_and_shows_in_the_picker_after_restart(
    tmp_path: Path, project: Path
) -> None:
    sessions = tmp_path / "sessions"
    app = started(sessions)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await app._dispatch_command("/rename  Release plan ")
        assert "Release plan" in last_note(app)
        assert "Conversation: Release plan" in app._details_text()
    saved = latest_session(sessions, "m")
    assert saved is not None and saved.name == "Release plan"

    reopened = ChatApp(ENDPOINT, "m", sessions, None)
    async with reopened.run_test(size=(120, 30)) as pilot:
        worker = reopened.run_worker(reopened._dispatch_command("/sessions"))
        await pilot.pause()
        picker = reopened.screen
        assert isinstance(picker, SessionPicker)
        table = picker.query_one("#session-table", DataTable)
        assert str(table.get_row_at(0)[1]) == "Release plan"
        picker.query_one("#session-search", Input).value = "first question"
        await pilot.pause()
        assert [s.name for s in picker._visible] == ["Release plan"]
        await pilot.press("escape")
        await worker.wait()


@pytest.mark.parametrize("draft", ["/rename", "/rename two\nlines", "/fork now"])
async def test_invalid_rename_or_fork_keeps_the_draft(tmp_path: Path, project: Path, draft: str):
    app = started(tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()  # let the saved exchange replay first
        field = app.query_one(ChatInput)
        field.load_text(draft)
        await pilot.press("enter")
        await pilot.pause()
        assert field.text == draft
        assert app._session.name is None
        assert app.query(Message).last()._role == "system-note"


async def test_picker_rename_of_the_open_conversation_survives_the_next_save(
    tmp_path: Path, project: Path
) -> None:
    app = started(tmp_path)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        updated = app._session.updated_at
        worker = app.run_worker(app._dispatch_command("/sessions"))
        await pilot.pause()
        await pilot.press("ctrl+r")
        await pilot.pause()
        assert isinstance(app.screen, RenameSession)
        field = app.screen.query_one(Input)
        field.value = "Picked name"
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, SessionPicker)
        await pilot.press("escape")
        await worker.wait()
        assert app._session.name == "Picked name"
        await app._dispatch_command("/save")
    saved = latest_session(tmp_path, "m")
    assert saved is not None and saved.name == "Picked name"
    assert updated <= saved.updated_at


async def test_fork_continues_in_a_copy_and_leaves_the_original(
    tmp_path: Path, project: Path
) -> None:
    app = started(tmp_path)
    original_id = app._session.id
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await app._dispatch_command("/fork")
        assert app._session.id != original_id
        assert app._session.name == "first question (fork)"
        assert app._session.cwd == str(project)
        assert "original is unchanged" in last_note(app)
        await send(app, pilot, "only in the fork")
    by_id = {s.id: s for s in list_sessions(tmp_path, "m")}
    assert set(by_id) == {original_id, app._session.id}
    assert [m["content"] for m in by_id[original_id].messages] == [
        "first question",
        "first answer",
    ]
    assert by_id[app._session.id].messages[-2]["content"] == "only in the fork"


async def test_fork_needs_a_conversation_and_an_idle_chat(tmp_path: Path, project: Path):
    app = ChatApp(ENDPOINT, "m", tmp_path, None)
    async with app.run_test():
        first = app._session
        await app._dispatch_command("/fork")
        assert app._session is first and "Nothing to fork" in last_note(app)
        app._history.append({"role": "user", "content": "q"})
        app.is_generating = True
        await app._dispatch_command("/fork")
        assert app._session is first and "Stop the reply" in last_note(app)
        app.is_generating = False
    assert list_all_sessions(tmp_path) == []


async def test_export_writes_markdown_beside_the_chat_and_never_overwrites(
    tmp_path: Path, project: Path
) -> None:
    app = started(tmp_path)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await app._dispatch_command("/export")
        path = project / f"first-question-{app._session.id}.md"
        text = path.read_text()
        assert "## User\n\nfirst question" in text and "first answer" in text
        path.write_text("keep")
        await app._dispatch_command("/export")
        assert "already exists" in last_note(app)
        assert path.read_text() == "keep"

        await app._dispatch_command("/export html out/chat page.html")
        assert "Could not export" in last_note(app)  # missing directory: reported, no crash
        (project / "out").mkdir()
        await app._dispatch_command("/export html out/chat page.html")
        assert (project / "out" / "chat page.html").read_text().startswith("<!DOCTYPE html>")


async def test_picker_opens_on_this_directory_and_toggles_all(tmp_path: Path, project: Path):
    here = started(tmp_path, "asked here")
    elsewhere = new_session("m", endpoint=ENDPOINT, cwd="/somewhere/else")
    elsewhere.messages.append({"role": "user", "content": "asked elsewhere"})
    save_session(tmp_path, elsewhere)
    unknown = new_session("m", endpoint=ENDPOINT)
    unknown.messages.append({"role": "user", "content": "before directories"})
    save_session(tmp_path, unknown)

    async with here.run_test(size=(120, 30)) as pilot:
        worker = here.run_worker(here._dispatch_command("/sessions"))
        await pilot.pause()
        picker = here.screen
        assert isinstance(picker, SessionPicker)
        assert {s.id for s in picker._visible} == {here._session.id, unknown.id}
        assert "Ctrl+T all dirs" in str(picker.query_one("#session-hint").render())
        await pilot.press("ctrl+t")
        await pilot.pause()
        assert {s.id for s in picker._visible} == {here._session.id, unknown.id, elsewhere.id}
        table = picker.query_one("#session-table", DataTable)
        directories = {str(table.get_row_at(i)[4]) for i in range(table.row_count)}
        assert "/somewhere/else" in directories
        picker.query_one("#session-search", Input).value = "somewhere"
        await pilot.pause()
        assert [s.id for s in picker._visible] == [elsewhere.id]
        await pilot.press("ctrl+t")
        await pilot.pause()
        assert picker._visible == []
        assert "Ctrl+T show all directories" in str(picker.query_one("#session-hint").render())
        await pilot.press("escape")
        await worker.wait()


async def test_rename_after_a_reply_and_fork_names_only_the_fork(tmp_path: Path, project: Path):
    app = started(tmp_path)
    original_id = app._session.id
    async with app.run_test() as pilot:
        await send(app, pilot, "one more")
        before_fork = latest_session(tmp_path, "m")
        assert before_fork is not None
        await app._dispatch_command("/fork")
        await app._dispatch_command("/rename Forked idea")
    by_id = {s.id: s for s in list_sessions(tmp_path, "m")}
    assert by_id[app._session.id].name == "Forked idea"
    assert by_id[original_id].name is None
    assert by_id[original_id].updated_at == before_fork.updated_at


async def test_an_unstorable_directory_name_is_not_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    odd = tmp_path / "tab\there"
    odd.mkdir()
    monkeypatch.chdir(odd)
    app = ChatApp(ENDPOINT, "m", tmp_path / "sessions", None)
    assert app._session.cwd is None
    async with app.run_test() as pilot:
        await send(app, pilot, "still works")
    assert latest_session(tmp_path / "sessions", "m") is not None


@pytest.mark.parametrize("all_dirs", [False, True])
async def test_picker_hint_keeps_the_directory_toggle_visible_at_80_columns(
    tmp_path: Path, project: Path, all_dirs: bool
) -> None:
    app = started(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        worker = app.run_worker(app._dispatch_command("/sessions"))
        await pilot.pause()
        picker = app.screen
        assert isinstance(picker, SessionPicker)
        if all_dirs:
            await pilot.press("ctrl+t")
            await pilot.pause()
        hint = picker.query_one("#session-hint")
        assert hint.region.right <= 80
        assert str(hint.render()).startswith("Ctrl+T this dir" if all_dirs else "Ctrl+T all dirs")
        await pilot.press("escape")
        await worker.wait()


async def _picker_with_two(tmp_path):
    from drove.tui import ChatApp

    for text in ("First topic", "Second topic"):
        session = new_session("org/m:Q4_K_M")
        session.messages = [{"role": "user", "content": text}]
        save_session(tmp_path, session)
    return ChatApp("http://localhost:8080", "other", tmp_path, None)


async def test_delete_names_its_target_and_needs_a_second_press(tmp_path):
    app = await _picker_with_two(tmp_path)
    async with app.run_test(size=(40, 20)) as pilot:
        app.run_worker(app._dispatch_command("/sessions"))
        await pilot.pause()
        picker = app.screen
        assert isinstance(picker, SessionPicker)
        target = picker._visible[0]
        await pilot.press("ctrl+x")
        await pilot.pause()
        hint = picker.query_one("#session-hint").render().plain
        assert hint.splitlines() == [f"Delete “{target.title}”?", "Ctrl+X delete · Esc keep"]
        assert picker.query_one("#session-hint").region.height == 2
        assert target.title in hint
        assert len(list_sessions(tmp_path, "org/m:Q4_K_M")) == 2
        # Esc takes the question back without closing the picker.
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is picker
        assert not picker.query_one("#session-hint").has_class("-confirm")
        await pilot.press("ctrl+x", "ctrl+x")
        await pilot.pause()
        remaining = list_sessions(tmp_path, "org/m:Q4_K_M")
        assert [s.id for s in remaining] == [picker._visible[0].id]
        assert target.id not in {s.id for s in remaining}


@pytest.mark.parametrize("move", ["down", "filter", "rename_cancel"])
async def test_an_armed_delete_never_lands_on_another_row(tmp_path, move):
    app = await _picker_with_two(tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        app.run_worker(app._dispatch_command("/sessions"))
        await pilot.pause()
        picker = app.screen
        assert isinstance(picker, SessionPicker)
        await pilot.press("ctrl+x")
        await pilot.pause()
        if move == "down":
            await pilot.press("down")
        elif move == "rename_cancel":
            await pilot.press("ctrl+r", "escape")
        else:
            picker.query_one("#session-search", Input).value = "topic"
        await pilot.pause()
        assert not picker.query_one("#session-hint").has_class("-confirm")
        # The next Ctrl+X asks again about the row now selected; nothing was deleted.
        await pilot.press("ctrl+x")
        await pilot.pause()
        assert len(list_sessions(tmp_path, "org/m:Q4_K_M")) == 2


async def test_session_rows_show_the_model_without_its_provider(tmp_path):
    app = await _picker_with_two(tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        app.run_worker(app._dispatch_command("/sessions"))
        await pilot.pause()
        table = app.screen.query_one("#session-table", DataTable)
        assert str(table.get_row_at(0)[2]) == "m:Q4_K_M"
        # The filter still matches the full name.
        app.screen.query_one("#session-search", Input).value = "org/"
        await pilot.pause()
        assert table.row_count == 2
