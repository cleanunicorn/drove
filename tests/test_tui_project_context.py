"""drove chat asks before sending a folder's instruction files to the model."""

import asyncio
import tomllib
from datetime import date
from pathlib import Path

import pytest

from drove.project_context import ProjectContext, discover_project_context
from drove.sessions import new_session
from drove.tui import ChatApp, ChatInput
from drove.tui.approval import ProjectContextPrompt


def _context(tmp_path: Path, *, files: bool = True, remembered=None) -> ProjectContext:
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    if files:
        (root / "AGENTS.md").write_text("Use make test.")
    remembered_map = {str(root.resolve()): remembered} if remembered else None
    return discover_project_context(root, remembered=remembered_map, today=date(2026, 12, 8))


def _app(tmp_path: Path, context: ProjectContext | None, **kwargs) -> ChatApp:
    return ChatApp(
        "http://localhost:8080", "m", tmp_path / "sessions", None, project_context=context, **kwargs
    )


def _capture(app: ChatApp, monkeypatch) -> list[list[dict]]:
    requests: list[list[dict]] = []

    async def stream(messages):
        requests.append([dict(message) for message in messages])
        yield {"kind": "content", "chunk": "reply"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    return requests


async def _send(app: ChatApp, pilot, text: str, requests: list) -> None:
    field = app.query_one(ChatInput)
    field.focus()
    field.load_text(text)
    await pilot.press("enter")
    async with asyncio.timeout(3):
        while not requests or app.is_generating:
            await pilot.pause()


def _system(request: list[dict]) -> str:
    assert request[0]["role"] == "system"
    return request[0]["content"]


@pytest.mark.parametrize("key,loaded", [("y", True), ("n", False), ("escape", False)])
async def test_answer_decides_whether_instructions_are_sent(tmp_path, monkeypatch, key, loaded):
    app = _app(tmp_path, _context(tmp_path))
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(ProjectContextPrompt)
        assert app.focused is prompt
        await pilot.press(key)
        await pilot.pause()
        assert not app.query(ProjectContextPrompt)
        assert isinstance(app.focused, ChatInput)
        await _send(app, pilot, "hi", requests)
    system = _system(requests[0])
    assert "# Environment" in system
    assert ("Use make test." in system) is loaded
    assert [m["role"] for m in requests[0]] == ["system", "user"]


async def test_sending_while_the_question_is_open_keeps_the_draft(tmp_path, monkeypatch):
    app = _app(tmp_path, _context(tmp_path))
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.focus()
        field.load_text("first question")
        await pilot.press("enter")
        await pilot.pause()
        assert field.text == "first question"
        assert not app.is_generating
        assert isinstance(app.focused, ProjectContextPrompt)
        await pilot.press("y")
        await pilot.pause()
        field.focus()
        await pilot.press("enter")
        async with asyncio.timeout(3):
            while not requests or app.is_generating:
                await pilot.pause()
    assert "Use make test." in _system(requests[0])
    assert requests[0][-1] == {"role": "user", "content": "first question"}


@pytest.mark.parametrize("key,choice", [("a", "always"), ("x", "never")])
async def test_always_and_never_are_saved_for_the_folder(tmp_path, monkeypatch, key, choice):
    config = tmp_path / "config.toml"
    config.write_text('tui_theme = "textual-dark"\n[chat_project_context]\n"/other" = "never"\n')
    context = _context(tmp_path)
    app = ChatApp(
        "http://localhost:8080", "m", tmp_path / "sessions", config, project_context=context
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press(key)
        await pilot.pause()
    saved = tomllib.loads(config.read_text())["chat_project_context"]
    assert saved == {"/other": "never", str(context.root): choice}


@pytest.mark.parametrize("remembered,loaded", [("always", True), ("never", False)])
async def test_remembered_choice_skips_the_question(tmp_path, monkeypatch, remembered, loaded):
    app = _app(tmp_path, _context(tmp_path, remembered=remembered))
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app.query(ProjectContextPrompt)
        await _send(app, pilot, "hi", requests)
    assert ("Use make test." in _system(requests[0])) is loaded


async def test_no_instruction_files_means_no_question(tmp_path, monkeypatch):
    app = _app(tmp_path, _context(tmp_path, files=False), system_prompt="Be brief.")
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app.query(ProjectContextPrompt)
        await _send(app, pilot, "hi", requests)
    system = _system(requests[0])
    assert system.startswith("Be brief.\n\n# Environment")
    assert app._session.system_prompt == "Be brief."


async def test_resumed_session_is_not_asked_until_new(tmp_path):
    saved = new_session("m", "Old prompt")
    saved.messages.append({"role": "user", "content": "earlier"})
    app = _app(tmp_path, _context(tmp_path), resume_session=saved)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app.query(ProjectContextPrompt)
        assert app._history[0]["content"] == "Old prompt"
        await app._dispatch_command("/new")
        await pilot.pause()
        assert app.query(ProjectContextPrompt)
        await pilot.press("y")
        await pilot.pause()
        content = app._history[0]["content"]
        assert content.startswith("Old prompt\n\n# Environment")
        assert "Use make test." in content


async def test_answer_holds_for_new_conversations_in_the_run(tmp_path):
    app = _app(tmp_path, _context(tmp_path))
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause()
        await app._dispatch_command("/new")
        await pilot.pause()
        assert not app.query(ProjectContextPrompt)
        assert "Use make test." in app._history[0]["content"]


async def test_info_lists_instruction_state(tmp_path):
    app = _app(tmp_path, _context(tmp_path))
    async with app.run_test() as pilot:
        await pilot.pause()
        assert "Project instructions not asked yet: AGENTS.md" in app._details_text()
        await pilot.press("n")
        await pilot.pause()
        assert "Project instructions skipped: AGENTS.md" in app._details_text()
        assert "Environment context: on" in app._details_text()


async def test_without_project_context_nothing_changes(tmp_path):
    app = _app(tmp_path, None)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app.query(ProjectContextPrompt)
        assert app._history == []
        assert "Instructions: Not loaded" in app._details_text()
