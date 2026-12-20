"""drove chat asks before sending a folder's instruction files to the model."""

import tomllib
from datetime import date
from pathlib import Path

import pytest

from drove.project_context import ProjectContext, discover_project_context
from drove.sessions import new_session
from drove.tui import GoChat
from tests.chat_helpers import answer, idle, open_dialog, shutdown_chat, submit, toasts


def _context(tmp_path: Path, *, files: bool = True, remembered=None) -> ProjectContext:
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    if files:
        (root / "AGENTS.md").write_text("Use make test.")
    remembered_map = {str(root.resolve()): remembered} if remembered else None
    return discover_project_context(root, remembered=remembered_map, today=date(2026, 12, 8))


def _app(tmp_path: Path, context: ProjectContext | None, **kwargs) -> GoChat:
    return GoChat(
        "http://localhost:8080", "m", tmp_path / "sessions", None, project_context=context, **kwargs
    )


def _capture(chat: GoChat, monkeypatch) -> list[list[dict]]:
    requests: list[list[dict]] = []

    async def stream(messages):
        requests.append([dict(message) for message in messages])
        yield {"kind": "content", "chunk": "reply"}

    monkeypatch.setattr(chat, "_stream_chat", stream)
    return requests


def _system(request: list[dict]) -> str:
    assert request[0]["role"] == "system"
    return request[0]["content"]


@pytest.mark.parametrize("choice,loaded", [("load-once", True), ("skip-once", False), ("", False)])
async def test_answer_decides_whether_instructions_are_sent(tmp_path, monkeypatch, choice, loaded):
    chat = _app(tmp_path, _context(tmp_path))
    requests = _capture(chat, monkeypatch)
    try:
        await chat.start()
        await idle(chat)
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "project"
        after = await answer(chat, dialog, choice)
        assert after["Dialog"] is None
        assert chat._project_prompt is None
        await submit(chat, "hi")
    finally:
        await shutdown_chat(chat)
    system = _system(requests[0])
    assert "# Environment" in system
    assert ("Use make test." in system) is loaded
    assert [m["role"] for m in requests[0]] == ["system", "user"]


async def test_sending_while_the_question_is_open_keeps_the_draft(tmp_path, monkeypatch):
    chat = _app(tmp_path, _context(tmp_path))
    requests = _capture(chat, monkeypatch)
    try:
        await chat.start()
        await idle(chat)
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "project"
        blocked = await submit(chat, "first question")
        assert {"Kind": "draft", "Value": "first question"} in blocked["Events"]
        assert not chat.is_generating
        assert blocked["Dialog"] is not None and blocked["Dialog"]["Kind"] == "project"
        await answer(chat, dialog, "load-once")
        await submit(chat, "first question")
    finally:
        await shutdown_chat(chat)
    assert "Use make test." in _system(requests[0])
    assert requests[0][-1] == {"role": "user", "content": "first question"}


@pytest.mark.parametrize("value,choice", [("load-always", "always"), ("skip-always", "never")])
async def test_always_and_never_are_saved_for_the_folder(tmp_path, value, choice):
    config = tmp_path / "config.toml"
    config.write_text('tui_theme = "textual-dark"\n[chat_project_context]\n"/other" = "never"\n')
    context = _context(tmp_path)
    chat = GoChat(
        "http://localhost:8080", "m", tmp_path / "sessions", config, project_context=context
    )
    try:
        await chat.start()
        await idle(chat)
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "project"
        await answer(chat, dialog, value)
    finally:
        await shutdown_chat(chat)
    saved = tomllib.loads(config.read_text())["chat_project_context"]
    assert saved == {"/other": "never", str(context.root): choice}


@pytest.mark.parametrize("remembered,loaded", [("always", True), ("never", False)])
async def test_remembered_choice_skips_the_question(tmp_path, monkeypatch, remembered, loaded):
    chat = _app(tmp_path, _context(tmp_path, remembered=remembered))
    requests = _capture(chat, monkeypatch)
    try:
        await chat.start()
        await idle(chat)
        first = chat.frame()
        assert first["Dialog"] is None
        assert chat._project_prompt is None
        if loaded:
            assert any("remembered for this folder" in toast for toast in toasts(first))
        await submit(chat, "hi")
    finally:
        await shutdown_chat(chat)
    assert ("Use make test." in _system(requests[0])) is loaded


async def test_no_instruction_files_means_no_question(tmp_path, monkeypatch):
    chat = _app(tmp_path, _context(tmp_path, files=False), system_prompt="Be brief.")
    requests = _capture(chat, monkeypatch)
    try:
        await chat.start()
        await idle(chat)
        assert chat.frame()["Dialog"] is None
        assert chat._project_prompt is None
        await submit(chat, "hi")
    finally:
        await shutdown_chat(chat)
    system = _system(requests[0])
    assert system.startswith("Be brief.\n\n# Environment")
    assert chat._session.system_prompt == "Be brief."


async def test_resumed_session_is_not_asked_until_new(tmp_path):
    saved = new_session("m", "Old prompt")
    saved.messages.append({"role": "user", "content": "earlier"})
    chat = _app(tmp_path, _context(tmp_path), resume_session=saved)
    try:
        await chat.start()
        await idle(chat)
        assert chat.frame()["Dialog"] is None
        assert chat._history[0]["content"] == "Old prompt"
        dialog = await open_dialog(chat, "/new", "project")
        await answer(chat, dialog, "load-once")
        content = chat._history[0]["content"]
        assert content.startswith("Old prompt\n\n# Environment")
        assert "Use make test." in content
    finally:
        await shutdown_chat(chat)


async def test_answer_holds_for_new_conversations_in_the_run(tmp_path):
    chat = _app(tmp_path, _context(tmp_path))
    try:
        await chat.start()
        await idle(chat)
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "project"
        await answer(chat, dialog, "load-once")
        frame = await submit(chat, "/new")
        assert frame["Dialog"] is None
        assert chat._project_prompt is None
        assert "Use make test." in chat._history[0]["content"]
    finally:
        await shutdown_chat(chat)


async def test_info_lists_instruction_state(tmp_path):
    chat = _app(tmp_path, _context(tmp_path))
    try:
        await chat.start()
        await idle(chat)
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "project"
        assert "Project instructions not asked yet: AGENTS.md" in chat._details_text()
        await answer(chat, dialog, "skip-once")
        assert "Project instructions skipped: AGENTS.md" in chat._details_text()
        assert "Environment context: on" in chat._details_text()
    finally:
        await shutdown_chat(chat)


async def test_without_project_context_nothing_changes(tmp_path):
    chat = _app(tmp_path, None)
    try:
        await chat.start()
        await idle(chat)
        assert chat.frame()["Dialog"] is None
        assert chat._history == []
        assert "Instructions: Not loaded" in chat._details_text()
    finally:
        await shutdown_chat(chat)
