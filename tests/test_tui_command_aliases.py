"""Short and familiar names for built-in slash commands."""

from datetime import date
from pathlib import Path

from drove.chat_commands import ALIASES, COMMANDS, aliases_for, resolve_alias
from drove.project_context import discover_project_context
from drove.tui import GoChat
from tests.chat_helpers import idle, notes, shutdown_chat, submit


def test_every_alias_names_a_built_in_and_none_hides_one():
    assert set(ALIASES.values()) <= set(COMMANDS)
    assert not set(ALIASES) & set(COMMANDS)
    assert aliases_for("/sessions") == ["/resume", "/history"]


def test_resolve_alias_keeps_arguments_and_leaves_other_text_alone():
    assert resolve_alias("/resume") == "/sessions"
    assert resolve_alias("/RESUME") == "/sessions"
    assert resolve_alias("/name  my chat") == "/rename my chat"
    assert resolve_alias("/sessions") == "/sessions"
    assert resolve_alias("/resumes") == "/resumes"
    assert resolve_alias("/status", custom={"/status"}) == "/status"


def _app(tmp_path: Path, **kwargs) -> GoChat:
    return GoChat("http://localhost:8080", "m", tmp_path / "sessions", None, **kwargs)


def _commands_by_name(frame: dict) -> dict[str, dict]:
    return {cmd["Name"]: cmd for cmd in frame["Commands"]}


async def test_resume_runs_sessions(tmp_path):
    chat = _app(tmp_path)
    try:
        await chat.start()
        await idle(chat)
        commands = _commands_by_name(chat.frame())
        assert "/resume" in commands["/sessions"]["Aliases"]
        frame = await submit(chat, "/resume")
        assert notes(chat)[-1] == "No saved conversations for this endpoint."
        assert not any(event["Kind"] == "draft" for event in frame["Events"])
    finally:
        await shutdown_chat(chat)


async def test_a_fully_typed_alias_of_a_confirming_command_runs_at_once(tmp_path, monkeypatch):
    chat = _app(tmp_path)
    ran: list[str] = []

    async def dispatch(text: str, *, checkpoint: str | None = None) -> None:
        ran.append(text)

    monkeypatch.setattr(chat, "_dispatch_command", dispatch)
    try:
        await chat.start()
        await idle(chat)
        commands = _commands_by_name(chat.frame())
        assert commands["/clear"]["Confirm"] is True
        assert "/reset" in commands["/clear"]["Aliases"]
        await submit(chat, "/reset")
    finally:
        await shutdown_chat(chat)
    assert ran == ["/clear"]


async def test_help_lists_aliases(tmp_path):
    chat = _app(tmp_path)
    try:
        await chat.start()
        await idle(chat)
        await submit(chat, "/?")
        note = notes(chat)[-1]
    finally:
        await shutdown_chat(chat)
    assert "Available commands:" in note
    sessions = next(line for line in note.splitlines() if line.strip().startswith("/sessions"))
    assert sessions.endswith("(also /resume, /history)")


async def test_a_custom_command_beats_an_alias_of_the_same_name(tmp_path, monkeypatch):
    commands_dir = tmp_path / "config" / "commands"
    commands_dir.mkdir(parents=True)
    (commands_dir / "status.md").write_text("Summarise the project status.")
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    context = discover_project_context(
        root,
        user_commands=commands_dir,
        user_skills=tmp_path / "config" / "skills",
        remembered={str(root.resolve()): "never"},
        today=date(2026, 12, 8),
    )
    chat = _app(tmp_path, project_context=context)
    requests: list[list[dict]] = []

    async def stream(msgs):
        requests.append([dict(message) for message in msgs])
        yield {"kind": "content", "chunk": "reply"}

    monkeypatch.setattr(chat, "_stream_chat", stream)
    try:
        await chat.start()
        await idle(chat)
        commands = _commands_by_name(chat.frame())
        assert "/status" in commands
        assert "/status" not in commands["/info"]["Aliases"]
        await submit(chat, "/status")
        await submit(chat, "/help")
        note = notes(chat)[-1]
    finally:
        await shutdown_chat(chat)
    assert requests[0][-1]["content"] == "Summarise the project status."
    info = next(line for line in note.splitlines() if line.strip().startswith("/info"))
    assert "/status" not in info


async def test_errors_name_the_alias_as_typed(tmp_path):
    chat = _app(tmp_path)
    try:
        await chat.start()
        await idle(chat)
        for draft, expected in [
            ("/reset now", "/reset takes no arguments."),
            ("/name", "Use /name NAME to name this conversation."),
            ("/rewind x", "Use /rewind to rewind your last message, or /rewind N for the last N."),
        ]:
            frame = await submit(chat, draft)
            assert {"Kind": "draft", "Value": draft} in frame["Events"]
            assert notes(chat)[-1].startswith(expected)
    finally:
        await shutdown_chat(chat)
