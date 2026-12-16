"""Short and familiar names for built-in slash commands."""

from datetime import date
from pathlib import Path

from textual.widgets import OptionList

from drove.chat_commands import ALIASES, COMMANDS, aliases_for, resolve_alias
from drove.project_context import discover_project_context
from drove.tui import ChatApp, ChatInput, Message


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


def _app(tmp_path: Path, **kwargs) -> ChatApp:
    return ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None, **kwargs)


def _options(app: ChatApp) -> list[tuple[str, str]]:
    options = app.query_one("#autocomplete", OptionList)
    return [
        (options.get_option_at_index(i).id, str(options.get_option_at_index(i).prompt))
        for i in range(options.option_count)
    ]


async def test_resume_runs_sessions(tmp_path):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.focus()
        field.load_text("/resume")
        await pilot.pause()
        assert [cmd for cmd, _ in _options(app)] == ["/sessions"]
        assert _options(app)[0][1].split()[:3] == ["/sessions", "/resume", "·"]
        await pilot.press("enter")
        for _ in range(50):
            await pilot.pause()
            if app.query(Message):
                break
        assert app.query(Message).last()._content == "No saved conversations for this endpoint."
        assert field.text == ""


async def test_a_fully_typed_alias_of_a_confirming_command_runs_at_once(tmp_path, monkeypatch):
    app = _app(tmp_path)
    ran: list[str] = []

    async def dispatch(text: str) -> None:
        ran.append(text)

    monkeypatch.setattr(app, "_dispatch_command", dispatch)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.focus()
        field.load_text("/reset")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
    assert ran == ["/clear"]


async def test_help_lists_aliases(tmp_path):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        await app._dispatch_command("/?")
        await pilot.pause()
        note = app.query(Message).last()._content
    assert "Available commands:" in note
    sessions = next(line for line in note.splitlines() if line.strip().startswith("/sessions"))
    assert sessions.endswith("(also /resume, /history)")


async def test_a_custom_command_beats_an_alias_of_the_same_name(tmp_path, monkeypatch):
    commands = tmp_path / "config" / "commands"
    commands.mkdir(parents=True)
    (commands / "status.md").write_text("Summarise the project status.")
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    context = discover_project_context(
        root,
        user_commands=commands,
        user_skills=tmp_path / "config" / "skills",
        remembered={str(root.resolve()): "never"},
        today=date(2026, 12, 8),
    )
    app = _app(tmp_path, project_context=context)
    requests: list[list[dict]] = []

    async def stream(messages):
        requests.append([dict(message) for message in messages])
        yield {"kind": "content", "chunk": "reply"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test() as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.focus()
        field.load_text("/status")
        await pilot.pause()
        assert [cmd for cmd, _ in _options(app)] == ["/status"]
        await pilot.press("enter")
        for _ in range(50):
            if requests and not app.is_generating:
                break
            await pilot.pause()
        await app._dispatch_command("/help")
        await pilot.pause()
        note = app.query(Message).last()._content
    assert requests[0][-1]["content"] == "Summarise the project status."
    info = next(line for line in note.splitlines() if line.strip().startswith("/info"))
    assert "/status" not in info


async def test_direct_name_matches_lead_over_alias_matches(tmp_path):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.focus()
        field.load_text("/re")
        await pilot.pause()
        ids = [cmd for cmd, _ in _options(app)]
        assert ids == ["/rename", "/sessions", "/clear", "/undo"]
        assert app._highlighted_option() == "/rename"

        field.load_text("/history")
        await pilot.pause()
        assert app._highlighted_option() == "/sessions"


async def test_errors_name_the_alias_as_typed(tmp_path):
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.focus()
        for draft, expected in [
            ("/reset now", "/reset takes no arguments."),
            ("/name", "Use /name NAME to name this conversation."),
            ("/rewind x", "Use /rewind to rewind your last message, or /rewind N for the last N."),
        ]:
            field.load_text(draft)
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert field.text == draft
            assert app.query(Message).last()._content.startswith(expected)
