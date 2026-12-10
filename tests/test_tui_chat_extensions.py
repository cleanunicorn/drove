"""Custom slash commands and skills inside drove chat."""

import asyncio
import json
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from textual.widgets import OptionList

from drove.project_context import ProjectContext, discover_project_context
from drove.tool_policy import read_roots
from drove.tools import ToolContext, execute_tool
from drove.tui import ChatApp, ChatInput, Message
from drove.tui.approval import ProjectContextPrompt


def _skill(directory: Path, folder: str, name: str, description: str) -> Path:
    path = directory / folder / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\nSteps.\n")
    return path.resolve()


def _setup(tmp_path: Path, *, remembered=None, agents: bool = False) -> ProjectContext:
    """A repository with project commands and skills, and a user config directory."""
    user = tmp_path / "config"
    commands = user / "commands"
    commands.mkdir(parents=True)
    (commands / "fix-issue.md").write_text(
        "---\ndescription: Fix a GitHub issue\n---\nFix issue #$ARGUMENTS and add a test."
    )
    (commands / "review.md").write_text("Review the current diff.")
    (commands / "help.md").write_text("shadowed by the built-in /help")
    _skill(user / "skills", "release", "release", "Cut a release")
    _skill(user / "skills", "review", "review", "Loses to the review command")

    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    if agents:
        (root / "AGENTS.md").write_text("Use make test.")
    (root / ".drove" / "commands").mkdir(parents=True)
    (root / ".drove" / "commands" / "proj-cmd.md").write_text("Project command $ARGUMENTS")
    _skill(root / ".agents" / "skills", "proj-skill", "proj-skill", "Project skill")
    remembered_map = {str(root.resolve()): remembered} if remembered else None
    return discover_project_context(
        root,
        user_commands=commands,
        user_skills=user / "skills",
        remembered=remembered_map,
        today=date(2026, 12, 8),
    )


def _app(tmp_path: Path, context: ProjectContext, **kwargs) -> ChatApp:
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
    count = len(requests)
    field = app.query_one(ChatInput)
    field.focus()
    field.load_text(text)
    await pilot.press("enter")
    async with asyncio.timeout(3):
        while len(requests) == count or app.is_generating:
            await pilot.pause()


async def _note(app: ChatApp, pilot, command: str) -> str:
    await app._dispatch_command(command)
    await pilot.pause()
    last = app.query(Message).last()
    assert last._role == "system-note"
    return last._content


async def test_command_sends_expanded_text_with_arguments(tmp_path, monkeypatch):
    app = _app(tmp_path, _setup(tmp_path, remembered="never"))
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        await _send(app, pilot, "/fix-issue 42", requests)
        await _send(app, pilot, "/review Look at Tests", requests)
    assert requests[0][-1] == {"role": "user", "content": "Fix issue #42 and add a test."}
    assert requests[1][-1]["content"] == "Review the current diff.\n\nLook at Tests"


async def test_edits_to_a_command_file_apply_without_restarting(tmp_path, monkeypatch):
    context = _setup(tmp_path, remembered="never")
    app = _app(tmp_path, context)
    requests = _capture(app, monkeypatch)
    review = next(c.path for c in context.user_commands if c.name == "review")
    async with app.run_test() as pilot:
        await pilot.pause()
        review.write_text("Edited review.")
        await _send(app, pilot, "/review", requests)
        review.unlink()
        field = app.query_one(ChatInput)
        field.load_text("/review")
        await pilot.press("enter")
        await pilot.pause()
        assert field.text == "/review"  # the draft stays when the file is gone
        assert "the file for /review is missing or empty" in app.query(Message).last()._content
    assert requests[0][-1]["content"] == "Edited review."


async def test_autocomplete_shows_descriptions_and_built_ins_win(tmp_path):
    app = _app(tmp_path, _setup(tmp_path, remembered="never"))
    async with app.run_test() as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.load_text("/fi")
        await pilot.pause()
        options = app.query_one("#autocomplete", OptionList)
        prompts = [str(options.get_option_at_index(i).prompt) for i in range(options.option_count)]
        assert prompts == ["/fix-issue    command: Fix a GitHub issue"]

        field.load_text("/he")
        await pilot.pause()
        assert [options.get_option_at_index(i).id for i in range(options.option_count)] == ["/help"]

        help_text = await _note(app, pilot, "/help")
    assert "Available commands:" in help_text
    assert "/fix-issue" in help_text and "Fix a GitHub issue" in help_text
    assert "Ignored (name already taken):" in help_text
    assert "/help" in help_text.split("Ignored (name already taken):")[1]
    assert "commands/help.md" in help_text
    assert "skills/review/SKILL.md" in help_text  # the review command beats the skill


async def test_skills_are_listed_and_named_in_the_system_message(tmp_path, monkeypatch):
    context = _setup(tmp_path, remembered="never")
    app = _app(tmp_path, context)
    requests = _capture(app, monkeypatch)
    release = context.user_skills[0].path
    async with app.run_test() as pilot:
        await pilot.pause()
        listing = await _note(app, pilot, "/skills")
        await _send(app, pilot, "/release v2.0", requests)
    assert "/release — Cut a release" in listing and str(release) in listing
    assert "review (name taken)" in listing
    assert "proj-skill" not in listing
    system = requests[0][0]["content"]
    assert f"- release: Cut a release ({release})" in system
    assert "proj-skill" not in system
    sent = requests[0][-1]["content"]
    assert sent.startswith('Use the "release" skill.') and str(release) in sent
    assert sent.endswith("\n\nv2.0")


@pytest.mark.parametrize("key,loaded", [("y", True), ("n", False)])
async def test_project_commands_and_skills_need_the_project_answer(
    tmp_path, monkeypatch, key, loaded
):
    # No AGENTS.md: project commands and skills alone still ask.
    app = _app(tmp_path, _setup(tmp_path))
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(ProjectContextPrompt)
        assert prompt._labels == ["1 command", "1 skill"]
        await pilot.press(key)
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.load_text("/proj-cmd x")
        await pilot.press("enter")
        await pilot.pause()
        if loaded:
            async with asyncio.timeout(3):
                while not requests or app.is_generating:
                    await pilot.pause()
        else:
            assert field.text == "/proj-cmd x"
            assert "Unknown command '/proj-cmd'" in app.query(Message).last()._content
        skills = await _note(app, pilot, "/skills")
    assert ("/proj-skill" in skills) is loaded
    if loaded:
        assert requests[0][-1]["content"] == "Project command x"
        assert "- proj-skill: Project skill" in requests[0][0]["content"]
    else:
        assert requests == []


async def test_user_command_waits_for_the_project_answer(tmp_path, monkeypatch):
    app = _app(tmp_path, _setup(tmp_path, agents=True))
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.focus()
        field.load_text("/fix-issue 7")
        await pilot.press("enter")
        await pilot.pause()
        assert field.text == "/fix-issue 7"
        assert requests == []
        await pilot.press("y")
        await pilot.pause()
        await _send(app, pilot, "/fix-issue 7", requests)
    assert "Use make test." in requests[0][0]["content"]
    assert requests[0][-1]["content"] == "Fix issue #7 and add a test."


async def test_model_reads_a_listed_skill_without_approval(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    context = _setup(tmp_path, remembered="always")
    app = _app(tmp_path, context)
    asked: list = []

    async def ask(approval):
        asked.append(approval)
        return "deny-once"

    monkeypatch.setattr(app, "_ask_approval", ask)
    user_skill = context.user_skills[0].path
    project_skill = context.project_skills[0].path
    other = tmp_path / "config" / "commands" / "review.md"

    for path in (user_skill, project_skill):
        arguments = json.dumps({"path": str(path)})
        assert await app._tool_allowed("read_file", arguments)
        policy = app._policy_context()
        result = execute_tool(
            "read_file",
            arguments,
            context=ToolContext(cwd=work, read_roots=read_roots("read_file", policy, None)),
        )
        assert "Steps." in result
    assert asked == []
    # Files beside the skills directory still ask.
    assert not await app._tool_allowed("read_file", json.dumps({"path": str(other)}))
    assert len(asked) == 1


async def test_skipped_project_skills_are_not_readable_without_approval(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    context = _setup(tmp_path, remembered="never")
    app = _app(tmp_path, context)
    asked: list = []

    async def ask(approval):
        asked.append(approval)
        return "deny-once"

    monkeypatch.setattr(app, "_ask_approval", ask)
    arguments = json.dumps({"path": str(context.project_skills[0].path)})
    assert not await app._tool_allowed("read_file", arguments)
    assert len(asked) == 1


async def test_a_user_skill_beats_a_project_command_of_the_same_name(tmp_path, monkeypatch):
    context = _setup(tmp_path, remembered="always")
    (context.root / ".drove" / "commands" / "release.md").write_text("project release")
    context = discover_project_context(
        context.root,
        user_commands=tmp_path / "config" / "commands",
        user_skills=tmp_path / "config" / "skills",
        remembered={str(context.root): "always"},
    )
    app = _app(tmp_path, context)
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        await _send(app, pilot, "/release", requests)
        help_text = await _note(app, pilot, "/help")
    assert requests[0][-1]["content"].startswith('Use the "release" skill.')
    assert ".drove/commands/release.md" in help_text.split("Ignored (name already taken):")[1]


async def test_descriptions_from_files_are_shown_literally(tmp_path):
    context = _setup(tmp_path, remembered="never")
    path = next(c.path for c in context.user_commands if c.name == "fix-issue")
    path.write_text(f"---\ndescription: Fix [b]it[/] {'x' * 200}\n---\nbody")
    context = discover_project_context(
        context.root,
        user_commands=path.parent,
        remembered={str(context.root): "never"},
    )
    app = _app(tmp_path, context)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.query_one(ChatInput).load_text("/fix")
        await pilot.pause()
        options = app.query_one("#autocomplete", OptionList)
        prompt = str(options.get_option_at_index(0).prompt)
        help_text = await _note(app, pilot, "/help")
    assert prompt.startswith("/fix-issue    command: Fix [b]it[/] xxx")
    # The highlighted row wraps its description; the description itself stays capped.
    words = " ".join(prompt.split())
    assert words.endswith("…") and len(words) < 130
    assert "Fix [b]it[/]" in help_text


async def test_enter_runs_the_highlighted_command(tmp_path, monkeypatch):
    app = _app(tmp_path, _setup(tmp_path, remembered="never"))
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.focus()
        await pilot.press("/", "h", "e")
        await pilot.pause()
        assert app._autocomplete_visible()
        await pilot.press("enter")
        await pilot.pause()
        assert field.text == ""
        assert not app._autocomplete_visible()
        assert app.query(Message).last()._content.startswith("Available commands:")

        # A custom command runs the same way, with one Enter.
        await pilot.press("/", "r", "e", "v")
        await pilot.pause()
        await pilot.press("enter")
        async with asyncio.timeout(3):
            while not requests or app.is_generating:
                await pilot.pause()
    assert requests[0][-1]["content"] == "Review the current diff."


async def test_enter_fills_in_a_command_that_needs_an_argument(tmp_path, monkeypatch):
    app = _app(tmp_path, _setup(tmp_path, remembered="never"))
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.focus()
        notes = len(app.query(Message))
        for keys, filled in ((("/", "r", "e", "n"), "/rename "), (("/", "f", "i"), "/fix-issue ")):
            field.clear()
            await pilot.press(*keys)
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert field.text == filled
            assert not app._autocomplete_visible()
        assert len(app.query(Message)) == notes
        await pilot.press("4", "2", "enter")
        async with asyncio.timeout(3):
            while not requests or app.is_generating:
                await pilot.pause()
    assert requests[0][-1]["content"] == "Fix issue #42 and add a test."


async def test_enter_runs_a_fully_typed_command_over_longer_matches(tmp_path, monkeypatch):
    context = _setup(tmp_path, remembered="never")
    (tmp_path / "config" / "commands" / "mod.md").write_text("Moderate this.")
    context = discover_project_context(
        tmp_path / "repo",
        user_commands=tmp_path / "config" / "commands",
        user_skills=tmp_path / "config" / "skills",
        remembered={str((tmp_path / "repo").resolve()): "never"},
        today=date(2026, 12, 8),
    )
    app = _app(tmp_path, context)
    requests = _capture(app, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.focus()
        await pilot.press("/", "m", "o", "d")
        await pilot.pause()
        options = app.query_one("#autocomplete", OptionList)
        ids = [options.get_option_at_index(i).id for i in range(options.option_count)]
        assert ids == ["/model", "/mod"]  # built-ins first, but the typed one is chosen
        assert app._highlighted_option() == "/mod"
        await pilot.press("enter")
        async with asyncio.timeout(3):
            while not requests or app.is_generating:
                await pilot.pause()
    assert requests[0][-1]["content"] == "Moderate this."


async def test_a_failed_full_command_keeps_its_draft_without_reopening_suggestions(tmp_path):
    app = _app(tmp_path, _setup(tmp_path, remembered="never"))
    async with app.run_test() as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.focus()
        await pilot.press(*"/rename")
        await pilot.pause()
        assert app._autocomplete_visible()
        await pilot.press("enter")
        await pilot.pause()
        assert field.text == "/rename"
        assert "Use /rename NAME" in app.query(Message).last()._content
        assert not app._autocomplete_visible()


async def test_commands_that_discard_work_need_a_second_enter(tmp_path):
    app = _app(tmp_path, _setup(tmp_path, remembered="never"))
    async with app.run_test() as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.focus()
        clear = AsyncMock()
        app._dispatch_command = clear  # type: ignore[method-assign]
        for keys, command in ((("/", "u"), "/undo"), (("/", "c", "l"), "/clear")):
            field.clear()
            await pilot.press(*keys, "enter")
            await pilot.pause()
            assert field.text == command
            clear.assert_not_called()
            await pilot.press("enter")
            await pilot.pause()
            clear.assert_awaited_once_with(command)
            clear.reset_mock()


async def test_an_upper_case_full_command_runs_as_typed(tmp_path):
    app = _app(tmp_path, _setup(tmp_path, remembered="never"))
    async with app.run_test() as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.focus()
        await pilot.press(*"/RENAME")
        await pilot.pause()
        assert app._highlighted_option() == "/rename"
        await pilot.press("enter")
        await pilot.pause()
        assert field.text == "/RENAME"  # not rewritten into "/rename "
        assert "Use /rename NAME" in app.query(Message).last()._content


async def test_clicking_a_command_suggestion_runs_it(tmp_path):
    app = _app(tmp_path, _setup(tmp_path, remembered="never"))
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        field = app.query_one(ChatInput)
        field.focus()
        await pilot.press("/", "h", "e")
        await pilot.pause()
        options = app.query_one("#autocomplete", OptionList)
        assert await pilot.click(options, offset=(2, 1))  # row 0 is the border
        await pilot.pause()
        assert field.text == ""
        assert app.query(Message).last()._content.startswith("Available commands:")
        assert isinstance(app.focused, ChatInput)
