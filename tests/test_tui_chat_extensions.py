"""Custom slash commands and skills inside drove chat."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from drove.project_context import ProjectContext, discover_project_context
from drove.tool_policy import read_roots
from drove.tools import ToolContext, execute_tool
from drove.tui.go_client import GoChat
from tests.chat_helpers import answer, idle, notes, shutdown_chat, submit, until


def _skill(directory: Path, folder: str, name: str, description: str) -> Path:
    path = directory / folder / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\nSteps.\n")
    return path.resolve()


def _setup(
    tmp_path: Path, *, remembered: str | None = None, agents: bool = False
) -> ProjectContext:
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


def _chat(tmp_path: Path, context: ProjectContext, **kwargs: Any) -> GoChat:
    return GoChat(
        "http://localhost:8080", "m", tmp_path / "sessions", None, project_context=context, **kwargs
    )


def _capture(chat: GoChat, monkeypatch: pytest.MonkeyPatch) -> list[list[dict[str, Any]]]:
    requests: list[list[dict[str, Any]]] = []

    async def stream(messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(message) for message in messages])
        yield {"kind": "content", "chunk": "reply"}

    monkeypatch.setattr(chat, "_stream_chat", stream)
    return requests


@asynccontextmanager
async def _running(
    tmp_path: Path, context: ProjectContext, monkeypatch: pytest.MonkeyPatch, **kwargs: Any
) -> AsyncIterator[tuple[GoChat, list[list[dict[str, Any]]]]]:
    chat = _chat(tmp_path, context, **kwargs)
    requests = _capture(chat, monkeypatch)
    await chat.start()
    await idle(chat)
    try:
        yield chat, requests
    finally:
        await shutdown_chat(chat)


def _drafts(frame: dict[str, Any]) -> list[str]:
    return [e["Value"] for e in frame.get("Events", []) if e.get("Kind") == "draft"]


async def test_command_sends_expanded_text_with_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _running(tmp_path, _setup(tmp_path, remembered="never"), monkeypatch) as (
        chat,
        requests,
    ):
        await submit(chat, "/fix-issue 42")
        await submit(chat, "/review Look at Tests")
    assert requests[0][-1] == {"role": "user", "content": "Fix issue #42 and add a test."}
    assert requests[1][-1]["content"] == "Review the current diff.\n\nLook at Tests"


async def test_edits_to_a_command_file_apply_without_restarting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _setup(tmp_path, remembered="never")
    review = next(c.path for c in context.user_commands if c.name == "review")
    async with _running(tmp_path, context, monkeypatch) as (chat, requests):
        review.write_text("Edited review.")
        await submit(chat, "/review")
        review.unlink()
        frame = await submit(chat, "/review")
        assert _drafts(frame) == ["/review"]  # the draft stays when the file is gone
        assert "the file for /review is missing or empty" in notes(chat)[-1]
    assert requests[0][-1]["content"] == "Edited review."


async def test_commands_metadata_and_help_show_descriptions_and_built_ins_win(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _running(tmp_path, _setup(tmp_path, remembered="never"), monkeypatch) as (chat, _):
        first = chat.frame()
        commands = {cmd["Name"]: cmd for cmd in first["Commands"]}
        assert commands["/fix-issue"]["Description"] == "command: Fix a GitHub issue"
        assert commands["/fix-issue"]["NeedsArg"] is True
        assert commands["/fix-issue"]["Confirm"] is False
        assert commands["/review"]["Description"].startswith("command: ")
        assert commands["/review"]["NeedsArg"] is False
        assert commands["/release"]["Description"] == "skill: Cut a release"
        assert commands["/release"]["NeedsArg"] is False
        assert commands["/help"]["Description"] == chat._COMMANDS["/help"]

        await submit(chat, "/help")
        help_text = notes(chat)[-1]
    assert "Available commands:" in help_text
    assert "/fix-issue" in help_text and "Fix a GitHub issue" in help_text
    assert "Ignored (name already taken):" in help_text
    assert "/help" in help_text.split("Ignored (name already taken):")[1]
    assert "commands/help.md" in help_text
    assert "skills/review/SKILL.md" in help_text  # the review command beats the skill


async def test_skills_are_listed_and_named_in_the_system_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _setup(tmp_path, remembered="never")
    release = context.user_skills[0].path
    async with _running(tmp_path, context, monkeypatch) as (chat, requests):
        await submit(chat, "/skills")
        listing = notes(chat)[-1]
        await submit(chat, "/release v2.0")
    assert "/release — Cut a release" in listing and str(release) in listing
    assert "review (name taken)" in listing
    assert "proj-skill" not in listing
    system = requests[0][0]["content"]
    assert f"- release: Cut a release ({release})" in system
    assert "proj-skill" not in system
    sent = requests[0][-1]["content"]
    assert sent.startswith('Use the "release" skill.') and str(release) in sent
    assert sent.endswith("\n\nv2.0")


@pytest.mark.parametrize("choice,loaded", [("load-once", True), ("skip-once", False)])
async def test_project_commands_and_skills_need_the_project_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, choice: str, loaded: bool
) -> None:
    # No AGENTS.md: project commands and skills alone still ask.
    async with _running(tmp_path, _setup(tmp_path), monkeypatch) as (chat, requests):
        await until(lambda: chat.dialogs)
        first = chat.frame()
        dialog = first["Dialog"]
        assert dialog is not None and dialog["Kind"] == "project"
        assert "1 command, 1 skill" in dialog["Body"]
        assert "/proj-cmd" not in {cmd["Name"] for cmd in first["Commands"]}

        after = await answer(chat, dialog, choice)
        assert ("/proj-cmd" in {cmd["Name"] for cmd in after["Commands"]}) is loaded

        frame = await submit(chat, "/proj-cmd x")
        if not loaded:
            assert _drafts(frame) == ["/proj-cmd x"]
            assert "Unknown command '/proj-cmd'" in notes(chat)[-1]

        await submit(chat, "/skills")
        skills = notes(chat)[-1]
    assert ("/proj-skill" in skills) is loaded
    if loaded:
        assert requests[0][-1]["content"] == "Project command x"
        assert "- proj-skill: Project skill" in requests[0][0]["content"]
    else:
        assert requests == []


async def test_user_command_waits_for_the_project_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _running(tmp_path, _setup(tmp_path, agents=True), monkeypatch) as (chat, requests):
        await until(lambda: chat.dialogs)
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "project"

        await chat.handle({"Kind": "submit", "Value": "/fix-issue 7"})
        assert _drafts(chat.frame()) == ["/fix-issue 7"]
        assert requests == []

        await answer(chat, dialog, "load-once")
        await submit(chat, "/fix-issue 7")
    assert "Use make test." in requests[0][0]["content"]
    assert requests[0][-1]["content"] == "Fix issue #7 and add a test."


async def test_model_reads_a_listed_skill_without_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    context = _setup(tmp_path, remembered="always")
    chat = _chat(tmp_path, context)
    asked: list[Any] = []

    async def ask(approval: Any) -> str:
        asked.append(approval)
        return "deny-once"

    monkeypatch.setattr(chat, "_ask_approval", ask)
    user_skill = context.user_skills[0].path
    project_skill = context.project_skills[0].path
    other = tmp_path / "config" / "commands" / "review.md"

    try:
        for path in (user_skill, project_skill):
            arguments = json.dumps({"path": str(path)})
            assert await chat._tool_allowed("read_file", arguments)
            policy = chat._policy_context()
            result = execute_tool(
                "read_file",
                arguments,
                context=ToolContext(cwd=work, read_roots=read_roots("read_file", policy, None)),
            )
            assert "Steps." in result
        assert asked == []
        # Files beside the skills directory still ask.
        assert not await chat._tool_allowed("read_file", json.dumps({"path": str(other)}))
        assert len(asked) == 1
    finally:
        await shutdown_chat(chat)


async def test_skipped_project_skills_are_not_readable_without_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    context = _setup(tmp_path, remembered="never")
    chat = _chat(tmp_path, context)
    asked: list[Any] = []

    async def ask(approval: Any) -> str:
        asked.append(approval)
        return "deny-once"

    monkeypatch.setattr(chat, "_ask_approval", ask)
    arguments = json.dumps({"path": str(context.project_skills[0].path)})
    try:
        assert not await chat._tool_allowed("read_file", arguments)
        assert len(asked) == 1
    finally:
        await shutdown_chat(chat)


async def test_a_user_skill_beats_a_project_command_of_the_same_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _setup(tmp_path, remembered="always")
    assert context.root is not None
    (context.root / ".drove" / "commands" / "release.md").write_text("project release")
    context = discover_project_context(
        context.root,
        user_commands=tmp_path / "config" / "commands",
        user_skills=tmp_path / "config" / "skills",
        remembered={str(context.root): "always"},
    )
    async with _running(tmp_path, context, monkeypatch) as (chat, requests):
        await submit(chat, "/release")
        await submit(chat, "/help")
        help_text = notes(chat)[-1]
    assert requests[0][-1]["content"].startswith('Use the "release" skill.')
    assert ".drove/commands/release.md" in help_text.split("Ignored (name already taken):")[1]


async def test_descriptions_from_files_are_shown_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _setup(tmp_path, remembered="never")
    assert context.root is not None
    path = next(c.path for c in context.user_commands if c.name == "fix-issue")
    path.write_text(f"---\ndescription: Fix [b]it[/] {'x' * 200}\n---\nbody")
    context = discover_project_context(
        context.root,
        user_commands=path.parent,
        remembered={str(context.root): "never"},
    )
    async with _running(tmp_path, context, monkeypatch) as (chat, _):
        commands = {cmd["Name"]: cmd for cmd in chat.frame()["Commands"]}
        desc = commands["/fix-issue"]["Description"]
        await submit(chat, "/help")
        help_text = notes(chat)[-1]
    assert desc.startswith("command: Fix [b]it[/] xxx")
    assert desc.endswith("…") and len(desc) < 130
    assert "Fix [b]it[/]" in help_text


async def test_commands_expose_needs_arg_and_confirm_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _running(tmp_path, _setup(tmp_path, remembered="never"), monkeypatch) as (chat, _):
        commands = {cmd["Name"]: cmd for cmd in chat.frame()["Commands"]}
        assert commands["/rename"]["NeedsArg"] is True
        assert commands["/fix-issue"]["NeedsArg"] is True
        assert commands["/help"]["NeedsArg"] is False
        assert commands["/review"]["NeedsArg"] is False
        for destructive in ("/undo", "/clear", "/new"):
            assert commands[destructive]["Confirm"] is True
        for safe in ("/help", "/rename", "/fix-issue", "/review"):
            assert commands[safe]["Confirm"] is False


async def test_custom_command_sharing_prefix_with_builtin_runs_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(tmp_path, remembered="never")
    (tmp_path / "config" / "commands" / "mod.md").write_text("Moderate this.")
    context = discover_project_context(
        tmp_path / "repo",
        user_commands=tmp_path / "config" / "commands",
        user_skills=tmp_path / "config" / "skills",
        remembered={str((tmp_path / "repo").resolve()): "never"},
        today=date(2026, 12, 8),
    )
    async with _running(tmp_path, context, monkeypatch) as (chat, requests):
        names = [cmd["Name"] for cmd in chat.frame()["Commands"]]
        assert "/model" in names and "/mod" in names
        assert names.index("/model") < names.index("/mod")
        await submit(chat, "/mod")
    assert requests[0][-1]["content"] == "Moderate this."


@pytest.mark.parametrize("typed", ["/rename", "/RENAME"])
async def test_failed_command_keeps_its_draft_as_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, typed: str
) -> None:
    async with _running(tmp_path, _setup(tmp_path, remembered="never"), monkeypatch) as (chat, _):
        frame = await submit(chat, typed)
        assert _drafts(frame) == [typed]
        assert "Use /rename NAME" in notes(chat)[-1]
