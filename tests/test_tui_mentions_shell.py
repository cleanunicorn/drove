"""Composer shortcuts: @ picks a file path, !cmd runs a shell command and shares its output."""

import asyncio
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from textual.content import Content
from textual.widgets import OptionList

from drove.tool_policy import TOOL_OUTPUT_LIMIT
from drove.tui import ChatApp, ChatInput, Message, ShellCommandEntry

FILES = ["README.md", "docs/cli.md", "src/drove/tui/app.py", "tests/test_tui.py", "a[b].py"]


async def wait_for(pilot: Any, condition: Callable[[], bool], seconds: float = 5) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await pilot.pause()


def make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: list[str] | None = None):
    app = ChatApp("http://localhost:8080", "m", tmp_path, None)
    app._cwd = tmp_path
    listed: list[Path] = []

    def list_files(cwd: Path) -> list[str]:
        listed.append(cwd)
        return list(FILES if files is None else files)

    monkeypatch.setattr("drove.tui.list_files", list_files)
    requests: list[list[dict[str, Any]]] = []

    async def stream(messages):
        requests.append([dict(message) for message in messages])
        yield {"kind": "content", "chunk": "reply"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    return app, listed, requests


def picker(app: ChatApp) -> OptionList:
    return app.query_one("#autocomplete", OptionList)


def shown(app: ChatApp) -> list[str | None]:
    ac = picker(app)
    if not ac.has_class("visible"):
        return []
    return [ac.get_option_at_index(i).id for i in range(ac.option_count)]


# ── @file ─────────────────────────────────────────────────────────────────────


async def test_at_opens_the_file_picker_and_filters_as_you_type(tmp_path, monkeypatch):
    app, listed, _ = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.insert("look at @")
        await wait_for(pilot, lambda: bool(shown(app)))
        assert shown(app) == FILES
        assert listed == [tmp_path]

        field.insert("tui")
        await wait_for(pilot, lambda: shown(app) == ["tests/test_tui.py", "src/drove/tui/app.py"])
        field.insert("zzz")
        await wait_for(pilot, lambda: not shown(app))


@pytest.mark.parametrize("key", ["enter", "tab"])
async def test_choosing_a_file_inserts_its_relative_path(tmp_path, monkeypatch, key):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.load_text("explain  please")
        field.cursor_location = (0, len("explain "))
        field.insert("@cli.")  # mid-draft: only the mention under the cursor is replaced
        await wait_for(pilot, lambda: shown(app) == ["docs/cli.md"])
        await pilot.press(key)
        await pilot.pause()

        assert field.text == "explain docs/cli.md  please"
        assert not shown(app)
        assert not requests  # Enter picked the file; it did not send the message
        assert not app.is_generating


async def test_down_then_enter_picks_the_highlighted_file(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.insert("@")
        await wait_for(pilot, lambda: bool(shown(app)))
        await pilot.press("down", "enter")
        await pilot.pause()
        assert field.text == "docs/cli.md "


async def test_escape_closes_the_file_picker_and_keeps_the_draft(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.insert("see @READ")
        await wait_for(pilot, lambda: bool(shown(app)))
        await pilot.press("escape")
        await pilot.pause()
        assert not shown(app)
        assert field.text == "see @READ"
        # With the picker closed, Enter sends the draft as typed
        await pilot.press("enter")
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        assert requests[0][-1] == {"role": "user", "content": "see @READ"}


async def test_at_inside_a_word_does_not_open_the_picker(tmp_path, monkeypatch):
    app, listed, _ = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        app.query_one(ChatInput).insert("mail me@example")
        await pilot.pause()
        await app.workers.wait_for_complete()
        assert not shown(app)
        assert listed == []


async def test_file_names_are_shown_literally(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        app.query_one(ChatInput).insert("@a[b")
        await wait_for(pilot, lambda: shown(app) == ["a[b].py"])
        prompt = picker(app).get_option_at_index(0).prompt
        assert isinstance(prompt, Content)
        assert prompt.plain == "a[b].py"
        assert not prompt.spans


async def test_picker_lists_real_files_and_respects_gitignore(tmp_path, monkeypatch):
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("secret.env\n")
    (tmp_path / "secret.env").write_text("x")
    (tmp_path / "notes.md").write_text("x")
    app = ChatApp("http://localhost:8080", "m", tmp_path, None)
    app._cwd = tmp_path
    async with app.run_test() as pilot:
        app.query_one(ChatInput).insert("@")
        await wait_for(pilot, lambda: bool(shown(app)))
        assert shown(app) == [".gitignore", "notes.md"]


async def test_slash_autocomplete_still_fills_commands(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.insert("/he")
        await pilot.pause()
        assert shown(app) == ["/help"]
        await pilot.press("tab")
        assert field.text == "/help"


# ── !cmd ──────────────────────────────────────────────────────────────────────


def entries(app: ChatApp) -> list[ShellCommandEntry]:
    return list(app.query(ShellCommandEntry))


async def run_in_composer(pilot: Any, app: ChatApp, text: str) -> None:
    app.query_one(ChatInput).load_text(text)
    await pilot.press("enter")
    await pilot.pause()


async def wait_idle(pilot: Any, app: ChatApp) -> None:
    await wait_for(pilot, lambda: app._shell_run is None and not app.is_generating)


async def test_bang_runs_in_cwd_and_its_output_goes_with_the_next_message(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await run_in_composer(pilot, app, "!pwd")
        await wait_idle(pilot, app)
        assert app.query_one(ChatInput).text == ""
        assert not requests  # nothing is sent until the next message
        [entry] = entries(app)
        assert entry.state == "done"
        assert entry.output == f"{tmp_path}\n"
        assert "exit 0" in entry._title_text()

        await run_in_composer(pilot, app, "what is this directory?")
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)

        assert requests[0][-1] == {
            "role": "user",
            "content": f"I ran this command in my shell (exit 0):\n$ pwd\n{tmp_path}\n"
            "\nwhat is this directory?",
            "typed": "what is this directory?",  # local: stripped before sending
        }
        # The bubble shows what was typed; the output is only sent once
        users = [m for m in app.query(Message) if m._role == "user"]
        assert users[-1]._content == "what is this directory?"
        assert app._shell_context == []
        await run_in_composer(pilot, app, "again")
        await wait_for(pilot, lambda: len(requests) == 2 and not app.is_generating)
        assert requests[1][-1] == {"role": "user", "content": "again"}


async def test_outputs_of_several_commands_go_together(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        for command in ["!echo one", "!echo two"]:
            await run_in_composer(pilot, app, command)
            await wait_idle(pilot, app)
        await run_in_composer(pilot, app, "go")
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        content = requests[0][-1]["content"]
        assert content.index("$ echo one\none\n") < content.index("$ echo two\ntwo\n")
        assert content.endswith("\ngo")


async def test_double_bang_runs_without_sharing(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await run_in_composer(pilot, app, "!!echo private")
        await wait_idle(pilot, app)
        [entry] = entries(app)
        assert entry.output == "private\n"
        assert "not shared" in entry._title_text()

        await run_in_composer(pilot, app, "hello")
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        assert requests[0][-1] == {"role": "user", "content": "hello"}
        assert "private" not in str(requests)


@pytest.mark.parametrize(
    "draft,expected", [("\\!important", "!important"), ("\\!!x", "!!x"), ("\\!", "!")]
)
async def test_escaped_bang_sends_a_literal_message(tmp_path, monkeypatch, draft, expected):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await run_in_composer(pilot, app, draft)
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        assert requests[0][-1] == {"role": "user", "content": expected}
        assert not entries(app)


@pytest.mark.parametrize("draft", ["!", "!!", "!   "])
async def test_empty_command_keeps_the_draft(tmp_path, monkeypatch, draft):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await run_in_composer(pilot, app, draft)
        await pilot.pause()
        assert app.query_one(ChatInput).text == draft
        assert "Type a command" in app.query(Message).last()._content
        assert not entries(app) and not requests


async def test_escape_stops_a_long_command(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    pid_file = tmp_path / "pid"
    async with app.run_test() as pilot:
        await run_in_composer(pilot, app, f"!echo $$ > {pid_file}; echo started; sleep 30")
        await wait_for(pilot, lambda: pid_file.exists() and pid_file.read_text().strip() != "")
        [entry] = entries(app)
        await wait_for(pilot, lambda: "started" in entry.query_one(".tool-output").render().plain)
        await pilot.press("escape")
        await wait_idle(pilot, app)

        assert entry.state == "stopped"
        assert "not shared" in entry._title_text()
        pid = int(pid_file.read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        # A stopped command is not shared
        await run_in_composer(pilot, app, "next")
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        assert requests[0][-1] == {"role": "user", "content": "next"}


async def test_nonzero_exit_is_shown_and_shared(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await run_in_composer(pilot, app, "!echo oops >&2; exit 3")
        await wait_idle(pilot, app)
        [entry] = entries(app)
        assert entry.state == "failed"
        assert entry._title_text().startswith("✗ $ echo oops >&2; exit 3 → exit 3")
        assert entry.query_one(".tool-output").render().plain == "oops"

        await run_in_composer(pilot, app, "why?")
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        content = requests[0][-1]["content"]
        assert content.startswith("I ran this command in my shell (exit 3):\n")
        assert "oops\n" in content


async def test_shared_output_is_capped(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        for _ in range(3):  # each command is capped, and so is their sum
            await run_in_composer(pilot, app, "!yes x | head -c 200000")
            await wait_idle(pilot, app)
        await run_in_composer(pilot, app, "summarize")
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        content = requests[0][-1]["content"]
        assert content.endswith("\nsummarize")
        assert len(content.encode()) <= TOOL_OUTPUT_LIMIT + len("\nsummarize")


async def test_bang_is_refused_while_a_reply_is_generating(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        app.is_generating = True
        await run_in_composer(pilot, app, "!echo hi")
        await pilot.pause()
        assert app.query_one(ChatInput).text == "!echo hi"
        assert "Wait for the reply" in app.query(Message).last()._content
        assert not entries(app) and app._shell_run is None
        app.is_generating = False


async def test_message_sent_while_a_command_runs_waits_for_its_output(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        # Hold the command until both submissions arrive, even on a busy test runner.
        command = "while [ ! -f release ]; do sleep 0.05; done; echo done"
        await run_in_composer(pilot, app, "!" + command)
        try:
            assert app._shell_run is not None
            await run_in_composer(pilot, app, "check it")
            assert [prompt.text for prompt in app._queue] == ["check it"]
            assert not requests
            await run_in_composer(pilot, app, "!echo second")
            assert "already running" in app.query(Message).last()._content
        finally:
            (tmp_path / "release").touch()

        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        content = requests[0][-1]["content"]
        assert content.endswith(f"$ {command}\ndone\n\ncheck it")


async def test_new_conversation_drops_pending_output(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await run_in_composer(pilot, app, "!echo old")
        await wait_idle(pilot, app)
        assert len(app._shell_context) == 1
        status = app.query_one("#status-label").render().plain
        assert "1 command output go with your next message" in status
        await run_in_composer(pilot, app, "/new")
        await wait_for(pilot, lambda: not app._shell_context)
        await run_in_composer(pilot, app, "fresh")
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        assert requests[0][-1] == {"role": "user", "content": "fresh"}


async def test_session_commands_wait_for_a_running_command(tmp_path, monkeypatch):
    app, _, _ = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        session = app._session
        await run_in_composer(pilot, app, "!sleep 30")
        await run_in_composer(pilot, app, "/new")
        await pilot.pause()
        assert app._session is session
        assert "Wait for the command" in app.query(Message).last()._content
        await pilot.press("escape")
        await wait_idle(pilot, app)


async def test_stopping_a_command_pauses_messages_queued_behind_it(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await run_in_composer(pilot, app, "!sleep 30")
        await run_in_composer(pilot, app, "about that output")
        await pilot.press("escape")
        await wait_idle(pilot, app)
        assert [prompt.text for prompt in app._queue] == ["about that output"]
        assert app._queue_paused
        assert not requests


@pytest.mark.parametrize(
    "sent,restored",
    [("\\!echo hi", "\\!echo hi"), ("//help", "//help"), ("plain", "plain")],
)
async def test_undo_restores_an_escaped_message_still_escaped(
    tmp_path, monkeypatch, sent, restored
):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await run_in_composer(pilot, app, sent)
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        await run_in_composer(pilot, app, "/undo")
        await wait_for(pilot, lambda: app.query_one(ChatInput).text != "")
        assert app.query_one(ChatInput).text == restored
        assert not entries(app)  # restoring never runs a command


async def test_undo_restores_what_was_typed_without_shared_output(tmp_path, monkeypatch):
    app, _, requests = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await run_in_composer(pilot, app, "!echo shared")
        await wait_idle(pilot, app)
        await run_in_composer(pilot, app, "look at this")
        await wait_for(pilot, lambda: bool(requests) and not app.is_generating)
        assert "shared" in requests[0][-1]["content"]
        await run_in_composer(pilot, app, "/undo")
        await wait_for(pilot, lambda: app.query_one(ChatInput).text != "")
        assert app.query_one(ChatInput).text == "look at this"
