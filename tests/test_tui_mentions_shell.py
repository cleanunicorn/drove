"""Workspace file listing and ``!cmd`` shell passthrough in drove chat."""

import asyncio
import os
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from drove.tool_policy import TOOL_OUTPUT_LIMIT
from drove.tui.go_client import GoChat
from drove.tui.widgets import ShellCommandEntry
from tests.chat_helpers import idle, messages, notes, shutdown_chat, submit, until

FILES = ["README.md", "docs/cli.md", "src/drove/tui/app.py", "tests/test_tui.py", "a[b].py"]


@asynccontextmanager
async def running_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: list[str] | None = None
) -> AsyncIterator[tuple[GoChat, list[Path], list[list[dict[str, Any]]]]]:
    chat = GoChat("http://localhost:8080", "m", tmp_path, None)
    chat._cwd = tmp_path
    listed: list[Path] = []

    def list_files(cwd: Path) -> list[str]:
        listed.append(cwd)
        return list(FILES if files is None else files)

    monkeypatch.setattr("drove.tui.list_files", list_files)
    requests: list[list[dict[str, Any]]] = []

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(message) for message in msgs])
        yield {"kind": "content", "chunk": "reply"}

    monkeypatch.setattr(chat, "_stream_chat", stream)
    await chat.start()
    await idle(chat)
    chat.frame()
    try:
        yield chat, listed, requests
    finally:
        await shutdown_chat(chat)


def shell_entries(chat: GoChat) -> list[ShellCommandEntry]:
    return [item for item in chat.items if isinstance(item, ShellCommandEntry)]


def draft_events(frame: dict[str, Any]) -> list[str]:
    return [e["Value"] for e in frame.get("Events", []) if e.get("Kind") == "draft"]


# ── @file workspace listing ───────────────────────────────────────────────────


async def test_files_action_returns_workspace_files_literally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, listed, _):
        await chat.handle({"Kind": "files"})
        await idle(chat)
        frame = chat.frame()
        assert listed == [tmp_path]
        assert {"Kind": "files", "Value": "", "Values": FILES} in frame["Events"]


async def test_files_action_lists_real_files_and_respects_gitignore(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("secret.env\n")
    (tmp_path / "secret.env").write_text("x")
    (tmp_path / "notes.md").write_text("x")
    chat = GoChat("http://localhost:8080", "m", tmp_path, None)
    chat._cwd = tmp_path
    await chat.start()
    await idle(chat)
    chat.frame()
    try:
        await chat.handle({"Kind": "files"})
        await idle(chat)
        assert {"Kind": "files", "Value": "", "Values": [".gitignore", "notes.md"]} in chat.frame()[
            "Events"
        ]
    finally:
        await shutdown_chat(chat)


# ── !cmd ──────────────────────────────────────────────────────────────────────


async def test_bang_runs_in_cwd_and_its_output_goes_with_the_next_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        frame = await submit(chat, "!pwd")
        assert not draft_events(frame)
        assert not requests  # nothing is sent until the next message
        [entry] = shell_entries(chat)
        assert entry.state == "done"
        assert entry.output == f"{tmp_path}\n"
        assert "exit 0" in entry._title_text()

        await submit(chat, "what is this directory?")
        assert requests[0][-1] == {
            "role": "user",
            "content": f"I ran this command in my shell (exit 0):\n$ pwd\n{tmp_path}\n"
            "\nwhat is this directory?",
            "typed": "what is this directory?",  # local: stripped before sending
        }
        # The bubble shows what was typed; the output is only sent once
        assert messages(chat, "user")[-1].source_text == "what is this directory?"
        assert chat._shell_context == []

        await submit(chat, "again")
        assert requests[1][-1] == {"role": "user", "content": "again"}


async def test_outputs_of_several_commands_go_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        for command in ["!echo one", "!echo two"]:
            await submit(chat, command)
        await submit(chat, "go")
        content = requests[0][-1]["content"]
        assert content.index("$ echo one\none\n") < content.index("$ echo two\ntwo\n")
        assert content.endswith("\ngo")


async def test_double_bang_runs_without_sharing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        await submit(chat, "!!echo private")
        [entry] = shell_entries(chat)
        assert entry.output == "private\n"
        assert "not shared" in entry._title_text()

        await submit(chat, "hello")
        assert requests[0][-1] == {"role": "user", "content": "hello"}
        assert "private" not in str(requests)


@pytest.mark.parametrize(
    "draft,expected", [("\\!important", "!important"), ("\\!!x", "!!x"), ("\\!", "!")]
)
async def test_escaped_bang_sends_a_literal_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, draft: str, expected: str
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        await submit(chat, draft)
        assert requests[0][-1] == {"role": "user", "content": expected}
        assert not shell_entries(chat)


@pytest.mark.parametrize("draft", ["!", "!!", "!   "])
async def test_empty_command_keeps_the_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, draft: str
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        frame = await submit(chat, draft)
        assert draft_events(frame) == [draft]
        assert "Type a command" in notes(chat)[-1]
        assert not shell_entries(chat) and not requests


async def test_escape_stops_a_long_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pid_file = tmp_path / "pid"
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        timer = asyncio.create_task(chat.tick())
        try:
            await chat.handle(
                {"Kind": "submit", "Value": f"!echo $$ > {pid_file}; echo started; sleep 30"}
            )
            await until(lambda: pid_file.exists() and pid_file.read_text().strip() != "")
            [entry] = shell_entries(chat)
            await until(lambda: "started" in (entry._live_output or ""))
            await chat.handle({"Kind": "stop"})
            await idle(chat)
        finally:
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)

        assert entry.state == "stopped"
        assert "not shared" in entry._title_text()
        pid = int(pid_file.read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        # A stopped command is not shared
        await submit(chat, "next")
        assert requests[0][-1] == {"role": "user", "content": "next"}


async def test_nonzero_exit_is_shown_and_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        frame = await submit(chat, "!echo oops >&2; exit 3")
        [entry] = shell_entries(chat)
        assert entry.state == "failed"
        assert entry._title_text().startswith("✗ $ echo oops >&2; exit 3 → exit 3")
        assert entry.output.strip() == "oops"
        [row] = [e for e in frame["Entries"] if e["Role"] == "shell"]
        assert row["Tail"] == "oops"

        await submit(chat, "why?")
        content = requests[0][-1]["content"]
        assert content.startswith("I ran this command in my shell (exit 3):\n")
        assert "oops\n" in content


async def test_shared_output_is_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        for _ in range(3):  # each command is capped, and so is their sum
            await submit(chat, "!yes x | head -c 200000")
        await submit(chat, "summarize")
        content = requests[0][-1]["content"]
        assert content.endswith("\nsummarize")
        assert len(content.encode()) <= TOOL_OUTPUT_LIMIT + len("\nsummarize")


async def test_bang_is_refused_while_a_reply_is_generating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, _):
        chat.is_generating = True
        try:
            await chat.handle({"Kind": "submit", "Value": "!echo hi"})
            await until(lambda: notes(chat))
            frame = chat.frame()
            assert draft_events(frame) == ["!echo hi"]
            assert "Wait for the reply" in notes(chat)[-1]
            assert not shell_entries(chat) and chat._shell_run is None
        finally:
            chat.is_generating = False
        await idle(chat)


async def test_message_sent_while_a_command_runs_waits_for_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        # Hold the command until both submissions arrive, even on a busy test runner.
        command = "while [ ! -f release ]; do sleep 0.05; done; echo done"
        await chat.handle({"Kind": "submit", "Value": "!" + command})
        try:
            assert chat._shell_run is not None
            await chat.handle({"Kind": "submit", "Value": "check it"})
            assert [prompt.text for prompt in chat._queue] == ["check it"]
            assert not requests
            await chat.handle({"Kind": "submit", "Value": "!echo second"})
            await until(lambda: notes(chat))
            assert "already running" in notes(chat)[-1]
        finally:
            (tmp_path / "release").touch()

        await idle(chat)
        content = requests[0][-1]["content"]
        assert content.endswith(f"$ {command}\ndone\n\ncheck it")


async def test_new_conversation_drops_pending_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        frame = await submit(chat, "!echo old")
        assert len(chat._shell_context) == 1
        assert "1 command output go with your next message" in frame["Status"]
        await submit(chat, "/new")
        assert not chat._shell_context
        await submit(chat, "fresh")
        assert requests[0][-1] == {"role": "user", "content": "fresh"}


async def test_session_commands_wait_for_a_running_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, _):
        session = chat._session
        await chat.handle({"Kind": "submit", "Value": "!sleep 30"})
        try:
            await until(lambda: chat._shell_run is not None)
            await chat.handle({"Kind": "submit", "Value": "/new"})
            await until(lambda: notes(chat))
            assert chat._session is session
            assert "Wait for the command" in notes(chat)[-1]
        finally:
            await chat.handle({"Kind": "stop"})
            await idle(chat)


async def test_private_command_runs_beside_a_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        replying = asyncio.Event()

        async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
            requests.append(msgs)
            yield {"kind": "content", "chunk": "partial"}
            replying.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(chat, "_stream_chat", stream)
        timer = asyncio.create_task(chat.tick())
        try:
            await chat.handle({"Kind": "submit", "Value": "!!echo private; sleep 30"})
            await until(lambda: "private" in chat._shell_tail)
            await chat.handle({"Kind": "submit", "Value": "hello"})
            await asyncio.wait_for(replying.wait(), 2)
            assert not chat._queue and requests[0][-1]["content"] == "hello"
            frame = chat.frame()
            assert "echo private" in frame["Status"] and "echo private" not in frame["Activity"]
            [row] = [e for e in frame["Entries"] if e["Role"] == "shell"]
            assert row["State"] == "running" and "private" in row["Tail"]

            await chat.handle({"Kind": "submit", "Value": "queued"})
            await chat.handle({"Kind": "stop"})  # the reply first
            await until(lambda: not chat.is_generating)
            assert chat._shell_run is not None and not chat._shell_run.stop.is_set()
            await chat.handle({"Kind": "stop"})  # then the command
            await idle(chat)
            assert chat._shell_run is None
            assert chat._queue_paused and len(chat._queue) == 1
        finally:
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)


async def test_quit_beside_a_private_command_saves_the_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, _):
        replying = asyncio.Event()

        async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
            yield {"kind": "content", "chunk": "partial"}
            replying.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "!!sleep 30"})
        await until(lambda: chat._shell_run is not None)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(replying.wait(), 2)
        await chat.handle({"Kind": "quit"})
        await asyncio.wait_for(chat.closed.wait(), 5)
        assert chat._history[-1]["content"] == "partial" and chat._history[-1]["stopped"]
        assert not chat.is_generating


async def test_stopping_a_command_pauses_messages_queued_behind_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        await chat.handle({"Kind": "submit", "Value": "!sleep 30"})
        try:
            await until(lambda: chat._shell_run is not None)
            await chat.handle({"Kind": "submit", "Value": "about that output"})
        finally:
            await chat.handle({"Kind": "stop"})
            await idle(chat)
        assert [prompt.text for prompt in chat._queue] == ["about that output"]
        assert chat._queue_paused
        assert not requests


@pytest.mark.parametrize(
    "sent,restored",
    [("\\!echo hi", "\\!echo hi"), ("//help", "//help"), ("plain", "plain")],
)
async def test_undo_restores_an_escaped_message_still_escaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sent: str, restored: str
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, _):
        await submit(chat, sent)
        frame = await submit(chat, "/undo")
        assert draft_events(frame) == [restored]
        assert not shell_entries(chat)  # restoring never runs a command


async def test_undo_restores_what_was_typed_without_shared_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running_chat(tmp_path, monkeypatch) as (chat, _, requests):
        await submit(chat, "!echo shared")
        await submit(chat, "look at this")
        assert "shared" in requests[0][-1]["content"]
        frame = await submit(chat, "/undo")
        assert draft_events(frame) == ["look at this"]
