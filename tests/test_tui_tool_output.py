"""Full tool output on demand: Ctrl+O expansion toggle, live streaming, and truncation."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from drove.compaction import outgoing_messages
from drove.sessions import Session, new_session
from drove.tool_policy import TOOL_OUTPUT_LIMIT, TRUNCATION_NOTICE
from drove.tui import ToolCallEntry, ToolOutputTail
from drove.tui.go_client import GoChat
from tests.chat_helpers import idle, shutdown_chat, submit, tools, until

LINES = "\n".join(f"line {i}" for i in range(200))


def tool_session(count: int, output: str = LINES) -> Session:
    session = new_session("test-model")
    for i in range(count):
        session.messages += [
            {"role": "user", "content": f"run {i}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "shell_execute", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"c{i}", "content": output},
            {"role": "assistant", "content": "done"},
        ]
    return session


@asynccontextmanager
async def _open_chat(tmp_path: Path, *, session: Session | None = None) -> AsyncIterator[GoChat]:
    chat = GoChat("http://localhost:8080", "test-model", tmp_path, None, resume_session=session)
    try:
        if session is not None:
            await chat.start()
        yield chat
    finally:
        await shutdown_chat(chat)


def shell_then_reply(requests: list[list[dict[str, Any]]]):
    async def stream(messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in messages])
        if len(requests) == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "c1",
                "name": "shell_execute",
                "arguments": '{"command": "make test"}',
            }
        else:
            yield {"kind": "content", "chunk": "Done"}

    return stream


async def test_ctrl_o_toggles_tool_output_expansion_and_exposes_all_200_lines(
    tmp_path: Path,
) -> None:
    async with _open_chat(tmp_path, session=tool_session(2)) as chat:
        frame = chat.frame()
        assert frame["Tools"] is False
        entries = tools(chat)
        assert len(entries) == 2
        rows = [entry for entry in frame["Entries"] if entry["Role"] == "tool"]
        assert len(rows) == 2
        for entry, row in zip(entries, rows, strict=True):
            assert entry.state == "finished"
            assert not entry.expanded
            assert row["ToolName"] == "shell_execute"
            assert "shell command" in row["ToolHelp"] and "OutputID" not in row
            assert row["Body"] == f"Arguments: {{}}\n\nResult:\n{LINES}"

        await chat.handle({"Kind": "tools"})
        assert chat._tool_output_expanded is True
        assert chat.frame()["Tools"] is True

        await chat.handle({"Kind": "tools"})
        assert chat._tool_output_expanded is False
        assert chat.frame()["Tools"] is False


async def test_expanded_state_applies_to_replayed_and_new_sessions(tmp_path: Path) -> None:
    async with _open_chat(tmp_path, session=tool_session(1)) as chat:
        await chat.handle({"Kind": "tools"})
        assert chat.frame()["Tools"] is True

        other = tool_session(2, "other output")
        await chat._load_session(other)
        await idle(chat)
        frame = chat.frame()
        entries = tools(chat)
        assert len(entries) == 2
        assert all(entry.expanded for entry in entries)
        rows = [entry for entry in frame["Entries"] if entry["Role"] == "tool"]
        assert len(rows) == 2
        assert all(row["Body"].endswith("Result:\nother output") for row in rows)

        # /new keeps the choice for the rest of the run.
        new_frame = await submit(chat, "/new")
        assert chat._tool_output_expanded is True
        assert new_frame["Tools"] is True


def test_plain_shell_display_keeps_command_literal_and_preserves_extra_options() -> None:
    plain = ToolCallEntry("shell_execute", '{"command":"echo [red]"}', expanded=True)
    options = '{"command":"echo [red]", "timeout":12}'
    custom = ToolCallEntry("shell_execute", options, expanded=True)
    assert plain.state == "pending"
    assert plain._body_text() == 'Arguments: {"command":"echo [red]"}'
    plain.start()
    custom.start()
    assert plain.state == "running"
    assert plain._body_text() == "$ echo [red]"
    assert custom._body_text() == f"Arguments: {options}"


async def test_a_running_shell_streams_fully_while_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    streamed, flood, release = threading.Event(), threading.Event(), threading.Event()
    requests: list[list[dict[str, Any]]] = []
    early = "".join(f"early {i}\n" for i in range(50))
    final = "STDOUT:\nall of it\nReturn code: 0"

    def execute(name: str, arguments: str, on_output=None, **kwargs: Any) -> str:
        assert on_output is not None
        on_output(early)
        streamed.set()
        assert flood.wait(3)
        on_output("z" * (TOOL_OUTPUT_LIMIT + 10) + "\nlatest progress")
        assert release.wait(3)
        return final

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", shell_then_reply(requests))
        monkeypatch.setattr(chat, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
        monkeypatch.setattr("drove.tui.execute_tool", execute)
        timer = asyncio.create_task(chat.tick())
        try:
            await chat.handle({"Kind": "tools"})
            await chat.handle({"Kind": "submit", "Value": "go"})
            await until(streamed.is_set)
            [entry] = tools(chat)
            assert entry.expanded and entry.state == "running"
            await until(lambda: "early 49" in (entry._live_output or ""))
            assert entry._body_text() == f"$ make test\n{early}"
            live_frame = chat.frame()
            [row] = [e for e in live_frame["Entries"] if e["Role"] == "tool"]
            assert row["State"] == "running" and row["Active"] is True
            assert row["Body"].endswith(f"$ make test\n{early}")
            assert "early 49" in row["Tail"]

            flood.set()
            await until(lambda: (entry._live_output or "").endswith(TRUNCATION_NOTICE))
            text = entry._body_text()
            assert text.endswith(TRUNCATION_NOTICE)
            assert "latest progress" not in text
            cut_frame = chat.frame()
            [row] = [e for e in cut_frame["Entries"] if e["Role"] == "tool"]
            assert row["Body"].endswith(TRUNCATION_NOTICE)
            assert "latest progress" not in row["Body"]
            # Past the cap, the tail still follows progress beyond what is kept.
            assert "latest progress" in row["Tail"]

            release.set()
            await idle(chat)
            assert entry.state == "done"
            assert entry._body_text() == f"$ make test\n{final}"
            assert "Output so far" not in entry._body_text()
            done_frame = chat.frame()
            [row] = [e for e in done_frame["Entries"] if e["Role"] == "tool"]
            assert row["State"] == "done" and row["Active"] is False
            assert row["Body"].endswith(f"$ make test\n{final}")
            assert row["Tail"] == ""
        finally:
            flood.set()
            release.set()
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)


async def test_expanded_result_keeps_the_capture_and_links_to_the_model_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[list[dict[str, Any]]] = []
    huge = "y" * (TOOL_OUTPUT_LIMIT * 2)

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", shell_then_reply(requests))
        monkeypatch.setattr(chat, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
        monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: huge)
        done = await submit(chat, "go")
        [entry] = tools(chat)
        await chat.handle({"Kind": "tools"})
        frame = chat.frame()
        assert frame["Tools"] is True
        captured = requests[1][-1]["content"]
        assert TRUNCATION_NOTICE in captured
        assert len(captured.encode()) <= TOOL_OUTPUT_LIMIT
        assert entry.result == captured
        assert entry._body_text() == f"$ make test\n{captured}"
        [row] = [e for e in done["Entries"] if e["Role"] == "tool"]
        assert row["Body"].endswith(f"$ make test\n{captured}")
        preview = outgoing_messages(requests[1])[-1]["content"]
        assert len(preview) < len(captured) and f"output_id={row['OutputID']}" in preview


def test_full_output_is_kept_from_the_start_up_to_the_cap() -> None:
    record = ToolOutputTail(limit=10, full_limit=40)
    record.append("ab")
    assert record.full() == ("ab", False)
    # Multi-byte characters count in UTF-8 bytes and are never split.
    record.append("é" * 20)
    text, cut = record.full()
    assert cut and text.endswith(TRUNCATION_NOTICE)
    assert len(text.encode()) <= 40
    assert text.startswith("ab") and "\ufffd" not in text
    record.append("later")
    assert record.full() == (text, True)
    # The folded tail still follows the latest output.
    assert record.take() is not None and record.take() is None
