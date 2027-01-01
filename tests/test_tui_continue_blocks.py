"""Interactive /continue and /blocks slash commands."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from drove.config import load_config
from drove.sessions import Session, load_session, new_session
from drove.tui import GoChat
from drove.tui.widgets import ShellCommandEntry
from tests.chat_helpers import idle, messages, notes, shutdown_chat, submit, tools


@asynccontextmanager
async def _open_chat(
    tmp_path: Path,
    *,
    session: Session | None = None,
    config: Path | None = None,
    model: str = "test-model",
) -> AsyncIterator[GoChat]:
    chat = GoChat(
        "http://localhost:8080",
        model,
        tmp_path / "sessions",
        config,
        resume_session=session,
    )
    await chat.start()
    await idle(chat)
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


def _tool_and_thinking_session(output: str = "line 1\nline 2") -> Session:
    session = new_session("test-model", endpoint="http://localhost:8080")
    session.messages += [
        {"role": "user", "content": "check file"},
        {
            "role": "assistant",
            "content": "Checking now",
            "thinking": "Let me inspect the file first.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": output},
        {"role": "assistant", "content": "All good", "thinking": "Looks fine."},
    ]
    return session


# ── /continue ──────────────────────────────────────────────────────────────────


async def test_continue_rejects_empty_chat_and_normal_finished_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        nonlocal calls
        calls += 1
        yield {"kind": "content", "chunk": "done"}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)

        await submit(chat, "/continue")
        assert notes(chat)[-1] == "Nothing to continue yet."
        assert calls == 0

        await submit(chat, "hello")
        assert calls == 1

        await submit(chat, "/continue")
        assert "already finished" in notes(chat)[-1]
        assert calls == 1


async def test_continue_after_escape_mid_stream_sends_continuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    streamed = asyncio.Event()
    requests: list[list[dict[str, Any]]] = []

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in history])
        if len(requests) == 1:
            yield {"kind": "content", "chunk": "partial answer"}
            streamed.set()
            await asyncio.Event().wait()
        else:
            yield {"kind": "content", "chunk": "rest of answer"}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "write code"})
        await asyncio.wait_for(streamed.wait(), 2)
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert chat._history[-1]["stopped"] is True

        await submit(chat, "/continue")
        assert len(requests) == 2
        assert requests[1][-1]["role"] == "user"
        assert "Continue" in requests[1][-1]["content"]
        assert chat._history[-1]["content"] == "rest of answer"

        # Once the continued turn finishes cleanly, another /continue is refused.
        await submit(chat, "/continue")
        assert "already finished" in notes(chat)[-1]
        assert len(requests) == 2


async def test_continue_after_escape_before_tokens_retries_without_duplicate_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    requests: list[list[dict[str, Any]]] = []

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in history])
        if len(requests) == 1:
            started.set()
            await asyncio.Event().wait()
        else:
            yield {"kind": "content", "chunk": "recovered"}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "fix bug"})
        await asyncio.wait_for(started.wait(), 2)
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert chat._history[-1] == {"role": "assistant", "content": "", "stopped": True}

        await submit(chat, "/continue")
        assert len(requests) == 2
        # Empty stopped assistant record is removed; no duplicate user message is appended.
        assert requests[1] == [{"role": "user", "content": "fix bug"}]
        assert [m["role"] for m in chat._history] == ["user", "assistant"]
        assert chat._history[-1]["content"] == "recovered"
        assert len(messages(chat, "user")) == 1


async def test_continue_after_escape_during_tools_resumes_from_tool_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[list[dict[str, Any]]] = []

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in history])
        if len(requests) == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "c1",
                "name": "read_file",
                "arguments": '{"path": "a.py"}',
            }
            yield {
                "kind": "tool_call",
                "index": 1,
                "id": "c2",
                "name": "read_file",
                "arguments": '{"path": "b.py"}',
            }
        else:
            yield {"kind": "content", "chunk": "continued after tools"}

    async def fake_run_tool(turn, call, entry, position):
        if call["id"] == "c1":
            turn.stop_requested = True
            return "file a contents"
        return "file b contents"

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        monkeypatch.setattr(chat, "_run_tool_call", fake_run_tool)
        monkeypatch.setattr(chat, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
        # Force sequential execution so c2 is skipped when stop_requested is set.
        monkeypatch.setattr(chat, "_skip_permissions", False)

        await submit(chat, "inspect files")
        assert chat._history[-1]["role"] == "tool"

        await submit(chat, "/continue")
        assert len(requests) == 2
        assert requests[1][-1]["role"] == "tool"
        assert chat._history[-1]["content"] == "continued after tools"
        assert len(messages(chat, "user")) == 1


async def test_continue_after_failed_request_before_tokens_retries_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[list[dict[str, Any]]] = []

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in history])
        if len(requests) == 1:
            raise RuntimeError("temporary backend outage")
        yield {"kind": "content", "chunk": "back online"}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await submit(chat, "explain this")
        assert chat._last_reply_outcome == "Failed"
        assert chat._history == [{"role": "user", "content": "explain this"}]

        await submit(chat, "/continue")
        assert len(requests) == 2
        assert requests[1] == [{"role": "user", "content": "explain this"}]
        assert chat._history[-1]["content"] == "back online"
        assert len(messages(chat, "user")) == 1


async def test_continue_after_failed_request_mid_stream_sends_continuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[list[dict[str, Any]]] = []

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in history])
        if len(requests) == 1:
            yield {"kind": "content", "chunk": "halfway"}
            raise RuntimeError("connection reset")
        yield {"kind": "content", "chunk": "finished"}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await submit(chat, "go")
        assert chat._last_reply_outcome == "Failed"
        assert chat._history[-1] == {"role": "assistant", "content": "halfway"}

        await submit(chat, "/continue")
        assert len(requests) == 2
        assert requests[1][-1]["role"] == "user"
        assert chat._history[-1]["content"] == "finished"


async def test_continue_after_max_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[list[dict[str, Any]]] = []

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in history])
        if len(requests) == 1:
            yield {"kind": "content", "chunk": "cut off"}
            yield {"kind": "stop_reason", "reason": "max_tokens"}
        else:
            yield {"kind": "content", "chunk": "the rest"}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await submit(chat, "write a long doc")
        assert chat._last_reply_outcome == "Max tokens"

        await submit(chat, "/continue")
        assert len(requests) == 2
        assert chat._history[-1]["content"] == "the rest"


async def test_continue_after_cli_resume_and_load_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = new_session("test-model", endpoint="http://localhost:8080")
    saved.messages += [
        {"role": "user", "content": "start task"},
        {"role": "assistant", "content": "step 1 done"},
    ]
    requests: list[list[dict[str, Any]]] = []

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in history])
        yield {"kind": "content", "chunk": f"step {len(requests) + 1} done"}

    async with _open_chat(tmp_path, session=saved) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await submit(chat, "/continue")
        assert len(requests) == 1
        assert chat._history[-1]["content"] == "step 2 done"

        # After finishing cleanly, /continue is blocked until another resume/stop/failure.
        await submit(chat, "/continue")
        assert "already finished" in notes(chat)[-1]
        assert len(requests) == 1

        # Loading another session via /sessions (_load_session) enables /continue again.
        other = new_session("test-model", endpoint="http://localhost:8080")
        other.messages += [
            {"role": "user", "content": "other task"},
            {"role": "assistant", "content": "partial", "stopped": True},
        ]
        await chat._load_session(other)
        await idle(chat)
        await submit(chat, "/continue")
        assert len(requests) == 2
        assert chat._history[-1]["content"] == "step 3 done"

        # /new resets the resumed continuation flag.
        await submit(chat, "/new")
        await submit(chat, "/continue")
        assert notes(chat)[-1] == "Nothing to continue yet."


async def test_continue_is_blocked_while_generating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        started.set()
        await release.wait()
        yield {"kind": "content", "chunk": "done"}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "hello"})
        await asyncio.wait_for(started.wait(), 2)
        await chat._dispatch_command("/continue")
        assert "Wait for the reply" in notes(chat)[-1]
        release.set()
        await idle(chat)


# ── /blocks ────────────────────────────────────────────────────────────────────


async def test_blocks_toggles_expands_and_collapses_existing_and_new_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "config.toml"
    config.write_text('tui_thinking_display = "fold"\n')
    requests: list[list[dict[str, Any]]] = []

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in history])
        if len(requests) % 2 == 1:
            yield {"kind": "thinking", "chunk": "planning tool call"}
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": f"call-{len(requests)}",
                "name": "read_file",
                "arguments": '{"path": "b.py"}',
            }
        else:
            yield {"kind": "thinking", "chunk": "summarising"}
            yield {"kind": "content", "chunk": "done"}

    async with _open_chat(tmp_path, session=_tool_and_thinking_session(), config=config) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        monkeypatch.setattr(chat, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
        monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "contents")

        initial = chat.frame()
        assert initial["Tools"] is False
        assert initial["Thinking"] == "fold"
        assert initial["BatchesCollapsed"] is False
        assert all(not entry.expanded for entry in tools(chat))

        # /blocks with no argument toggles from default -> expanded.
        frame = await submit(chat, "/blocks")
        assert frame["Tools"] is True
        assert frame["Thinking"] == "show"
        assert frame["BatchesCollapsed"] is False
        assert {"Kind": "blocks", "Value": "expand"} in frame["Events"]
        assert all(entry.expanded for entry in tools(chat))
        assert all(msg._thinking_display == "show" for msg in messages(chat, "assistant"))
        assert "expanded" in notes(chat)[-1]

        # Newly streamed thinking and tool blocks inherit expanded state.
        await submit(chat, "read b.py")
        assert all(entry.expanded for entry in tools(chat))
        assert messages(chat, "assistant")[-1]._thinking_display == "show"

        # /blocks with no argument toggles expanded -> collapsed.
        frame = await submit(chat, "/blocks")
        assert frame["Tools"] is False
        assert frame["Thinking"] == "fold"
        assert frame["BatchesCollapsed"] is True
        assert {"Kind": "blocks", "Value": "collapse"} in frame["Events"]
        assert all(not entry.expanded for entry in tools(chat))
        assert all(msg._thinking_display == "fold" for msg in messages(chat, "assistant"))
        assert "collapsed" in notes(chat)[-1]

        # Newly streamed thinking and tool blocks inherit collapsed state.
        await submit(chat, "read b.py again")
        assert all(not entry.expanded for entry in tools(chat))
        assert messages(chat, "assistant")[-1]._thinking_display == "fold"

        # Explicit /blocks expand and /blocks collapse (case-insensitive) work directly.
        frame = await submit(chat, "/blocks EXPAND")
        assert frame["Tools"] is True
        assert frame["Thinking"] == "show"
        assert frame["BatchesCollapsed"] is False
        assert {"Kind": "blocks", "Value": "expand"} in frame["Events"]

        frame = await submit(chat, "/blocks Collapse")
        assert frame["Tools"] is False
        assert frame["Thinking"] == "fold"
        assert frame["BatchesCollapsed"] is True
        assert {"Kind": "blocks", "Value": "collapse"} in frame["Events"]

        # /blocks persists across /new and session reloads without altering saved config.
        new_frame = await submit(chat, "/new")
        assert new_frame["Tools"] is False
        assert new_frame["BatchesCollapsed"] is True

        await chat._load_session(_tool_and_thinking_session())
        await idle(chat)
        reloaded = chat.frame()
        assert reloaded["Tools"] is False
        assert reloaded["BatchesCollapsed"] is True
        assert all(not entry.expanded for entry in tools(chat))

    assert load_config(config).tui_thinking_display == "fold"


async def test_blocks_respects_hidden_thinking_on_collapse_and_shows_on_expand(
    tmp_path: Path,
) -> None:
    async with _open_chat(tmp_path, session=_tool_and_thinking_session()) as chat:
        await submit(chat, "/thinking hide")
        assert chat._thinking_display == "hide"

        # Collapsing keeps hidden thinking hidden rather than revealing it.
        collapsed = await submit(chat, "/blocks collapse")
        assert collapsed["Thinking"] == "hide"
        assert collapsed["Tools"] is False
        assert collapsed["BatchesCollapsed"] is True

        # Expanding reveals all blocks including thinking.
        expanded = await submit(chat, "/blocks expand")
        assert expanded["Thinking"] == "show"
        assert expanded["Tools"] is True
        assert expanded["BatchesCollapsed"] is False


async def test_continue_after_resuming_compacted_only_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = new_session("test-model", endpoint="http://localhost:8080")
    saved.messages = [{"role": "system", "content": "", "summary": "Next steps: finish tests."}]
    saved.record_compaction(
        "summary", [{"role": "user", "content": "old"}], "Next steps: finish tests."
    )
    requests: list[list[dict[str, Any]]] = []

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in history])
        yield {"kind": "content", "chunk": "resumed from summary"}

    async with _open_chat(tmp_path, session=saved) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await submit(chat, "/continue")
        assert len(requests) == 1
        assert requests[0][-1]["role"] == "user"
        assert chat._history[-1]["content"] == "resumed from summary"


async def test_blocks_updates_existing_and_new_shell_entries(tmp_path: Path) -> None:
    async with _open_chat(tmp_path) as chat:
        existing = ShellCommandEntry("echo hi", shared=True, expanded=False)
        chat.items.append(existing)

        await submit(chat, "/blocks expand")
        assert existing.expanded is True

        new_entry = ShellCommandEntry("echo bye", shared=True, expanded=chat._tool_output_expanded)
        chat.items.append(new_entry)
        assert new_entry.expanded is True

        await submit(chat, "/blocks collapse")
        assert existing.expanded is False
        assert new_entry.expanded is False


async def test_continue_persists_session_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    requests: list[list[dict[str, Any]]] = []

    async def stream(history: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append([dict(m) for m in history])
        if len(requests) == 1:
            started.set()
            await asyncio.Event().wait()
        else:
            yield {"kind": "content", "chunk": "saved answer"}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "question"})
        await asyncio.wait_for(started.wait(), 2)
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        await submit(chat, "/continue")
        saved = load_session(next((tmp_path / "sessions").rglob("*.json")))
        assert saved.messages == [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "saved answer"},
        ]
