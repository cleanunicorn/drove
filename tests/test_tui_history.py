"""drove chat input history: recording, persistence, Ctrl+R search, and queued take-back."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

from drove.input_history import load_history
from drove.tui.go_client import GoChat
from tests.chat_helpers import answer, shutdown_chat, submit, toasts


@asynccontextmanager
async def make_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entries: list[str] | None = None,
    *,
    history_file: Path | None = None,
) -> AsyncIterator[tuple[GoChat, Mock]]:
    path = history_file or tmp_path / "chat-history.json"
    if entries is not None:
        path.write_text(json.dumps({"version": 1, "entries": entries}))
    chat = GoChat("http://localhost:8080", "m", tmp_path, None, history_file=path)
    start = Mock()
    monkeypatch.setattr(chat, "_start_turn", start)
    try:
        yield chat, start
    finally:
        await shutdown_chat(chat)


async def test_sent_message_is_recorded_in_history_and_emitted_in_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with make_chat(tmp_path, monkeypatch) as (chat, start):
        assert chat.frame()["History"] == []
        frame = await submit(chat, "hello there")
        start.assert_called_once_with("hello there", ())  # no images attached
        assert frame["History"] == ["hello there"]
        assert "History" not in chat.frame()


async def test_slash_commands_are_not_stored_but_escapes_are_stored_as_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with make_chat(tmp_path, monkeypatch) as (chat, start):
        frame = {}
        for text in ["/help", "//tmp/example", "plain"]:
            frame = await submit(chat, text)
        assert [call.args[0] for call in start.call_args_list] == ["/tmp/example", "plain"]
        assert frame["History"] == ["//tmp/example", "plain"]
    assert load_history(tmp_path / "chat-history.json") == ["//tmp/example", "plain"]


async def test_history_survives_a_restart_and_dedups_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with make_chat(tmp_path, monkeypatch) as (first, _):
        for text in ["older", "newer", "newer"]:
            await submit(first, text)

    async with make_chat(tmp_path, monkeypatch) as (second, _):
        assert second.frame()["History"] == ["older", "newer"]
    assert load_history(tmp_path / "chat-history.json") == ["older", "newer"]


async def test_corrupt_history_file_is_tolerated_and_rewritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "chat-history.json"
    path.write_text("{broken")
    async with make_chat(tmp_path, monkeypatch, history_file=path) as (chat, _):
        assert chat.frame()["History"] == []
        frame = await submit(chat, "fresh")
        assert frame["History"] == ["fresh"]
    assert load_history(path) == ["fresh"]


async def test_unwritable_history_warns_once_and_keeps_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    async with make_chat(tmp_path, monkeypatch, history_file=blocker / "history.json") as (
        chat,
        start,
    ):
        first = await submit(chat, "a")
        second = await submit(chat, "b")
        assert start.call_count == 2
        assert len(toasts(first)) == 1 and "input history" in toasts(first)[0]
        assert toasts(second) == []
        assert second["History"] == ["a", "b"]


async def test_ctrl_r_picks_a_sent_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with make_chat(tmp_path, monkeypatch, ["alpha", "beta\nsecond line", "gamma"]) as (
        chat,
        _,
    ):
        await chat.handle({"Kind": "history"})
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "history"
        assert [row["Label"] for row in dialog["Rows"]] == [
            "gamma",
            "beta\nsecond line",
            "alpha",
        ]  # newest first
        picked = await answer(chat, dialog, dialog["Rows"][1]["ID"])
        assert picked["Dialog"] is None
        assert {"Kind": "history", "Value": "beta\nsecond line"} in picked["Events"]


async def test_ctrl_r_navigates_and_escape_cancels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with make_chat(tmp_path, monkeypatch, ["alpha", "beta"]) as (chat, _):
        await chat.handle({"Kind": "history"})
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "history"
        cancelled = await answer(chat, dialog, "")
        assert cancelled["Dialog"] is None
        assert not any(event["Kind"] == "history" for event in cancelled["Events"])

        await chat.handle({"Kind": "history"})
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "history"
        picked = await answer(chat, dialog, dialog["Rows"][1]["ID"])
        assert {"Kind": "history", "Value": "alpha"} in picked["Events"]


async def test_ctrl_r_with_no_history_does_not_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with make_chat(tmp_path, monkeypatch) as (chat, _):
        await chat.handle({"Kind": "history"})
        frame = chat.frame()
        assert frame["Dialog"] is None and not chat.dialogs
        assert toasts(frame) == ["No sent messages yet."]


async def test_takeback_restores_the_last_queued_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with make_chat(tmp_path, monkeypatch, ["old"]) as (chat, _):
        chat.is_generating = True
        try:
            for text in ["first", "//second"]:
                await chat.handle({"Kind": "submit", "Value": text})
            assert [prompt.text for prompt in chat._queue] == ["first", "/second"]
            before = chat.frame()
            assert [e["Body"] for e in before["Entries"] if e["Role"] == "queue"] == [
                "first",
                "/second",
            ]
            assert before["History"] == ["old", "first", "//second"]

            await chat.handle({"Kind": "takeback"})
            after = chat.frame()
            # The escape is kept, so resending is not a command.
            assert {"Kind": "draft", "Value": "//second"} in after["Events"]
            assert [prompt.text for prompt in chat._queue] == ["first"]
            # Incremental frame truncates the popped row, keeping only the first queued item.
            assert after["Start"] == 1 and after["Entries"] == []
            assert [e["Body"] for e in chat._entries() if e["Role"] == "queue"] == ["first"]
        finally:
            chat.is_generating = False
