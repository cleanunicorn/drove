"""Chat session commands, directory tracking, model switching, and picker dialogs."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from drove.chat_models import ChatModel
from drove.chat_titles import title_request
from drove.sessions import (
    latest_session,
    list_all_sessions,
    list_sessions,
    new_session,
    save_session,
)
from drove.tui import GoChat
from tests.chat_helpers import (
    answer,
    idle,
    messages,
    notes,
    open_dialog,
    shutdown_chat,
    submit,
    until,
)

ENDPOINT = "https://example.test"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "project"
    directory.mkdir()
    monkeypatch.chdir(directory)
    return directory.resolve()


@asynccontextmanager
async def open_chat(
    sessions: Path,
    *,
    model: str = "m",
    endpoint: str = ENDPOINT,
    seed: str | None = None,
) -> AsyncIterator[GoChat]:
    """Start a GoChat controller, optionally seeded with one saved exchange."""
    chat = GoChat(endpoint, model, sessions, None)
    if seed is not None:
        chat._history += [
            {"role": "user", "content": seed},
            {"role": "assistant", "content": "first answer"},
        ]
        chat._session.messages = chat._history
        save_session(sessions, chat._session)
    await chat.start()
    await idle(chat)
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


async def send(chat: GoChat, text: str) -> dict[str, Any]:
    async def stream(history):
        yield {"kind": "content", "chunk": f"reply to {text}"}

    chat._stream_chat = stream  # type: ignore[method-assign]
    return await submit(chat, text)


async def test_new_conversations_record_the_chat_directory(tmp_path: Path, project: Path):
    async with open_chat(tmp_path / "sessions") as chat:
        assert chat._session.cwd == str(project)
        await submit(chat, "/new")
        assert chat._session.cwd == str(project)


async def test_rename_persists_and_shows_in_the_picker_after_restart(
    tmp_path: Path, project: Path
) -> None:
    sessions = tmp_path / "sessions"
    async with open_chat(sessions, seed="first question") as chat:
        await submit(chat, "/rename  Release plan ")
        assert "Release plan" in notes(chat)[-1]
        assert "Conversation: Release plan" in chat._details_text()
    saved = latest_session(sessions, "m")
    assert saved is not None and saved.name == "Release plan"

    async with open_chat(sessions) as reopened:
        dialog = await open_dialog(reopened, "/sessions", "sessions")
        assert dialog["Rows"][0]["Label"] == "Release plan"
        assert "first question" in dialog["Rows"][0]["Search"]
        await answer(reopened, dialog, "")


@pytest.mark.parametrize(
    "ending",
    ["data: [DONE]\n\n", 'data: {"choices":[{"finish_reason":"stop"}]}\n\n'],
    ids=["done", "finish-reason"],
)
async def test_title_uses_active_model_and_saves_only_the_name(
    tmp_path, project, monkeypatch, ending
):
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        deltas = [
            {"reasoning_content": "think"},
            {"content": 'Title: "Release'},
            {"content": ' plan"'},
        ]
        data = "".join(
            "data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n" for delta in deltas
        )
        return httpx.Response(200, text=data + ending)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    async with open_chat(tmp_path, seed="first question") as chat:
        chat._api_key = "test-key"
        before = list(chat._history)
        models = [ChatModel("m"), ChatModel("other")]
        with patch("drove.tui.fetch_models_async", return_value=models):
            dialog = await open_dialog(chat, "/model", "model")
            await answer(chat, dialog, "other")
        assert chat._model == "other"
        await submit(chat, "/thinking off")
        chat._session.updated_at = "2025-01-02T00:00:00"
        chat._last_usage = {"total_tokens": 123}
        command_names = {cmd["Name"] for cmd in chat._commands()}
        assert {"/tips", "/title"} <= command_names
        await submit(chat, "/title")
        assert "Conversation: Release plan" in chat._details_text()
        assert chat._tips.uses["title"] == 1
        assert "rename" not in chat._tips.uses
        assert chat._history == before
        assert chat._last_usage == {"total_tokens": 123}
        assert not chat.is_generating
    [request] = requests
    assert str(request.url) == f"{ENDPOINT}/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"
    payload = json.loads(request.content)
    assert payload["model"] == "other" and "tools" not in payload
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    instruction, excerpt = payload["messages"]
    assert instruction["role"] == "system" and "title" in instruction["content"]
    assert "first question" in excerpt["content"] and "first answer" in excerpt["content"]
    saved = latest_session(tmp_path, "other")
    assert saved is not None and saved.name == "Release plan"
    assert saved.updated_at == "2025-01-02T00:00:00"
    assert saved.messages == before


async def test_model_switch_with_new_flag_starts_fresh_conversation(
    tmp_path: Path, project: Path
) -> None:
    async with open_chat(tmp_path, seed="first question") as chat:
        original_id = chat._session.id
        models = [ChatModel("m"), ChatModel("other", context_length=4096)]
        with patch("drove.tui.fetch_models_async", return_value=models):
            dialog = await open_dialog(chat, "/model", "model")
            frame = await answer(chat, dialog, "other", "new")
        assert chat._model == "other"
        assert chat._session.id != original_id
        assert chat._history == []
        assert frame["Model"] == "other" and frame["Entries"] == []
        assert frame["Pane"]["context_total"] == 4096
    original = latest_session(tmp_path, "m")
    assert original is not None and original.id == original_id


async def test_legacy_session_requires_confirmation_before_loading(
    tmp_path: Path, project: Path
) -> None:
    legacy = new_session("m", endpoint=None, cwd=str(project))
    legacy.messages = [
        {"role": "user", "content": "legacy question"},
        {"role": "assistant", "content": "legacy answer"},
    ]
    save_session(tmp_path, legacy)

    async with open_chat(tmp_path) as chat:
        original_id = chat._session.id
        dialog = await open_dialog(chat, "/sessions", "sessions")
        [row] = dialog["Rows"]
        assert "[legacy]" in row["Label"]
        await chat.handle({"Kind": "answer", "ID": dialog["ID"], "Value": row["ID"], "Values": []})
        await until(lambda: chat.dialogs and chat.dialogs[-1].dialog.data["Kind"] == "legacy")
        confirm = chat.frame()["Dialog"]
        assert confirm is not None and ENDPOINT in confirm["Body"]
        await answer(chat, confirm, "cancel")
        assert chat._session.id == original_id
        reloaded = latest_session(tmp_path, "m")
        assert reloaded is not None and reloaded.endpoint is None

        dialog = await open_dialog(chat, "/sessions", "sessions")
        await chat.handle(
            {"Kind": "answer", "ID": dialog["ID"], "Value": dialog["Rows"][0]["ID"], "Values": []}
        )
        await until(lambda: chat.dialogs and chat.dialogs[-1].dialog.data["Kind"] == "legacy")
        confirm = chat.frame()["Dialog"]
        assert confirm is not None
        await answer(chat, confirm, "assign")
        assert chat._session.id == legacy.id
        assert [m.source_text for m in messages(chat)] == ["legacy question", "legacy answer"]
    assigned = latest_session(tmp_path, "m")
    assert assigned is not None and assigned.endpoint == ENDPOINT


@pytest.mark.parametrize(
    "ending",
    [
        pytest.param("", id="early-eof"),
        pytest.param('data: {"error":{"message":"backend interrupted"}}', id="error-object"),
        pytest.param('error: {"message":"backend interrupted"}', id="llama-error"),
        pytest.param('event: error\ndata: {"message":"backend interrupted"}', id="sse-error"),
        pytest.param(
            'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: {"error":"interrupted"}',
            id="error-after-stop",
        ),
        pytest.param('data: {"choices":[{"delta":{},"finish_reason":"length"}]}', id="length"),
        pytest.param('data: {"choices":[{"delta":{},"finish_reason":"error"}]}', id="failed"),
        pytest.param('data: {"choices":', id="broken-json"),
    ],
)
async def test_interrupted_title_preserves_saved_name(tmp_path, project, monkeypatch, ending):
    body = 'data: {"choices":[{"delta":{"content":"Rele"}}]}\n\n'
    if ending:
        body += f"{ending}\n\ndata: [DONE]\n\n"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    client = httpx.AsyncClient
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient", lambda **kwargs: client(transport=transport, **kwargs)
    )
    async with open_chat(tmp_path, seed="first question") as chat:
        await submit(chat, "/rename Original")
        await submit(chat, "/title")
        assert "Could not generate a title" in notes(chat)[-1]
        assert not chat.is_generating
        assert chat._session.name == "Original"
    saved = latest_session(tmp_path, "m")
    assert saved is not None and saved.name == "Original"


async def test_title_request_disables_prompt_cache(tmp_path, project, monkeypatch):
    payloads: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        body = (
            'data: {"choices":[{"delta":{"content":"Cache friendly title"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=body)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs),
    )
    async with open_chat(tmp_path, seed="first question") as chat:
        await submit(chat, "/title")
        assert chat._session.name == "Cache friendly title"
    assert len(payloads) == 1
    assert payloads[0]["cache_prompt"] is False
    assert "tools" not in payloads[0]


def test_title_excerpt_keeps_summary_and_recent_text_without_tool_or_image_data():
    history = [
        {"role": "system", "content": "private instructions", "summary": "earlier topic"},
        *[{"role": "assistant", "content": "x" * 10000} for _ in range(10)],
        {"role": "user", "content": [{"type": "image", "name": "photo", "asset": "private"}]},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "private"}]},
        {"role": "tool", "content": "private output"},
        {"role": "user", "typed": "follow-up", "content": "follow-up and private shell output"},
        {"role": "assistant", "content": "latest answer", "thinking": "private thoughts"},
    ]
    text = title_request(history)[1]["content"]
    assert "earlier topic" in text and "latest answer" in text and "follow-up" in text
    assert "[image: photo]" in text and "private" not in text
    assert len(text) < 4000


@pytest.mark.parametrize("output", ["", "two\nlines", "bad\x1btitle", "x" * 121, "x" * 250, None])
async def test_title_failure_preserves_existing_name(tmp_path, project, monkeypatch, output):
    async def stream(messages, model):
        if output is None:
            raise RuntimeError("offline")
        yield {"kind": "content", "chunk": output}
        yield {"kind": "done"}

    async with open_chat(tmp_path, seed="first question") as chat:
        monkeypatch.setattr(chat, "_stream_summary", stream)
        await submit(chat, "/rename Original")
        await submit(chat, "/title")
        assert "Could not generate a title" in notes(chat)[-1]
        assert not chat.is_generating
        assert chat._session.name == "Original"
    saved = latest_session(tmp_path, "m")
    assert saved is not None and saved.name == "Original"


async def test_title_after_compaction_updates_the_pane_and_can_be_regenerated(
    tmp_path, project, monkeypatch
):
    replies = iter(["Earlier discussion", "First title", "Second title"])
    requests = []

    async def stream(messages, model):
        requests.append(messages)
        yield {"kind": "content", "chunk": next(replies)}
        yield {"kind": "done"}

    async with open_chat(tmp_path, seed="first question") as chat:
        monkeypatch.setattr(chat, "_stream_summary", stream)
        await submit(chat, "/pane on")
        await submit(chat, "/compact")
        frame = await submit(chat, "/title")
        assert "Earlier discussion" in requests[1][1]["content"]
        assert frame["Pane"]["title"] == "First title"
        frame = await submit(chat, "/title")
        assert chat._session.name == "Second title"
        assert frame["Pane"]["title"] == "Second title"
        assert chat._history == [{"role": "system", "content": "", "summary": "Earlier discussion"}]


async def test_title_needs_a_message_and_can_be_stopped(tmp_path, project, monkeypatch):
    pending = asyncio.Event()

    async def stream(messages, model):
        pending.set()
        yield {"kind": "content", "chunk": "partial"}
        await asyncio.Event().wait()

    async with open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_summary", stream)
        await submit(chat, "/title")
        assert "Send a message" in notes(chat)[-1]
        assert not pending.is_set()
        await send(chat, "first question")
        await chat.handle({"Kind": "submit", "Value": "/title"})
        await asyncio.wait_for(pending.wait(), 2)
        assert chat.is_generating
        assert chat.frame()["Activity"] == "Generating title…"
        await chat.handle({"Kind": "submit", "Value": "/title"})
        await until(lambda: notes(chat) and "Wait for the reply" in notes(chat)[-1])
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert "Title generation stopped" in notes(chat)[-1]
        assert not chat.is_generating
        assert chat._session.name is None


async def test_stopping_a_title_still_sends_queued_messages(tmp_path, project, monkeypatch):
    pending = asyncio.Event()

    async def stream(messages, model):
        pending.set()
        await asyncio.Event().wait()
        yield {}

    async def reply(messages):
        yield {"kind": "content", "chunk": "answer"}

    async with open_chat(tmp_path, seed="first question") as chat:
        monkeypatch.setattr(chat, "_stream_summary", stream)
        monkeypatch.setattr(chat, "_stream_chat", reply)
        await chat.handle({"Kind": "submit", "Value": "/title"})
        await asyncio.wait_for(pending.wait(), 2)
        await chat.handle({"Kind": "submit", "Value": "queued"})
        assert len(chat._queue) == 1
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert not chat._queue and not chat._queue_paused
        assert any(m.get("content") == "queued" for m in chat._history)


async def test_sessions_can_be_browsed_and_renamed_but_not_opened_during_a_reply(tmp_path, project):
    async with open_chat(tmp_path, seed="first question") as chat:
        first = chat._session
        await submit(chat, "/new")
        await send(chat, "second question")
        current = chat._session
        chat.is_generating = True
        try:
            dialog = await open_dialog(chat, "/sessions", "sessions")
            rows = {row["Selected"] and row["Disabled"]: row["ID"] for row in dialog["Rows"]}
            # Something the picker's copy does not have must survive a rename made in it.
            chat._session.messages.append({"role": "user", "content": "newer than the picker"})
            await chat.handle(
                {
                    "Kind": "session-rename",
                    "ID": dialog["ID"],
                    "Value": rows[True],
                    "Values": ["Renamed"],
                }
            )
            assert chat._session.name == "Renamed"
            [saved] = [s for s in list_sessions(tmp_path, "m") if s.id == current.id]
            assert saved.name == "Renamed"
            assert saved.messages[-1]["content"] == "newer than the picker"
            await chat.handle({"Kind": "answer", "ID": dialog["ID"], "Value": rows[False]})
            await until(lambda: notes(chat) and "Stop the reply" in notes(chat)[-1])
            assert chat._session is current and first is not current
        finally:
            chat.is_generating = False


async def test_fork_takes_queued_messages_along(tmp_path, project):
    async with open_chat(tmp_path, seed="first question") as chat:
        original = chat._session
        chat._enqueue("later")
        chat._queue_paused = True
        await submit(chat, "/fork")
        assert chat._session is not original
        assert [p.text for p in chat._queue] == ["later"]


async def test_manual_rename_wins_while_title_is_pending(tmp_path, project, monkeypatch):
    pending = asyncio.Event()
    release = asyncio.Event()

    async def stream(messages, model):
        pending.set()
        await release.wait()
        yield {"kind": "content", "chunk": "Generated"}
        yield {"kind": "done"}

    async with open_chat(tmp_path, seed="first question") as chat:
        monkeypatch.setattr(chat, "_stream_summary", stream)
        await chat.handle({"Kind": "submit", "Value": "/title"})
        await asyncio.wait_for(pending.wait(), 2)
        await chat.handle({"Kind": "submit", "Value": "/rename Manual"})
        await until(lambda: chat._session.name == "Manual")
        release.set()
        await idle(chat)
        assert chat._session.name == "Manual"


@pytest.mark.parametrize("draft", ["/rename", "/rename two\nlines", "/fork now", "/title now"])
async def test_invalid_session_command_keeps_the_draft(tmp_path: Path, project: Path, draft: str):
    async with open_chat(tmp_path, seed="first question") as chat:
        frame = await submit(chat, draft)
        assert {"Kind": "draft", "Value": draft} in frame["Events"]
        assert chat._session.name is None
        assert messages(chat)[-1].role == "system-note"


async def test_picker_rename_of_the_open_conversation_survives_the_next_save(
    tmp_path: Path, project: Path
) -> None:
    async with open_chat(tmp_path, seed="first question") as chat:
        updated = chat._session.updated_at
        dialog = await open_dialog(chat, "/sessions", "sessions")
        await chat.handle(
            {
                "Kind": "session-rename",
                "ID": dialog["ID"],
                "Value": dialog["Rows"][0]["ID"],
                "Values": ["Picked name"],
            }
        )
        refreshed = chat.frame()["Dialog"]
        assert refreshed is not None and refreshed["Kind"] == "sessions"
        assert refreshed["Rows"][0]["Label"] == "Picked name"
        await answer(chat, dialog, "")
        assert chat._session.name == "Picked name"
        await submit(chat, "/save")
    saved = latest_session(tmp_path, "m")
    assert saved is not None and saved.name == "Picked name"
    assert updated <= saved.updated_at


async def test_rename_tip_counts_changes_across_commands_and_picker(tmp_path, project):
    async with open_chat(tmp_path, seed="first question") as chat:
        await submit(chat, "/rename Original")
        await submit(chat, "/rename Original")
        assert chat._tips.uses["rename"] == 1
        await submit(chat, "/fork")
        dialog = await open_dialog(chat, "/sessions", "sessions")
        rows = {row["Disabled"]: row["ID"] for row in dialog["Rows"]}

        async def rename(active, name):
            await chat.handle(
                {
                    "Kind": "session-rename",
                    "ID": dialog["ID"],
                    "Value": rows[active],
                    "Values": [name],
                }
            )

        await rename(True, "Current")
        await rename(True, "Current")
        with patch("drove.tui.go_dialogs.save_session", side_effect=OSError):
            await rename(False, "Previous")
        assert chat._tips.uses["rename"] == 2
        await rename(False, "Previous")
        assert chat._tips.uses["rename"] == 3
        await answer(chat, dialog, "")


async def test_fork_continues_in_a_copy_and_leaves_the_original(
    tmp_path: Path, project: Path
) -> None:
    async with open_chat(tmp_path, seed="first question") as chat:
        original_id = chat._session.id
        await submit(chat, "/fork")
        forked_id = chat._session.id
        assert forked_id != original_id
        assert chat._session.name == "first question (fork)"
        assert chat._session.cwd == str(project)
        assert "original is unchanged" in notes(chat)[-1]
        await send(chat, "only in the fork")
    by_id = {s.id: s for s in list_sessions(tmp_path, "m")}
    assert set(by_id) == {original_id, forked_id}
    assert [m["content"] for m in by_id[original_id].messages] == [
        "first question",
        "first answer",
    ]
    assert by_id[forked_id].messages[-2]["content"] == "only in the fork"


async def test_fork_needs_a_conversation_and_an_idle_chat(tmp_path: Path, project: Path):
    async with open_chat(tmp_path) as chat:
        first = chat._session
        await submit(chat, "/fork")
        assert chat._session is first and "Nothing to fork" in notes(chat)[-1]
        chat._history.append({"role": "user", "content": "q"})
        chat.is_generating = True
        try:
            await chat._dispatch_command("/fork")
            assert chat._session is first and "Stop the reply" in notes(chat)[-1]
        finally:
            chat.is_generating = False
    assert list_all_sessions(tmp_path) == []


async def test_export_writes_markdown_beside_the_chat_and_never_overwrites(
    tmp_path: Path, project: Path
) -> None:
    async with open_chat(tmp_path, seed="first question") as chat:
        await submit(chat, "/export")
        path = project / f"first-question-{chat._session.id}.md"
        text = path.read_text()
        assert "## User\n\nfirst question" in text and "first answer" in text
        path.write_text("keep")
        await submit(chat, "/export")
        assert "already exists" in notes(chat)[-1]
        assert path.read_text() == "keep"

        await submit(chat, "/export html out/chat page.html")
        assert "Could not export" in notes(chat)[-1]  # missing directory: reported, no crash
        (project / "out").mkdir()
        await submit(chat, "/export html out/chat page.html")
        assert (project / "out" / "chat page.html").read_text().startswith("<!DOCTYPE html>")


async def test_picker_opens_on_this_directory_and_exposes_all_directories(
    tmp_path: Path, project: Path
):
    elsewhere = new_session("m", endpoint=ENDPOINT, cwd="/somewhere/else")
    elsewhere.messages.append({"role": "user", "content": "asked elsewhere"})
    save_session(tmp_path, elsewhere)
    unknown = new_session("m", endpoint=ENDPOINT)
    unknown.messages.append({"role": "user", "content": "before directories"})
    save_session(tmp_path, unknown)

    async with open_chat(tmp_path, seed="asked here") as here:
        dialog = await open_dialog(here, "/sessions", "sessions")
        assert dialog["Value"] == str(project)
        by_label = {row["Label"]: row for row in dialog["Rows"]}
        assert {label for label, row in by_label.items() if row["Selected"]} == {
            "asked here",
            "before directories",
        }
        assert not by_label["asked elsewhere"]["Selected"]
        assert by_label["asked elsewhere"]["Group"] == "/somewhere/else"
        assert "somewhere" in by_label["asked elsewhere"]["Search"]
        await answer(here, dialog, "")


async def test_rename_after_a_reply_and_fork_names_only_the_fork(tmp_path: Path, project: Path):
    async with open_chat(tmp_path, seed="first question") as chat:
        original_id = chat._session.id
        await send(chat, "one more")
        before_fork = latest_session(tmp_path, "m")
        assert before_fork is not None
        await submit(chat, "/fork")
        forked_id = chat._session.id
        await submit(chat, "/rename Forked idea")
    by_id = {s.id: s for s in list_sessions(tmp_path, "m")}
    assert by_id[forked_id].name == "Forked idea"
    assert by_id[original_id].name is None
    assert by_id[original_id].updated_at == before_fork.updated_at


async def test_an_unstorable_directory_name_is_not_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    odd = tmp_path / "tab\there"
    odd.mkdir()
    monkeypatch.chdir(odd)
    async with open_chat(tmp_path / "sessions") as chat:
        assert chat._session.cwd is None
        await send(chat, "still works")
    assert latest_session(tmp_path / "sessions", "m") is not None


def _seed_two_provider_sessions(tmp_path: Path) -> None:
    for text in ("First topic", "Second topic"):
        session = new_session("org/m:Q4_K_M")
        session.messages = [{"role": "user", "content": text}]
        save_session(tmp_path, session)


async def test_session_delete_removes_target_and_ignores_stale_row_id(tmp_path: Path):
    _seed_two_provider_sessions(tmp_path)
    async with open_chat(tmp_path, model="other", endpoint="http://localhost:8080") as chat:
        dialog = await open_dialog(chat, "/sessions", "sessions")
        first_row, second_row = dialog["Rows"]

        await chat.handle({"Kind": "session-delete", "ID": dialog["ID"], "Value": first_row["ID"]})
        refreshed = chat.frame()["Dialog"]
        assert refreshed is not None and refreshed["Kind"] == "sessions"
        assert [row["ID"] for row in refreshed["Rows"]] == [second_row["ID"]]
        remaining = list_sessions(tmp_path, "org/m:Q4_K_M")
        assert len(remaining) == 1
        assert remaining[0].title == second_row["Label"].removesuffix(" [legacy]")

        # A stale row ID never deletes or loads the remaining session.
        await chat.handle({"Kind": "session-delete", "ID": dialog["ID"], "Value": first_row["ID"]})
        await chat.handle(
            {"Kind": "answer", "ID": dialog["ID"], "Value": first_row["ID"], "Values": []}
        )
        assert chat.frame()["Dialog"] is not None
        assert len(list_sessions(tmp_path, "org/m:Q4_K_M")) == 1

        # Deleting the last remaining row closes the picker.
        await chat.handle({"Kind": "session-delete", "ID": dialog["ID"], "Value": second_row["ID"]})
        await idle(chat)
        assert chat.frame()["Dialog"] is None
        assert list_sessions(tmp_path, "org/m:Q4_K_M") == []


async def test_active_session_cannot_be_deleted_from_picker(tmp_path: Path, project: Path):
    async with open_chat(tmp_path, seed="active topic") as chat:
        dialog = await open_dialog(chat, "/sessions", "sessions")
        [row] = dialog["Rows"]
        assert row["Disabled"] is True
        await chat.handle({"Kind": "session-delete", "ID": dialog["ID"], "Value": row["ID"]})
        refreshed = chat.frame()["Dialog"]
        assert refreshed is not None
        assert "Cannot delete the currently open conversation" in refreshed["Hint"]
        assert len(list_sessions(tmp_path, "m")) == 1
        await answer(chat, dialog, "")


async def test_session_rows_show_the_model_without_its_provider(tmp_path: Path):
    _seed_two_provider_sessions(tmp_path)
    async with open_chat(tmp_path, model="other", endpoint="http://localhost:8080") as chat:
        dialog = await open_dialog(chat, "/sessions", "sessions")
        assert len(dialog["Rows"]) == 2
        row = dialog["Rows"][0]
        assert "m:Q4_K_M" in row["Detail"] and "org/" not in row["Detail"]
        # The filter field still matches the full provider-qualified model name.
        assert all("org/" in entry["Search"] for entry in dialog["Rows"])
        await answer(chat, dialog, "")
