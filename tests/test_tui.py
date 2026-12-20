"""Model switching and session browsing preserve conversations through GoChat dialogs."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from drove.chat_models import CatalogError, ChatModel
from drove.sessions import (
    Session,
    latest_session,
    list_all_sessions,
    list_sessions,
    new_session,
    save_session,
)
from drove.tui.go_client import GoChat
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


def make_chat(tmp_path: Path) -> GoChat:
    session = new_session("a", "remember this prompt")
    session.messages.append({"role": "user", "content": "old conversation"})
    return GoChat(
        "https://example.test", "a", tmp_path, None, resume_session=session, api_key="secret"
    )


@asynccontextmanager
async def running_chat(chat: GoChat) -> AsyncIterator[GoChat]:
    await chat.start()
    await idle(chat)
    chat.frame()
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


def ticking_clock(start: datetime) -> type[Any]:
    """``datetime`` stand-in whose ``now`` advances one microsecond per call."""

    class Clock:
        current = start

        @classmethod
        def now(cls) -> datetime:
            cls.current += timedelta(microseconds=1)
            return cls.current

    return Clock


async def test_switch_continues_conversation_in_place_and_relocates_session(
    tmp_path: Path,
) -> None:
    chat = make_chat(tmp_path)
    save_session(tmp_path, chat._session)
    old_id = chat._session.id
    chat._session_allowed_tools.add("shell")
    chat._last_speed = 20
    chat._last_ttft = 1
    with patch(
        "drove.tui.fetch_models_async", return_value=[ChatModel("a"), ChatModel("b")]
    ) as fetch:
        async with running_chat(chat):
            dialog = await open_dialog(chat, "/model", "model")
            assert dialog["Value"] == "a"
            assert [row["ID"] for row in dialog["Rows"]] == ["a", "b"]
            assert dialog["Rows"][0]["Selected"]

            frame = await answer(chat, dialog, "b")
            assert chat._model == "b"
            assert chat._session.model == "b"
            assert chat._session.id == old_id
            assert chat._history == [
                {"role": "system", "content": "remember this prompt"},
                {"role": "user", "content": "old conversation"},
            ]
            assert not chat._session_allowed_tools
            assert chat._last_speed is None and chat._last_ttft is None
            assert "Model: b\n" in chat._details_text()
            assert frame["Model"] == "b"
            assert "Switched model to b" in notes(chat)[-1]
            assert {"Kind": "focus", "Value": ""} in frame["Events"]
            assert list_sessions(tmp_path, "a") == []
            assert [s.id for s in list_sessions(tmp_path, "b")] == [old_id]
            assert "/model" in chat._COMMANDS
            seen: list[dict[str, Any]] = []

            def reply(request: httpx.Request) -> httpx.Response:
                seen.append(json.loads(request.content))
                assert request.headers["authorization"] == "Bearer secret"
                return httpx.Response(200, text="data: [DONE]\n\n")

            client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
            with patch("drove.tui.httpx.AsyncClient", return_value=client):
                assert [event async for event in chat._stream_chat(chat._history)] == []
            assert seen[0]["model"] == "b"
            assert seen[0]["messages"] == chat._history
    fetch.assert_awaited_once_with("https://example.test", "secret")


async def test_switch_with_new_option_saves_old_session_and_starts_new_conversation(
    tmp_path: Path,
) -> None:
    chat = make_chat(tmp_path)
    old_session = chat._session
    with patch("drove.tui.fetch_models_async", return_value=[ChatModel("a"), ChatModel("b")]):
        async with running_chat(chat):
            dialog = await open_dialog(chat, "/model", "model")
            await answer(chat, dialog, "b", "new")
            assert chat._model == "b"
            assert chat._session.model == "b"
            assert chat._session.id != old_session.id
            assert chat._history == [{"role": "system", "content": "remember this prompt"}]
            assert list_sessions(tmp_path, "a")[0].messages == old_session.messages


@pytest.mark.parametrize("choice", ["", "a"])
async def test_cancel_or_current_selection_preserves_chat(tmp_path: Path, choice: str) -> None:
    chat = make_chat(tmp_path)
    old = chat._session
    with patch("drove.tui.fetch_models_async", return_value=[ChatModel("a"), ChatModel("b")]):
        async with running_chat(chat):
            dialog = await open_dialog(chat, "/model", "model")
            frame = await answer(chat, dialog, choice)
            assert frame["Dialog"] is None
            assert chat.is_running
            assert chat._session is old
            assert chat._model == "a"
            assert not chat._model_picker_open
    assert list_sessions(tmp_path, "a") == []


@pytest.mark.parametrize("busy", ["generating", "queued"])
async def test_busy_chat_does_not_fetch_or_switch(tmp_path: Path, busy: str) -> None:
    chat = make_chat(tmp_path)
    with patch("drove.tui.fetch_models_async") as fetch:
        async with running_chat(chat):
            if busy == "generating":
                chat.is_generating = True
            else:
                chat._enqueue("pending")
            try:
                await chat._dispatch_command("/model")
                assert chat._model == "a"
                fetch.assert_not_called()
            finally:
                chat._clear_queue()
                chat.is_generating = False


async def test_fetch_failure_is_noop(tmp_path: Path) -> None:
    chat = make_chat(tmp_path)
    old = chat._session
    with patch("drove.tui.fetch_models_async", side_effect=CatalogError("offline")):
        async with running_chat(chat):
            await submit(chat, "/model")
            assert chat._session is old
            assert not chat._model_picker_open
            assert "offline" in notes(chat)[-1]


async def test_save_failure_is_noop(tmp_path: Path) -> None:
    chat = make_chat(tmp_path)
    old = chat._session
    with (
        patch("drove.tui.fetch_models_async", return_value=[ChatModel("b")]),
        patch("drove.tui.save_session", side_effect=OSError("read only")),
    ):
        async with running_chat(chat):
            dialog = await open_dialog(chat, "/model", "model")
            await answer(chat, dialog, "b")
            assert chat._session is old and chat._model == "a"
            assert not chat._model_picker_open


async def test_fetch_in_flight_is_single_and_rechecks_generation(tmp_path: Path) -> None:
    chat = make_chat(tmp_path)
    ready = asyncio.Event()

    async def fetch(*args: Any) -> list[ChatModel]:
        await ready.wait()
        return [ChatModel("b")]

    with patch("drove.tui.fetch_models_async", side_effect=fetch) as mock:
        async with running_chat(chat):
            await chat.handle({"Kind": "submit", "Value": "/model"})
            await until(lambda: mock.await_count == 1)
            await chat._dispatch_command("/model")
            chat.is_generating = True
            try:
                ready.set()
                await until(lambda: not chat.jobs)
                mock.assert_awaited_once()
                assert chat._model == "a" and not chat.dialogs
            finally:
                chat.is_generating = False
            await idle(chat)


async def test_generation_after_picker_open_cannot_switch(tmp_path: Path) -> None:
    chat = make_chat(tmp_path)
    with patch("drove.tui.fetch_models_async", return_value=[ChatModel("b")]):
        async with running_chat(chat):
            dialog = await open_dialog(chat, "/model", "model")
            chat.is_generating = True
            try:
                await chat.handle(
                    {"Kind": "answer", "ID": dialog["ID"], "Value": "b", "Values": []}
                )
                await until(lambda: not chat.jobs)
                assert chat._model == "a"
            finally:
                chat.is_generating = False
            await idle(chat)


async def test_rapid_switch_back_never_overwrites_previous_conversation(tmp_path: Path) -> None:
    clock = ticking_clock(datetime(2026, 1, 1, 12))
    with patch("drove.sessions.datetime", clock):
        chat = make_chat(tmp_path)
    old = chat._session

    with (
        patch("drove.tui.fetch_models_async", return_value=[ChatModel("a"), ChatModel("b")]),
        patch("drove.sessions.datetime", clock),
    ):
        async with running_chat(chat):
            dialog = await open_dialog(chat, "/model", "model")
            await answer(chat, dialog, "b", "new")
            dialog = await open_dialog(chat, "/model", "model")
            await answer(chat, dialog, "a", "new")
            assert chat._model == "a" and chat._session.id != old.id
            assert chat._session.id[:15] == old.id[:15]  # all within one second
            first_return_id = chat._session.id
            await submit(chat, "/save")
            # Two returns within the same timestamp stay ordered as well as
            # distinct, so --resume chooses the newest switched session.
            dialog = await open_dialog(chat, "/model", "model")
            await answer(chat, dialog, "b", "new")
            dialog = await open_dialog(chat, "/model", "model")
            await answer(chat, dialog, "a", "new")
            assert chat._session.id > first_return_id
            await submit(chat, "/save")
    records = list_sessions(tmp_path, "a")
    assert len(records) == 3
    assert next(s for s in records if s.id == old.id).messages == old.messages


async def test_pending_picker_keeps_unsent_input_and_does_not_start_request(tmp_path: Path) -> None:
    chat = make_chat(tmp_path)
    async with running_chat(chat):
        chat._model_picker_open = True
        try:
            with patch.object(chat, "_send_message") as send:
                frame = await submit(chat, "keep this draft")
                send.assert_not_called()
            assert {"Kind": "draft", "Value": "keep this draft"} in frame["Events"]
        finally:
            chat._model_picker_open = False


@pytest.mark.parametrize("command", ["/new", "/clear"])
async def test_new_conversation_in_the_same_second_gets_its_own_file(
    tmp_path: Path, command: str
) -> None:
    clock = ticking_clock(datetime(2026, 1, 1, 12))
    with patch("drove.sessions.datetime", clock):
        chat = make_chat(tmp_path)
        async with running_chat(chat):
            first = chat._session
            await submit(chat, "/save")
            await submit(chat, command)
            assert chat._session.id > first.id and chat._session.id[:15] == first.id[:15]
            chat._session.messages.append({"role": "user", "content": "second"})
            await submit(chat, "/save")
    assert [s.id for s in list_sessions(tmp_path, "a")] == [chat._session.id, first.id]


async def test_sessions_picker_skips_corrupt_file_without_printing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    chat = make_chat(tmp_path)
    saved = new_session("a", endpoint=chat._endpoint)
    saved.messages.append({"role": "user", "content": "keep me"})
    save_session(tmp_path, saved)
    (tmp_path / "a" / "20990101-000000.json").write_text("{")
    with caplog.at_level(logging.WARNING):
        async with running_chat(chat):
            dialog = await open_dialog(chat, "/sessions", "sessions")
            assert len(dialog["Rows"]) == 1
            assert [s.id for s in chat.dialogs[-1].dialog.screen._sessions] == [saved.id]
            await answer(chat, dialog, dialog["Rows"][0]["ID"])
            assert chat._session.id == saved.id
    assert [r for r in caplog.records if r.name == "drove.sessions"] == []


@pytest.mark.parametrize("command", ["/new", "/clear"])
@pytest.mark.parametrize("from_picker", [False, True])
async def test_resumed_system_prompt_is_used_for_the_next_conversation(
    tmp_path: Path, command: str, from_picker: bool
) -> None:
    saved = new_session("a", "saved prompt", endpoint="https://example.test")
    if from_picker:
        chat = GoChat("https://example.test", "a", tmp_path, None, system_prompt="stale prompt")
    else:
        chat = GoChat("https://example.test", "a", tmp_path, None, resume_session=saved)
    async with running_chat(chat):
        if from_picker:
            await chat._load_session(saved)
            await idle(chat)
        await submit(chat, command)
        assert chat._history == [{"role": "system", "content": "saved prompt"}]
        assert chat._session.system_prompt == "saved prompt"
        assert chat._session.endpoint == "https://example.test"


@pytest.mark.parametrize("accept", [False, True])
async def test_legacy_session_assignment_requires_a_choice_and_persists_it(
    tmp_path: Path, accept: bool
) -> None:
    chat = make_chat(tmp_path)
    original = chat._session
    legacy = new_session("a", "legacy prompt")
    legacy.messages.append({"role": "user", "content": "older conversation"})
    save_session(tmp_path, legacy)
    foreign = new_session("a", endpoint="https://other.test")
    save_session(tmp_path, foreign)
    async with running_chat(chat):
        dialog = await open_dialog(chat, "/sessions", "sessions")
        assert len(dialog["Rows"]) == 1
        assert [s.id for s in chat.dialogs[-1].dialog.screen._sessions] == [legacy.id]
        await chat.handle(
            {"Kind": "answer", "ID": dialog["ID"], "Value": dialog["Rows"][0]["ID"], "Values": []}
        )
        await until(lambda: chat.dialogs and chat.dialogs[-1].dialog.data["Kind"] == "legacy")
        confirm = chat.frame()["Dialog"]
        assert confirm is not None and confirm["Kind"] == "legacy"
        assert [row["ID"] for row in confirm["Rows"]] == ["cancel", "assign"]
        assert chat._session is original
        await answer(chat, confirm, "assign" if accept else "")
        if accept:
            assert chat._session.id == legacy.id
            assert chat._system_prompt == "legacy prompt"
        else:
            assert chat._session is original
    assigned = latest_session(tmp_path, "a", endpoint=chat._endpoint)
    assert (assigned is not None) == accept
    if accept:
        assert assigned is not None and assigned.id == legacy.id
    else:
        assert next(s for s in list_sessions(tmp_path, "a") if s.id == legacy.id).endpoint is None


async def test_failed_legacy_assignment_keeps_the_current_conversation(tmp_path: Path) -> None:
    chat = make_chat(tmp_path)
    original = chat._session
    legacy = new_session("a")
    chat._session_allowed_tools.add("keep grant")
    async with running_chat(chat):
        with patch("drove.tui.save_session", side_effect=OSError("disk full")):
            await chat._load_session(legacy)
        assert chat._session is original
        assert legacy.endpoint is None
        assert chat._session_allowed_tools == {"keep grant"}


async def test_loading_a_foreign_endpoint_is_refused(tmp_path: Path) -> None:
    chat = make_chat(tmp_path)
    original = chat._session
    foreign = new_session("a", endpoint="https://other.test")
    async with running_chat(chat):
        await chat._load_session(foreign)
        assert chat._session is original
        assert chat._history == original.messages


@pytest.mark.parametrize(
    "model,endpoint", [("other-model", "https://example.test"), ("a", "https://other.test")]
)
def test_startup_refuses_mismatched_saved_identity(
    tmp_path: Path, model: str, endpoint: str
) -> None:
    saved = new_session(model, endpoint=endpoint)
    with pytest.raises(ValueError, match="different"):
        GoChat("https://example.test", "a", tmp_path, None, resume_session=saved)


@pytest.mark.parametrize(
    "broken",
    [
        {"role": "tool", "content": "no call id"},
        {"role": "bad role", "content": "hello"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": None}}],
        },
    ],
)
async def test_resume_skips_session_replay_cannot_show(
    tmp_path: Path, broken: dict[str, Any]
) -> None:
    saved = new_session("a")
    saved.messages += [
        {"role": "user", "content": "keep me"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {}}]},
        {"role": "tool", "tool_call_id": "1", "content": "ok"},
    ]
    save_session(tmp_path, saved)
    (tmp_path / "a" / "20990101-000000.json").write_text(
        json.dumps({"id": "20990101-000000", "model": "a", "messages": [broken]})
    )
    resumed = latest_session(tmp_path, "a", warn=lambda _: None)
    assert resumed is not None and resumed.id == saved.id
    chat = GoChat("https://example.test", "a", tmp_path, None, resume_session=resumed)
    async with running_chat(chat):
        assert chat._session.id == saved.id
        assert [m.source_text for m in messages(chat, "user")] == ["keep me"]


async def test_cross_model_session_browser_searches_resumes_and_deletes(
    tmp_path: Path,
) -> None:
    s_alpha = new_session("org/alpha:Q4_K_M", endpoint="https://example.test")
    s_alpha.messages = [
        {"role": "user", "content": "refactor database pool"},
        {"role": "assistant", "content": "Here is the pool plan."},
    ]
    save_session(tmp_path, s_alpha)

    s_beta = new_session("org/beta:Q8_0", endpoint="https://example.test")
    s_beta.messages = [
        {"role": "user", "content": "write release notes"},
        {"role": "assistant", "content": "Draft release notes."},
    ]
    save_session(tmp_path, s_beta)

    chat = GoChat("https://example.test", "org/alpha:Q4_K_M", tmp_path, None)
    async with running_chat(chat):
        dialog = await open_dialog(chat, "/sessions", "sessions")
        assert {s.model for s in chat.dialogs[-1].dialog.screen._sessions} == {
            "org/alpha:Q4_K_M",
            "org/beta:Q8_0",
        }
        alpha_row = next(r for r in dialog["Rows"] if "alpha" in r["Search"])
        beta_row = next(r for r in dialog["Rows"] if "beta" in r["Search"])

        await chat.handle({"Kind": "session-delete", "ID": dialog["ID"], "Value": alpha_row["ID"]})
        assert list_sessions(tmp_path, "org/alpha:Q4_K_M") == []
        remaining = chat.frame()["Dialog"]
        assert remaining is not None and [r["ID"] for r in remaining["Rows"]] == [beta_row["ID"]]

        frame = await answer(chat, dialog, beta_row["ID"])
        assert chat._model == "org/beta:Q8_0"
        assert chat._session.id == s_beta.id
        assert frame["Model"] == "org/beta:Q8_0"
        assert messages(chat, "assistant")[0]._model == "org/beta:Q8_0"
        assert any(
            e["Role"] == "assistant" and e["Model"] == "org/beta:Q8_0" for e in frame["Entries"]
        )
        assert [s.id for s in list_all_sessions(tmp_path, endpoint="https://example.test")] == [
            s_beta.id
        ]


async def test_session_picker_allows_deleting_same_id_under_another_model_and_replays_switches(
    tmp_path: Path,
) -> None:
    shared_id = "20260101-120000-000000-12345678"
    active = Session(
        "m1",
        shared_id,
        [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "model": "m0"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2", "model": "m1"},
        ],
        endpoint="https://example.test",
    )
    other = Session(
        "m2",
        shared_id,
        [{"role": "user", "content": "other model same id"}],
        endpoint="https://example.test",
    )
    save_session(tmp_path, active)
    save_session(tmp_path, other)

    chat = GoChat("https://example.test", "m1", tmp_path, None, resume_session=active)
    async with running_chat(chat):
        assert notes(chat) == ["Switched model to m1"]
        assert [m._model for m in messages(chat, "assistant")] == ["m0", "m1"]

        dialog = await open_dialog(chat, "/sessions", "sessions")
        m1_row = next(r for r in dialog["Rows"] if "m1" in r["Search"])
        m2_row = next(r for r in dialog["Rows"] if "m2" in r["Search"])
        assert m1_row["Disabled"] is True
        assert m2_row["Disabled"] is False

        await chat.handle({"Kind": "session-delete", "ID": dialog["ID"], "Value": m2_row["ID"]})
        assert list_sessions(tmp_path, "m2") == []
        assert len(list_sessions(tmp_path, "m1")) == 1
        await answer(chat, dialog, "")
