"""Context usage tracking, window refresh, warnings, /context, /info, and resets."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from drove.chat_models import ChatModel
from drove.sessions import new_session
from drove.tui import _compact_tokens, stream_chat_events
from drove.tui.go_client import GoChat
from drove.tui.stream import ContextOverflowError
from tests.chat_helpers import answer, idle, messages, open_dialog, shutdown_chat, submit, until


@asynccontextmanager
async def running_chat(
    tmp_path: Path,
    *,
    stream: Callable[..., Any] | None = None,
    resume_session: Any = None,
    wait_idle: bool = True,
) -> AsyncIterator[GoChat]:
    chat = GoChat(
        "http://localhost:8080", "test-model", tmp_path, None, resume_session=resume_session
    )
    if stream is not None:
        chat._stream_chat = stream  # type: ignore[method-assign]
    await chat.start()
    if wait_idle:
        await idle(chat)
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


def known_size(
    monkeypatch: pytest.MonkeyPatch, length: int | None, seen: list[str] | None = None
) -> None:
    async def lookup(base_url: str, api_key: str | None, model: str) -> int | None:
        if seen is not None:
            seen.append(model)
        return length

    monkeypatch.setattr("drove.tui.fetch_context_length", lookup)


def replies(*usages: dict[str, Any] | None) -> Callable[..., AsyncIterator[dict[str, Any]]]:
    """A fake stream per request, each reporting the next usage (None = no usage)."""
    pending = list(usages)

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        item = pending.pop(0)
        yield {"kind": "content", "chunk": "ok"}
        if item is not None:
            yield {"kind": "usage", "usage": item}

    return stream


def usage(prompt: int, completion: int) -> dict[str, int]:
    return {"prompt_tokens": prompt, "completion_tokens": completion}


async def test_meter_shows_usage_and_threshold_with_exact_counts_in_pane_context_and_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_size(monkeypatch, 8000)
    async with running_chat(tmp_path, stream=replies(usage(3000, 200))) as chat:
        before = chat.frame()["Pane"]
        assert before["context_used"] is None
        assert before["context_total"] == 8000
        assert before["threshold"] == 0.85
        assert not chat._pane_state().warning
        assert chat._pane_state().gauge() == ""

        after = (await submit(chat, "hi"))["Pane"]
        state = chat._pane_state()
        assert after["context_used"] == 3200
        assert after["context_total"] == 8000
        assert after["threshold"] == 0.85
        assert state.context_summary() == "40%"
        assert not state.warning

        info = await open_dialog(chat, "/info", "details")
        assert "Context: 3,200 / 8,000 tokens (40%)" in info["Body"]
        await answer(chat, info, "")

        context = await open_dialog(chat, "/context", "details")
        assert context["ContextBarRow"] == 0 and context["ContextBarPercent"] is True
        assert context["Body"].splitlines()[0] == state.gauge()
        assert "3,200 / 8,000 tokens" in context["Body"]
        await answer(chat, context, "")

        await chat.handle({"Kind": "pane"})
        stats = chat.frame()["Dialog"]
        assert stats is not None and stats["Kind"] == "details"
        assert stats["ContextBarPercent"] is False
        assert stats["Body"].splitlines()[stats["ContextBarRow"]] == state.bar()
        await answer(chat, stats, "")


async def test_reply_updates_the_window_in_the_open_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_size(monkeypatch, 1_048_576)
    client = httpx.AsyncClient

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"X-Drove-Context-Length": "64000"},
            text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            'data: {"usage":{"prompt_tokens":23900,"completion_tokens":7}}\n\n'
            "data: [DONE]\n\n",
        )

    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )
    async with running_chat(tmp_path) as chat:
        await chat.handle({"Kind": "resize", "Value": "140x40"})
        await submit(chat, "/pane on")
        assert chat._context_length == 1_048_576

        frame = await submit(chat, "hi")
        state = chat._pane_state()
        assert frame["ShowPane"] is True
        assert frame["Pane"]["context_used"] == 23907
        assert frame["Pane"]["context_total"] == 64000
        assert state.usage().endswith(" 37%")
        assert "23,907 / 64,000" in state.usage()
        assert "23,907 / 64,000 tokens (37%)" in chat._details_text()
        remaining_to_threshold = 54_400 - 23_907
        assert not chat._should_auto_compact(pending=remaining_to_threshold - 1)
        assert chat._should_auto_compact(pending=remaining_to_threshold)


async def test_overflow_reports_the_smaller_window_before_raising() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            400,
            headers={"X-Drove-Context-Length": "64000"},
            json={"error": {"type": "exceed_context_size_error"}},
        )
    )
    stream = stream_chat_events(
        base_url="http://localhost:8080",
        model="test-model",
        messages=[],
        client_factory=lambda **kw: httpx.AsyncClient(transport=transport, **kw),
    )
    events = []
    with pytest.raises(ContextOverflowError):
        async for event in stream:
            events.append(event)
    assert events == [{"kind": "context_length", "context_length": 64000}]


@pytest.mark.parametrize("window", ["0", "-1", "64000.0", pytest.param("9" * 5000, id="oversized")])
async def test_bad_window_header_does_not_disrupt_the_reply(window: str) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"X-Drove-Context-Length": window},
            text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
        )
    )
    stream = stream_chat_events(
        base_url="http://localhost:8080",
        model="test-model",
        messages=[],
        client_factory=lambda **kw: httpx.AsyncClient(transport=transport, **kw),
    )
    assert [event async for event in stream] == [{"kind": "content", "chunk": "ok"}]


async def test_late_catalog_cannot_overwrite_the_serving_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = asyncio.Event()

    async def lookup(*args: Any) -> int:
        await release.wait()
        return 1_048_576

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        yield {"kind": "context_length", "context_length": 64000}
        yield {"kind": "content", "chunk": "ok"}
        yield {"kind": "usage", "usage": usage(23900, 7)}

    monkeypatch.setattr("drove.tui.fetch_context_length", lookup)
    async with running_chat(tmp_path, stream=stream, wait_idle=False) as chat:
        await chat.handle({"Kind": "submit", "Value": "hi"})
        await until(
            lambda: (
                not chat.is_generating
                and chat._context_length == 64000
                and chat._pane_state().context_used == 23907
            )
        )
        release.set()
        await idle(chat)
        pane = chat.frame()["Pane"]
        assert pane["context_used"] == 23907 and pane["context_total"] == 64000


async def test_reselecting_model_refreshes_size_without_resetting_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_size(monkeypatch, 1_048_576)
    async with running_chat(tmp_path, stream=replies(usage(23900, 7))) as chat:
        await submit(chat, "hi")
        models = [ChatModel("test-model", context_length=64000)]
        with patch("drove.tui.fetch_models_async", return_value=models):
            dialog = await open_dialog(chat, "/model", "model")
            frame = await answer(chat, dialog, "test-model")
        assert frame["Pane"]["context_used"] == 23907
        assert frame["Pane"]["context_total"] == 64000


@pytest.mark.parametrize(
    ("used", "warn"),
    [(749, False), (799, False), (800, True), (850, True), (1000, True), (1300, True)],
)
async def test_near_full_context_is_marked_and_overflow_keeps_real_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, used: int, warn: bool
) -> None:
    known_size(monkeypatch, 1000)
    async with running_chat(tmp_path, stream=replies(usage(used, 0))) as chat:
        frame = await submit(chat, "hi")
        state = chat._pane_state()
        assert state.warning is warn
        assert state.context_summary() == f"{used / 1000:.0%}"
        assert frame["Pane"]["context_used"] == used
        assert frame["Pane"]["context_total"] == 1000
        assert f"({used / 1000:.0%})" in chat._details_text()


async def test_unknown_size_shows_the_raw_count_never_a_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_size(monkeypatch, None)
    async with running_chat(tmp_path, stream=replies(usage(3000, 200))) as chat:
        frame = await submit(chat, "hi")
        state = chat._pane_state()
        assert frame["Pane"]["context_used"] == 3200
        assert frame["Pane"]["context_total"] is None
        assert state.context_summary() == "3,200 tok"
        assert state.bar() == "" and state.gauge() == ""
        assert "Context: 3,200 tokens (context size unknown)" in chat._details_text()

        context = await open_dialog(chat, "/context", "details")
        assert "ContextBarRow" not in context
        assert "3,200 tokens · size unknown" in context["Body"]
        await answer(chat, context, "")


@pytest.mark.parametrize(
    "reported",
    [
        None,
        {"prompt_tokens": 10},
        {"prompt_tokens": "10", "completion_tokens": 1},
        {"prompt_tokens": True, "completion_tokens": 1},
        {"prompt_tokens": -1, "completion_tokens": 1},
    ],
)
@pytest.mark.parametrize("length", [None, 1000])
async def test_missing_or_partial_usage_hides_the_meter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reported: dict[str, Any] | None,
    length: int | None,
) -> None:
    known_size(monkeypatch, length)
    async with running_chat(tmp_path, stream=replies(reported)) as chat:
        frame = await submit(chat, "hi")
        assert frame["Pane"]["context_used"] is None
        assert chat._pane_state().bar() == "" and chat._pane_state().gauge() == ""
        assert "Context: Not reported" in chat._details_text()


async def test_known_zero_usage_is_shown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    known_size(monkeypatch, 1000)
    async with running_chat(tmp_path, stream=replies(usage(0, 0))) as chat:
        frame = await submit(chat, "hi")
        state = chat._pane_state()
        assert frame["Pane"]["context_used"] == 0
        assert frame["Pane"]["context_total"] == 1000
        assert state.context_summary() == "0%"
        assert state.bar() != ""


async def test_each_reply_replaces_usage_and_stays_visible_while_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_size(monkeypatch, 1000)
    gate = asyncio.Event()
    calls = 0

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {"kind": "usage", "usage": usage(300, 0)}
        elif calls == 2:
            await gate.wait()
            yield {"kind": "usage", "usage": usage(500, 0)}
        elif calls == 3:
            # A tool round reports usage; the follow-up response does not.
            yield {"kind": "usage", "usage": usage(900, 0)}
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "t",
                "name": "read_file",
                "arguments": "{}",
            }
        else:
            yield {"kind": "content", "chunk": "done"}

    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "file")
    async with running_chat(tmp_path, stream=stream) as chat:
        frame = await submit(chat, "hi")
        assert frame["Pane"]["context_used"] == 300

        await chat.handle({"Kind": "submit", "Value": "second"})
        await until(lambda: chat.is_generating)
        # The last known fill stays up while streaming.
        assert chat.frame()["Pane"]["context_used"] == 300
        gate.set()
        await idle(chat)
        assert chat.frame()["Pane"]["context_used"] == 500  # replaced, not summed

        frame = await submit(chat, "third")
        assert calls == 4
        assert frame["Pane"]["context_used"] is None  # never the stale tool-round usage


async def test_stopped_reply_clears_the_meter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_size(monkeypatch, 1000)
    streaming = asyncio.Event()
    calls = 0

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {"kind": "usage", "usage": usage(300, 0)}
            return
        streaming.set()
        yield {"kind": "content", "chunk": "par"}
        await asyncio.Event().wait()

    async with running_chat(tmp_path, stream=stream) as chat:
        assert (await submit(chat, "hi"))["Pane"]["context_used"] == 300
        await chat.handle({"Kind": "submit", "Value": "again"})
        await asyncio.wait_for(streaming.wait(), 2)
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        assert chat.frame()["Pane"]["context_used"] is None


async def test_failed_reply_clears_the_meter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_size(monkeypatch, 1000)
    calls = 0

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        nonlocal calls
        calls += 1
        yield {"kind": "usage", "usage": usage(300 * calls, 0)}
        if calls >= 2:  # the resend fails too
            raise httpx.ReadError("connection lost")

    async with running_chat(tmp_path, stream=stream) as chat:
        assert (await submit(chat, "hi"))["Pane"]["context_used"] == 300
        frame = await submit(chat, "again")
        assert messages(chat, "error")
        # The usage reported before the failure no longer describes the history.
        assert frame["Pane"]["context_used"] is None
        assert "Context: Not reported" in chat._details_text()


@pytest.mark.parametrize("command", ["/new", "/clear"])
async def test_new_conversation_resets_the_meter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    known_size(monkeypatch, 1000)
    async with running_chat(tmp_path, stream=replies(usage(300, 0))) as chat:
        assert (await submit(chat, "hi"))["Pane"]["context_used"] == 300
        frame = await submit(chat, command)
        assert frame["Pane"]["context_used"] is None
        assert frame["Pane"]["context_total"] == 1000  # same model, same size


async def test_session_resume_resets_the_meter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_size(monkeypatch, 1000)
    async with running_chat(tmp_path, stream=replies(usage(300, 0))) as chat:
        assert (await submit(chat, "hi"))["Pane"]["context_used"] == 300
        other = new_session("test-model")
        other.messages.append({"role": "user", "content": "earlier"})
        await chat._load_session(other)
        await idle(chat)
        assert chat.frame()["Pane"]["context_used"] is None


async def test_startup_resume_shows_no_meter_until_a_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_size(monkeypatch, 1000)
    session = new_session("test-model")
    session.messages.append({"role": "user", "content": "earlier"})
    async with running_chat(tmp_path, resume_session=session) as chat:
        pane = chat.frame()["Pane"]
        assert pane["context_total"] == 1000
        assert pane["context_used"] is None


async def test_model_switch_resets_usage_and_uses_the_new_models_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known_size(monkeypatch, 1000)
    models = [ChatModel("test-model", context_length=1000), ChatModel("other", context_length=600)]
    async with running_chat(tmp_path, stream=replies(usage(300, 0), usage(300, 0))) as chat:
        await submit(chat, "hi")
        with patch("drove.tui.fetch_models_async", return_value=models):
            dialog = await open_dialog(chat, "/model", "model")
            frame = await answer(chat, dialog, "other")
        assert chat._model == "other"
        assert chat._context_length == 600
        assert frame["Pane"]["context_used"] is None
        assert frame["Pane"]["context_total"] == 600
        frame = await submit(chat, "hi")
        assert frame["Pane"]["context_used"] == 300
        assert frame["Pane"]["context_total"] == 600


async def test_late_size_for_a_former_model_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = asyncio.Event()
    seen: list[str] = []

    async def slow(base_url: str, api_key: str | None, model: str) -> int:
        seen.append(model)
        await release.wait()
        return 999

    monkeypatch.setattr("drove.tui.fetch_context_length", slow)
    models = [ChatModel("test-model"), ChatModel("other", context_length=600)]
    async with running_chat(tmp_path, wait_idle=False) as chat:
        await until(lambda: seen == ["test-model"])
        with patch("drove.tui.fetch_models_async", return_value=models):
            dialog = await open_dialog(chat, "/model", "model")
            await chat.handle(
                {"Kind": "answer", "ID": dialog["ID"], "Value": "other", "Values": []}
            )
            await until(lambda: chat._model == "other")
        release.set()
        await idle(chat)
        assert chat._context_length == 600
        assert chat.frame()["Pane"]["context_total"] == 600


async def test_unreachable_catalog_leaves_the_size_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from drove import chat_models

    async def offline(base_url: str, api_key: str | None) -> list[ChatModel]:
        raise chat_models.CatalogError("offline")

    monkeypatch.setattr(chat_models, "fetch_models_async", offline)
    assert await chat_models.fetch_context_length("http://x", None, "m") is None

    async def listed(base_url: str, api_key: str | None) -> list[ChatModel]:
        return [ChatModel("m", context_length=4096), ChatModel("n")]

    monkeypatch.setattr(chat_models, "fetch_models_async", listed)
    assert await chat_models.fetch_context_length("http://x", None, "m") == 4096
    assert await chat_models.fetch_context_length("http://x", None, "n") is None
    assert await chat_models.fetch_context_length("http://x", None, "absent") is None


@pytest.mark.parametrize(
    ("count", "text"),
    [(0, "0"), (999, "999"), (3200, "3.2k"), (128000, "128.0k"), (1_500_000, "1.5M")],
)
def test_compact_token_counts(count: int, text: str) -> None:
    assert _compact_tokens(count) == text
