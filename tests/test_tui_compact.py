"""/compact and auto-compaction in the chat TUI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from drove.compaction import TOOL_OUTPUT_DROPPED
from drove.config import read_config_file
from drove.sessions import load_session, new_session
from drove.tui import ChatApp, ChatInput, Message
from drove.tui.app import _parse_auto_compact_arg
from drove.tui.stream import ContextOverflowError

ENDPOINT = "http://localhost:8080"


def tool_turn(n: int) -> list[dict]:
    call = {"id": f"c{n}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    return [
        {"role": "user", "content": f"question {n}"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": f"c{n}", "content": f"output {n} " + "x" * 2000},
        {"role": "assistant", "content": f"answer {n}"},
    ]


def resumed_app(tmp_path: Path, turns: int = 4, config_path: Path | None = None) -> ChatApp:
    session = new_session("m", "be brief", endpoint=ENDPOINT)
    for n in range(1, turns + 1):
        session.messages += tool_turn(n)
    return ChatApp(ENDPOINT, "m", tmp_path, config_path, resume_session=session)


def summaries(*texts: str, usage: dict | None = None):
    pending = list(texts)
    requests: list[list[dict]] = []
    models: list[str | None] = []

    async def stream(messages, model=None):
        requests.append(messages)
        models.append(model)
        yield {"kind": "thinking", "chunk": "hmm"}
        yield {"kind": "content", "chunk": pending.pop(0)}
        if usage is not None:
            yield {"kind": "usage", "usage": usage}

    stream.requests = requests  # type: ignore[attr-defined]
    stream.models = models  # type: ignore[attr-defined]
    return stream


def recording_chat(*usages: dict | None):
    pending = list(usages) or [None]
    requests: list[list[dict]] = []

    async def stream(messages, model=None):
        requests.append([dict(m) for m in messages])
        yield {"kind": "content", "chunk": "ok"}
        usage = pending.pop(0) if len(pending) > 1 else pending[0]
        if usage is not None:
            yield {"kind": "usage", "usage": usage}

    stream.requests = requests  # type: ignore[attr-defined]
    return stream


async def wait_idle(app: ChatApp, pilot) -> None:
    await pilot.pause()
    async with asyncio.timeout(3):
        while app.is_generating:
            await pilot.pause()
    await pilot.pause()


async def replayed(app: ChatApp, pilot) -> None:
    """Wait until a resumed conversation is on screen (replay runs after the first refresh)."""
    async with asyncio.timeout(3):
        while not any(m._role == "assistant" for m in app.query(Message)):
            await pilot.pause()
    await pilot.pause()


async def command(app: ChatApp, pilot, text: str) -> None:
    field = app.query_one(ChatInput)
    field.load_text(text)
    await pilot.press("enter")
    await pilot.pause()
    await app.workers.wait_for_complete()
    await wait_idle(app, pilot)


def last_note(app: ChatApp) -> str:
    return app.query(Message).last()._content


def size(messages: list[dict]) -> int:
    return len(json.dumps(messages))


async def test_compact_rewrites_history_and_shrinks_the_next_request(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    summary = summaries("the gist", usage={"prompt_tokens": 5200, "completion_tokens": 200})
    chat = recording_chat({"prompt_tokens": 1500, "completion_tokens": 20})
    monkeypatch.setattr(app, "_stream_summary", summary)
    monkeypatch.setattr(app, "_stream_chat", chat)
    original = [dict(m) for m in app._history]
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        app._last_usage = {"prompt_tokens": 9000, "completion_tokens": 1000}
        await command(app, pilot, "/compact")
        note = last_note(app)
        assert note.startswith("Compacted 16 messages into a summary · ~")
        # Scaled from the last reported use (10k) by the share of request text removed.
        saved = float(note.split("~")[1].split("k tokens saved")[0]) * 1000
        assert 3000 < saved < 10_000
        assert note.endswith("; the saved session keeps the originals.")
        # Until the next reply reports it, the meters show what is left of the 10k.
        assert app._context_is_estimate()
        assert app._context_shown() == pytest.approx(10_000 - saved, abs=100)
        assert app.query_one("#ctx-meter").has_class("visible")
        # The whole conversation became the summary; only the system message is left.
        assert app._history == [{"role": "system", "content": "be brief", "summary": "the gist"}]
        sent = summary.requests[0][1]["content"]
        assert "question 1" in sent and "answer 4" in sent

        await command(app, pilot, "continue")
        request = chat.requests[0]
        assert request[-1] == {"role": "user", "content": "continue"}
        assert size(request) < size([*original, request[-1]])
        # The reply's real counts replace the estimate.
        assert not app._context_is_estimate()
        assert app._context_shown() == 1520

    saved = load_session(next(tmp_path.rglob("*.json")))
    assert saved.messages[0]["summary"] == "the gist"
    [record] = saved.compactions
    assert record["kind"] == "summary" and record["summary"] == "the gist"
    assert record["messages"] == original[1:]
    assert saved.title == "question 1"


async def test_compact_twice_keeps_one_summary_and_both_archives(tmp_path, monkeypatch):
    app = resumed_app(tmp_path, turns=6)
    summary = summaries("FIRST", "SECOND")
    monkeypatch.setattr(app, "_stream_summary", summary)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "/compact")
        app._history += tool_turn(7) + tool_turn(8)
        await command(app, pilot, "/compact")
        assert "FIRST" in summary.requests[1][1]["content"]
        assert app._history[0]["summary"] == "SECOND"
        assert [m["role"] for m in app._history].count("system") == 1
    saved = load_session(next(tmp_path.rglob("*.json")))
    assert [r["summary"] for r in saved.compactions] == ["FIRST", "SECOND"]
    archived_users = [
        m["content"] for r in saved.compactions for m in r["messages"] if m["role"] == "user"
    ]
    assert archived_users == [f"question {n}" for n in range(1, 9)]


async def test_compacted_session_reloads_with_a_marker(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    monkeypatch.setattr(app, "_stream_summary", summaries("gist"))
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "/compact")
    saved = load_session(next(tmp_path.rglob("*.json")))
    again = ChatApp(ENDPOINT, "m", tmp_path, None, resume_session=saved)
    async with again.run_test() as pilot:
        await pilot.pause()
        notes = [m._content for m in again.query(Message) if m._role == "system-note"]
        assert notes[0] == "Earlier turns were compacted into a summary."
        assert again._history == saved.messages


async def test_compact_tools_stubs_old_output_without_a_request(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)

    async def never(messages, model=None):
        raise AssertionError("no summary request expected")
        yield {}

    monkeypatch.setattr(app, "_stream_summary", never)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "/compact tools")
        assert last_note(app) == (
            "Dropped 2 older tool outputs from context; the saved session keeps them."
        )
        outputs = [m["content"] for m in app._history if m["role"] == "tool"]
        assert outputs[:2] == [TOOL_OUTPUT_DROPPED] * 2
        assert outputs[2].startswith("output 3")
    saved = load_session(next(tmp_path.rglob("*.json")))
    assert saved.compactions[0]["kind"] == "tools"
    assert [m["tool_call_id"] for m in saved.compactions[0]["messages"]] == ["c1", "c2"]


async def test_compact_with_nothing_to_summarise_leaves_history(tmp_path, monkeypatch):
    app = resumed_app(tmp_path, turns=0)
    async with app.run_test() as pilot:
        await pilot.pause()
        before = list(app._history)
        await command(app, pilot, "/compact")
        assert "Nothing to compact yet" in last_note(app)
        assert app._history == before


async def test_compact_is_refused_while_a_reply_is_generating(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow(messages, model=None):
        started.set()
        await release.wait()
        yield {"kind": "content", "chunk": "done"}

    async def never(messages, model=None):
        raise AssertionError("no summary request expected")
        yield {}

    monkeypatch.setattr(app, "_stream_chat", slow)
    monkeypatch.setattr(app, "_stream_summary", never)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        app._start_turn("question 5")
        await asyncio.wait_for(started.wait(), 2)
        before = list(app._history)
        await app._dispatch_command("/compact")
        assert "Stop the reply" in last_note(app)
        assert app._history == before
        assert app._session.compactions == []
        release.set()
        await wait_idle(app, pilot)


async def test_escape_stops_compaction_and_keeps_history(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    started = asyncio.Event()
    closed = asyncio.Event()

    async def hang(messages, model=None):
        try:
            started.set()
            await asyncio.Event().wait()
            yield {}
        finally:
            closed.set()

    monkeypatch.setattr(app, "_stream_summary", hang)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        before = list(app._history)
        app.query_one(ChatInput).load_text("/compact")
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), 2)
        assert app.is_generating
        assert app.query_one("#activity-label").render().plain == "Compacting…"
        await app._dispatch_command("/new")
        assert app._history == before  # session changes wait for the compaction
        await pilot.press("escape")
        await asyncio.wait_for(closed.wait(), 2)
        await wait_idle(app, pilot)
        assert "Compaction stopped" in last_note(app)
        assert app._history == before
        assert app._session.compactions == []
        assert "stop" in app._completed_hints


async def test_failed_summary_leaves_history(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)

    async def fail(messages, model=None):
        raise RuntimeError("Request failed (HTTP 500).")
        yield {}

    monkeypatch.setattr(app, "_stream_summary", fail)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        before = list(app._history)
        await command(app, pilot, "/compact")
        last = app.query(Message).last()
        assert last._role == "error" and "Could not compact" in last._content
        assert app._history == before
        assert app._session.compactions == []


def config_file(tmp_path: Path, enabled: bool) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(
        f"tui_auto_compact = {'true' if enabled else 'false'}\n"
        "tui_auto_compact_threshold = 0.8\n"
        'tui_completed_hints = ["send", "newline", "commands", "details", "stop"]\n'
    )
    return path


@pytest.mark.parametrize(
    ("enabled", "used", "length", "compacts"),
    [
        (True, 790, 1000, False),
        (True, 800, 1000, True),
        (True, 950, None, False),
        (False, 950, 1000, False),
    ],
)
async def test_auto_compaction_only_past_the_threshold_when_enabled(
    tmp_path, monkeypatch, enabled, used, length, compacts
):
    async def lookup(base_url, api_key, model):
        return length

    monkeypatch.setattr("drove.tui.fetch_context_length", lookup)
    sessions = tmp_path / "sessions"
    app = resumed_app(sessions, config_path=config_file(tmp_path, enabled))
    summary = summaries("gist")
    monkeypatch.setattr(app, "_stream_summary", summary)
    monkeypatch.setattr(
        app, "_stream_chat", recording_chat({"prompt_tokens": used - 10, "completion_tokens": 10})
    )
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await pilot.pause()
        await command(app, pilot, "question 5")
        assert bool(summary.requests) is compacts
        assert ("summary" in app._history[0]) is compacts
        if compacts:
            assert "Auto-compacted" in last_note(app)
            # The finished turn, reply included, is part of the summary.
            assert len(app._history) == 1
            assert "question 5" in summary.requests[0][1]["content"]
            assert app._last_usage == {}


async def test_auto_compaction_then_sends_queued_prompt(tmp_path, monkeypatch):
    async def lookup(base_url, api_key, model):
        return 1000

    monkeypatch.setattr("drove.tui.fetch_context_length", lookup)
    app = resumed_app(tmp_path / "sessions", config_path=config_file(tmp_path, True))
    monkeypatch.setattr(app, "_stream_summary", summaries("gist", "gist 2"))
    chat = recording_chat({"prompt_tokens": 900, "completion_tokens": 10})
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await pilot.pause()
        app._start_turn("question 5")
        app._enqueue("question 6")
        async with asyncio.timeout(3):
            while len(chat.requests) < 2 or app.is_generating:
                await pilot.pause()
        second = chat.requests[1]
        assert "summary" in second[0]
        assert second[-1] == {"role": "user", "content": "question 6"}


async def test_summary_request_goes_to_the_active_model_without_tools(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    payloads: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        chunk = {"choices": [{"delta": {"content": "server gist"}}]}
        return httpx.Response(
            200,
            headers={"X-Drove-Context-Length": "64000"},
            text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "/compact")
        [payload] = payloads
        assert payload["model"] == "m"
        assert "tools" not in payload
        assert app._history[0]["summary"] == "server gist"
        assert app._context_length == 64000


async def test_quit_during_compaction_exits_without_compacting(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    started = asyncio.Event()

    async def hang(messages, model=None):
        started.set()
        await asyncio.Event().wait()
        yield {}

    monkeypatch.setattr(app, "_stream_summary", hang)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        before = list(app._history)
        app.query_one(ChatInput).load_text("/compact")
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), 2)
        await app.action_quit()
        async with asyncio.timeout(3):
            while app.is_running:
                await pilot.pause()
        assert app._history == before
        assert app._session.compactions == []


@pytest.mark.parametrize(
    ("arg", "expected"),
    [
        ("", None),
        ("  ", None),
        ("on", (True, None)),
        ("off", (False, None)),
        ("80%", (True, 0.8)),
        ("0.75", (True, 0.75)),
        ("on 60%", (True, 0.6)),
        ("off 0.8", None),
        ("80", None),
    ],
)
def test_parse_auto_compact_arg_enables_on_threshold(arg, expected):
    assert _parse_auto_compact_arg(arg) == expected


async def test_autocompact_command_shows_toggles_and_persists_settings(tmp_path):
    cfg = config_file(tmp_path, enabled=False)
    app = resumed_app(tmp_path / "sessions", config_path=cfg)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "/autocompact")
        assert "Auto-compaction: off (threshold: 80%)." in last_note(app)
        assert "Auto-compaction: off (/autocompact)" in app._details_text()

        await command(app, pilot, "/autocompact 75%")
        assert app._auto_compact is True
        assert app._auto_compact_threshold == pytest.approx(0.75)
        assert last_note(app) == "Auto-compaction on at 75% of context."
        assert "Auto-compaction: on at 75% (/autocompact)" in app._details_text()
        saved_cfg = read_config_file(cfg)
        assert saved_cfg["tui_auto_compact_threshold"] == pytest.approx(0.75)
        assert saved_cfg["tui_auto_compact"] is True

        await command(app, pilot, "/autocompact")
        assert "Auto-compaction: on at 75% of context." in last_note(app)

        await command(app, pilot, "/autocompact 0.9")
        assert app._auto_compact_threshold == pytest.approx(0.9)
        assert last_note(app) == "Auto-compaction on at 90% of context."
        assert read_config_file(cfg)["tui_auto_compact_threshold"] == pytest.approx(0.9)

        await command(app, pilot, "/autocompact off")
        assert app._auto_compact is False
        assert last_note(app) == "Auto-compaction off."
        assert read_config_file(cfg)["tui_auto_compact"] is False

        await command(app, pilot, "/autocompact on")
        assert app._auto_compact is True
        assert last_note(app) == "Auto-compaction on at 90% of context."
        assert read_config_file(cfg)["tui_auto_compact"] is True

        # Setting a threshold while off turns auto-compaction back on.
        await command(app, pilot, "/autocompact off")
        await command(app, pilot, "/autocompact 60%")
        assert app._auto_compact is True
        assert app._auto_compact_threshold == pytest.approx(0.6)
        assert read_config_file(cfg)["tui_auto_compact"] is True


async def test_autocompact_on_with_threshold_enables_and_triggers_immediately(
    tmp_path, monkeypatch
):
    async def lookup(base_url, api_key, model):
        return 1000

    monkeypatch.setattr("drove.tui.fetch_context_length", lookup)
    cfg = config_file(tmp_path, enabled=False)
    app = resumed_app(tmp_path / "sessions", config_path=cfg)
    summary = summaries("gist")
    monkeypatch.setattr(app, "_stream_summary", summary)
    monkeypatch.setattr(
        app, "_stream_chat", recording_chat({"prompt_tokens": 740, "completion_tokens": 10})
    )
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "/autocompact on 75%")
        assert app._auto_compact is True
        assert app._auto_compact_threshold == pytest.approx(0.75)
        assert last_note(app) == "Auto-compaction on at 75% of context."
        saved_cfg = read_config_file(cfg)
        assert saved_cfg["tui_auto_compact"] is True
        assert saved_cfg["tui_auto_compact_threshold"] == pytest.approx(0.75)

        await command(app, pilot, "question 5")
        assert len(summary.requests) == 1
        assert "summary" in app._history[0]
        assert "Auto-compacted" in last_note(app)


async def test_autocompact_without_config_file_applies_with_single_warning(tmp_path):
    app = resumed_app(tmp_path / "sessions", config_path=None)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "/autocompact on 0.6")
        assert app._auto_compact is True
        assert app._auto_compact_threshold == pytest.approx(0.6)
        note = last_note(app)
        assert note.startswith("Auto-compaction on at 60% of context.")
        assert note.count("Not saved: no config file was supplied.") == 1


def tool_calling_chat(*steps: tuple[str | None, dict]):
    """Replies in order: a tool call (by id) or, for None, a final answer, with usage."""
    pending = list(steps)
    requests: list[list[dict]] = []

    async def stream(messages, model=None):
        requests.append([dict(m) for m in messages])
        call_id, usage = pending.pop(0)
        if call_id is None:
            yield {"kind": "content", "chunk": "done"}
        else:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": call_id,
                "name": "read_file",
                "arguments": "{}",
            }
        yield {"kind": "usage", "usage": usage}

    stream.requests = requests  # type: ignore[attr-defined]
    return stream


def auto_app(tmp_path: Path, monkeypatch, *, turns: int = 4) -> ChatApp:
    async def lookup(base_url, api_key, model):
        return 1000

    async def run_tool(turn, call, entry=None):
        return "r" * 600

    monkeypatch.setattr("drove.tui.fetch_context_length", lookup)
    app = resumed_app(tmp_path / "sessions", turns=turns, config_path=config_file(tmp_path, True))
    monkeypatch.setattr(app, "_run_tool_call", run_tool)
    return app


def usage(total: int) -> dict:
    return {"prompt_tokens": total - 10, "completion_tokens": 10}


async def test_auto_compaction_runs_mid_turn_before_the_next_request(tmp_path, monkeypatch):
    app = auto_app(tmp_path, monkeypatch)
    summary = summaries("gist")
    # 700 reported + ~150 tokens of new tool output passes 80% of 1000.
    chat = tool_calling_chat(("t1", usage(700)), (None, usage(300)))
    monkeypatch.setattr(app, "_stream_summary", summary)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "do the task")
        [request] = summary.requests
        assert "question 1" in request[1]["content"] and "do the task" in request[1]["content"]
        assert summary.models == ["m"]
        second = chat.requests[1]
        assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"]
        assert second[0]["summary"] == "gist"
        assert second[1]["content"] == "do the task"
        assert second[2]["tool_calls"][0]["id"] == "t1"
        assert second[3] == {"role": "tool", "tool_call_id": "t1", "content": "r" * 600}
        notes = [m._content for m in app.query(Message) if m._role == "system-note"]
        assert any("Auto-compacted 17 messages into a summary mid-reply" in n for n in notes)
        assert app._history[-1]["content"] == "done"
        assert app._session.messages == app._history
    saved = load_session(next((tmp_path / "sessions").rglob("*.json")))
    assert saved.message_count == 5
    assert [m["role"] for m in saved.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert saved.messages[1]["restated"] is True


async def test_no_mid_turn_compaction_below_the_threshold(tmp_path, monkeypatch):
    app = auto_app(tmp_path, monkeypatch)
    summary = summaries()
    chat = tool_calling_chat(("t1", usage(500)), (None, usage(600)))
    monkeypatch.setattr(app, "_stream_summary", summary)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "do the task")
        assert summary.requests == []
        assert len(chat.requests) == 2


async def test_failed_mid_turn_summary_is_not_retried_and_the_reply_continues(
    tmp_path, monkeypatch
):
    app = auto_app(tmp_path, monkeypatch)
    calls: list[list[dict]] = []

    async def fail(messages, model=None):
        calls.append(messages)
        raise RuntimeError("Request failed (HTTP 500).")
        yield {}

    chat = tool_calling_chat(
        ("t1", usage(900)), ("t2", usage(950)), ("t3", usage(990)), (None, usage(300))
    )
    monkeypatch.setattr(app, "_stream_summary", fail)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "do the task")
        assert len(calls) == 1
        assert len(chat.requests) == 4
        assert app._history[-1]["content"] == "done"
        assert app._session.compactions == []
        assert not app._queue_paused
        notes = [m._content for m in app.query(Message) if m._role == "system-note"]
        assert any("Auto-compaction is off for the rest of this reply." in n for n in notes)


async def test_escape_during_mid_turn_compaction_stops_the_reply(tmp_path, monkeypatch):
    app = auto_app(tmp_path, monkeypatch)
    started = asyncio.Event()

    async def hang(messages, model=None):
        started.set()
        await asyncio.Event().wait()
        yield {}

    chat = tool_calling_chat(("t1", usage(900)), (None, usage(300)))
    monkeypatch.setattr(app, "_stream_summary", hang)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        app.query_one(ChatInput).load_text("do the task")
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), 2)
        assert app.query_one("#activity-label").render().plain == "Compacting…"
        await pilot.press("escape")
        await wait_idle(app, pilot)
        assert len(chat.requests) == 1
        assert app._session.compactions == []
        assert "summary" not in app._history[0]
        assert app._history[-1].get("stopped") is True
        notes = [m._content for m in app.query(Message) if m._role == "system-note"]
        assert any("Compaction stopped" in n for n in notes)


async def test_undo_after_compact_brings_the_compacted_turn_back(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    monkeypatch.setattr(app, "_stream_summary", summaries("gist"))
    original = [dict(m) for m in app._history]
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "/compact")
        await command(app, pilot, "/undo")
        assert "Rewound your last message" in last_note(app)
        assert app.query_one(ChatInput).text == "question 4"
        # The compaction is undone and the conversation ends before the rewound message.
        assert app._history == original[:13]
        assert app._session.compactions == []
    saved = load_session(next(tmp_path.rglob("*.json")))
    assert saved.compactions == [] and saved.messages == original[:13]


async def test_undo_past_two_compactions_keeps_the_earlier_one(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    monkeypatch.setattr(app, "_stream_summary", summaries("FIRST", "SECOND"))
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "/compact")
        app._history += tool_turn(5) + tool_turn(6)
        await command(app, pilot, "/compact")
        await command(app, pilot, "/undo")
        assert app.query_one(ChatInput).text == "question 6"
        assert app._history[0]["summary"] == "FIRST"
        assert [m["content"] for m in app._history if m["role"] == "user"] == ["question 5"]
        assert [r["summary"] for r in app._session.compactions] == ["FIRST"]


async def test_undo_of_a_mid_reply_compacted_message_restores_the_original(tmp_path, monkeypatch):
    app = auto_app(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "_stream_summary", summaries("gist"))
    monkeypatch.setattr(
        app, "_stream_chat", tool_calling_chat(("t1", usage(900)), (None, usage(300)))
    )
    original = [dict(m) for m in app._history]
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "do the task")
        assert app._history[1].get("restated")
        await command(app, pilot, "/undo")
        assert app.query_one(ChatInput).text == "do the task"
        assert app._history == original
        assert app._session.compactions == []


async def test_undo_counts_compacted_messages(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    monkeypatch.setattr(app, "_stream_summary", summaries("gist"))
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "/compact")
        await command(app, pilot, "/undo 5")
        assert last_note(app) == "Only 4 message(s) in this conversation to undo."


async def test_overflowing_request_is_compacted_and_resent(tmp_path, monkeypatch):
    app = auto_app(tmp_path, monkeypatch)
    summary = summaries("gist")
    requests: list[list[dict]] = []

    async def chat(messages, model=None):
        requests.append([dict(m) for m in messages])
        if len(requests) == 1:
            raise ContextOverflowError("Request failed (HTTP 400): too long.")
        yield {"kind": "content", "chunk": "done"}
        yield {"kind": "usage", "usage": usage(200)}

    monkeypatch.setattr(app, "_stream_summary", summary)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "do the task")
        assert len(summary.requests) == 1
        assert [m["role"] for m in requests[1]] == ["system", "user"]
        assert requests[1][1]["content"] == "do the task"
        assert app._history[-1]["content"] == "done"
        assert not [m for m in app.query(Message) if m._role == "error"]
        # The rejected attempt's empty reply bubble is gone.
        assert [m._content for m in app.query(Message) if m._role == "assistant"][-1] == "done"


async def test_overflow_after_a_tool_call_summarises_that_call_too(tmp_path, monkeypatch):
    app = auto_app(tmp_path, monkeypatch)
    summary = summaries("gist")
    requests: list[list[dict]] = []

    async def chat(messages, model=None):
        requests.append([dict(m) for m in messages])
        if len(requests) == 1:
            yield {"kind": "tool_call", "index": 0, "id": "t1", "name": "read_file"}
            yield {"kind": "usage", "usage": usage(100)}
            return
        if len(requests) == 2:
            raise ContextOverflowError("Request failed (HTTP 400): too long.")
        yield {"kind": "content", "chunk": "done"}

    monkeypatch.setattr(app, "_stream_summary", summary)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "do the task")
        assert "r" * 100 in summary.requests[0][1]["content"]
        assert [m["role"] for m in requests[2]] == ["system", "user"]
        assert app._history[-1]["content"] == "done"


@pytest.mark.parametrize("auto", [True, False])
async def test_overflow_fails_the_reply_when_it_cannot_be_compacted(tmp_path, monkeypatch, auto):
    app = auto_app(tmp_path, monkeypatch)
    app_summary = summaries("gist")
    requests: list[list[dict]] = []

    async def chat(messages, model=None):
        requests.append(messages)
        raise ContextOverflowError("Request failed (HTTP 400): too long.")
        yield {}

    monkeypatch.setattr(app, "_stream_summary", app_summary)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        app._auto_compact = auto
        await command(app, pilot, "do the task")
        # Auto-compaction on: one summary and one resend, then the error stands.
        assert len(requests) == (2 if auto else 1)
        assert len(app_summary.requests) == (1 if auto else 0)
        [error] = [m for m in app.query(Message) if m._role == "error"]
        assert "too long" in error._content


async def test_saved_estimate_counts_pending_tool_output(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        app._last_usage = {"prompt_tokens": 1000, "completion_tokens": 0}

        def saved() -> int:
            estimate = app._estimate_compaction([app._history[0]])
            assert estimate is not None
            return estimate[0] - estimate[1]

        before = saved()
        app._history.append({"role": "tool", "tool_call_id": "x", "content": "r" * 4000})
        assert saved() > before + 900


async def test_mid_turn_compaction_is_skipped_when_the_kept_call_dominates(tmp_path, monkeypatch):
    # One old turn stays below 25% of a capped 20 KiB observation.
    app = auto_app(tmp_path, monkeypatch, turns=1)

    async def huge_tool(turn, call, entry=None):
        return "r" * 200_000

    monkeypatch.setattr(app, "_run_tool_call", huge_tool)
    summary = summaries()
    chat = tool_calling_chat(("t1", usage(900)), (None, usage(300)))
    monkeypatch.setattr(app, "_stream_summary", summary)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "do the task")
        assert summary.requests == []
        assert len(chat.requests) == 2


async def test_empty_mid_turn_summary_continues_without_compacting(tmp_path, monkeypatch):
    app = auto_app(tmp_path, monkeypatch)
    summary = summaries("")
    chat = tool_calling_chat(("t1", usage(900)), ("t2", usage(950)), (None, usage(300)))
    monkeypatch.setattr(app, "_stream_summary", summary)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "do the task")
        assert len(summary.requests) == 1
        assert len(chat.requests) == 3
        assert app._history[-1]["content"] == "done"
        assert app._session.compactions == []
        assert not app._queue_paused
        assert any(
            "empty summary" in m._content for m in app.query(Message) if m._role == "system-note"
        )


async def test_quit_during_mid_turn_compaction_exits(tmp_path, monkeypatch):
    app = auto_app(tmp_path, monkeypatch)
    started = asyncio.Event()

    async def hang(messages, model=None):
        started.set()
        await asyncio.Event().wait()
        yield {}

    chat = tool_calling_chat(("t1", usage(900)), (None, usage(300)))
    monkeypatch.setattr(app, "_stream_summary", hang)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        app.query_one(ChatInput).load_text("do the task")
        await pilot.press("enter")
        await asyncio.wait_for(started.wait(), 2)
        await app.action_quit()
        async with asyncio.timeout(3):
            while app.is_running:
                await pilot.pause()
        assert len(chat.requests) == 1
        assert app._session.compactions == []


async def test_overflow_with_nothing_to_summarise_fails_cleanly(tmp_path, monkeypatch):
    app = auto_app(tmp_path, monkeypatch)
    app._history[:] = app._history[:1]
    summary = summaries()

    async def chat(messages, model=None):
        raise ContextOverflowError("Request failed (HTTP 400): too long.")
        yield {}

    monkeypatch.setattr(app, "_stream_summary", summary)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await pilot.pause()
        await command(app, pilot, "do the task")
        assert summary.requests == []
        [error] = [m for m in app.query(Message) if m._role == "error"]
        assert "too long" in error._content
        assert app._history[-1] == {"role": "user", "content": "do the task"}
        assert not app.is_generating


async def test_overflow_whose_summary_fails_reports_both(tmp_path, monkeypatch):
    app = auto_app(tmp_path, monkeypatch)

    async def chat(messages, model=None):
        raise ContextOverflowError("Request failed (HTTP 400): too long.")
        yield {}

    async def fail(messages, model=None):
        raise RuntimeError("Request failed (HTTP 500).")
        yield {}

    monkeypatch.setattr(app, "_stream_summary", fail)
    monkeypatch.setattr(app, "_stream_chat", chat)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        await command(app, pilot, "do the task")
        notes = [m._content for m in app.query(Message) if m._role == "system-note"]
        assert any("Could not compact" in n for n in notes)
        [error] = [m for m in app.query(Message) if m._role == "error"]
        assert "too long" in error._content
        assert app._session.compactions == []
        assert not app.is_generating


async def test_a_second_compaction_estimates_from_the_first(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        app._last_usage = {}
        app._set_context_estimate(4000)
        used, after = app._estimate_compaction([app._history[0]])
        assert used == 4000 and 0 < after < 4000
        # Tool output added since the first compaction counts toward the second.
        app._history.append({"role": "tool", "tool_call_id": "x", "content": "r" * 4000})
        used, _ = app._estimate_compaction([app._history[0]])
        assert 4900 < used < 5100
        app._set_context_estimate(None)
        assert app._estimate_compaction([app._history[0]]) is None


async def test_resumed_session_shows_its_saved_context_use(tmp_path):
    session = new_session("m", "be brief", endpoint=ENDPOINT)
    session.messages += tool_turn(1)
    session.context_tokens = 7000
    app = ChatApp(ENDPOINT, "m", tmp_path, None, resume_session=session)
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        assert app._context_is_estimate()
        assert app._context_shown() == 7000
        assert app.query_one("#ctx-meter").has_class("visible")


async def test_saved_session_keeps_context_use_for_a_resume(tmp_path, monkeypatch):
    app = resumed_app(tmp_path)
    monkeypatch.setattr(app, "_stream_summary", summaries("gist"))
    monkeypatch.setattr(
        app, "_stream_chat", recording_chat({"prompt_tokens": 1500, "completion_tokens": 20})
    )
    async with app.run_test() as pilot:
        await replayed(app, pilot)
        app._last_usage = {"prompt_tokens": 9000, "completion_tokens": 1000}
        await command(app, pilot, "/compact")
        estimate = app._context_shown()
        assert estimate is not None and estimate < 10_000
        assert load_session(next(tmp_path.rglob("*.json"))).context_tokens == estimate
        await command(app, pilot, "continue")
    assert load_session(next(tmp_path.rglob("*.json"))).context_tokens == 1520
