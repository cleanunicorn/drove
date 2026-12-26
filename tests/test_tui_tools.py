"""Live tool feedback: running entries, activity label, end states and streamed output."""

from __future__ import annotations

import asyncio
import json
import shlex
import threading
import tomllib
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from drove import tools
from drove.compaction import outgoing_messages
from drove.sessions import Session, load_session, new_session, session_tool_stats
from drove.tool_policy import TOOL_OUTPUT_LIMIT, TRUNCATION_NOTICE, Grant, cap_output
from drove.tools import ToolFailure, stop_background_tasks
from drove.tui import (
    TOOL_DENIED,
    TOOL_OUTPUT_LINES,
    GoChat,
    InlineToolApproval,
    TerminalSize,
    ToolCallEntry,
    ToolOutputTail,
)
from tests.chat_helpers import (
    answer,
    idle,
    messages,
    shutdown_chat,
    submit,
    until,
)
from tests.chat_helpers import tools as chat_tools

LONG_ARGUMENTS = '{"path": "' + "x" * 100 + '"}'


def chat_app(tmp_path: Path) -> GoChat:
    return GoChat("http://localhost:8080", "test-model", tmp_path, None)


@asynccontextmanager
async def running(chat: GoChat, *, size: tuple[int, int] | None = None, with_tick: bool = False):
    if size is not None:
        chat.terminal = TerminalSize(*size)
    await chat.start()
    await idle(chat)
    tick_task = asyncio.create_task(chat.tick()) if with_tick else None
    try:
        yield chat
    finally:
        await shutdown_chat(chat)
        if tick_task is not None:
            tick_task.cancel()
            await asyncio.gather(tick_task, return_exceptions=True)


def title(chat: GoChat, entry: ToolCallEntry) -> str:
    return chat._tool_data(entry)["Title"]


def body(chat: GoChat, entry: ToolCallEntry) -> str:
    return chat._tool_data(entry)["Body"]


def activity(chat: GoChat) -> str:
    return chat.frame()["Activity"]


def tool_then_reply(requests: list, name: str = "read_file", arguments: str = LONG_ARGUMENTS):
    async def stream(messages):
        requests.append([dict(m) for m in messages])
        if len(requests) == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "c1",
                "name": name,
                "arguments": arguments,
            }
        else:
            yield {"kind": "content", "chunk": "Done"}

    return stream


async def test_running_entry_names_tool_then_finishes_in_place(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    started, release = threading.Event(), threading.Event()
    requests: list = []

    def execute(name, arguments, on_output=None, **kwargs):
        started.set()
        assert release.wait(3)
        return "the result"

    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests))
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app):
        try:
            app._start_turn("go")
            await until(started.is_set)
            [entry] = chat_tools(app)
            assert entry.state == "running"
            running_title = title(app, entry)
            assert running_title.startswith(f"{entry.started_at:%H:%M:%S}  ⟳ read_file  ")
            assert "xxxxx" in running_title and "…" in running_title
            assert "x" * 100 not in running_title
            assert running_title.split()[-2:] == ["running", "0s"]
            assert activity(app) == "Running read_file… 0s"

            # Elapsed time ticks in both the activity label and the entry title.
            assert entry.started is not None
            entry.started -= 5
            assert activity(app) == "Running read_file… 5s"
            assert title(app, entry).split()[-2:] == ["running", "5s"]

            release.set()
            await idle(app)
            assert chat_tools(app) == [entry]
            assert entry.state == "done"
            assert "✓ read_file  " in title(app, entry)
            assert entry.duration_ms is not None and entry.duration_ms >= 5000
            assert title(app, entry).endswith(f"{entry.duration_ms / 1000:.1f}s")
            assert "Result:\nthe result" in body(app, entry)
            assert requests[1][-1]["progress"]["read_key"]
            assert outgoing_messages(requests[1])[-1] == {
                "role": "tool",
                "tool_call_id": "c1",
                "content": "the result",
            }
            assert activity(app) == ""
        finally:
            release.set()


async def test_tool_followup_waits_for_model_before_showing_replying(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    waiting, release = asyncio.Event(), asyncio.Event()
    generate = tool_then_reply([])

    async def stream(messages):
        if messages[-1]["role"] == "tool":
            waiting.set()
            await release.wait()
        async for event in generate(messages):
            yield event

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "ok")
    async with running(app):
        app._start_turn("go")
        try:
            await until(waiting.is_set)
            frame = app.frame()
            assert frame["Activity"] == "Waiting for model after tool…"
            assert frame["Phase"] == "waiting_after_tool"
            assert frame["Quiet"] < 5
        finally:
            release.set()
            await idle(app)


@pytest.mark.parametrize(
    ("result", "state", "mark"),
    [("fine", "done", "✓"), (ToolFailure("Error: file not found: x"), "failed", "✗")],
)
async def test_done_and_failed_are_distinct(tmp_path, monkeypatch, result, state, mark):
    app = chat_app(tmp_path)
    requests: list = []
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, arguments="{}"))
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: result)
    async with running(app):
        await submit(app, "go")
        [entry] = chat_tools(app)
        assert entry.state == state
        row = app._tool_data(entry)
        assert row["State"] == state
        assert f"{mark} read_file" in row["Title"]
        assert ("failed" in row["Title"]) == (state == "failed")
        # The model still receives the exact text, as a plain string.
        content = requests[1][-1]["content"]
        assert content == str(result) and type(content) is str


async def test_tool_that_raises_after_starting_is_failed_not_skipped(tmp_path, monkeypatch):
    app = chat_app(tmp_path)

    def crash(*args, **kwargs):
        raise TypeError("expected str, not NoneType")

    monkeypatch.setattr(app, "_stream_chat", tool_then_reply([], arguments='{"path": null}'))
    monkeypatch.setattr("drove.tui.execute_tool", crash)
    async with running(app):
        await submit(app, "go")
        [entry] = chat_tools(app)
        assert entry.state == "failed"
        assert "✗ read_file" in title(app, entry) and "failed" in title(app, entry)
        assert entry.result is not None and entry.result.startswith("Error executing tool:")
        assert "expected str, not NoneType" in body(app, entry)
        # The turn still ends in the existing error bubble with a paired tool history.
        assert messages(app, "error")
        assert app._history[-1]["role"] == "tool"


async def test_denied_tool_is_distinct_and_never_runs(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    requests: list = []
    executed: list = []

    async def deny(name, arguments):
        return False

    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "shell_execute", "{}"))
    monkeypatch.setattr(app, "_tool_allowed", deny)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: executed.append(args))
    async with running(app):
        await submit(app, "go")
        [entry] = chat_tools(app)
        assert executed == []
        assert entry.state == "denied"
        assert title(app, entry).startswith("⊘ shell_execute denied")
        assert requests[1][-1]["content"] == TOOL_DENIED


async def test_pending_approval_is_not_shown_as_running_and_stop_marks_not_run(
    tmp_path, monkeypatch
):
    app = chat_app(tmp_path)
    asked = asyncio.Event()

    async def wait_forever(name, arguments):
        asked.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(app, "_stream_chat", tool_then_reply([], "shell_execute", "{}"))
    monkeypatch.setattr(app, "_tool_allowed", wait_forever)
    async with running(app):
        app._start_turn("go")
        await asyncio.wait_for(asked.wait(), 2)
        [entry] = chat_tools(app)
        assert entry.state == "pending"
        assert title(app, entry).startswith("? shell_execute")
        assert title(app, entry).endswith("· pending")
        assert activity(app) == "Replying…"
        await app.handle({"Kind": "stop"})
        await idle(app)
        assert entry.state == "stopped"
        assert title(app, entry).startswith("⊘ shell_execute not run")
        assert "not executed" in app._history[-1]["content"]


async def test_shell_output_streams_into_the_running_entry_bounded(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    streamed, flood, release = threading.Event(), threading.Event(), threading.Event()
    requests: list = []
    full = "".join(f"line {i}\n" for i in range(5000))

    def execute(name, arguments, on_output=None, **kwargs):
        assert on_output is not None
        on_output("partial without newline")
        streamed.set()
        assert flood.wait(3)
        for i in range(0, len(full), 1000):
            on_output(full[i : i + 1000])
        assert release.wait(3)
        return full

    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "shell_execute", "{}"))
    monkeypatch.setattr(app, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app, with_tick=True):
        try:
            app._start_turn("go")
            await until(streamed.is_set)
            [entry] = chat_tools(app)
            await until(lambda: bool(app._live_tail))
            assert app._tool_data(entry)["Tail"] == "partial without newline"
            assert entry.state == "running"

            # A flood keeps only a short tail on screen.
            flood.set()
            await until(lambda: "line 4999" in app._live_tail)
            shown = app._tool_data(entry)["Tail"].split("\n")
            assert shown[0] == "… earlier output omitted"
            assert len(shown) == TOOL_OUTPUT_LINES + 1
            assert shown[-1] == "line 4999"

            release.set()
            await idle(app)
            assert entry.state == "done"
            assert app._tool_data(entry)["Tail"] == ""
            # The model receives the capped result independently of the live preview.
            assert requests[1][-1]["content"] == cap_output(full)
        finally:
            flood.set()
            release.set()


async def test_stop_while_streaming_keeps_the_result_and_skips_follow_up(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    streamed, release = threading.Event(), threading.Event()
    requests: list = []

    def execute(name, arguments, on_output=None, **kwargs):
        on_output("working")
        streamed.set()
        assert release.wait(3)
        return "STDOUT:\nworking\nReturn code: 0"

    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "shell_execute", "{}"))
    monkeypatch.setattr(app, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app, with_tick=True):
        try:
            app._start_turn("go")
            await until(streamed.is_set)
            [entry] = chat_tools(app)
            await until(lambda: bool(app._live_tail))
            await app.handle({"Kind": "stop"})
            assert app.is_generating
            assert activity(app) == "Stopping…"
            release.set()
            await idle(app)
            assert entry.state == "done"
            assert len(requests) == 1
            assert app._history[-1]["content"] == "STDOUT:\nworking\nReturn code: 0"
            assert app._turn is None
        finally:
            release.set()


async def test_replayed_tool_calls_render_finished_without_guessing(tmp_path):
    session = new_session("test-model")
    session.messages += [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                },
                {
                    "id": "b",
                    "type": "function",
                    "function": {"name": "shell_execute", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "Error: looks like a failure"},
        {"role": "tool", "tool_call_id": "b", "content": TOOL_DENIED},
    ]
    app = GoChat("http://localhost:8080", "test-model", tmp_path, None, resume_session=session)
    async with running(app):
        replayed, denied = chat_tools(app)
        assert replayed.state == "finished"
        assert title(app, replayed) == "⚙ read_file → Error: looks like a failure"
        assert denied.state == "denied"


def test_output_tail_is_bounded_thread_safe_and_ignores_late_output():
    tail = ToolOutputTail(limit=100)
    assert tail.take() is None
    threads = [
        threading.Thread(target=lambda: [tail.append("y" * 10) for _ in range(100)])
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    shown = tail.take()
    assert shown == "… earlier output omitted\n" + "y" * 100
    assert tail.take() is None
    tail.close()
    tail.append("late")
    assert tail.take() is None


async def test_allow_always_persists_only_the_chosen_tool(tmp_path, monkeypatch):
    """ "Allow always" writes just the chosen grant: other keys and env values stay out."""
    app, _, config_path = policy_app(tmp_path, monkeypatch)
    existing = Grant("list_files", directory=str(tmp_path)).token()
    config_path.write_text(f"listen_port = 7000\nallowed_tools = [{json.dumps(existing)}]\n")
    env_grant = Grant("read_file", directory="/from-env").token()
    monkeypatch.setenv("DROVE_LISTEN_PORT", "9000")
    monkeypatch.setenv("DROVE_ALLOWED_TOOLS", json.dumps([env_grant]))
    outside = outside_dir(tmp_path)
    answering(app, monkeypatch, "allow-always", "allow-always")

    assert await app._tool_allowed("read_file", json.dumps({"path": str(outside / "a.txt")}))
    # write_file stays per-call: even an "always" answer persists nothing for it.
    assert await app._tool_allowed("write_file", json.dumps({"path": "x", "content": ""}))

    chosen = Grant("read_file", directory=str(outside.resolve())).token()
    assert tomllib.loads(config_path.read_text()) == {
        "listen_port": 7000,
        "allowed_tools": [existing, chosen],
    }


async def test_allow_always_save_failure_warns_and_keeps_the_session_grant(tmp_path, monkeypatch):
    import drove.config
    from drove.config import ConfigError

    app, _, config_path = policy_app(tmp_path, monkeypatch)
    config_path.write_text('listen_port = "broken"\n')  # any invalid key blocks the save
    outside = outside_dir(tmp_path)
    notified: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app, "notify", lambda msg, severity="information", **_: notified.append((msg, severity))
    )
    calls: list[str] = []

    def failing_add(token: str, path) -> None:
        calls.append(token)
        raise ConfigError("Invalid config file")

    monkeypatch.setattr(drove.config, "add_allowed_tool", failing_add)
    answering(app, monkeypatch, "allow-always")

    target = json.dumps({"path": str(outside / "a.txt")})
    assert await app._tool_allowed("read_file", target)
    assert len(calls) == 1
    assert notified == [
        ("The approval could not be saved to config; it applies to this session.", "warning")
    ]
    # The toast fades; Info keeps the warning for the rest of the run.
    assert "── Warnings this run ──" in app._details_text()
    assert "The approval could not be saved to config" in app._details_text()
    # The session grant still holds: the same read does not ask again.
    assert await app._tool_allowed("read_file", target)


# ── Approval policy in the chat (AC2, AC3) ──────────────────────────────────────


def policy_app(
    tmp_path: Path,
    monkeypatch,
    endpoint: str = "http://localhost:8080",
    skip_permissions: bool = False,
):
    """A chat started in *work*, with its own config file."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    config = tmp_path / "config.toml"
    config.write_text("listen_port = 7000\n")
    app = GoChat(
        endpoint, "test-model", tmp_path / "sessions", config, skip_permissions=skip_permissions
    )
    return app, work, config


def answering(app: GoChat, monkeypatch, *choices: str) -> list[InlineToolApproval]:
    """Answer each inline confirmation with the next of *choices*; return the prompts shown."""
    shown: list[InlineToolApproval] = []
    answers = iter(choices)

    async def ask_approval(approval: InlineToolApproval):
        shown.append(approval)
        return next(answers)

    monkeypatch.setattr(app, "_ask_approval", ask_approval)
    return shown


def outside_dir(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    (outside / "deep").mkdir(parents=True)
    (outside / "secret.txt").write_text("secret")
    return outside


async def test_reads_ask_only_outside_the_working_directory(tmp_path, monkeypatch):
    app, work, _ = policy_app(tmp_path, monkeypatch)
    outside = outside_dir(tmp_path)
    (work / "link").symlink_to(outside)
    shown = answering(app, monkeypatch, "deny-once", "deny-once", "deny-once", "deny-once")

    assert await app._tool_allowed("read_file", json.dumps({"path": "notes.txt"}))
    assert await app._tool_allowed("list_files", "{}")
    assert await app._tool_allowed("search_files", json.dumps({"path": "."}))
    assert shown == []

    assert not await app._tool_allowed("read_file", json.dumps({"path": str(outside / "x")}))
    assert not await app._tool_allowed("list_files", json.dumps({"path": "link"}))
    assert not await app._tool_allowed("search_files", json.dumps({"path": "link/deep"}))
    assert not await app._tool_allowed("read_file", json.dumps({"path": "../outside/x"}))
    assert len(shown) == 4
    assert all("outside the working directory" in modal._reason for modal in shown)


def endpoint(monkeypatch, *replies: list[dict]) -> list[dict]:
    """Answer each request with the next of *replies*, a list of deltas; return the requests."""
    requests: list[dict] = []
    waiting = iter(replies)

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        deltas = next(waiting)
        chunks = [{"choices": [{"index": 0, "delta": delta}]} for delta in deltas]
        chunks[-1]["choices"][0]["finish_reason"] = "stop"
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return httpx.Response(200, text=body + "data: [DONE]\n\n")

    client = httpx.AsyncClient
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(reply), **kwargs),
    )
    return requests


def call_delta(name: str, arguments: str) -> dict:
    function = {"name": name, "arguments": arguments}
    return {"tool_calls": [{"index": 0, "id": "c1", "function": function}]}


FILE_TOOLS = [
    ("read_file", {}),
    ("list_files", {}),
    ("search_files", {}),
    ("explore_codebase", {"question": "q"}),
    ("write_file", {"content": "c"}),
    ("edit_file", {"old_string": "a", "new_string": "b"}),
]


@pytest.mark.parametrize("mode", ["standard", "ask", "allow all"])
@pytest.mark.parametrize("path", ["a\0b", "a\ud800b", "~\0", "~\ud800"])
@pytest.mark.parametrize(("name", "rest"), FILE_TOOLS)
async def test_a_path_the_system_rejects_does_not_end_the_reply(
    tmp_path, monkeypatch, name, rest, path, mode
):
    app, work, _ = policy_app(tmp_path, monkeypatch)
    app._allow_all = mode == "allow all"
    app._access = {name: "ask"} if mode == "ask" else {}
    shown = answering(app, monkeypatch, "allow-once")
    call = call_delta(name, json.dumps({"path": path, **rest}))
    requests = endpoint(monkeypatch, [call], [{"content": "Done"}])
    async with running(app):
        await submit(app, "go")
        [entry] = chat_tools(app)
    assert entry.state == "failed"
    assert len(requests) == 2, app._last_reply_outcome
    assert requests[1]["messages"][-1]["content"].startswith("Error: path must ")
    # Only a change to a file asks: the other calls fail before they do anything.
    assert len(shown) == (name in ("write_file", "edit_file") and mode != "allow all")
    assert list(work.iterdir()) == []


@pytest.mark.parametrize("allow_all", [False, True])
@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        *(
            (name, {"path": "~no-such-user/x", **rest}, "no home directory for ~no-such-user/x")
            for name, rest in FILE_TOOLS
        ),
        (
            "shell_execute",
            {"command": "ls", "workdir": "~no-such-user"},
            "no home directory for ~no-such-user",
        ),
        ("fetch_url", {"url": "https://x.test/\ud83d"}, "arguments must be valid Unicode"),
    ],
)
async def test_a_place_that_does_not_exist_does_not_end_the_reply(
    tmp_path, monkeypatch, name, arguments, error, allow_all
):
    app, _, _ = policy_app(tmp_path, monkeypatch)
    app._allow_all = allow_all
    answering(app, monkeypatch, "allow-once")
    call = call_delta(name, json.dumps(arguments))
    requests = endpoint(monkeypatch, [call], [{"content": "Done"}])
    async with running(app):
        await submit(app, "go")
    assert len(requests) == 2, app._last_reply_outcome
    assert requests[1]["messages"][-1]["content"] == f"Error: {error}"


@pytest.mark.parametrize(
    ("deltas", "text", "path"),
    [
        ([{"content": "a\ud83d"}, {"content": "\ude42 b"}], "a🙂 b", None),
        ([{"content": "a\ud83d"}, {"content": "b\udc00"}, {"content": "\ud83d"}], "a�b��", None),
        ([call_delta("list_files", '{"path": "\ud83d"}')], "", "�"),
        (
            [call_delta("list_files", '{"path": "\ud83d'), call_delta("", '\ude42"}')],
            "",
            "🙂",
        ),
    ],
    ids=["split-text", "half-text", "half-argument", "split-argument"],
)
async def test_broken_characters_from_the_endpoint_do_not_break_the_chat(
    tmp_path, monkeypatch, deltas, text, path
):
    app, _, _ = policy_app(tmp_path, monkeypatch)
    done = [{"content": "Done"}]
    requests = endpoint(monkeypatch, deltas, *([done] if path else []), done)
    async with running(app):
        await submit(app, "go")
        await submit(app, "again")
        [saved] = map(load_session, (tmp_path / "sessions").rglob("*.json"))
    reply = requests[-1]["messages"][1]
    assert (reply["content"] or "") == text and saved.messages[-1]["content"] == "Done"
    if path:
        assert json.loads(reply["tool_calls"][0]["function"]["arguments"]) == {"path": path}


async def test_loading_another_session_revokes_its_predecessors_temporary_grants(
    tmp_path, monkeypatch
):
    app, _, _ = policy_app(tmp_path, monkeypatch)
    outside = outside_dir(tmp_path)
    arguments = json.dumps({"path": str(outside / "secret.txt")})
    shown = answering(app, monkeypatch, "allow-session", "deny-once")
    async with running(app):
        assert await app._tool_allowed("read_file", arguments)
        assert app._call_grant is not None
        assert await app._tool_allowed("read_file", arguments)
        assert len(shown) == 1
        await app._load_session(new_session("test-model", endpoint=app._endpoint))
        assert app._call_grant is None
        assert not await app._tool_allowed("read_file", arguments)
        assert len(shown) == 2


async def test_every_read_asks_with_a_remote_endpoint(tmp_path, monkeypatch):
    app, _, config = policy_app(tmp_path, monkeypatch, "https://api.example.com")
    config.write_text(
        f"allowed_tools = [{json.dumps(Grant('read_file', directory='/').token())}]\n"
    )
    shown = answering(app, monkeypatch, "allow-once", "allow-once")

    assert await app._tool_allowed("read_file", json.dumps({"path": "notes.txt"}))
    assert await app._tool_allowed("read_file", json.dumps({"path": "notes.txt"}))
    assert len(shown) == 2
    assert all(modal._per_call and "not local" in modal._reason for modal in shown)


async def test_allow_always_saves_a_directory_scope_and_nothing_else(tmp_path, monkeypatch):
    app, _, config = policy_app(tmp_path, monkeypatch)
    monkeypatch.setenv("DROVE_LISTEN_PORT", "9000")
    outside = outside_dir(tmp_path)
    (tmp_path / "sibling").mkdir()
    shown = answering(app, monkeypatch, "allow-always", "deny-once")

    assert await app._tool_allowed("read_file", json.dumps({"path": str(outside / "a.txt")}))
    assert await app._tool_allowed("read_file", json.dumps({"path": str(outside / "deep/b")}))
    assert not await app._tool_allowed(
        "read_file", json.dumps({"path": str(tmp_path / "sibling/c")})
    )
    assert len(shown) == 2
    assert shown[0]._scope == f"Read file in {app._short_cwd(outside.resolve())} and below"
    token = Grant("read_file", directory=str(outside.resolve())).token()
    assert tomllib.loads(config.read_text()) == {"listen_port": 7000, "allowed_tools": [token]}

    # A new chat honours the saved scope, and only for read_file.
    fresh = GoChat("http://localhost:8080", "test-model", tmp_path / "sessions", config)
    shown = answering(fresh, monkeypatch, "deny-once")
    assert await fresh._tool_allowed("read_file", json.dumps({"path": str(outside / "a.txt")}))
    assert not await fresh._tool_allowed("list_files", json.dumps({"path": str(outside)}))
    assert len(shown) == 1


async def test_write_asks_every_call_and_ignores_bare_grants(tmp_path, monkeypatch):
    name = "write_file"
    app, _, config = policy_app(tmp_path, monkeypatch)
    config.write_text(f'allowed_tools = ["{name}", "fetch_url"]\n')
    shown = answering(app, monkeypatch, "allow-always", "allow-session", "allow-once")
    arguments = json.dumps({"command": "ls", "path": "x.txt", "content": ""})

    for _ in range(3):
        assert await app._tool_allowed(name, arguments)

    assert len(shown) == 3
    assert all(modal._per_call for modal in shown)
    assert tomllib.loads(config.read_text()) == {"allowed_tools": [name, "fetch_url"]}
    assert app._session_allowed_tools == set()


async def test_fetch_grants_are_per_origin_and_wider_grants_are_ignored(tmp_path, monkeypatch):
    app, _, config = policy_app(tmp_path, monkeypatch)
    host_only = json.dumps({"host": "example.com", "tool": "fetch_url", "v": 1})
    config.write_text(f'allowed_tools = ["fetch_url", {json.dumps(host_only)}]\n')
    shown = answering(app, monkeypatch, "allow-session", "deny-once", "deny-once", "deny-once")

    def fetch(url: str):
        return app._tool_allowed("fetch_url", json.dumps({"url": url}))

    assert await fetch("https://example.com/a")
    assert await fetch("https://example.com:443/b")
    assert not await fetch("http://example.com/")
    assert not await fetch("https://example.com:8443/")
    assert not await fetch("https://other.org/")
    assert len(shown) == 4
    assert shown[0]._scope == "https://example.com:443"
    assert app._session_allowed_tools == {
        Grant("fetch_url", origin="https://example.com:443").token()
    }


@pytest.mark.parametrize("choice", ["allow-once", "allow-all"])
async def test_per_call_dialog_offers_no_scoped_grants(tmp_path, choice):
    app = chat_app(tmp_path)
    choices: list[str] = []
    async with running(app):
        prompt = InlineToolApproval("shell_execute", "{}", per_call=True)
        app._open_dialog(prompt, callback=choices.append)
        dialog = app.frame()["Dialog"]
        assert dialog is not None
        assert {row["ID"] for row in dialog["Rows"]} == {"allow-once", "deny-once", "allow-all"}
        await app.handle({"Kind": "answer", "ID": dialog["ID"], "Value": "allow-always"})
        await app.handle({"Kind": "answer", "ID": dialog["ID"], "Value": "allow-session"})
        assert choices == [] and app.dialogs
        await answer(app, dialog, choice)
        assert choices == [choice] and not app.dialogs


async def test_an_approved_outside_read_runs_within_its_scope(tmp_path, monkeypatch):
    app, _, _ = policy_app(tmp_path, monkeypatch)
    outside = outside_dir(tmp_path)
    (outside / "deep" / "inner.txt").write_text("inner")
    requests: list = []
    answering(app, monkeypatch, "allow-once")
    call = json.dumps({"path": str(outside / "deep" / "inner.txt")})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "read_file", call))

    async with running(app):
        await submit(app, "go")
    assert requests[1][-1]["content"] == "1| inner\n[total lines: 1]"


@pytest.mark.parametrize("skip_permissions", [False, True])
async def test_a_search_inside_cwd_skips_symlinks_that_lead_out(
    tmp_path, monkeypatch, skip_permissions
):
    app, work, _ = policy_app(tmp_path, monkeypatch, skip_permissions=skip_permissions)
    outside = outside_dir(tmp_path)
    (work / "leak.txt").symlink_to(outside / "secret.txt")
    requests: list = []
    answering(app, monkeypatch)  # no prompt expected
    search = json.dumps({"path": ".", "content_query": "secret"})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "search_files", search))

    async with running(app):
        await submit(app, "go")
    content = requests[1][-1]["content"]
    assert content.startswith("No matches found.")
    assert "outside the approved directories" in content


async def test_fetch_asks_again_mid_fetch_for_an_internal_address(tmp_path, monkeypatch):
    app, _, _ = policy_app(tmp_path, monkeypatch)
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, content=b"intranet page")

    monkeypatch.setattr(tools, "_resolve", lambda host, port: ["10.0.0.7"])
    monkeypatch.setattr(tools, "_fetch_transport", httpx.MockTransport(handle))
    shown = answering(app, monkeypatch, "allow-once", "allow-once")
    requests: list = []
    call = json.dumps({"url": "http://intranet.example/"})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "fetch_url", call))

    async with running(app):
        await submit(app, "go")

    assert requests[1][-1]["content"] == "intranet page"
    assert [modal._reason for modal in shown] == [
        "Fetch from http://intranet.example:80.",
        "http://intranet.example:80 is or resolves to an internal (private, loopback or"
        " link-local) address.",
    ]
    assert [request.url.host for request in sent] == ["10.0.0.7"]


# ── Responsiveness and saved output (AC4, AC5) ──────────────────────────────────


async def test_input_stays_responsive_during_a_running_shell_tool(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    requests: list = []
    threads: list[int] = []
    real_execute = tools.execute_tool

    def execute(*args, **kwargs):
        threads.append(threading.get_ident())
        return real_execute(*args, **kwargs)

    # The command runs until the test releases it, so no timing is assumed.
    release = tmp_path / "release"
    wait = f"while [ ! -e {shlex.quote(str(release))} ]; do sleep 0.02; done"
    command = json.dumps({"command": wait, "timeout": 10})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "shell_execute", command))
    monkeypatch.setattr(app, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
    monkeypatch.setattr("drove.tui.execute_tool", execute)

    async with running(app):
        app._start_turn("go")
        await until(lambda: bool(threads))
        await app.handle({"Kind": "submit", "Value": "still typing"})
        assert [p.text for p in app._queue] == ["still typing"]
        await app.handle({"Kind": "takeback"})
        frame = app.frame()

        assert {"Kind": "draft", "Value": "still typing"} in frame["Events"]
        assert not app._queue
        assert app.is_generating  # handled while the command was still running
        release.touch()
        await idle(app, timeout=15.0)

    assert threads[0] != threading.get_ident()
    assert requests[1][-1]["content"] == "STDOUT:\n\nReturn code: 0"


async def test_saved_session_never_holds_a_tool_result_over_the_cap(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    requests: list = []
    huge = "ü" * TOOL_OUTPUT_LIMIT  # twice the byte limit
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests))
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: huge)

    async with running(app):
        await submit(app, "go")

    [saved] = (tmp_path / "test-model").glob("*.json")
    saved_messages = json.loads(saved.read_text())["messages"]
    [tool_message] = [m for m in saved_messages if m["role"] == "tool"]
    assert len(tool_message["content"].encode("utf-8")) <= TOOL_OUTPUT_LIMIT
    assert TRUNCATION_NOTICE in tool_message["content"]
    assert len(requests[1][-1]["content"].encode("utf-8")) <= TOOL_OUTPUT_LIMIT


def test_resumed_sessions_cap_old_oversized_tool_results(tmp_path):
    huge = "x" * (TOOL_OUTPUT_LIMIT * 3)
    session = Session(
        model="test-model",
        session_id="old",
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "tool", "tool_call_id": "c1", "content": huge},
        ],
    )

    app = GoChat("http://localhost:8080", "test-model", tmp_path, None, resume_session=session)

    assert len(app._history[1]["content"].encode()) <= TOOL_OUTPUT_LIMIT
    assert app._history[0] == {"role": "user", "content": "hi"}


async def test_sessions_loaded_from_the_picker_cap_old_oversized_tool_results(
    tmp_path, monkeypatch
):
    app = chat_app(tmp_path)
    huge = "x" * (TOOL_OUTPUT_LIMIT * 3)
    old = Session(
        model="test-model",
        session_id="old",
        messages=[
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c0",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c0", "content": huge},
        ],
    )
    requests: list = []

    async def stream(messages):
        requests.append([dict(m) for m in messages])
        yield {"kind": "content", "chunk": "ok"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app):
        await app._load_session(old)
        assert len(app._history[2]["content"].encode()) <= TOOL_OUTPUT_LIMIT
        await submit(app, "next")

    [tool_message] = [m for m in requests[0] if m["role"] == "tool"]
    assert len(tool_message["content"].encode("utf-8")) <= TOOL_OUTPUT_LIMIT
    assert TRUNCATION_NOTICE in tool_message["content"]


@pytest.mark.parametrize("how", ["stop", "quit"])
async def test_stop_or_quit_settles_a_pending_mid_fetch_approval(tmp_path, monkeypatch, how):
    app = chat_app(tmp_path)
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, content=b"page")

    monkeypatch.setattr(tools, "_resolve", lambda host, port: ["93.184.216.34"])
    monkeypatch.setattr(tools, "_fetch_transport", httpx.MockTransport(handle))
    # Skip the first prompt, so the origin is unapproved and asked about mid-fetch.
    monkeypatch.setattr(app, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
    requests: list = []
    call = json.dumps({"url": "https://example.com/"})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "fetch_url", call))

    async with running(app):
        app._start_turn("go")
        await until(lambda: bool(app.dialogs))
        dialog = app.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "approval"
        if how == "stop":
            app.action_stop_generation()
        else:
            await app.action_quit()
        await idle(app)
        assert not app.dialogs

    assert sent == []
    if how == "stop":
        [tool_message] = [m for m in app._history if m["role"] == "tool"]
        assert "not approved" in tool_message["content"]


async def test_shell_session_grant_reuses_exact_command_and_shows_scope(tmp_path, monkeypatch):
    app, work, config = policy_app(tmp_path, monkeypatch)
    config.write_text('allowed_tools = ["shell_execute"]\n')
    shown = answering(app, monkeypatch, "allow-session", "deny-once", "deny-once", "deny-once")
    assert await app._tool_allowed("shell_execute", '{"command":"git status"}')
    for command in ["git status", " \tgit status\n"]:
        assert await app._tool_allowed(
            "shell_execute", json.dumps({"command": command, "background": True})
        )
    assert len(shown) == 1
    assert shown[0]._scope == f"this exact command in {app._short_cwd(work.resolve())}"
    assert not shown[0]._per_call
    for command in ["git status; rm -rf ~", "git status $(id)", "git status && x"]:
        assert not await app._tool_allowed("shell_execute", json.dumps({"command": command}))
    assert len(shown) == 4
    token = Grant("shell_execute", directory=str(work.resolve()), command="git status").token()
    assert app._session_allowed_tools == {token}
    assert tomllib.loads(config.read_text()) == {"allowed_tools": ["shell_execute"]}


async def test_shell_always_saves_and_fresh_chat_reuses_only_in_same_cwd(tmp_path, monkeypatch):
    app, work, config = policy_app(tmp_path, monkeypatch)
    shown = answering(app, monkeypatch, "allow-always")
    assert await app._tool_allowed("shell_execute", '{"command":"make test"}')
    token = Grant("shell_execute", directory=str(work.resolve()), command="make test").token()
    assert tomllib.loads(config.read_text()) == {"listen_port": 7000, "allowed_tools": [token]}
    fresh = GoChat("http://localhost:8080", "test-model", tmp_path / "sessions", config)
    fresh_shown = answering(fresh, monkeypatch, "deny-once")
    assert await fresh._tool_allowed("shell_execute", '{"command":"make test"}')
    assert fresh_shown == []
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    monkeypatch.chdir(sibling)
    other = GoChat("http://localhost:8080", "test-model", tmp_path / "sessions", config)
    other_shown = answering(other, monkeypatch, "deny-once")
    assert not await other._tool_allowed("shell_execute", '{"command":"make test"}')
    assert len(shown) == len(other_shown) == 1


async def test_shell_approval_shows_the_literal_command(tmp_path):
    app = chat_app(tmp_path)
    arguments = json.dumps({"command": "echo [red]\u202e\necho x"})
    choices: list[str] = []
    async with running(app):
        app._open_dialog(
            InlineToolApproval("shell_execute", arguments, scope="this exact command in ~/x"),
            callback=choices.append,
        )
        dialog = app.frame()["Dialog"]
        assert dialog is not None
        assert "Session and always cover this exact command in ~/x." in dialog["Body"]
        assert dialog["Body"].endswith("\n\n$ echo [red]⟨U+202E⟩\n┆ echo x")
        await answer(app, dialog, "allow-session")
        assert choices == ["allow-session"] and app.frame()["Dialog"] is None


# ── --dangerously-skip-permissions (issue #155) ─────────────────────────────────
def gated_calls(work: Path) -> list[tuple[str, str]]:
    """One call to each tool that asks every time: write, shell and fetch."""
    return [
        ("write_file", json.dumps({"path": str(work / "out.txt"), "content": "written"})),
        ("shell_execute", json.dumps({"command": "echo ran-shell"})),
        ("fetch_url", json.dumps({"url": "http://site.example/"})),
    ]


def calls_then_reply(requests: list, calls: list[tuple[str, str]]):
    """Ask for each of *calls* in its own turn step, then reply."""

    async def stream(messages):
        requests.append([dict(m) for m in messages])
        if len(requests) <= len(calls):
            name, arguments = calls[len(requests) - 1]
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": f"c{len(requests)}",
                "name": name,
                "arguments": arguments,
            }
        else:
            yield {"kind": "content", "chunk": "Done"}

    return stream


def fake_fetch(monkeypatch) -> None:
    """Serve fetch_url from an internal address, which also asks mid-fetch without the flag."""
    monkeypatch.setattr(tools, "_resolve", lambda host, port: ["10.0.0.7"])
    monkeypatch.setattr(
        tools,
        "_fetch_transport",
        httpx.MockTransport(lambda request: httpx.Response(200, content=b"fetched page")),
    )


def recording_screens(app: GoChat, monkeypatch, *answers: str) -> list:
    """Record every approval or screen awaited; answer prompts with *answers*."""
    from drove.model_picker import ModelPicker

    shown: list = []
    replies = iter(answers)

    async def push_screen_wait(screen):
        shown.append(screen)
        if isinstance(screen, ModelPicker):
            return "other-model"
        return next(replies)

    async def ask_approval(approval: InlineToolApproval):
        shown.append(approval)
        return next(replies)

    monkeypatch.setattr(app, "push_screen_wait", push_screen_wait)
    monkeypatch.setattr(app, "_ask_approval", ask_approval)
    return shown


async def test_allow_all_from_confirmation_runs_other_tools_until_new_chat(tmp_path, monkeypatch):
    app, work, config = policy_app(tmp_path, monkeypatch)
    fake_fetch(monkeypatch)
    gated = gated_calls(work)
    calls = [("shell_execute", '{"command":"echo first-shell"}'), *gated]
    requests: list = []
    monkeypatch.setattr(app, "_stream_chat", calls_then_reply(requests, calls))
    before = config.read_bytes()

    async with running(app):
        app._start_turn("go")
        await until(lambda: bool(app.dialogs))
        dialog = app.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "approval" and dialog["Inline"] is True
        frame = await answer(app, dialog, "allow-all")

        results = [m["content"] for m in requests[-1] if m["role"] == "tool"]
        assert "first-shell" in results[0]
        assert (work / "out.txt").read_text() == "written"
        assert "ran-shell" in results[2]
        assert results[3] == "fetched page"
        assert "Allow all tools" in frame["Status"]
        assert config.read_bytes() == before

        await submit(app, "/new")
        monkeypatch.setattr(app, "_stream_chat", calls_then_reply([], calls[:1]))
        app._start_turn("go")
        await until(lambda: bool(app.dialogs))
        dialog2 = app.frame()["Dialog"]
        assert dialog2 is not None and dialog2["Kind"] == "approval"
        await answer(app, dialog2, "deny-once")
        assert chat_tools(app)[0].state == "denied"


async def test_skip_permissions_runs_write_shell_and_fetch_without_a_dialog(tmp_path, monkeypatch):
    app, work, config = policy_app(tmp_path, monkeypatch, skip_permissions=True)
    fake_fetch(monkeypatch)
    before = config.read_bytes()
    shown = recording_screens(app, monkeypatch)
    requests: list = []
    monkeypatch.setattr(app, "_stream_chat", calls_then_reply(requests, gated_calls(work)))

    async with running(app):
        app._start_turn("go")
        await idle(app)
        assert len(requests) == 4
        assert not app.dialogs

    assert shown == []
    results = [m["content"] for m in requests[3] if m["role"] == "tool"]
    assert (work / "out.txt").read_text() == "written"
    assert "ran-shell" in results[1]
    assert results[2] == "fetched page"
    # Nothing is granted or saved: the bypass is a flag, not a set of grants.
    assert app._session_allowed_tools == set()
    assert config.read_bytes() == before


async def test_without_the_flag_each_gated_call_still_asks(tmp_path, monkeypatch):
    app, work, _ = policy_app(tmp_path, monkeypatch)
    fake_fetch(monkeypatch)
    # write, shell, fetch origin, then the internal address met mid-fetch.
    shown = recording_screens(app, monkeypatch, *["allow-once"] * 4)
    requests: list = []
    monkeypatch.setattr(app, "_stream_chat", calls_then_reply(requests, gated_calls(work)))

    async with running(app):
        await submit(app, "go")
        assert len(requests) == 4
        assert app.frame()["Pane"]["unsafe"] is False

    assert all(isinstance(prompt, InlineToolApproval) for prompt in shown)
    assert [prompt._tool_name for prompt in shown] == [
        "write_file",
        "shell_execute",
        "fetch_url",
        "fetch_url",
    ]
    assert "internal" in shown[3]._reason


async def test_skip_permissions_outlasts_new_model_switch_and_session_load(tmp_path, monkeypatch):
    from drove.chat_models import ChatModel

    app, work, config = policy_app(tmp_path, monkeypatch, skip_permissions=True)
    before = config.read_bytes()
    shown = recording_screens(app, monkeypatch)
    outside = outside_dir(tmp_path)
    arguments = [
        *gated_calls(work)[:2],
        ("read_file", json.dumps({"path": str(outside / "secret.txt")})),
    ]

    async def all_allowed() -> bool:
        return all([await app._tool_allowed(name, args) for name, args in arguments])

    async def fetch_models_async(*_):
        return [ChatModel("test-model"), ChatModel("other-model")]

    monkeypatch.setattr("drove.tui.fetch_models_async", fetch_models_async)
    async with running(app):
        assert await all_allowed()
        await app._dispatch_command("/new")
        assert await all_allowed()
        await app._dispatch_command("/model")
        assert app._model == "other-model"
        assert await all_allowed()
        await app._load_session(new_session("other-model", endpoint=app._endpoint))
        assert await all_allowed()
        assert app.frame()["Pane"]["unsafe"] is True

    assert not any(isinstance(screen, InlineToolApproval) for screen in shown)
    assert app._session_allowed_tools == set()
    assert config.read_bytes() == before


@pytest.mark.parametrize("width", [40, 60, 100])
async def test_skip_permissions_indicator_persists_in_pane_state(tmp_path, monkeypatch, width):
    app, _, _ = policy_app(tmp_path, monkeypatch, skip_permissions=True)
    async with running(app, size=(width, 24)):
        app._last_usage = {"prompt_tokens": 500, "completion_tokens": 0}
        app._context_length = 1000
        app._update_status()
        frame = app.frame()
        assert frame["Pane"]["unsafe"] is True
        assert frame["Pane"]["context_used"] == 500
        assert frame["Pane"]["context_total"] == 1000
        assert app._pane_state().workspace_summary() == "UNSAFE"
        assert "Off · UNSAFE" in app._pane_state().workspace()
        frame = await submit(app, "/new")
        assert frame["Pane"]["unsafe"] is True


@pytest.mark.parametrize("endpoint", ["http://localhost:8080", "https://api.example.com"])
async def test_skip_permissions_reads_outside_cwd_and_over_remote_endpoints(
    tmp_path, monkeypatch, endpoint
):
    """Every gated tool is covered, not a list of names: reads run with their scope."""
    app, _, _ = policy_app(tmp_path, monkeypatch, endpoint, skip_permissions=True)
    outside = outside_dir(tmp_path)
    shown = recording_screens(app, monkeypatch)
    requests: list = []
    call = json.dumps({"path": str(outside / "secret.txt")})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "read_file", call))

    async with running(app):
        await submit(app, "go")

    assert shown == []
    assert "secret" in requests[1][-1]["content"]


def call_written_in_parts(requests: list, more: asyncio.Event):
    """Name a read_file call first, then send its arguments only after *more* is set."""

    async def stream(messages):
        requests.append([dict(m) for m in messages])
        if len(requests) > 1:
            yield {"kind": "content", "chunk": "Done"}
            return
        yield {"kind": "tool_call", "index": 0, "id": "c1", "name": "read_file"}
        yield {"kind": "tool_call", "index": 0, "arguments": '{"path": '}
        await more.wait()
        yield {"kind": "tool_call", "index": 0, "arguments": '"notes.txt"}'}

    return stream


async def test_call_shows_while_the_model_writes_it_then_runs_in_place(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    more = asyncio.Event()
    requests: list = []
    ran: list[str] = []

    def execute(name, arguments, on_output=None, **kwargs):
        ran.append(arguments)
        return "the result"

    monkeypatch.setattr(app, "_stream_chat", call_written_in_parts(requests, more))
    monkeypatch.setattr(app, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app):
        app._start_turn("go")
        await until(lambda: bool(chat_tools(app)))
        [entry] = chat_tools(app)
        await until(lambda: title(app, entry).endswith("· preparing 9 chars"))
        assert entry.state == "preparing"
        assert title(app, entry) == '⋯ read_file  {"path": · preparing 9 chars'
        assert activity(app) == "Preparing read_file…"
        assert ran == []
        # The body follows what the model has written so far.
        assert body(app, entry) == 'Arguments: {"path": '

        more.set()
        await idle(app)
        assert chat_tools(app) == [entry]
        assert entry.state == "done"
        assert "✓ read_file  notes.txt" in title(app, entry) and entry.result == "the result"
        assert 'Arguments: {"path": "notes.txt"}\n\nResult:\nthe result' in body(app, entry)
        assert ran == ['{"path": "notes.txt"}']
        assert activity(app) == ""


async def test_stop_while_the_model_writes_a_call_marks_it_not_run(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    more = asyncio.Event()
    requests: list = []
    ran: list[str] = []
    monkeypatch.setattr(app, "_stream_chat", call_written_in_parts(requests, more))
    monkeypatch.setattr(app, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
    monkeypatch.setattr("drove.tui.execute_tool", lambda name, arguments, **kw: ran.append(name))
    async with running(app):
        app._start_turn("go")
        await until(lambda: bool(chat_tools(app)) and chat_tools(app)[0].arguments == '{"path": ')
        [entry] = chat_tools(app)
        await app.handle({"Kind": "stop"})
        await idle(app)
        assert entry.state == "stopped"
        assert title(app, entry) == '⊘ read_file not run  {"path":'
        assert ran == []
        assert len(requests) == 1
        assert activity(app) == ""


async def test_calls_run_and_show_in_the_order_the_model_wrote_them(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    more = asyncio.Event()
    requests: list = []
    ran: list[str] = []

    async def stream(messages):
        requests.append(messages)
        if len(requests) > 1:
            yield {"kind": "content", "chunk": "Done"}
            return
        # IDs sort the other way, and the second call is named first.
        yield {"kind": "tool_call", "index": 1, "id": "a", "name": "list_files"}
        yield {"kind": "tool_call", "index": 0, "id": "b", "name": "read_file"}
        await more.wait()
        for index in (0, 1):
            yield {"kind": "tool_call", "index": index, "arguments": "{}"}

    def execute(name, arguments, on_output=None, **kwargs):
        ran.append(name)
        return name

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr(app, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app):
        app._start_turn("go")
        await until(lambda: len(chat_tools(app)) == 2)
        assert [e.tool_name for e in chat_tools(app)] == ["list_files", "read_file"]
        more.set()
        await idle(app)
        entries = chat_tools(app)
        assert ran == ["read_file", "list_files"]
        assert [e.tool_name for e in entries] == ran
        assert [e.state for e in entries] == ["done", "done"]
        assert [m["tool_call_id"] for m in app._history if m["role"] == "tool"] == ["b", "a"]


async def test_stream_failure_while_the_model_writes_a_call_marks_it_not_run(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    ran: list[str] = []

    async def stream(messages):
        yield {"kind": "tool_call", "index": 0, "id": "c1", "name": "read_file"}
        yield {"kind": "tool_call", "index": 0, "arguments": '{"path": '}
        raise httpx.ReadError("connection lost")

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda name, arguments, **kw: ran.append(name))
    async with running(app):
        await submit(app, "go")
        [entry] = chat_tools(app)
        assert entry.state == "stopped"
        assert title(app, entry) == '⊘ read_file not run  {"path":'
        assert ran == []
        assert activity(app) == ""
        assert messages(app, "error")


async def test_write_file_inline_approval_and_entry_show_unified_diff(tmp_path, monkeypatch):
    app, work, _ = policy_app(tmp_path, monkeypatch)
    target = work / "hello.py"
    target.write_text("def greet():\n    return 'old'\n")
    call = json.dumps({"path": "hello.py", "content": "def greet():\n    return 'new'\n"})
    requests: list = []

    async def stream(messages):
        requests.append([dict(m) for m in messages])
        if len(requests) == 1:
            yield {"kind": "content", "chunk": "Updating hello.py now."}
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "w1",
                "name": "write_file",
                "arguments": call,
            }
        else:
            yield {"kind": "content", "chunk": "Updated."}

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app, size=(90, 28)):
        app._start_turn("update greet")
        await until(lambda: bool(app.dialogs))
        dialog = app.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "approval" and dialog["Inline"] is True
        assert "--- a/hello.py" in dialog["Body"] and "+++ b/hello.py" in dialog["Body"]
        assert "-    return 'old'" in dialog["Body"] and "+    return 'new'" in dialog["Body"]
        assert "+1 -1" in dialog["Title"]

        await answer(app, dialog, "allow-once")
        assert not app.dialogs
        [entry] = chat_tools(app)
        assert entry.state == "done"
        assert "✓ write_file  hello.py" in title(app, entry)
        assert "+1 -1" in title(app, entry)
        assert "Diff (+1 -1):" in body(app, entry) and "+    return 'new'" in body(app, entry)


async def test_failed_command_replays_wall_time_and_frozen_duration(tmp_path, monkeypatch):
    from drove.compaction import outgoing_message

    app = chat_app(tmp_path)
    now = 100.0
    monkeypatch.setattr("drove.tui.widgets._monotonic", lambda: now)

    async def allow(*args):
        nonlocal now
        now += 45
        return True

    def execute(*args, **kwargs):
        nonlocal now
        now += 6.25
        return ToolFailure("STDOUT:\nassertion failed\nReturn code: 1")

    monkeypatch.setattr(app, "_tool_allowed", allow)
    monkeypatch.setattr(
        app, "_stream_chat", tool_then_reply([], "shell_execute", '{"command":"pytest -q"}')
    )
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app, size=(105, 32)):
        await submit(app, "test")
        now += 60
        [entry] = chat_tools(app)
        assert entry.elapsed() == 6 and entry.duration_ms == 6250
        assert title(app, entry).startswith(f"{entry.started_at:%H:%M:%S}")
        assert "exit 1" in title(app, entry) and title(app, entry).endswith("6.2s")
        assistant = messages(app, "assistant")[-1]
        assert assistant.summary is not None and "1 tool" in assistant.summary.text

        saved = load_session(next(tmp_path.rglob("*.json")))
        msg = next(m for m in saved.messages if "tool_calls" in m)
        assert "tool_runs" not in outgoing_message(msg)

        await app._load_session(saved)
        await app.handle({"Kind": "resize", "Value": "60x24"})
        [restored] = chat_tools(app)
        assert restored.state == "failed"
        assert "exit 1" in title(app, restored) and title(app, restored).endswith("6.2s")
        assert f"{entry.started_at:%H:%M:%S}" not in title(app, restored)
        assert f"Started {entry.started_at:%H:%M:%S}" in restored._timing()
        assert "timeout 30s" in restored._timing()
        assert f"Started {entry.started_at:%H:%M:%S}" in body(app, restored)


def test_replayed_timing_across_midnight_uses_recorded_elapsed():
    entry = ToolCallEntry("shell_execute", '{"command":"make","background":true}', "ok")
    entry.restore_run({"duration_ms": -1, "state": "done"})
    assert entry._timing() == ""
    entry.restore_run(
        {
            "start": "2026-12-17T23:59:59",
            "end": "2026-12-18T00:00:12",
            "duration_ms": 47,
            "state": "done",
        }
    )
    assert "Started 2026-12-17 23:59:59 · ended 2026-12-18 00:00:12 · 47ms" in entry._timing()
    assert "background" in entry._timing()


@pytest.mark.parametrize(
    ("name", "arguments", "result", "state", "outcome"),
    [
        (
            "read_file",
            '{"path":"f","limit":2}',
            "a\nb\n\n[more lines: continue with offset=2]",
            "done",
            "✓ read_file  f →",
        ),
        (
            "shell_execute",
            '{"command":"sleep 60"}',
            "Error: the user stopped the command.\nOutput so far:\nReturn code: 0\n",
            "interrupted",
            "stopped",
        ),
    ],
)
def test_timed_row_uses_the_execution_outcome(tmp_path, name, arguments, result, state, outcome):
    from drove.tui.previews import read_outcome

    app = chat_app(tmp_path)
    entry = ToolCallEntry(name, arguments)
    entry.start()
    entry.finish(result, state)
    assert outcome in title(app, entry)
    if name == "read_file":
        assert read_outcome(result) == "2 lines"


async def test_tui_syntax_gate_retries_only_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = chat_app(tmp_path)
    app._accept_edits = True
    requests: list = []
    args = json.dumps({"path": "broken.py", "content": "def broken("})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "write_file", args))
    async with running(app):
        await submit(app, "write")
        assert len(requests) == 3
        assert "[Automated syntax check]" in requests[-1][-1]["content"]
        assert "broken.py" in requests[-1][-1]["content"]


@pytest.mark.parametrize(
    ("command", "timeout", "state", "outcome"),
    [
        # The row shows "1s" for 0.9s, longer than the half second between redraws.
        ("sleep 1.9", 30, "done", "✓ shell_execute  $ sleep 1.9 [bg] → exit 0 · "),
        (
            "sleep 1.9; exit 3",
            30,
            "failed",
            "✗ shell_execute failed  $ sleep 1.9; exit 3 [bg] → exit 3 · ",
        ),
        ("sleep 30", 1, "failed", "✗ shell_execute failed  $ sleep 30 [bg] → timed out · "),
    ],
)
async def test_background_launch_row_times_the_command_after_the_reply(
    tmp_path, monkeypatch, command, timeout, state, outcome
):
    app = chat_app(tmp_path)
    arguments = json.dumps({"command": command, "background": True, "timeout": timeout})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply([], "shell_execute", arguments))
    monkeypatch.setattr(app, "_skip_permissions", True)
    async with running(app, size=(105, 32), with_tick=True):
        await submit(app, "go")
        [entry] = chat_tools(app)
        assert "→ running " in title(app, entry)
        assert "ended" not in body(app, entry)
        # Only the tick can wake the client now that the reply is over.
        titles = []
        while app._tool_data(entry)["State"] == "running":
            app.changed.clear()
            await asyncio.wait_for(app.changed.wait(), 5)
            titles.append(title(app, entry))
        assert any("→ running 1s" in t for t in titles) or timeout == 1
        row = app._tool_data(entry)
        assert row["State"] == state and outcome in row["Title"]
        assert entry.background.seconds >= (1 if timeout == 1 else 1.9)
        assert " · ended " in row["Body"]
        assert app._tool_data(entry) is row  # an ended command's row is final


async def test_stopped_background_launch_row_shows_when_it_stopped(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    arguments = json.dumps({"command": "sleep 30", "background": True})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply([], "shell_execute", arguments))
    monkeypatch.setattr(app, "_skip_permissions", True)
    async with running(app, with_tick=True):
        await submit(app, "go")
        [entry] = chat_tools(app)
        stop_background_tasks()
        await until(lambda: app._tool_data(entry)["State"] == "interrupted")
        assert "⊘ shell_execute  $ sleep 30 [bg] → stopped · " in title(app, entry)


def launch_app(tmp_path, monkeypatch, command: str) -> GoChat:
    app = chat_app(tmp_path)
    arguments = json.dumps({"command": command, "background": True})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply([], "shell_execute", arguments))
    monkeypatch.setattr(app, "_skip_permissions", True)
    return app


def saved_run(path: Path) -> dict:
    return next(m for m in load_session(path).messages if "tool_runs" in m)["tool_runs"][0]


async def resumed_row(tmp_path, monkeypatch, path: Path) -> dict:
    """The launch's row in a new process, which remembers no tasks."""
    monkeypatch.setattr("drove.tools._background_tasks", {})
    fresh = chat_app(tmp_path)
    async with running(fresh, size=(105, 32)):
        await fresh._load_session(load_session(path))
        [entry] = chat_tools(fresh)
        return fresh._tool_data(entry)


@pytest.mark.parametrize(("code", "state"), [(0, "done"), (3, "failed")])
async def test_background_outcome_survives_a_restart_and_counts_as_tool_time(
    tmp_path, monkeypatch, code, state
):
    app = launch_app(tmp_path, monkeypatch, f"sleep 0.6; exit {code}")
    async with running(app, with_tick=True):
        await submit(app, "go")
        [path] = tmp_path.rglob("*.json")
        assert saved_run(path)["state"] == "running" and "duration_ms" not in saved_run(path)
        assert session_tool_stats(app._session).timed == 0  # not the launch's milliseconds
        await until(lambda: not app._launches)
        stats = session_tool_stats(app._session)
        assert (stats.calls, stats.timed, stats.failed) == (1, 1, int(code != 0))
        assert stats.total_ms >= 600
        assert app.frame()["Pane"]["tool_stats"]["total_ms"] == stats.total_ms
    assert session_tool_stats(load_session(path)) == stats
    row = await resumed_row(tmp_path, monkeypatch, path)
    assert row["State"] == state and f"→ exit {code} · " in row["Title"]
    assert " · ended " in row["Body"]


async def test_background_outcome_reaches_a_fork_and_a_conversation_left_open(
    tmp_path, monkeypatch
):
    app = launch_app(tmp_path, monkeypatch, "sleep 30")
    async with running(app, with_tick=True):
        await submit(app, "go")
        await submit(app, "/fork")
        await submit(app, "/new")
        paths = list(tmp_path.rglob("*.json"))
        assert len(paths) == 2 and {saved_run(p)["state"] for p in paths} == {"running"}
        stop_background_tasks()
        await until(lambda: not app._launches)
        for path in paths:
            assert saved_run(path)["state"] == "interrupted"
            assert saved_run(path)["background"]["status"] == "stopped"


async def test_quitting_saves_a_running_background_command_as_stopped(tmp_path, monkeypatch):
    app = launch_app(tmp_path, monkeypatch, "sleep 30")
    async with running(app):
        await submit(app, "go")
        await app.action_quit()
    [path] = tmp_path.rglob("*.json")
    row = await resumed_row(tmp_path, monkeypatch, path)
    assert row["State"] == "interrupted" and "→ stopped · " in row["Title"]


@pytest.mark.parametrize("old", [False, True])
async def test_unrecorded_background_outcome_is_not_shown_as_success(tmp_path, monkeypatch, old):
    app = launch_app(tmp_path, monkeypatch, "sleep 30")
    async with running(app):  # no tick, as if drove was killed
        await submit(app, "go")
        [path] = tmp_path.rglob("*.json")
        if old:  # v0.54.0 saved the launch itself
            data = json.loads(path.read_text())
            run = next(m for m in data["messages"] if "tool_runs" in m)["tool_runs"][0]
            del run["background"]
            run.update(end=run["start"], duration_ms=12, state="done")
            path.write_text(json.dumps(data))
    stop_background_tasks()
    row = await resumed_row(tmp_path, monkeypatch, path)
    assert row["State"] == "finished" and "✓" not in row["Title"] and "ms" not in row["Title"]
    assert row["Body"].startswith("Started ") and "ended" not in row["Body"]
