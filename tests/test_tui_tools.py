"""Live tool feedback: running entries, activity label, end states and streamed output."""

import asyncio
import json
import threading
import time
import tomllib
from pathlib import Path

import httpx
import pytest
from textual.widgets import Button, Collapsible, Label

from drove import tools
from drove.sessions import Session, new_session
from drove.tool_policy import TOOL_OUTPUT_LIMIT, TRUNCATION_NOTICE, Grant, cap_output
from drove.tools import ToolFailure
from drove.tui import (
    TOOL_DENIED,
    TOOL_OUTPUT_LINES,
    ChatApp,
    ChatInput,
    InlineToolApproval,
    ToolCallEntry,
    ToolConfirmationModal,
    ToolOutputTail,
)

LONG_ARGUMENTS = '{"path": "' + "x" * 100 + '"}'


def chat_app(tmp_path: Path) -> ChatApp:
    return ChatApp("http://localhost:8080", "test-model", tmp_path, None)


def title(entry: ToolCallEntry) -> str:
    return entry.query_one(Collapsible)._title.label.plain


def activity(app: ChatApp) -> str:
    return app.query_one("#activity-label", Label).render().plain


async def until(pilot, condition) -> None:
    async with asyncio.timeout(3):
        while not condition():
            await pilot.pause()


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
    try:
        async with app.run_test() as pilot:
            app._start_turn("go")
            await until(pilot, started.is_set)
            await pilot.pause()
            [entry] = app.query(ToolCallEntry)
            assert entry.state == "running"
            assert entry.has_class("-running")
            running_title = title(entry)
            assert running_title.startswith(f"{entry.started_at:%H:%M:%S}  ⟳ Read  ")
            assert "xxxxx" in running_title and "…" in running_title
            assert "x" * 100 not in running_title
            assert running_title.split()[-2:] == ["running", "0s"]
            assert activity(app) == "Running read_file… 0s"

            # Elapsed time ticks in both the activity label and the entry title.
            assert entry.started is not None
            entry.started -= 5
            await until(pilot, lambda: activity(app) == "Running read_file… 5s")
            assert title(entry).split()[-2:] == ["running", "5s"]

            release.set()
            await until(pilot, lambda: not app.is_generating)
            assert app.query(ToolCallEntry).nodes == [entry]
            assert entry.state == "done"
            assert "✓ Read  " in title(entry)
            assert entry.duration_ms >= 5000
            assert title(entry).endswith(f"{entry.duration_ms / 1000:.1f}s")
            assert "Result:\nthe result" in str(
                entry.query_one(Collapsible).query_one(Label).render()
            )
            assert requests[1][-1] == {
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
    async with app.run_test() as pilot:
        app._start_turn("go")
        try:
            await until(pilot, waiting.is_set)
            assert activity(app) == "Waiting for model after tool…"
            assert "no data" not in str(app.query_one("#activity-elapsed").render())
        finally:
            release.set()
            await until(pilot, lambda: not app.is_generating)


@pytest.mark.parametrize(
    ("result", "state", "mark"),
    [("fine", "done", "✓"), (ToolFailure("Error: file not found: x"), "failed", "✗")],
)
async def test_done_and_failed_are_distinct(tmp_path, monkeypatch, result, state, mark):
    app = chat_app(tmp_path)
    requests: list = []
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, arguments="{}"))
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: result)
    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: not app.is_generating)
        [entry] = app.query(ToolCallEntry)
        assert entry.state == state
        assert entry.has_class(f"-{state}")
        assert f"{mark} Read" in title(entry)
        assert ("failed" in title(entry)) == (state == "failed")
        # The model still receives the exact text, as a plain string.
        content = requests[1][-1]["content"]
        assert content == str(result) and type(content) is str


async def test_tool_that_raises_after_starting_is_failed_not_skipped(tmp_path, monkeypatch):
    app = chat_app(tmp_path)

    def crash(*args, **kwargs):
        raise TypeError("expected str, not NoneType")

    monkeypatch.setattr(app, "_stream_chat", tool_then_reply([], arguments='{"path": null}'))
    monkeypatch.setattr("drove.tui.execute_tool", crash)
    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: not app.is_generating)
        [entry] = app.query(ToolCallEntry)
        assert entry.state == "failed" and entry.has_class("-failed")
        assert "✗ Read" in title(entry) and "failed" in title(entry)
        assert entry.result.startswith("Error executing tool:")
        body = str(entry.query_one(Collapsible).query_one(Label).render())
        assert "expected str, not NoneType" in body
        # The turn still ends in the existing error bubble with a paired tool history.
        assert app.query("Message.error")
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
    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: not app.is_generating)
        [entry] = app.query(ToolCallEntry)
        assert executed == []
        assert entry.state == "denied" and entry.has_class("-denied")
        assert title(entry).startswith("⊘ shell_execute denied")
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
    async with app.run_test() as pilot:
        app._start_turn("go")
        await asyncio.wait_for(asked.wait(), 2)
        await pilot.pause()
        [entry] = app.query(ToolCallEntry)
        assert entry.state == "pending"
        assert title(entry).startswith("? shell_execute")
        assert title(entry).endswith("· pending")
        assert activity(app) == "Replying…"
        app.action_stop_generation()
        await until(pilot, lambda: not app.is_generating)
        assert entry.state == "stopped"
        assert title(entry).startswith("⊘ shell_execute not run")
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
    try:
        async with app.run_test() as pilot:
            app._start_turn("go")
            await until(pilot, streamed.is_set)
            [entry] = app.query(ToolCallEntry)
            preview = entry.query_one(".tool-output", Label)
            await until(pilot, lambda: entry.has_class("-streaming"))
            assert preview.render().plain == "partial without newline"
            assert entry.state == "running"

            # A flood keeps only a short tail on screen.
            flood.set()
            await until(pilot, lambda: "line 4999" in preview.render().plain)
            shown = preview.render().plain.split("\n")
            assert shown[0] == "… earlier output omitted"
            assert len(shown) == TOOL_OUTPUT_LINES + 1
            assert shown[-1] == "line 4999"

            release.set()
            await until(pilot, lambda: not app.is_generating)
            assert entry.state == "done"
            assert not entry.has_class("-streaming")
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
    try:
        async with app.run_test() as pilot:
            app._start_turn("go")
            await until(pilot, streamed.is_set)
            [entry] = app.query(ToolCallEntry)
            await until(pilot, lambda: entry.has_class("-streaming"))
            await pilot.press("escape")
            await pilot.pause()
            assert app.is_generating
            assert activity(app) == "Stopping…"
            release.set()
            await until(pilot, lambda: not app.is_generating)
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
    app = ChatApp("http://localhost:8080", "test-model", tmp_path, None, resume_session=session)
    async with app.run_test() as pilot:
        await until(pilot, lambda: len(app.query(ToolCallEntry)) == 2)
        replayed, denied = app.query(ToolCallEntry)
        assert replayed.state == "finished"
        assert title(replayed) == "⚙ read_file → Error: looks like a failure"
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
    import tomllib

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
    notes: list[tuple[str, str]] = []
    monkeypatch.setattr(
        app, "notify", lambda msg, severity="information", **_: notes.append((msg, severity))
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
    assert notes == [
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
    app = ChatApp(
        endpoint, "test-model", tmp_path / "sessions", config, skip_permissions=skip_permissions
    )
    return app, work, config


def answering(app: ChatApp, monkeypatch, *choices: str) -> list[InlineToolApproval]:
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


async def test_loading_another_session_revokes_its_predecessors_temporary_grants(
    tmp_path, monkeypatch
):
    app, _, _ = policy_app(tmp_path, monkeypatch)
    outside = outside_dir(tmp_path)
    arguments = json.dumps({"path": str(outside / "secret.txt")})
    shown = answering(app, monkeypatch, "allow-session", "deny-once")
    async with app.run_test():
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
    assert shown[0]._scope == f"read_file in {outside.resolve()}"
    token = Grant("read_file", directory=str(outside.resolve())).token()
    assert tomllib.loads(config.read_text()) == {"listen_port": 7000, "allowed_tools": [token]}

    # A new chat honours the saved scope, and only for read_file.
    fresh = ChatApp("http://localhost:8080", "test-model", tmp_path / "sessions", config)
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
    assert shown[0]._scope == "fetch_url from https://example.com:443"
    assert app._session_allowed_tools == {
        Grant("fetch_url", origin="https://example.com:443").token()
    }


@pytest.mark.parametrize(("key", "choice"), [("y", "allow-once"), ("g", "allow-all")])
async def test_per_call_dialog_offers_no_scoped_grants(tmp_path, key, choice):
    app = chat_app(tmp_path)
    choices: list[str] = []
    async with app.run_test() as pilot:
        modal = ToolConfirmationModal("shell_execute", "{}", per_call=True)
        app.push_screen(modal, callback=choices.append)
        await pilot.pause()
        assert {button.id for button in app.screen.query(Button)} == {
            "allow-once",
            "deny-once",
            "allow-all",
        }
        await pilot.press("a", "s")
        await pilot.pause()
        assert choices == []
        await pilot.press(key)
        await pilot.pause()
        assert choices == [choice]


async def test_scoped_dialog_lines_share_the_message_layout(tmp_path):
    """Reason and scope lines align with the intro and keep a gap before "Arguments:"."""
    app = chat_app(tmp_path)
    async with app.run_test() as pilot:
        modal = ToolConfirmationModal(
            "read_file", "{}", reason="Outside the working directory.", scope="read_file in /x"
        )
        app.push_screen(modal)
        await pilot.pause()
        intro, reason, scope = list(app.screen.query("Label.message"))[:3]
        assert (reason.id, scope.id) == ("tool-reason", "tool-scope")
        assert scope.region.x == reason.region.x == intro.region.x
        assert scope.styles.margin.bottom == 1
        assert reason.styles.border_left[0] == "solid"
        assert reason.styles.border_left[1] != intro.styles.border_left[1]


async def test_an_approved_outside_read_runs_within_its_scope(tmp_path, monkeypatch):
    app, _, _ = policy_app(tmp_path, monkeypatch)
    outside = outside_dir(tmp_path)
    (outside / "deep" / "inner.txt").write_text("inner")
    requests: list = []
    answering(app, monkeypatch, "allow-once")
    call = json.dumps({"path": str(outside / "deep" / "inner.txt")})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "read_file", call))

    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: len(requests) == 2)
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

    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: len(requests) == 2)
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

    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: len(requests) == 2)

    assert requests[1][-1]["content"] == "intranet page"
    assert [modal._reason for modal in shown] == [
        "Fetch from http://intranet.example:80.",
        "http://intranet.example:80 is or resolves to an internal (private, loopback or"
        " link-local) address.",
    ]
    assert [request.url.host for request in sent] == ["10.0.0.7"]


# ── Responsiveness and saved output (AC4, AC5) ──────────────────────────────────


async def test_input_stays_responsive_during_a_five_second_shell_tool(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    requests: list = []
    threads: list[int] = []
    real_execute = tools.execute_tool

    def execute(*args, **kwargs):
        threads.append(threading.get_ident())
        return real_execute(*args, **kwargs)

    command = json.dumps({"command": "sleep 5", "timeout": 10})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "shell_execute", command))
    monkeypatch.setattr(app, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
    monkeypatch.setattr("drove.tui.execute_tool", execute)

    async with app.run_test() as pilot:
        started = time.monotonic()
        app._start_turn("go")
        await until(pilot, lambda: bool(threads))
        chat_input = app.query_one(ChatInput)
        chat_input.focus()
        await pilot.press(*"still typing")
        await pilot.pause()
        typed_after = time.monotonic() - started

        assert chat_input.text == "still typing"
        assert typed_after < 4  # typed while the 5 s command was still running
        assert app.is_generating
        async with asyncio.timeout(15):
            while app.is_generating:
                await pilot.pause(0.1)

    assert threads[0] != threading.get_ident()
    assert requests[1][-1]["content"] == "STDOUT:\n\nReturn code: 0"


async def test_saved_session_never_holds_a_tool_result_over_the_cap(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    requests: list = []
    huge = "ü" * TOOL_OUTPUT_LIMIT  # twice the byte limit
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests))
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: huge)

    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: not app.is_generating and len(requests) == 2)

    [saved] = (tmp_path / "test-model").glob("*.json")
    messages = json.loads(saved.read_text())["messages"]
    [tool_message] = [m for m in messages if m["role"] == "tool"]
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

    app = ChatApp("http://localhost:8080", "test-model", tmp_path, None, resume_session=session)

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
    async with app.run_test() as pilot:
        await app._load_session(old)
        assert len(app._history[2]["content"].encode()) <= TOOL_OUTPUT_LIMIT
        app._start_turn("next")
        await until(pilot, lambda: bool(requests) and not app.is_generating)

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

    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: bool(app.query(InlineToolApproval)))
        if how == "stop":
            app.action_stop_generation()
        else:
            await app.action_quit()
        async with asyncio.timeout(5):
            while app.is_generating:
                await pilot.pause(0.05)
        assert not app.query(InlineToolApproval)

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
    assert (
        shown[0]._scope
        == f'shell_execute exactly "git status" in {json.dumps(str(work.resolve()))}'
    )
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
    fresh = ChatApp("http://localhost:8080", "test-model", tmp_path / "sessions", config)
    fresh_shown = answering(fresh, monkeypatch, "deny-once")
    assert await fresh._tool_allowed("shell_execute", '{"command":"make test"}')
    assert fresh_shown == []
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    monkeypatch.chdir(sibling)
    other = ChatApp("http://localhost:8080", "test-model", tmp_path / "sessions", config)
    other_shown = answering(other, monkeypatch, "deny-once")
    assert not await other._tool_allowed("shell_execute", '{"command":"make test"}')
    assert len(shown) == len(other_shown) == 1


async def test_shell_scope_renders_literal_json_command(tmp_path):
    app = chat_app(tmp_path)
    grant = Grant("shell_execute", directory=str(tmp_path), command="echo [red]\u202e\necho x")
    async with app.run_test() as pilot:
        app.push_screen(ToolConfirmationModal("shell_execute", "{}", scope=grant.describe()))
        await pilot.pause()
        label = app.screen.query_one("#tool-scope", Label)
        assert str(label.content) == f"Session and Always allow {grant.describe()}."
        await pilot.press("s")
        assert not isinstance(app.screen, ToolConfirmationModal)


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


def recording_screens(app: ChatApp, monkeypatch, *answers: str) -> list:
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

    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: bool(app.query(InlineToolApproval)))
        assert app.query_one("#messages").region.height > 0
        assert await pilot.click("#allow-all")
        await until(pilot, lambda: not app.is_generating)

        results = [m["content"] for m in requests[-1] if m["role"] == "tool"]
        assert "first-shell" in results[0]
        assert (work / "out.txt").read_text() == "written"
        assert "ran-shell" in results[2]
        assert results[3] == "fetched page"
        assert "Allow all tools" in app.query_one("#status-label", Label).render().plain
        assert config.read_bytes() == before

        await app._dispatch_command("/new")
        monkeypatch.setattr(app, "_stream_chat", calls_then_reply([], calls[:1]))
        app._start_turn("go")
        await until(pilot, lambda: bool(app.query(InlineToolApproval)))
        await pilot.press("n")
        await until(pilot, lambda: not app.is_generating)
        assert app.query_one(ToolCallEntry).state == "denied"


async def test_skip_permissions_runs_write_shell_and_fetch_without_a_dialog(tmp_path, monkeypatch):
    app, work, config = policy_app(tmp_path, monkeypatch, skip_permissions=True)
    fake_fetch(monkeypatch)
    before = config.read_bytes()
    shown = recording_screens(app, monkeypatch)
    requests: list = []
    monkeypatch.setattr(app, "_stream_chat", calls_then_reply(requests, gated_calls(work)))

    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: len(requests) == 5)
        assert requests[-1][-1]["automated_check"]
        assert not any(isinstance(s, ToolConfirmationModal) for s in app.screen_stack)

    assert shown == []
    results = [m["content"] for m in requests[3] if m["role"] == "tool"]
    assert (work / "out.txt").read_text() == "written"
    assert "ran-shell" in results[1]
    assert results[2] == "fetched page"
    # Nothing is granted or saved: the bypass is a flag, not a set of grants.
    assert app._session_allowed_tools == set()
    assert config.read_bytes() == before


async def test_without_the_flag_each_gated_call_still_asks(tmp_path, monkeypatch):
    app, work, config = policy_app(tmp_path, monkeypatch)
    fake_fetch(monkeypatch)
    # write, shell, fetch origin, then the internal address met mid-fetch.
    shown = recording_screens(app, monkeypatch, *["allow-once"] * 4)
    requests: list = []
    monkeypatch.setattr(app, "_stream_chat", calls_then_reply(requests, gated_calls(work)))

    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: len(requests) == 5)
        assert requests[-1][-1]["automated_check"]
        assert not app.query("#permissions-off")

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
    async with app.run_test() as pilot:
        assert await all_allowed()
        await app._dispatch_command("/new")
        assert await all_allowed()
        await app._dispatch_command("/model")
        await pilot.pause()
        assert app._model == "other-model"
        assert await all_allowed()
        await app._load_session(new_session("other-model", endpoint=app._endpoint))
        assert await all_allowed()
        assert app.query_one("#permissions-off", Label).display

    assert not any(
        isinstance(screen, (ToolConfirmationModal, InlineToolApproval)) for screen in shown
    )
    assert app._session_allowed_tools == set()
    assert config.read_bytes() == before


@pytest.mark.parametrize("width", [40, 49, 50, 58, 59, 60, 69, 70, 100])
async def test_skip_permissions_indicator_stays_in_the_header(tmp_path, monkeypatch, width):
    from drove.tui import (
        PERMISSIONS_OFF_CONTROLS_MIN_WIDTH,
        PERMISSIONS_OFF_FULL_MIN_WIDTH,
        PERMISSIONS_OFF_LABEL,
        PERMISSIONS_OFF_SHORT_LABEL,
    )

    app, _, _ = policy_app(tmp_path, monkeypatch, skip_permissions=True)
    async with app.run_test(size=(width, 24)) as pilot:
        # Check the worst case: context use is known and the meter is visible.
        app._last_usage = {"prompt_tokens": 500, "completion_tokens": 0}
        app._context_length = 1000
        app._update_status()
        await pilot.pause()
        assert app.query_one("#ctx-meter", Label).render().plain == "ctx 50% / 85%"
        badge = app.query_one("#chat-header #permissions-off", Label)
        assert badge.render().plain == (
            PERMISSIONS_OFF_SHORT_LABEL
            if width < PERMISSIONS_OFF_FULL_MIN_WIDTH
            else PERMISSIONS_OFF_LABEL
        )
        for selector in ("#brand", "#permissions-off", "#ctx-meter", "#new-chat", "#chat-details"):
            widget = app.query_one(selector)
            assert widget.region.width > 0, selector
            assert app.query_one("#chat-header").content_region.contains_region(widget.region), (
                selector
            )
        for selector in ("#change-model", "#open-sessions"):
            widget = app.query_one(selector)
            assert widget.display is (width >= PERMISSIONS_OFF_CONTROLS_MIN_WIDTH)
            if widget.display:
                assert app.query_one("#chat-header").content_region.contains_region(widget.region)
        assert "--dangerously-skip-permissions" in str(badge.tooltip)
        await app._dispatch_command("/new")
        await pilot.pause()
        assert app.query_one("#permissions-off", Label).region.width > 0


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

    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: len(requests) == 2)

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
    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: bool(app.query(ToolCallEntry)))
        [entry] = app.query(ToolCallEntry)
        await until(pilot, lambda: title(entry).endswith("· preparing 9 chars"))
        assert entry.state == "preparing"
        assert entry.has_class("-preparing")
        assert title(entry) == '⋯ read_file  {"path": · preparing 9 chars'
        assert activity(app) == "Preparing read_file…"
        assert ran == []

        # Expanded, the arguments follow what the model has written so far.
        body = entry.query_one(Collapsible).query_one(Label)
        entry.query_one(Collapsible).collapsed = False
        await until(pilot, lambda: body.render().plain == 'Arguments: {"path": ')

        more.set()
        await until(pilot, lambda: not app.is_generating)
        assert app.query(ToolCallEntry).nodes == [entry]
        assert entry.state == "done"
        assert "✓ Read  notes.txt" in title(entry) and entry.result == "the result"
        assert body.render().plain == 'Arguments: {"path": "notes.txt"}\n\nResult:\nthe result'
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
    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: bool(app.query(ToolCallEntry)))
        [entry] = app.query(ToolCallEntry)
        await pilot.press("escape")
        await until(pilot, lambda: not app.is_generating)
        assert entry.state == "stopped"
        assert title(entry) == '⊘ read_file not run  {"path":'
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
    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: len(app.query(ToolCallEntry)) == 2)
        assert [e.tool_name for e in app.query(ToolCallEntry)] == ["list_files", "read_file"]
        more.set()
        await until(pilot, lambda: not app.is_generating)
        entries = app.query(ToolCallEntry).nodes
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
    async with app.run_test() as pilot:
        app._start_turn("go")
        await until(pilot, lambda: not app.is_generating)
        [entry] = app.query(ToolCallEntry)
        assert entry.state == "stopped"
        assert title(entry) == '⊘ read_file not run  {"path":'
        assert ran == []
        assert activity(app) == ""
        assert app.query(".message.error")


async def test_write_file_inline_approval_and_entry_show_unified_diff_with_visible_transcript(
    tmp_path, monkeypatch
):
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
    async with app.run_test(size=(90, 28)) as pilot:
        app._start_turn("update greet")
        await until(pilot, lambda: bool(app.query(InlineToolApproval)))
        approval = app.query_one(InlineToolApproval)
        # Transcript remains visible on the main screen above the inline approval bar!
        transcript = app.query_one("#messages")
        assert app.screen is app.screen_stack[0]
        assert transcript.region.height > 5
        assert transcript.region.bottom <= approval.region.y
        diff_label = approval.query_one("#tool-diff", Label).render().plain
        assert "--- a/hello.py" in diff_label and "+++ b/hello.py" in diff_label
        assert "-    return 'old'" in diff_label and "+    return 'new'" in diff_label
        assert "+1 -1" in approval.query_one("#approval-header", Label).render().plain

        await pilot.press("y")
        await until(pilot, lambda: not app.is_generating)
        assert not app.query(InlineToolApproval)
        [entry] = app.query(ToolCallEntry)
        assert entry.state == "done"
        assert "Edit  hello.py" in title(entry)
        assert "+1 -1" in title(entry)
        body = entry.query_one(Collapsible).query_one(Label).render().plain
        assert "Diff (+1 -1):" in body and "+    return 'new'" in body


async def test_failed_command_replays_wall_time_and_frozen_duration(tmp_path, monkeypatch):
    from drove.compaction import outgoing_message
    from drove.sessions import load_session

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
    async with app.run_test(size=(105, 32)) as pilot:
        app._start_turn("test")
        await app.workers.wait_for_complete()
        now += 60
        await pilot.pause()
        [entry] = app.query(ToolCallEntry)
        assert entry.elapsed() == 6 and entry.duration_ms == 6250
        assert title(entry).startswith(f"{entry.started_at:%H:%M:%S}")
        assert "exit 1" in title(entry) and title(entry).endswith("6.2s")
        assert "1 tool" in app.query_one(".turn-summary", Label).render().plain
        saved = load_session(next(tmp_path.rglob("*.json")))
        msg = next(m for m in saved.messages if "tool_calls" in m)
        assert "tool_runs" not in outgoing_message(msg)
        await app._load_session(saved)
        await pilot.resize_terminal(60, 24)
        await pilot.pause()
        [restored] = app.query(ToolCallEntry)
        assert restored.state == "failed"
        assert "exit 1" in title(restored) and title(restored).endswith("6.2s")
        assert f"{entry.started_at:%H:%M:%S}" not in title(restored)
        await pilot.press("alt+left", "enter")
        assert restored.expanded
        assert f"Started {entry.started_at:%H:%M:%S}" in restored._timing()
        assert "timeout 30s" in restored._timing()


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
            "2 lines",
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
async def test_timed_row_uses_the_execution_outcome(
    tmp_path, name, arguments, result, state, outcome
):
    app = chat_app(tmp_path)
    async with app.run_test() as pilot:
        entry = ToolCallEntry(name, arguments)
        await app.query_one("#messages").mount(entry)
        entry.start()
        entry.finish(result, state)
        await pilot.pause()
        assert outcome in title(entry)


async def test_tui_syntax_gate_retries_only_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = chat_app(tmp_path)
    app._accept_edits = True
    requests: list = []
    args = json.dumps({"path": "broken.py", "content": "def broken("})
    monkeypatch.setattr(app, "_stream_chat", tool_then_reply(requests, "write_file", args))
    async with app.run_test() as pilot:
        app._start_turn("write")
        await until(pilot, lambda: not app.is_generating)
        assert len(requests) == 3
        assert "[Automated syntax check]" in requests[-1][-1]["content"]
        assert "broken.py" in requests[-1][-1]["content"]
