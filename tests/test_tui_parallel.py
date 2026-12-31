"""Read-only calls of one reply overlap in the chat client and are shown as one group."""

import asyncio
import json
import threading

from drove.compaction import outgoing_payload_messages
from drove.sessions import load_session
from drove.tools import ToolFailure
from drove.tui.go_client import GoChat
from drove.tui.widgets import ToolCallEntry, batch_state, batch_title
from tests.test_tui_tools import activity, chat_app, chat_tools, idle, running, until


def replying(*calls):
    requests = []

    async def stream(messages):
        requests.append([dict(m) for m in messages])
        if len(requests) > 1:
            yield {"kind": "content", "chunk": "Done"}
            return
        for index, (name, args) in enumerate(calls):
            yield {
                "kind": "tool_call",
                "index": index,
                "id": f"c{index}",
                "name": name,
                "arguments": json.dumps(args),
            }

    stream.requests = requests
    return stream


def tool_rows(app):
    return [e for e in app._entries() if e["Role"] in {"batch", "tool"}]


async def test_reads_overlap_under_one_group_and_keep_call_order(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    slow, both = threading.Event(), threading.Barrier(3, timeout=5)
    stream = replying(
        ("read_file", {"path": "slow"}),
        ("read_file", {"path": "fast"}),
        ("write_file", {"path": "out", "content": "x"}),
        ("list_files", {"path": "."}),
    )

    def execute(name, arguments, **kwargs):
        path = json.loads(arguments)["path"]
        if name == "read_file":
            both.wait()  # Passes only while both reads are in flight.
            if path == "slow":
                assert slow.wait(5)
        return f"result {path}"

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr(app, "_skip_permissions", True)
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app):
        try:
            app._start_turn("go")
            await until(lambda: len(app._turn.tool_tasks) == 2)
            assert activity(app).startswith("Running 2 tools in parallel…")
            await asyncio.to_thread(both.wait)
            await until(lambda: chat_tools(app)[1].state == "done")
            group, first, second, write, last = tool_rows(app)
            assert group["Role"] == "batch" and group["Active"]
            assert "⟳ 2 in parallel · 1 done, 1 running" in group["Title"]
            assert first["Group"] == second["Group"] == group["ID"]
            assert "Group" not in write and "Group" not in last
            assert first["State"] == "running" and "Duration" not in first
            assert second["Duration"]
            assert write["State"] == "pending"
            assert activity(app).startswith("Running read_file…")
        finally:
            slow.set()
        await idle(app)

        outputs = [m["content"] for m in stream.requests[1] if m["role"] == "tool"]
        assert outputs == ["result slow", "result fast", "result out", "result ."]
        saved = load_session(next(tmp_path.rglob("*.json")))
        runs = next(m for m in saved.messages if "tool_calls" in m)["tool_runs"]
        assert [run.get("batch") for run in runs] == [1, 1, None, None]
        assert runs[0]["duration_ms"] >= runs[1]["duration_ms"]

        await app._load_session(saved)
        group, first, second, write, last = tool_rows(app)
        assert "✓ 2 in parallel" in group["Title"] and not group["Active"]
        assert first["Millis"] == runs[0]["duration_ms"]
        # The client moves the time from the end of the title to a column.
        for row in (first, second):
            assert row["Duration"] and row["Title"].endswith(f" · {row['Duration']}")
        assert first["Group"] == second["Group"] == group["ID"]


async def test_each_parallel_read_uses_its_own_grant(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    grants = {}
    real = app._run_tool

    async def allowed(name, arguments):
        app._call_grant = arguments
        return True

    async def run_tool(turn, name, arguments, *, grant=None, output=None):
        grants[arguments] = grant
        await asyncio.sleep(0)
        return await real(turn, name, arguments)

    monkeypatch.setattr(
        app, "_stream_chat", replying(("read_file", {"path": "a"}), ("read_file", {"path": "b"}))
    )
    monkeypatch.setattr(app, "_tool_allowed", allowed)
    monkeypatch.setattr(app, "_run_tool", run_tool)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *a, **k: "ok")
    async with running(app):
        app._start_turn("go")
        await idle(app)
    assert len(grants) == 2 and all(args == grant for args, grant in grants.items())


async def test_read_that_needs_approval_runs_alone(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    outside = str(tmp_path.parent / "elsewhere.txt")
    asked = []

    async def confirm(name, arguments, decision, *, diff=None):
        asked.append((json.loads(arguments)["path"], len(app._turn.tool_entries)))
        return False

    monkeypatch.setattr(
        app,
        "_stream_chat",
        replying(("read_file", {"path": outside}), ("read_file", {"path": outside + "2"})),
    )
    monkeypatch.setattr(app, "_confirm", confirm)
    async with running(app):
        app._start_turn("go")
        await idle(app)
        assert asked == [(outside, 1), (outside + "2", 1)]
        assert all(row["Role"] == "tool" for row in tool_rows(app))


async def test_stop_waits_for_every_parallel_read(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    release = threading.Event()

    def execute(name, arguments, **kwargs):
        assert release.wait(5)
        return "real result"

    monkeypatch.setattr(
        app, "_stream_chat", replying(("read_file", {"path": "a"}), ("read_file", {"path": "b"}))
    )
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app):
        try:
            app._start_turn("go")
            await until(lambda: len(app._turn.tool_tasks) == 2)
            await app.handle({"Kind": "stop"})
            assert "waiting for running tools" in app.frame()["Status"]
        finally:
            release.set()
        await idle(app)
        assert not any(tool.state == "running" for tool in chat_tools(app))
        results = [m for m in app._history if m["role"] == "tool"]
        assert [m["tool_call_id"] for m in results] == ["c0", "c1"]
        assert all(m["content"] == "real result" for m in results)


def test_group_title_reports_the_worst_outcome_and_headless_runs_have_no_time():
    tools = [ToolCallEntry("read_file", "{}", "x") for _ in range(3)]
    for tool, state in zip(tools, ("done", "failed", "done"), strict=True):
        tool.restore_run({"state": state, "batch": 1})
    assert {tool.batch for tool in tools} == {1}
    assert batch_state(tools) == "finished" and batch_title(tools) == "⚙ 3 in parallel"
    for tool, state, ms in zip(tools, ("done", "failed", "done"), (40, 90, 10), strict=True):
        tool.state, tool.duration_ms = state, ms
    assert batch_title(tools) == "✗ 3 in parallel · 2 done, 1 failed · 90ms"


async def test_identical_calls_in_one_reply_do_not_overlap_past_the_loop_guard(
    tmp_path, monkeypatch
):
    app = chat_app(tmp_path)
    ran = []

    def execute(name, arguments, **kwargs):
        ran.append(json.loads(arguments)["pattern"])
        return "ok"

    same = ("search_files", {"pattern": "a"})
    stream = replying(("search_files", {"pattern": "b"}), *[same] * 6)
    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app):
        app._start_turn("go")
        await idle(app)
    assert sorted(ran) == ["a", "a", "a", "b"]
    outputs = [m["content"] for m in stream.requests[1] if m["role"] == "tool"]
    assert outputs[:4] == ["ok"] * 4
    assert all("Loop detected" in output for output in outputs[4:])


async def test_repeated_blocked_calls_pause_the_chat_queue(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    requests = []

    async def stream(messages):
        requests.append(messages)
        if len(requests) > 6:
            yield {"kind": "content", "chunk": "Did not pause"}
            return
        yield {"kind": "tool_call", "index": 0, "id": "c", "name": "list_files", "arguments": "{}"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: "a.py")
    async with running(app):
        app._start_turn("find it")
        await idle(app)
        assert len(requests) == 6
        assert app._queue_paused
        assert app._history[-1]["progress"]["blocked_calls"] == 3


async def test_cd_command_shows_its_directory_when_asking_live_and_resumed(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    target = tmp_path / "sub"
    target.mkdir()
    asked = []

    async def ask(approval):
        asked.append(approval)
        return "allow-once"

    monkeypatch.setattr(
        app, "_stream_chat", replying(("shell_execute", {"command": f"cd {target} && make"}))
    )
    monkeypatch.setattr(app, "_ask_approval", ask)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *a, **k: "ok")
    async with running(app):
        app._start_turn("go")
        await idle(app)
        assert asked[0]._destination.startswith(f"In {app._short_cwd(target.resolve())} · ")
        live = chat_tools(app)[0]._target()
        assert live.startswith("$ make (in ")
        await app._load_session(load_session(next(tmp_path.rglob("*.json"))))
        assert chat_tools(app)[0]._target() == live


def scripted(*replies):
    """Each reply is its text, or the name and arguments of one tool call."""
    requests = []

    async def stream(messages):
        reply = replies[len(requests)]
        requests.append([dict(m) for m in messages])
        if isinstance(reply, str):
            yield {"kind": "content", "chunk": reply}
            return
        name, args = reply
        call_id = f"c{len(requests)}"
        call = {"index": 0, "id": call_id, "name": name, "arguments": json.dumps(args)}
        yield {"kind": "tool_call", **call}

    stream.requests = requests
    return stream


async def test_unresolved_check_is_shown_once_after_the_reply(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    stream = scripted(
        ("write_file", {"path": "app.py", "content": "x = 1"}),
        ("shell_execute", {"command": "pytest -q"}),
        ("shell_execute", {"command": "ruff check ."}),
        "Finished",
        "Tests still fail",
    )
    results = iter(["ok", ToolFailure("failed\nReturn code: 1"), "ok\nReturn code: 0"])
    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr(app, "_skip_permissions", True)
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: next(results))
    async with running(app):
        app._start_turn("fix it")
        await idle(app)
        assert len(stream.requests) == 5
        bodies = [e.get("Body", "") for e in app._entries()]
        [notice] = [i for i, body in enumerate(bodies) if "Unresolved checks:" in body]
        assert "1 failed, 0 inconclusive" in bodies[notice]
        assert notice > next(i for i, body in enumerate(bodies) if "Tests still fail" in body)


async def test_chat_qwen_read_starts_at_the_search_hit(tmp_path, monkeypatch):
    monkeypatch.delenv("DROVE_FOCUSED_READ_MODELS", raising=False)
    monkeypatch.chdir(tmp_path)
    path = tmp_path.resolve() / "lib.py"
    path.write_text("".join(f"def function_{n}(): return {n}\n" for n in range(1, 191)))
    app = GoChat("http://localhost:8080", "qwen4-q4", tmp_path / "sessions", None)
    stream = scripted(
        ("search_files", {"content_query": "function_90"}),
        ("read_file", {"path": str(path)}),
        "Found",
    )
    monkeypatch.setattr(app, "_stream_chat", stream)
    async with running(app):
        app._start_turn("find function_90")
        await idle(app)
        sent = outgoing_payload_messages(stream.requests[-1])[-1]["content"]
        assert "90| def function_90(): return 90" in sent
        assert "190| " not in sent
