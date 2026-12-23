"""Read-only calls of one reply overlap in the chat client and are shown as one group."""

import asyncio
import json
import threading
import time

from drove.sessions import load_session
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
        assert asked[0]._destination.startswith(f"{app._short_cwd(target.resolve())} · ")
        live = chat_tools(app)[0]._target()
        assert live.startswith("$ make (in ")
        await app._load_session(load_session(next(tmp_path.rglob("*.json"))))
        assert chat_tools(app)[0]._target() == live


async def test_approved_fetch_and_background_checks_run_in_parallel(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    both = threading.Barrier(2, timeout=5)
    stream = replying(
        ("fetch_url", {"url": "https://example.com/a"}),
        ("check_background_task", {"task_id": "t1", "wait_seconds": 1}),
    )

    def execute(name, arguments, **kwargs):
        both.wait()
        return f"ok {name}"

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr(app, "_skip_permissions", True)
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app):
        app._start_turn("go")
        await idle(app)
        outputs = [m["content"] for m in stream.requests[1] if m["role"] == "tool"]
        assert outputs == ["ok fetch_url", "ok check_background_task"]
        saved = load_session(next(tmp_path.rglob("*.json")))
        runs = next(m for m in saved.messages if "tool_calls" in m)["tool_runs"]
        assert [run.get("batch") for run in runs] == [1, 1]


async def test_check_background_task_stop_does_not_parallelize(tmp_path, monkeypatch):
    app = chat_app(tmp_path)
    order: list[str] = []
    active = 0
    overlap = False
    stream = replying(
        ("check_background_task", {"task_id": "t1", "stop": True}),
        ("read_file", {"path": "a.py"}),
    )

    def execute(name, arguments, **kwargs):
        nonlocal active, overlap
        active += 1
        if active > 1:
            overlap = True
        order.append(name)
        time.sleep(0.05)
        active -= 1
        return "ok"

    monkeypatch.setattr(app, "_stream_chat", stream)
    monkeypatch.setattr(app, "_skip_permissions", True)
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    async with running(app):
        app._start_turn("go")
        await idle(app)
        saved = load_session(next(tmp_path.rglob("*.json")))
        runs = next(m for m in saved.messages if "tool_calls" in m)["tool_runs"]
        assert [run.get("batch") for run in runs] == [None, None]
    assert order == ["check_background_task", "read_file"]
    assert not overlap
