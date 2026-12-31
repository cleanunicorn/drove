"""Headless ``drove chat -p``: output streams, JSON events, permissions, sessions, exits."""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

from drove import tools
from drove.cli.main import app
from drove.headless import HEADLESS_DENIED, SCHEMA_VERSION, HeadlessRun, run_headless
from drove.sessions import latest_session, load_session, new_session
from drove.tool_policy import Grant

Script = list[dict[str, Any]]


def _text(*chunks: str, usage: dict[str, int] | None = None) -> Script:
    events: Script = [{"kind": "thinking", "chunk": "hmm"}]
    events += [{"kind": "content", "chunk": chunk} for chunk in chunks]
    if usage is not None:
        events.append({"kind": "usage", "usage": usage})
    return events


def _call(name: str, arguments: dict[str, Any], call_id: str = "call_1") -> Script:
    return [
        {"kind": "content", "chunk": "Let me check."},
        {"kind": "tool_call", "index": 0, "id": call_id, "name": name, "arguments": ""},
        {"kind": "tool_call", "index": 0, "id": "", "name": "", "arguments": json.dumps(arguments)},
    ]


class FakeStream:
    """Replaces stream_chat_events: one scripted reply per request, recording requests."""

    def __init__(self, *scripts: Script | Exception) -> None:
        self.scripts = list(scripts)
        self.requests: list[list[dict[str, Any]]] = []
        self.options: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> AsyncGenerator[dict[str, Any]]:
        self.requests.append([dict(m) for m in kwargs["messages"]])
        self.options.append(dict(kwargs.get("request_options") or {}))
        script = self.scripts.pop(0)
        return self._events(script)

    async def _events(self, script: Script | Exception) -> AsyncGenerator[dict[str, Any]]:
        if isinstance(script, Exception):
            raise script
        for event in script:
            yield event


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    sessions = tmp_path / "sessions"
    config = tmp_path / "config.toml"
    config.write_text(f'sessions_dir = "{sessions}"\n')
    return {"config": config, "sessions": sessions, "work": work}


def _invoke(env: dict[str, Path], stream: FakeStream, *args: str, stdin: str | None = None):
    with (
        patch("drove.headless.stream_chat_events", stream),
        patch("drove.tui.GoChat") as tui,
        patch("drove.tui.go_transport.binary_path") as binary,
    ):
        result = CliRunner().invoke(app, ["-c", str(env["config"]), "chat", *args], input=stdin)
    tui.assert_not_called()
    binary.assert_not_called()
    return result


def _events(stdout: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stdout.splitlines()]


def test_plain_output_prints_only_the_reply_on_stdout(env) -> None:
    stream = FakeStream(_text("Hello", " there"))
    result = _invoke(env, stream, "m", "-p", "say hi")
    assert result.exit_code == 0
    assert result.stdout == "Hello there\n"
    assert result.stderr == ""
    assert stream.requests[0][-1] == {"role": "user", "content": "say hi"}


def test_task_from_stdin_only_when_asked(env) -> None:
    stream = FakeStream(_text("ok"))
    result = _invoke(env, stream, "m", "-p", "-", stdin="diff --git a b\n")
    assert result.exit_code == 0
    assert stream.requests[0][-1]["content"] == "diff --git a b\n"


def test_stdin_untouched_without_dash(env, monkeypatch) -> None:
    stream = FakeStream(_text("ok"))
    fake_sys = Mock()
    fake_sys.stdin.read.side_effect = AssertionError("stdin must not be read")
    monkeypatch.setattr("drove.cli.main.sys", fake_sys)
    result = _invoke(env, stream, "m", "-p", "inline task")
    assert result.exit_code == 0
    fake_sys.stdin.read.assert_not_called()


def test_json_events_parse_line_by_line_and_end_with_result(env) -> None:
    stream = FakeStream(
        _call("list_files", {"path": "."}),
        _text("Done", usage={"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}),
    )
    with patch("drove.headless.execute_tool", return_value="a.txt") as tool:
        result = _invoke(env, stream, "m", "-p", "list", "--json")
    assert result.exit_code == 0
    events = _events(result.stdout)
    assert events[0]["type"] == "session"
    assert events[0]["schema"] == SCHEMA_VERSION
    assert events[0]["resumed"] is False
    types = [e["type"] for e in events]
    assert types.count("result") == 1 and types[-1] == "result"
    assert {"text", "thinking", "tool_start", "tool_end", "usage"} <= set(types)
    start = next(e for e in events if e["type"] == "tool_start")
    end = next(e for e in events if e["type"] == "tool_end")
    assert (start["name"], json.loads(start["arguments"])) == ("list_files", {"path": "."})
    assert end["status"] == "done"
    result_event = events[-1]
    assert result_event["status"] == "success"
    assert result_event["reply"] == "Done"
    assert result_event["exit_code"] == 0
    assert result_event["usage"]["total_tokens"] == 7
    assert result_event["session_id"] == events[0]["session_id"]
    tool.assert_called_once()
    assert result.stderr == ""


def test_tool_needing_approval_is_denied_and_reported(env) -> None:
    stream = FakeStream(_call("shell_execute", {"command": "rm -rf build"}), _text("Gave up"))
    with patch("drove.headless.execute_tool") as tool:
        result = _invoke(env, stream, "m", "-p", "clean")
    assert result.exit_code == 0
    tool.assert_not_called()
    assert result.stdout == "Gave up\n"
    assert "denied shell_execute $ rm -rf build" in result.stderr
    tool_message = stream.requests[1][-1]
    assert tool_message == {"role": "tool", "tool_call_id": "call_1", "content": HEADLESS_DENIED}


def test_denial_is_on_stderr_and_in_events_with_json(env) -> None:
    stream = FakeStream(_call("write_file", {"path": "x", "content": "y"}), _text("no"))
    with patch("drove.headless.execute_tool") as tool:
        result = _invoke(env, stream, "m", "-p", "write", "--json")
    tool.assert_not_called()
    assert "denied write_file" in result.stderr
    end = next(e for e in _events(result.stdout) if e["type"] == "tool_end")
    assert end["status"] == "denied"


def test_saved_grant_allows_the_exact_command(env) -> None:
    grant = Grant("shell_execute", directory=str(env["work"].resolve()), command="make test")
    env["config"].write_text(
        env["config"].read_text() + f"allowed_tools = [{json.dumps(grant.token())}]\n"
    )
    stream = FakeStream(_call("shell_execute", {"command": "make test"}), _text("Passed"))
    with patch("drove.headless.execute_tool", return_value="ok") as tool:
        result = _invoke(env, stream, "m", "-p", "test")
    assert result.exit_code == 0
    tool.assert_called_once()
    assert "denied" not in result.stderr
    names = {t["function"]["name"] for t in stream.options[0]["tools"]}
    assert {"shell_execute", "check_background_task"} <= names
    assert "running shell_execute $ make test" in result.stderr
    assert stream.requests[1][-1]["content"] == "ok"


def test_skip_permissions_runs_calls_that_would_ask(env) -> None:
    stream = FakeStream(_call("shell_execute", {"command": "rm -rf build"}), _text("Cleaned"))
    with patch("drove.headless.execute_tool", return_value="") as tool:
        result = _invoke(env, stream, "m", "-p", "clean", "--dangerously-skip-permissions")
    assert result.exit_code == 0
    tool.assert_called_once()
    assert "denied" not in result.stderr


def test_skip_permissions_passes_the_call_scope_to_the_tool(env, tmp_path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    stream = FakeStream(_call("read_file", {"path": str(outside)}), _text("Read"))
    result = _invoke(env, stream, "m", "-p", "read", "--dangerously-skip-permissions")
    assert result.exit_code == 0
    assert "secret" in stream.requests[1][-1]["content"]


def test_fetch_redirect_to_ungranted_origin_is_approved_only_with_skip(env) -> None:
    from drove.headless import _origin_approver, _Output

    err = io.StringIO()
    out = _Output(False, io.StringIO(), err)
    base = HeadlessRun(base_url="http://127.0.0.1:8080", model="m", task="t", sessions_dir=Path())
    assert _origin_approver(base, out)("https://other.test:443", False) is False
    assert "denied fetch_url redirect" in err.getvalue()
    skipping = HeadlessRun(**{**base.__dict__, "skip_permissions": True})
    assert _origin_approver(skipping, out)("https://other.test:443", True) is True
    granted = Grant("fetch_url", origin="https://other.test:443")
    with_grant = HeadlessRun(**{**base.__dict__, "grants": frozenset({granted})})
    assert _origin_approver(with_grant, out)("https://other.test:443", False) is True
    assert _origin_approver(with_grant, out)("https://other.test:443", True) is False


def test_run_is_saved_and_resume_continues_it(env) -> None:
    first = FakeStream(_call("list_files", {}), _text("One"))
    with patch("drove.headless.execute_tool", return_value="a.txt"):
        assert _invoke(env, first, "m", "-p", "first").exit_code == 0
    saved = latest_session(env["sessions"], "m", endpoint="http://127.0.0.1:8080")
    assert saved is not None
    roles = [m["role"] for m in saved.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert saved.messages[-1]["content"] == "One"
    assert saved.messages[-1]["thinking"] == "hmm"

    second = FakeStream(_text("Two"))
    result = _invoke(env, second, "m", "-r", "-p", "next", "--json")
    assert result.exit_code == 0
    assert _events(result.stdout)[0]["resumed"] is True
    sent = second.requests[0]
    assert [m["role"] for m in sent] == [*roles, "user"]
    resumed = latest_session(env["sessions"], "m", endpoint="http://127.0.0.1:8080")
    assert resumed is not None and resumed.id == saved.id
    assert resumed.messages[-1]["content"] == "Two"


def test_continue_picks_up_this_directorys_headless_run(env) -> None:
    assert _invoke(env, FakeStream(_text("One")), "m", "-p", "first").exit_code == 0
    saved = latest_session(env["sessions"], "m", endpoint="http://127.0.0.1:8080")
    assert saved is not None and saved.cwd == str(env["work"].resolve())

    second = FakeStream(_text("Two"))
    result = _invoke(env, second, "-c", "-p", "next")
    assert result.exit_code == 0, result.output
    assert [m["content"] for m in second.requests[0][1:]] == ["first", "One", "next"]
    continued = latest_session(env["sessions"], "m", endpoint="http://127.0.0.1:8080")
    assert continued is not None and continued.id == saved.id


def test_continue_without_a_session_here_cannot_start(env) -> None:
    result = _invoke(env, FakeStream(), "-c", "-p", "next")
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "No saved sessions" in result.stderr


def test_resume_without_a_session_cannot_start(env) -> None:
    result = _invoke(env, FakeStream(), "m", "-r", "-p", "next")
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "No saved sessions" in result.stderr


def test_resume_by_id_headless_loads_exact_session_without_extra_output(env) -> None:
    assert _invoke(env, FakeStream(_text("One")), "m1", "-p", "first").exit_code == 0
    first = latest_session(env["sessions"], "m1", endpoint="http://127.0.0.1:8080")
    assert first is not None
    assert _invoke(env, FakeStream(_text("Other")), "m2", "-p", "other").exit_code == 0

    second = FakeStream(_text("Two"))
    result = _invoke(env, second, "--resume", first.id, "-p", "follow up")
    assert result.exit_code == 0, result.output
    assert result.stdout == "Two\n"
    assert result.stderr == ""
    assert [m["content"] for m in second.requests[0][1:]] == ["first", "One", "follow up"]
    resumed = latest_session(env["sessions"], "m1", endpoint="http://127.0.0.1:8080")
    assert resumed is not None and resumed.id == first.id


def test_resume_by_missing_id_headless_exits_2(env) -> None:
    result = _invoke(env, FakeStream(), "--resume", "missing-id", "-p", "next")
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "No saved session" in result.stderr


def test_task_argument_matching_resume_flag_is_not_misparsed(env) -> None:
    stream = FakeStream(_text("ok"))
    result = _invoke(env, stream, "m", "-p", "-r")
    assert result.exit_code == 0, result.output
    assert result.stdout == "ok\n"
    assert stream.requests[0][-1] == {"role": "user", "content": "-r"}


def test_system_prompt_starts_the_saved_session(env) -> None:
    stream = FakeStream(_text("ok"))
    assert _invoke(env, stream, "m", "-s", "Be brief.", "-p", "hi").exit_code == 0
    system = stream.requests[0][0]
    assert system["role"] == "system"
    assert system["content"].startswith("Be brief.\n\n")
    assert "# Coding guidelines" in system["content"]
    assert system["content"].count("Before editing, identify each requested behavior") == 1


def test_no_coding_prompt_omits_behavior_instructions(env) -> None:
    stream = FakeStream(_text("ok"))
    result = _invoke(env, stream, "m", "--no-coding-prompt", "-s", "Be brief.", "-p", "hi")
    assert result.exit_code == 0
    system = stream.requests[0][0]["content"]
    assert system.startswith("Be brief.")
    assert "# Coding guidelines" not in system
    assert "Before editing, identify each requested behavior" not in system


@pytest.mark.parametrize(
    "args,stdin,message",
    [
        (["-p", "hi"], None, "needs a model"),
        (["m", "-p", "   "], None, "task is empty"),
        (["m", "-p", "-"], "\n", "task is empty"),
        (["m", "--json"], None, "--json needs -p"),
        (["m", "-r", "-s", "x", "-p", "hi"], None, "--system cannot be combined"),
    ],
)
def test_could_not_start_exits_2_without_stdout(env, args, stdin, message) -> None:
    result = _invoke(env, FakeStream(), *args, stdin=stdin)
    assert result.exit_code == 2
    assert result.stdout == ""
    assert message in result.stderr


def test_default_model_is_used_without_picker(env) -> None:
    env["config"].write_text(env["config"].read_text() + 'default_model = "preferred"\n')
    stream = FakeStream(_text("ok"))
    with patch("drove.cli.main._select_model_from_endpoint") as picker:
        result = _invoke(env, stream, "-p", "hi")
    assert result.exit_code == 0
    picker.assert_not_called()
    assert latest_session(env["sessions"], "preferred", endpoint="http://127.0.0.1:8080")


@pytest.mark.parametrize("json_output", [False, True])
def test_stream_error_exits_1_and_keeps_partial_history(env, json_output) -> None:
    stream = FakeStream(_call("list_files", {}), RuntimeError("Request failed (HTTP 500)."))
    args = ["m", "-p", "go", *(["--json"] if json_output else [])]
    with patch("drove.headless.execute_tool", return_value="a.txt"):
        result = _invoke(env, stream, *args)
    assert result.exit_code == 1
    assert "HTTP 500" in result.stderr
    if json_output:
        last = _events(result.stdout)[-1]
        assert (last["type"], last["status"], last["exit_code"]) == ("result", "error", 1)
        assert "HTTP 500" in last["error"]
    else:
        assert result.stdout == ""
    saved = latest_session(env["sessions"], "m", endpoint="http://127.0.0.1:8080")
    assert saved is not None
    assert [m["role"] for m in saved.messages] == ["system", "user", "assistant", "tool"]


def test_unreachable_server_is_actionable(env) -> None:
    import httpx

    result = _invoke(env, FakeStream(httpx.ConnectError("refused")), "m", "-p", "hi")
    assert result.exit_code == 1
    assert "Cannot reach drove server" in result.stderr


@pytest.mark.parametrize("outcome,code", [("success", 0), ("error", 1), ("interrupt", 130)])
async def test_headless_exit_stops_only_its_own_jobs(tmp_path, monkeypatch, outcome, code):
    monkeypatch.setattr(tools, "_background_tasks", {})
    session = new_session("m", cwd=tmp_path)
    run = HeadlessRun(
        "http://localhost",
        "m",
        "go",
        tmp_path / "sessions",
        cwd=tmp_path,
        resume_session=session,
        skip_permissions=True,
    )
    pid = tmp_path / "pid"

    async def stream(messages, **kwargs):
        if messages[-1]["role"] == "user":
            args = {"command": "echo $$ > pid; exec sleep 30", "background": True}
            for event in _call("shell_execute", args):
                yield event
            return
        async with asyncio.timeout(5):
            while not pid.exists() or not pid.read_text().strip():
                await asyncio.sleep(0.01)
        if outcome == "interrupt":
            raise asyncio.CancelledError
        if outcome == "error":
            raise RuntimeError("model disconnected")
        yield {"kind": "content", "chunk": "done"}

    monkeypatch.setattr("drove.headless.stream_chat_events", stream)
    stdout, stderr = io.StringIO(), io.StringIO()
    # Another client can own commands under the same saved session ID.
    other = tools.launched_task(tools._start_background("sleep 30", 30, tmp_path, session.id))
    try:
        assert await run_headless(run, stdout=stdout, stderr=stderr) == code
        assert stdout.getvalue() == ("done\n" if code == 0 else "")
        assert "stopped 1 background command" in stderr.getvalue()
        assert tools.running_background_tasks() == {other}
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)
    finally:
        tools.stop_background_tasks(wait=True)


async def test_interrupt_during_headless_cleanup_waits_for_workers(tmp_path, monkeypatch):
    loop = asyncio.get_running_loop()
    stopping = asyncio.Event()
    release = threading.Event()

    def cleanup(owner, *, wait):
        assert owner and wait
        loop.call_soon_threadsafe(stopping.set)
        assert release.wait(5)
        return 1

    monkeypatch.setattr("drove.headless.stop_background_tasks", cleanup)
    monkeypatch.setattr("drove.headless.stream_chat_events", FakeStream(_text("done")))
    run = HeadlessRun("http://localhost", "m", "go", tmp_path, cwd=tmp_path, json_output=True)
    stdout = io.StringIO()
    task = asyncio.create_task(run_headless(run, stdout=stdout, stderr=io.StringIO()))
    try:
        await asyncio.wait_for(stopping.wait(), 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    assert await task == 130
    assert _events(stdout.getvalue())[-1]["status"] == "interrupted"


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_termination_signal_reaps_background_command(tmp_path: Path, number: int) -> None:
    # Signal only the subprocess, once its command has actually started.
    script = """
import asyncio, json, os, signal, sys
from pathlib import Path
import drove.headless as headless

cwd, number = Path(sys.argv[1]), int(sys.argv[2])
signal.signal(number, signal.SIG_DFL)

async def stream(messages, **kwargs):
    if messages[-1]["role"] == "user":
        args = json.dumps({"command": "echo $$ > pid; exec sleep 30", "background": True})
        yield dict(kind="tool_call", index=0, id="c", name="shell_execute", arguments=args)
        return
    pid = cwd / "pid"
    while not pid.exists() or not pid.read_text().strip():
        await asyncio.sleep(0.01)
    os.kill(os.getpid(), number)
    await asyncio.sleep(10)

headless.stream_chat_events = stream
run = headless.HeadlessRun(
    "http://localhost", "m", "go", cwd / "sessions",
    cwd=cwd, skip_permissions=True, json_output=True
)
code = asyncio.run(headless.run_headless(run))
assert signal.getsignal(number) == signal.SIG_DFL
sys.exit(code)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(number)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 128 + number, result.stderr
    final = _events(result.stdout)[-1]
    assert (final["type"], final["status"], final["exit_code"]) == (
        "result",
        "interrupted",
        result.returncode,
    )
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)
    assert load_session(next((tmp_path / "sessions").rglob("*.json"))).messages[-1]["stopped"]


def test_interrupt_waits_for_the_running_tool_and_keeps_its_result(tmp_path: Path) -> None:
    two_calls = [
        {"kind": "tool_call", "index": 0, "id": "c1", "name": "shell_execute", "arguments": "{}"},
        {"kind": "tool_call", "index": 1, "id": "c2", "name": "shell_execute", "arguments": "{}"},
    ]
    stream = FakeStream(two_calls)
    marker = tmp_path / "marker"
    stdout, stderr = io.StringIO(), io.StringIO()
    run = HeadlessRun(
        base_url="http://127.0.0.1:8080",
        model="m",
        task="wait",
        sessions_dir=tmp_path / "sessions",
        cwd=tmp_path,
        skip_permissions=True,
        json_output=True,
    )
    calls: list[str] = []
    stops: list[Any] = []
    stop_background = Mock(return_value=0)

    async def main() -> int:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def slow_tool(name: str, arguments: str, **kwargs: Any) -> str:
            calls.append(name)
            stops.append(kwargs["context"].stop)
            loop.call_soon_threadsafe(started.set)
            time.sleep(0.3)  # a real worker thread the interrupt cannot stop
            marker.write_text("ran")
            return "finished"

        with (
            patch("drove.headless.stream_chat_events", stream),
            patch("drove.headless.execute_tool", slow_tool),
            patch("drove.headless.stop_background_tasks", stop_background),
        ):
            task = asyncio.create_task(run_headless(run, stdout=stdout, stderr=stderr))
            await started.wait()
            task.cancel()
            return await task

    assert asyncio.run(main()) == 130
    assert calls == ["shell_execute"]  # the second call never starts
    assert stops[0].is_set()  # a real shell command would have been killed
    stop_background.assert_called_once()  # and background ones too
    assert marker.read_text() == "ran"
    assert "waiting for shell_execute" in stderr.getvalue()
    events = _events(stdout.getvalue())
    ends = [e for e in events if e["type"] == "tool_end"]
    assert [(e["id"], e["status"]) for e in ends] == [("c1", "done")]
    last = events[-1]
    assert (last["type"], last["status"], last["exit_code"]) == ("result", "interrupted", 130)
    saved = load_session(next((tmp_path / "sessions").rglob("*.json")))
    assistant, first, second = saved.messages[-3:]
    assert assistant["stopped"] is True
    assert assistant["tool_runs"][0]["state"] == "done"
    assert assistant["progress"]["calls"] == 1
    assert (first["tool_call_id"], first["content"]) == ("c1", "finished")
    assert second["tool_call_id"] == "c2"
    assert "not executed" in second["content"]


def test_tool_exception_ends_its_event_and_exits_1(env) -> None:
    stream = FakeStream(_call("list_files", {}))
    with patch("drove.headless.execute_tool", side_effect=OSError("disk gone")):
        result = _invoke(env, stream, "m", "-p", "go", "--json")
    assert result.exit_code == 1
    events = _events(result.stdout)
    end = next(e for e in events if e["type"] == "tool_end")
    assert end["status"] == "failed"
    assert events[-1]["type"] == "result" and events[-1]["status"] == "error"
    saved = latest_session(env["sessions"], "m", endpoint="http://127.0.0.1:8080")
    assert saved is not None and saved.messages[-1]["role"] == "tool"


def test_keyboard_interrupt_from_the_runner_exits_130(env) -> None:
    def interrupted(coro: Any) -> int:
        coro.close()
        raise KeyboardInterrupt

    with patch("asyncio.run", Mock(side_effect=interrupted)):
        result = _invoke(env, FakeStream(), "m", "-p", "hi")
    assert result.exit_code == 130


def test_resumed_images_are_sent_as_data_urls(env) -> None:
    from drove.chat_images import ImageAttachment, user_content
    from drove.sessions import new_session, save_session

    png = b"\x89PNG\r\n\x1a\n" + b"\x03" * 16
    image = ImageAttachment("cat.png", "png", png)
    session = new_session("m", endpoint="http://127.0.0.1:8080")
    session.messages += [
        {"role": "user", "content": user_content("What is this?", [image])},
        {"role": "assistant", "content": "A cat."},
    ]
    session.assets[image.asset] = png
    save_session(env["sessions"], session)

    stream = FakeStream(_text("Grey."))
    assert _invoke(env, stream, "m", "-r", "-p", "colour?").exit_code == 0
    first = next(m["content"] for m in stream.requests[0] if m["role"] == "user")
    assert first[0] == {"type": "text", "text": "What is this?"}
    assert first[1]["type"] == "image_url"
    assert first[1]["image_url"]["url"].startswith("data:image/png;base64,")
    saved = latest_session(env["sessions"], "m", endpoint="http://127.0.0.1:8080")
    assert saved is not None and saved.messages[0]["content"][1]["type"] == "image"


def _tool(call_id: str, usage: dict[str, int]) -> Script:
    return [
        {
            "kind": "tool_call",
            "index": 0,
            "id": call_id,
            "name": "shell_execute",
            # Distinct per call so the repetition circuit breaker does not fire on a
            # fixture that exercises compaction with several successful shell steps.
            "arguments": json.dumps({"command": f"echo {call_id}"}),
        },
        {"kind": "usage", "usage": usage},
    ]


def _compacting_run(
    tmp_path: Path, stream: FakeStream, *, auto: bool = True, tool_output: str = "r" * 4000
):
    stdout, stderr = io.StringIO(), io.StringIO()
    run = HeadlessRun(
        base_url="http://127.0.0.1:8080",
        model="m",
        task="do the task",
        sessions_dir=tmp_path / "sessions",
        cwd=tmp_path,
        skip_permissions=True,
        json_output=True,
        auto_compact=auto,
        auto_compact_threshold=0.8,
    )

    async def context_length(base_url: str, api_key: str | None, model: str) -> int:
        return 1000

    def tool(name: str, arguments: str, **kwargs: Any) -> str:
        return tool_output

    with (
        patch("drove.headless.stream_chat_events", stream),
        patch("drove.headless.execute_tool", tool),
        patch("drove.headless.fetch_context_length", context_length),
    ):
        code = asyncio.run(run_headless(run, stdout=stdout, stderr=stderr))
    return code, _events(stdout.getvalue()), stderr.getvalue()


def _summary(text: str) -> Script:
    return [*_text(text), {"kind": "done"}]


def test_headless_compacts_past_the_threshold(tmp_path: Path) -> None:
    low = {"prompt_tokens": 90, "completion_tokens": 10}
    high = {"prompt_tokens": 890, "completion_tokens": 10}
    stream = FakeStream(_tool("c1", low), _tool("c2", high), _summary("gist"), _text("done"))
    code, events, _ = _compacting_run(tmp_path, stream)
    assert code == 0
    summary_request, resent = stream.requests[2], stream.requests[3]
    assert "Summarise this conversation" in summary_request[-1]["content"]
    assert [m["role"] for m in resent][-4:] == ["system", "user", "assistant", "tool"]
    assert resent[-3] == {"role": "user", "content": "do the task", "restated": True}
    assert resent[-2]["tool_calls"][0]["id"] == "c2"
    assert {"type": "compaction", "messages": 3} in events
    session = latest_session(tmp_path / "sessions", "m")
    assert session is not None and len(session.compactions) == 1
    assert session.message_count == 1


def test_headless_uses_live_window_for_compaction(tmp_path: Path) -> None:
    usage = {"prompt_tokens": 890, "completion_tokens": 10}
    live = {"kind": "context_length", "context_length": 64000}
    stream = FakeStream([live, *_tool("c1", usage)], _tool("c2", usage), _text("done"))
    code, events, _ = _compacting_run(tmp_path, stream)
    assert code == 0
    assert all(event["type"] != "compaction" for event in events)
    assert events[-1]["reply"] == "done"


def test_headless_compacts_and_resends_an_overflowing_request(tmp_path: Path) -> None:
    from drove.tui.stream import ContextOverflowError

    low = {"prompt_tokens": 90, "completion_tokens": 10}
    stream = FakeStream(
        _tool("c1", low),
        ContextOverflowError("Request failed (HTTP 400): too long."),
        _summary("gist"),
        _text("done"),
    )
    code, events, _ = _compacting_run(tmp_path, stream)
    assert code == 0
    assert [m["role"] for m in stream.requests[3]][-2:] == ["system", "user"]
    assert events[-1]["reply"] == "done"


@pytest.mark.parametrize("earlier_failure", [False, True])
@pytest.mark.parametrize("summary", [_summary(""), _text("fragment")], ids=["empty", "early-eof"])
def test_headless_overflow_drops_old_outputs_then_resumes_threshold_checks(
    tmp_path: Path, earlier_failure: bool, summary: Script
) -> None:
    from drove.compaction import TOOL_OUTPUT_DROPPED
    from drove.tui.stream import ContextOverflowError

    high = {"prompt_tokens": 890, "completion_tokens": 10}
    stream = FakeStream(
        _tool("c1", {}),
        _tool("c2", {}),
        _tool("c3", high if earlier_failure else {}),
        *([_summary("")] if earlier_failure else []),
        ContextOverflowError("too long"),
        summary,
        _tool("c4", high),
        _summary("gist"),  # The next tool batch reaches the normal threshold.
        _text("done"),
    )
    code, events, stderr = _compacting_run(tmp_path, stream)
    assert code == 0 and events[-1]["reply"] == "done"
    assert "Auto-compaction is off" not in stderr
    assert stderr.count("Threshold checks are paused") == int(earlier_failure)
    assert [e["messages"] for e in events if e["type"] == "compaction"] == [1, 7]
    resent = [m for m in stream.requests[-3] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in resent] == ["c1", "c2", "c3"]
    assert [m["content"] for m in resent] == [TOOL_OUTPUT_DROPPED, "r" * 4000, "r" * 4000]
    session = latest_session(tmp_path / "sessions", "m")
    assert session is not None
    assert [record["kind"] for record in session.compactions] == ["tools", "summary"]
    assert session.compactions[0]["messages"][0]["content"] == "r" * 4000


def test_headless_overflow_fallback_retries_only_once(tmp_path: Path) -> None:
    from drove.tui.stream import ContextOverflowError

    stream = FakeStream(
        _tool("c1", {}),
        _tool("c2", {}),
        _tool("c3", {}),
        ContextOverflowError("too long"),
        ContextOverflowError("summary too long"),
        ContextOverflowError("still too long"),
    )
    code, events, stderr = _compacting_run(tmp_path, stream)
    assert code == 1 and "still too long" in stderr
    assert len(stream.requests) == 6
    assert [e["messages"] for e in events if e["type"] == "compaction"] == [1]


def test_headless_overflow_falls_back_to_dropping_tool_outputs(tmp_path: Path) -> None:
    from drove.compaction import TOOL_OUTPUT_DROPPED
    from drove.tui.stream import ContextOverflowError

    low = {"prompt_tokens": 90, "completion_tokens": 10}
    stream = FakeStream(
        _tool("c1", low),
        _tool("c2", low),
        _tool("c3", low),
        ContextOverflowError("Request failed (HTTP 400): too long."),
        _summary(""),  # The server confirms completion but returns an empty summary.
        _text("done"),  # the retried reply succeeds after older tool outputs are dropped
    )
    code, events, stderr = _compacting_run(tmp_path, stream, tool_output="r" * 200)
    assert code == 0
    assert "Could not compact" not in stderr
    assert [e["messages"] for e in events if e["type"] == "compaction"] == [1]
    resent = [m["content"] for m in stream.requests[-1] if m["role"] == "tool"]
    assert resent == [TOOL_OUTPUT_DROPPED, "r" * 200, "r" * 200]
    assert events[-1]["reply"] == "done"


def test_headless_overflow_without_auto_compaction_fails(tmp_path: Path) -> None:
    from drove.tui.stream import ContextOverflowError

    stream = FakeStream(ContextOverflowError("Request failed (HTTP 400): too long."))
    code, events, stderr = _compacting_run(tmp_path, stream, auto=False)
    assert code == 1
    assert "too long" in stderr
    assert len(stream.requests) == 1


def test_headless_failed_summary_is_not_retried(tmp_path: Path) -> None:
    high = {"prompt_tokens": 890, "completion_tokens": 10}
    stream = FakeStream(
        _tool("c1", high),
        _tool("c2", high),
        RuntimeError("Request failed (HTTP 500)."),
        _tool("c3", high),
        _text("done"),
    )
    code, events, stderr = _compacting_run(tmp_path, stream)
    assert code == 0
    assert stderr.count("Could not compact") == 1
    assert "Threshold checks are paused" in stderr
    assert events[-1]["reply"] == "done"


def test_headless_resume_keeps_chat_metrics_current(env):
    first = FakeStream(_text("One", usage={"prompt_tokens": 13, "completion_tokens": 7}))
    assert _invoke(env, first, "m", "-p", "first").exit_code == 0
    usage = {"kind": "usage", "usage": {"completion_tokens": 3}}
    second = FakeStream([*_text("Two", usage={"prompt_tokens": 55}), usage, usage])
    assert _invoke(env, second, "m", "-r", "-p", "next").exit_code == 0
    resumed = latest_session(env["sessions"], "m")
    assert resumed.generation.display == "10 tok"
    assert resumed.generation.requests == 2
    assert resumed.context_tokens == 58


def test_headless_loads_remembered_project_context_user_skills_and_reasoning(env) -> None:
    work = env["work"]
    (work / ".git").mkdir()
    (work / "AGENTS.md").write_text("Always run make test.")
    user_skill = env["config"].parent / "skills" / "audit" / "SKILL.md"
    user_skill.parent.mkdir(parents=True)
    user_skill.write_text("---\nname: audit\ndescription: Audit code\n---\nAudit steps.")
    env["config"].write_text(
        env["config"].read_text()
        + f'\n[chat_project_context]\n"{work.resolve()}" = "always"\n'
        + '\n[tui_reasoning.m]\neffort = "medium"\n'
    )
    stream = FakeStream(_call("read_file", {"path": str(user_skill)}), _text("Done"))
    result = _invoke(env, stream, "m", "--coding-prompt", "-p", "check")
    assert result.exit_code == 0, result.stderr
    system_msg = stream.requests[0][0]
    assert system_msg["role"] == "system"
    assert "# Coding guidelines" in system_msg["content"]
    assert "Always run make test." in system_msg["content"]
    assert "audit: Audit code" in system_msg["content"]
    assert stream.options[0]["reasoning_effort"] == "medium"
    assert {t["function"]["name"] for t in stream.options[0]["tools"]} == {
        "read_file",
        "read_tool_output",
        "list_files",
        "search_files",
        "todo_write",
        "explore_codebase",
    }
    # Reading from the user's skill directory is pre-authorized without skip_permissions.
    assert "Audit steps." in stream.requests[1][-1]["content"]


def test_headless_auto_compaction_masks_older_observations_before_llm_summary(
    tmp_path: Path,
) -> None:
    # 7 tool steps before threshold is crossed: Tier-1 observation masking frees c1's
    # 2000-char (~500-token) output, bringing 750 + 500 - ~480 < 800 without any summary LLM call!
    low = {"prompt_tokens": 200, "completion_tokens": 10}
    near = {"prompt_tokens": 740, "completion_tokens": 10}
    steps = [_tool(f"c{i}", low) for i in range(1, 7)] + [_tool("c7", near), _text("finished")]
    stream = FakeStream(*steps)
    stdout, stderr = io.StringIO(), io.StringIO()
    run = HeadlessRun(
        base_url="http://127.0.0.1:8080",
        model="m",
        task="multi-step edit",
        sessions_dir=tmp_path / "sessions",
        cwd=tmp_path,
        skip_permissions=True,
        json_output=True,
        auto_compact=True,
        auto_compact_threshold=0.8,
    )

    async def context_length(base_url: str, api_key: str | None, model: str) -> int:
        return 1000

    with (
        patch("drove.headless.stream_chat_events", stream),
        patch("drove.headless.execute_tool", lambda *a, **kw: "x" * 2000),
        patch("drove.headless.fetch_context_length", context_length),
    ):
        code = asyncio.run(run_headless(run, stdout=stdout, stderr=stderr))

    assert code == 0
    # Exactly 8 model requests (7 tool steps + 1 final answer) — NO extra LLM summary request!
    assert len(stream.requests) == 8
    final_req = stream.requests[-1]
    c1_tool = next(m for m in final_req if m.get("tool_call_id") == "c1")
    c7_tool = next(m for m in final_req if m.get("tool_call_id") == "c7")
    assert c1_tool["content"].startswith("[Tool output masked from context:")
    assert c7_tool["content"] == "x" * 2000
    saved = latest_session(tmp_path / "sessions", "m")
    assert saved is not None and saved.compactions[0]["kind"] == "tools"


def test_doom_loop_breaker_intercepts_third_identical_failing_call(env) -> None:
    bad_edit = {"path": "missing.py", "old_string": "a", "new_string": "b"}
    stream = FakeStream(
        _call("edit_file", bad_edit, "c1"),
        _call("edit_file", bad_edit, "c2"),
        _call("edit_file", bad_edit, "c3"),
        _text("Stopped looping"),
    )
    result = _invoke(env, stream, "m", "-p", "fix missing", "--dangerously-skip-permissions")
    assert result.exit_code == 0
    third_tool_msg = stream.requests[3][-1]["content"]
    assert "Loop detected" in third_tool_msg


def test_empty_search_guidance_then_pause_only_after_three_blocked_replies(env):
    from drove.compaction import outgoing_payload_messages

    args = {"content_query": "wrong_name"}
    stream = FakeStream(*[_call("search_files", args, str(i)) for i in range(6)])
    with patch("drove.headless.execute_tool", return_value="No matches found.") as execute:
        result = _invoke(env, stream, "m", "--json", "-p", "Find count_items")
    assert result.exit_code == 1
    assert execute.call_count == 3
    assert len(stream.requests) == 6
    event = _events(result.stdout)[-1]
    assert event["status"] == "error" and "blocked repeat" in event["reply"]
    outputs = [outgoing_payload_messages(r)[-1]["content"] for r in stream.requests[1:]]
    assert outputs[0] == outputs[2] == "No matches found."
    assert "exact identifier" in outputs[1]
    assert all("Loop detected" in text for text in outputs[3:])
    saved = latest_session(env["sessions"], "m")
    assert saved.messages[-1]["progress"]["blocked_calls"] == 3
    assert saved.messages[-1]["progress"]["paused"]
    assert [m["content"] for m in saved.messages if m["role"] == "tool"][1] == "No matches found."
    retry = FakeStream(_call("search_files", args), _text("Finished"))
    assert _invoke(env, retry, "m", "-r", "-p", "Try again").exit_code == 0
    assert retry.requests[-1][-1]["content"] == "No matches found."


def test_blocked_calls_count_once_per_reply_and_a_mixed_reply_resets_the_pause(env):
    args = {"path": "missing.py", "old_string": "a", "new_string": "b"}

    def batch(*names):
        return [
            dict(
                kind="tool_call",
                index=i,
                id=str(i),
                name=name,
                arguments=json.dumps(args if name == "edit_file" else {}),
            )
            for i, name in enumerate(names)
        ]

    stream = FakeStream(
        *[_call("edit_file", args) for _ in range(2)],
        batch(*(["edit_file"] * 8)),
        _call("edit_file", args),
        batch("list_files", "edit_file"),
        _call("edit_file", args),
        _call("edit_file", args),
        _text("Recovered"),
    )
    result = _invoke(env, stream, "m", "--accept-edits", "-p", "fix")
    assert result.exit_code == 0 and result.stdout == "Recovered\n"
    saved = latest_session(env["sessions"], "m")
    assert saved.messages[-1]["progress"]["blocked_calls"] == 12


def test_ordinary_errors_cannot_trigger_a_repeat_pause_by_text(env):
    stream = FakeStream(*[_call("read_file", {"path": str(i)}) for i in range(5)], _text("Done"))
    failure = tools.ToolFailure("Error: Loop detected — from an ordinary tool")
    with patch("drove.headless.execute_tool", return_value=failure):
        result = _invoke(env, stream, "m", "-p", "read")
    assert result.exit_code == 0 and result.stdout == "Done\n"


def test_full_background_slots_do_not_count_as_a_failing_call(env, monkeypatch) -> None:
    monkeypatch.setattr(tools, "_MAX_BACKGROUND_RUNNING", 0)
    args = {"command": "true", "background": True}
    stream = FakeStream(
        *(_call("shell_execute", args, f"c{i}") for i in range(5)), _text("Gave up")
    )
    result = _invoke(env, stream, "m", "-p", "build", "--dangerously-skip-permissions")
    assert result.exit_code == 0
    assert "already running" in stream.requests[4][-1]["content"]
    assert "Loop detected" in stream.requests[5][-1]["content"]


def test_a_launch_runs_once_a_slot_frees_however_often_it_was_refused(env, monkeypatch) -> None:
    replies = [tools.ToolBusy("Error: busy")] * 7 + ["Started", tools.ToolBusy("Error: busy")]
    monkeypatch.setattr(tools, "_start_background", lambda *_: replies.pop(0))
    args = {"command": "true", "background": True}
    stream = FakeStream(*(_call("shell_execute", args, f"c{i}") for i in range(9)), _text("Done"))
    result = _invoke(env, stream, "m", "-p", "build", "--dangerously-skip-permissions")
    assert result.exit_code == 0
    seen = [request[-1]["content"] for request in stream.requests[1:]]
    assert all("Loop detected" in reply for reply in seen[4:7])
    assert seen[7] == "Started"
    assert seen[8] == "Error: busy"  # the count started again


def test_checking_a_running_task_between_refused_launches_is_still_a_loop(env, monkeypatch) -> None:
    busy = tools.ToolBusy("Error: busy")
    monkeypatch.setattr(tools, "_start_background", lambda *_: busy)
    status = "Task t1 status: running for 3.0s\nCommand: make\n"
    monkeypatch.setattr(tools, "_check_background_task", lambda *_: status)
    launch = {"command": "true", "background": True}
    calls = [
        call
        for i in range(5)
        for call in (
            _call("shell_execute", launch, f"a{i}"),
            _call("check_background_task", {"task_id": "t1"}, f"b{i}"),
        )
    ]
    stream = FakeStream(*calls, _text("Gave up"))
    result = _invoke(env, stream, "m", "-p", "build", "--dangerously-skip-permissions")
    assert result.exit_code == 0
    replies = [request[-1]["content"] for request in stream.requests[1:]]
    assert replies[0] == "Error: busy"
    assert "Loop detected" in replies[8]  # the fifth launch


def test_pre_stop_syntax_gate_nudges_once_when_edited_file_has_syntax_error(env) -> None:
    work = env["work"]
    target = work / "calc.py"
    target.write_text("def calc():\n    return 1\n")
    stream = FakeStream(
        _call(
            "edit_file",
            {"path": "calc.py", "old_string": "return 1", "new_string": "return ("},
            "c1",
        ),
        _text("Done!"),  # premature stop while calc.py has a syntax error
        _call(
            "edit_file",
            {"path": "calc.py", "old_string": "return (", "new_string": "return (1 + 2)"},
            "c2",
        ),
        _text("Fixed syntax and done!"),
    )
    result = _invoke(env, stream, "m", "-p", "update calc", "--dangerously-skip-permissions")
    assert result.exit_code == 0
    assert result.stdout == "Fixed syntax and done!\n"
    assert target.read_text() == "def calc():\n    return (1 + 2)\n"
    saved = latest_session(env["sessions"], "m")
    assert saved is not None and saved.message_count == 1


def test_headless_accept_edits_writes_inside_workspace_only(env, tmp_path: Path) -> None:
    work = env["work"]
    outside = tmp_path / "outside.txt"
    stream = FakeStream(
        _call("write_file", {"path": "notes.txt", "content": "alpha\n"}, "c1"),
        _call(
            "edit_file",
            {"path": "notes.txt", "old_string": "alpha", "new_string": "beta"},
            "c2",
        ),
        _call("write_file", {"path": str(outside), "content": "nope"}, "c3"),
        _call("shell_execute", {"command": "echo hi"}, "c4"),
        _text("Completed workspace edits"),
    )
    result = _invoke(env, stream, "m", "--accept-edits", "-p", "edit notes")
    assert result.exit_code == 0, result.stderr
    assert result.stdout == "Completed workspace edits\n"
    assert (work / "notes.txt").read_text() == "beta\n"
    assert not outside.exists()
    final_msgs = stream.requests[-1]
    c3_msg = next(m for m in final_msgs if m.get("tool_call_id") == "c3")
    c4_msg = next(m for m in final_msgs if m.get("tool_call_id") == "c4")
    assert c3_msg["content"] == HEADLESS_DENIED
    assert c4_msg["content"] == HEADLESS_DENIED


def test_headless_plan_mode_blocks_mutations_and_allows_reads_and_todos(env) -> None:
    work = env["work"]
    target = work / "app.py"
    target.write_text("x = 1\n")
    stream = FakeStream(
        _call("read_file", {"path": "app.py"}, "c1"),
        _call(
            "todo_write",
            {"todos": [{"content": "Draft plan", "status": "in_progress"}]},
            "c2",
        ),
        _call("edit_file", {"path": "app.py", "old_string": "1", "new_string": "2"}, "c3"),
        _call("shell_execute", {"command": "echo mutate"}, "c4"),
        _text("Here is the plan."),
    )
    result = _invoke(
        env, stream, "m", "--plan", "--dangerously-skip-permissions", "-p", "plan changes"
    )
    assert result.exit_code == 0, result.stderr
    assert target.read_text() == "x = 1\n"
    assert "Plan mode active" in stream.requests[0][0]["content"]
    names = {t["function"]["name"] for t in stream.options[0]["tools"]}
    assert not names & {"shell_execute", "edit_file", "write_file"}
    final_msgs = stream.requests[-1]
    c3_msg = next(m for m in final_msgs if m.get("tool_call_id") == "c3")
    c4_msg = next(m for m in final_msgs if m.get("tool_call_id") == "c4")
    assert "Plan mode is active" in c3_msg["content"]
    assert "Plan mode is active" in c4_msg["content"]


def test_explore_codebase_runs_isolated_read_only_subagent(env) -> None:
    work = env["work"]
    (work / "engine.py").write_text(
        "\n".join(f"line_{i} = {i}" for i in range(1, 80))
        + "\ndef compute_magic():\n    return 42\n"
    )
    stream = FakeStream(
        # 1. Parent delegates exploration
        _call("explore_codebase", {"question": "Where is compute_magic defined?"}, "p1"),
        # 2. Subagent searches and reads bulky file
        _call("search_files", {"content_query": "compute_magic"}, "s1"),
        _call("read_file", {"path": "engine.py", "start_line": 75, "end_line": 82}, "s2"),
        # 3. Subagent returns concise answer
        _text("`compute_magic` is defined in `engine.py` at line 80 and returns 42."),
        # 4. Parent finishes with clean context
        _text("Found it via subagent!"),
    )
    result = _invoke(env, stream, "m", "-p", "find compute_magic")
    assert result.exit_code == 0, result.stderr
    assert result.stdout == "Found it via subagent!\n"
    # Subagent tool list (request index 1) must only contain read-only tools.
    parent_req_after = stream.requests[-1]
    p1_tool = next(m for m in parent_req_after if m.get("tool_call_id") == "p1")
    assert "engine.py" in p1_tool["content"] and "line 80" in p1_tool["content"]
    # Bulky intermediate line_75..line_79 read output never enters parent history!
    assert not any("line_76 = 76" in str(m.get("content", "")) for m in parent_req_after)


def test_exploration_child_cannot_write_or_recurse(env):
    stream = FakeStream(
        _call("explore_codebase", {"question": "Inspect the repo"}, "p1"),
        _call("write_file", {"path": "bad", "content": "bad"}, "s1"),
        _call("explore_codebase", {"question": "Recurse"}, "s2"),
        _text("Read only"),
        _text("Done"),
    )
    result = _invoke(env, stream, "m", "--accept-edits", "-p", "inspect")
    assert result.exit_code == 0
    assert not (env["work"] / "bad").exists()
    assert "read-only" in stream.requests[2][-1]["content"]
    assert "read-only" in stream.requests[3][-1]["content"]
    assert stream.requests[4][-1]["content"] == "Read only"


def test_verification_reminder_sent_only_once(env):
    stream = FakeStream(
        _call("write_file", {"path": "a", "content": "one"}, "a"),
        _call("write_file", {"path": "b", "content": "two"}, "b"),
        _text("Done"),
        _text("No tests available."),
    )
    result = _invoke(env, stream, "m", "--dangerously-skip-permissions", "-p", "edit")
    assert result.exit_code == 0
    assert len(stream.requests) == 4
    assert stream.requests[3][-1]["automated_check"]
    assert stream.requests[3][-1]["content"].startswith("[Verification]")
    assert "[Verification]" not in str(stream.requests[2])
    assert result.stdout == "No tests available.\n"


def test_shell_edit_triggers_verification_at_stop(env, tmp_path):
    with env["config"].open("a") as f:
        f.write(f'snapshots_dir = "{tmp_path / "snapshots"}"\n')
    stream = FakeStream(
        _call("shell_execute", {"command": "echo x > created.txt"}),
        _text("Done"),
        _text("Unverified"),
    )
    result = _invoke(env, stream, "m", "--dangerously-skip-permissions", "-p", "write")
    assert result.exit_code == 0, result.stderr
    assert (env["work"] / "created.txt").exists()
    assert stream.requests[-1][-1]["content"].startswith("[Verification]")
    assert result.stdout == "Unverified\n"


def test_verification_applies_only_to_preceding_edits(env):
    (env["work"] / "test_check.py").write_text(
        "import unittest\nclass Check(unittest.TestCase):\n    def test_ok(self): pass\n"
    )
    stream = FakeStream(
        _call("write_file", {"path": "a", "content": "one"}, "a"),
        _call("shell_execute", {"command": "python -m unittest"}, "b"),
        _text("Checked"),
    )
    result = _invoke(env, stream, "m", "--dangerously-skip-permissions", "-p", "edit")
    assert result.exit_code == 0, result.stderr
    assert len(stream.requests) == 3
    assert result.stdout == "Checked\n"


def test_new_edit_after_check_reopens_verification(env, tmp_path):
    with env["config"].open("a") as f:
        f.write(f'snapshots_dir = "{tmp_path / "snapshots"}"\n')
    (env["work"] / "test_check.py").write_text(
        "import unittest\nclass Check(unittest.TestCase):\n    def test_ok(self): pass\n"
    )
    stream = FakeStream(
        _call("shell_execute", {"command": "python -m unittest"}, "a"),
        _call("shell_execute", {"command": "echo x > created.txt"}, "b"),
        _text("Done"),
        _text("Unchecked"),
    )
    result = _invoke(env, stream, "m", "--dangerously-skip-permissions", "-p", "edit")
    assert result.exit_code == 0, result.stderr
    assert stream.requests[-1][-1]["content"].startswith("[Verification]")


def test_explore_codebase_error_returns_tool_failure_without_crashing_parent(env) -> None:
    calls = 0

    async def flaky_stream(**kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "p1",
                "name": "explore_codebase",
                "arguments": json.dumps({"question": "Where is main?"}),
            }
            return
        if calls == 2:
            raise RuntimeError("backend 503")
        yield {"kind": "content", "chunk": "Recovered after explore failure."}

    result = _invoke(env, flaky_stream, "m", "-p", "find main")
    assert result.exit_code == 0, result.stderr
    assert result.stdout == "Recovered after explore failure.\n"


def test_empty_reply_after_tool_retries_once_and_recovers(env) -> None:
    stream = FakeStream(
        _call("list_files", {"path": "."}),
        [],
        _text("Recovered answer"),
    )
    with patch("drove.headless.execute_tool", return_value="a.txt"):
        result = _invoke(env, stream, "m", "-p", "list")
    assert result.exit_code == 0, result.stderr
    assert result.stdout == "Recovered answer\n"
    assert len(stream.requests) == 3
    nudge = stream.requests[2][-1]
    assert nudge["role"] == "user"
    assert nudge["content"].startswith("[Empty response]")
    assert nudge["automated_check"] is True
    assert nudge["restated"] is True
    # No empty assistant message committed between the tool result and the nudge.
    assert stream.requests[2][-2]["role"] == "tool"
    session = latest_session(env["sessions"], "m")
    assert session is not None
    assistant_msgs = [m for m in session.messages if m["role"] == "assistant"]
    assert all(m.get("content") or m.get("tool_calls") for m in assistant_msgs)
    assert session.messages[-1]["content"] == "Recovered answer"


def test_empty_reply_after_tool_stops_after_one_retry(env) -> None:
    stream = FakeStream(
        _call("list_files", {"path": "."}),
        [{"kind": "content", "chunk": "   \n"}],
        [],
    )
    with patch("drove.headless.execute_tool", return_value="a.txt"):
        result = _invoke(env, stream, "m", "-p", "list")
    assert result.exit_code == 0, result.stderr
    assert len(stream.requests) == 3
    assert stream.requests[2][-1]["content"].startswith("[Empty response]")


def test_empty_reply_not_after_tool_does_not_retry(env) -> None:
    stream = FakeStream([])
    result = _invoke(env, stream, "m", "-p", "hello")
    assert result.exit_code == 0, result.stderr
    assert len(stream.requests) == 1


def test_non_empty_reply_after_tool_does_not_trigger_empty_nudge(env) -> None:
    stream = FakeStream(
        _call("list_files", {"path": "."}),
        _text("All good"),
    )
    with patch("drove.headless.execute_tool", return_value="a.txt"):
        result = _invoke(env, stream, "m", "-p", "list")
    assert result.exit_code == 0, result.stderr
    assert len(stream.requests) == 2
    assert result.stdout == "All good\n"


def test_parallel_read_batch_executes_concurrently_and_preserves_order(tmp_path: Path) -> None:
    import threading

    def tc(index: int, cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "kind": "tool_call",
            "index": index,
            "id": cid,
            "name": name,
            "arguments": json.dumps(args),
        }

    mixed_turn = [
        tc(0, "r1", "read_file", {"path": "a.py"}),
        tc(1, "r2", "search_files", {"content_query": "x"}),
        tc(2, "w1", "write_file", {"path": "out.py", "content": "1"}),
        tc(3, "r3", "read_file", {"path": "b.py"}),
        tc(4, "r4", "list_files", {"path": "."}),
        tc(5, "s1", "shell_execute", {"command": "pytest -q"}),
    ]
    stream = FakeStream(mixed_turn, _text("All done"))
    stdout, stderr = io.StringIO(), io.StringIO()
    run = HeadlessRun(
        base_url="http://127.0.0.1:8080",
        model="m",
        task="inspect and edit",
        sessions_dir=tmp_path / "sessions",
        cwd=tmp_path,
        skip_permissions=True,
    )

    first_batch_barrier = threading.Barrier(2, timeout=5)
    second_batch_barrier = threading.Barrier(2, timeout=5)
    lock = threading.Lock()
    in_flight: set[str] = set()
    overlaps: dict[str, set[str]] = {}
    timeline: list[tuple[str, str]] = []

    def fake_execute(name: str, arguments: str, **kwargs: Any) -> str:
        args = json.loads(arguments)
        label = (
            "r1"
            if name == "read_file" and args.get("path") == "a.py"
            else "r2"
            if name == "search_files"
            else "w1"
            if name == "write_file"
            else "r3"
            if name == "read_file" and args.get("path") == "b.py"
            else "r4"
            if name == "list_files"
            else "s1"
        )
        with lock:
            in_flight.add(label)
            overlaps[label] = set(in_flight)
            timeline.append(("start", label))
        try:
            if label in {"r1", "r2"}:
                first_batch_barrier.wait()
                if label == "r1":
                    # Finish r1 after r2 to verify history still preserves call order.
                    time.sleep(0.05)
            elif label in {"r3", "r4"}:
                second_batch_barrier.wait()
                if label == "r3":
                    time.sleep(0.05)
            return f"result:{label}"
        finally:
            with lock:
                in_flight.remove(label)
                timeline.append(("end", label))

    with (
        patch("drove.headless.stream_chat_events", stream),
        patch("drove.headless.execute_tool", fake_execute),
    ):
        code = asyncio.run(run_headless(run, stdout=stdout, stderr=stderr))

    assert code == 0, stderr.getvalue()
    assert stdout.getvalue() == "All done\n"
    # Tool messages in the follow-up request must match the exact original call order.
    tool_msgs = [m for m in stream.requests[1] if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in tool_msgs] == [
        ("r1", "result:r1"),
        ("r2", "result:r2"),
        ("w1", "result:w1"),
        ("r3", "result:r3"),
        ("r4", "result:r4"),
        ("s1", "result:s1"),
    ]
    # Write and shell calls must never overlap with any other call.
    assert overlaps["w1"] == {"w1"}
    assert overlaps["s1"] == {"s1"}
    # Ordering barriers: w1 starts after r1 & r2 end, and ends before r3 & r4 start.
    end_r1 = timeline.index(("end", "r1"))
    end_r2 = timeline.index(("end", "r2"))
    start_w1 = timeline.index(("start", "w1"))
    end_w1 = timeline.index(("end", "w1"))
    start_r3 = timeline.index(("start", "r3"))
    start_r4 = timeline.index(("start", "r4"))
    end_r3 = timeline.index(("end", "r3"))
    end_r4 = timeline.index(("end", "r4"))
    start_s1 = timeline.index(("start", "s1"))
    assert max(end_r1, end_r2) < start_w1
    assert end_w1 < min(start_r3, start_r4)
    assert max(end_r3, end_r4) < start_s1


def test_interactive_read_approvals_stay_sequential(tmp_path: Path) -> None:
    from drove.agent_loop import AgentLoop, AgentRun, _SilentOutput

    work = tmp_path / "work"
    work.mkdir()
    outside_a = tmp_path / "outside_a.txt"
    outside_b = tmp_path / "outside_b.txt"
    outside_a.write_text("alpha")
    outside_b.write_text("beta")

    two_outside_reads = [
        {
            "kind": "tool_call",
            "index": 0,
            "id": "o1",
            "name": "read_file",
            "arguments": json.dumps({"path": str(outside_a)}),
        },
        {
            "kind": "tool_call",
            "index": 1,
            "id": "o2",
            "name": "read_file",
            "arguments": json.dumps({"path": str(outside_b)}),
        },
    ]
    stream = FakeStream(two_outside_reads, _text("Done"))
    active_approvals = 0
    max_concurrent_approvals = 0

    async def approve(call: dict[str, str], decision: Any) -> str:
        nonlocal active_approvals, max_concurrent_approvals
        active_approvals += 1
        max_concurrent_approvals = max(max_concurrent_approvals, active_approvals)
        await asyncio.sleep(0.02)
        active_approvals -= 1
        return "once"

    run = AgentRun(
        base_url="http://127.0.0.1:8080",
        model="m",
        task="read outside",
        sessions_dir=tmp_path / "sessions",
        cwd=work,
    )
    agent = AgentLoop(run, _SilentOutput(), approve=approve, stream=stream)
    # Inside-cwd read can parallelize; outside-cwd read needing prompt cannot.
    assert agent._can_parallelize_read(
        {"id": "i1", "name": "read_file", "arguments": json.dumps({"path": "local.txt"})}
    )
    assert not agent._can_parallelize_read(
        {"id": "o1", "name": "read_file", "arguments": json.dumps({"path": str(outside_a)})}
    )

    asyncio.run(agent.prompt("read outside"))
    assert max_concurrent_approvals == 1
    tool_msgs = [m for m in stream.requests[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["o1", "o2"]
    assert "alpha" in tool_msgs[0]["content"]
    assert "beta" in tool_msgs[1]["content"]


@pytest.mark.parametrize("json_mode", [False, True])
def test_stalled_reads_pause_with_progress(env, json_mode):
    from drove.compaction import outgoing_messages
    from scripts.replay_progress import replay

    (env["work"] / "a").write_text("x" * 300)
    stream = FakeStream(*[_call("read_file", {"path": "a"}, str(i)) for i in range(37)])
    flags = ["--json"] if json_mode else []
    result = _invoke(env, stream, "m", "--dangerously-skip-permissions", "-p", "read", *flags)
    assert result.exit_code == 1, result.stderr
    assert "Paused" in result.stderr
    saved = latest_session(env["sessions"], "m")
    if json_mode:
        event = _events(result.stdout)[-1]
        assert event["status"] == "error" and event["exit_code"] == 1
        assert event["session_id"] == saved.id
        assert "Paused" in event["reply"] == event["error"]
    assert "Unchanged" in outgoing_messages(stream.requests[2])[-1]["content"]
    assert "Recovery checkpoint" in outgoing_messages(stream.requests[13])[-1]["content"]
    assert saved.messages[-1]["progress"]["duplicate_reads"] == 36
    assert replay(saved.to_dict()) == dict(
        session=saved.id, calls=37, missing=0, duplicates=36, first_checkpoint=13
    )


def test_single_response_cannot_exhaust_recovery(env):
    from drove.compaction import outgoing_messages

    (env["work"] / "a").write_text("x" * 300)
    batch = [
        dict(kind="tool_call", index=i, id=str(i), name="read_file", arguments='{"path":"a"}')
        for i in range(37)
    ]
    stream = FakeStream(batch, _text("Recovered"))
    result = _invoke(env, stream, "m", "-p", "read")
    assert result.exit_code == 0 and result.stdout == "Recovered\n"
    assert (
        sum(
            "Recovery checkpoint" in m["content"]
            for m in outgoing_messages(stream.requests[1])
            if m["role"] == "tool"
        )
        == 1
    )


def test_passing_check_without_edits_keeps_the_answer(env):
    (env["work"] / "sub").mkdir()
    (env["work"] / "sub" / "test_ok.py").write_text("")
    command = "cd sub && python3 test_ok.py"
    stream = FakeStream(_call("shell_execute", {"command": command}), _text("All tests pass."))
    result = _invoke(env, stream, "m", "--dangerously-skip-permissions", "-p", "run the tests")
    assert result.exit_code == 0 and result.stdout == "All tests pass.\n"
    assert len(stream.requests) == 2


def test_leading_cd_is_recorded_as_workdir(env) -> None:
    (env["work"] / "pkg").mkdir()
    stream = FakeStream(_call("shell_execute", {"command": "cd pkg && pwd"}), _text("done"))
    result = _invoke(env, stream, "m", "--dangerously-skip-permissions", "-p", "where")
    assert result.exit_code == 0
    saved = latest_session(env["sessions"], "m", endpoint="http://127.0.0.1:8080")
    assert saved is not None
    # The stored (and re-transmitted) call is the normalized {command, workdir} form, so
    # repeated commands stay byte-identical and per-directory grants do not fragment.
    recorded = next(
        m["tool_calls"][0]["function"]["arguments"]
        for m in saved.messages
        if m["role"] == "assistant" and m.get("tool_calls")
    )
    assert json.loads(recorded) == {"command": "pwd", "workdir": "pkg"}
    tool_out = next(m["content"] for m in saved.messages if m["role"] == "tool")
    assert str((env["work"] / "pkg").resolve()) in tool_out


def test_headless_result_keeps_unresolved_checks_after_lint(env):
    stream = FakeStream(
        _call("write_file", {"path": "app.py", "content": "x = 1"}, "edit"),
        _call("shell_execute", {"command": "pytest -q"}, "tests"),
        _call("shell_execute", {"command": "ruff check ."}, "lint"),
        _text("Finished"),
        _text("Still failing"),
    )
    with patch(
        "drove.headless.execute_tool",
        side_effect=[
            "ok",
            tools.ToolFailure("failed\nReturn code: 1"),
            "ok\nReturn code: 0",
        ],
    ):
        result = _invoke(env, stream, "m", "--dangerously-skip-permissions", "--json", "-p", "fix")
    assert result.exit_code == 0
    assert "1 failed" in result.stderr
    event = _events(result.stdout)[-1]
    assert event["verification"] == "failed"
    assert event["unresolved_checks"] == [{"id": "tests", "outcome": "failed", "stale": False}]
    assert "1 failed" in stream.requests[-1][-1]["content"]
    assert len(stream.requests) == 5
    session = load_session(next(env["sessions"].rglob("*.json")))
    assert session.messages[-1]["progress"]["unresolved_checks"] == event["unresolved_checks"]


def test_paused_headless_run_reports_unresolved_checks(env):
    check = {"command": "pytest -q"}
    stream = FakeStream(
        _call("write_file", {"path": "app.py", "content": "x = 1"}, "edit"),
        *[_call("shell_execute", check, str(i)) for i in range(5)],
    )
    failure = tools.ToolFailure("failed\nReturn code: 1")
    with patch("drove.headless.execute_tool", side_effect=["ok", failure, failure]):
        result = _invoke(env, stream, "m", "--dangerously-skip-permissions", "-p", "fix")
    assert result.exit_code == 1
    assert "Paused after three replies" in result.stderr
    assert "Unresolved checks: 1 failed, 0 inconclusive." in result.stderr
    assert result.stdout == ""


def test_headless_advertises_granted_tools_and_local_edits(env):
    grant = Grant("fetch_url", origin="https://example.test:443")
    env["config"].write_text(
        env["config"].read_text() + f"allowed_tools = [{json.dumps(grant.token())}]\n"
    )
    stream = FakeStream(_text("OK"))
    result = _invoke(env, stream, "m", "--accept-edits", "-p", "work")
    assert result.exit_code == 0
    names = {t["function"]["name"] for t in stream.options[0]["tools"]}
    assert {"write_file", "edit_file", "fetch_url"} <= names
    assert not {"shell_execute", "check_background_task"} & names


def test_headless_command_groups_and_edit_approval_are_local_only(env):
    env["config"].write_text(
        env["config"].read_text() + f'\n[chat_command_groups]\n"{env["work"]}" = ["pytest"]\n'
    )
    for endpoint in ("http://localhost:8080", "https://remote.test"):
        stream = FakeStream(_text("OK"))
        with patch("drove.headless.fetch_context_length", return_value=8192):
            result = _invoke(
                env, stream, "m", "--endpoint", endpoint, "--accept-edits", "-p", "work"
            )
        assert result.exit_code == 0, result.stderr
        names = {t["function"]["name"] for t in stream.options[0]["tools"]}
        if endpoint == "https://remote.test":
            assert names == {"read_tool_output", "todo_write"}
        else:
            assert {"shell_execute", "check_background_task", "edit_file", "read_file"} <= names


def test_blocked_calls_between_repeated_reads_still_pause(env):
    (env["work"] / "a.py").write_text("x = 1\n")
    batch = [
        *_call("read_file", {"path": "a.py"}, "read")[1:],
        *[{**e, "index": 1} for e in _call("list_files", {"path": "."}, "list")[1:]],
    ]
    stream = FakeStream(*[batch] * 60)
    result = _invoke(env, stream, "m", "-p", "look")
    assert result.exit_code == 1
    assert "Paused after repeated unchanged file reads" in result.stderr
    assert len(stream.requests) == 37


def test_headless_qwen_read_starts_at_the_search_hit(env, monkeypatch):
    from drove.compaction import outgoing_payload_messages

    monkeypatch.delenv("DROVE_FOCUSED_READ_MODELS", raising=False)
    path = env["work"] / "lib.py"
    path.write_text("".join(f"def function_{n}(): return {n}\n" for n in range(1, 191)))
    for model, focused in (("qwen4-q4", True), ("other", False)):
        stream = FakeStream(
            _call("search_files", {"content_query": "function_90"}, "s"),
            _call("read_file", {"path": str(path.resolve())}, "r"),
            _text("Found"),
        )
        assert _invoke(env, stream, model, "-p", "Find function_90").exit_code == 0
        sent = outgoing_payload_messages(stream.requests[-1])[-1]["content"]
        assert ("90| def function_90(): return 90" in sent) is focused
        assert ("190| " in sent) is not focused


@pytest.mark.parametrize("plan", [False, True])
def test_skipping_permissions_advertises_every_usable_tool(env, plan):
    stream = FakeStream(_text("OK"))
    flags = ["--dangerously-skip-permissions", *(["--plan"] if plan else [])]
    assert _invoke(env, stream, "m", *flags, "-p", "work").exit_code == 0
    # Without a list of its own, a request carries every built-in tool.
    advertised = stream.options[0].get("tools", tools.TOOL_DEFINITIONS)
    names = {t["function"]["name"] for t in advertised}
    everything = {t["function"]["name"] for t in tools.TOOL_DEFINITIONS}
    blocked = tools.PLAN_MODE_BLOCKED_TOOLS | {"check_background_task"} if plan else set()
    assert names == everything - blocked
    assert "Headless run: file edits" not in str(stream.requests[0])


async def test_explore_keeps_its_read_tools_on_a_remote_endpoint(tmp_path):
    from drove.agent_loop import run_explore_subagent

    stream = FakeStream(_text("Found it"))
    result = await run_explore_subagent(
        json.dumps({"question": "Where is main?"}),
        tools.ToolContext(cwd=tmp_path, read_roots=(tmp_path,)),
        base_url="https://remote.test",
        model="m",
        stream=stream,
    )
    assert result == "Found it"
    assert stream.options[0]["tools"] == tools.EXPLORE_TOOL_DEFINITIONS


def _repeating_explorer(*last: Any) -> FakeStream:
    """An explorer that repeats one read until it is paused, then replies with *last*."""
    read = {"path": "main.py"}
    return FakeStream(*(_call("read_file", read, f"r{n}") for n in range(6)), *last)


async def _explore(stream: FakeStream, cwd: Path) -> str:
    from drove.agent_loop import run_explore_subagent

    (cwd / "main.py").write_text("def main(): pass\n")
    return await run_explore_subagent(
        json.dumps({"question": "Where is main?"}),
        tools.ToolContext(cwd=cwd, read_roots=(cwd,)),
        base_url="http://127.0.0.1:1",
        model="m",
        stream=stream,
    )


async def test_paused_explore_returns_its_findings(tmp_path: Path) -> None:
    stream = _repeating_explorer(_text("main is at main.py:1"))
    assert await _explore(stream, tmp_path) == "main is at main.py:1"
    # The pause notice is for a user who can resume. The explorer never sees it.
    assert len(stream.requests) == 7
    assert "Paused" not in str(stream.requests[-1])
    assert stream.requests[-1][-1]["content"].startswith("Limit reached. Summarise findings")
    assert "tools" in stream.options[0] and "tools" not in stream.options[-1]


@pytest.mark.parametrize("last", [_text("  "), [], _text('<tool_call>\n{"name": "read_file"}')])
async def test_paused_explore_without_findings_fails(tmp_path: Path, last: Any) -> None:
    result = await _explore(_repeating_explorer(last), tmp_path)
    assert isinstance(result, tools.ToolFailure)
    assert "returned no findings" in result and "Paused" not in result
