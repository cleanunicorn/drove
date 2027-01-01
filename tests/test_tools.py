"""Tests for tool execution: failures, streamed shell output, limits, fetch safety."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from drove import tools
from drove.tool_policy import TOOL_OUTPUT_LIMIT, TRUNCATION_NOTICE
from drove.tools import ToolContext, ToolFailure, execute_tool
from drove.tui.previews import shell_details


def _python(code: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


def _shell(command: str, timeout: float = 10, on_output=None) -> str:
    args = json.dumps({"command": command, "timeout": timeout})
    return execute_tool("shell_execute", args, on_output)


def test_successful_shell_keeps_the_result_format_and_is_not_a_failure() -> None:
    result = _shell("echo out; echo err >&2")

    assert result == "STDOUT:\nout\n\nSTDERR:\nerr\n\nReturn code: 0"
    assert not isinstance(result, ToolFailure)


def test_nonzero_exit_is_a_failure_with_the_same_text() -> None:
    result = _shell("echo partial; exit 3")

    assert isinstance(result, ToolFailure)
    assert result == "STDOUT:\npartial\n\nReturn code: 3"


def test_timeout_reaps_the_command_and_fails() -> None:
    started = time.monotonic()
    # Below the 1-second floor, so the clamp applies.
    result = _shell("sleep 30", timeout=0.3)

    assert isinstance(result, ToolFailure)
    assert result == "Error: command timed out after 1 seconds"
    assert time.monotonic() - started < 5


def test_output_streams_before_the_command_exits(tmp_path: Path) -> None:
    release = tmp_path / "release"
    code = (
        "import os, sys, time\n"
        "sys.stdout.write('first'); sys.stdout.flush()\n"
        "sys.stderr.write('warn'); sys.stderr.flush()\n"
        f"while not os.path.exists({str(release)!r}): time.sleep(0.01)\n"
        "sys.stdout.write(' done')\n"
    )
    chunks: list[str] = []

    def on_output(text: str) -> None:
        chunks.append(text)
        if "first" in "".join(chunks) and "warn" in "".join(chunks):
            # The command is still blocked: it only exits once this file exists.
            release.touch()

    result = _shell(_python(code), on_output=on_output)

    assert result == "STDOUT:\nfirst done\nSTDERR:\nwarn\nReturn code: 0"
    assert release.exists()
    assert "".join(chunks).count("first") == 1


def test_python_output_streams_without_explicit_flushes(tmp_path: Path, monkeypatch) -> None:
    # A piped Python child block-buffers print() unless told otherwise.
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    release = tmp_path / "release"
    code = (
        "import os, time\n"
        "print('first')\n"
        f"while not os.path.exists({str(release)!r}): time.sleep(0.01)\n"
        "print('done')\n"
    )

    def on_output(text: str) -> None:
        if "first" in text:
            release.touch()

    # Buffered output would never release the child, so it would time out.
    result = _shell(_python(code), timeout=5, on_output=on_output)

    assert result == "STDOUT:\nfirst\ndone\n\nReturn code: 0"


@pytest.mark.skipif(shutil.which("stdbuf") is None, reason="needs coreutils stdbuf")
def test_c_stdio_output_streams_through_a_pipeline(tmp_path: Path) -> None:
    # sed block-buffers its output to a pipe unless run line-buffered.
    release = tmp_path / "release"
    command = (
        f"{{ echo first; while [ ! -e {shlex.quote(str(release))} ]; do sleep 0.01; done;"
        " echo done; } | sed 's/^/> /'"
    )

    def on_output(text: str) -> None:
        if "> first" in text:
            release.touch()

    # Buffered output would never release the command, so it would time out.
    result = _shell(command, timeout=5, on_output=on_output)

    assert result == "STDOUT:\n> first\n> done\n\nReturn code: 0"


def test_commands_run_without_stdbuf_too(monkeypatch) -> None:
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)

    result = _shell("echo out; echo err >&2; exit 3")

    assert result == "STDOUT:\nout\n\nSTDERR:\nerr\n\nReturn code: 3"


def test_multibyte_characters_split_across_reads_decode(tmp_path: Path) -> None:
    # 4095 ASCII bytes push the two-byte "é" across the 4096-byte read boundary.
    code = "import sys; sys.stdout.buffer.write(b'a' * 4095 + 'é\\r\\nz'.encode())"
    chunks: list[str] = []

    result = _shell(_python(code), on_output=chunks.append)

    assert result == f"STDOUT:\n{'a' * 4095}é\nz\nReturn code: 0"
    assert "".join(chunks) == f"{'a' * 4095}é\nz"


def test_large_output_on_both_streams_does_not_deadlock() -> None:
    code = (
        "import sys\n"
        "for _ in range(200): sys.stderr.write('e' * 1000); sys.stdout.write('o' * 1000)"
    )

    result = _shell(_python(code), timeout=20)

    # Both pipes are drained to the end (the command exits 0), but only a capped
    # share of each stream is kept.
    assert result.endswith("Return code: 0")
    assert result.count("o") >= 13_000
    assert result.count("e") >= 6_000
    assert result.count(TRUNCATION_NOTICE) == 2
    assert len(result.encode()) <= TOOL_OUTPUT_LIMIT


def test_empty_output_without_callback() -> None:
    assert _shell("true") == "STDOUT:\n\nReturn code: 0"


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("read_file", json.dumps({"path": "/definitely/missing"})),
        ("shell_execute", "{not json"),
        ("shell_execute", json.dumps({"command": ""})),
        ("no_such_tool", "{}"),
    ],
)
def test_tool_errors_are_failures(name: str, arguments: str) -> None:
    result = execute_tool(name, arguments)

    assert isinstance(result, ToolFailure)
    assert result.startswith("Error")


def test_file_content_that_starts_with_error_is_not_a_failure(tmp_path: Path) -> None:
    path = tmp_path / "log.txt"
    path.write_text("Error: this is just file content")

    result = execute_tool("read_file", json.dumps({"path": str(path)}))

    assert result == "1| Error: this is just file content\n[total lines: 1]"
    assert not isinstance(result, ToolFailure)


def test_background_shell_still_returns_a_task_id_immediately(no_background_tasks) -> None:
    started = time.monotonic()
    reply = execute_tool("shell_execute", json.dumps({"command": "sleep 2", "background": True}))

    assert reply.startswith("Started background task with ID: ")
    assert time.monotonic() - started < 1


# ── Output cap on every tool (AC1) ──────────────────────────────────────────────


@pytest.fixture
def no_background_tasks():
    tools._background_tasks.clear()
    yield tools._background_tasks
    tools.stop_background_tasks(wait=True)
    tools._background_tasks.clear()


def _within_cap(result: str) -> bool:
    return len(result.encode("utf-8")) <= TOOL_OUTPUT_LIMIT


def test_every_tool_result_is_capped(tmp_path: Path, no_background_tasks, fake_net) -> None:
    big = tmp_path / "big"
    big.mkdir()
    for i in range(3000):
        (big / f"{'n' * 40}-é-{i}.txt").write_text("needle")
    (tmp_path / "huge.txt").write_text("€" * 200_000)
    fake_net.body = b"x" * 300_000
    args = {
        "read_file": {"path": str(tmp_path / "huge.txt"), "limit": 10},
        "list_files": {"path": str(big)},
        "search_files": {"path": str(big), "content_query": "needle"},
        "shell_execute": {"command": _python("print('ü' * 300_000)")},
        "fetch_url": {"url": "https://example.com/"},
        "no_such_tool": {"padding": "y" * 200_000},
    }

    for name, arguments in args.items():
        result = execute_tool(name, json.dumps(arguments))
        assert _within_cap(result), name
        assert TRUNCATION_NOTICE in result or name == "no_such_tool", name

    assert _within_cap(execute_tool("shell_execute", "{" + "x" * 200_000))


def test_background_task_output_is_capped(no_background_tasks) -> None:
    reply = execute_tool(
        "shell_execute", json.dumps({"command": "yes | head -c 500000", "background": True})
    )
    task_id = reply.rsplit(" ", 1)[-1]
    deadline = time.monotonic() + 10
    while "status: running" in (status := execute_tool("check_background_task", _task(task_id))):
        assert time.monotonic() < deadline
        time.sleep(0.05)

    assert re.search(r"status: finished after \d+\.\ds\n", status)
    assert _within_cap(status)
    assert TRUNCATION_NOTICE in status


def _task(task_id: str) -> str:
    return json.dumps({"task_id": task_id})


# ── Shell timeouts and process groups (AC1) ─────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, 30),
        (True, 30),
        ("10", 30),
        (float("nan"), 30),
        (float("inf"), 30),
        (-5, 1),
        (0, 1),
        (0.2, 1),
        (1, 1),
        (45, 45),
        (2.5, 2.5),
        (600, 600),
        (10_000, 600),
    ],
)
def test_timeout_is_clamped(value: object, expected: float) -> None:
    assert tools._clamp_timeout(value) == expected


def test_missing_timeout_defaults_to_30_seconds(monkeypatch) -> None:
    seen: list[float] = []
    real = tools._run_streaming

    def spy(command, timeout, on_output, cwd, stop=None):
        seen.append(timeout)
        return real(command, timeout, on_output, cwd, stop)

    monkeypatch.setattr(tools, "_run_streaming", spy)
    execute_tool("shell_execute", json.dumps({"command": "true", "timeout": None}))
    execute_tool("shell_execute", json.dumps({"command": "true"}))

    assert seen == [30, 30]


@pytest.mark.parametrize(
    ("value", "expected"), [(None, 600), ("10", 600), (0, 1), (45, 45), (9999, 3600)]
)
def test_background_commands_get_a_longer_timeout(
    monkeypatch, no_background_tasks, value: object, expected: float
) -> None:
    seen: list[float] = []

    def spy(command, timeout, on_output, cwd, stop=None):
        seen.append(timeout)
        return "", "", 0

    monkeypatch.setattr(tools, "_run_streaming", spy)
    args = {"command": "true", "background": True, "timeout": value}
    task_id = _start(args)
    execute_tool("check_background_task", json.dumps({"task_id": task_id, "wait": 5}))

    assert seen == [expected]
    assert shell_details(json.dumps(args)) == f"background · timeout {expected}s"


def _start(args: dict) -> str:
    result = execute_tool("shell_execute", json.dumps(args))
    task_id = tools.launched_task(result)
    assert task_id is not None, result
    return task_id


@pytest.mark.parametrize("wait", [True, "60", -1, 601, float("nan"), float("inf")])
def test_invalid_wait_cannot_block_or_spare_a_task(wait):
    args = json.dumps({"task_id": "id", "wait": wait})
    result = execute_tool("check_background_task", args)
    assert isinstance(result, ToolFailure) and "wait must" in result
    assert tools.awaited_task("check_background_task", args) is None


def test_a_poll_is_not_a_wait():
    assert tools.awaited_task("check_background_task", '{"task_id":"a"}') is None
    assert tools.awaited_task("check_background_task", '{"task_id":"a","wait":0}') is None
    assert tools.awaited_task("check_background_task", '{"task_id":"a","wait":0.1}') == "a"


def test_invalid_background_flag_cannot_start_a_command(no_background_tasks):
    args = '{"command":"true","background":"false"}'
    assert shell_details(args) == "Invalid arguments"
    assert isinstance(execute_tool("shell_execute", args), ToolFailure)
    assert not no_background_tasks


def test_wait_does_not_extend_a_timeout_or_treat_command_output_as_status(no_background_tasks):
    task_id = _start(
        {"command": "echo 'status: finished'; sleep 30", "background": True, "timeout": 1}
    )
    result = execute_tool("check_background_task", json.dumps({"task_id": task_id, "wait": 5}))
    assert result.startswith(f"Task {task_id} status: timed out")
    assert "status: finished" in result
    assert not isinstance(result, ToolFailure)


def test_failed_job_returns_its_exit_code_on_successful_lookup(no_background_tasks):
    task_id = _start({"command": "echo failed >&2; exit 17", "background": True})
    result = execute_tool("check_background_task", json.dumps({"task_id": task_id, "wait": 5}))
    assert "status: finished" in result and "Command failed." in result
    assert "Return code: 17" in result
    assert not isinstance(result, ToolFailure)


def test_waiting_for_a_background_task_returns_when_it_ends(no_background_tasks) -> None:
    task_id = _start({"command": "sleep 0.3; echo built", "background": True})
    started = time.monotonic()
    result = execute_tool("check_background_task", json.dumps({"task_id": task_id, "wait": 30}))

    assert "status: finished" in result and "built" in result
    assert "Command succeeded." in result
    assert time.monotonic() - started < 10


def test_waiting_ends_at_its_limit_with_the_latest_output(no_background_tasks) -> None:
    task_id = _start({"command": "echo step 1; sleep 30", "background": True})
    try:
        result = execute_tool("check_background_task", json.dumps({"task_id": task_id, "wait": 1}))
        assert "status: running" in result
        assert "Latest output:\nstep 1" in result
        assert not isinstance(result, ToolFailure)
    finally:
        tools.stop_background_tasks()


def test_stopping_the_reply_ends_the_wait(no_background_tasks) -> None:
    task_id = _start({"command": "sleep 30", "background": True})
    stop = threading.Event()
    stop.set()
    try:
        result = execute_tool(
            "check_background_task",
            json.dumps({"task_id": task_id, "wait": 30}),
            context=ToolContext(stop=stop),
        )
        assert isinstance(result, tools.ToolStopped)
    finally:
        tools.stop_background_tasks()


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError, ProcessLookupError:
        return False
    except OSError:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    return state not in ("Z", "X", "x")  # zombie or dead: exited, only awaiting the reaper


def _kill_if_alive(pid: int | None) -> None:
    """Best-effort cleanup that tolerates the process exiting between the check and the kill."""
    if pid is None or not _alive(pid):
        return
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


def _wait_gone(pid: int, seconds: float = 5) -> bool:
    deadline = time.monotonic() + seconds
    while _alive(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def test_timeout_kills_the_whole_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    # The shell starts a child that starts a grandchild, then everyone sleeps.
    command = f"sh -c 'sleep 60 & echo $! > {pid_file}; wait' & wait"
    pid = None
    try:
        result = _shell(command, timeout=1)
        pid = int(pid_file.read_text())

        assert result == "Error: command timed out after 1 seconds"
        assert _wait_gone(pid)
    finally:
        _kill_if_alive(pid)


def test_descendants_left_behind_by_a_finished_command_are_killed(tmp_path: Path) -> None:
    pid_file = tmp_path / "stray.pid"
    pid = None
    try:
        result = _shell(f"sleep 60 >/dev/null 2>&1 & echo $! > {pid_file}", timeout=10)
        pid = int(pid_file.read_text())

        assert result.endswith("Return code: 0")
        assert _wait_gone(pid)
    finally:
        _kill_if_alive(pid)


def test_background_tasks_time_out_with_their_group(no_background_tasks) -> None:
    reply = execute_tool(
        "shell_execute", json.dumps({"command": "sleep 30", "background": True, "timeout": 1})
    )
    task_id = reply.rsplit(" ", 1)[-1]
    deadline = time.monotonic() + 5
    while "status: running" in (status := execute_tool("check_background_task", _task(task_id))):
        assert time.monotonic() < deadline
        time.sleep(0.05)

    assert isinstance(status, str)
    assert "status: timed out" in status
    assert "timed out after 1 seconds" in status


def test_stopping_background_tasks_kills_them_and_keeps_their_output(
    no_background_tasks, tmp_path: Path
) -> None:
    pid_file = tmp_path / "pid"
    running = execute_tool(
        "shell_execute",
        json.dumps({"command": f"echo $$ > {pid_file}; echo before; sleep 30", "background": True}),
    ).rsplit(" ", 1)[-1]
    finished = execute_tool(
        "shell_execute", json.dumps({"command": "echo done", "background": True})
    ).rsplit(" ", 1)[-1]
    deadline = time.monotonic() + 5
    while not pid_file.exists() or "status: running" in execute_tool(
        "check_background_task", _task(finished)
    ):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    time.sleep(0.2)  # let "before" reach the pipe

    assert tools.background_tasks_running()
    assert tools.stop_background_tasks() == 1  # only the one still running
    while "status: running" in (status := execute_tool("check_background_task", _task(running))):
        assert time.monotonic() < deadline
        time.sleep(0.05)

    assert "status: stopped" in status
    assert "before" in status
    assert "the user stopped the command" in status
    assert not _alive(int(pid_file.read_text()))
    assert "status: finished" in execute_tool("check_background_task", _task(finished))
    assert not tools.background_tasks_running()
    assert tools.stop_background_tasks() == 0


def test_running_background_tasks_are_limited(no_background_tasks) -> None:
    start = json.dumps({"command": "sleep 30", "background": True, "timeout": 2})
    replies = [execute_tool("shell_execute", start) for _ in range(tools._MAX_BACKGROUND_RUNNING)]
    refused = execute_tool("shell_execute", start)

    assert all(r.startswith("Started background task with ID: ") for r in replies)
    assert isinstance(refused, ToolFailure)
    assert "already running" in refused


def test_background_start_failure_leaves_no_job_to_drain(monkeypatch, no_background_tasks):
    def fail_start(self):
        raise RuntimeError("no worker available")

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    result = execute_tool("shell_execute", '{"command":"build","background":true}')
    assert isinstance(result, ToolFailure) and "no worker available" in result
    assert not no_background_tasks


def test_background_finalization_failure_wakes_waiters(monkeypatch, no_background_tasks):
    def fail_log(self, **kwargs):
        raise OSError("log failed")

    monkeypatch.setattr(tools._OutputSoFar, "log_note", fail_log)
    reply = execute_tool("shell_execute", '{"command":"true","background":true}')
    job = no_background_tasks[tools.launched_task(reply)]
    assert job["done"].wait(3)
    assert job["status"] == "failed" and "log failed" in job["error"]
    assert not tools.background_tasks_running()


def test_finished_background_tasks_expire_and_are_bounded(no_background_tasks) -> None:
    now = time.monotonic()
    for i in range(tools._MAX_BACKGROUND_FINISHED + 5):
        no_background_tasks[f"t{i}"] = {
            "command": "true",
            "status": "finished",
            "output": "",
            "error": "",
            "finished_at": now - i,  # t0 is the newest
        }
    no_background_tasks["old"] = {
        "command": "true",
        "status": "finished",
        "output": "",
        "error": "",
        "finished_at": now - tools._BACKGROUND_RETENTION_SECONDS - 1,
    }

    expired = execute_tool("check_background_task", _task("old"))

    assert isinstance(expired, ToolFailure) and "not found" in expired
    assert set(no_background_tasks) == {f"t{i}" for i in range(tools._MAX_BACKGROUND_FINISHED)}


# ── read_file limits ────────────────────────────────────────────────────────────


def test_read_file_defaults_to_200_lines_and_says_where_to_continue(tmp_path: Path) -> None:
    path = tmp_path / "long.txt"
    path.write_text("".join(f"line {i}\n" for i in range(500)))

    first = execute_tool("read_file", json.dumps({"path": str(path)}))
    second = execute_tool("read_file", json.dumps({"path": str(path), "offset": 200}))
    tail = execute_tool("read_file", json.dumps({"path": str(path), "offset": 400, "limit": 500}))

    assert (
        first.startswith("1| line 0\n") and "200| line 199\n" in first and "line 200" not in first
    )
    assert first.endswith("[more lines: showing 1-200 of 500; continue with start_line=201]")
    assert second.startswith("201| line 200\n")
    assert tail.endswith("500| line 499\n[total lines: 500]")


def test_read_file_bounds_a_single_huge_line(tmp_path: Path) -> None:
    path = tmp_path / "one-line.txt"
    path.write_text("q" * 5_000_000)

    result = execute_tool("read_file", json.dumps({"path": str(path)}))

    assert _within_cap(result)
    assert TRUNCATION_NOTICE in result and result.endswith("[total lines: 1]")


@pytest.mark.parametrize(
    "extra", [{"offset": -1}, {"limit": -2}, {"limit": "10"}, {"offset": True}, {"path": 5}]
)
def test_read_file_rejects_bad_arguments(tmp_path: Path, extra: dict) -> None:
    path = tmp_path / "f.txt"
    path.write_text("x")

    result = execute_tool("read_file", json.dumps({"path": str(path), **extra}))

    assert isinstance(result, ToolFailure)


def test_reads_outside_the_approved_roots_fail_at_execution(tmp_path: Path) -> None:
    cwd, outside = tmp_path / "cwd", tmp_path / "out"
    cwd.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    (cwd / "link.txt").symlink_to(outside / "secret.txt")
    (cwd / "linkdir").symlink_to(outside)
    context = ToolContext(cwd=cwd.resolve(), read_roots=(cwd.resolve(),))

    via_link = execute_tool("read_file", json.dumps({"path": "link.txt"}), context=context)
    listing = execute_tool("list_files", json.dumps({"path": "linkdir"}), context=context)
    inside = execute_tool("list_files", json.dumps({}), context=context)

    assert isinstance(via_link, ToolFailure) and "outside the approved" in via_link
    assert isinstance(listing, ToolFailure) and "outside the approved" in listing
    assert inside == "link.txt\nlinkdir/"


@pytest.mark.parametrize("tool", ["read_file", "list_files", "search_files"])
@pytest.mark.parametrize("target", ["missing", "file.txt"])
def test_outside_roots_refusal_comes_before_existence_checks(
    tmp_path: Path, tool: str, target: str
) -> None:
    """Paths outside the approved roots are refused alike, so existence is not revealed."""
    cwd, outside = tmp_path / "cwd", tmp_path / "out"
    cwd.mkdir()
    outside.mkdir()
    (outside / "file.txt").write_text("x")
    context = ToolContext(cwd=cwd.resolve(), read_roots=(cwd.resolve(),))
    args = {"path": str(outside / target)}
    if tool == "search_files":
        args["name_pattern"] = "*"

    result = execute_tool(tool, json.dumps(args), context=context)

    assert isinstance(result, ToolFailure) and "outside the approved" in result
    assert "not found" not in result and "not a " not in result


def test_relative_paths_resolve_against_the_context_cwd(tmp_path: Path) -> None:
    (tmp_path / "here.txt").write_text("found")
    context = ToolContext(cwd=tmp_path, read_roots=(tmp_path.resolve(),))

    assert (
        execute_tool("read_file", json.dumps({"path": "here.txt"}), context=context)
        == "1| found\n[total lines: 1]"
    )


# ── search_files (AC6) ──────────────────────────────────────────────────────────


@pytest.fixture
def opened(monkeypatch) -> list[str]:
    names: list[str] = []
    real_open = Path.open

    def spy(self, *args, **kwargs):
        names.append(self.name)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: pytest.fail("read_text"))
    monkeypatch.setattr(Path, "read_bytes", lambda self, *a, **k: pytest.fail("read_bytes"))
    return names


def _search(path: Path, context: ToolContext | None = None, **args) -> str:
    return execute_tool("search_files", json.dumps({"path": str(path), **args}), context=context)


def test_search_context_merges_overlaps_and_separates_only_gaps(tmp_path, monkeypatch):
    path = tmp_path / "a"
    path.write_text("hit\nhit\na\nb\nhit\nc\nskip\nd\nhit\nhit")
    monkeypatch.setattr(tools, "_SEARCH_MAX_MATCHES_PER_FILE", 4)
    assert _search(path, content_query="hit", context_lines=1).splitlines() == [
        "a:1: hit",
        "a:2: hit",
        "a-3- a",
        "a-4- b",
        "a:5: hit",
        "a-6- c",
        "--",
        "a-8- d",
        "a:9: hit",
        "a-10- hit",
        "a: … (+1 more matches in file)",
    ]


def test_search_checks_the_name_before_reading_content(tmp_path: Path, opened) -> None:
    (tmp_path / "match.py").write_text("needle")
    (tmp_path / "other.txt").write_text("needle")
    (tmp_path / "weights.gguf").write_bytes(b"needle" * 1000)
    opened.clear()

    result = _search(tmp_path, name_pattern="*.py", content_query="needle")

    assert result == "match.py:1: needle"
    assert opened == ["match.py"]


def test_search_skips_binary_oversized_and_undecodable_files(tmp_path: Path, opened) -> None:
    (tmp_path / "text.txt").write_text("has needle")
    (tmp_path / "binary.bin").write_bytes(b"needle\x00\x01")
    (tmp_path / "latin1.txt").write_bytes("needle café".encode("latin-1"))
    with (tmp_path / "big.txt").open("w") as f:
        f.write("needle" + "x" * tools._SEARCH_MAX_FILE_BYTES)
    opened.clear()

    result = _search(tmp_path, content_query="needle")

    assert result.splitlines()[0] == "text.txt:1: has needle"
    assert "[skipped 3 binary, oversized or undecodable files]" in result
    assert "big.txt" not in opened  # the size check comes before any read


def test_name_only_search_lists_binary_files_without_reading_them(tmp_path: Path, opened) -> None:
    (tmp_path / "weights.gguf").write_bytes(b"\x00" * 10)
    opened.clear()

    assert _search(tmp_path, name_pattern="*.gguf") == "weights.gguf"
    assert opened == []


def test_search_skips_content_outside_the_approved_roots(tmp_path: Path) -> None:
    cwd, outside = tmp_path / "cwd", tmp_path / "out"
    cwd.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("needle")
    (cwd / "link.txt").symlink_to(outside / "secret.txt")
    (cwd / "own.txt").write_text("needle")
    context = ToolContext(cwd=cwd.resolve(), read_roots=(cwd.resolve(),))

    result = _search(cwd, context, content_query="needle")

    assert result.splitlines()[0] == "own.txt:1: needle"
    assert not any(line.startswith("link.txt") for line in result.splitlines())
    assert "outside the approved directories" in result


# ── fetch_url: redirects, SSRF and pinning (AC1) ────────────────────────────────


class FakeNet:
    """A local stand-in for DNS and the network: no request leaves the process."""

    def __init__(self) -> None:
        self.dns: dict[str, list[str]] = {"example.com": ["93.184.216.34"]}
        self.routes: dict[str, httpx.Response] = {}
        self.body = b"hello"
        self.requests: list[httpx.Request] = []
        self.lookups: list[str] = []

    def resolve(self, host: str, port: int) -> list[str]:
        self.lookups.append(host)
        if host not in self.dns:
            raise OSError(f"cannot resolve {host}")
        return self.dns[host]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = f"{request.headers['host']}{request.url.raw_path.decode()}"
        if key in self.routes:
            return self.routes[key]
        return httpx.Response(200, content=self.body)


@pytest.fixture
def fake_net(monkeypatch) -> FakeNet:
    net = FakeNet()
    monkeypatch.setattr(tools, "_resolve", net.resolve)
    monkeypatch.setattr(tools, "_fetch_transport", httpx.MockTransport(net.handle))
    return net


def _fetch(url: str, context: ToolContext | None = None) -> str:
    return execute_tool("fetch_url", json.dumps({"url": url}), context=context)


def _redirect(location: str, status: int = 302) -> httpx.Response:
    return httpx.Response(status, headers={"location": location})


def test_fetch_connects_to_the_vetted_address_keeping_host_and_sni(fake_net) -> None:
    assert _fetch("https://example.com/page?q=1") == "hello"

    [request] = fake_net.requests
    assert request.url.host == "93.184.216.34"
    assert request.url.raw_path == b"/page?q=1"
    assert request.headers["host"] == "example.com"
    assert request.extensions["sni_hostname"] == "example.com"


def test_fetch_resolves_once_per_hop_so_dns_cannot_rebind(fake_net) -> None:
    answers = iter([["93.184.216.34"], ["127.0.0.1"]])
    fake_net.resolve = lambda host, port: next(answers)  # type: ignore[method-assign]
    tools._resolve = fake_net.resolve  # the fixture restores it

    assert _fetch("https://example.com/") == "hello"
    assert [r.url.host for r in fake_net.requests] == ["93.184.216.34"]


def test_fetch_follows_up_to_five_redirects(fake_net) -> None:
    for i in range(5):
        fake_net.routes[f"example.com/{i}"] = _redirect(f"/{i + 1}")

    assert _fetch("https://example.com/0") == "hello"
    assert len(fake_net.requests) == 6


def test_fetch_refuses_a_sixth_redirect(fake_net) -> None:
    for i in range(6):
        fake_net.routes[f"example.com/{i}"] = _redirect(f"https://example.com/{i + 1}", 301)

    result = _fetch("https://example.com/0")

    assert isinstance(result, ToolFailure) and "too many redirects" in result
    assert len(fake_net.requests) == 6


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://127.1.2.3:8080/",
        "http://[::1]/",
        "http://10.0.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[fe80::1]/",
        "http://[fc00::1]/",
        "http://[::]/",
        "http://0.0.0.0/",
        "http://[::ffff:10.0.0.1]/",
        "http://[64:ff9b::a9fe:a9fe]/latest/meta-data/",
        "http://[64:ff9b::7f00:1]:8080/",
        "http://[2002:a00:1::]/",
    ],
)
def test_fetch_refuses_internal_addresses(fake_net, url: str) -> None:
    result = _fetch(url)

    assert isinstance(result, ToolFailure) and "internal" in result
    assert fake_net.requests == []


@pytest.mark.parametrize(
    "answers",
    [
        ["10.0.0.7"],
        ["93.184.216.34", "127.0.0.1"],
        ["64:ff9b::a9fe:a9fe"],
        ["93.184.216.34", "64:ff9b::a00:7"],
    ],
)
def test_fetch_refuses_a_name_resolving_to_an_internal_address(fake_net, answers) -> None:
    fake_net.dns["intranet.example"] = answers

    result = _fetch("http://intranet.example/")

    assert isinstance(result, ToolFailure) and "internal" in result
    assert fake_net.requests == []


def test_fetch_refuses_a_redirect_to_an_internal_address(fake_net) -> None:
    fake_net.routes["example.com/"] = _redirect("http://169.254.169.254/latest")

    result = _fetch("https://example.com/")

    assert isinstance(result, ToolFailure) and "internal" in result
    assert len(fake_net.requests) == 1


def test_fetch_refuses_a_redirect_to_a_nat64_internal_address(fake_net) -> None:
    fake_net.routes["example.com/"] = _redirect("http://[64:ff9b::a9fe:a9fe]/latest")

    result = _fetch("https://example.com/")

    assert isinstance(result, ToolFailure) and "internal" in result
    assert len(fake_net.requests) == 1


LOCAL_USE_NAT64 = "64:ff9b:1:a00:0:100:5db8:d822"  # 10.0.0.1 in the /48 layout


def test_local_use_nat64_needs_internal_approval(fake_net) -> None:
    fake_net.dns["example.com"] = [LOCAL_USE_NAT64]
    asked: list[tuple[str, bool]] = []

    def deny(origin: str, internal: bool) -> bool:
        asked.append((origin, internal))
        return False

    literal = f"https://[{LOCAL_USE_NAT64}]/"
    literal_origin = f"https://[{LOCAL_USE_NAT64}]:443"
    context = ToolContext(
        cwd=Path("/"),
        approved_origins={"https://example.com:443", literal_origin},
        approve_origin=deny,
    )

    by_name = _fetch("https://example.com/", context)
    by_literal = _fetch(literal, context)

    assert isinstance(by_name, ToolFailure) and "internal" in by_name
    assert isinstance(by_literal, ToolFailure) and "internal" in by_literal
    assert asked == [("https://example.com:443", True), (literal_origin, True)]
    assert fake_net.requests == []

    granted = ToolContext(
        cwd=Path("/"),
        approved_origins={"https://example.com:443"},
        internal_origins={"https://example.com:443"},
    )
    assert _fetch("https://example.com/", granted) == "hello"
    assert fake_net.requests[0].url.host == LOCAL_USE_NAT64


def test_a_public_nat64_answer_is_fetched_at_that_address(fake_net) -> None:
    fake_net.dns["v6only.example"] = ["64:ff9b::5db8:d822"]

    assert _fetch("https://v6only.example/") == "hello"
    assert fake_net.requests[0].url.host == "64:ff9b::5db8:d822"


def test_internal_access_needs_approval_for_that_origin(fake_net) -> None:
    fake_net.dns["intranet.example"] = ["10.0.0.7"]
    asked: list[tuple[str, bool]] = []

    def approve(origin: str, internal: bool) -> bool:
        asked.append((origin, internal))
        return origin == "http://intranet.example:80"

    context = ToolContext(
        cwd=Path("/"), approved_origins={"http://intranet.example:80"}, approve_origin=approve
    )
    granted = ToolContext(
        cwd=Path("/"),
        approved_origins={"http://10.0.0.8:80"},
        internal_origins={"http://10.0.0.8:80"},
    )

    assert _fetch("http://intranet.example/", context) == "hello"
    assert asked == [("http://intranet.example:80", True)]
    assert fake_net.requests[-1].url.host == "10.0.0.7"
    assert _fetch("http://10.0.0.8/", granted) == "hello"
    # Internal access to one port is not internal access to another.
    other_port = _fetch("http://10.0.0.8:6379/", granted)
    assert isinstance(other_port, ToolFailure) and "internal" in other_port


def test_a_redirect_to_another_host_needs_its_own_approval(fake_net) -> None:
    fake_net.dns["other.org"] = ["93.184.216.35"]
    fake_net.routes["example.com/"] = _redirect("https://other.org/landing")
    asked: list[tuple[str, bool]] = []

    def deny(origin: str, internal: bool) -> bool:
        asked.append((origin, internal))
        return False

    approved = {"https://example.com:443"}
    context = ToolContext(cwd=Path("/"), approved_origins=approved, approve_origin=deny)
    no_prompt = ToolContext(cwd=Path("/"), approved_origins=approved)

    denied = _fetch("https://example.com/", context)
    assert isinstance(denied, ToolFailure) and "https://other.org:443" in denied
    assert asked == [("https://other.org:443", False)]
    assert isinstance(_fetch("https://example.com/", no_prompt), ToolFailure)
    assert len(fake_net.requests) == 2  # never the redirect target


@pytest.mark.parametrize(
    ("location", "origin"),
    [
        ("http://example.com/plain", "http://example.com:80"),  # https -> http
        ("https://example.com:8443/admin", "https://example.com:8443"),  # another port
    ],
)
def test_a_redirect_to_another_scheme_or_port_needs_approval(fake_net, location, origin) -> None:
    fake_net.routes["example.com/"] = _redirect(location)
    asked: list[str] = []

    def deny(origin: str, internal: bool) -> bool:
        asked.append(origin)
        return False

    context = ToolContext(
        cwd=Path("/"), approved_origins={"https://example.com:443"}, approve_origin=deny
    )

    result = _fetch("https://example.com/", context)

    assert isinstance(result, ToolFailure) and "not approved" in result
    assert asked == [origin]
    assert len(fake_net.requests) == 1


@pytest.mark.parametrize("url", ["http://example.com/", "https://example.com:8443/"])
def test_an_origin_approval_does_not_cover_another_scheme_or_port(fake_net, url) -> None:
    asked: list[str] = []

    def deny(origin: str, internal: bool) -> bool:
        asked.append(origin)
        return False

    context = ToolContext(
        cwd=Path("/"), approved_origins={"https://example.com:443"}, approve_origin=deny
    )

    assert isinstance(_fetch(url, context), ToolFailure)
    assert len(asked) == 1
    assert fake_net.requests == []


def test_an_explicit_default_port_is_the_same_origin(fake_net) -> None:
    context = ToolContext(cwd=Path("/"), approved_origins={"https://example.com:443"})

    assert _fetch("https://example.com:443/x", context) == "hello"


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "ftp://example.com/", "https://user:pw@example.com/", "nonsense", ""],
)
def test_fetch_rejects_unsupported_urls(fake_net, url: str) -> None:
    assert isinstance(_fetch(url), ToolFailure)
    assert fake_net.requests == []


def test_fetch_reports_dns_failures_and_http_errors(fake_net) -> None:
    fake_net.routes["example.com/missing"] = httpx.Response(404)

    unresolved = _fetch("https://nowhere.invalid/")
    missing = _fetch("https://example.com/missing")

    assert isinstance(unresolved, ToolFailure) and "resolve" in unresolved
    assert isinstance(missing, ToolFailure) and "404" in missing


def test_shell_executes_the_same_normalized_command_used_for_grants():
    # A trailing backslash-newline changes shell semantics unless execution and
    # approval normalize identically. The retained backslash is printed literally.
    result = execute_tool("shell_execute", json.dumps({"command": " echo \\\n"}))
    assert "STDOUT:\n\\\n" in result


@pytest.mark.parametrize("background", [False, True])
def test_shell_runs_in_the_approved_cwd(tmp_path, background):
    # The process cwd deliberately differs from the tool's approved directory.
    context = ToolContext(cwd=tmp_path)
    result = execute_tool(
        "shell_execute", json.dumps({"command": "pwd", "background": background}), context=context
    )
    if background:
        task_id = result.rsplit(": ", 1)[1]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = execute_tool("check_background_task", json.dumps({"task_id": task_id}))
            if "running" not in result:
                break
            time.sleep(0.01)
    assert str(tmp_path) in result


# ── run_user_command: the chat's !cmd ────────────────────────────────────────


def test_user_command_runs_in_cwd_and_keeps_streams_interleaved(tmp_path: Path) -> None:
    seen: list[str] = []
    command = "pwd; sleep 0.1; echo err >&2; sleep 0.1; echo out"
    result = tools.run_user_command(command, tmp_path, on_output=seen.append)

    assert result.ok
    assert result.outcome() == "exit 0"
    assert result.output == f"{tmp_path}\nerr\nout\n"
    assert "".join(seen) == result.output
    assert result.as_context() == (
        f"I ran this command in my shell (exit 0):\n$ {command}\n{result.output}"
    )


def test_user_command_reports_a_nonzero_exit(tmp_path: Path) -> None:
    result = tools.run_user_command("echo partial; exit 3", tmp_path)

    assert not result.ok
    assert (result.status, result.returncode, result.outcome()) == ("exited", 3, "exit 3")
    assert "(exit 3)" in result.as_context()
    assert "partial" in result.as_context()


def test_user_command_without_output_says_so(tmp_path: Path) -> None:
    assert tools.run_user_command("true", tmp_path).as_context().endswith("$ true\n(no output)\n")


def test_user_command_does_not_read_the_terminal(tmp_path: Path) -> None:
    result = tools.run_user_command("cat; echo done", tmp_path, timeout=5)

    assert result.ok
    assert result.output == "done\n"


def test_user_command_output_is_capped(tmp_path: Path) -> None:
    result = tools.run_user_command(_python("print('x' * 300_000)"), tmp_path)

    assert len(result.output.encode()) <= tools.USER_COMMAND_OUTPUT_LIMIT
    assert result.output.endswith(TRUNCATION_NOTICE)
    assert len(result.as_context().encode()) <= TOOL_OUTPUT_LIMIT


# The exec form closes the shell's own pipes, so the run waits for the exit, not output.
@pytest.mark.parametrize("redirect", ["", "; exec >/dev/null 2>&1"])
def test_stopping_a_user_command_kills_it_and_keeps_partial_output(
    tmp_path: Path, redirect: str
) -> None:
    import threading

    pid_file = tmp_path / "pid"
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    started = time.monotonic()
    result = tools.run_user_command(
        f"echo $$ > {pid_file}; echo before{redirect}; sleep 30", tmp_path, stop=stop
    )

    assert time.monotonic() - started < 5
    assert (result.status, result.returncode, result.outcome()) == ("stopped", None, "stopped")
    assert result.output == "before\n"
    assert not _alive(int(pid_file.read_text()))


def test_stopping_shell_execute_kills_the_command_and_reports_partial_output(
    tmp_path: Path,
) -> None:
    import threading

    pid_file = tmp_path / "pid"
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    started = time.monotonic()
    result = execute_tool(
        "shell_execute",
        json.dumps({"command": f"echo $$ > {pid_file}; echo before; sleep 30"}),
        context=ToolContext(cwd=tmp_path, stop=stop),
    )

    assert time.monotonic() - started < 5
    assert isinstance(result, tools.ToolStopped)
    assert "stopped the command" in result
    assert "before" in result
    assert not _alive(int(pid_file.read_text()))


def test_user_command_times_out(tmp_path: Path) -> None:
    result = tools.run_user_command("echo early; sleep 30", tmp_path, timeout=0.5)

    assert result.status == "timed out"
    assert result.outcome() == "timed out after 0.5s"
    assert result.output == "early\n"


def test_a_command_that_closed_its_pipes_still_times_out(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    started = time.monotonic()
    result = tools.run_user_command(
        f"echo $$ > {pid_file}; exec >/dev/null 2>&1; sleep 30", tmp_path, timeout=0.5
    )

    assert time.monotonic() - started < 5
    assert result.status == "timed out"
    assert not _alive(int(pid_file.read_text()))

    started = time.monotonic()
    tool_result = _shell("exec >/dev/null 2>&1; sleep 30", timeout=1)
    assert time.monotonic() - started < 5
    assert tool_result == "Error: command timed out after 1 seconds"


# ── edit_file: exact, fuzzy, multi-edit, and post-edit syntax sensor ──────────


def test_edit_file_exact_single_and_multi_edit_returns_diff(tmp_path: Path) -> None:
    target = tmp_path / "mod.py"
    target.write_text("def add(a, b):\n    return a - b\n\ndef mul(a, b):\n    return a * b\n")

    res = execute_tool(
        "edit_file",
        json.dumps(
            {
                "path": str(target),
                "old_string": "    return a - b",
                "new_string": "    return a + b",
            }
        ),
    )
    assert not isinstance(res, ToolFailure)
    assert res.startswith("Successfully edited")
    assert "-    return a - b" in res and "+    return a + b" in res
    assert "return a + b" in target.read_text()

    multi = execute_tool(
        "edit_file",
        json.dumps(
            {
                "path": str(target),
                "edits": [
                    {
                        "old_string": "def add(a, b):",
                        "new_string": "def add(a: int, b: int) -> int:",
                    },
                    {
                        "old_string": "def mul(a, b):",
                        "new_string": "def mul(a: int, b: int) -> int:",
                    },
                ],
            }
        ),
    )
    assert not isinstance(multi, ToolFailure)
    updated = target.read_text()
    assert "def add(a: int, b: int) -> int:" in updated
    assert "def mul(a: int, b: int) -> int:" in updated


def test_edit_file_rejects_ambiguous_match_with_line_numbers_unless_replace_all(
    tmp_path: Path,
) -> None:
    target = tmp_path / "dup.py"
    target.write_text("x = 1\ny = 2\nx = 1\n")

    ambiguous = execute_tool(
        "edit_file",
        json.dumps({"path": str(target), "old_string": "x = 1", "new_string": "x = 9"}),
    )
    assert isinstance(ambiguous, ToolFailure)
    assert "2 locations" in ambiguous and "1" in ambiguous and "3" in ambiguous
    assert target.read_text() == "x = 1\ny = 2\nx = 1\n"

    replaced = execute_tool(
        "edit_file",
        json.dumps(
            {
                "path": str(target),
                "old_string": "x = 1",
                "new_string": "x = 9",
                "replace_all": True,
            }
        ),
    )
    assert not isinstance(replaced, ToolFailure)
    assert target.read_text() == "x = 9\ny = 2\nx = 9\n"


def test_edit_file_fuzzy_matches_crlf_trailing_spaces_and_shifted_indentation(
    tmp_path: Path,
) -> None:
    crlf = tmp_path / "win.py"
    crlf.write_bytes(b"def greet():   \r\n    return 'hi'\r\n")
    res_crlf = execute_tool(
        "edit_file",
        json.dumps(
            {
                "path": str(crlf),
                "old_string": "def greet():\n    return 'hi'",
                "new_string": "def greet():\n    return 'hello'",
            }
        ),
    )
    assert not isinstance(res_crlf, ToolFailure)
    assert crlf.read_bytes() == b"def greet():\r\n    return 'hello'\r\n"

    indented = tmp_path / "cls.py"
    indented.write_text(
        "class Worker:\n"
        "    def run(self):\n"
        "        value = self.compute()\n"
        "        return value + 1\n"
    )
    # Model omitted one level of leading indentation in old_string and new_string.
    res_indent = execute_tool(
        "edit_file",
        json.dumps(
            {
                "path": str(indented),
                "old_string": "def run(self):\n    value = self.compute()\n    return value + 1",
                "new_string": "def run(self):\n    value = self.compute()\n    return value + 2",
            }
        ),
    )
    assert not isinstance(res_indent, ToolFailure)
    assert indented.read_text() == (
        "class Worker:\n"
        "    def run(self):\n"
        "        value = self.compute()\n"
        "        return value + 2\n"
    )


def test_edit_file_miss_shows_closest_numbered_lines_and_respects_write_roots(
    tmp_path: Path,
) -> None:
    target = tmp_path / "app.py"
    target.write_text("def process_order(order_id):\n    return fetch(order_id)\n")

    miss = execute_tool(
        "edit_file",
        json.dumps(
            {
                "path": str(target),
                "old_string": "def process_order(id):\n    return load(id)",
                "new_string": "def process_order(id):\n    return None",
            }
        ),
    )
    assert isinstance(miss, ToolFailure)
    assert "not found" in miss
    assert "1| def process_order(order_id):" in miss

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside_res = execute_tool(
        "edit_file",
        json.dumps({"path": str(target), "old_string": "fetch", "new_string": "load"}),
        context=ToolContext(cwd=tmp_path, write_roots=(allowed.resolve(),)),
    )
    assert isinstance(outside_res, ToolFailure)
    assert "outside the approved write directories" in outside_res


def test_post_edit_syntax_sensor_warns_on_broken_python_json_and_toml(tmp_path: Path) -> None:
    py_file = tmp_path / "bad.py"
    py_file.write_text("def ok():\n    return 1\n")
    py_res = execute_tool(
        "edit_file",
        json.dumps({"path": str(py_file), "old_string": "return 1", "new_string": "return ("}),
    )
    assert not isinstance(py_res, ToolFailure)
    assert "Warning: syntax error" in py_res

    json_res = execute_tool(
        "write_file",
        json.dumps({"path": str(tmp_path / "bad.json"), "content": '{"a": }'}),
    )
    assert json_res.startswith("Successfully wrote")
    assert "Warning: syntax error" in json_res

    toml_res = execute_tool(
        "write_file",
        json.dumps({"path": str(tmp_path / "bad.toml"), "content": "key = [1, 2"}),
    )
    assert toml_res.startswith("Successfully wrote")
    assert "Warning: syntax error" in toml_res


def test_read_file_start_end_line_and_edit_file_strips_copied_line_numbers(
    tmp_path: Path,
) -> None:
    target = tmp_path / "sample.py"
    target.write_text("alpha = 1\nbeta = 2\ngamma = 3\ndelta = 4\n")

    ranged = execute_tool(
        "read_file",
        json.dumps({"path": str(target), "start_line": 2, "end_line": 3}),
    )
    assert ranged.splitlines()[0] == "2| beta = 2"
    assert ranged.splitlines()[1] == "3| gamma = 3"

    # Model accidentally pasted "2| beta = 2\n3| gamma = 3" from read_file into edit_file.
    edited = execute_tool(
        "edit_file",
        json.dumps(
            {
                "path": str(target),
                "old_string": "2| beta = 2\n3| gamma = 3",
                "new_string": "beta = 20\ngamma = 30",
            }
        ),
    )
    assert not isinstance(edited, ToolFailure)
    assert target.read_text() == "alpha = 1\nbeta = 20\ngamma = 30\ndelta = 4\n"


def test_search_and_list_skip_regenerable_and_gitignored_dirs_and_support_regex(
    tmp_path: Path,
) -> None:
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "core.py").write_text("def run_agent():\n    return items[0](\n")
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / ".venv" / "lib" / "pkg.py").write_text("def run_agent(): pass\n")
    (repo / "node_modules" / "dep").mkdir(parents=True)
    (repo / "node_modules" / "dep" / "index.js").write_text("function run_agent() {}\n")
    (repo / "build_out").mkdir()
    (repo / "build_out" / "gen.py").write_text("def run_agent(): pass\n")
    (repo / ".gitignore").write_text("build_out/\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)

    listed = execute_tool("list_files", json.dumps({"path": str(repo), "recursive": True}))
    assert "src/core.py" in listed.splitlines()
    assert not any(
        ".venv" in ln or "node_modules" in ln or "build_out" in ln for ln in listed.splitlines()
    )

    shallow = execute_tool("list_files", json.dumps({"path": str(repo)}))
    assert shallow.splitlines() == [".gitignore", "src/"]
    assert _search(repo, recursive=False) == ".gitignore"

    # Regex query with line numbers
    regex_hits = _search(repo, content_query=r"def\s+run_\w+", case_sensitive=False)
    assert regex_hits == "src/core.py:1: def run_agent():"

    # Unbalanced regex syntax ("items[0](") gracefully falls back to literal substring search.
    literal_fallback = _search(repo, content_query="items[0](")
    assert literal_fallback == "src/core.py:2:     return items[0]("


def test_shell_execute_preserves_head_and_tail_tracebacks_on_huge_logs() -> None:
    code = (
        "import sys\n"
        "sys.stdout.write('START_HEADER\\n')\n"
        "sys.stdout.write('middle_line\\n' * 12000)\n"
        "sys.stdout.write('FINAL_TRACEBACK_SUMMARY\\n')\n"
    )
    res = _shell(_python(code), timeout=15)
    assert "START_HEADER" in res
    assert "FINAL_TRACEBACK_SUMMARY" in res
    assert TRUNCATION_NOTICE in res
    assert _within_cap(res)


@pytest.mark.parametrize("background", [False, True])
def test_shell_execute_workdir_runs_in_resolved_subdirectory(
    tmp_path: Path, background: bool
) -> None:
    sub = tmp_path / "pkg"
    sub.mkdir()
    ctx = ToolContext(cwd=tmp_path)
    res = execute_tool(
        "shell_execute",
        json.dumps({"command": "pwd", "workdir": "pkg", "background": background}),
        context=ctx,
    )
    if background:
        task_id = res.rsplit(": ", 1)[1]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            res = execute_tool("check_background_task", json.dumps({"task_id": task_id}))
            if "running" not in res:
                break
            time.sleep(0.01)
    assert str(sub.resolve()) in res

    missing = execute_tool(
        "shell_execute",
        json.dumps({"command": "pwd", "workdir": "does_not_exist"}),
        context=ctx,
    )
    assert isinstance(missing, ToolFailure)


def test_split_leading_cd_only_rewrites_the_simple_unambiguous_form() -> None:
    from drove.tool_policy import split_leading_cd

    # Simple unquoted, quoted-without-spaces, and quoted-with-spaces forms are split.
    assert split_leading_cd("cd pkg && pytest") == ("pkg", "pytest")
    assert split_leading_cd('cd "pkg" && ls -la') == ("pkg", "ls -la")
    assert split_leading_cd("cd 'my dir' && ls") == ("my dir", "ls")
    assert split_leading_cd("cd /abs/path && echo hi") == ("/abs/path", "echo hi")

    # Anything ambiguous or with more structure is left unchanged (None).
    assert split_leading_cd("cd a && cd b && x") is None  # second cd / two &&
    assert split_leading_cd('cd foo && echo "a && b"') is None  # && inside a string
    assert split_leading_cd('cd "a && b" && ls') is None  # && inside the path
    assert split_leading_cd("cd foo; ls") is None  # no && separator
    assert split_leading_cd("cd foo || ls") is None
    assert split_leading_cd("cd foo &&ls") is None  # separator is not exactly ' && '
    assert split_leading_cd("cd foo &&") is None  # empty rest
    assert split_leading_cd("cd && ls") is None  # no path token
    assert split_leading_cd("cd a b && ls") is None  # unquoted path with a space
    assert split_leading_cd("cd $HOME && ls") is None  # expansion in unquoted path
    assert split_leading_cd('cd "$HOME" && ls') is None  # expansion in quoted path
    assert split_leading_cd("ls && pwd") is None  # not a cd prefix
    assert split_leading_cd("cd ~/x && ls") == ("~/x", "ls")
    # Paths that workdir would read differently from the shell.
    for path in ("'~/x'", '"~"', "~+", "~-/x", "-", "'-'", "-P", "[s]ub", "{a,b}", "#x", "''"):
        assert split_leading_cd(f"cd {path} && ls") is None, path


def test_normalize_cd_workdir_rewrites_only_the_simple_form() -> None:
    from drove.tools import normalize_cd_workdir

    def norm(command: str, **extra: object) -> dict:
        return json.loads(
            normalize_cd_workdir("shell_execute", json.dumps({"command": command, **extra}))
        )

    # The simple forms move the cd target into workdir and keep other keys.
    assert norm("cd pkg && pytest") == {"command": "pytest", "workdir": "pkg"}
    assert norm("cd 'my dir' && ls", timeout=5) == {
        "command": "ls",
        "workdir": "my dir",
        "timeout": 5,
    }
    assert norm("  cd pkg && pytest  ") == {"command": "pytest", "workdir": "pkg"}

    # Ambiguous or structured commands are left untouched (no workdir added).
    for command in ("cd a && cd b && x", 'cd foo && echo "a && b"', "cd $HOME && ls", "ls && pwd"):
        assert "workdir" not in norm(command)

    # An explicit workdir is never overridden, and non-shell tools pass through verbatim.
    both = json.dumps({"command": "cd pkg && ls", "workdir": "other"})
    assert normalize_cd_workdir("shell_execute", both) == both
    assert normalize_cd_workdir("read_file", '{"path": "cd x && y"}') == '{"path": "cd x && y"}'
    assert normalize_cd_workdir("shell_execute", "not json") == "not json"


def test_shell_execute_runs_normalized_cd_in_workdir(tmp_path: Path) -> None:
    from drove.tools import normalize_cd_workdir

    sub = tmp_path / "pkg"
    sub.mkdir()
    ctx = ToolContext(cwd=tmp_path)

    # The normalized `{command, workdir}` form executes in the resolved subdirectory.
    args = normalize_cd_workdir("shell_execute", json.dumps({"command": "cd pkg && pwd"}))
    res = execute_tool("shell_execute", args, context=ctx)
    assert not isinstance(res, ToolFailure)
    assert str(sub.resolve()) in res

    # A nonexistent target fails cleanly as a not-found workdir, not a crash.
    missing = normalize_cd_workdir("shell_execute", json.dumps({"command": "cd nope && pwd"}))
    res = execute_tool("shell_execute", missing, context=ctx)
    assert isinstance(res, ToolFailure)
    assert "workdir not found" in res


def test_todo_write_tracks_progress_and_validates_items(tmp_path: Path) -> None:
    ctx = ToolContext(cwd=tmp_path, background_owner="sess-1")
    res = execute_tool(
        "todo_write",
        json.dumps(
            {
                "todos": [
                    {"content": "Inspect module", "status": "completed"},
                    {"content": "Patch parser", "status": "in_progress"},
                    {"content": "Run pytest", "status": "pending"},
                ]
            }
        ),
        context=ctx,
    )
    assert not isinstance(res, ToolFailure)
    assert "1/3 completed" in res
    assert "[x] 1. Inspect module" in res
    assert "[~] 2. Patch parser" in res
    assert "[ ] 3. Run pytest" in res

    bad = execute_tool(
        "todo_write",
        json.dumps({"todos": [{"content": "x", "status": "unknown"}]}),
        context=ctx,
    )
    assert isinstance(bad, ToolFailure)


def test_tool_loop_guard_blocks_fourth_identical_read() -> None:
    from drove.tools import ToolLoopGuard

    guard = ToolLoopGuard()
    read_args = '{"path": "a.py"}'
    for _ in range(3):
        assert guard.check("read_file", read_args) is None
        guard.record("read_file", read_args, failed=False)
    blocked = guard.check("read_file", '{"path":"a.py"}')
    assert isinstance(blocked, ToolFailure)
    assert "Loop detected" in blocked


def test_tool_loop_guard_breaks_identical_successful_shell_and_search() -> None:
    from drove.tools import ToolLoopGuard

    for name, call_args in (
        ("shell_execute", '{"command": "node -e \'1+1\'"}'),
        ("search_files", '{"content_query": "needle"}'),
    ):
        guard = ToolLoopGuard()
        # Three identical successful calls with the same result are allowed; the fourth
        # is broken.
        for _ in range(3):
            assert guard.check(name, call_args) is None
            guard.record(name, call_args, failed=False, result="same output")
        blocked = guard.check(name, call_args)
        assert isinstance(blocked, ToolFailure)
        assert "Loop detected" in blocked
        assert "3 times in a row" in blocked


def test_tool_loop_guard_allows_a_shell_poll_with_changing_output() -> None:
    from drove.tools import ToolLoopGuard

    guard = ToolLoopGuard()
    poll = '{"command": "curl -sf http://localhost/health"}'
    # A deliberate poll reuses the same command to watch changing output: fresh output
    # resets the streak, so even many identical-argument calls never trip the breaker.
    for i in range(8):
        assert guard.check("shell_execute", poll) is None
        guard.record("shell_execute", poll, failed=False, result=f"attempt {i}: 503")
    # Once the output stops changing, three such calls in a row is a real loop again.
    for _ in range(3):
        assert guard.check("shell_execute", poll) is None
        guard.record("shell_execute", poll, failed=False, result="200 OK")
    assert isinstance(guard.check("shell_execute", poll), ToolFailure)


def test_tool_loop_guard_allows_shell_rerun_with_other_calls_in_between() -> None:
    from drove.tools import ToolLoopGuard

    guard = ToolLoopGuard()
    shell_args = '{"command": "pytest"}'
    read_args = '{"path": "a.py"}'
    # The same shell command, separated by other work each time, never trips the breaker.
    for _ in range(5):
        assert guard.check("shell_execute", shell_args) is None
        guard.record("shell_execute", shell_args, failed=False)
        assert guard.check("read_file", read_args) is None
        guard.record("read_file", read_args, failed=False)
    assert guard.check("shell_execute", shell_args) is None


def test_tool_loop_guard_blocks_alternating_repeat_reads_and_resets_on_mutation() -> None:
    from drove.tools import ToolLoopGuard

    read_a = '{"path": "a.py"}'
    read_b = '{"path": "b.py"}'

    for mutator, mut_args in (
        ("edit_file", '{"path": "a.py", "old_string": "1", "new_string": "2"}'),
        ("write_file", '{"path": "a.py", "content": "x = 2"}'),
        ("shell_execute", '{"command": "pytest"}'),
    ):
        guard = ToolLoopGuard()
        for call_args in (read_a, read_b, read_a, read_b, read_a):
            assert guard.check("read_file", call_args) is None
            guard.record("read_file", call_args, failed=False)

        # 4th read of A is blocked even though it was non-consecutive.
        blocked = guard.check("read_file", '{"path":"a.py"}')
        assert isinstance(blocked, ToolFailure)
        assert "Loop detected" in blocked
        assert "already in context" in blocked

        # A failed mutation does not reset the read counts.
        guard.record(mutator, mut_args, failed=True)
        assert isinstance(guard.check("read_file", read_a), ToolFailure)

        # A successful mutation resets the read counts.
        guard.record(mutator, mut_args, failed=False)
        assert guard.check("read_file", read_a) is None


def test_ruff_diagnostics_are_opt_in_and_never_fix_files(tmp_path):
    args = json.dumps({"path": "example.py", "content": "import os\n"})
    ctx = ToolContext(cwd=tmp_path)
    assert "F401" not in execute_tool("write_file", args, context=ctx)
    ctx.ruff_check = True
    assert "F401" in execute_tool("write_file", args, context=ctx)
    edit = json.dumps({"path": "example.py", "old_string": "os", "new_string": "sys"})
    assert "F401" in execute_tool("edit_file", edit, context=ctx)
    assert (tmp_path / "example.py").read_text() == "import sys\n"


def test_stale_read_refuses_edit_until_reread(tmp_path):
    ctx = ToolContext(cwd=tmp_path)
    target = tmp_path / "module.py"
    target.write_text("x = 1\n")
    read = '{"path":"module.py"}'
    edit = '{"path":"module.py","old_string":"x = 1","new_string":"x = 2"}'
    execute_tool("read_file", read, context=ctx)
    target.write_text("x = 1\ny = 3\n")
    assert "changed since" in execute_tool("edit_file", edit, context=ctx)
    assert "changed since" in execute_tool("write_file", read, context=ctx)
    assert target.read_text() == "x = 1\ny = 3\n"
    execute_tool("read_file", read, context=ctx)
    assert "Successfully" in execute_tool("edit_file", edit, context=ctx)
    assert target.read_text() == "x = 2\ny = 3\n"


def test_write_without_content_leaves_the_file_alone(tmp_path):
    ctx = ToolContext(cwd=tmp_path)
    target = tmp_path / "module.py"
    target.write_text("x = 1\n")
    refused = execute_tool("write_file", '{"path":"module.py"}', context=ctx)
    assert isinstance(refused, ToolFailure) and "content is missing" in refused
    assert target.read_text() == "x = 1\n"
    execute_tool("write_file", '{"path":"module.py","content":""}', context=ctx)
    assert target.read_text() == ""


def test_shell_spills_complete_private_log(tmp_path):
    cmd = _python("print('first' + 'x'*90000 + 'last')")
    result = execute_tool(
        "shell_execute", json.dumps({"command": cmd}), context=ToolContext(cwd=tmp_path)
    )
    assert TOOL_OUTPUT_LIMIT == 20480 and _within_cap(result)
    path = Path(result.split("[Full log: ")[1].rsplit("]", 1)[0])
    try:
        assert path.stat().st_mode & 0o077 == 0
        assert path.read_text() == "first" + "x" * 90000 + "last\n"
    finally:
        path.unlink()


def test_search_fast_path_and_fallback_agree(tmp_path, monkeypatch):
    for i in range(20):
        (tmp_path / f"item{i}").write_text(f"value {i}\n")
    args = json.dumps({"content_query": "value 1[0-9]", "regex": True})
    ctx = ToolContext(cwd=tmp_path)
    fast = execute_tool("search_files", args, context=ctx)
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    assert fast == execute_tool("search_files", args, context=ctx)
    assert len(fast.splitlines()) == 10


@pytest.mark.parametrize(
    "text,offset,total", [("", 0, 0), ("one\ntwo", 1, 2), ("one\ntwo\n", 9, 2)]
)
def test_read_file_totals_at_eof(tmp_path, text, offset, total):
    path = tmp_path / "data"
    path.write_text(text)
    result = execute_tool("read_file", json.dumps({"path": str(path), "offset": offset}))
    assert result.endswith(f"[total lines: {total}]")


def test_edit_file_fuzzy_deletion_omits_stray_blank_line(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    target.write_text("a = 1\nb = 2  \nc = 3\n", encoding="utf-8")
    ctx = ToolContext(cwd=tmp_path)
    res = execute_tool(
        "edit_file",
        json.dumps({"path": "sample.py", "old_string": "b = 2\n", "new_string": ""}),
        context=ctx,
    )
    assert not isinstance(res, ToolFailure), res
    assert target.read_text(encoding="utf-8") == "a = 1\nc = 3\n"


def test_edit_file_stage3_preserves_tab_indentation(tmp_path: Path) -> None:
    target = tmp_path / "Makefile"
    target.write_text("all:\n\t\techo old\n\t\techo keep\n", encoding="utf-8")
    ctx = ToolContext(cwd=tmp_path)
    res = execute_tool(
        "edit_file",
        json.dumps(
            {
                "path": "Makefile",
                "old_string": "    echo old\n    echo keep",
                "new_string": "    echo new\n    echo keep",
            }
        ),
        context=ctx,
    )
    assert not isinstance(res, ToolFailure), res
    assert target.read_text(encoding="utf-8") == "all:\n\t\techo new\n\t\techo keep\n"


def test_read_file_counts_final_line_without_trailing_newline(tmp_path: Path) -> None:
    target = tmp_path / "no_nl.txt"
    target.write_text("".join(f"line {i}\n" for i in range(1, 201)) + "line 201", encoding="utf-8")
    res = execute_tool(
        "read_file", json.dumps({"path": "no_nl.txt"}), context=ToolContext(cwd=tmp_path)
    )
    assert "[more lines: showing 1-200 of 201; continue with start_line=201]" in res


def test_search_files_accepts_single_file_path(tmp_path: Path) -> None:
    target = tmp_path / "mod.py"
    target.write_text("def alpha():\n    return 1\n", encoding="utf-8")
    res = execute_tool(
        "search_files",
        json.dumps({"path": "mod.py", "content_query": "alpha"}),
        context=ToolContext(cwd=tmp_path),
    )
    assert "mod.py:1: def alpha():" in res


def test_file_staleness_check_resolves_dotdot_paths(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    target = sub / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")
    ctx = ToolContext(cwd=tmp_path)
    assert not isinstance(
        execute_tool("read_file", json.dumps({"path": "sub/a.py"}), context=ctx), ToolFailure
    )
    target.write_text("x = 999\n", encoding="utf-8")
    res = execute_tool(
        "edit_file",
        json.dumps({"path": "sub/../sub/a.py", "old_string": "x = 999", "new_string": "x = 2"}),
        context=ctx,
    )
    assert isinstance(res, ToolFailure)
    assert "changed since the last read or edit" in res


def test_tools_reject_nul_bytes_in_path_and_workdir(tmp_path: Path) -> None:
    ctx = ToolContext(cwd=tmp_path)
    r1 = execute_tool("read_file", json.dumps({"path": "a\x00b.txt"}), context=ctx)
    r2 = execute_tool(
        "shell_execute", json.dumps({"command": "echo hi", "workdir": "sub\x00dir"}), context=ctx
    )
    assert isinstance(r1, ToolFailure) and "NUL" in r1
    assert isinstance(r2, ToolFailure) and "NUL" in r2


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("write_file", {"path": "new", "content": "\ud800"}),
        ("write_file", {"path": "\ud800", "content": ""}),
        ("edit_file", {"path": "a", "old_string": "old", "new_string": "\ud800"}),
        ("shell_execute", {"command": "true", "workdir": "\ud800"}),
        ("fetch_url", {"url": "http://localhost/\ud800"}),
    ],
)
def test_text_that_cannot_be_encoded_is_a_failure(tmp_path: Path, name: str, args: dict) -> None:
    (tmp_path / "a").write_text("old")
    result = execute_tool(name, json.dumps(args), context=ToolContext(cwd=tmp_path))
    assert isinstance(result, ToolFailure) and result.endswith("must be valid Unicode")
    assert [(p.name, p.read_text()) for p in tmp_path.iterdir()] == [("a", "old")]


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS allows only UTF-8 file names")
@pytest.mark.parametrize("name", ["list_files", "search_files"])
def test_a_file_name_that_is_not_utf8_can_be_sent_to_the_model(tmp_path: Path, name: str) -> None:
    Path(os.fsdecode(os.fsencode(tmp_path) + b"/caf\xe9.txt")).write_text("hello")
    result = execute_tool(name, "{}", context=ToolContext(cwd=tmp_path))
    assert result.encode() == "caf\ufffd.txt".encode() and not isinstance(result, ToolFailure)


def test_timeout_includes_partial_output_and_strips_ansi() -> None:
    code = (
        "import sys, time\n"
        "sys.stdout.write('\\x1b[32mstep 1 ok\\x1b[0m\\n'); sys.stdout.flush()\n"
        "sys.stderr.write('\\x1b[31mwaiting...\\x1b[0m\\n'); sys.stderr.flush()\n"
        "time.sleep(30)\n"
    )
    started = time.monotonic()
    result = _shell(_python(code), timeout=1)

    assert time.monotonic() - started < 5
    assert isinstance(result, ToolFailure)
    assert result.startswith("Error: command timed out after 1 seconds\nOutput so far:\n")
    assert "step 1 ok" in result
    assert "waiting..." in result
    assert "\x1b" not in result


def test_shell_execute_strips_ansi_from_stdout_and_stderr() -> None:
    code = (
        "import sys\n"
        "sys.stdout.write('\\x1b[1;32mred\\x1b[0m \\x1b]0;win\\x07"
        "\\x1b]8;;https://example.com\\x1b\\\\link\\x1b]8;;\\x1b\\\\\\x1b[?25h\\n')\n"
        "sys.stderr.write('\\x1b[31mwarn\\x1b[0m\\n')\n"
    )
    result = _shell(_python(code))

    assert not isinstance(result, ToolFailure)
    assert result == "STDOUT:\nred link\n\nSTDERR:\nwarn\n\nReturn code: 0"
    assert "\x1b" not in result


def test_user_command_strips_ansi_from_live_output_and_context(tmp_path: Path) -> None:
    seen: list[str] = []
    code = (
        "import os, time\n"
        "os.write(1, b'[\\x1b[3'); time.sleep(0.2)\n"  # one escape split across reads
        "os.write(1, b'5mCloudflare\\x1b[0m]\\n')\n"
    )
    result = tools.run_user_command(_python(code), tmp_path, on_output=seen.append)

    assert result.output == "".join(seen) == "[Cloudflare]\n"
    assert "\x1b" not in result.as_context()


def test_shell_log_has_no_ansi() -> None:
    result = _shell(_python("print('\\x1b[35mcolored\\x1b[0m\\n' * 20_000)"))

    match = re.search(r"\[Full log: (.+)\]", result)
    assert match
    log = Path(match[1])
    try:
        assert log.read_text() == "colored\n" * 20_000 + "\n"
    finally:
        log.unlink()


@pytest.mark.parametrize(
    "raw",
    [
        "a\x1b[1;35mb\x1b[0mc",
        "a\x1b[38:2::1:2:3mb\x1b[mc",
        "a\x1b(B\x1b[mbc",
        "a\x1b]8;;https://example.com\x1b\\b\x1b]8;;\x07c",
        "a\x1b7b\x1b8\x1bMc",
        "a\x1b]0;two\nlines\x07b\x1bPq#0\n~~\x1b\\c",
    ],
)
def test_ansi_stripper_handles_every_chunk_split(raw: str) -> None:
    for size in range(1, len(raw) + 1):
        stripper = tools._AnsiStripper()
        out = "".join(stripper.feed(raw[i : i + size]) for i in range(0, len(raw), size))
        assert out + stripper.feed("", final=True) == "abc"


def test_ansi_stripper_keeps_text_after_an_unterminated_sequence() -> None:
    stripper = tools._AnsiStripper()
    out = stripper.feed("\x1b]oops\nplain\n") + stripper.feed("more\n", final=True)
    assert out.endswith("oops\nplain\nmore\n")
    long = "\x1b]" + "x" * tools._ANSI_PARTIAL_LIMIT
    assert stripper.feed(long) == long


@pytest.mark.parametrize("stopped", [True, False])
def test_ended_command_keeps_text_after_an_unterminated_sequence(
    tmp_path: Path, stopped: bool
) -> None:
    stop = threading.Event()
    seen: list[str] = []

    def on_output(text: str) -> None:
        seen.append(text)
        if stopped:
            stop.set()

    code = "import os, time; os.write(1, b'ready \\x1b]oops'); time.sleep(30)"
    result = tools.run_user_command(
        _python(code), tmp_path, on_output=on_output, stop=stop, timeout=30 if stopped else 1
    )

    assert result.status == ("stopped" if stopped else "timed out")
    assert result.output == "".join(seen)
    assert result.output.startswith("ready ") and result.output.endswith("oops")


def test_ansi_stripper_removes_a_long_payload_split_across_reads() -> None:
    raw = "a\x1b]1337;File=:" + "A" * 20_000 + "\x07b"
    stripper = tools._AnsiStripper()
    chunks = [raw[i : i + tools._READ_CHUNK] for i in range(0, len(raw), tools._READ_CHUNK)]
    assert "".join(map(stripper.feed, chunks)) == "ab"


def test_shell_execute_sets_no_color_and_force_color_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    code = "import os; print(os.environ.get('NO_COLOR'), os.environ.get('FORCE_COLOR'))"

    result = _shell(_python(code))

    assert not isinstance(result, ToolFailure)
    assert result == "STDOUT:\n1 0\n\nReturn code: 0"


def test_recreate_only_after_observing_deletion(tmp_path):
    ctx = ToolContext(cwd=tmp_path)
    target = tmp_path / "module.py"
    target.write_text("original")
    read = '{"path":"module.py"}'
    write = '{"path":"module.py","content":"new"}'
    execute_tool("read_file", read, context=ctx)
    target.unlink()
    assert "changed since" in execute_tool("write_file", write, context=ctx)
    assert "not found" in execute_tool("read_file", read, context=ctx)
    assert "Successfully" in execute_tool("write_file", write, context=ctx)
    assert target.read_text() == "new"
    target.unlink()
    assert "not found" in execute_tool("read_file", read, context=ctx)
    target.write_text("restored")
    assert "changed since" in execute_tool("write_file", write, context=ctx)
    assert target.read_text() == "restored"


def test_write_does_not_replace_a_file_created_during_open(tmp_path, monkeypatch):
    target = tmp_path / "module.py"
    original_open = Path.open

    def restore_before_open(path, *args, **kwargs):
        if path == target:
            with original_open(path, "w") as f:
                f.write("restored")
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", restore_before_open)
        result = execute_tool(
            "write_file", '{"path":"module.py","content":"new"}', context=ToolContext(cwd=tmp_path)
        )
    assert isinstance(result, ToolFailure)
    assert target.read_text() == "restored"


@pytest.mark.parametrize("write_path", ["module.py", "sub/../module.py"])
@pytest.mark.parametrize("missing", [True, False])
def test_path_replaced_by_link_needs_reread(tmp_path, write_path, missing):
    ctx = ToolContext(cwd=tmp_path)
    (tmp_path / "sub").mkdir()
    read = '{"path":"module.py"}'
    write = json.dumps({"path": write_path, "content": "new"})
    target = tmp_path / "other.py"
    target.write_text("original")
    if missing:
        assert "not found" in execute_tool("read_file", read, context=ctx)
    else:
        (tmp_path / "module.py").write_text("first")
        assert "first" in execute_tool("read_file", read, context=ctx)
        (tmp_path / "module.py").unlink()
    (tmp_path / "module.py").symlink_to(target)
    assert "changed since" in execute_tool("write_file", write, context=ctx)
    assert target.read_text() == "original"
    assert "original" in execute_tool("read_file", read, context=ctx)
    assert "Successfully" in execute_tool("write_file", write, context=ctx)


def test_read_rechecks_scope_after_stat(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    target = root / "file"
    target.write_text("original")
    outside = tmp_path / "outside"
    outside.write_text("private")
    version = tools._version

    def swap(path):
        before = version(path)
        path.unlink()
        path.symlink_to(outside)
        return before

    monkeypatch.setattr(tools, "_version", swap)
    ctx = ToolContext(cwd=root, read_roots=(root,))
    result = execute_tool("read_file", '{"path":"file"}', context=ctx)
    assert isinstance(result, ToolFailure)
    assert "private" not in result


@pytest.mark.parametrize("operation", ["write_file", "edit_file"])
@pytest.mark.parametrize("when", ["after_stat", "during_diagnostics"])
def test_concurrent_replacement_never_becomes_a_trusted_version(
    tmp_path, monkeypatch, operation, when
):
    ctx = ToolContext(cwd=tmp_path)
    target = tmp_path / "module.py"
    target.write_text("original")
    replacement = tmp_path / "replacement"
    replacement.write_text("original-external")
    read = '{"path":"module.py"}'
    write = '{"path":"module.py","content":"new"}'
    edit = '{"path":"module.py","old_string":"original","new_string":"new"}'
    assert "original" in execute_tool("read_file", read, context=ctx)
    version = tools._version

    def swap_after_stat(path):
        before = version(path)
        if replacement.exists():
            replacement.replace(path)
        return before

    def swap_during_diagnostics(path, content, context):
        replacement.replace(path)

    with monkeypatch.context() as patch:
        if when == "after_stat":
            patch.setattr(tools, "_version", swap_after_stat)
        else:
            patch.setattr(tools, "_edit_diagnostics", swap_during_diagnostics)
        result = execute_tool(operation, edit if operation == "edit_file" else write, context=ctx)
    if when == "after_stat":
        assert isinstance(result, ToolFailure)
    assert target.read_text() == "original-external"
    assert "changed since" in execute_tool("write_file", write, context=ctx)
    assert target.read_text() == "original-external"
    assert "original-external" in execute_tool("read_file", read, context=ctx)
    assert "Successfully" in execute_tool("write_file", write, context=ctx)


def test_read_schema_and_continuation_use_inclusive_coordinates(tmp_path):
    read = next(
        t["function"] for t in tools.TOOL_DEFINITIONS if t["function"]["name"] == "read_file"
    )
    assert set(read["parameters"]["properties"]) == {"path", "start_line", "end_line"}
    path = tmp_path / "example.txt"
    path.write_text("first\nsecond\nthird\nfourth\n")
    args = {"path": str(path), "start_line": 2, "end_line": 3}
    result = execute_tool("read_file", json.dumps(args))
    assert "2| second\n3| third" in result and "start_line=4" in result
    assert result == execute_tool(
        "read_file", json.dumps({"path": str(path), "offset": 1, "limit": 2})
    )


@pytest.mark.parametrize("context_lines", [0, 1])
def test_optional_python_search_ranges(tmp_path, monkeypatch, context_lines):
    path = tmp_path / "example.py"
    source = "class A:\n    async def batch(self):\n        return 2\n\ndef other(): pass\n"
    path.write_bytes(source.replace("\n", "\r\n").encode())
    monkeypatch.delenv("DROVE_PYTHON_RANGES", raising=False)
    args = {"content_query": "batch", "context_lines": context_lines}
    plain = _search(path, **args)
    assert "start_line" not in plain
    monkeypatch.setenv("DROVE_PYTHON_RANGES", "1")
    assert "batch(self): [read_file start_line=2 end_line=3]" in _search(path, **args)
    assert "start_line" not in _search(path, content_query="return", context_lines=2)
    path.write_text(source + "invalid (")
    assert _search(path, **args) == plain
    path.write_text(source + "x = " + "-" * 200_000 + "1\n")
    assert _search(path, **args) == plain
    other = tmp_path / "example.txt"
    other.write_text(source)
    assert "start_line" not in _search(other, **args)


@pytest.mark.parametrize(
    ("text", "old", "new", "expected"),
    [
        ("  a\r\n       b", "a\n b", "x\n y", "  x\r\n   y"),
        ("\ta\n\t\tb\n", "a\n b\n", "x\n    y\n", "\tx\n\t\ty\n"),
        ("a  \na  \na  \n", "a\na\n", "x\n", "x\na  \n"),
        ("  a\n  a\n  a", "a\na", "x", "  x\n  a"),
    ],
)
def test_block_replacements_preserve_anchors_and_skip_overlaps(text, old, new, expected):
    from drove.tools_edit import apply_edits_to_text

    assert apply_edits_to_text(text, [(old, new, True)], "demo") == expected


def test_trimmed_anchors_require_a_unique_match_even_for_replace_all():
    from drove.tools_edit import _Refused, apply_edits_to_text

    with pytest.raises(_Refused, match=r"2 locations in demo \(lines 1, 3\)"):
        apply_edits_to_text("  a\n      b\n a\n   b", [("a\nb", "x", True)], "demo")
