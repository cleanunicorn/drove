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
from unittest.mock import Mock

import httpx
import psutil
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
    assert result.startswith("Error: command timed out after 1 seconds and was killed.\n")
    assert "Output so far" not in result
    assert time.monotonic() - started < 5


def test_timeout_says_what_hung_and_that_the_output_is_incomplete() -> None:
    result = _shell("echo built; sh -c 'sleep 41; :'; echo tested", timeout=1)

    # The process that hangs, not the shells waiting for it.
    assert re.search(r"\nStill running then: sleep 41 \(for \d+s\)\. ", result)
    assert re.search(r"Its last output was \ds before\.\n", result)
    assert "output is incomplete" in result
    assert result.endswith("\nOutput so far:\nbuilt\n")


def test_timeout_names_every_end_of_a_pipeline_up_to_a_limit() -> None:
    result = _shell("sleep 41 | cat", timeout=1)
    assert re.search(r"Still running then: sleep 41 \(for \d+s\), cat \(", result)
    assert "It has printed nothing." in result

    result = _shell("for i in 1 2 3 4 5; do sleep 41 & done; wait", timeout=1)
    assert result.count("sleep 41") == 3 and " and 2 more. " in result


def test_timeout_names_the_shell_when_nothing_else_runs() -> None:
    result = _shell("while :; do :; done", timeout=1)
    assert "Still running then: the shell itself (for " in result


@pytest.mark.parametrize("ended", [{"return_value": []}, {"side_effect": psutil.NoSuchProcess(2)}])
def test_a_process_that_ends_while_it_is_looked_at_leaves_its_parent(monkeypatch, ended) -> None:
    now = time.time()
    shell = Mock(**{"ppid.return_value": 0, "create_time.return_value": now})
    shell.cmdline.return_value = ["bash", "-c", "loop"]
    child = Mock(**{"ppid.return_value": 1, "create_time.return_value": now})
    child.cmdline.configure_mock(**ended)
    monkeypatch.setattr(tools, "_command_processes", lambda leader: {1: shell, 2: child})
    assert tools._innermost_processes(1, "loop") == "the shell itself (for 0s)"


@pytest.mark.skipif(not shutil.which("setsid"), reason="needs setsid")
def test_timeout_says_when_only_a_detached_process_can_hold_the_output(tmp_path: Path) -> None:
    detached = "setsid sh -c 'echo $$ > pid; exec sleep 5'"
    try:
        result = _run_in(tmp_path, f"{detached} & until [ -s pid ]; do sleep 0.01; done", timeout=1)
        assert "no process of the command itself, so one that detached from it" in result
    finally:
        _kill_if_alive(_read_pid(tmp_path / "pid"))


def test_reported_command_lines_are_short_and_hide_expanded_secrets(monkeypatch) -> None:
    monkeypatch.setenv("SERVICE_TOKEN", "hunter2-hunter2")
    line = tools._short_command_line(
        ["curl", "-H", "Authorization: hunter2-hunter2", "a\nb\x1b[31m", "\udcff", "x" * 500]
    )
    assert line.startswith("curl -H Authorization: $SERVICE_TOKEN a b ? xxx")
    assert len(line) == tools._PROCESS_LINE_CHARS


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


def test_background_shell_still_returns_a_task_id_immediately() -> None:
    started = time.monotonic()
    reply = execute_tool("shell_execute", json.dumps({"command": "sleep 2", "background": True}))

    assert reply.startswith("Started background task with ID: ")
    assert time.monotonic() - started < 1


# ── Output cap on every tool (AC1) ──────────────────────────────────────────────


@pytest.fixture
def no_background_tasks():
    tools._background_tasks.clear()
    yield tools._background_tasks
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
        ("10", 10),
        ("2.5", 2.5),
        ("1e9", 600),
        ("10s", 30),
        ("nan", 30),
        ("inf", 30),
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

    def spy(command, timeout, *args, **kwargs):
        seen.append(timeout)
        return real(command, timeout, *args, **kwargs)

    monkeypatch.setattr(tools, "_run_streaming", spy)
    execute_tool("shell_execute", json.dumps({"command": "true", "timeout": None}))
    execute_tool("shell_execute", json.dumps({"command": "true"}))

    assert seen == [30, 30]


@pytest.mark.parametrize(
    ("value", "expected"), [(None, 600), ("10", 10), ("soon", 600), (0, 1), (45, 45), (9999, 3600)]
)
def test_background_commands_get_a_longer_timeout(
    monkeypatch, no_background_tasks, value: object, expected: float
) -> None:
    seen: list[float] = []

    def spy(command, timeout, *args, **kwargs):
        seen.append(timeout)
        return "", "", 0

    monkeypatch.setattr(tools, "_run_streaming", spy)
    args = {"command": "true", "background": True, "timeout": value}
    task_id = _start(args)
    execute_tool("check_background_task", json.dumps({"task_id": task_id, "wait": 5}))

    assert seen == [expected]
    assert shell_details(json.dumps(args)) == f"background · timeout {expected}s"


def _start(args: dict) -> str:
    return execute_tool("shell_execute", json.dumps(args)).rsplit(" ", 1)[-1]


def test_waiting_for_a_background_task_returns_when_it_ends(no_background_tasks) -> None:
    task_id = _start({"command": "sleep 0.3; echo built", "background": True})
    started = time.monotonic()
    result = execute_tool("check_background_task", json.dumps({"task_id": task_id, "wait": 30}))

    assert "status: finished" in result and "built" in result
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


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_shell_runs_bash_syntax() -> None:
    result = _shell("cat <(echo sub); x=abc; echo ${x//b/-}")
    assert result == "STDOUT:\nsub\na-c\n\nReturn code: 0"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_shell_does_not_source_bash_env(monkeypatch, tmp_path) -> None:
    startup = tmp_path / "env.sh"
    startup.write_text("echo sourced\n")
    monkeypatch.setenv("BASH_ENV", str(startup))
    assert _shell("echo ok") == "STDOUT:\nok\n\nReturn code: 0"


def test_shell_falls_back_to_sh_and_works_without_stdbuf(monkeypatch) -> None:
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    assert _shell("echo ok") == "STDOUT:\nok\n\nReturn code: 0"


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

        assert result.startswith("Error: command timed out after 1 seconds")
        assert _wait_gone(pid)
    finally:
        _kill_if_alive(pid)


def _read_pid(path: Path, seconds: float = 5) -> int:
    deadline = time.monotonic() + seconds
    while not path.exists() or not path.read_text().strip():
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return int(path.read_text())


def _stop_once(path: Path) -> threading.Event:
    """An event that stops a command as soon as it wrote its process ID to *path*."""
    stop = threading.Event()
    threading.Thread(target=lambda: (_read_pid(path), stop.set()), daemon=True).start()
    return stop


def _stopped_shell(command: str, pid_file: Path) -> str:
    context = ToolContext(cwd=pid_file.parent, stop=_stop_once(pid_file))
    return execute_tool("shell_execute", json.dumps({"command": command}), context=context)


def test_an_ended_command_can_clean_up_first(tmp_path: Path) -> None:
    # Its last words exceed a pipe's buffer, so it can only exit while they are being read.
    cleanup = "head -c 300000 /dev/zero | tr '\\0' x; echo; echo bye; touch cleaned; exit"
    started = time.monotonic()
    result = _stopped_shell(
        f'trap "{cleanup}" TERM; echo $$ > pid; while :; do sleep 0.02; done', tmp_path / "pid"
    )

    assert isinstance(result, tools.ToolStopped)
    assert (tmp_path / "cleaned").exists()
    assert "xxxx" in result
    assert time.monotonic() - started < tools._STOP_GRACE_SECONDS  # not longer than needed


def test_the_last_words_of_an_ended_command_are_kept(tmp_path: Path) -> None:
    # It writes them in one go and exits, so most are still in the pipe once it is gone.
    code = (
        "import os, pathlib, signal, time\n"
        "last = lambda *_: (os.write(1, b'x' * 60000 + b'\\nbye\\n'), os._exit(0))\n"
        "signal.signal(signal.SIGTERM, last)\n"
        "pathlib.Path('pid').write_text(str(os.getpid()))\n"
        "while True: time.sleep(1)"
    )
    chunks: list[str] = []

    def slow_reader(text: str) -> None:
        chunks.append(text)
        time.sleep(0.005)

    with pytest.raises(tools.CommandStopped):
        tools._run_streaming(
            f"exec {_python(code)}", 5, slow_reader, tmp_path, _stop_once(tmp_path / "pid")
        )
    assert "".join(chunks) == "x" * 60000 + "\nbye\n"


def test_what_ignores_the_request_to_end_is_killed_after_the_grace(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(tools, "_STOP_GRACE_SECONDS", 0.2)
    result = _stopped_shell(
        "trap '' TERM; echo $$ > pid; while :; do sleep 0.02; done", tmp_path / "pid"
    )

    assert isinstance(result, tools.ToolStopped)
    assert not _alive(_read_pid(tmp_path / "pid"))


@pytest.mark.skipif(
    not (shutil.which("timeout") and shutil.which("setsid")), reason="needs timeout and setsid"
)
@pytest.mark.parametrize("trap", ["", "trap '' TERM; "])
def test_ending_a_command_reaches_children_outside_its_process_group(
    tmp_path: Path, monkeypatch, trap: str
) -> None:
    monkeypatch.setattr(tools, "_STOP_GRACE_SECONDS", 0.2)
    (tmp_path / "child.sh").write_text(f"{trap}echo $$ > $1; while :; do sleep 0.02; done")
    pids: list[int] = []
    try:
        result = _stopped_shell(
            "setsid sh child.sh detached & while [ ! -s detached ]; do sleep 0.02; done;"
            " timeout 60 sh child.sh pid",
            tmp_path / "pid",
        )
        pids = [_read_pid(tmp_path / name) for name in ("detached", "pid")]
        assert isinstance(result, tools.ToolStopped)
        assert not any(map(_alive, pids))
    finally:
        for pid in pids:
            _kill_if_alive(pid)


@pytest.mark.skipif(sys.platform != "linux", reason="a script has its own process name on Linux")
def test_killing_a_container_client_warns_about_its_container(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tools, "_STOP_GRACE_SECONDS", 0.2)
    client = tmp_path / "docker"
    client.write_text("#!/bin/sh\ntrap '' TERM\necho $$ > pid\nwhile :; do sleep 0.02; done\n")
    client.chmod(0o755)

    result = _stopped_shell("./docker run --rm image; :", tmp_path / "pid")
    assert "Its container may still be running: check `docker ps`." in result
    result = _shell(f"cd {tmp_path}; ./docker run --rm image", timeout=1)
    assert "was killed. Its container may still be running: check `docker ps`.\n" in result

    # One that passes the signal on and exits has stopped its container.
    client.write_text("#!/bin/sh\necho $$ > pid\nexec sleep 30\n")
    (tmp_path / "pid").unlink()
    assert "container" not in _stopped_shell("./docker run --rm image; :", tmp_path / "pid")


def test_a_stopped_command_does_not_start(tmp_path: Path) -> None:
    stop = threading.Event()
    stop.set()
    context = ToolContext(cwd=tmp_path, stop=stop)
    result = execute_tool("shell_execute", '{"command": "touch started"}', context=context)
    assert isinstance(result, tools.ToolStopped)
    assert not (tmp_path / "started").exists()


def test_waiting_for_stopped_background_tasks_sees_them_killed(
    no_background_tasks, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(tools, "_STOP_GRACE_SECONDS", 0.3)
    pid_file = tmp_path / "pid"
    command = f"trap '' TERM; echo $$ > {pid_file}; while :; do sleep 0.02; done"
    task_id = _start({"command": command, "background": True})
    pid = _read_pid(pid_file)

    assert tools.stop_background_tasks() == 1
    assert _alive(pid)  # it gets its grace, and nobody waits for that
    assert tools.stop_background_tasks(wait=True) == 0  # it was already stopping
    assert not _alive(pid)
    assert "status: stopped" in execute_tool("check_background_task", _task(task_id))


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
    assert "timed out after 1 seconds and was killed" in status
    assert "Still running then: sleep 30 (for " in status
    assert "output is incomplete" in status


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
    assert isinstance(refused, tools.ToolBusy)
    assert "already running" in refused


def test_the_model_can_stop_a_task_of_its_own_session(tmp_path, no_background_tasks) -> None:
    mine, other = ToolContext(cwd=tmp_path, background_owner="a"), ToolContext(background_owner="b")
    start = json.dumps({"command": "echo $$ > pid; echo early; sleep 41", "background": True})
    task_id = tools.launched_task(execute_tool("shell_execute", start, context=mine))
    stop = json.dumps({"task_id": task_id, "stop": True})
    pid = _read_pid(tmp_path / "pid")
    try:
        denied = execute_tool("check_background_task", stop, context=other)
        assert isinstance(denied, ToolFailure) and "not found" in denied
        assert task_id in tools.running_background_tasks()

        result = execute_tool("check_background_task", stop, context=mine)
        assert not isinstance(result, ToolFailure)
        assert "status: stopped" in result and "Output:\nearly\n" in result
        assert "you stopped the command" in result  # not the user
        assert not _alive(pid)
        assert execute_tool("check_background_task", stop, context=mine) == result
    finally:
        tools.stop_background_tasks(wait=True)


def test_stopping_an_ended_task_returns_its_result(no_background_tasks) -> None:
    task_id = _start({"command": "echo built", "background": True})
    assert "status: finished" in _wait_for(task_id)
    result = execute_tool("check_background_task", json.dumps({"task_id": task_id, "stop": True}))
    assert "status: finished" in result and "Return code: 0" in result


def test_plan_mode_can_read_a_background_task_but_not_stop_it() -> None:
    def blocked(**args: object) -> bool:
        return tools.blocked_in_plan_mode("check_background_task", json.dumps(args))

    assert not blocked(task_id="x", wait=30) and not blocked(task_id="x", stop=False)
    assert blocked(task_id="x", stop=True)
    assert tools.blocked_in_plan_mode("shell_execute", "{}")
    assert not tools.blocked_in_plan_mode("read_file", "{}")


def test_a_task_that_is_stopping_does_not_hold_its_slot(monkeypatch, no_background_tasks) -> None:
    monkeypatch.setattr(tools, "_STOP_GRACE_SECONDS", 0.5)
    stubborn = {"command": "trap '' TERM; while :; do sleep 0.02; done", "background": True}
    for _ in range(tools._MAX_BACKGROUND_RUNNING):
        _start(stubborn)
    try:
        tools.stop_background_tasks()
        assert _start({"command": "true", "background": True}) in no_background_tasks
    finally:
        tools.stop_background_tasks(wait=True)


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


def test_a_result_can_be_read_for_an_hour(no_background_tasks) -> None:
    ended = time.monotonic() - 3590
    task = {"command": "true", "status": "finished", "output": "", "note": "", "error": ""}
    no_background_tasks["old"] = {**task, "started": ended, "finished_at": ended}
    assert "status: finished" in execute_tool("check_background_task", _task("old"))


# ── Hand-over of long foreground commands ───────────────────────────────────────

_UNTIL_GO = "while [ ! -e go ]; do sleep 0.02; done"


@pytest.fixture
def quick_hand_over(monkeypatch, no_background_tasks):
    monkeypatch.setattr(tools, "_HAND_OVER_SECONDS", 0.5)
    yield no_background_tasks
    tools.stop_background_tasks(wait=True)


def _run_in(cwd: Path, command: str, timeout: float = 30, on_output=None, stop=None) -> str:
    args = json.dumps({"command": command, "timeout": timeout})
    return execute_tool("shell_execute", args, on_output, context=ToolContext(cwd=cwd, stop=stop))


def _wait_for(task_id: str | None) -> str:
    assert task_id is not None
    return execute_tool("check_background_task", json.dumps({"task_id": task_id, "wait": 10}))


def test_a_long_foreground_command_moves_to_the_background(tmp_path, quick_hand_over) -> None:
    live: list[str] = []
    reply = _run_in(tmp_path, f"echo step 1; {_UNTIL_GO}; echo step 2; exit 3", 30, live.append)

    task_id = tools.launched_task(reply)
    assert task_id in quick_hand_over and not isinstance(reply, ToolFailure)
    assert "STILL RUNNING" in reply and "timeout of 30 seconds still applies" in reply
    assert re.search(r"Running now: .+ \(for \d+s\)\. Its last output was \ds ago\.\n", reply)
    assert reply.endswith("Latest output:\nstep 1\n")
    assert "Return code" not in reply
    assert "status: running" in execute_tool("check_background_task", _task(task_id))

    (tmp_path / "go").touch()
    result = _wait_for(task_id)
    assert "status: finished" in result
    assert "Output:\nstep 1\nstep 2\n" in result and result.endswith("Return code: 3\n")
    assert "".join(live) == "step 1\n"  # the call was over, and so was its live output


def test_a_handed_over_command_keeps_its_whole_output(tmp_path, quick_hand_over) -> None:
    lines = "seq -f 'line %g' {} {}"
    reply = _run_in(
        tmp_path, f"{lines.format(1, 3000)}; {_UNTIL_GO}; {lines.format(3001, 6000)}; exit 0"
    )
    assert _within_cap(reply) and "line 3000\n" in reply
    (tmp_path / "go").touch()
    result = _wait_for(tools.launched_task(reply))

    assert TRUNCATION_NOTICE in result and "Return code: 0" in result
    log = Path(re.search(r"\[Full log: (.+)\]", result)[1])
    try:
        assert log.read_text() == "".join(f"line {i}\n" for i in range(1, 6001))
    finally:
        log.unlink()


def test_a_handed_over_command_keeps_its_deadline(tmp_path, quick_hand_over) -> None:
    started = time.monotonic()
    reply = _run_in(tmp_path, "echo early; sleep 41", timeout=1)
    result = _wait_for(tools.launched_task(reply))

    assert "status: timed out" in result
    assert "Error: command timed out after 1 seconds and was killed" in result
    assert "Still running then: sleep 41" in result and "Output:\nearly\n" in result
    assert 1 <= time.monotonic() - started < 4


def test_a_long_command_stays_when_every_slot_is_busy(tmp_path, quick_hand_over) -> None:
    for _ in range(tools._MAX_BACKGROUND_RUNNING):
        _start({"command": "sleep 41", "background": True})

    assert _run_in(tmp_path, "sleep 0.6; echo done") == "STDOUT:\ndone\n\nReturn code: 0"
    result = _run_in(tmp_path, "sleep 42", timeout=1)
    assert isinstance(result, ToolFailure)
    assert result.startswith("Error: command timed out after 1 seconds")


def test_a_command_with_a_short_timeout_is_never_handed_over(
    tmp_path, monkeypatch, quick_hand_over
) -> None:
    monkeypatch.setattr(tools, "_HAND_OVER_SECONDS", 1.0)
    result = _run_in(tmp_path, "sleep 41", timeout=1)
    assert result.startswith("Error: command timed out after 1 seconds")
    assert not quick_hand_over


def test_a_command_the_user_typed_is_never_handed_over(tmp_path, quick_hand_over) -> None:
    result = tools.run_user_command("sleep 0.6; echo done", tmp_path)
    assert (result.status, result.output) == ("exited", "done\n")
    assert not quick_hand_over


def test_a_long_timeout_does_not_change_the_result_of_a_quick_command(tmp_path) -> None:
    result = _run_in(tmp_path, "echo out; echo err >&2; exit 3", timeout=300)
    assert isinstance(result, ToolFailure)
    assert result == "STDOUT:\nout\n\nSTDERR:\nerr\n\nReturn code: 3"


def test_stopping_reaches_a_command_before_and_just_after_its_hand_over(
    tmp_path, quick_hand_over
) -> None:
    early = _run_in(tmp_path, "echo $$ > pid; sleep 41", stop=_stop_once(tmp_path / "pid"))
    assert isinstance(early, tools.ToolStopped)

    # The client may only learn of the hand-over after it asked the call to stop.
    stop = threading.Event()
    task_id = tools.launched_task(_run_in(tmp_path, "sleep 41", stop=stop))
    stop.set()
    assert "status: stopped" in _wait_for(task_id)


@pytest.mark.parametrize(
    ("command", "end", "blocked"),
    [
        ("sleep 41", {"stop": True}, True),
        ("sleep 0.3; exit 1", {"wait": 5}, True),
        ("sleep 0.3", {"wait": 5}, False),
    ],
)
def test_the_same_failure_is_not_handed_over_forever(
    tmp_path, monkeypatch, quick_hand_over, command: str, end: dict, blocked: bool
) -> None:
    monkeypatch.setattr(tools, "_HAND_OVER_SECONDS", 0.1)
    guard = tools.ToolLoopGuard()

    def call(name: str, arguments: str) -> str:
        assert guard.check(name, arguments) is None
        result = execute_tool(name, arguments, context=ToolContext(cwd=tmp_path))
        guard.record(name, arguments, failed=isinstance(result, ToolFailure), result=result)
        return result

    command = json.dumps({"command": command, "timeout": 30})
    for _ in range(guard.MAX_IDENTICAL_FAILURES):
        task_id = tools.launched_task(call("shell_execute", command))
        call("check_background_task", _task(task_id))  # it still runs, which decides nothing
        call("check_background_task", json.dumps({"task_id": task_id, **end}))
    assert (guard.check("shell_execute", command) is not None) == blocked


def test_the_description_states_the_hand_over_time() -> None:
    shell = next(
        d["function"] for d in tools.TOOL_DEFINITIONS if d["function"]["name"] == "shell_execute"
    )
    assert f"after {tools._HAND_OVER_SECONDS:g} seconds moves" in shell["description"]


def test_the_approval_says_that_a_long_command_moves_to_the_background() -> None:
    def details(**args: object) -> str:
        return shell_details(json.dumps({"command": "make", **args}), before=True)

    assert details(timeout=300) == ("foreground · timeout 300s · moves to the background after 60s")
    assert details(timeout=60) == "foreground · timeout 60s"
    assert details(timeout=300, background=True) == "background · timeout 300s"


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
    assert first.endswith("[more lines: showing 1-200 of 500; continue with offset=200]")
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
    assert tool_result.startswith("Error: command timed out after 1 seconds")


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
    for _ in range(2):  # repeating a whole-file write never gets past the check
        assert "Use read_file again" in execute_tool("write_file", read, context=ctx)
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


def test_stale_edit_shows_the_current_text_and_can_be_retried(tmp_path):
    ctx = ToolContext(cwd=tmp_path)
    target = tmp_path / "module.py"
    target.write_text("x = 1\n")
    edit = '{"path":"module.py","old_string":"x = 1","new_string":"x = 2"}'
    execute_tool("read_file", '{"path":"module.py"}', context=ctx)
    target.write_text("x = 1\ny = 3\n")

    refused = execute_tool("edit_file", edit, context=ctx)
    assert isinstance(refused, ToolFailure)
    assert "Nothing was written" in refused and "2| y = 3" in refused
    assert target.read_text() == "x = 1\ny = 3\n"
    assert "Successfully" in execute_tool("edit_file", edit, context=ctx)
    assert target.read_text() == "x = 2\ny = 3\n"

    # A file too long to show whole still has to be read.
    target.write_text("x = 1\n" + "y = 3\n" * 300)
    for _ in range(2):
        assert "Use read_file again" in execute_tool("edit_file", edit, context=ctx)


def test_stale_edit_never_blames_the_path_when_reading_it_was_not_approved(tmp_path):
    """Remote endpoints approve an edit by itself, without any directory open for reading."""
    ctx = ToolContext(cwd=tmp_path)
    target = tmp_path / "module.py"
    target.write_text("x = 1\n")
    execute_tool("read_file", '{"path":"module.py"}', context=ctx)
    target.write_text("x = 1\ny = 3\n")
    ctx.read_roots = ()
    edit = '{"path":"module.py","old_string":"x = 1","new_string":"x = 2"}'
    refused = execute_tool("edit_file", edit, context=ctx)
    assert isinstance(refused, ToolFailure)
    assert "changed since the last read" in refused and "Use read_file again" in refused
    assert "approved directories" not in refused and "y = 3" not in refused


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
    assert "[more lines: showing 1-200 of 201; continue with offset=200]" in res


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
    assert result.startswith("Error: command timed out after 1 seconds")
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
