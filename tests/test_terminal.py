"""Private Bash session boundaries, independent of the Go build."""

import asyncio
import json
import os
import termios
import threading

import psutil
import pytest

from drove.tools import TOOL_DEFINITIONS, ToolFailure, execute_tool
from drove.tui.terminal import ChatShell, TerminalSession


@pytest.mark.parametrize(
    "extra",
    [
        {"terminal": "unknown"},
        {"background": True},
        {"workdir": "."},
        {"command": "echo x\x00echo y"},
        {"terminal": "reuse"},  # No session yet.
    ],
)
def test_invalid_terminal_calls_never_fall_back_to_ordinary_shell(extra, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shell = ChatShell(lambda *args: None)
    shell.supported = True
    args = json.dumps({"command": "touch unexpected", "terminal": "handoff", **extra})
    assert isinstance(shell.parse(args), ToolFailure)
    assert isinstance(execute_tool("shell_execute", args), ToolFailure)
    assert not (tmp_path / "unexpected").exists()
    assert "terminal" not in next(
        t["function"]["parameters"]["properties"]
        for t in TOOL_DEFINITIONS
        if t["function"]["name"] == "shell_execute"
    )


async def test_private_shell_reuse_isolates_late_output_and_closes_jobs(tmp_path):
    session = TerminalSession(tmp_path)
    try:
        # Synchronize delayed output with the second command, even on slow CI.
        code, result = await session.reuse(
            "(while [ ! -f go ]; do sleep 0.01; done; echo delayed) & echo first", 5
        )
        assert (code, result) == (0, "first\n")
        code, result = await session.reuse(
            "touch go; wait; printf '\\033[31msecond\\033[0m\\n' >&2; false", 5
        )
        assert (code, result) == (1, "second\n")
        code, result = await session.reuse("sleep 30 & echo $!", 5)
        child = psutil.Process(int(result))
    finally:
        session.close()
    await asyncio.to_thread(child.wait, timeout=5)


async def test_reuse_large_output_preserves_start_and_end(tmp_path):
    session = TerminalSession(tmp_path)
    try:
        code, result = await session.reuse("printf 'first%0500000dlast' 2", 5)
        assert code == 0 and result.startswith("first") and result.endswith("last")
        assert len(result) < 100000
    finally:
        session.close()


@pytest.mark.parametrize("cancel", [True, False], ids=["cancel", "resume"])
async def test_handoff_with_stalled_outer_terminal(tmp_path, monkeypatch, cancel):
    session = TerminalSession(tmp_path)
    master, slave = os.openpty()
    blocked = asyncio.Event()
    write = os.write

    def observe_write(fd, data):
        try:
            return write(fd, data)
        except BlockingIOError:
            if fd == slave:
                blocked.set()
            raise

    with os.fdopen(master, "rb", buffering=0) as reader:
        monkeypatch.setattr(os, "write", observe_write)
        original = termios.tcgetattr(slave)
        os.set_blocking(master, False)
        # A blocking terminal used to freeze cancellation. A nonblocking one
        # lost output on partial writes. Exercise both initial settings.
        os.set_blocking(slave, cancel)
        task = asyncio.create_task(session.handoff("printf 'BEGIN%0262144dEND' 1", slave, slave))
        # A synchronous write can also freeze asyncio's timeout. Hanging up
        # the outer terminal from a separate thread frees that write on failure.
        watchdog = threading.Timer(5, reader.close)
        watchdog.start()
        try:
            async with asyncio.timeout(4):
                # Leave the outer PTY unread until its output queue fills.
                await blocked.wait()
                if cancel:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    output = bytearray()
                    while b"drove$ " not in output:
                        if chunk := reader.read(65536):
                            output.extend(chunk)
                        else:
                            await asyncio.sleep(0.005)
                    assert b"BEGIN" + b"0" * 262143 + b"1END" in output
                    os.write(master, b"\x1d")
                    assert await task == 0
                assert not reader.closed
                assert os.get_blocking(slave) is cancel
                assert termios.tcgetattr(slave) == original
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            watchdog.cancel()
            watchdog.join()
            session.close()
            os.close(slave)
