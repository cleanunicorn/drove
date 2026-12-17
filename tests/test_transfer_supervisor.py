"""Stalled or dropped transfers are restarted in a fresh child process."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from drove.transfer_supervisor import Send, TransferStalled, Worker

# Child targets must be importable: the supervisor spawns a fresh interpreter.


def supervise(target: Callable[..., Any], args: tuple[Any, ...], **options: Any) -> Any:
    """Run one transfer in a worker of its own."""
    with Worker() as worker:
        return worker.run(target, args, **options)


def _attempt_number(marker: Path) -> int:
    count = int(marker.read_text()) + 1 if marker.exists() else 1
    marker.write_text(str(count))
    return count


def stalls_once(send: Send, marker: str) -> str:
    """First attempt sends some data, then hangs like a dead socket."""
    if _attempt_number(Path(marker)) == 1:
        send(1, True)
        time.sleep(600)
    send(2, True)
    return "done"


def hangs_forever(send: Send) -> None:
    send("hello", False)  # Not progress: must not keep the attempt alive.
    time.sleep(600)


def drops_connection_once(send: Send, marker: str) -> str:
    if _attempt_number(Path(marker)) == 1:
        raise ConnectionResetError("network changed")
    return "ok"


def refuses(send: Send) -> None:
    raise ValueError("bad repo")


def exits_abruptly(send: Send, marker: str) -> str:
    import os

    if _attempt_number(Path(marker)) == 1:
        os._exit(3)
    return "recovered"


def worker_pid(send: Send) -> int:
    import os

    print("stray output must not reach the protocol stream")
    send("tick", True)
    return os.getpid()


def transient(exc: BaseException) -> bool:
    return isinstance(exc, ConnectionError)


def test_stalled_attempt_is_killed_and_retried(tmp_path: Path) -> None:
    reports: list[object] = []
    retries: list[BaseException] = []
    result = supervise(
        stalls_once,
        (str(tmp_path / "n"),),
        on_report=reports.append,
        retryable=transient,
        on_retry=retries.append,
        stall_timeout=2,
        backoff=(),
    )
    assert result == "done"
    assert reports == [1, 2]
    assert [type(e) for e in retries] == [TransferStalled]


def test_gives_up_after_attempts_without_progress() -> None:
    reports: list[object] = []
    started = time.monotonic()
    with pytest.raises(TransferStalled):
        supervise(
            hangs_forever,
            (),
            on_report=reports.append,
            retryable=transient,
            stall_timeout=1,
            max_failures=2,
            backoff=(),
        )
    assert reports == ["hello", "hello"]
    assert time.monotonic() - started < 30


def test_transient_error_is_retried(tmp_path: Path) -> None:
    sleeps: list[float] = []
    result = supervise(
        drops_connection_once,
        (str(tmp_path / "n"),),
        on_report=lambda _: None,
        retryable=transient,
        stall_timeout=30,
        sleep=sleeps.append,
    )
    assert result == "ok"
    assert sleeps == [2]


def test_permanent_error_is_raised_without_retry() -> None:
    with pytest.raises(ValueError, match="bad repo"):
        supervise(refuses, (), on_report=lambda _: None, retryable=transient, stall_timeout=30)


def test_worker_crash_is_retried(tmp_path: Path) -> None:
    result = supervise(
        exits_abruptly,
        (str(tmp_path / "n"),),
        on_report=lambda _: None,
        retryable=transient,
        stall_timeout=30,
        backoff=(),
    )
    assert result == "recovered"


def orphan_parent(pid_file: str) -> None:
    """Run in a separate parent process: start a hanging transfer, then die abruptly."""
    import os
    import threading

    real_ensure = Worker._ensure

    def ensure(self: Worker):  # type: ignore[no-untyped-def]
        proc = real_ensure(self)
        Path(pid_file).write_text(str(proc.pid))
        threading.Timer(1.0, lambda: os._exit(9)).start()
        return proc

    Worker._ensure = ensure  # type: ignore[method-assign]
    supervise(hangs_forever, (), on_report=lambda _: None, retryable=transient, stall_timeout=60)


def test_worker_exits_when_parent_dies(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    pid_file = tmp_path / "child.pid"
    code = (
        "import sys; from tests.test_transfer_supervisor import orphan_parent; "
        "orphan_parent(sys.argv[1])"
    )
    subprocess.run([sys.executable, "-c", code, str(pid_file)], timeout=30, check=False)
    child = int(pid_file.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)
    os.kill(child, 9)
    pytest.fail("worker outlived its parent")


def test_one_worker_runs_every_file_of_a_download() -> None:
    reports: list[object] = []
    with Worker() as worker:
        first = worker.run(worker_pid, (), on_report=reports.append, retryable=transient)
        second = worker.run(worker_pid, (), on_report=reports.append, retryable=transient)
    assert first == second
    assert reports == ["tick", "tick"]


def test_worker_is_replaced_after_a_stall(tmp_path: Path) -> None:
    with Worker() as worker:
        before = worker.run(worker_pid, (), on_report=lambda _: None, retryable=transient)
        worker.run(
            stalls_once,
            (str(tmp_path / "n"),),
            on_report=lambda _: None,
            retryable=transient,
            stall_timeout=2,
            backoff=(),
        )
        after = worker.run(worker_pid, (), on_report=lambda _: None, retryable=transient)
    assert before != after


class _Unloadable:
    """Pickles fine in the parent but cannot be rebuilt in the worker."""

    def __reduce__(self):  # type: ignore[no-untyped-def]
        return (_refuse_load, ())


def _refuse_load() -> None:
    raise ImportError("target module is missing in the worker")


def test_job_that_cannot_load_reports_its_error_without_retries() -> None:
    sleeps: list[float] = []
    with Worker() as worker:
        with pytest.raises(ImportError, match="missing in the worker"):
            worker.run(
                worker_pid,
                (_Unloadable(),),
                on_report=lambda _: None,
                retryable=transient,
                sleep=sleeps.append,
            )
        # The worker survives and takes the next job.
        assert worker.run(worker_pid, (), on_report=lambda _: None, retryable=transient)
    assert sleeps == []
