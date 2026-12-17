"""Run blocking transfers in a child process and restart it when one stalls.

A network change (Wi-Fi to Ethernet, VPN up, laptop wake) can leave a
transfer waiting forever on a connection whose interface is gone: Xet's
native client blocks inside one call that Python cannot time out or cancel.
A thread cannot be stopped either, and an abandoned one keeps its file lock
and keeps writing the partial file.  A child process can be killed: its
locks and sockets go with it, and the next attempt resumes from the partial
file or Xet's chunk cache.

One :class:`Worker` runs a model's files one after another in the same child,
so the interpreter starts once per download, not once per file.  The child
reports progress over its stdout.  No progress for ``stall_timeout`` seconds
ends the attempt; transient failures and stalls are retried with backoff, and
the retry budget is restored whenever an attempt made progress, so a long
download survives any number of separate network changes.

Only the child's stdin and stdout pipes are used, so this works on every
platform Python supports.
"""

from __future__ import annotations

import os
import pickle
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import IO, Any

#: Seconds without progress before an attempt is treated as stalled.
DEFAULT_STALL_TIMEOUT = 60.0
STALL_TIMEOUT_ENV = "DROVE_DOWNLOAD_STALL_TIMEOUT"
#: Consecutive attempts without any progress before giving up.
DEFAULT_MAX_FAILURES = 6
DEFAULT_BACKOFF: tuple[float, ...] = (2, 5, 10, 20, 30)

#: ``send(payload, alive)``: forward ``payload`` to the parent; ``alive``
#: marks real progress, which resets the stall timer.
type Send = Callable[[Any, bool], None]
type Target = Callable[..., Any]
type Retryable = Callable[[BaseException], bool]
type _Job = tuple[Target, tuple[Any, ...], Retryable]


class TransferStalled(TimeoutError):
    """No progress arrived within the stall timeout."""


def stall_timeout_from_env() -> float:
    raw = os.environ.get(STALL_TIMEOUT_ENV, "")
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_STALL_TIMEOUT
    return value if value > 0 else DEFAULT_STALL_TIMEOUT


@dataclass
class _Outcome:
    done: bool
    value: Any = None
    error: BaseException | None = None
    retryable: bool = False
    progressed: bool = False


def _portable(exc: BaseException) -> BaseException:
    """Return ``exc`` if it survives pickling, else a RuntimeError with its text."""
    try:
        pickle.loads(pickle.dumps(exc))
    except Exception:
        return RuntimeError(f"{type(exc).__name__}: {exc}")
    return exc


_LENGTH = struct.Struct(">Q")


def _write_frame(stream: IO[bytes], obj: Any) -> None:
    """Write one length-prefixed pickle, so a reader can skip a frame it cannot load."""
    data = pickle.dumps(obj)
    stream.write(_LENGTH.pack(len(data)) + data)
    stream.flush()


def _read_exact(stream: IO[bytes], size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError
    return data


def _read_frame(stream: IO[bytes]) -> bytes:
    """Return one frame's pickle bytes; raises EOFError at end of stream."""
    (size,) = _LENGTH.unpack(_read_exact(stream, _LENGTH.size))
    return _read_exact(stream, size)


def _child_main() -> None:
    """Child entry point: run jobs read from stdin, report on the original stdout."""
    # The parent owns Ctrl-C: it stops this process and reports the interrupt.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Keep the protocol stream private; stray prints go to stderr instead.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    stdin = sys.stdin.buffer
    sys.path[:] = pickle.loads(_read_frame(stdin))
    jobs: queue.Queue[_Job] = queue.Queue()

    lock = threading.Lock()

    def emit(message: tuple[Any, ...]) -> None:
        with lock:
            _write_frame(out, message)

    def read_jobs() -> None:
        # The parent holds stdin open while it lives: end of input means it
        # finished or died, and an orphan would keep the file lock and write on.
        while True:
            try:
                frame = _read_frame(stdin)
            except EOFError, OSError:
                os._exit(0)
            try:
                job = pickle.loads(frame)
            except Exception as exc:
                # The job cannot be loaded here (e.g. its target fails to import):
                # answer it with the real error instead of a silent exit.
                emit(("error", _portable(exc), False))
                continue
            jobs.put(job)

    threading.Thread(target=read_jobs, daemon=True).start()

    def send(payload: Any, alive: bool) -> None:
        emit(("report", payload, alive))

    while True:
        target, args, retryable = jobs.get()
        try:
            result = target(send, *args)
        except BaseException as exc:  # noqa: BLE001 - every failure is reported to the parent
            try:
                can_retry = retryable(exc)
            except Exception:
                can_retry = False
            emit(("error", _portable(exc), can_retry))
        else:
            emit(("done", result))


_CHILD_CODE = "from drove.transfer_supervisor import _child_main; _child_main()"


def _read_messages(stream: IO[bytes], inbox: queue.Queue[tuple[Any, ...] | None]) -> None:
    while True:
        try:
            frame = _read_frame(stream)
        except Exception:
            inbox.put(None)  # The child exited.
            return
        try:
            inbox.put(pickle.loads(frame))
        except Exception as exc:
            # A result or error this process cannot rebuild still settles the job.
            inbox.put(("error", RuntimeError(f"unreadable worker reply: {exc}"), False))


class Worker:
    """A child interpreter that runs transfers one at a time.

    It starts on first use and is replaced after a stall or crash.  Use it as
    a context manager so the child is stopped when the download ends.
    """

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._inbox: queue.Queue[tuple[Any, ...] | None] = queue.Queue()

    def __enter__(self) -> Worker:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Stop the child: an idle one exits on end of input, a busy one is killed."""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()

    def _kill(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
        self.close()

    def _ensure(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()
        # A plain interpreter, not multiprocessing: spawn would re-run the
        # caller's __main__, and fork is unsafe once Rich and Hub threads run.
        proc = subprocess.Popen(
            [sys.executable, "-c", _CHILD_CODE], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        assert proc.stdin is not None and proc.stdout is not None
        self._proc = proc
        self._inbox = queue.Queue()
        threading.Thread(
            target=_read_messages, args=(proc.stdout, self._inbox), daemon=True
        ).start()
        _write_frame(proc.stdin, sys.path)
        return proc

    def _attempt(
        self,
        job: _Job,
        on_report: Callable[[Any], None],
        stall_timeout: float,
        clock: Callable[[], float],
    ) -> _Outcome:
        settled = False
        progressed = False
        try:
            try:
                proc = self._ensure()
                assert proc.stdin is not None
                _write_frame(proc.stdin, job)
            except OSError as exc:
                return _Outcome(
                    False, error=RuntimeError(f"download worker failed: {exc}"), retryable=True
                )
            inbox = self._inbox
            deadline = clock() + stall_timeout
            while True:
                remaining = deadline - clock()
                if remaining <= 0:
                    return _Outcome(
                        False,
                        error=TransferStalled(f"no data received for {stall_timeout:g}s"),
                        retryable=True,
                        progressed=progressed,
                    )
                try:
                    message = inbox.get(timeout=min(remaining, 1.0))
                except queue.Empty:
                    continue
                if message is None:
                    code = proc.wait()
                    return _Outcome(
                        False,
                        error=RuntimeError(f"download worker exited with code {code}"),
                        retryable=True,
                        progressed=progressed,
                    )
                kind = message[0]
                if kind == "report":
                    _, payload, alive = message
                    if alive:
                        progressed = True
                        deadline = clock() + stall_timeout
                    on_report(payload)
                elif kind == "done":
                    settled = True
                    return _Outcome(True, value=message[1])
                else:
                    settled = True
                    _, error, can_retry = message
                    return _Outcome(False, error=error, retryable=can_retry, progressed=progressed)
        finally:
            if not settled:
                # Stalled, crashed or interrupted mid-transfer: never reuse it.
                self._kill()

    def run(
        self,
        target: Target,
        args: tuple[Any, ...],
        *,
        on_report: Callable[[Any], None],
        retryable: Retryable,
        on_retry: Callable[[BaseException], None] | None = None,
        stall_timeout: float | None = None,
        max_failures: int = DEFAULT_MAX_FAILURES,
        backoff: Sequence[float] = DEFAULT_BACKOFF,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Any:
        """Call ``target(send, *args)`` in the child and return its result.

        ``target`` and ``retryable`` must be importable module-level functions
        (the child is a fresh interpreter).  Reports reach ``on_report`` here.
        Raises the child's error when it is not retryable, or the last error
        after ``max_failures`` consecutive attempts without progress.
        """
        timeout = stall_timeout if stall_timeout is not None else stall_timeout_from_env()
        failures = 0
        while True:
            outcome = self._attempt((target, args, retryable), on_report, timeout, clock)
            if outcome.done:
                return outcome.value
            assert outcome.error is not None
            failures = 1 if outcome.progressed else failures + 1
            if not outcome.retryable or failures >= max_failures:
                raise outcome.error
            if on_retry is not None:
                on_retry(outcome.error)
            if backoff:
                sleep(backoff[min(failures - 1, len(backoff) - 1)])
