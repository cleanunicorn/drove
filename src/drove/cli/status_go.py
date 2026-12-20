"""Experimental Go status client dispatch for `drove server status` only."""

from __future__ import annotations

import io
import os
import re
import selectors
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import typer
from rich.console import Console

from drove.cli.output import console, warning
from drove.helper_binary import HelperBinaryError, resolve_helper_binary

_TIMEOUT = 10.0
_MAX_OUTPUT = 4 * 1024 * 1024
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class _HelperError(Exception):
    """Fixed diagnostics only. Helper output may include private URLs or paths."""


@dataclass(frozen=True)
class _RunResult:
    returncode: int
    stdout: str
    stderr: str


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _validate_helper_path(helper: str) -> str:
    if not helper or not os.path.isabs(helper):
        raise _HelperError("set DROVE_GO_HELPER to an absolute executable path")
    return helper


def _helper_args(host: str, port: int, *, verbose: bool, watch: float | None) -> list[str]:
    resolved_host = "127.0.0.1" if host == "0.0.0.0" else host
    args = ["status", "--host", resolved_host, "--port", str(port)]
    if verbose:
        args.append("--verbose")
    if watch is not None:
        args.extend(["--watch", f"{watch:g}"])
    return args


def _run_bounded(
    helper: str,
    args: list[str],
    *,
    force_no_color: bool = False,
) -> _RunResult:
    """Run one-shot `drove-helper status` with bounded output, timeout, and child reaping."""
    helper = _validate_helper_path(helper)
    env = dict(os.environ)
    if force_no_color:
        env["NO_COLOR"] = "1"

    out_buf = bytearray()
    err_buf = bytearray()
    deadline = time.monotonic() + _TIMEOUT

    with subprocess.Popen(
        [helper, *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    ) as proc:
        assert proc.stdout is not None and proc.stderr is not None
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ, data=out_buf)
                selector.register(proc.stderr, selectors.EVENT_READ, data=err_buf)
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not (events := selector.select(remaining)):
                        raise _HelperError("timed out")
                    for key, _ in events:
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        buf: bytearray = key.data
                        buf.extend(chunk)
                        if len(buf) > _MAX_OUTPUT:
                            raise _HelperError("reply too large")

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _HelperError("timed out")
            returncode = proc.wait(timeout=remaining)
        finally:
            # Popen.__exit__ reaps the child, including on Ctrl-C, timeout, or oversized output.
            if proc.poll() is None:
                proc.kill()

    try:
        stdout = out_buf.decode("utf-8")
        stderr = err_buf.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _HelperError("invalid reply") from exc

    return _RunResult(returncode=returncode, stdout=stdout, stderr=stderr)


def _validate_oneshot_result(result: _RunResult) -> None:
    """Ensure the helper produced a valid status outcome rather than crashing or mismatching."""
    plain_out = _strip_ansi(result.stdout)
    plain_err = _strip_ansi(result.stderr)

    if result.returncode == 0:
        if not plain_out.startswith("drove / Server\n"):
            raise _HelperError("invalid reply")
        return

    if result.returncode == 1:
        is_offline = (
            plain_out.startswith("drove / Server status\n")
            and "Warning: Server is not running." in plain_err
        )
        is_http_err = plain_out == "" and "Error: Failed to connect:" in plain_err
        if is_offline or is_http_err:
            return

    raise _HelperError("helper failed")


def _has_real_fileno(stream: object) -> bool:
    fileno = getattr(stream, "fileno", None)
    if fileno is None:
        return False
    try:
        fileno()
    except io.UnsupportedOperation, OSError, ValueError:
        return False
    return True


def _run_watch_go(helper: str, args: list[str]) -> bool:
    """Stream `drove-helper status --watch` directly; return False to fall back before output."""
    helper = _validate_helper_path(helper)
    if not (os.path.isfile(helper) and os.access(helper, os.X_OK)):
        raise _HelperError("could not run helper")

    inherit = _has_real_fileno(sys.stdout) and _has_real_fileno(sys.stderr)
    with subprocess.Popen(
        [helper, *args],
        stdin=subprocess.DEVNULL,
        stdout=None if inherit else subprocess.PIPE,
        stderr=None if inherit else subprocess.PIPE,
    ) as proc:
        try:
            if inherit:
                returncode = proc.wait()
            else:
                assert proc.stdout is not None and proc.stderr is not None
                out_bytes, err_bytes = proc.communicate()
                if out_bytes:
                    sys.stdout.write(out_bytes.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                if err_bytes:
                    sys.stderr.write(err_bytes.decode("utf-8", errors="replace"))
                    sys.stderr.flush()
                returncode = proc.returncode
        except KeyboardInterrupt:
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            return True
        finally:
            if proc.poll() is None:
                proc.kill()

    if returncode != 0:
        raise typer.Exit(returncode)
    return True


def _compare_outputs(
    py_exit: int,
    py_stdout: str,
    go_result: _RunResult,
) -> None:
    """Warn with sanitized categories only if Python and Go diverged."""
    differences: list[str] = []
    if py_exit != go_result.returncode:
        differences.append(f"exit code (Python {py_exit}, Go {go_result.returncode})")
    elif py_exit == 0:
        py_plain = _strip_ansi(py_stdout)
        go_plain = _strip_ansi(go_result.stdout)
        if py_plain != go_plain:
            differences.append(
                f"stdout (Python {len(py_plain.splitlines())} lines, "
                f"Go {len(go_plain.splitlines())} lines)"
            )
    if differences:
        warning("Status mismatch in " + ", ".join(differences) + ". Using Python.")


def dispatch_status(
    *,
    host: str,
    port: int,
    verbose: bool,
    watch: float | None,
    run_python_oneshot: Callable[[Console], None],
) -> bool:
    """Handle `DROVE_STATUS_IMPL=compare|go`.

    Returns True when this function handled the command (including raising
    `typer.Exit`), or False when the caller should run the normal Python path.
    """
    mode = os.getenv("DROVE_STATUS_IMPL", "python")
    if mode == "python":
        return False

    if mode not in {"compare", "go"}:
        warning("Go status unavailable (unknown DROVE_STATUS_IMPL). Using Python.")
        return False

    args = _helper_args(host, port, verbose=verbose, watch=watch)

    if mode == "go":
        try:
            helper = str(resolve_helper_binary())
            if watch is not None:
                return _run_watch_go(helper, args)
            result = _run_bounded(helper, args)
            _validate_oneshot_result(result)
        except (_HelperError, HelperBinaryError) as exc:
            reason = str(exc)
        except subprocess.TimeoutExpired:
            reason = "timed out"
        except OSError:
            reason = "could not run helper"
        else:
            if result.stdout:
                sys.stdout.write(result.stdout)
                sys.stdout.flush()
            if result.stderr:
                sys.stderr.write(result.stderr)
                sys.stderr.flush()
            if result.returncode != 0:
                raise typer.Exit(result.returncode)
            return True

        warning(f"Go status unavailable ({reason}). Using Python.")
        return False

    # mode == "compare"
    if watch is not None:
        warning("Go status compare mode does not support --watch. Using Python.")
        return False

    out = console()
    py_exit = 0
    py_stdout = ""
    try:
        with out.capture() as capture:
            run_python_oneshot(out)
        py_stdout = capture.get()
        if py_stdout:
            out.file.write(py_stdout)
            out.file.flush()
    except typer.Exit as exc:
        py_exit = exc.exit_code

    try:
        helper = str(resolve_helper_binary())
        go_result = _run_bounded(helper, args, force_no_color=True)
        _validate_oneshot_result(go_result)
    except (_HelperError, HelperBinaryError) as exc:
        warning(f"Go status unavailable ({exc}). Using Python.")
    except subprocess.TimeoutExpired:
        warning("Go status unavailable (timed out). Using Python.")
    except OSError:
        warning("Go status unavailable (could not run helper). Using Python.")
    else:
        _compare_outputs(py_exit, py_stdout, go_result)

    if py_exit != 0:
        raise typer.Exit(py_exit)
    return True
