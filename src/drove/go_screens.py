"""Run the Go request browser and quantization picker from the bundled chat client.

``drove observe`` and the ``drove models download`` quantization picker use
``drove-chat observe`` and ``drove-chat pick`` by default. Each has its own
switch, so one can go back to the Textual screen without the other:

- ``DROVE_OBSERVE_IMPL`` / ``DROVE_PICKER_IMPL`` = ``auto`` (default),
  ``go`` or ``python``. ``auto`` uses Go on a terminal and falls back to
  Python when the client cannot be built or started. ``go`` never falls back.

The client gets one request line over a private socket pair and answers
``ready`` before it takes the terminal. Until then nothing has been drawn,
so a missing, outdated or broken client raises :class:`ScreenUnavailable`
and the caller may show the Python screen instead. Once the screen is up,
a failure raises :class:`ScreenFailed`: the user has already seen it.
"""

from __future__ import annotations

import io
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import termios
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from drove.chat_binary import (
    BuildUnavailable,
    bundled_client,
    client_environment,
    standalone_client,
)

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
_READY_TIMEOUT = 10.0
_EXIT_TIMEOUT = 5.0
_MAX_REPLY = 64 * 1024
# A killed renderer cannot restore these modes; termios alone does not reset them.
_RESET_TERMINAL = (
    b"\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?2004l\x1b[?25h\x1b[?1049l\x1b[0m"
)

Impl = Literal["auto", "go", "python"]


class ScreenUnavailable(Exception):
    """The Go screen did not start. Nothing was drawn, so another screen may run."""

    def __init__(self, message: str, *, next_step: str | None = None) -> None:
        super().__init__(message)
        self.next_step = next_step


class ScreenFailed(Exception):
    """The Go screen started and then failed."""


def selected_impl(variable: str) -> Impl | None:
    """The implementation chosen by *variable*; None for an unrecognized value."""
    value = os.environ.get(variable, "").strip().lower() or "auto"
    if value in ("auto", "go", "python"):
        return value  # type: ignore[return-value]
    return None


def is_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _client() -> Path:
    if not is_terminal():
        raise ScreenUnavailable("it needs an interactive terminal")
    try:
        return standalone_client() or bundled_client()
    except BuildUnavailable as exc:
        raise ScreenUnavailable(str(exc), next_step=exc.next_step) from exc


def _read_reply(stream: io.BufferedIOBase) -> dict[str, Any]:
    line = stream.readline(_MAX_REPLY + 1)
    if not line or len(line) > _MAX_REPLY:
        raise ValueError("no reply")
    reply = json.loads(line)
    if not (
        isinstance(reply, dict)
        and isinstance(reply.get("Kind"), str)
        and isinstance(reply.get("Value", ""), str)
    ):
        raise ValueError("invalid reply")
    return reply


def _stop(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        # SIGTERM lets Bubble Tea restore the terminal before exiting.
        with suppress(ProcessLookupError):
            proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _run(kind: str, request: dict[str, Any], expected: set[str]) -> dict[str, Any]:
    binary = _client()
    try:
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
    except OSError, ValueError, termios.error:
        fd, saved = -1, None  # No terminal modes to restore.
    parent, child = socket.socketpair()
    with parent, child, tempfile.TemporaryFile() as stderr:
        try:
            proc = subprocess.Popen(
                [str(binary), kind, "--fd", str(child.fileno())],
                pass_fds=(child.fileno(),),
                env=client_environment(),
                stderr=stderr,
            )
        except OSError as exc:
            raise ScreenUnavailable("the Go client could not start") from exc
        child.close()
        started = False
        try:
            with parent.makefile("rwb") as stream:
                payload = {"Version": PROTOCOL_VERSION, "Kind": kind, **request}
                try:
                    parent.settimeout(_READY_TIMEOUT)
                    stream.write(json.dumps(payload, separators=(",", ":")).encode() + b"\n")
                    stream.flush()
                    ready = _read_reply(stream)
                except (OSError, ValueError) as exc:
                    raise ScreenUnavailable(
                        f"this drove-chat build has no {kind} screen",
                        next_step=(
                            "Run `make install-go-chat`, or remove a stale ~/.local/bin/drove-chat."
                        ),
                    ) from exc
                if ready != {"Kind": "ready", "Value": str(PROTOCOL_VERSION)}:
                    raise ScreenUnavailable(f"incompatible drove-chat {kind} screen")
                started = True
                parent.settimeout(None)
                try:
                    reply = _read_reply(stream)
                except (OSError, ValueError) as exc:
                    raise ScreenFailed(f"The Go {kind} screen stopped unexpectedly.") from exc
                if reply["Kind"] not in expected:
                    raise ScreenFailed(f"The Go {kind} screen sent an invalid reply.")
                try:
                    code = proc.wait(timeout=_EXIT_TIMEOUT)
                except subprocess.TimeoutExpired as exc:
                    raise ScreenFailed(f"The Go {kind} screen did not exit.") from exc
                if code != 0:
                    raise ScreenFailed(f"The Go {kind} screen exited unsuccessfully.")
                return reply
        finally:
            _stop(proc)
            if started and proc.returncode != 0:
                with suppress(OSError, ValueError):
                    os.write(sys.stdout.fileno(), _RESET_TERMINAL)
            if saved is not None:
                with suppress(OSError, termios.error):
                    termios.tcsetattr(fd, termios.TCSANOW, saved)
            stderr.seek(0)
            if diagnostics := stderr.read(4096).strip():
                logger.debug("drove-chat %s: %s", kind, diagnostics.decode(errors="replace"))


def run_observe(observe_dir: Path, model: str | None, *, logging_enabled: bool, theme: str) -> None:
    """Browse observe records with ``drove-chat observe``. Go reads the files itself."""
    from drove.ui_palette import theme_palette

    request = {
        "Dir": str(observe_dir.absolute()),
        "Model": model or "",
        "LoggingEnabled": logging_enabled,
        "Palette": theme_palette(theme),
    }
    _run("observe", request, {"done"})


def run_picker(
    *,
    title: str,
    guidance: str,
    options: list[tuple[str, str, bool]],
    selected: str,
    theme: str,
) -> str | None:
    """Pick one ``(id, label, separator_before)`` option; None means cancelled."""
    from drove.ui_palette import theme_palette

    ids = {option_id for option_id, _, _ in options}
    request = {
        "Title": title,
        "Guidance": guidance,
        "Options": [
            {"ID": option_id, "Label": label, "Separator": separator}
            for option_id, label, separator in options
        ],
        "Selected": selected,
        "Palette": theme_palette(theme),
    }
    reply = _run("pick", request, {"chosen", "cancelled"})
    if reply["Kind"] == "cancelled":
        return None
    if reply.get("Value") not in ids:
        raise ScreenFailed("The Go pick screen chose an unknown option.")
    return str(reply["Value"])
