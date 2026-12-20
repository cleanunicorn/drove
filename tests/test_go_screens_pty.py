"""Drive the Go request browser and picker through the Python launcher on a real PTY.

Set DROVE_CHAT_BIN to a built drove-chat (``make build-go-chat``).
"""

from __future__ import annotations

import fcntl
import os
import re
import select
import struct
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest

from drove.observe import ObserveRecord, save_record

BINARY = os.environ.get("DROVE_CHAT_BIN")
pytestmark = [
    pytest.mark.skipif(not BINARY, reason="no Go chat binary"),
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX PTY only"),
]
CSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[()][0-9A-Za-z]|\x1b[=>]")

SCRIPT = """
import sys
from pathlib import Path
from drove import go_screens

if sys.argv[1] == "pick":
    options = [
        ("Q2_K", "Q2_K · small", False),
        ("Q4_K_M", "Q4_K_M · medium", False),
        ("__all_variants__", "Download every variant", True),
    ]
    chosen = go_screens.run_picker(
        title="drove download", guidance="Choose a quantization",
        options=options, selected="Q4_K_M", theme="drove",
    )
    print("RESULT", chosen, flush=True)
else:
    go_screens.run_observe(Path(sys.argv[2]), None, logging_enabled=True, theme="drove")
    print("RESULT done", flush=True)
"""


class Terminal:
    def __init__(self, *args: str) -> None:
        self.master, slave = os.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 140, 0, 0))
        env = dict(os.environ, TERM="xterm-256color")
        self.proc = subprocess.Popen(
            [sys.executable, "-c", SCRIPT, *args],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            start_new_session=True,
        )
        os.close(slave)
        self.output = b""

    def text(self) -> str:
        return CSI.sub(b"", self.output).decode(errors="replace")

    def wait_for(self, needle: str, timeout: float = 20) -> None:
        deadline = time.monotonic() + timeout
        while needle not in self.text():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"{needle!r} not shown; got {self.text()[-2000:]!r}")
            ready, _, _ = select.select([self.master], [], [], min(remaining, 0.2))
            if ready:
                try:
                    self.output += os.read(self.master, 65536)
                except OSError:
                    break

    def send(self, data: str) -> None:
        os.write(self.master, data.encode())

    def close(self) -> int:
        try:
            return self.proc.wait(timeout=10)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
            os.close(self.master)


def test_picker_chooses_and_cancels() -> None:
    term = Terminal("pick")
    try:
        term.wait_for("Q4_K_M · medium")
        term.send("\x1b[B")
        time.sleep(0.2)
        term.send("\r")
        term.wait_for("RESULT __all_variants__")
    finally:
        assert term.close() == 0

    term = Terminal("pick")
    try:
        term.wait_for("Download every variant")
        term.send("\x1b")
        term.wait_for("RESULT None")
    finally:
        assert term.close() == 0


def test_observe_lists_searches_and_quits(tmp_path: Path) -> None:
    for n, model in enumerate(["org/alpha", "org/beta"]):
        save_record(
            tmp_path,
            ObserveRecord(
                id=f"20260408-12000{n}-0000000{n}",
                timestamp=f"2026-04-08T12:00:0{n}",
                model=model,
                endpoint="v1/chat/completions",
                method="POST",
                request_headers={},
                request_body="{}",
                response_status=200,
                response_headers={},
                response_body=f'{{"text": "reply from {model}"}}',
            ),
        )
    term = Terminal("observe", str(tmp_path))
    try:
        term.wait_for("1–2 of 2 records")
        term.wait_for("org/alpha")
        term.send("/")
        time.sleep(0.2)
        term.send("from org/alpha")
        term.wait_for("1–1 of 1 matches")
        term.send("\r")
        time.sleep(0.2)
        term.send("q")
        term.wait_for("RESULT done")
    finally:
        assert term.close() == 0
