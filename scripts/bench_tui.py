"""Measure Drove's chat client and two isolated controls through a real pseudo-terminal.

See scripts/tui_go/README.md. Only a loopback fixture and temporary sessions are used.
"""

import argparse
import codecs
import json
import math
import os
import platform
import re
import select
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import termios
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path
from time import perf_counter as clock

import psutil

from drove.sessions import new_session, save_session

WIDTH, HEIGHT = 100, 32
# Unique characters survive ANSI styling and partial line redraws. None occurs in UI chrome.
OLDER, LAST, PROMPT, COMPLETE = "前", "終", "❯", "俞"
IDLE = "АБВГДЕЖЗИЙ"
BUSY = "КЛМНОПРСТУФХЦЧШЩ"
MARKS = re.compile(f"[{IDLE}{BUSY}{OLDER}{LAST}{PROMPT}\u4e00-{COMPLETE}]")
# Each 16-delta block consumes four successive markers before COMPLETE.
MAX_DELTAS = (ord(COMPLETE) - 0x4E00) // 4 * 16
APPS = ("native", "textual", "go")


def history(turns):
    messages = []
    for i in range(turns):
        tag = LAST if i == turns - 1 else OLDER if i == turns - 5 else ""
        messages.extend(
            [
                {"role": "user", "content": f"How does example {i} change the counter?"},
                {
                    "role": "assistant",
                    "content": (
                        f"**Example {i}** increments the counter.\n\n"
                        f"```python\ndef increment_{i}(value):\n    return value + 1\n```\n\n"
                        f"The result is one higher. {tag}"
                    ),
                },
            ]
        )
    return messages


def fragments(blocks):
    """16 SSE deltas per block, four identifiable positions and a final marker."""
    for i in range(blocks):
        a, b, c, d = (chr(0x4E00 + 4 * i + j) for j in range(4))
        yield from [
            f"Example {a} ",
            "uses ",
            "**one** ",
            "change. ",
            f"Step {b} ",
            "adds ",
            "an offset.",
            "\n\n```python\n",
            f"# {c}\n",
            f"def add_{i}(n):\n",
            "    return n ",
            f"+ {i}\n```\n\n",
            f"Result {d} ",
            "is ",
            "ready.",
            "\n\n",
        ]
    yield f"Complete {COMPLETE}"


class Replay:
    def __init__(self, turns, rate, seconds):
        self.rate = rate
        self.messages = history(turns)
        self.chunks = list(fragments(math.ceil(rate * seconds / 16)))
        self.sent = {}
        self.error = None
        self.finished = threading.Event()

    def send(self, handler):
        size = int(handler.headers["Content-Length"])
        request = json.loads(handler.rfile.read(size))
        messages = [
            {"role": m["role"], "content": m["content"]}
            for m in request["messages"]
            if m["role"] != "system"
        ]
        if (
            messages != [*self.messages, {"role": "user", "content": IDLE}]
            or request["model"] != "bench"
            or request["stream"] is not True
        ):
            raise ValueError("Unexpected history or input in chat request")
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        start = clock()
        for i, chunk in enumerate(self.chunks):
            event = {"choices": [{"index": 0, "delta": {"content": chunk}}]}
            packet = f"data: {json.dumps(event)}\n\n".encode()
            time.sleep(max(0, start + i / self.rate - clock()))
            if match := MARKS.search(chunk):
                self.sent[match[0]] = clock()
            handler.wfile.write(packet)
        handler.wfile.write(
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        )

    @contextmanager
    def server(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(handler):
                data = {
                    "data": [{"id": "bench", "drove": {"loaded": True, "context_length": 131072}}]
                }
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.end_headers()
                handler.wfile.write(json.dumps(data).encode())

            def do_POST(handler):
                handler.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    if handler.path != "/v1/chat/completions" or self.sent:
                        raise ValueError("Unexpected chat request")
                    self.send(handler)
                except Exception as exc:
                    self.error = exc
                finally:
                    self.finished.set()

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}"
            finally:
                server.shutdown()
                thread.join()


def command(app, binary, root, endpoint, messages):
    if app == "native":
        command = [
            str(Path(sys.executable).with_name("drove")),
            "chat",
            "bench",
            "--endpoint",
            endpoint,
        ]
        if messages:
            session = new_session("bench", endpoint=endpoint, cwd=root)
            session.messages = messages
            save_session(root / "sessions", session)
            command.append("--resume")
        return command
    path = root / "history.json"
    path.write_text(json.dumps(messages))
    prefix = (
        [sys.executable, str(Path(__file__).with_name("tui_textual.py").resolve())]
        if app == "textual"
        else [str(binary)]
    )
    return [*prefix, "--endpoint", endpoint, "--history", str(path)]


class Terminal:
    """Timestamp incoming bytes before parsing, including split UTF-8 markers."""

    def __init__(self, fd, child, replay, native=None):
        self.fd = fd
        self.child = child
        self.replay = replay
        self.seen = {}
        self.bytes = 0
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.tail = ""
        self.proc = psutil.Process(child.pid)
        self.native = native
        self.processes = [self.proc]
        self.peak = 0
        self.sample_after = 0

    def sample(self):
        # Count both the Python controller and the actual Go renderer. Find
        # it once, so process enumeration does not disturb the measured stream.
        if self.native and len(self.processes) == 1:
            for child in self.proc.children():
                try:
                    if Path(child.exe()).resolve() == self.native:
                        self.processes.append(child)
                        break
                except psutil.NoSuchProcess:
                    continue
        self.peak = max(self.peak, sum(p.memory_info().rss for p in self.processes))

    def cpu_seconds(self):
        if self.native and len(self.processes) == 1:
            raise RuntimeError("The requested Go UI did not start")
        return sum(c.user + c.system for c in (p.cpu_times() for p in self.processes))

    def read(self, timeout):
        if self.replay.error:
            raise self.replay.error
        if clock() >= self.sample_after:
            self.sample()
            self.sample_after = clock() + 0.04
        if not select.select([self.fd], [], [], max(0, min(timeout, 0.04)))[0]:
            return
        try:
            raw = os.read(self.fd, 65536)
        except OSError:
            raw = b""
        now = clock()
        if not raw:
            raise RuntimeError(f"Child exited early ({self.child.poll()}): {self.tail[-500:]!r}")
        self.bytes += len(raw)
        text = self.decoder.decode(raw)
        self.tail = (self.tail + text)[-3000:]
        for marker in MARKS.findall(text):
            self.seen.setdefault(marker, now)

    def until(self, condition, label, timeout=10):
        deadline = clock() + timeout
        while not condition():
            if clock() >= deadline:
                raise TimeoutError(f"{label}. Last PTY bytes: {self.tail[-500:]!r}")
            self.read(deadline - clock())

    def drain(self, seconds):
        end = clock() + seconds
        while clock() < end:
            self.read(end - clock())

    def send(self, data):
        now = clock()
        os.write(self.fd, data.encode())
        return now

    def type_keys(self, keys, spacing):
        # Keep the cadence independent of draw speed and vary its phase relative to vsync.
        sent = {}
        for i, key in enumerate(keys):
            sent[key] = self.send(key)
            self.drain(spacing + (i * 7 % 13) / 1000)
        return sent

    def scroll(self):
        # Wheel until an older message is on screen, then time a confirmed jump back.
        self.seen.pop(OLDER, None)
        for _ in range(60):
            self.send("\x1b[<64;32;12M")
            self.drain(0.035)
            if OLDER in self.seen:
                break
        self.until(lambda: OLDER in self.seen, "wheel up", 1)
        self.drain(0.18)
        self.seen.pop(LAST, None)
        start = self.send("\x1b[1;5F")
        self.until(lambda: LAST in self.seen, "Ctrl+End", 2)
        return ms(self.seen[LAST] - start)

    def measure(self, start):
        replay = self.replay
        ready = [PROMPT, LAST] if replay.messages else [PROMPT]
        self.until(lambda: all(k in self.seen for k in ready), "initial transcript", 30)
        startup = max(self.seen[k] for k in ready)
        self.drain(0.25)
        if termios.tcgetattr(self.fd)[3] & termios.ECHO:
            raise RuntimeError("Terminal echo is still on")
        jump = self.scroll() if replay.messages else None
        self.drain(0.1)
        idle = self.type_keys(IDLE, 0.062)
        self.until(lambda: all(k in self.seen for k in idle), "idle typing")
        before = self.cpu_seconds()
        before_bytes = self.bytes
        enter = self.send("\r")
        self.until(lambda: replay.sent, "waiting for SSE")
        first = next(iter(replay.sent))
        self.drain(0.1)
        busy = self.type_keys(BUSY, (len(replay.chunks) - 1) / replay.rate / 19.5)
        self.until(lambda: replay.finished.is_set(), "SSE completion")
        if replay.error:
            raise replay.error
        self.until(
            lambda: COMPLETE in self.seen and all(k in self.seen for k in busy),
            "last marker or key",
        )
        self.drain(0.15)
        if first not in self.seen:
            raise RuntimeError("The first reply marker never reached the terminal")
        cpu = self.cpu_seconds()
        if max(busy.values()) >= replay.sent[COMPLETE]:
            raise RuntimeError("Typing extended past the stream")

        def lags(sent):
            if any(self.seen[k] < t for k, t in sent.items() if k in self.seen):
                raise RuntimeError("A marker was displayed before it was sent")
            return [ms(self.seen[k] - t) if k in self.seen else None for k, t in sent.items()]

        return {
            "startup_ms": ms(startup - start),
            "jump_ms": jump,
            "idle_ms": lags(idle),
            "busy_ms": lags(busy),
            "keys_before_end": sum(self.seen[k] < replay.sent[COMPLETE] for k in busy),
            "first_ms": ms(self.seen[first] - enter),
            "stream_ms": lags(replay.sent),
            "last_ms": ms(self.seen[COMPLETE] - replay.sent[COMPLETE]),
            "sse_ms": ms(replay.sent[COMPLETE] - replay.sent[first]),
            "deltas": len(replay.chunks),
            "reply_bytes": len("".join(replay.chunks).encode()),
            "peak_rss_mib": round(self.peak / 2**20, 2),
            "stream_cpu_ms": ms(cpu - before),
            "stream_bytes": self.bytes - before_bytes,
        }


def ms(seconds):
    return round(seconds * 1000, 3)


def run(app, binary, turns, rate, seconds):
    replay = Replay(turns, rate, seconds)
    with tempfile.TemporaryDirectory() as home, replay.server() as endpoint:
        root = Path(home).resolve()
        work = root / "project"
        work.mkdir()
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(root),
            "TERM": "xterm-256color",
            "COLORTERM": "truecolor",
            "LANG": "C.UTF-8",
            "DROVE_CONFIG": str(root / "config.toml"),
            "DROVE_SESSIONS_DIR": str(root / "sessions"),
            "DROVE_SNAPSHOTS": "false",
            "DROVE_CHECK_UPDATES": "false",
            "DROVE_CHAT_NOTIFY": "off",
        }
        native = binary.resolve() if app == "native" else None
        if native:
            env["DROVE_CHAT_BIN"] = str(native)
        argv = command(app, binary, root, endpoint, replay.messages)
        master, slave = os.openpty()
        try:
            termios.tcsetwinsize(slave, (HEIGHT, WIDTH))
            start = clock()
            with subprocess.Popen(
                argv,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                cwd=work,
                env=env,
                start_new_session=True,
            ) as proc:
                os.close(slave)
                slave = None
                term = Terminal(master, proc, replay, native)
                try:
                    result = term.measure(start)
                    term.send("\x11")
                    if proc.wait(timeout=5) != 0:
                        raise RuntimeError(f"{app} exited unsuccessfully")
                    return {"app": app, "turns": turns, "rate": rate, **result}
                finally:
                    if proc.poll() is None:
                        proc.kill()
        finally:
            os.close(master)
            if slave is not None:
                os.close(slave)


def summarize(runs):
    summary = []
    for app, turns, rate in dict.fromkeys((r["app"], r["turns"], r["rate"]) for r in runs):
        group = [r for r in runs if (r["app"], r["turns"], r["rate"]) == (app, turns, rate)]
        row = {
            "app": app,
            "turns": turns,
            "rate": rate,
            "runs": len(group),
            "keys_before_end": sum(r["keys_before_end"] for r in group),
        }
        for key in (
            "startup_ms",
            "first_ms",
            "jump_ms",
            "last_ms",
            "peak_rss_mib",
            "stream_cpu_ms",
            "stream_bytes",
            "sse_ms",
        ):
            vals = [r[key] for r in group if r[key] is not None]
            row[key] = round(statistics.median(vals), 2) if vals else None
        row["setup_ms"] = round(
            statistics.median(r["first_ms"] - r["stream_ms"][0] for r in group), 2
        )
        for key in ("idle_ms", "busy_ms", "stream_ms"):
            samples = [v for r in group for v in r[key]]
            vals = sorted(v for v in samples if v is not None)
            row[key] = {
                "median": round(statistics.median(vals), 2),
                "p95": round(vals[math.ceil(0.95 * len(vals)) - 1], 2),
                "observed": len(vals),
                "total": len(samples),
            }
        summary.append(row)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go", type=Path, default=Path("build/bench-go"))
    parser.add_argument("--native", type=Path, default=Path("build/drove-chat"))
    parser.add_argument(
        "--apps",
        nargs="+",
        choices=APPS,
        default=("native", "go"),
        help="Compare the integrated client (native) and Go control (go) by default. "
        "The optional Python control (textual) requires Textual.",
    )
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--turns", type=int, nargs="+", default=[0, 30])
    parser.add_argument("--rate", type=int, nargs="+", default=[60])
    parser.add_argument("--seconds", type=float, default=2.4, help="Rounded up to whole blocks")
    args = parser.parse_args(argv)
    if (
        args.repeats < 1
        or any(n != 0 and n < 6 for n in args.turns)
        or not all(20 <= r <= 240 and 2.4 <= args.seconds <= MAX_DELTAS / r for r in args.rate)
    ):
        parser.error(
            "Use positive repetitions, zero or at least six turns, 20–240 deltas/s, "
            f"at least 2.4 seconds and at most {MAX_DELTAS:,} deltas before the closing marker."
        )
    args.textual_version = None
    if "textual" in args.apps:
        try:
            args.textual_version = metadata.version("textual")
        except metadata.PackageNotFoundError:
            parser.error(
                "The textual worker requires Textual. Run "
                "uv run --with textual python scripts/bench_tui.py --apps textual"
            )
    if "go" in args.apps and not args.go.is_file():
        parser.error("Build scripts/tui_go or supply --go PATH")
    if "native" in args.apps and not args.native.is_file():
        parser.error("Build go/chat or supply --native PATH")
    return args


def main():
    args = parse_args()
    binary = args.go.resolve()
    native = args.native.resolve()
    runs = []
    for i in range(args.repeats):
        offset = i % len(args.apps)
        for turns in args.turns:
            for rate in args.rate:
                for app in [*args.apps[offset:], *args.apps[:offset]]:
                    executable = native if app == "native" else binary
                    record = run(app, executable, turns, rate, args.seconds)
                    runs.append(record)
                    print(
                        i + 1, app, turns, rate, summarize([record])[0], file=sys.stderr, flush=True
                    )
    info = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "textual": args.textual_version,
        "go": subprocess.check_output(
            ["go", "version", str(native if "native" in args.apps else binary)], text=True
        ).split()[-1]
        if ("go" in args.apps or "native" in args.apps) and shutil.which("go")
        else None,
        "columns": WIDTH,
        "rows": HEIGHT,
        "repeats": args.repeats,
        "seconds": args.seconds,
    }
    print(json.dumps({"metadata": info, "summary": summarize(runs), "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
