"""Loopback HTTP responses for server status and unload commands."""

import json
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class _Stub:
    port: int
    requests: list[str] = field(default_factory=list)
    received: list[dict[str, Any]] = field(default_factory=list)
    second_request: threading.Event = field(default_factory=threading.Event)


@contextmanager
def _serve(
    payload: dict[str, Any] | None = None,
    *,
    unload: bool,
    status_code: int = 200,
    body: bytes | None = None,
) -> Iterator[_Stub]:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self) -> None:
            raw = body if body is not None else json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return

    class Status(Handler):
        def do_GET(self) -> None:  # noqa: N802
            with lock:
                stub.requests.append(self.path)
                if len(stub.requests) >= 2:
                    stub.second_request.set()
            if self.path != "/status":
                self.send_response(404)
                self.end_headers()
                return
            try:
                self.respond()
            except BrokenPipeError, ConnectionResetError:
                return

    class Unload(Handler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
            with lock:
                stub.received.append({"path": self.path, "body": parsed})
            self.respond()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Unload if unload else Status)
    stub = _Stub(server.server_port)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield stub
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0 if unload else 5.0)


serve_status = partial(_serve, unload=False)
serve_unload = partial(_serve, unload=True)
