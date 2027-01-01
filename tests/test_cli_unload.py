"""End-to-end `drove server unload` tests against a loopback server."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from drove.cli import app


class _UnloadStubServer:
    """Minimal loopback HTTP server serving canned `POST /unload` responses."""

    def __init__(
        self,
        *,
        payload: dict[str, Any] | None = None,
        status_code: int = 200,
        body: bytes | None = None,
    ) -> None:
        self.payload = payload
        self.status_code = status_code
        self.body = body
        self.received: list[dict[str, Any]] = []
        self._lock = threading.Lock()

        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_in = self.rfile.read(length) if length > 0 else b""
                parsed = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                with stub._lock:
                    stub.received.append({"path": self.path, "body": parsed})

                raw_out = (
                    stub.body if stub.body is not None else json.dumps(stub.payload).encode("utf-8")
                )
                self.send_response(stub.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_out)))
                self.end_headers()
                self.wfile.write(raw_out)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.host, self.port = self._httpd.server_address
        self._thread = threading.Thread(target=self._httpd.serve_forever, args=(0.01,), daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


@contextmanager
def _running_stub(**kwargs: Any) -> Iterator[_UnloadStubServer]:
    server = _UnloadStubServer(**kwargs)
    server.start()
    try:
        yield server
    finally:
        server.close()


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_unload_all_models() -> None:
    runner = CliRunner()
    with _running_stub(payload={"unloaded": ["qwen", "llama"], "busy": [], "not_loaded": []}) as s:
        res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(s.port)])
    assert res.exit_code == 0
    assert "Unloaded: qwen, llama" in res.stdout
    assert s.received == [{"path": "/unload", "body": {}}]


def test_unload_single_model_and_serve_alias() -> None:
    runner = CliRunner()
    with _running_stub(payload={"unloaded": ["qwen"], "busy": [], "not_loaded": []}) as s:
        res = runner.invoke(
            app, ["serve", "unload", "qwen", "--host", "127.0.0.1", "--port", str(s.port)]
        )
    assert res.exit_code == 0
    assert "Unloaded: qwen" in res.stdout
    assert s.received == [{"path": "/unload", "body": {"model": "qwen"}}]


def test_unload_when_nothing_is_loaded() -> None:
    runner = CliRunner()
    with _running_stub(payload={"unloaded": [], "busy": [], "not_loaded": []}) as s:
        res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(s.port)])
    assert res.exit_code == 0
    assert "No models are loaded." in res.stdout


def test_unload_when_named_model_is_not_loaded() -> None:
    runner = CliRunner()
    with _running_stub(payload={"unloaded": [], "busy": [], "not_loaded": ["qwen"]}) as s:
        res = runner.invoke(
            app, ["server", "unload", "qwen", "--host", "127.0.0.1", "--port", str(s.port)]
        )
    assert res.exit_code == 0
    assert "Model 'qwen' is not loaded." in res.stdout


def test_unload_busy_model_returns_error_with_force_hint() -> None:
    runner = CliRunner()
    payload = {
        "unloaded": ["idle"],
        "busy": ["qwen"],
        "not_loaded": [],
        "detail": "Model 'qwen' is busy.",
    }
    with _running_stub(payload=payload, status_code=409) as s:
        res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(s.port)])
    assert res.exit_code == 1
    assert "Unloaded: idle" in res.stdout
    assert "Model 'qwen' is busy and was not unloaded." in res.stderr
    assert f"drove server unload --host 127.0.0.1 --port {s.port} --force" in res.stderr


def test_unload_force_flag_sends_force_true() -> None:
    runner = CliRunner()
    with _running_stub(payload={"unloaded": ["qwen"], "busy": [], "not_loaded": []}) as s:
        res = runner.invoke(
            app,
            ["server", "unload", "qwen", "--force", "--host", "127.0.0.1", "--port", str(s.port)],
        )
    assert res.exit_code == 0
    assert "Unloaded: qwen" in res.stdout
    assert s.received == [{"path": "/unload", "body": {"model": "qwen", "force": True}}]


def test_unload_rejects_invalid_model_name_before_request() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["server", "unload", "../escape"])
    assert res.exit_code == 1
    assert "model name" in res.stderr.lower()


def test_unload_when_server_is_not_running() -> None:
    runner = CliRunner()
    port = _unused_port()
    res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(port)])
    assert res.exit_code == 1
    assert "Server is not running." in res.stderr


def test_unload_reports_unsupported_older_server() -> None:
    runner = CliRunner()
    with _running_stub(payload={"detail": "Not Found"}, status_code=404) as s:
        res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(s.port)])
    assert res.exit_code == 1
    assert "does not support unloading models" in res.stderr


def test_unload_rejects_unexpected_200_json_shape() -> None:
    runner = CliRunner()
    with _running_stub(payload={}, status_code=200) as s:
        res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(s.port)])
    assert res.exit_code == 1
    assert "unexpected response" in res.stderr


def test_unload_busy_preserves_config_flag_in_force_hint(tmp_path: Path) -> None:
    cfg = tmp_path / "custom.toml"
    cfg.write_text('listen_host = "127.0.0.1"\n')
    runner = CliRunner()
    payload = {"unloaded": [], "busy": ["qwen"], "not_loaded": [], "detail": "busy"}
    with _running_stub(payload=payload, status_code=409) as s:
        res = runner.invoke(
            app,
            [
                "--config",
                str(cfg),
                "server",
                "unload",
                "qwen",
                "--host",
                "127.0.0.1",
                "--port",
                str(s.port),
            ],
        )
    assert res.exit_code == 1
    assert f"drove --config {cfg} server unload qwen" in res.stderr
    assert "--force" in res.stderr
