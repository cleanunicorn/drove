"""End-to-end `drove server status` tests against a loopback server.

Responses come from the canonical `GET /status` JSON under `tests/fixtures/status/`.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from drove.cli import app
from drove.cli.server import _exposure_note

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "status"


def _load_fixture(name: str) -> Any:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


class _StubServer:
    """Minimal loopback HTTP server serving canned `/status` responses."""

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
        self.requests: list[str] = []
        self._lock = threading.Lock()
        self.second_request = threading.Event()

        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                with stub._lock:
                    stub.requests.append(self.path)
                    count = len(stub.requests)
                if count >= 2:
                    stub.second_request.set()

                if self.path != "/status":
                    self.send_response(404)
                    self.end_headers()
                    return

                raw = (
                    stub.body if stub.body is not None else json.dumps(stub.payload).encode("utf-8")
                )
                try:
                    self.send_response(stub.status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except BrokenPipeError, ConnectionResetError:
                    return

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
        self._thread.join(timeout=5.0)


@contextmanager
def _serve_status(
    payload: dict[str, Any] | None = None,
    *,
    status_code: int = 200,
    body: bytes | None = None,
) -> Iterator[_StubServer]:
    server = _StubServer(
        payload=payload,
        status_code=status_code,
        body=body,
    )
    server.start()
    try:
        yield server
    finally:
        server.close()


def _closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def clean_status_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Isolate config and terminal environment for deterministic CLI rendering."""
    cfg = tmp_path / "missing-config.toml"
    monkeypatch.setenv("DROVE_CONFIG", str(cfg))
    monkeypatch.delenv("DROVE_LISTEN_HOST", raising=False)
    monkeypatch.delenv("DROVE_LISTEN_PORT", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "120")
    return tmp_path


def test_status_empty_fixture_default_and_verbose(clean_status_env: Path) -> None:
    payload = _load_fixture("empty.json")
    runner = CliRunner()
    with _serve_status(payload) as server:
        base_args = ["server", "status", "--host", "127.0.0.1", "--port", str(server.port)]
        default = runner.invoke(app, base_args)
        assert default.exit_code == 0, default.stderr
        assert default.stderr == ""
        assert "\x1b" not in default.stdout
        assert "drove / Server" in default.stdout
        assert f"http://127.0.0.1:{server.port}/v1" in default.stdout
        assert "running · up 0s · 0 active requests" in default.stdout
        assert "listening on" not in default.stdout
        assert "Loaded models · 0" in default.stdout
        assert "No models loaded. Models start on the first request." in default.stdout
        assert "requests since startup" not in default.stdout
        assert "Use --verbose for process, timing, and token details." in default.stdout

        verbose = runner.invoke(app, [*base_args, "--verbose"])
        assert verbose.exit_code == 0, verbose.stderr
        assert verbose.stderr == ""
        assert "Connection" in verbose.stdout
        assert "127.0.0.1:8080" in verbose.stdout
        assert "Processes" not in verbose.stdout
        assert "Traffic since startup" in verbose.stdout
        assert "0 total · 0 active · 0 errors" in verbose.stdout
        assert "0 in · 0 out · 0 total" in verbose.stdout
        assert "Speed" not in verbose.stdout
        assert "TTFT" not in verbose.stdout


def test_status_single_legacy_process_fixture(clean_status_env: Path) -> None:
    payload = _load_fixture("loaded_single_legacy_process.json")
    runner = CliRunner()
    with _serve_status(payload) as server:
        base_args = ["server", "status", "--host", "127.0.0.1", "--port", str(server.port)]
        default = runner.invoke(app, base_args)
        assert default.exit_code == 0, default.stderr
        assert default.stderr == ""
        assert "running · up 1h 2m · 2 active requests · 3 errors since startup" in default.stdout
        assert "listening on all interfaces (0.0.0.0:8080)" in default.stdout
        assert "Loaded models · 1" in default.stdout
        model_line = next(line for line in default.stdout.splitlines() if "qwen3:8b" in line)
        assert "2 active" in model_line and "—" in model_line
        assert "1,234 requests since startup" in default.stdout
        assert "Processes" not in default.stdout

        verbose = runner.invoke(app, [*base_args, "--verbose"])
        assert verbose.exit_code == 0, verbose.stderr
        assert verbose.stderr == ""
        assert "LOADED" in verbose.stdout and "IDLE / LIMIT" in verbose.stdout
        model_line_v = next(
            line
            for line in verbose.stdout.splitlines()
            if "qwen3:8b" in line and "2 active" in line
        )
        assert "1h 1m" in model_line_v
        assert "12s / 5m 0s" in model_line_v
        assert "Processes" in verbose.stdout
        proc_line = next(
            line for line in verbose.stdout.splitlines() if "qwen3:8b" in line and "2.0 GB" in line
        )
        assert "12.5%" in proc_line
        assert "1,234 total · 2 active · 3 errors" in verbose.stdout
        assert "100,000 in · 25,000 out · 125,000 total" in verbose.stdout
        assert "42.3 tok/s last · 38.7 tok/s avg" in verbose.stdout
        assert "0.145 s last · 0.210 s avg" in verbose.stdout


def test_status_multi_process_and_audio_fixture(clean_status_env: Path) -> None:
    payload = _load_fixture("loaded_multi_process_and_audio.json")
    runner = CliRunner()
    with _serve_status(payload) as server:
        base_args = ["server", "status", "--host", "127.0.0.1", "--port", str(server.port)]
        default = runner.invoke(app, base_args)
        assert default.exit_code == 0, default.stderr
        assert default.stderr == ""
        assert "running · up 2m 5s · 0 active requests" in default.stdout
        assert "errors since startup" not in default.stdout
        assert "listening on 192.168.1.20:8080" in default.stdout
        assert "Loaded models · 4" in default.stdout

        lines = default.stdout.splitlines()
        model_a = next(line for line in lines if "[red]org/model-a" in line)
        assert "idle" in model_a and "~4m 15s" in model_a
        model_due = next(line for line in lines if "org/model-due" in line)
        assert "idle" in model_due and model_due.split()[-1] == "due"
        model_pinned = next(line for line in lines if "org/model-pinned" in line)
        assert "idle" in model_pinned and model_pinned.split()[-1] == "—"
        model_no_limit = next(line for line in lines if "org/model-no-limit" in line)
        assert "idle" in model_no_limit and model_no_limit.split()[-1] == "—"

        assert "12 requests · 184.5s audio · 9.2s processing" in default.stdout
        assert "5 requests · 31.0s audio · 3.4s processing" in default.stdout
        assert "42 requests since startup" in default.stdout

        verbose = runner.invoke(app, [*base_args, "--verbose"])
        assert verbose.exit_code == 0, verbose.stderr
        assert verbose.stderr == ""
        v_lines = verbose.stdout.splitlines()
        pinned_v = next(line for line in v_lines if "org/model-pinned" in line and "idle" in line)
        assert "1m 30s / never" in pinned_v
        no_limit_v = next(
            line for line in v_lines if "org/model-no-limit" in line and "idle" in line
        )
        assert "15s / —" in no_limit_v

        assert "Processes" in verbose.stdout
        assert any("[red]org/model-a" in line and "3.0 GB" in line for line in v_lines)
        assert any("org/model-due" in line and "250.0 MB" in line for line in v_lines)
        assert any("org/model-pinned" in line and "512 KB" in line for line in v_lines)
        # Null process entry must be omitted from the Processes table.
        proc_section = verbose.stdout.split("Processes", 1)[1].split("Traffic since startup", 1)[0]
        assert "org/model-no-limit" not in proc_section

        assert "55.0 tok/s last" in verbose.stdout
        assert "tok/s avg" not in verbose.stdout
        assert "TTFT" not in verbose.stdout


def test_status_legacy_process_falls_back_to_backend_label_when_not_single_model(
    clean_status_env: Path,
) -> None:
    payload = _load_fixture("empty.json")
    payload["process"] = {"memory_rss_bytes": 1048576, "cpu_percent": 3.0}
    runner = CliRunner()
    with _serve_status(payload) as server:
        result = runner.invoke(
            app,
            ["server", "status", "--host", "127.0.0.1", "--port", str(server.port), "--verbose"],
        )
        assert result.exit_code == 0, result.stderr
        assert any("backend" in line and "1.0 MB" in line for line in result.stdout.splitlines())


@pytest.mark.parametrize(
    "case",
    _load_fixture("exposure_variants.json"),
    ids=lambda case: case["name"],
)
def test_status_exposure_variants(clean_status_env: Path, case: dict[str, Any]) -> None:
    assert _exposure_note(case["listen"]) == case["expected_note"]
    payload = _load_fixture("empty.json")
    payload["server"]["listen"] = case["listen"]
    runner = CliRunner()
    with _serve_status(payload) as server:
        result = runner.invoke(
            app, ["server", "status", "--host", "127.0.0.1", "--port", str(server.port)]
        )
        assert result.exit_code == 0, result.stderr
        if case["expected_note"] is None:
            assert "listening on" not in result.stdout
        else:
            assert case["expected_note"] in result.stdout


def test_status_config_and_env_precedence(
    clean_status_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _load_fixture("empty.json")
    runner = CliRunner()
    with _serve_status(payload) as server:
        cfg_file = clean_status_env / "drove.toml"
        cfg_file.write_text(
            f'listen_host = "0.0.0.0"\nlisten_port = {server.port}\n',
            encoding="utf-8",
        )
        # 1. --config with 0.0.0.0 rewrites endpoint to 127.0.0.1.
        res_cfg = runner.invoke(app, ["--config", str(cfg_file), "server", "status"])
        assert res_cfg.exit_code == 0, res_cfg.stderr
        assert f"http://127.0.0.1:{server.port}/v1" in res_cfg.stdout

        # 2. DROVE_LISTEN_PORT overrides config file port.
        other_cfg = clean_status_env / "wrong-port.toml"
        other_cfg.write_text('listen_host = "127.0.0.1"\nlisten_port = 1\n', encoding="utf-8")
        monkeypatch.setenv("DROVE_LISTEN_HOST", "0.0.0.0")
        monkeypatch.setenv("DROVE_LISTEN_PORT", str(server.port))
        res_env = runner.invoke(app, ["--config", str(other_cfg), "server", "status"])
        assert res_env.exit_code == 0, res_env.stderr
        assert f"http://127.0.0.1:{server.port}/v1" in res_env.stdout

        # 3. CLI --host / --port override env vars.
        monkeypatch.setenv("DROVE_LISTEN_PORT", "1")
        res_cli = runner.invoke(
            app,
            [
                "--config",
                str(other_cfg),
                "server",
                "status",
                "--host",
                "127.0.0.1",
                "--port",
                str(server.port),
            ],
        )
        assert res_cli.exit_code == 0, res_cli.stderr
        assert f"http://127.0.0.1:{server.port}/v1" in res_cli.stdout


def test_status_offline_returns_exit_1(clean_status_env: Path) -> None:
    port = _closed_port()
    runner = CliRunner()
    result = runner.invoke(app, ["server", "status", "--host", "127.0.0.1", "--port", str(port)])
    assert result.exit_code == 1
    assert "drove / Server status" in result.stdout
    assert f"http://127.0.0.1:{port}" in result.stdout
    assert "Warning: Server is not running." in result.stderr
    assert "Next: Start the server: drove server" in result.stderr


def test_status_http_500_returns_exit_1(clean_status_env: Path) -> None:
    runner = CliRunner()
    with _serve_status(status_code=500, body=b"internal error") as server:
        result = runner.invoke(
            app, ["server", "status", "--host", "127.0.0.1", "--port", str(server.port)]
        )
        assert result.exit_code == 1
        assert "Error: Failed to connect:" in result.stderr
        assert "Next: Check drove server status and the endpoint URL." in result.stderr


@pytest.mark.parametrize("interval", ["0", "-1", "nan", "inf", "1e300"])
def test_status_invalid_watch_rejects_before_request(clean_status_env: Path, interval: str) -> None:
    payload = _load_fixture("empty.json")
    runner = CliRunner()
    with _serve_status(payload) as server:
        result = runner.invoke(
            app,
            [
                "server",
                "status",
                "--host",
                "127.0.0.1",
                "--port",
                str(server.port),
                "--watch",
                interval,
            ],
        )
        assert result.exit_code == 2
        assert server.requests == []


def test_status_watch_pipe_and_sigint_clean_exit(clean_status_env: Path) -> None:
    payload = _load_fixture("empty.json")
    env = {
        **os.environ,
        "DROVE_CONFIG": str(clean_status_env / "missing-config.toml"),
        "NO_COLOR": "1",
        "COLUMNS": "120",
    }
    env.pop("DROVE_LISTEN_HOST", None)
    env.pop("DROVE_LISTEN_PORT", None)

    with _serve_status(payload) as server:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from drove.cli import app; app()",
                "server",
                "status",
                "--host",
                "127.0.0.1",
                "--port",
                str(server.port),
                "--watch",
                "0.05",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            assert server.second_request.wait(timeout=10.0), "expected at least 2 watch polls"
            # Allow the second snapshot to flush to stdout before interrupting.
            time.sleep(0.05)
            proc.send_signal(signal.SIGINT)
            stdout, stderr = proc.communicate(timeout=5.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)

        assert proc.returncode == 0, stderr
        # Root CLI configures INFO logging to stderr, so httpx may log request lines there.
        non_httpx_stderr = [line for line in stderr.splitlines() if " INFO httpx: " not in line]
        assert non_httpx_stderr == [], stderr
        assert "\x1b" not in stdout
        assert stdout.count("running · up 0s · 0 active requests") >= 2
        assert stdout.count("Watching · Ctrl+C to stop") >= 2
