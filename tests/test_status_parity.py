"""Loopback HTTP baseline and shared-fixture tests for `drove server status`.

Locks down the exact Python CLI behavior against canonical `GET /status` JSON
fixtures under `tests/fixtures/status/` so the Go status client (Epic #301) can
be verified for byte-for-byte parity against the same fixtures and loopback server.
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
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from drove.cli import app
from drove.cli.server import _exposure_note

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "status"

_requires_go_helper = pytest.mark.skipif(
    "DROVE_TEST_GO_HELPER" not in os.environ,
    reason="set DROVE_TEST_GO_HELPER to the absolute path of a built drove-helper",
)


def _go_helper() -> Path:
    helper = Path(os.environ["DROVE_TEST_GO_HELPER"])
    assert helper.is_absolute() and helper.is_file(), f"Invalid DROVE_TEST_GO_HELPER: {helper}"
    return helper


def _go_env(
    tmp_path: Path, extra: dict[str, str] | None = None, *, config_env: bool = True
) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "NO_COLOR": "1",
        "COLUMNS": "120",
    }
    if config_env:
        env["DROVE_CONFIG"] = str(tmp_path / "missing-config.toml")
    if extra:
        env.update(extra)
    return env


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
        block_until_closed: bool = False,
    ) -> None:
        self.payload = payload
        self.status_code = status_code
        self.body = body
        self.block_until_closed = block_until_closed
        self.requests: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.second_request = threading.Event()

        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                with stub._lock:
                    stub.requests.append(self.path)
                    count = len(stub.requests)
                if count >= 2:
                    stub.second_request.set()

                if stub.block_until_closed:
                    stub._stop.wait(timeout=15.0)
                    return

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
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


@contextmanager
def _serve_status(
    payload: dict[str, Any] | None = None,
    *,
    status_code: int = 200,
    body: bytes | None = None,
    block_until_closed: bool = False,
) -> Iterator[_StubServer]:
    server = _StubServer(
        payload=payload,
        status_code=status_code,
        body=body,
        block_until_closed=block_until_closed,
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


# ---------------------------------------------------------------------------
# Cross-language parity tests (Python CLI vs standalone Go `drove-helper status`)
# ---------------------------------------------------------------------------


def _run_go_status(
    args: list[str],
    tmp_path: Path,
    *,
    extra_env: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> subprocess.CompletedProcess[str]:
    helper = _go_helper()
    return subprocess.run(
        [str(helper), "status", *args],
        capture_output=True,
        text=True,
        env=_go_env(tmp_path, extra_env),
        timeout=timeout,
    )


@_requires_go_helper
@pytest.mark.parametrize(
    "fixture_name",
    [
        "empty.json",
        "loaded_single_legacy_process.json",
        "loaded_multi_process_and_audio.json",
    ],
)
@pytest.mark.parametrize("verbose", [False, True])
def test_go_parity_canonical_fixtures(
    clean_status_env: Path, fixture_name: str, verbose: bool
) -> None:
    payload = _load_fixture(fixture_name)
    runner = CliRunner()
    with _serve_status(payload) as server:
        extra = ["--verbose"] if verbose else []
        status_args = ["--host", "127.0.0.1", "--port", str(server.port), *extra]
        py_res = runner.invoke(app, ["server", "status", *status_args])
        go_res = _run_go_status(status_args, clean_status_env)

        assert py_res.exit_code == 0, py_res.stderr
        assert go_res.returncode == 0, go_res.stderr
        assert go_res.stderr == ""
        assert "\x1b" not in go_res.stdout
        assert go_res.stdout == py_res.stdout


@_requires_go_helper
@pytest.mark.parametrize("model_count", [0, 2])
def test_go_parity_legacy_process_backend_label(clean_status_env: Path, model_count: int) -> None:
    payload = _load_fixture("empty.json")
    payload["models"] = [
        {"name": f"m{i}", "active_requests": 0, "idle_seconds": 5.0, "idle_timeout_seconds": 60}
        for i in range(model_count)
    ]
    payload["process"] = {"memory_rss_bytes": 1048576, "cpu_percent": 3.0}
    runner = CliRunner()
    with _serve_status(payload) as server:
        status_args = ["--host", "127.0.0.1", "--port", str(server.port), "--verbose"]
        py_res = runner.invoke(app, ["server", "status", *status_args])
        go_res = _run_go_status(status_args, clean_status_env)

        assert py_res.exit_code == 0, py_res.stderr
        assert go_res.returncode == 0, go_res.stderr
        assert go_res.stderr == ""
        assert go_res.stdout == py_res.stdout


@_requires_go_helper
@pytest.mark.parametrize(
    "case",
    _load_fixture("exposure_variants.json"),
    ids=lambda case: case["name"],
)
def test_go_parity_exposure_variants(clean_status_env: Path, case: dict[str, Any]) -> None:
    payload = _load_fixture("empty.json")
    payload["server"]["listen"] = case["listen"]
    runner = CliRunner()
    with _serve_status(payload) as server:
        status_args = ["--host", "127.0.0.1", "--port", str(server.port)]
        py_res = runner.invoke(app, ["server", "status", *status_args])
        go_res = _run_go_status(status_args, clean_status_env)

        assert py_res.exit_code == 0, py_res.stderr
        assert go_res.returncode == 0, go_res.stderr
        assert go_res.stderr == ""
        assert go_res.stdout == py_res.stdout


@_requires_go_helper
def test_go_parity_config_and_env_precedence(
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

        # 1. --config with 0.0.0.0 rewrite.
        py_cfg = runner.invoke(app, ["--config", str(cfg_file), "server", "status"])
        go_cfg = _run_go_status(["--config", str(cfg_file)], clean_status_env)
        assert py_cfg.exit_code == 0 and go_cfg.returncode == 0
        assert go_cfg.stdout == py_cfg.stdout

        # 2. DROVE_CONFIG env var.
        monkeypatch.setenv("DROVE_CONFIG", str(cfg_file))
        py_dcfg = runner.invoke(app, ["server", "status"])
        go_dcfg = _run_go_status([], clean_status_env, extra_env={"DROVE_CONFIG": str(cfg_file)})
        assert py_dcfg.exit_code == 0 and go_dcfg.returncode == 0
        assert go_dcfg.stdout == py_dcfg.stdout

        # 3. DROVE_LISTEN_HOST / DROVE_LISTEN_PORT override TOML config.
        wrong_cfg = clean_status_env / "wrong.toml"
        wrong_cfg.write_text('listen_host = "127.0.0.1"\nlisten_port = 1\n', encoding="utf-8")
        monkeypatch.setenv("DROVE_LISTEN_HOST", "0.0.0.0")
        monkeypatch.setenv("DROVE_LISTEN_PORT", str(server.port))
        py_env = runner.invoke(app, ["--config", str(wrong_cfg), "server", "status"])
        go_env = _run_go_status(
            ["--config", str(wrong_cfg)],
            clean_status_env,
            extra_env={"DROVE_LISTEN_HOST": "0.0.0.0", "DROVE_LISTEN_PORT": str(server.port)},
        )
        assert py_env.exit_code == 0 and go_env.returncode == 0
        assert go_env.stdout == py_env.stdout

        # 4. --host / --port override env vars.
        monkeypatch.setenv("DROVE_LISTEN_PORT", "1")
        py_cli = runner.invoke(
            app,
            [
                "--config",
                str(wrong_cfg),
                "server",
                "status",
                "--host",
                "127.0.0.1",
                "--port",
                str(server.port),
            ],
        )
        go_cli = _run_go_status(
            ["--config", str(wrong_cfg), "--host", "127.0.0.1", "--port", str(server.port)],
            clean_status_env,
            extra_env={"DROVE_LISTEN_HOST": "0.0.0.0", "DROVE_LISTEN_PORT": "1"},
        )
        assert py_cli.exit_code == 0 and go_cli.returncode == 0
        assert go_cli.stdout == py_cli.stdout

        # 5. Invalid TOML config fails with exit code 1 and empty stdout.
        bad_cfg = clean_status_env / "bad.toml"
        bad_cfg.write_text("listen_port = [unclosed\n", encoding="utf-8")
        py_bad = runner.invoke(app, ["--config", str(bad_cfg), "server", "status"])
        go_bad = _run_go_status(["--config", str(bad_cfg)], clean_status_env)
        assert py_bad.exit_code == 1 and go_bad.returncode == 1
        assert py_bad.stdout == "" and go_bad.stdout == ""
        assert "Error:" in py_bad.stderr and "Error:" in go_bad.stderr


@_requires_go_helper
def test_go_parity_offline_server(clean_status_env: Path) -> None:
    port = _closed_port()
    runner = CliRunner()
    status_args = ["--host", "127.0.0.1", "--port", str(port)]
    py_res = runner.invoke(app, ["server", "status", *status_args])
    go_res = _run_go_status(status_args, clean_status_env)

    assert py_res.exit_code == 1 and go_res.returncode == 1
    assert go_res.stdout == py_res.stdout
    assert go_res.stderr == py_res.stderr


@_requires_go_helper
def test_go_parity_http_500(clean_status_env: Path) -> None:
    runner = CliRunner()
    with _serve_status(status_code=500, body=b"internal error") as server:
        status_args = ["--host", "127.0.0.1", "--port", str(server.port)]
        py_res = runner.invoke(app, ["server", "status", *status_args])
        go_res = _run_go_status(status_args, clean_status_env)

        assert py_res.exit_code == 1 and go_res.returncode == 1
        assert py_res.stdout == "" and go_res.stdout == ""
        for stderr in (py_res.stderr, go_res.stderr):
            assert "Error: Failed to connect:" in stderr
            assert "Next: Check drove server status and the endpoint URL." in stderr


@_requires_go_helper
def test_go_parity_request_timeout(clean_status_env: Path) -> None:
    runner = CliRunner()
    with _serve_status(block_until_closed=True) as server:
        status_args = ["--host", "127.0.0.1", "--port", str(server.port)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            py_future = pool.submit(runner.invoke, app, ["server", "status", *status_args])
            go_future = pool.submit(_run_go_status, status_args, clean_status_env, timeout=10.0)
            py_res = py_future.result()
            go_res = go_future.result()

        assert py_res.exit_code == 1 and go_res.returncode == 1
        assert py_res.stdout == "" and go_res.stdout == ""
        for stderr in (py_res.stderr, go_res.stderr):
            assert "Error: Failed to connect:" in stderr
            assert "Next: Check drove server status and the endpoint URL." in stderr


@_requires_go_helper
@pytest.mark.parametrize("interval", ["0", "-1", "-0.5", "nan", "inf", "-inf", "1e999", "1e300"])
def test_go_parity_invalid_watch_intervals(clean_status_env: Path, interval: str) -> None:
    payload = _load_fixture("empty.json")
    runner = CliRunner()
    with _serve_status(payload) as server:
        status_args = [
            "--host",
            "127.0.0.1",
            "--port",
            str(server.port),
            "--watch",
            interval,
        ]
        py_res = runner.invoke(app, ["server", "status", *status_args])
        go_res = _run_go_status(status_args, clean_status_env)

        assert py_res.exit_code == 2 and go_res.returncode == 2
        assert server.requests == []


@_requires_go_helper
@pytest.mark.parametrize("verbose", [False, True])
def test_go_parity_watch_pipe_and_sigint(clean_status_env: Path, verbose: bool) -> None:
    helper = _go_helper()
    payload = _load_fixture("loaded_single_legacy_process.json")
    runner = CliRunner()

    with _serve_status(payload) as server:
        extra = ["--verbose"] if verbose else []
        # Capture the exact one-shot Python snapshot, then compare with Go watch snapshots.
        py_once = runner.invoke(
            app,
            ["server", "status", "--host", "127.0.0.1", "--port", str(server.port), *extra],
        )
        assert py_once.exit_code == 0, py_once.stderr
        expected_snapshot = (
            py_once.stdout + ("\n" if verbose else "") + "Watching · Ctrl+C to stop\n"
        )

        # Reset counter before launching Go watch process.
        server.requests.clear()
        server.second_request.clear()

        proc = subprocess.Popen(
            [
                str(helper),
                "status",
                "--host",
                "127.0.0.1",
                "--port",
                str(server.port),
                "--watch",
                "0.05",
                *extra,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_go_env(clean_status_env),
        )
        try:
            assert server.second_request.wait(timeout=10.0), "expected at least 2 Go watch polls"
            time.sleep(0.05)
            proc.send_signal(signal.SIGINT)
            stdout, stderr = proc.communicate(timeout=5.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)

        assert proc.returncode == 0, stderr
        assert stderr == ""
        assert "\x1b" not in stdout
        count = stdout.count(expected_snapshot)
        assert count >= 2, f"expected >=2 exact snapshots, got {count}:\n{stdout!r}"
        assert stdout == expected_snapshot * count
