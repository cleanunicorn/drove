"""Contract, fault-injection, isolation, and rollback tests for `DROVE_STATUS_IMPL`."""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from typer.testing import CliRunner

from drove import helper_binary
from drove.cli import app, status_go
from drove.helper_binary import (
    HelperBinaryError,
    HelperBinaryUnavailable,
    resolve_helper_binary,
)

_FIXTURE = (
    Path(__file__).parent / "fixtures" / "status" / "loaded_single_legacy_process.json"
).read_text(encoding="utf-8")


@contextmanager
def _serve(payload: dict[str, Any] | None = None, *, status_code: int = 200) -> Iterator[int]:
    raw = json.dumps(payload).encode("utf-8") if payload is not None else _FIXTURE.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5.0)


def _closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def status_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("DROVE_CONFIG", str(tmp_path / "missing-config.toml"))
    monkeypatch.delenv("DROVE_LISTEN_HOST", raising=False)
    monkeypatch.delenv("DROVE_LISTEN_PORT", raising=False)
    monkeypatch.delenv("DROVE_STATUS_IMPL", raising=False)
    monkeypatch.delenv("DROVE_GO_HELPER", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "120")
    return tmp_path


def _write_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> Path:
    script = tmp_path / "test status helper"
    calls = tmp_path / "calls"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys, time\n"
        "assert sys.argv[1] == 'status', sys.argv\n"
        f"with open({str(calls)!r}, 'a') as f: print(os.getpid(), file=f)\n" + body,
        encoding="utf-8",
    )
    script.chmod(0o700)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("DROVE_GO_HELPER", str(script))
    return calls


def test_default_python_and_unknown_mode_never_start_helper(
    status_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _write_helper(status_env, monkeypatch, "print('drove / Server\\nfake')")
    runner = CliRunner()
    with _serve() as port:
        args = ["server", "status", "--host", "127.0.0.1", "--port", str(port)]
        default = runner.invoke(app, args)
        assert default.exit_code == 0 and default.stderr == ""
        assert "qwen3:8b" in default.stdout
        assert not calls.exists()

        explicit_py = runner.invoke(app, args, env={"DROVE_STATUS_IMPL": "python"})
        assert (explicit_py.exit_code, explicit_py.stdout, explicit_py.stderr) == (
            0,
            default.stdout,
            "",
        )
        assert not calls.exists()

        unknown = runner.invoke(app, args, env={"DROVE_STATUS_IMPL": "typo"})
        assert unknown.exit_code == 0 and unknown.stdout == default.stdout
        assert "unknown DROVE_STATUS_IMPL" in unknown.stderr
        assert "Using Python" in unknown.stderr
        assert not calls.exists()


@pytest.mark.parametrize("helper", ["", "drove-helper", "/does/not/exist/drove-helper"])
@pytest.mark.parametrize("mode", ["compare", "go"])
def test_invalid_helper_override_falls_back(
    status_env: Path, helper: str, mode: str
) -> None:
    runner = CliRunner()
    with _serve() as port:
        args = ["server", "status", "--host", "127.0.0.1", "--port", str(port)]
        baseline = runner.invoke(app, args)
        result = runner.invoke(
            app,
            args,
            env={"DROVE_STATUS_IMPL": mode, "DROVE_GO_HELPER": helper},
        )
        assert result.exit_code == 0 and result.stdout == baseline.stdout
        assert "Using Python" in result.stderr


@pytest.mark.parametrize("mode", ["compare", "go"])
def test_unavailable_bundled_helper_falls_back(
    status_env: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setattr(
        status_go,
        "resolve_helper_binary",
        Mock(side_effect=HelperBinaryUnavailable("Go 1.25 or newer is needed")),
    )
    runner = CliRunner()
    with _serve() as port:
        args = ["server", "status", "--host", "127.0.0.1", "--port", str(port)]
        baseline = runner.invoke(app, args)
        result = runner.invoke(app, args, env={"DROVE_STATUS_IMPL": mode})
        assert result.exit_code == 0 and result.stdout == baseline.stdout
        assert "Go 1.25 or newer is needed" in result.stderr
        assert "Using Python" in result.stderr


def test_helper_module_root_prefers_bundled_wheel_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pkg = tmp_path / "site-packages" / "drove"
    bundled = fake_pkg / "_go_proxy"
    (bundled / "cmd" / "drove-helper").mkdir(parents=True)
    (bundled / "go.mod").write_text("module example.com/test\n\ngo 1.25.0\n", encoding="utf-8")
    fake_file = fake_pkg / "helper_binary.py"
    fake_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(helper_binary, "__file__", str(fake_file))

    assert helper_binary._go_module_root() == bundled


def test_resolve_helper_binary_precedence_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("DROVE_GO_HELPER", raising=False)

    # Standalone ~/.local/bin/drove-helper is used when present.
    local_bin = home / ".local" / "bin" / "drove-helper"
    local_bin.parent.mkdir(parents=True)
    local_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    local_bin.chmod(0o700)
    assert resolve_helper_binary() == local_bin

    # Explicit DROVE_GO_HELPER takes precedence over ~/.local/bin/drove-helper.
    explicit = tmp_path / "custom-helper"
    explicit.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    explicit.chmod(0o700)
    monkeypatch.setenv("DROVE_GO_HELPER", str(explicit))
    assert resolve_helper_binary() == explicit

    # Invalid overrides raise HelperBinaryError.
    for bad in ("", "relative/drove-helper", str(tmp_path / "missing")):
        monkeypatch.setenv("DROVE_GO_HELPER", bad)
        with pytest.raises(HelperBinaryError):
            resolve_helper_binary()


@pytest.mark.parametrize("verbose", [False, True])
def test_compare_always_renders_python(
    status_env: Path, monkeypatch: pytest.MonkeyPatch, verbose: bool
) -> None:
    runner = CliRunner()
    with _serve() as port:
        args = ["server", "status", "--host", "127.0.0.1", "--port", str(port)]
        if verbose:
            args.append("--verbose")
        expected = runner.invoke(app, args)
        assert expected.exit_code == 0 and expected.stderr == ""

        # Matching helper produces no warnings.
        calls = _write_helper(
            status_env,
            monkeypatch,
            f"sys.stdout.write({expected.stdout!r})\n",
        )
        monkeypatch.setenv("DROVE_STATUS_IMPL", "compare")
        equal = runner.invoke(app, args)
        assert (equal.exit_code, equal.stdout, equal.stderr) == (0, expected.stdout, "")
        assert len(calls.read_text().splitlines()) == 1

        # Divergent stdout still renders Python and reports sanitized counts only.
        _write_helper(
            status_env,
            monkeypatch,
            "sys.stdout.write('drove / Server\\nhttp://secret.internal/v1\\nprivate-model\\n')\n",
        )
        diff_out = runner.invoke(app, args)
        assert (diff_out.exit_code, diff_out.stdout) == (0, expected.stdout)
        assert "Status mismatch in stdout" in diff_out.stderr
        assert "Using Python" in diff_out.stderr
        assert "secret.internal" not in diff_out.stderr
        assert "private-model" not in diff_out.stderr

        # Divergent exit code (Go reports offline while Python succeeded).
        _write_helper(
            status_env,
            monkeypatch,
            "sys.stdout.write('drove / Server status\\nhttp://127.0.0.1:1\\n\\n')\n"
            "sys.stderr.write('Warning: Server is not running.\\n')\n"
            "sys.stderr.write('Next: Start the server: drove server\\n')\n"
            "sys.exit(1)\n",
        )
        diff_exit = runner.invoke(app, args)
        assert (diff_exit.exit_code, diff_exit.stdout) == (0, expected.stdout)
        assert "exit code (Python 0, Go 1)" in diff_exit.stderr


def test_compare_rejects_watch_and_falls_back(
    status_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _write_helper(status_env, monkeypatch, "sys.exit(0)")
    monkeypatch.setenv("DROVE_STATUS_IMPL", "compare")
    monkeypatch.setattr("drove.cli.server.time.sleep", Mock(side_effect=KeyboardInterrupt))
    runner = CliRunner()
    with _serve() as port:
        result = runner.invoke(
            app,
            ["server", "status", "--host", "127.0.0.1", "--port", str(port), "--watch", "0.1"],
        )
        assert result.exit_code == 0
        assert "compare mode does not support --watch" in result.stderr
        assert "qwen3:8b" in result.stdout
        assert not calls.exists()


def test_go_mode_forwards_valid_success_offline_and_http_error(
    status_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_python_fetches(*args: object, **kwargs: object) -> None:
        pytest.fail("Python httpx.get must not run when Go helper succeeds or reports valid error")

    monkeypatch.setattr(httpx, "get", fail_if_python_fetches)
    monkeypatch.setenv("DROVE_STATUS_IMPL", "go")
    runner = CliRunner()

    # Valid exit 0 status output.
    _write_helper(
        status_env,
        monkeypatch,
        "sys.stdout.write('drove / Server\\nhttp://127.0.0.1:8080/v1\\n\\nfrom-go\\n')\n",
    )
    ok = runner.invoke(app, ["server", "status", "--host", "127.0.0.1", "--port", "8080"])
    assert ok.exit_code == 0 and ok.stderr == "" and "from-go" in ok.stdout

    # Valid offline exit 1.
    _write_helper(
        status_env,
        monkeypatch,
        "sys.stdout.write('drove / Server status\\nhttp://127.0.0.1:8080\\n\\n')\n"
        "sys.stderr.write('Warning: Server is not running.\\n')\n"
        "sys.stderr.write('Next: Start the server: drove server\\n')\n"
        "sys.exit(1)\n",
    )
    offline = runner.invoke(app, ["server", "status", "--host", "127.0.0.1", "--port", "8080"])
    assert offline.exit_code == 1
    assert "drove / Server status" in offline.stdout
    assert "Warning: Server is not running." in offline.stderr
    assert "Using Python" not in offline.stderr

    # Valid HTTP error exit 1.
    _write_helper(
        status_env,
        monkeypatch,
        "sys.stderr.write('Error: Failed to connect: HTTP 500\\n')\n"
        "sys.stderr.write('Next: Check drove server status and the endpoint URL.\\n')\n"
        "sys.exit(1)\n",
    )
    http_err = runner.invoke(app, ["server", "status", "--host", "127.0.0.1", "--port", "8080"])
    assert http_err.exit_code == 1
    assert http_err.stdout == ""
    assert "Error: Failed to connect:" in http_err.stderr
    assert "Using Python" not in http_err.stderr


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("print('usage: drove-helper inventory', file=sys.stderr); sys.exit(1)", "helper failed"),
        ("print('private secret details', file=sys.stderr); sys.exit(1)", "helper failed"),
        ("print('bad usage', file=sys.stderr); sys.exit(2)", "helper failed"),
        ("print('private unexpected output')", "invalid reply"),
        ("sys.stdout.buffer.write(b'\\xff\\xfe')", "invalid reply"),
        ("print('x' * 4096)", "reply too large"),
        ("print('x' * 4096, file=sys.stderr)", "reply too large"),
        ("time.sleep(30)", "timed out"),
        ("os.close(1); time.sleep(30)", "timed out"),
    ],
)
@pytest.mark.parametrize("mode", ["compare", "go"])
def test_failure_is_bounded_and_reaped(
    status_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    body: str,
    reason: str,
) -> None:
    monkeypatch.setattr(status_go, "_TIMEOUT", 0.5)
    monkeypatch.setattr(status_go, "_MAX_OUTPUT", 1024)
    calls = _write_helper(status_env, monkeypatch, body)
    runner = CliRunner()
    with _serve() as port:
        args = ["server", "status", "--host", "127.0.0.1", "--port", str(port)]
        baseline = runner.invoke(app, args)
        result = runner.invoke(app, args, env={"DROVE_STATUS_IMPL": mode})
        assert result.exit_code == 0 and result.stdout == baseline.stdout
        assert reason in result.stderr and "Using Python" in result.stderr
        assert len(result.stderr) < 200 and "private" not in result.stderr
        with pytest.raises(ChildProcessError):
            os.waitpid(int(calls.read_text().strip()), os.WNOHANG)


def test_rollback_and_watch_dispatch(status_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    with _serve() as port:
        args = ["server", "status", "--host", "127.0.0.1", "--port", str(port)]
        calls = _write_helper(
            status_env,
            monkeypatch,
            "sys.stdout.write('drove / Server\\nhttp://127.0.0.1/v1\\n\\nfrom-go-helper\\n')\n",
        )
        monkeypatch.setenv("DROVE_STATUS_IMPL", "go")

        # Go mode runs helper once.
        res_go = runner.invoke(app, args)
        assert res_go.exit_code == 0 and "from-go-helper" in res_go.stdout and res_go.stderr == ""
        assert len(calls.read_text().splitlines()) == 1

        # Watch mode forwards --watch and streams helper output.
        res_watch = runner.invoke(app, [*args, "--watch", "0.25"])
        assert res_watch.exit_code == 0 and "from-go-helper" in res_watch.stdout
        assert len(calls.read_text().splitlines()) == 2

        # Rollback via DROVE_STATUS_IMPL=python.
        monkeypatch.setenv("DROVE_STATUS_IMPL", "python")
        res_py = runner.invoke(app, args)
        assert res_py.exit_code == 0 and "qwen3:8b" in res_py.stdout and res_py.stderr == ""
        assert len(calls.read_text().splitlines()) == 2

        # Rollback via unset and removing the helper binary.
        monkeypatch.delenv("DROVE_STATUS_IMPL")
        Path(os.environ["DROVE_GO_HELPER"]).unlink()
        res_removed = runner.invoke(app, args)
        assert (res_removed.exit_code, res_removed.stdout, res_removed.stderr) == (
            0,
            res_py.stdout,
            "",
        )

        # Watch mode with missing helper falls back cleanly to Python before output.
        monkeypatch.setenv("DROVE_STATUS_IMPL", "go")
        monkeypatch.setattr("drove.cli.server.time.sleep", Mock(side_effect=KeyboardInterrupt))
        res_watch_fb = runner.invoke(app, [*args, "--watch", "0.1"])
        assert res_watch_fb.exit_code == 0
        assert "not an executable file" in res_watch_fb.stderr
        assert "qwen3:8b" in res_watch_fb.stdout


@pytest.mark.skipif("DROVE_TEST_GO_HELPER" not in os.environ, reason="requires built Go helper")
@pytest.mark.parametrize("mode", ["compare", "go"])
@pytest.mark.parametrize("verbose", [False, True])
def test_real_helper_cli(
    status_env: Path, monkeypatch: pytest.MonkeyPatch, mode: str, verbose: bool
) -> None:
    def unexpected_fallback(*args: object, **kwargs: object) -> None:
        pytest.fail("the Go result must be used without falling back to Python")

    runner = CliRunner()
    with _serve() as port:
        args = ["server", "status", "--host", "127.0.0.1", "--port", str(port)]
        if verbose:
            args.append("--verbose")
        expected = runner.invoke(app, args)
        assert expected.exit_code == 0 and expected.stderr == ""

        monkeypatch.setenv("DROVE_GO_HELPER", os.environ["DROVE_TEST_GO_HELPER"])
        monkeypatch.setenv("DROVE_STATUS_IMPL", mode)
        if mode == "go":
            monkeypatch.setattr(httpx, "get", unexpected_fallback)
        result = runner.invoke(app, args)
        assert (result.exit_code, result.stdout, result.stderr) == (0, expected.stdout, "")


@pytest.mark.skipif("DROVE_TEST_GO_HELPER" not in os.environ, reason="requires built Go helper")
@pytest.mark.parametrize("mode", ["compare", "go"])
def test_real_helper_cli_offline(
    status_env: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    def unexpected_fallback(*args: object, **kwargs: object) -> None:
        pytest.fail("the Go offline result must be used without falling back to Python")

    port = _closed_port()
    args = ["server", "status", "--host", "127.0.0.1", "--port", str(port)]
    runner = CliRunner()
    expected = runner.invoke(app, args)
    assert expected.exit_code == 1

    monkeypatch.setenv("DROVE_GO_HELPER", os.environ["DROVE_TEST_GO_HELPER"])
    monkeypatch.setenv("DROVE_STATUS_IMPL", mode)
    if mode == "go":
        monkeypatch.setattr(httpx, "get", unexpected_fallback)
    result = runner.invoke(app, args)
    assert (result.exit_code, result.stdout, result.stderr) == (
        1,
        expected.stdout,
        expected.stderr,
    )


@pytest.mark.skipif("DROVE_TEST_GO_HELPER" not in os.environ, reason="requires Go toolchain")
def test_real_helper_auto_build_without_override(
    status_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_fallback(*args: object, **kwargs: object) -> None:
        pytest.fail("auto-built Go helper must be used without falling back to Python")

    home = status_env / "auto-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("DROVE_GO_HELPER", raising=False)

    runner = CliRunner()
    with _serve() as port:
        args = ["server", "status", "--host", "127.0.0.1", "--port", str(port)]
        expected = runner.invoke(app, args)
        assert expected.exit_code == 0 and expected.stderr == ""

        monkeypatch.setenv("DROVE_STATUS_IMPL", "go")
        monkeypatch.setattr(httpx, "get", unexpected_fallback)

        first = runner.invoke(app, args)
        assert first.exit_code == 0 and first.stdout == expected.stdout
        assert "Building the Go helper" in first.stderr

        # Second invocation reuses the cached binary with empty stderr.
        second = runner.invoke(app, args)
        assert (second.exit_code, second.stdout, second.stderr) == (0, expected.stdout, "")
        cached = list((home / ".cache" / "drove" / "helper").glob("*/drove-helper"))
        assert len(cached) == 1 and os.access(cached[0], os.X_OK)
