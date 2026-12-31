"""End-to-end integration tests for the Go streaming proxy."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from drove.config import Config
from drove.go_release import proxy_source_digest
from drove.proxy_binary import (
    NO_PROXY_EXIT_CODE,
    PROXY_BIN_ENV,
    ProxyBinaryError,
    _go_module_root,
    local_proxy_binary,
    resolve_proxy_binary,
)
from drove.proxy_runner import format_listen_addr, serve_with_go_proxy
from drove.server_manager import UnloadResult


def test_go_module_root_prefers_bundled_wheel_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import drove.proxy_binary as pb

    fake_pkg = tmp_path / "site-packages" / "drove"
    bundled = fake_pkg / "_go_proxy"
    bundled.mkdir(parents=True)
    (bundled / "go.mod").write_text("module example.com/test\n\ngo 1.25.0\n")
    fake_file = fake_pkg / "proxy_binary.py"
    fake_file.write_text("")
    monkeypatch.setattr(pb, "__file__", str(fake_file))

    assert _go_module_root() == bundled


def test_format_listen_addr_brackets_ipv6() -> None:
    assert format_listen_addr("127.0.0.1", 8080) == "127.0.0.1:8080"
    assert format_listen_addr("0.0.0.0", 8080) == "0.0.0.0:8080"
    assert format_listen_addr("::1", 8080) == "[::1]:8080"
    assert format_listen_addr("::", 8080) == "[::]:8080"
    assert format_listen_addr("[::1]", 8080) == "[::1]:8080"


def test_invalid_proxy_bin_raises_hard_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROXY_BIN_ENV, "relative/path/drove-proxy")
    with pytest.raises(ProxyBinaryError, match="must be an absolute path"):
        resolve_proxy_binary()


def test_server_stops_with_instructions_when_no_proxy_can_be_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from drove.cli import app as cli_app

    monkeypatch.delenv(PROXY_BIN_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'models_dir = "{tmp_path / "models"}"\n')
    with (
        patch("drove.proxy_binary.find_go_toolchain", return_value=None),
        patch("drove.proxy_binary.download_prebuilt_binary", return_value=None) as download,
        patch("drove.proxy_runner.run_go_proxy_server") as run,
    ):
        result = CliRunner().invoke(cli_app, ["--config", str(cfg_path), "server"])
    assert result.exit_code == 1
    assert "make install-go" in result.output
    run.assert_not_called()
    # An earlier timeout must not block the only way to get a proxy.
    assert download.call_args.kwargs["skip_after_timeout"] is False


class _FakeSSEHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length) if length > 0 else b""
        chunks = [
            b'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"world"}}]}\n\n',
            (
                b'data: {"choices":[],"usage":{"prompt_tokens":15,"completion_tokens":4},'
                b'"timings":{"predicted_per_second":80.0}}\n\n'
            ),
            b"data: [DONE]\n\n",
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("go") is None, reason="go toolchain not installed")
async def test_go_proxy_end_to_end_sse_stats_and_observe(tmp_path: Path) -> None:
    backend = ThreadingHTTPServer(("127.0.0.1", 0), _FakeSSEHandler)
    backend_port = backend.server_address[1]
    backend_url = f"http://127.0.0.1:{backend_port}"
    backend_thread = Thread(target=backend.serve_forever, args=(0.01,), daemon=True)
    backend_thread.start()

    proxy_bin = resolve_proxy_binary()
    config = Config(
        listen_host="127.0.0.1",
        listen_port=0,
        models_dir=tmp_path / "models",
        observe=True,
        observe_dir=tmp_path / "observe",
    )

    mock_mgr = MagicMock()
    mock_mgr.is_running = True
    mock_mgr.loaded_models = ["demo"]
    mock_mgr.ensure_running = AsyncMock(return_value="slot-e2e")
    mock_mgr.fallback_model = AsyncMock(return_value="demo")
    mock_mgr.request_started = MagicMock(return_value="slot-fb")
    mock_mgr.record_request = MagicMock()
    mock_mgr.request_finished = MagicMock()
    mock_mgr.base_url_for = MagicMock(return_value=backend_url)
    mock_mgr.request_context_length = MagicMock(return_value=16384)
    mock_mgr.get_all_model_info = MagicMock(return_value={"demo": {"status": "running"}})
    mock_mgr.get_process_stats = MagicMock(return_value={})
    mock_mgr.context_snapshot = MagicMock(return_value={"demo": 16384})
    mock_mgr.prune_prompt_cache = MagicMock()
    mock_mgr.unload = AsyncMock(
        return_value=UnloadResult(unloaded=["demo"], busy=[], not_loaded=[])
    )
    mock_mgr.stop = AsyncMock()

    ready = asyncio.Event()
    stop = asyncio.Event()
    bound: list[str] = []
    ready_callbacks: list[str] = []

    try:
        with patch("drove.proxy.ServerManager", return_value=mock_mgr):
            runner = asyncio.create_task(
                serve_with_go_proxy(
                    config,
                    proxy_bin=proxy_bin,
                    ready_event=ready,
                    bound_addr_out=bound,
                    stop_event=stop,
                    on_ready=ready_callbacks.append,
                )
            )
            await asyncio.wait_for(ready.wait(), timeout=10.0)
            assert ready_callbacks == bound
            base_url = f"http://{bound[0]}"

            async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
                # 1. /health passthrough
                health = await client.get("/health")
                assert health.status_code == 200
                assert health.json()["status"] == "ok"

                # 2. Streaming SSE through Go -> Python control -> fake backend
                lines: list[str] = []
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"model": "demo", "stream": True},
                ) as resp:
                    assert resp.status_code == 200
                    assert resp.headers.get("x-drove-context-length") == "16384"
                    async for line in resp.aiter_lines():
                        if line:
                            lines.append(line)

                assert len(lines) == 4
                assert lines[-1] == "data: [DONE]"

                # 3. Verify /status reflects settled tokens, zero active requests
                for _ in range(50):
                    status = (await client.get("/status")).json()
                    if status["requests"]["active"] == 0 and status["tokens"]["completion"] == 4:
                        break
                    await asyncio.sleep(0.02)

                assert status["requests"]["total"] == 1
                assert status["requests"]["active"] == 0
                assert status["requests"]["errors"] == 0
                assert status["tokens"]["prompt"] == 15
                assert status["tokens"]["completion"] == 4
                assert status["tokens"]["speed"]["last_tok_per_sec"] == 80.0

                # 4. Startup error (404) passthrough without leaking slot
                mock_mgr.ensure_running = AsyncMock(side_effect=FileNotFoundError("nope"))
                err_resp = await client.post(
                    "/v1/chat/completions",
                    json={"model": "missing"},
                )
                assert err_resp.status_code == 404
                assert "not found" in json.loads(err_resp.text)["detail"]

                # 5. POST /unload forwards JSON body to Python control plane; GET returns 405
                unload_resp = await client.post("/unload", json={"model": "demo"})
                assert unload_resp.status_code == 200
                assert unload_resp.json() == {"unloaded": ["demo"], "busy": [], "not_loaded": []}
                mock_mgr.unload.assert_awaited_once_with("demo", force=False)

                bad_method = await client.get("/unload")
                assert bad_method.status_code == 405
                assert "POST" in bad_method.headers.get("allow", "")

            stop.set()
            await asyncio.wait_for(runner, timeout=10.0)

        # Observe record was drained and saved on shutdown.
        saved = list((tmp_path / "observe").rglob("*.json"))
        assert len(saved) == 1
        mock_mgr.request_finished.assert_called_once_with("demo", "slot-e2e")
    finally:
        backend.shutdown()
        backend.server_close()


class _SlowSSEHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length) if length > 0 else b""
        chunk = b'data: {"choices":[{"delta":{"content":"part1"}}]}\n\n'
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
            # Keep writing until client disconnects.
            for _ in range(100):
                import time

                time.sleep(0.05)
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
        except OSError:
            return


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("go") is None, reason="go toolchain not installed")
async def test_go_proxy_midstream_disconnect_releases_without_error(tmp_path: Path) -> None:
    backend = ThreadingHTTPServer(("127.0.0.1", 0), _SlowSSEHandler)
    backend_url = f"http://127.0.0.1:{backend.server_address[1]}"
    Thread(target=backend.serve_forever, args=(0.01,), daemon=True).start()

    proxy_bin = resolve_proxy_binary()
    config = Config(
        listen_host="127.0.0.1",
        listen_port=0,
        models_dir=tmp_path / "models",
        observe=False,
    )

    mock_mgr = MagicMock()
    mock_mgr.is_running = True
    mock_mgr.loaded_models = ["demo"]
    mock_mgr.ensure_running = AsyncMock(return_value="slot-disc")
    mock_mgr.record_request = MagicMock()
    mock_mgr.request_finished = MagicMock()
    mock_mgr.base_url_for = MagicMock(return_value=backend_url)
    mock_mgr.request_context_length = MagicMock(return_value=4096)
    mock_mgr.get_all_model_info = MagicMock(return_value={})
    mock_mgr.get_process_stats = MagicMock(return_value={})
    mock_mgr.context_snapshot = MagicMock(return_value={})
    mock_mgr.prune_prompt_cache = MagicMock()
    mock_mgr.stop = AsyncMock()

    ready = asyncio.Event()
    stop = asyncio.Event()
    bound: list[str] = []
    ready_callbacks: list[str] = []

    try:
        with patch("drove.proxy.ServerManager", return_value=mock_mgr):
            runner = asyncio.create_task(
                serve_with_go_proxy(
                    config,
                    proxy_bin=proxy_bin,
                    ready_event=ready,
                    bound_addr_out=bound,
                    stop_event=stop,
                    on_ready=ready_callbacks.append,
                )
            )
            await asyncio.wait_for(ready.wait(), timeout=10.0)
            assert ready_callbacks == bound
            base_url = f"http://{bound[0]}"

            async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"model": "demo", "stream": True},
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if line:
                            break  # Abort immediately after first SSE line.

                status: dict[str, object] = {}
                for _ in range(50):
                    status = (await client.get("/status")).json()
                    reqs = status["requests"]
                    assert isinstance(reqs, dict)
                    if reqs["active"] == 0:
                        break
                    await asyncio.sleep(0.02)

                assert status["requests"] == {"total": 1, "active": 0, "errors": 0}

            stop.set()
            await asyncio.wait_for(runner, timeout=10.0)

        mock_mgr.request_finished.assert_called_once_with("demo", "slot-disc")
    finally:
        backend.shutdown()
        backend.server_close()


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [0, 3])
async def test_proxy_crash_fails_the_server_but_a_signalled_exit_does_not(
    tmp_path: Path, code: int
) -> None:
    """Service managers restart drove only after a failed exit."""
    fake = tmp_path / "drove-proxy"
    # Arguments: --listen ADDR --control-socket PATH --ready-fd FD
    fake.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "os.write(int(sys.argv[6]), b'127.0.0.1:1\\n')\n"
        f"sys.exit({code})\n"
    )
    fake.chmod(0o755)
    config = Config(models_dir=tmp_path / "models", observe=False)
    run = serve_with_go_proxy(config, proxy_bin=fake, stop_event=asyncio.Event())

    if code:
        with pytest.raises(RuntimeError, match=rf"exited unexpectedly \(exit code {code}\)"):
            await asyncio.wait_for(run, timeout=10.0)
    else:
        await asyncio.wait_for(run, timeout=10.0)


@pytest.mark.parametrize(
    ("script", "stale"),
    [
        ("echo {digest}", False),
        ("echo " + "0" * 64, True),
        # Builds from before --source-digest existed.
        ("echo 'flag provided but not defined' >&2; exit 2", True),
    ],
)
def test_outdated_standalone_proxy_is_used_with_a_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    script: str,
    stale: bool,
) -> None:
    monkeypatch.delenv(PROXY_BIN_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    standalone = tmp_path / ".local/bin/drove-proxy"
    standalone.parent.mkdir(parents=True)
    digest = proxy_source_digest(_go_module_root())
    standalone.write_text("#!/bin/sh\n" + script.format(digest=digest) + "\n")
    standalone.chmod(0o755)

    assert resolve_proxy_binary() == standalone
    assert ("make install-go-proxy" in capsys.readouterr().err) is stale


@pytest.mark.parametrize(
    "script",
    ["#!/missing/interpreter\n", "#!/bin/sh\nexit 1\n", "#!/bin/sh\nkill -TERM $$\n"],
)
def test_module_reports_an_unusable_standalone_proxy_to_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str
) -> None:
    monkeypatch.delenv(PROXY_BIN_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    standalone = tmp_path / ".local/bin/drove-proxy"
    standalone.parent.mkdir(parents=True)
    standalone.write_text(script)
    standalone.chmod(0o755)

    result = subprocess.run(
        [sys.executable, "-I", "-m", "drove.proxy_binary"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == NO_PROXY_EXIT_CODE
    assert "cannot start yet" in result.stderr
    assert str(standalone) in result.stderr
    assert "make install-go-proxy" in result.stderr


def test_standalone_proxy_timeout_blocks_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PROXY_BIN_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    standalone = tmp_path / ".local/bin/drove-proxy"
    standalone.parent.mkdir(parents=True)
    standalone.touch(mode=0o755)
    with (
        patch(
            "drove.proxy_binary.subprocess.run", side_effect=subprocess.TimeoutExpired("proxy", 5)
        ),
        pytest.raises(ProxyBinaryError, match="timed out"),
    ):
        resolve_proxy_binary()


@pytest.mark.skipif(shutil.which("go") is None, reason="go toolchain not installed")
def test_local_build_reports_the_sources_it_came_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PROXY_BIN_ENV, raising=False)
    # Keep Go's build cache while moving drove's.
    monkeypatch.setattr("drove.proxy_binary.Path.home", lambda: tmp_path)
    monkeypatch.setenv("DROVE_NO_PREBUILT_BINARIES", "1")
    built = resolve_proxy_binary()
    standalone = tmp_path / ".local/bin/drove-proxy"
    standalone.parent.mkdir(parents=True)
    shutil.copy2(built, standalone)
    local = local_proxy_binary()
    assert local is not None
    assert local.path == standalone
    assert local.problem is None


def test_module_reports_a_missing_proxy_to_upgrade(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "drove.proxy_binary"],
        env={**os.environ, PROXY_BIN_ENV: str(tmp_path / "missing")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == NO_PROXY_EXIT_CODE
    assert "cannot start yet" in result.stderr
