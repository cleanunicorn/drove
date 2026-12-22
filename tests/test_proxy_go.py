"""End-to-end integration tests for the opt-in Go streaming proxy."""

from __future__ import annotations

import asyncio
import json
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from drove.config import Config
from drove.proxy_binary import (
    PROXY_BIN_ENV,
    PROXY_IMPL_ENV,
    ProxyBinaryError,
    ProxyBinaryUnavailable,
    _go_module_root,
    resolve_proxy_binary,
    resolve_proxy_selection,
    selected_proxy_impl,
)
from drove.proxy_runner import format_listen_addr, serve_with_go_proxy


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


def test_selected_proxy_impl_defaults_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROXY_IMPL_ENV, raising=False)
    assert resolve_proxy_selection() == ("go", False)
    assert selected_proxy_impl() == "go"

    monkeypatch.setenv(PROXY_IMPL_ENV, "go")
    assert resolve_proxy_selection() == ("go", True)
    assert resolve_proxy_selection("python") == ("python", True)

    monkeypatch.setenv(PROXY_IMPL_ENV, "python")
    assert resolve_proxy_selection() == ("python", True)
    assert selected_proxy_impl() == "python"
    assert resolve_proxy_selection("go") == ("go", True)

    monkeypatch.delenv(PROXY_IMPL_ENV, raising=False)
    assert resolve_proxy_selection() == ("go", False)

    with pytest.raises(ValueError, match="Unsupported proxy implementation"):
        selected_proxy_impl("rust")


def test_invalid_proxy_bin_raises_hard_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROXY_BIN_ENV, "relative/path/drove-proxy")
    with pytest.raises(ProxyBinaryError) as exc_info:
        resolve_proxy_binary()
    assert not isinstance(exc_info.value, ProxyBinaryUnavailable)


def test_cli_default_falls_back_to_python_when_go_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from drove.cli import app as cli_app

    monkeypatch.delenv(PROXY_IMPL_ENV, raising=False)
    monkeypatch.delenv(PROXY_BIN_ENV, raising=False)
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'models_dir = "{tmp_path / "models"}"\n')

    runner = CliRunner()
    with (
        patch(
            "drove.proxy_binary.resolve_proxy_binary", side_effect=ProxyBinaryUnavailable("no go")
        ),
        patch("uvicorn.run") as mock_uvicorn,
    ):
        # Implicit default falls back to Python with a warning.
        res = runner.invoke(cli_app, ["--config", str(cfg_path), "server"])
        assert res.exit_code == 0, res.output
        assert "Falling back to Python proxy" in res.output
        mock_uvicorn.assert_called_once()

        # Explicit --proxy go fails instead of falling back.
        mock_uvicorn.reset_mock()
        res_strict = runner.invoke(cli_app, ["--config", str(cfg_path), "server", "--proxy", "go"])
        assert res_strict.exit_code == 1
        mock_uvicorn.assert_not_called()

    # Invalid DROVE_PROXY_BIN always fails even without --proxy go.
    with (
        patch("drove.proxy_binary.resolve_proxy_binary", side_effect=ProxyBinaryError("bad bin")),
        patch("uvicorn.run") as mock_uvicorn,
    ):
        res_bad_bin = runner.invoke(cli_app, ["--config", str(cfg_path), "server"])
        assert res_bad_bin.exit_code == 1
        mock_uvicorn.assert_not_called()

    # Explicit --proxy python skips Go binary resolution completely.
    with (
        patch("drove.proxy_binary.resolve_proxy_binary") as mock_resolve,
        patch("uvicorn.run") as mock_uvicorn,
    ):
        res_py = runner.invoke(cli_app, ["--config", str(cfg_path), "server", "--proxy", "python"])
        assert res_py.exit_code == 0, res_py.output
        mock_resolve.assert_not_called()
        mock_uvicorn.assert_called_once()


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
