"""Exercise HTTPX's real proxy selection with loopback listeners only."""

import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from drove.chat_http import chat_http_options
from drove.chat_models import CatalogError, ChatModel, fetch_models, fetch_models_async
from drove.config import Config
from drove.headless import HeadlessRun, run_headless
from drove.proxy import create_app
from drove.server_manager import ServerManager, _ModelInstance
from drove.tui import GoChat


@contextmanager
def recording_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body):
            requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(b'[{"id":0}]' if self.path.endswith("/slots") else b'{"data":[{"id":"m"}]}')

        def do_CONNECT(self):
            # Record the tunnel request without connecting to any remote host.
            requests.append((self.path, self.headers.get("Authorization")))
            self.send_error(403)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if "/slots/" in self.path:
                return self.reply(b'{"n_saved":1,"n_restored":1}')
            self.reply(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n')

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def proxy_requests(monkeypatch):
    with recording_server() as (proxy, requests):
        for key in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
            monkeypatch.delenv(key.upper(), raising=False)
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("http_proxy", proxy)
        monkeypatch.setenv("https_proxy", proxy)
        yield requests


@pytest.mark.parametrize("remote", [False, True])
async def test_chat_and_model_discovery_route_by_endpoint(tmp_path, proxy_requests, remote):
    with recording_server() as (local, direct):
        endpoint = "http://chat.test" if remote else local
        assert fetch_models(endpoint, "key") == [ChatModel("m")]
        assert await fetch_models_async(endpoint, "key") == [ChatModel("m")]

        chat = GoChat(endpoint, "m", tmp_path, None, api_key="key")
        history = [{"role": "user", "content": "hello"}]
        for stream in (chat._stream_chat, chat._stream_summary):
            events = [event async for event in stream(history)]
            assert {"kind": "content", "chunk": "hi"} in events
        run = HeadlessRun(endpoint, "m", "hello", tmp_path, api_key="key")
        assert await run_headless(run, stdout=StringIO()) == 0

    # A forward proxy receives absolute URLs, a direct server receives paths.
    prefix = endpoint if remote else ""
    expected = [
        (f"{prefix}/v1/models", "Bearer key"),
        (f"{prefix}/v1/models", "Bearer key"),
        (f"{prefix}/v1/chat/completions", "Bearer key"),
        (f"{prefix}/v1/chat/completions", "Bearer key"),
        (f"{prefix}/v1/chat/completions", "Bearer key"),
    ]
    assert direct == ([] if remote else expected)
    assert proxy_requests == (expected if remote else [])


def test_remote_https_uses_proxy_without_sending_the_api_key_to_it(proxy_requests):
    with pytest.raises(CatalogError) as error:
        fetch_models("https://chat.test", "key")
    assert isinstance(error.value.__cause__, httpx.ProxyError)
    assert proxy_requests == [("chat.test:443", None)]


@pytest.mark.parametrize("host", ["LOCALHOST.", "127.5.5.5", "[::1]"])
def test_local_https_bypasses_proxies_and_keeps_certificate_settings(host):
    with patch("httpx.create_ssl_context") as create_context:
        options = chat_http_options(f"https://{host}:8443/api")
    create_context.assert_called_once_with()
    assert options == {"trust_env": False, "verify": create_context.return_value}


def test_python_proxy_forwards_directly_to_worker(tmp_path, proxy_requests):
    app = create_app(Config(models_dir=tmp_path, prompt_cache=False))
    with (
        recording_server() as (worker, direct),
        patch.object(app.state.manager, "ensure_running", new_callable=AsyncMock),
        patch.object(app.state.manager, "base_url_for", return_value=worker),
        TestClient(app) as client,
    ):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": []},
            headers={"Authorization": "Bearer key"},
        )
        assert response.status_code == 200
    assert direct == [("/v1/chat/completions", "Bearer key")]
    assert proxy_requests == []


async def test_worker_health_and_prompt_cache_bypass_proxies(tmp_path, proxy_requests):
    config = Config(
        models_dir=tmp_path,
        llama_server_host="127.0.0.1",
        prompt_cache=True,
        startup_timeout_seconds=5,
    )
    manager = ServerManager(config)
    with recording_server() as (worker, direct):
        inst = _ModelInstance(
            "m", Mock(returncode=None), httpx.URL(worker).port, tmp_path / "m.gguf", (0.0, 0.0)
        )
        await manager._wait_for_health(inst)
        await manager._save_prompt_cache(inst)
        (tmp_path / "slot-0.bin").touch()
        await manager._restore_prompt_cache(inst, tmp_path)
    assert [path for path, _ in direct] == [
        "/health",
        "/props",
        "/slots",
        "/slots/0?action=save",
        "/slots/0?action=restore",
    ]
    assert proxy_requests == []
