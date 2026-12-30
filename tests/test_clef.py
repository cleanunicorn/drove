"""Clef integration with two real child HTTP servers and no model downloads."""

import asyncio
import os
import sys
import time
from pathlib import Path

import psutil
import pytest
from fastapi.testclient import TestClient

from drove.config import Config
from drove.integrations import collect_model_specs
from drove.server_manager import ServerManager
from drove.workers.clef import validate_files
from tests.proxy_helpers import control_app, forward

_SERVER = """
import json, os, sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import urlopen

def arg(key):
    return sys.argv[sys.argv.index(key) + 1]

role = Path(sys.argv[0]).name
root = Path(__file__).parent
if role == 'clef2':
    assert sys.argv[1] == 'serve'
    assert arg('--name') == 'decision'
    assert arg('--max-length') == '1024'
    assert Path(arg('--gguf')).parent == Path(arg('--head-dir'))
    assert urlopen(arg('--llama-url') + '/health').status == 200
else:
    assert os.environ['CLEF2_EMBD_OUT_BASE'] == '1'
    assert '--embeddings' in sys.argv and arg('--pooling') == 'none'
    assert arg('-b') == arg('-ub') == arg('-c') == '1024'
    if '--fit' in sys.argv and arg('--fit') == 'on':
        assert '-ngl' not in sys.argv and arg('--fit-target') == '1536'
        (root / "fit.attempt").touch()
        if os.getenv("GPU_ERROR"):
            sys.exit(os.environ["GPU_ERROR"])
    else:
        assert arg('-ngl') == '0'
        if '--fit' in sys.argv:
            assert arg('--fit') == 'off' and arg('--device') == 'none'
            (root / 'cpu.attempt').touch()
(root / (role + '.pid')).write_text(str(os.getpid()))
if os.getenv('FAIL_ROLE') == role:
    sys.exit(7)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        ready = os.getenv('UNHEALTHY') != role
        self.send_response(200 if ready and self.path == '/health' else 503)
        self.end_headers()

    def do_POST(self):
        assert self.path == '/v1/systemone' and role == 'clef2'
        body = json.loads(self.rfile.read(int(self.headers['content-length'])))
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

HTTPServer((arg('--host'), int(arg('--port'))), Handler).serve_forever()
"""


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    root = tmp_path / "decision"
    root.mkdir()
    for name in (
        "model.gguf",
        "joint_head.safetensors",
        "joint_head_config.json",
        "tokenizer.json",
    ):
        (root / name).touch()
    (root / "model.toml").write_text('backend = "clef"\nctx_size = 1024\nn_gpu_layers = 0\n')
    for command in ("patched", "clef2"):
        path = tmp_path / command
        path.write_text(f"#!{sys.executable}\n" + _SERVER)
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("DROVE_CLEF_LLAMA_SERVER_BIN", str(tmp_path / "patched"))
    return Config(models_dir=tmp_path, startup_timeout_seconds=10, prompt_cache=False)


def assert_stopped(root: Path, role: str) -> None:
    pid = int((root / (role + ".pid")).read_text())
    try:
        psutil.Process(pid).wait(timeout=4)
    except psutil.NoSuchProcess:
        pass


def test_systemone(config: Config) -> None:
    payload = {"model": "decision", "state": {"text": "Hi"}, "questions": {"a": {"type": "noul"}}}
    with pytest.raises(ValueError, match="decision model"):
        collect_model_specs(config, ["decision"])
    with TestClient(control_app(config)) as client:
        assert client.get("/v1/models").json()["data"][0]["drove"]["chat"] is False
        for _ in range(2):
            response = forward(client, "v1/systemone", payload)
            assert response.status_code == 200, response.text
            assert response.json() == payload
    for role in ("patched", "clef2"):
        assert_stopped(config.models_dir, role)


@pytest.mark.parametrize("role", ["patched", "clef2"])
def test_failed_start(config: Config, monkeypatch: pytest.MonkeyPatch, role: str) -> None:
    monkeypatch.setenv("FAIL_ROLE", role)
    with TestClient(control_app(config)) as client:
        response = forward(client, "v1/systemone", {"model": "decision"})
        assert response.status_code == 503, response.text
        assert_stopped(config.models_dir, "patched")
        if role == "patched":
            assert not (config.models_dir / "clef2.pid").exists()


def test_missing_runtime(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")
    with TestClient(control_app(config)) as client:
        response = forward(client, "v1/systemone", {"model": "decision"})
        assert response.status_code == 503
        assert "clef2" in response.text


def test_invalid_assets(config: Config) -> None:
    model = config.models_dir / "decision" / "model.gguf"
    with pytest.raises(ValueError, match="positive"):
        validate_files(model, config.models_dir, 0)
    tokenizer = model.with_name("tokenizer.json")
    tokenizer.unlink()
    with pytest.raises(ValueError, match="tokenizer"):
        validate_files(model, config.models_dir, None)
    tokenizer.symlink_to(Path(__file__).resolve())
    with pytest.raises(ValueError, match="tokenizer"):
        validate_files(model, config.models_dir, None)


@pytest.mark.parametrize("role", ["patched", "clef2"])
def test_restart_after_child_exit(config: Config, role: str) -> None:
    app = control_app(config)
    with TestClient(app) as client:
        payload = {"model": "decision"}
        assert forward(client, "v1/systemone", payload).status_code == 200
        pid = int((config.models_dir / (role + ".pid")).read_text())
        psutil.Process(pid).terminate()
        deadline = time.monotonic() + 5
        while app.state.manager.is_running and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not app.state.manager.is_running
        for child in ("patched", "clef2"):
            assert_stopped(config.models_dir, child)
        assert forward(client, "v1/systemone", payload).status_code == 200


def test_unhealthy_backbone_never_starts_head(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UNHEALTHY", "patched")
    config.startup_timeout_seconds = 2
    with TestClient(control_app(config)) as client:
        response = forward(client, "v1/systemone", {"model": "decision"})
        assert response.status_code == 503
        assert_stopped(config.models_dir, "patched")
        assert not (config.models_dir / "clef2.pid").exists()


async def test_concurrent_claims_and_idle_unload(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drove.server_manager.IDLE_CHECK_INTERVAL_SECONDS", 0.05)
    config.idle_timeout_seconds = 1
    manager = ServerManager(config)
    try:
        first, second = await asyncio.gather(
            manager.ensure_running("decision", claim=True),
            manager.ensure_running("decision", claim=True),
        )
        assert first is second
        manager.request_finished("decision", first)
        await asyncio.sleep(1.2)
        assert manager.loaded_models == ["decision"]
        manager.request_finished("decision", second)
        async with asyncio.timeout(6):
            while manager.is_running:
                await asyncio.sleep(0.05)
        for role in ("patched", "clef2"):
            assert_stopped(config.models_dir, role)
    finally:
        await manager.stop()


@pytest.mark.parametrize("failure", ["", "CUDA out of memory", "bad tensor"])
def test_clef_fit_startup(config: Config, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    root = config.models_dir
    (root / "decision/model.toml").write_text(
        'backend = "clef"\nctx_size = 1024\nfit = "on"\nfit_target = "1536"\n'
    )
    monkeypatch.setenv("GPU_ERROR", failure)
    with TestClient(control_app(config)) as client:
        response = forward(client, "v1/systemone", {"model": "decision"})
        assert response.status_code == (503 if failure == "bad tensor" else 200)
    assert (root / "fit.attempt").exists()
    assert (root / "cpu.attempt").exists() == (failure == "CUDA out of memory")
