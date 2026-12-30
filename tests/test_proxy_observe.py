"""Tests for observe integration in the proxy."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import stat
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import drove.proxy as proxy_module
from drove.config import Config
from drove.observe import (
    MAX_BODY_BYTES,
    MAX_RECORD_BYTES,
    REDACTED,
    ObserveContext,
    ObserveRecord,
    list_records,
)
from tests.observe_helpers import make_ctx
from tests.proxy_helpers import claim, control_app, release


def make_config(tmp_path: Path, observe: bool = False) -> Config:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    observe_dir = tmp_path / "observe"
    return Config(
        models_dir=models_dir,
        listen_port=8080,
        observe=observe,
        observe_dir=observe_dir,
    )


# ── #122: redaction, caps, off-loop writes, retention ────────────────────────


def _setup(tmp_path: Path, observe: bool = True, **overrides: object) -> tuple[Config, FastAPI]:
    config = make_config(tmp_path, observe=observe).model_copy(update=overrides)
    return config, control_app(config)


def _serve_one(
    app: FastAPI,
    *,
    endpoint: str = "v1/chat/completions",
    request_headers: dict[str, str] | None = None,
    request_body: bytes = b"{}",
    response_headers: dict[str, str] | None = None,
    response_body: bytes = b"{}",
    **result: object,
) -> None:
    """Settle one request, reporting it the way drove-proxy does."""
    with (
        patch.object(app.state.manager, "ensure_running", new_callable=AsyncMock),
        TestClient(app) as client,
    ):
        assert claim(client, {"model": "testmodel"}).status_code == 200
        release(
            client,
            endpoint=endpoint,
            response_status=200,
            observe={
                "timestamp": "2026-04-08T12:00:00",
                "request_headers": request_headers or {"content-type": "application/json"},
                "request_body_b64": base64.b64encode(request_body[:MAX_BODY_BYTES]).decode(),
                "request_body_size": len(request_body),
                "response_headers": response_headers or {"content-type": "application/json"},
                "response_body_b64": base64.b64encode(response_body).decode(),
                "response_body_size": len(response_body),
            },
            **result,
        )


def test_observe_enabled_writes_log(tmp_path: Path) -> None:
    config, app = _setup(tmp_path)
    request = {"model": "testmodel", "messages": [{"role": "user", "content": "hello"}]}
    _serve_one(
        app, request_body=json.dumps(request).encode(), prompt_tokens=10, completion_tokens=5
    )

    [(_path, record)] = list_records(config.observe_dir)
    assert record.model == "testmodel"
    assert record.endpoint == "v1/chat/completions"
    assert record.response_status == 200
    assert record.tokens_prompt == 10
    assert record.tokens_completion == 5
    assert record.request_body is not None
    assert json.loads(record.request_body) == request


def test_observe_disabled_writes_nothing(tmp_path: Path) -> None:
    config, app = _setup(tmp_path, observe=False)
    _serve_one(app)
    assert not config.observe_dir.exists() or list_records(config.observe_dir) == []


def test_credential_headers_are_redacted_in_saved_record(tmp_path: Path) -> None:
    config, app = _setup(tmp_path)
    secrets = {
        "AUTHORIZATION": "Bearer sk-request-secret",
        "Cookie": "session=cookie-secret",
        "x-API-key": "api-key-secret",
    }
    _serve_one(
        app,
        request_headers=secrets,
        response_headers={
            "content-type": "application/json",
            "Set-Cookie": "session=set-cookie-secret",
            "X-Api-Key": "response-key-secret",
            "x-request-id": "req-1",
        },
    )

    [(path, record)] = list_records(config.observe_dir)
    text = path.read_text()
    for secret in (*secrets.values(), "set-cookie-secret", "response-key-secret"):
        assert secret not in text
    lowered = {k.lower(): v for k, v in record.request_headers.items()}
    assert lowered["authorization"] == REDACTED
    assert lowered["cookie"] == REDACTED
    assert lowered["x-api-key"] == REDACTED
    resp_lowered = {k.lower(): v for k, v in record.response_headers.items()}
    assert resp_lowered["set-cookie"] == REDACTED
    assert resp_lowered["x-api-key"] == REDACTED
    assert resp_lowered["x-request-id"] == "req-1"


def test_binary_multipart_upload_is_stored_as_placeholder(tmp_path: Path) -> None:
    config, app = _setup(tmp_path)
    audio = bytes(range(256)) * 8192  # 2 MiB of binary
    _serve_one(
        app,
        endpoint="v1/audio/transcriptions",
        request_headers={"content-type": "multipart/form-data; boundary=x"},
        request_body=audio,
        response_body=b'{"text": "hi"}',
    )

    [(path, record)] = list_records(config.observe_dir)
    assert path.stat().st_size < MAX_RECORD_BYTES
    assert record.request_body is not None
    assert record.request_body.startswith("[binary body omitted:")
    assert "multipart/form-data" in record.request_body
    assert audio[:64].hex() not in path.read_text()
    assert record.response_body_raw == '{"text": "hi"}'


def test_record_is_built_and_written_off_the_event_loop(tmp_path: Path) -> None:
    config, app = _setup(tmp_path)
    threads: dict[str, int] = {}
    real_to_record = ObserveContext.to_record
    real_save = proxy_module.save_record
    real_submit = proxy_module._ObserveWriter.submit

    def spy_submit(self: object, obs_ctx: ObserveContext, observe_dir: Path) -> None:
        threads["loop"] = threading.get_ident()
        real_submit(self, obs_ctx, observe_dir)  # type: ignore[arg-type]

    def spy_to_record(self: ObserveContext) -> ObserveRecord:
        threads["to_record"] = threading.get_ident()
        return real_to_record(self)

    def spy_save(observe_dir: Path, record: ObserveRecord) -> Path:
        threads["save"] = threading.get_ident()
        return real_save(observe_dir, record)

    with (
        patch.object(proxy_module._ObserveWriter, "submit", spy_submit),
        patch.object(ObserveContext, "to_record", spy_to_record),
        patch.object(proxy_module, "save_record", spy_save),
    ):
        _serve_one(app)

    assert set(threads) == {"loop", "to_record", "save"}
    assert threads["to_record"] != threads["loop"]
    assert threads["save"] != threads["loop"]
    [(path, _)] = list_records(config.observe_dir)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def _aged_record(observe_dir: Path, name: str, age_days: float) -> Path:
    path = observe_dir / "testmodel" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    stamp = time.time() - age_days * 86400
    os.utime(path, (stamp, stamp))
    return path


def test_startup_prunes_expired_records_with_default_30_days(tmp_path: Path) -> None:
    config, app = _setup(tmp_path)
    assert config.observe_max_age_days == 30
    old = _aged_record(config.observe_dir, "old", 31)
    new = _aged_record(config.observe_dir, "new", 29)

    with TestClient(app):
        assert not old.exists()
        assert new.exists()


def test_startup_keeps_records_when_disabled(tmp_path: Path) -> None:
    for observe, days in ((True, 0), (False, 30)):
        root = tmp_path / f"{observe}-{days}"
        root.mkdir()
        config, app = _setup(root, observe=observe, observe_max_age_days=days)
        old = _aged_record(config.observe_dir, "old", 365)
        with TestClient(app):
            pass
        assert old.exists()


def test_failing_retention_pass_leaves_the_proxy_serving(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _, app = _setup(tmp_path)
    boom = MagicMock(side_effect=PermissionError("observe dir unreadable"))

    with (
        patch.object(proxy_module, "prune_records", boom),
        caplog.at_level("WARNING", logger="drove.proxy"),
        TestClient(app) as client,
    ):
        resp = client.get("/v1/models")

    boom.assert_called_once()
    assert resp.status_code == 200
    assert "Observe retention pass failed: observe dir unreadable" in caplog.text


async def test_periodic_pass_uses_current_config(tmp_path: Path) -> None:
    config, app = _setup(tmp_path, observe_max_age_days=0)
    old = _aged_record(config.observe_dir, "old", 10)

    await proxy_module._prune_observe_once(app)
    assert old.exists()

    app.state.config = config.model_copy(update={"observe_max_age_days": 7})
    await proxy_module._prune_observe_once(app)
    assert not old.exists()


async def test_retention_loop_runs_passes_on_its_interval(tmp_path: Path) -> None:
    _, app = _setup(tmp_path)
    passes = 0
    done = asyncio.Event()

    async def fake_prune(_app: object) -> None:
        nonlocal passes
        passes += 1
        if passes == 3:
            done.set()

    with (
        patch.object(proxy_module, "_OBSERVE_PRUNE_SECONDS", 0),
        patch.object(proxy_module, "_prune_observe_once", fake_prune),
    ):
        task = asyncio.create_task(proxy_module._observe_retention(app))
        await asyncio.wait_for(done.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert passes >= 3


async def test_observe_writer_drops_when_full_and_drains(tmp_path: Path) -> None:
    release = threading.Event()
    written: list[str] = []

    def slow_write(ctx: ObserveContext, observe_dir: Path) -> None:
        release.wait(timeout=5)
        written.append(ctx.endpoint)

    writer = proxy_module._ObserveWriter(limit=2)
    ctxs = [make_ctx(endpoint=f"e{i}", request_body=b"") for i in range(3)]
    with patch.object(proxy_module, "_write_observe_record", slow_write):
        for ctx in ctxs:
            writer.submit(ctx, tmp_path)
        heartbeat = await asyncio.wait_for(asyncio.sleep(0, result="alive"), timeout=1)
        release.set()
        await writer.drain()

    assert heartbeat == "alive"
    assert sorted(written) == ["e0", "e1"]
