"""Tests for the private Python control plane used by the opt-in Go proxy."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from drove.config import Config
from drove.proxy import create_app
from drove.proxy_control import PROTOCOL_VERSION, PROXY_TOKEN_HEADER


def _make_config(tmp_path: Path, **overrides: object) -> Config:
    return Config(
        models_dir=tmp_path / "models",
        observe_dir=tmp_path / "observe",
        **overrides,  # type: ignore[arg-type]
    )


def _mock_manager(
    app: object, *, upstream: str = "http://127.0.0.1:19999", ctx_len: int = 8192
) -> MagicMock:
    mgr = MagicMock()
    mgr.is_running = True
    mgr.loaded_models = ["demo"]
    mgr.ensure_running = AsyncMock(return_value="slot-1")
    mgr.fallback_model = AsyncMock(return_value="demo")
    mgr.request_started = MagicMock(return_value="slot-fb")
    mgr.record_request = MagicMock()
    mgr.request_finished = MagicMock()
    mgr.base_url_for = MagicMock(return_value=upstream)
    mgr.request_context_length = MagicMock(return_value=ctx_len)
    mgr.get_all_model_info = MagicMock(return_value={})
    mgr.get_process_stats = MagicMock(return_value={})
    mgr.context_snapshot = MagicMock(return_value={})
    mgr.prune_prompt_cache = MagicMock()
    mgr.stop = AsyncMock()
    app.state.manager = mgr  # type: ignore[attr-defined]
    return mgr


@pytest.mark.asyncio
async def test_control_routes_not_exposed_by_default(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path))
    mgr = _mock_manager(app)
    mgr.is_running = False
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/internal/v1/claim", json={"version": 1, "claim_id": "c1"})
    # Without control_token, hits the catch-all proxy which rejects missing model with 400.
    assert resp.status_code == 400
    assert not hasattr(app.state, "proxy_control")


@pytest.mark.asyncio
async def test_control_auth_rejects_bad_token(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path), control_token="secret-xyz")
    _mock_manager(app)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/internal/v1/claim",
            headers={PROXY_TOKEN_HEADER: "wrong"},
            json={"version": PROTOCOL_VERSION, "claim_id": "c1"},
        )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_claim_and_idempotent_release_updates_stats(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path), control_token="tok")
    mgr = _mock_manager(app)
    headers = {PROXY_TOKEN_HEADER: "tok"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        claim_resp = await client.post(
            "/internal/v1/claim",
            headers=headers,
            json={
                "version": PROTOCOL_VERSION,
                "claim_id": "clm_1",
                "model": "demo",
                "model_present": True,
                "path": "v1/chat/completions",
                "method": "POST",
            },
        )
        assert claim_resp.status_code == 200
        body = claim_resp.json()
        assert body["model"] == "demo"
        assert body["upstream_url"] == "http://127.0.0.1:19999"
        assert body["context_length"] == 8192
        assert app.state.proxy_control.active_count == 1
        assert app.state.stats.active_requests == 1

        rel_payload = {
            "version": PROTOCOL_VERSION,
            "claim_id": "clm_1",
            "abandoned": False,
            "error": False,
            "endpoint": "v1/chat/completions",
            "method": "POST",
            "response_status": 200,
            "duration_seconds": 0.5,
            "ttft_seconds": 0.05,
            "prompt_tokens": 30,
            "completion_tokens": 20,
            "tokens_per_second": 40.0,
        }
        r1 = await client.post("/internal/v1/release", headers=headers, json=rel_payload)
        assert r1.status_code == 200
        assert r1.json() == {"released": True}

        # Second release is a no-op (strictly once).
        r2 = await client.post("/internal/v1/release", headers=headers, json=rel_payload)
        assert r2.status_code == 200
        assert r2.json() == {"released": False}

    mgr.request_finished.assert_called_once_with("demo", "slot-1")
    assert app.state.proxy_control.active_count == 0
    assert app.state.stats.active_requests == 0
    assert app.state.stats.tokens_prompt == 30
    assert app.state.stats.tokens_completion == 20
    assert app.state.stats.last_tokens_per_second == pytest.approx(40.0)
    assert app.state.stats.last_ttft == pytest.approx(0.05)


@pytest.mark.asyncio
async def test_claim_error_does_not_leak_slot(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path), control_token="tok")
    mgr = _mock_manager(app)
    mgr.ensure_running = AsyncMock(side_effect=FileNotFoundError("no such model"))
    headers = {PROXY_TOKEN_HEADER: "tok"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/internal/v1/claim",
            headers=headers,
            json={
                "version": PROTOCOL_VERSION,
                "claim_id": "clm_err",
                "model": "missing",
                "model_present": True,
            },
        )
    assert resp.status_code == 404
    assert app.state.proxy_control.active_count == 0
    assert app.state.stats.active_requests == 0
    assert app.state.stats.error_count == 1
    mgr.request_finished.assert_not_called()


@pytest.mark.asyncio
async def test_release_while_claim_pending_prevents_leak(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path), control_token="tok")
    mgr = _mock_manager(app)
    started = asyncio.Event()
    gate = asyncio.Event()

    async def slow_ensure(model: str, claim: bool = False) -> str:
        started.set()
        await gate.wait()
        return "slot-slow"

    mgr.ensure_running = AsyncMock(side_effect=slow_ensure)
    headers = {PROXY_TOKEN_HEADER: "tok"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        claim_task = asyncio.create_task(
            client.post(
                "/internal/v1/claim",
                headers=headers,
                json={
                    "version": PROTOCOL_VERSION,
                    "claim_id": "clm_race",
                    "model": "demo",
                    "model_present": True,
                },
            )
        )
        await started.wait()

        # Client disconnects and sends release BEFORE ensure_running finishes.
        rel_resp = await client.post(
            "/internal/v1/release",
            headers=headers,
            json={"version": PROTOCOL_VERSION, "claim_id": "clm_race", "abandoned": True},
        )
        assert rel_resp.status_code == 200
        assert rel_resp.json() == {"released": False}

        # Now startup completes — claim must immediately release the slot.
        gate.set()
        claim_resp = await claim_task
        assert claim_resp.status_code == 499

    mgr.request_finished.assert_called_once_with("demo", "slot-slow")
    assert app.state.proxy_control.active_count == 0
    assert app.state.stats.active_requests == 0


@pytest.mark.asyncio
async def test_release_all_cleans_up_on_proxy_crash(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path), control_token="tok")
    mgr = _mock_manager(app)
    headers = {PROXY_TOKEN_HEADER: "tok"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/internal/v1/claim",
            headers=headers,
            json={
                "version": PROTOCOL_VERSION,
                "claim_id": "clm_crash",
                "model": "demo",
                "model_present": True,
            },
        )
        assert resp.status_code == 200

    released = app.state.proxy_control.release_all(mgr, app.state.stats)
    assert released == 1
    assert app.state.proxy_control.active_count == 0
    assert app.state.stats.active_requests == 0
    mgr.request_finished.assert_called_once_with("demo", "slot-1")


@pytest.mark.asyncio
async def test_release_submits_observe_record(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path, observe=True), control_token="tok")
    _mock_manager(app)
    headers = {PROXY_TOKEN_HEADER: "tok"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        claim_resp = await client.post(
            "/internal/v1/claim",
            headers=headers,
            json={
                "version": PROTOCOL_VERSION,
                "claim_id": "clm_obs",
                "model": "demo",
                "model_present": True,
            },
        )
        assert claim_resp.status_code == 200
        assert claim_resp.json()["observe"] is True

        rel_resp = await client.post(
            "/internal/v1/release",
            headers=headers,
            json={
                "version": PROTOCOL_VERSION,
                "claim_id": "clm_obs",
                "endpoint": "v1/chat/completions",
                "method": "POST",
                "response_status": 200,
                "duration_seconds": 0.2,
                "observe": {
                    "timestamp": "2026-12-20T06:45:00",
                    "request_headers": {"content-type": "application/json"},
                    "request_body_b64": base64.b64encode(b'{"model":"demo"}').decode(),
                    "request_body_size": 16,
                    "response_headers": {"content-type": "application/json"},
                    "response_body_b64": base64.b64encode(b'{"choices":[]}').decode(),
                    "response_body_size": 14,
                },
            },
        )
        assert rel_resp.status_code == 200
        await app.state.observe_writer.drain()

    saved = list((tmp_path / "observe").rglob("*.json"))
    assert len(saved) == 1


@pytest.mark.asyncio
async def test_duplicate_active_claim_id_rejected_with_409(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path), control_token="tok")
    mgr = _mock_manager(app)
    headers = {PROXY_TOKEN_HEADER: "tok"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post(
            "/internal/v1/claim",
            headers=headers,
            json={
                "version": PROTOCOL_VERSION,
                "claim_id": "clm_dup",
                "model": "demo",
                "model_present": True,
            },
        )
        assert r1.status_code == 200

        r2 = await client.post(
            "/internal/v1/claim",
            headers=headers,
            json={
                "version": PROTOCOL_VERSION,
                "claim_id": "clm_dup",
                "model": "demo",
                "model_present": True,
            },
        )
        assert r2.status_code == 409

        # Original slot is still intact and cleanly releasable.
        rel = await client.post(
            "/internal/v1/release",
            headers=headers,
            json={"version": PROTOCOL_VERSION, "claim_id": "clm_dup", "abandoned": True},
        )
        assert rel.status_code == 200
        assert rel.json() == {"released": True}

    mgr.request_finished.assert_called_once_with("demo", "slot-1")
    assert app.state.proxy_control.active_count == 0


@pytest.mark.asyncio
async def test_release_with_malformed_metrics_still_releases_slot(tmp_path: Path) -> None:
    app = create_app(_make_config(tmp_path), control_token="tok")
    mgr = _mock_manager(app)
    headers = {PROXY_TOKEN_HEADER: "tok"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post(
            "/internal/v1/claim",
            headers=headers,
            json={
                "version": PROTOCOL_VERSION,
                "claim_id": "clm_bad_metrics",
                "model": "demo",
                "model_present": True,
            },
        )
        assert r1.status_code == 200

        rel = await client.post(
            "/internal/v1/release",
            headers=headers,
            json={
                "version": PROTOCOL_VERSION,
                "claim_id": "clm_bad_metrics",
                "endpoint": "v1/chat/completions",
                "response_status": "not-an-int",
                "duration_seconds": "bad",
                "prompt_tokens": True,
                "completion_tokens": "oops",
            },
        )
        assert rel.status_code == 200
        assert rel.json() == {"released": True}

    mgr.request_finished.assert_called_once_with("demo", "slot-1")
    assert app.state.proxy_control.active_count == 0
    assert app.state.stats.active_requests == 0
