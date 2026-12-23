"""A model backend that dies mid-request: what clients see and what chat does."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

import drove.server_manager as sm
from drove.config import Config
from drove.gguf import GGUFModelProfile, ModelMetadata
from drove.hardware import (
    HardwareProfile,
    LlamaServerCapabilities,
    ModelTuningRecommendation,
    recommend_model_settings,
    resolve_llama_tuning_layer,
)
from drove.proxy import create_app
from drove.proxy_control import PROTOCOL_VERSION, PROXY_TOKEN_HEADER
from drove.server_manager import ServerManager, _ModelInstance
from drove.startup_errors import (
    MODEL_LOST_FIELD,
    MODEL_LOST_HEADER,
    OUT_OF_MEMORY,
    BackendStartupError,
)
from drove.tui.stream import stream_chat_events
from tests.hardware_helpers import GIB


@pytest.fixture
def oom_kills(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """A fake kernel OOM-kill counter; bump element 0 to record a kill."""
    count = [3]
    monkeypatch.setattr(sm, "_oom_kill_count", lambda: count[0])
    return count


async def _instance(tmp_path: Path) -> _ModelInstance:
    process = await asyncio.create_subprocess_exec("sleep", "60")
    return _ModelInstance("demo", process, 9999, tmp_path, (0.0, 0.0))


@pytest.mark.parametrize(
    ("oom", "stopping", "expected"),
    [
        (True, False, "ran out of memory"),
        (False, False, "exited unexpectedly"),
        (True, True, "drove unloaded it"),
    ],
)
async def test_lost_backend_message_names_the_cause(
    tmp_path: Path, oom_kills: list[int], oom: bool, stopping: bool, expected: str
) -> None:
    inst = await _instance(tmp_path)
    inst.stopping = stopping
    oom_kills[0] += oom
    inst.process.kill()
    message = await ServerManager(Config(models_dir=tmp_path)).lost_backend_message("demo", inst)
    assert expected in message
    assert "<model>" not in message
    await inst.process.wait()


async def test_a_dead_backend_is_replaced_once_it_is_reaped(
    tmp_path: Path, oom_kills: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A killed backend keeps its memory for seconds before its exit status arrives."""
    model = tmp_path / "demo" / "demo.gguf"
    model.parent.mkdir()
    model.write_bytes(b"")
    manager = ServerManager(Config(models_dir=tmp_path, prompt_cache=False))
    # A child of the backend holds its stderr, so process.wait() does not return.
    old = MagicMock(returncode=None, pid=1, wait=asyncio.Event().wait)
    inst = manager._instances["demo"] = _ModelInstance("demo", old, 1, model, (0.0, 0.0))
    monkeypatch.setattr(sm, "_is_exiting", lambda pid: pid == old.pid)
    monkeypatch.setattr(manager, "_llama_binary", lambda _: "llama-server")
    started: list[int | None] = []

    async def start(name: str) -> None:
        started.append(old.returncode)
        manager._instances[name] = _ModelInstance("demo", MagicMock(pid=2), 2, model, (0.0, 0.0))

    monkeypatch.setattr(manager, "_start", start)
    slot = await manager.ensure_running("demo", claim=True)
    assert slot is inst and not started
    oom_kills[0] += 1
    assert "ran out of memory" in await manager.lost_backend_message("demo", slot)

    again = asyncio.create_task(manager.ensure_running("demo", claim=True))
    await asyncio.sleep(0.02)
    assert not again.done()
    old.returncode = -9
    assert await again is manager._instances["demo"] is not inst
    assert started == [-9]
    old.send_signal.assert_not_called()


async def test_live_backend_is_not_reported_dead(
    tmp_path: Path, oom_kills: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sm, "_EXIT_WAIT_SECONDS", 0.05)
    inst = await _instance(tmp_path)
    try:
        oom_kills[0] += 1  # some other process was killed
        manager = ServerManager(Config(models_dir=tmp_path))
        assert "Lost the connection" in await manager.lost_backend_message("demo", inst)
    finally:
        inst.process.kill()
        await inst.process.wait()


async def test_startup_failure_names_out_of_memory(tmp_path: Path, oom_kills: list[int]) -> None:
    inst = await _instance(tmp_path)
    oom_kills[0] += 1
    inst.process.kill()
    await inst.process.wait()
    with pytest.raises(BackendStartupError) as caught:
        await ServerManager(Config(models_dir=tmp_path))._wait_for_health(inst)
    assert caught.value.diagnosis is OUT_OF_MEMORY


async def test_failed_release_returns_the_reason(tmp_path: Path) -> None:
    app = create_app(Config(models_dir=tmp_path), control_token="tok")
    manager = app.state.manager = MagicMock()
    manager.ensure_running = AsyncMock(return_value="slot")
    manager.request_context_length.return_value = 1
    manager.base_url_for.return_value = "http://127.0.0.1:1"
    manager.lost_backend_message = AsyncMock(return_value="why")
    common = {"version": PROTOCOL_VERSION, "claim_id": "c"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={PROXY_TOKEN_HEADER: "tok"},
    ) as client:
        claim = {**common, "model": "demo", "model_present": True}
        assert (await client.post("/internal/v1/claim", json=claim)).status_code == 200
        released = await client.post("/internal/v1/release", json={**common, "error": True})
    assert released.json() == {"released": True, "message": "why"}
    manager.request_finished.assert_called_once_with("demo", "slot")


@pytest.mark.parametrize(
    ("failure", "lost"), [(httpx.ReadError("gone"), True), (httpx.ReadTimeout("slow"), False)]
)
async def test_python_proxy_marks_a_lost_model_before_the_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception, lost: bool
) -> None:
    """Chat sends a marked request again; a slow model is alive, so that error has no mark."""
    app = create_app(Config(models_dir=tmp_path))
    manager = app.state.manager
    monkeypatch.setattr(manager, "ensure_running", AsyncMock(return_value=None))
    monkeypatch.setattr(manager, "base_url_for", lambda _: "http://127.0.0.1:1")
    monkeypatch.setattr(manager, "lost_backend_message", AsyncMock(return_value="why"))
    monkeypatch.setattr(app.state.client, "send", AsyncMock(side_effect=failure))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/v1/chat/completions", json={"model": "demo"})
    assert response.status_code == 502
    assert (MODEL_LOST_HEADER in response.headers) is lost


@pytest.mark.parametrize(
    ("failure", "lost"), [(httpx.ReadError("gone"), True), (httpx.ReadTimeout("slow"), None)]
)
async def test_python_proxy_ends_an_event_stream_with_the_reason(
    failure: Exception, lost: bool | None
) -> None:
    from drove.proxy import _counting_stream
    from drove.stats import ProxyStats

    async def dying() -> AsyncIterator[bytes]:
        yield b'data: {"cho'
        raise failure

    manager = MagicMock()
    manager.lost_backend_message = AsyncMock(return_value="why")
    stats = ProxyStats()
    chunks = [c async for c in _counting_stream(dying(), stats, manager, "demo", event_stream=True)]
    error = json.loads(chunks[-1].decode().strip().removeprefix("data: "))["error"]
    assert error["message"] == "why"
    assert error.get(MODEL_LOST_FIELD) is lost
    assert chunks[-1].startswith(b"\n\n")
    manager.request_finished.assert_called_once()

    with pytest.raises(type(failure)):  # any other body must look cut off
        async for _ in _counting_stream(dying(), stats, manager, "demo"):
            pass


_CALL = {
    "choices": [
        {"delta": {"tool_calls": [{"index": 0, "function": {"name": "x", "arguments": '{"a'}}]}}
    ]
}


@pytest.mark.parametrize(
    ("tail", "expected"),
    [
        ('data: {"error": {"message": "ran out of memory"}}\n\n', "ran out of memory"),
        ("", "cut off during a tool call"),
        ("data: [DONE]\n\n", None),
        ('data: {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}\n\n', None),
    ],
)
async def test_chat_rejects_a_cut_off_tool_call(tail: str, expected: str | None) -> None:
    body = f"data: {json.dumps(_CALL)}\n\n{tail}"

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body)), **kwargs
        )

    async def consume() -> None:
        async for _ in stream_chat_events(
            base_url="http://test", model="m", messages=[], client_factory=factory
        ):
            pass

    if expected is None:
        await consume()
    else:
        with pytest.raises(RuntimeError, match=expected):
            await consume()


_HOST = HardwareProfile(
    os_name="Linux",
    arch="x86_64",
    total_memory_bytes=60 * GIB,
    perf_cores=12,
    gpu_backend="cuda",
    gpu_vram_bytes=10 * GIB,
    gpu_count=1,
)


def _tuning(total_gib: int, experts_gib: int) -> ModelTuningRecommendation:
    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen4moe", expert_count=128, block_count=40),
        total_bytes=total_gib * GIB,
        expert_bytes=experts_gib * GIB,
    )
    caps = LlamaServerCapabilities(cpu_moe=True, moe_cache_mib=True)
    return recommend_model_settings(_HOST, profile, caps)


def test_cache_ram_shrinks_for_weights_in_host_memory() -> None:
    # (60 - 32 - 15 reserved) / 2, in whole GiB; the host default is 16 GiB.
    assert _tuning(36, 32).settings["cache_ram"] == 6 * 1024
    assert _tuning(60, 56).settings["cache_ram"] == 1024
    assert "cache_ram" not in _tuning(7, 5).settings  # fits in VRAM


@pytest.mark.parametrize(("configured", "expected"), [(16384, 6144), (12000, 12000)])
def test_model_cache_ram_replaces_only_the_tuned_host_value(configured: int, expected: int) -> None:
    auto, explicit, _, _ = resolve_llama_tuning_layer(
        auto_tune=True,
        hardware=_HOST,
        tuning=_tuning(36, 32),
        llama_overrides={"cache_ram": configured},
        llama_fields_set={"cache_ram"},
        llama_field_defaults={"cache_ram": None},
        global_dict={},
        model_dict={},
        raw_overrides={},
    )
    assert {**auto, **explicit}["cache_ram"] == expected
