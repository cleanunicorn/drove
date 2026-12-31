"""Tests for ServerManager config change detection."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from drove.backend import BACKEND_ASR, BACKEND_LLAMA, BACKEND_TTS
from drove.config import Config
from drove.hardware import HardwareProfile
from drove.model_config import ModelConfig, resolve_active_mmproj_path, set_model_config_key
from drove.server_manager import ServerManager, _estimate_model_memory, _ModelInstance
from drove.startup_errors import BackendStartupError
from tests.hardware_helpers import GIB, isolated_config, mac_studio_128gb


def make_config(tmp_path: Path) -> Config:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    return Config(models_dir=models_dir, listen_port=8080)


def make_model(config: Config, name: str = "testmodel") -> Path:
    model_dir = config.models_dir / name
    model_dir.mkdir(parents=True)
    model_path = model_dir / f"{name}.gguf"
    model_path.write_bytes(b"")
    return model_path


def make_fake_instance(
    model_name: str,
    model_path: Path,
    config_mtimes: tuple[float, float],
    active_requests: int = 0,
) -> _ModelInstance:
    process = MagicMock()
    process.returncode = None  # process is running
    process.pid = 12345
    process.wait = AsyncMock(return_value=0)
    inst = _ModelInstance(model_name, process, 9999, model_path, config_mtimes)
    inst.active_requests = active_requests
    return inst


def patch_stop_instance(manager: ServerManager) -> Any:
    """Patch _stop_instance with a mock that, like the real one, removes the instance.

    Eviction re-evaluates the running set after each stop, so a mock that
    leaves the instance in place would loop forever.
    """

    async def remove(name: str) -> None:
        manager._instances.pop(name, None)

    return patch.object(manager, "_stop_instance", new_callable=AsyncMock, side_effect=remove)


def test_get_config_mtimes_no_files(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config)

    mtimes = manager._get_config_mtimes(model_path)
    assert mtimes == (0.0, 0.0)


def test_get_config_mtimes_with_per_model_config(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config)

    cfg_path = model_path.with_suffix(".toml")
    cfg_path.write_text("ctx_size = 4096\n")

    model_mtime, global_mtime = manager._get_config_mtimes(model_path)
    assert model_mtime == cfg_path.stat().st_mtime
    assert global_mtime == 0.0


def test_get_config_mtimes_with_global_config(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config)

    global_cfg_path = config.models_dir / "_global.toml"
    global_cfg_path.write_text("n_gpu_layers = -1\n")

    model_mtime, global_mtime = manager._get_config_mtimes(model_path)
    assert model_mtime == 0.0
    assert global_mtime == global_cfg_path.stat().st_mtime


async def test_ensure_running_no_restart_when_config_unchanged(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config)

    # Create config and record current mtimes
    cfg_path = model_path.with_suffix(".toml")
    cfg_path.write_text("ctx_size = 4096\n")
    mtimes = manager._get_config_mtimes(model_path)

    inst = make_fake_instance("testmodel", model_path, mtimes)
    manager._instances["testmodel"] = inst

    await manager.ensure_running("testmodel")

    # Instance is unchanged — no restart happened
    assert manager._instances.get("testmodel") is inst
    assert not inst.needs_restart


async def test_ensure_running_restarts_when_idle_and_config_changed(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.llama_server_bin = sys.executable  # Executable preflight before the stubbed start.
    manager = ServerManager(config)
    model_path = make_model(config)

    # Instance was started with no config file present
    old_mtimes = (0.0, 0.0)
    inst = make_fake_instance("testmodel", model_path, old_mtimes)
    manager._instances["testmodel"] = inst

    # Config file created after startup — mtimes differ
    cfg_path = model_path.with_suffix(".toml")
    cfg_path.write_text("ctx_size = 8192\n")

    async def fake_start(model_name: str) -> None:
        new_mtimes = manager._get_config_mtimes(model_path)
        manager._instances[model_name] = make_fake_instance(model_name, model_path, new_mtimes)

    with (
        patch_stop_instance(manager),
        patch.object(manager, "_evict_if_needed", new_callable=AsyncMock),
        patch.object(manager, "_start", new_callable=AsyncMock, side_effect=fake_start),
    ):
        await manager.ensure_running("testmodel")

    # A new instance replaced the old one
    assert manager._instances.get("testmodel") is not inst


async def test_ensure_running_sets_needs_restart_when_busy(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config)

    old_mtimes = (0.0, 0.0)
    inst = make_fake_instance("testmodel", model_path, old_mtimes, active_requests=1)
    manager._instances["testmodel"] = inst

    # Change config while requests are in-flight
    cfg_path = model_path.with_suffix(".toml")
    cfg_path.write_text("ctx_size = 8192\n")

    await manager.ensure_running("testmodel")

    # No restart yet — server still serving the in-flight request
    assert manager._instances.get("testmodel") is inst
    assert inst.needs_restart


async def test_ensure_running_claim_increments_active_requests(tmp_path: Path) -> None:
    """ensure_running(claim=True) must atomically reserve a request slot.

    Without this, a concurrent ensure_running() for a different model could
    evict an idle-looking instance between the first ensure_running() return
    and the caller's request_started() call — killing the server mid-request
    and producing empty 502 'Upstream error:' responses.
    """
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config)

    mtimes = (0.0, 0.0)
    inst = make_fake_instance("testmodel", model_path, mtimes)
    manager._instances["testmodel"] = inst

    assert inst.active_requests == 0
    await manager.ensure_running("testmodel", claim=True)
    # Slot was claimed atomically under the lock
    assert inst.active_requests == 1


async def test_ensure_running_claim_prevents_eviction_race(tmp_path: Path) -> None:
    """After claim=True, the model cannot be evicted by another ensure_running call."""
    config = Config(models_dir=tmp_path / "models", listen_port=8080, max_loaded_models=1)
    config.models_dir.mkdir()
    config.llama_server_bin = sys.executable  # Executable preflight before the stubbed start.
    manager = ServerManager(config)

    model_a_path = make_model(config, "model-a")
    make_model(config, "model-b")

    mtimes = (0.0, 0.0)
    inst_a = make_fake_instance("model-a", model_a_path, mtimes)
    manager._instances["model-a"] = inst_a

    # Request 1 arrives for model-a and claims a slot.
    await manager.ensure_running("model-a", claim=True)
    assert inst_a.active_requests == 1

    # Request 2 arrives for model-b. _evict_if_needed should see that model-a
    # has an in-flight request and wait (we patch the wait loop to observe this).
    wait_count = 0

    original_sleep = __import__("asyncio").sleep

    async def fake_sleep(seconds: float) -> None:
        nonlocal wait_count
        wait_count += 1
        if wait_count >= 2:
            # Simulate the request finishing during the wait
            inst_a.active_requests = 0
        await original_sleep(0)

    async def fake_start_b(model_name: str) -> None:
        manager._instances[model_name] = make_fake_instance(
            model_name, config.models_dir / model_name / f"{model_name}.gguf", mtimes
        )

    with (
        patch("drove.server_manager.asyncio.sleep", side_effect=fake_sleep),
        patch.object(manager, "_start", new_callable=AsyncMock, side_effect=fake_start_b),
        patch_stop_instance(manager) as mock_stop,
    ):
        await manager.ensure_running("model-b")

    # model-a was only evicted after its in-flight request drained (wait_count >= 2)
    assert wait_count >= 2
    mock_stop.assert_awaited_with("model-a")


async def test_evict_prefers_idle_over_busy_lru(tmp_path: Path) -> None:
    """At capacity, an idle model is evicted even if a busier model is older (LRU).

    model-a is the least-recently-used but still has an active connection;
    model-b is idle. The idle model-b must be evicted, leaving the busy
    model-a running.
    """
    config = Config(models_dir=tmp_path / "models", listen_port=8080, max_loaded_models=2)
    config.models_dir.mkdir()
    manager = ServerManager(config)

    mtimes = (0.0, 0.0)
    inst_a = make_fake_instance("model-a", make_model(config, "model-a"), mtimes, active_requests=1)
    inst_b = make_fake_instance("model-b", make_model(config, "model-b"), mtimes)
    # model-a is the LRU (oldest last_request_time) but is busy; model-b is idle.
    inst_a.last_request_time = 100.0
    inst_b.last_request_time = 200.0
    manager._instances["model-a"] = inst_a
    manager._instances["model-b"] = inst_b

    with patch_stop_instance(manager) as mock_stop:
        await manager._evict_if_needed()

    # Idle model-b evicted; busy model-a left running despite being LRU.
    mock_stop.assert_awaited_once_with("model-b")


async def test_evict_drains_lru_when_all_busy(tmp_path: Path) -> None:
    """When every loaded model is busy, fall back to draining the LRU model."""
    config = Config(models_dir=tmp_path / "models", listen_port=8080, max_loaded_models=2)
    config.models_dir.mkdir()
    manager = ServerManager(config)

    mtimes = (0.0, 0.0)
    inst_a = make_fake_instance("model-a", make_model(config, "model-a"), mtimes, active_requests=1)
    inst_b = make_fake_instance("model-b", make_model(config, "model-b"), mtimes, active_requests=1)
    inst_a.last_request_time = 100.0  # LRU
    inst_b.last_request_time = 200.0
    manager._instances["model-a"] = inst_a
    manager._instances["model-b"] = inst_b

    original_sleep = __import__("asyncio").sleep

    async def fake_sleep(seconds: float) -> None:
        inst_a.active_requests = 0  # request drains during the wait
        await original_sleep(0)

    with (
        patch("drove.server_manager.asyncio.sleep", side_effect=fake_sleep),
        patch_stop_instance(manager) as mock_stop,
    ):
        # _evict_if_needed releases/re-acquires the lock while draining.
        async with manager._lock:
            await manager._evict_if_needed()

    mock_stop.assert_awaited_once_with("model-a")


async def test_evict_reselects_when_victim_reclaimed_during_drain(tmp_path: Path) -> None:
    """A victim re-claimed while draining is spared; an idle peer is evicted instead.

    All models start busy, so eviction drains the LRU (model-a) with the lock
    released. While the lock is released a fresh request re-claims model-a and
    model-b goes idle. On re-acquiring the lock, eviction must re-evaluate and
    stop the now-idle model-b rather than the re-claimed model-a.
    """
    config = Config(models_dir=tmp_path / "models", listen_port=8080, max_loaded_models=2)
    config.models_dir.mkdir()
    manager = ServerManager(config)

    mtimes = (0.0, 0.0)
    inst_a = make_fake_instance("model-a", make_model(config, "model-a"), mtimes, active_requests=1)
    inst_b = make_fake_instance("model-b", make_model(config, "model-b"), mtimes, active_requests=1)
    inst_a.last_request_time = 100.0  # LRU, selected as the initial drain victim
    inst_b.last_request_time = 200.0
    manager._instances["model-a"] = inst_a
    manager._instances["model-b"] = inst_b

    original_sleep = __import__("asyncio").sleep

    async def fake_sleep(seconds: float) -> None:
        inst_a.active_requests = 0  # model-a's in-flight request completes
        inst_b.active_requests = 0  # model-b goes idle
        await original_sleep(0)

    real_acquire = manager._lock.acquire
    acquire_calls = {"n": 0}

    async def acquire_reclaiming() -> bool:
        result = await real_acquire()
        acquire_calls["n"] += 1
        if acquire_calls["n"] == 2:  # the re-acquire after draining
            inst_a.active_requests = 1  # a new request re-claims model-a in the gap
        return result

    with (
        patch("drove.server_manager.asyncio.sleep", side_effect=fake_sleep),
        patch.object(manager._lock, "acquire", side_effect=acquire_reclaiming),
        patch_stop_instance(manager) as mock_stop,
    ):
        async with manager._lock:  # acquire call #1
            await manager._evict_if_needed()

    mock_stop.assert_awaited_once_with("model-b")


async def test_evict_skips_stop_when_capacity_frees_during_drain(tmp_path: Path) -> None:
    """If a slot frees up while draining the busy LRU, no model is stopped."""
    config = Config(models_dir=tmp_path / "models", listen_port=8080, max_loaded_models=2)
    config.models_dir.mkdir()
    manager = ServerManager(config)

    mtimes = (0.0, 0.0)
    inst_a = make_fake_instance("model-a", make_model(config, "model-a"), mtimes, active_requests=1)
    inst_b = make_fake_instance("model-b", make_model(config, "model-b"), mtimes, active_requests=1)
    inst_a.last_request_time = 100.0  # LRU
    inst_b.last_request_time = 200.0
    manager._instances["model-a"] = inst_a
    manager._instances["model-b"] = inst_b

    original_sleep = __import__("asyncio").sleep

    async def fake_sleep(seconds: float) -> None:
        inst_a.active_requests = 0  # model-a drains...
        inst_b.process.returncode = 0  # ...and model-b exits, freeing a slot
        await original_sleep(0)

    with (
        patch("drove.server_manager.asyncio.sleep", side_effect=fake_sleep),
        patch.object(manager, "_stop_instance", new_callable=AsyncMock) as mock_stop,
    ):
        async with manager._lock:
            await manager._evict_if_needed()

    mock_stop.assert_not_awaited()


# ── Memory budget (max_memory) ───────────────────────────────────────────────


def make_memory_manager(tmp_path: Path, max_memory: str) -> ServerManager:
    config = Config(
        models_dir=tmp_path / "models",
        listen_port=8080,
        max_loaded_models=0,  # isolate the memory budget from the count limit
        max_memory=max_memory,
    )
    config.models_dir.mkdir()
    return ServerManager(config)


def add_instance(
    manager: ServerManager, name: str, est_memory_bytes: int, last_request_time: float
) -> _ModelInstance:
    inst = make_fake_instance(name, make_model(manager._config, name), (0.0, 0.0))
    inst.est_memory_bytes = est_memory_bytes
    inst.last_request_time = last_request_time
    manager._instances[name] = inst
    return inst


async def test_evict_for_memory_budget(tmp_path: Path) -> None:
    """The LRU idle model is evicted when the incoming model would exceed max_memory."""
    manager = make_memory_manager(tmp_path, max_memory="100")
    add_instance(manager, "model-a", est_memory_bytes=40, last_request_time=100.0)  # LRU
    add_instance(manager, "model-b", est_memory_bytes=40, last_request_time=200.0)

    with patch_stop_instance(manager) as mock_stop:
        await manager._evict_if_needed(incoming_bytes=50)

    # Evicting model-a is enough: 40 (model-b) + 50 (incoming) fits in 100.
    mock_stop.assert_awaited_once_with("model-a")


async def test_evict_multiple_models_for_memory_budget(tmp_path: Path) -> None:
    """Memory pressure can require evicting more than one model."""
    manager = make_memory_manager(tmp_path, max_memory="100")
    add_instance(manager, "model-a", est_memory_bytes=60, last_request_time=100.0)  # LRU
    add_instance(manager, "model-b", est_memory_bytes=30, last_request_time=200.0)

    with patch_stop_instance(manager) as mock_stop:
        await manager._evict_if_needed(incoming_bytes=90)

    # 90 incoming leaves no room for either loaded model: both are evicted, LRU first.
    assert [c.args[0] for c in mock_stop.await_args_list] == ["model-a", "model-b"]


async def test_no_evict_when_memory_budget_fits(tmp_path: Path) -> None:
    manager = make_memory_manager(tmp_path, max_memory="200")
    add_instance(manager, "model-a", est_memory_bytes=40, last_request_time=100.0)
    add_instance(manager, "model-b", est_memory_bytes=40, last_request_time=200.0)

    with patch_stop_instance(manager) as mock_stop:
        await manager._evict_if_needed(incoming_bytes=50)

    mock_stop.assert_not_awaited()


async def test_oversized_model_evicts_all_and_still_starts(tmp_path: Path) -> None:
    """A model bigger than the whole budget evicts everything else but is not refused."""
    manager = make_memory_manager(tmp_path, max_memory="100")
    add_instance(manager, "model-a", est_memory_bytes=40, last_request_time=100.0)

    with patch_stop_instance(manager) as mock_stop:
        await manager._evict_if_needed(incoming_bytes=150)

    # model-a was evicted and _evict_if_needed returned so the load can proceed.
    mock_stop.assert_awaited_once_with("model-a")


async def test_memory_budget_prefers_idle_over_busy_lru(tmp_path: Path) -> None:
    """Under memory pressure, a busy LRU model is spared in favour of an idle one."""
    manager = make_memory_manager(tmp_path, max_memory="100")
    inst_a = add_instance(manager, "model-a", est_memory_bytes=40, last_request_time=100.0)
    inst_a.active_requests = 1
    add_instance(manager, "model-b", est_memory_bytes=40, last_request_time=200.0)

    with patch_stop_instance(manager) as mock_stop:
        await manager._evict_if_needed(incoming_bytes=50)

    mock_stop.assert_awaited_once_with("model-b")


def test_estimate_model_memory_single_file(tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"x" * 123)
    assert _estimate_model_memory(model) == 123


def test_estimate_model_memory_sharded_gguf(tmp_path: Path) -> None:
    """All shards of a sharded GGUF count, but unrelated files do not."""
    (tmp_path / "big-00001-of-00002.gguf").write_bytes(b"x" * 100)
    (tmp_path / "big-00002-of-00002.gguf").write_bytes(b"x" * 50)
    (tmp_path / "other-00001-of-00001.gguf").write_bytes(b"x" * 999)
    (tmp_path / "readme.txt").write_bytes(b"x" * 999)

    assert _estimate_model_memory(tmp_path / "big-00001-of-00002.gguf") == 150


def test_estimate_model_memory_onnx_dir(tmp_path: Path) -> None:
    """ASR models load every .onnx file in the directory."""
    (tmp_path / "encoder-model.onnx").write_bytes(b"x" * 70)
    (tmp_path / "decoder_joint-model.onnx").write_bytes(b"x" * 30)
    (tmp_path / "vocab.txt").write_bytes(b"x" * 999)

    assert _estimate_model_memory(tmp_path / "encoder-model.onnx") == 100


def test_estimate_model_memory_missing_file(tmp_path: Path) -> None:
    assert _estimate_model_memory(tmp_path / "gone.gguf") == 0


async def test_idle_watcher_detects_config_change(tmp_path: Path) -> None:
    """The idle watcher should detect config changes and stop the instance,
    even when no new request arrives to trigger ensure_running()."""
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config)

    # Instance started with no config file
    old_mtimes = (0.0, 0.0)
    inst = make_fake_instance("testmodel", model_path, old_mtimes)
    manager._instances["testmodel"] = inst

    # Config file created after startup — mtimes now differ
    cfg_path = model_path.with_suffix(".toml")
    cfg_path.write_text("ctx_size = 8192\n")

    with patch.object(manager, "_stop_instance", new_callable=AsyncMock) as mock_stop:
        # Run one iteration of the idle watcher by calling it with a short sleep
        with patch("drove.server_manager.asyncio.sleep", new_callable=AsyncMock):
            # _idle_watcher loops; after stopping it returns, so this will finish
            await manager._idle_watcher("testmodel")

        mock_stop.assert_awaited_once_with("testmodel")
    assert inst.needs_restart


@pytest.mark.parametrize(
    ("props", "expected"),
    [
        (httpx.Response(200, json={"default_generation_settings": {"n_ctx": 64000}}), 64000),
        (httpx.Response(200, json={"default_generation_settings": {"n_ctx": True}}), None),
        (httpx.Response(200, json={"default_generation_settings": {"n_ctx": 0}}), None),
        (httpx.Response(200, text="invalid"), None),
        (httpx.Response(404), None),
        (httpx.ReadTimeout("timeout"), None),
    ],
)
async def test_wait_for_health_success(
    tmp_path: Path, props: httpx.Response | Exception, expected: int | None
) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config)
    inst = make_fake_instance("testmodel", model_path, (0.0, 0.0))

    with patch("httpx.AsyncClient.get", side_effect=[httpx.Response(200), props]) as get:
        await manager._wait_for_health(inst)
    assert [call.args[0].rsplit("/", 1)[-1] for call in get.await_args_list] == ["health", "props"]
    assert inst.context_length == expected


async def test_wait_for_health_unexpected_exit(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config)
    inst = make_fake_instance("testmodel", model_path, (0.0, 0.0))

    # Simulate process exit
    inst.process.returncode = 1
    inst._stderr_buf.extend(b"error: failed to load model")

    with pytest.raises(RuntimeError) as excinfo:
        await manager._wait_for_health(inst)

    assert "Model server exited unexpectedly during startup" in str(excinfo.value)
    # stderr is kept for the operator, never in the message that can reach a client
    assert "error: failed to load model" not in str(excinfo.value)
    assert any("error: failed to load model" in n for n in excinfo.value.__notes__)
    assert isinstance(excinfo.value, BackendStartupError)
    assert excinfo.value.diagnosis is not None
    assert excinfo.value.diagnosis.reason == "the backend exited during startup"


async def test_wait_for_health_timeout(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.startup_timeout_seconds = 1.0
    manager = ServerManager(config)
    model_path = make_model(config)
    inst = make_fake_instance("testmodel", model_path, (0.0, 0.0))

    # Simulate always failing health check
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 503

    inst._stderr_buf.extend(b"some warning on stderr")

    # Mock time to traverse the deadline
    # _wait_for_health uses time.monotonic()
    # Initial call + loop call + loop exit
    with (
        patch("drove.server_manager.time.monotonic", side_effect=[0.0, 0.0, 2.0]),
        patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=mock_resp),
        patch("drove.server_manager.asyncio.sleep", new_callable=AsyncMock),
    ):
        with pytest.raises(TimeoutError) as excinfo:
            await manager._wait_for_health(inst)

    assert "did not become healthy within 1.0s" in str(excinfo.value)
    assert "some warning on stderr" not in str(excinfo.value)
    assert any("some warning on stderr" in n for n in excinfo.value.__notes__)
    assert isinstance(excinfo.value, BackendStartupError)
    assert excinfo.value.diagnosis is not None
    assert excinfo.value.diagnosis.reason == "it did not become ready within 1s"


# ── ASR backend ──────────────────────────────────────────────────────────────


def make_asr_model(config: Config, name: str = "parakeet") -> Path:
    model_dir = config.models_dir / name
    model_dir.mkdir(parents=True)
    (model_dir / "encoder-model.onnx").write_bytes(b"")
    (model_dir / "decoder_joint-model.onnx").write_bytes(b"")
    primary = sorted(model_dir.glob("*.onnx"))[0]
    return primary


def test_build_asr_command(tmp_path: Path) -> None:
    from drove.model_config import ModelConfig

    config = make_config(tmp_path)
    manager = ServerManager(config)
    primary = make_asr_model(config)
    cfg = ModelConfig(asr_model="nemo-parakeet-tdt-0.6b-v3", asr_quantization="int8")

    with patch("drove.server_manager._onnx_asr_available", return_value=True):
        cmd = manager._build_asr_command("parakeet", primary, cfg, 9000)

    assert cmd[1:3] == ["-m", "drove.workers.asr"]
    assert str(primary.parent) in cmd
    assert "nemo-parakeet-tdt-0.6b-v3" in cmd
    assert "9000" in cmd
    assert "--quantization" in cmd
    assert "int8" in cmd


def test_build_asr_command_requires_onnx_asr(tmp_path: Path) -> None:
    from drove.model_config import ModelConfig

    config = make_config(tmp_path)
    manager = ServerManager(config)
    primary = make_asr_model(config)

    with patch("drove.server_manager._onnx_asr_available", return_value=False):
        with pytest.raises(BackendStartupError, match="onnx-asr") as excinfo:
            manager._build_asr_command("parakeet", primary, ModelConfig(), 9000)
    assert excinfo.value.diagnosis is not None
    assert excinfo.value.diagnosis.message("parakeet") == (
        "Model 'parakeet' failed to start: the speech-to-text extra (onnx-asr) is not "
        "installed. Rerun 'make install' (its default extras include asr)."
    )


def test_infer_asr_model_type_from_download_info(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    primary = make_asr_model(config)
    primary.with_suffix(".toml").write_text(
        '[download]\nrepo_id = "istupakov/parakeet-tdt-0.6b-v3-onnx"\nfiles = []\n'
    )

    assert manager._infer_asr_model_type("parakeet", primary) == "nemo-parakeet-tdt-0.6b-v3"


def test_infer_asr_model_type_falls_back_to_model_name(tmp_path: Path) -> None:
    """Without download metadata, a recognised model name alone resolves the type."""
    config = make_config(tmp_path)
    manager = ServerManager(config)
    primary = make_asr_model(config, name="parakeet-tdt-0.6b-v3")

    inferred = manager._infer_asr_model_type("parakeet-tdt-0.6b-v3", primary)

    assert inferred == "nemo-parakeet-tdt-0.6b-v3"


def test_infer_asr_model_type_unknown_raises(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    primary = make_asr_model(config, name="mystery-model")

    with pytest.raises(BackendStartupError, match="asr_model") as excinfo:
        manager._infer_asr_model_type("mystery-model", primary)
    assert excinfo.value.diagnosis is not None
    assert excinfo.value.diagnosis.message("mystery-model") == (
        "Model 'mystery-model' failed to start: drove cannot tell which speech-to-text model "
        "type this is. Set it with 'drove models config mystery-model asr_model <type>' "
        "(for example nemo-parakeet-tdt-0.6b-v3)."
    )


# ── Concurrent cold starts during an eviction drain (#113) ───────────────────


def make_fake_process() -> MagicMock:
    """A fake backend process that exits when it is sent a signal."""
    process = MagicMock()
    process.returncode = None
    process.pid = 4242
    process.wait = AsyncMock(return_value=0)
    process.stderr.read = AsyncMock(return_value=b"")

    def exit_on_signal(_sig: int) -> None:
        process.returncode = 0

    process.send_signal.side_effect = exit_on_signal
    return process


class ColdStartRace:
    """Two cold-start requests for model-c that both wait on one drain of model-a.

    max_loaded_models=2 and models a and b are busy, so each request releases
    the manager lock to drain the LRU model-a. Each drain wait is gated: R1 is
    released first (with model-a drained) and runs to completion, then R2 is
    released. Any further drain is unexpected and fails the request. Only the
    process boundary is faked — ensure_running, eviction, _start and
    _stop_instance run for real.
    """

    def __init__(self, tmp_path: Path) -> None:
        config = Config(
            models_dir=tmp_path / "models",
            listen_port=8080,
            max_loaded_models=2,
            prompt_cache=False,
        )
        config.models_dir.mkdir()
        self.manager = ServerManager(config)
        now = time.monotonic()
        mtimes = (0.0, 0.0)
        self.inst_a = make_fake_instance(
            "model-a", make_model(config, "model-a"), mtimes, active_requests=1
        )
        self.inst_b = make_fake_instance(
            "model-b", make_model(config, "model-b"), mtimes, active_requests=1
        )
        self.inst_a.last_request_time = now - 20  # LRU: the drain victim
        self.inst_b.last_request_time = now - 10
        self.manager._instances["model-a"] = self.inst_a
        self.manager._instances["model-b"] = self.inst_b
        make_model(config, "model-c")
        self.spawned: list[MagicMock] = []
        self.requests: list[asyncio.Task[object | None]] = []
        self.draining = [asyncio.Event(), asyncio.Event()]
        self.drain_gates = [asyncio.Event(), asyncio.Event()]
        self.drain_calls = 0

    async def _spawn(self, *_args: Any, **_kwargs: Any) -> MagicMock:
        process = make_fake_process()
        self.spawned.append(process)
        return process

    async def _sleep(self, _seconds: float) -> None:
        if asyncio.current_task() not in self.requests:
            await asyncio.Event().wait()  # the idle watcher: park until cancelled
        call = self.drain_calls
        self.drain_calls += 1
        if call >= len(self.drain_gates):
            busy = {n: i.active_requests for n, i in self.manager._instances.items()}
            raise AssertionError(f"unexpected drain #{call + 1} with loaded models {busy}")
        self.draining[call].set()
        await self.drain_gates[call].wait()

    @contextlib.contextmanager
    def patched(self) -> Iterator[None]:
        with (
            patch("drove.server_manager.asyncio.sleep", new=self._sleep),
            patch("drove.server_manager.asyncio.create_subprocess_exec", new=self._spawn),
            patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
            patch.object(self.manager, "_wait_for_health", new=AsyncMock()),
        ):
            yield

    async def run(self, *, r2_claim: bool = True, before_r2: Any = None) -> None:
        """Drive the interleaving from #113: R1 and R2 for model-c both drain model-a."""
        manager = self.manager
        self.requests.append(asyncio.create_task(manager.ensure_running("model-c", claim=True)))
        await asyncio.wait_for(self.draining[0].wait(), 5)
        self.requests.append(asyncio.create_task(manager.ensure_running("model-c", claim=r2_claim)))
        await asyncio.wait_for(self.draining[1].wait(), 5)

        self.inst_a.active_requests = 0  # model-a's request finishes
        self.drain_gates[0].set()
        await asyncio.wait_for(self.requests[0], 5)  # R1 evicts A, starts and claims C
        if before_r2 is not None:
            before_r2()
        self.drain_gates[1].set()
        await asyncio.wait_for(self.requests[1], 5)

    def assert_no_orphans(self) -> None:
        tracked = {id(i.process) for i in self.manager._instances.values()}
        for process in self.spawned:
            assert id(process) in tracked or process.returncode is not None

    async def close(self) -> None:
        for task in self.requests:
            task.cancel()
        watchers = list(self.manager._idle_tasks.values())
        await self.manager.stop()
        await asyncio.gather(*self.requests, *watchers, return_exceptions=True)


async def test_concurrent_cold_start_reuses_peer_after_drain(tmp_path: Path) -> None:
    """A request whose model a peer started during the drain reuses that instance.

    Regression for #113: R2 must neither start a second model-c (orphaning
    R1's process) nor evict the busy model-b to make room for it.
    """
    race = ColdStartRace(tmp_path)
    manager = race.manager
    with race.patched():
        try:
            await race.run()

            assert len(race.spawned) == 1
            inst_c = manager._instances["model-c"]
            assert inst_c.process is race.spawned[0]
            assert inst_c.active_requests == 2  # both requests claimed the same C
            slot_1, slot_2 = (task.result() for task in race.requests)
            assert slot_1 is inst_c and slot_2 is inst_c
            assert "model-a" not in manager._instances
            race.inst_a.process.send_signal.assert_called_once()
            assert manager._instances["model-b"] is race.inst_b
            race.inst_b.process.send_signal.assert_not_called()
            race.assert_no_orphans()

            manager.request_finished("model-c", slot_1)
            assert inst_c.active_requests == 1
            manager.request_finished("model-c", slot_2)
            assert inst_c.active_requests == 0
            assert manager._instances["model-c"] is inst_c
            assert race.inst_b.active_requests == 1
        finally:
            await race.close()

    # Shutdown reaches the one model-c process: nothing is left untracked.
    race.spawned[0].send_signal.assert_called_once()


async def test_concurrent_cold_start_spares_busy_lru_peer(tmp_path: Path) -> None:
    """R2 does not drain R1's model-c even when it is the LRU busy model."""
    race = ColdStartRace(tmp_path)
    manager = race.manager

    def age_model_c() -> None:
        # model-c becomes older than model-b, so it is the LRU of the busy set.
        manager._instances["model-c"].last_request_time = race.inst_b.last_request_time - 5

    with race.patched():
        try:
            await race.run(before_r2=age_model_c)

            assert len(race.spawned) == 1
            inst_c = manager._instances["model-c"]
            assert inst_c.process is race.spawned[0]
            inst_c.process.send_signal.assert_not_called()
            assert inst_c.active_requests == 2
            assert manager._instances["model-b"] is race.inst_b
            race.assert_no_orphans()

            for task in race.requests:
                manager.request_finished("model-c", task.result())
            assert manager._instances["model-c"] is inst_c
            assert inst_c.active_requests == 0
            assert race.inst_b.active_requests == 1
        finally:
            await race.close()


async def test_concurrent_cold_start_reuse_without_claim(tmp_path: Path) -> None:
    """A peer-reusing request with claim=False leaves the request count alone."""
    race = ColdStartRace(tmp_path)
    with race.patched():
        try:
            await race.run(r2_claim=False)

            assert len(race.spawned) == 1
            assert race.manager._instances["model-c"].active_requests == 1
            assert race.requests[1].result() is None
        finally:
            await race.close()


async def test_concurrent_cold_start_replaces_peer_that_died(tmp_path: Path) -> None:
    """If the peer's model-c exited during the drain, it is cleaned up and restarted."""
    race = ColdStartRace(tmp_path)
    manager = race.manager

    def crash_model_c() -> None:
        manager._instances["model-c"].process.returncode = 1

    with race.patched():
        try:
            await race.run(before_r2=crash_model_c)

            assert len(race.spawned) == 2
            inst_c = manager._instances["model-c"]
            assert inst_c.process is race.spawned[1]
            assert inst_c.active_requests == 1  # only R2's claim is on the new process
            assert manager._instances["model-b"] is race.inst_b
            race.assert_no_orphans()

            # R1's request ran on the dead process: finishing it must not
            # release R2's slot on the replacement.
            slot_1, slot_2 = (task.result() for task in race.requests)
            assert slot_1 is not inst_c and slot_2 is inst_c
            manager.request_finished("model-c", slot_1)
            assert inst_c.active_requests == 1
            manager.request_finished("model-c", slot_2)
            assert inst_c.active_requests == 0
        finally:
            await race.close()


@pytest.mark.parametrize("state", ["live", "dead", "watcher"])
async def test_start_refuses_already_registered_model(tmp_path: Path, state: str) -> None:
    """_start never overwrites a tracked instance or idle watcher, live or not."""
    config = make_config(tmp_path)
    manager = ServerManager(config)
    inst = make_fake_instance("model-c", make_model(config, "model-c"), (0.0, 0.0))
    watcher: asyncio.Task[Any] | None = None
    if state == "watcher":
        watcher = asyncio.create_task(asyncio.Event().wait())
        manager._idle_tasks["model-c"] = watcher
    else:
        if state == "dead":
            inst.process.returncode = 1
        manager._instances["model-c"] = inst
    spawn = AsyncMock(return_value=make_fake_process())

    try:
        with (
            patch("drove.server_manager.asyncio.create_subprocess_exec", spawn),
            patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
            patch.object(manager, "_wait_for_health", new=AsyncMock()),
        ):
            async with manager._lock:
                with pytest.raises(RuntimeError, match="already registered"):
                    await manager._start("model-c")

        spawn.assert_not_called()
        if watcher is not None:
            assert manager._idle_tasks["model-c"] is watcher
            assert not watcher.cancelled()
            assert "model-c" not in manager._instances
        else:
            assert manager._instances["model-c"] is inst
            assert "model-c" not in manager._idle_tasks
            inst.process.send_signal.assert_not_called()
    finally:
        for task in [watcher, *manager._idle_tasks.values()]:
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


async def test_evict_returns_when_target_already_running(tmp_path: Path) -> None:
    """At capacity, nothing is drained or evicted once the target model is running."""
    config = Config(models_dir=tmp_path / "models", listen_port=8080, max_loaded_models=2)
    config.models_dir.mkdir()
    manager = ServerManager(config)
    mtimes = (0.0, 0.0)
    manager._instances["model-a"] = make_fake_instance(
        "model-a", make_model(config, "model-a"), mtimes, active_requests=1
    )
    manager._instances["model-c"] = make_fake_instance(
        "model-c", make_model(config, "model-c"), mtimes, active_requests=1
    )

    with (
        patch("drove.server_manager.asyncio.sleep", side_effect=AssertionError("drained")),
        patch_stop_instance(manager) as mock_stop,
    ):
        async with manager._lock:
            await manager._evict_if_needed(model_name="model-c")

    mock_stop.assert_not_awaited()


async def test_memory_evict_returns_when_target_already_running(tmp_path: Path) -> None:
    """A running target's memory is not counted twice against max_memory."""
    manager = make_memory_manager(tmp_path, max_memory="100")
    add_instance(manager, "model-a", est_memory_bytes=60, last_request_time=100.0)
    add_instance(manager, "model-c", est_memory_bytes=30, last_request_time=200.0)

    with patch_stop_instance(manager) as mock_stop:
        await manager._evict_if_needed(incoming_bytes=30, model_name="model-c")

    mock_stop.assert_not_awaited()


def test_request_finished_ignores_slot_of_replaced_instance(tmp_path: Path) -> None:
    """A slot from a stopped instance never releases its replacement's requests."""
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config)
    old = make_fake_instance("testmodel", model_path, (0.0, 0.0), active_requests=1)
    new = make_fake_instance("testmodel", model_path, (0.0, 0.0), active_requests=1)
    manager._instances["testmodel"] = new

    manager.request_finished("testmodel", old)
    assert new.active_requests == 1

    manager.request_finished("testmodel", new)
    assert new.active_requests == 0


def test_request_started_returns_the_claimed_slot(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    inst = make_fake_instance("testmodel", make_model(config), (0.0, 0.0))
    manager._instances["testmodel"] = inst

    assert manager.request_started("testmodel") is inst
    assert inst.active_requests == 1
    assert manager.request_started("missing") is None


# A stand-in backend: floods stdout before binding (like a chatty model load)
# and on every request (like an access log), and writes a stderr burst ending
# in a sentinel. With an unread stdout pipe it blocks once ~192 KiB are queued.
_FLOODING_BACKEND = """
import http.server, sys
sys.stdout.buffer.write(b"x" * (1024 * 1024))
sys.stdout.flush()

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        sys.stdout.buffer.write(b"GET 200 OK\\n" * 50000)
        sys.stdout.flush()
        sys.stderr.write("e" * 300000 + "\\nSENTINEL\\n")
        sys.stderr.flush()
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass

http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


@pytest.mark.parametrize("backend", [BACKEND_LLAMA, BACKEND_ASR, BACKEND_TTS])
async def test_backend_output_flood_does_not_block(tmp_path: Path, backend: str) -> None:
    config = make_config(tmp_path)
    config.llama_server_bin = sys.executable
    config.prompt_cache = False
    config.startup_timeout_seconds = 10
    make_model(config)
    manager = ServerManager(config)

    def command(*args: Any) -> list[str]:
        port = next(a for a in args if isinstance(a, int))
        return [sys.executable, "-c", _FLOODING_BACKEND, str(port)]

    def llama_args(*args: Any, **_kwargs: Any) -> list[str]:
        return command(*args)[1:]

    with (
        patch("drove.server_manager.detect_backend", return_value=backend),
        patch.object(manager, "_build_args", side_effect=llama_args),
        patch.object(manager, "_build_asr_command", side_effect=command),
        patch.object(manager, "_build_tts_command", side_effect=command),
    ):
        try:
            await asyncio.wait_for(manager.ensure_running("testmodel"), 20)
            inst = manager._instances["testmodel"]
            async with httpx.AsyncClient() as client:
                for _ in range(2):
                    url = f"http://127.0.0.1:{inst.port}/v1/models"
                    resp = await asyncio.wait_for(client.get(url), 10)
                    assert resp.status_code == 200
            for _ in range(200):
                if inst.stderr_text.endswith("SENTINEL"):
                    break
                await asyncio.sleep(0.02)
            assert inst.stderr_text.endswith("SENTINEL")
            assert len(inst._stderr_buf) <= 256 * 1024
        finally:
            await asyncio.wait_for(manager.stop(), 20)


def _hung_process() -> MagicMock:
    """A process that ignores every signal, never reaps, and never closes stderr."""

    async def never_reaped() -> int:
        await asyncio.Event().wait()
        return 0

    process = MagicMock(pid=12345, returncode=None)
    process.wait = AsyncMock(side_effect=never_reaped)
    process.stderr = asyncio.StreamReader()
    return process


@pytest.mark.parametrize("backend", [BACKEND_LLAMA, BACKEND_ASR, BACKEND_TTS])
async def test_stop_finishes_when_wait_never_resolves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    backend: str,
) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    inst = _ModelInstance("stuck", _hung_process(), 9999, make_model(config), (0.0, 0.0), backend)
    inst.start_stderr_reader()
    manager._instances["stuck"] = inst
    monkeypatch.setattr("drove.server_manager.STOP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(manager, "_save_prompt_cache", AsyncMock())

    with patch("drove.server_manager.os.killpg"), caplog.at_level(logging.WARNING):
        await asyncio.wait_for(manager.stop_model("stuck"), 2)

    assert "stuck" not in manager._instances
    assert "did not exit" in caplog.text
    await asyncio.wait_for(manager._lock.acquire(), 1)
    manager._lock.release()
    # Whatever still holds stderr keeps being drained until it closes.
    stderr = inst.process.stderr
    assert stderr is not None and inst._stderr_task is not None
    stderr.feed_data(b"late output")
    await asyncio.sleep(0.05)
    assert inst.stderr_text == "late output"
    stderr.feed_eof()
    await asyncio.wait_for(asyncio.wait({inst._stderr_task}), 1)
    assert not inst._stderr_task.cancelled()


async def test_stop_finishes_for_child_holding_pipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The backend ignores SIGTERM and its own child keeps stderr open, so even
    # after SIGKILL asyncio never sees the pipes close.
    script = """
import os, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if os.fork() == 0:
    flood = b"e" * (1024 * 1024) + b"\\nSENTINEL\\n"
    signal.signal(signal.SIGUSR1, lambda *_: os.write(2, flood))
    os.write(2, b"%d\\n" % os.getpid())
time.sleep(60)
"""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    assert process.stderr is not None
    holder_pid = int(await asyncio.wait_for(process.stderr.readline(), 5))
    config = make_config(tmp_path)
    manager = ServerManager(config)
    inst = _ModelInstance("stubborn", process, 9999, make_model(config), (0.0, 0.0))
    inst.start_stderr_reader()
    manager._instances["stubborn"] = inst
    monkeypatch.setattr("drove.server_manager.STOP_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(manager, "_save_prompt_cache", AsyncMock())
    try:
        await asyncio.wait_for(manager.stop(), 5)
        assert not manager._instances
        assert process.returncode == -signal.SIGKILL
        # The surviving holder's output is still drained, so it cannot block...
        os.kill(holder_pid, signal.SIGUSR1)
        for _ in range(150):
            if inst.stderr_text.endswith("SENTINEL"):
                break
            await asyncio.sleep(0.02)
        assert inst.stderr_text.endswith("SENTINEL")
        # ...and once it exits the reader reaches EOF and the pipe is released.
        os.kill(holder_pid, signal.SIGKILL)
        await asyncio.wait_for(process.wait(), 5)
        assert inst._stderr_task is not None
        await asyncio.wait_for(asyncio.wait({inst._stderr_task}), 1)
        assert not inst._stderr_task.cancelled()
    finally:
        for pid in (holder_pid, process.pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        await asyncio.wait_for(process.wait(), 5)


async def test_cancelled_stop_kills_backend_and_keeps_draining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = """
import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
sys.stderr.write("READY\\n")
sys.stderr.flush()
time.sleep(60)
"""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    assert process.stderr is not None
    assert await asyncio.wait_for(process.stderr.readline(), 5) == b"READY\n"
    config = make_config(tmp_path)
    manager = ServerManager(config)
    inst = _ModelInstance("stubborn", process, 9999, make_model(config), (0.0, 0.0))
    inst.start_stderr_reader()
    manager._instances["stubborn"] = inst
    monkeypatch.setattr(manager, "_save_prompt_cache", AsyncMock())
    try:
        stop = asyncio.create_task(manager.stop_model("stubborn"))
        await asyncio.sleep(0.2)  # inside the SIGTERM grace wait
        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop
        assert not manager._instances
        # The untracked backend must not survive with an unread pipe.
        assert await asyncio.wait_for(process.wait(), 5) == -signal.SIGKILL
        assert inst._stderr_task is not None
        await asyncio.wait_for(asyncio.wait({inst._stderr_task}), 1)
        assert not inst._stderr_task.cancelled()
    finally:
        if process.returncode is None:
            process.kill()
        await asyncio.wait_for(process.wait(), 5)


@pytest.mark.parametrize("name", ["./testmodel", "testmodel/", "org//testmodel", "../x", "", "/"])
async def test_ensure_running_rejects_noncanonical_names_before_lookup(
    tmp_path: Path, name: str
) -> None:
    """Alternate spellings must not become separate instance keys (#110)."""
    config = make_config(tmp_path)
    make_model(config)
    manager = ServerManager(config)
    with patch.object(manager, "_start", new_callable=AsyncMock) as start:
        with pytest.raises(ValueError, match="model name"):
            await manager.ensure_running(name)
    start.assert_not_awaited()
    assert manager._instances == {}


async def test_invalid_backend_is_detected_before_eviction(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.max_loaded_models = 1
    manager = ServerManager(config)
    other = make_model(config, "other")
    manager._instances["other"] = make_fake_instance("other", other, (0.0, 0.0))
    model_path = make_model(config, "bad")
    model_path.with_suffix(".toml").write_text('backend = "nope"\n')

    with (
        patch_stop_instance(manager) as stop,
        pytest.raises(ValueError, match="Unknown backend"),
    ):
        await manager.ensure_running("bad")

    stop.assert_not_awaited()
    assert list(manager._instances) == ["other"]


async def test_broken_sidecar_does_not_stop_idle_instance_with_changed_config(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config, "m")
    inst = make_fake_instance("m", model_path, (-1.0, -1.0))  # mtimes differ: config "changed"
    manager._instances["m"] = inst
    model_path.with_suffix(".toml").write_text("ctx_size = = 1\n")

    with patch_stop_instance(manager) as stop, pytest.raises(ValueError):
        await manager.ensure_running("m")

    stop.assert_not_awaited()
    assert manager._instances["m"] is inst


async def test_missing_binary_raises_backend_unavailable(tmp_path: Path) -> None:
    from drove.server_manager import BackendUnavailableError

    config = make_config(tmp_path)
    manager = ServerManager(config)
    make_model(config, "m")
    config.runtime = "system"
    with (
        patch("drove.server_manager.shutil.which", return_value=None),
        patch.object(manager, "_evict_if_needed", new_callable=AsyncMock) as evict,
        pytest.raises(BackendUnavailableError, match="llama-server"),
    ):
        await manager.ensure_running("m")
    evict.assert_not_awaited()


async def test_exec_oserror_raises_backend_unavailable_with_cause(tmp_path: Path) -> None:
    from drove.server_manager import BackendUnavailableError

    config = make_config(tmp_path)
    manager = ServerManager(config)
    make_model(config, "m")
    boom = OSError(8, "Exec format error")
    with (
        patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
        patch(
            "drove.server_manager.asyncio.create_subprocess_exec",
            new=AsyncMock(side_effect=boom),
        ),
        pytest.raises(BackendUnavailableError) as excinfo,
    ):
        await manager.ensure_running("m")
    assert excinfo.value.__cause__ is boom


async def test_sidecar_edited_during_eviction_drain_is_what_launches(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config, "m")
    sidecar = model_path.with_suffix(".toml")
    sidecar.write_text("ctx_size = 4096\n")
    spawn = AsyncMock(return_value=make_fake_process())

    async def edit_while_draining(*_: Any, **__: Any) -> None:
        sidecar.write_text("ctx_size = 8192\n")

    with (
        patch.object(manager, "_evict_if_needed", side_effect=edit_while_draining),
        patch("drove.server_manager.asyncio.create_subprocess_exec", spawn),
        patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
        patch.object(manager, "_wait_for_health", new=AsyncMock()),
        patch.object(manager, "_start_idle_watcher"),
    ):
        await manager.ensure_running("m")

    cmd = list(spawn.await_args.args)
    assert cmd[cmd.index("--ctx-size") + 1] == "8192"


async def test_context_edit_during_spawn_is_detected(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.prompt_cache = False
    manager = ServerManager(config)
    model_path = make_model(config, "m")

    async def spawn(*args: str, **kwargs: Any) -> MagicMock:
        # The command is already fixed. A sidecar created now applies to the next start.
        model_path.with_suffix(".toml").write_text("ctx_size = 64000\n")
        return make_fake_process()

    async def healthy(inst: _ModelInstance) -> None:
        inst.context_length = 1_048_576

    with (
        patch("drove.server_manager.asyncio.create_subprocess_exec", spawn),
        patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
        patch.object(manager, "_wait_for_health", healthy),
        patch.object(manager, "_start_idle_watcher"),
    ):
        await manager.ensure_running("m")

    assert not manager.context_snapshot()["m"].matches(model_path, config.models_dir)
    assert not manager._is_ready("m", manager._instances["m"])


async def test_sidecar_broken_during_eviction_drain_is_rejected(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model_path = make_model(config, "m")
    sidecar = model_path.with_suffix(".toml")
    sidecar.write_text("ctx_size = 4096\n")
    spawn = AsyncMock(return_value=make_fake_process())

    async def break_while_draining(*_: Any, **__: Any) -> None:
        sidecar.write_text("ctx_size = = 1\n")

    with (
        patch.object(manager, "_evict_if_needed", side_effect=break_while_draining),
        patch("drove.server_manager.asyncio.create_subprocess_exec", spawn),
        patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
        pytest.raises(ValueError),
    ):
        await manager.ensure_running("m")

    spawn.assert_not_awaited()
    assert not manager._instances


def test_vision_model_args_pass_distinct_model_and_mmproj(tmp_path: Path) -> None:
    """An earlier-sorting projector must not become --model (issue #116)."""
    from drove.model_config import load_model_config

    config = make_config(tmp_path)
    model_dir = config.models_dir / "vis"
    model_dir.mkdir()
    projector = model_dir / "mmproj-F16.gguf"
    projector.write_bytes(b"")
    weights = model_dir / "zeta-q4_k_m.gguf"
    weights.write_bytes(b"")
    weights.with_suffix(".toml").write_text('ctx_size = 4096\nmmproj = "mmproj-F16.gguf"\n')
    manager = ServerManager(config)

    model_path = manager._resolve_model("vis")
    args = manager._build_args(model_path, load_model_config(model_path), 9999)

    assert model_path == weights
    assert args[args.index("--model") + 1] == str(weights)
    assert args[args.index("--mmproj") + 1] == str(projector)
    assert args[args.index("--model") + 1] != args[args.index("--mmproj") + 1]
    assert args[args.index("--ctx-size") + 1] == "4096"


# ── Lock scope and idle-watcher races (#115) ────────────────────────────────


class ColdStartGate:
    """Real ensure_running/_start/eviction with only the process boundary faked.

    Health for the models in *gated* blocks until ``release(name)``; every other
    model becomes healthy at once. ``spawned`` records each launched process.
    """

    def __init__(self, tmp_path: Path, *, max_loaded_models: int, gated: tuple[str, ...]) -> None:
        config = Config(
            models_dir=tmp_path / "models",
            listen_port=8080,
            max_loaded_models=max_loaded_models,
            prompt_cache=False,
        )
        config.models_dir.mkdir()
        self.config = config
        self.manager = ServerManager(config)
        self.gates = {name: asyncio.Event() for name in gated}
        self.health_failures: dict[str, int] = {}
        self.spawned: list[tuple[str, MagicMock]] = []
        self.tasks: list[asyncio.Task[Any]] = []

    def add_loaded(self, name: str, *, active_requests: int = 0) -> _ModelInstance:
        inst = make_fake_instance(name, make_model(self.config, name), (0.0, 0.0), active_requests)
        self.manager._instances[name] = inst
        return inst

    async def _spawn(self, *args: Any, **_kwargs: Any) -> MagicMock:
        process = make_fake_process()
        model_arg = next(str(a) for a in args if str(a).endswith(".gguf"))
        self.spawned.append((Path(model_arg).stem, process))
        return process

    async def _health(self, inst: _ModelInstance) -> None:
        if self.health_failures.get(inst.model_name, 0) > 0:
            self.health_failures[inst.model_name] -= 1
            raise RuntimeError("Model server exited unexpectedly during startup")
        gate = self.gates.get(inst.model_name)
        if gate is not None:
            await gate.wait()

    @contextlib.contextmanager
    def patched(self) -> Iterator[None]:
        with (
            patch("drove.server_manager.asyncio.create_subprocess_exec", new=self._spawn),
            patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
            patch.object(self.manager, "_wait_for_health", new=self._health),
        ):
            yield

    def request(self, name: str, *, claim: bool = True) -> asyncio.Task[Any]:
        task = asyncio.create_task(self.manager.ensure_running(name, claim=claim))
        self.tasks.append(task)
        return task

    async def until(self, condition: Any, what: str) -> None:
        for _ in range(200):
            if condition():
                return
            await asyncio.sleep(0)
        raise AssertionError(f"timed out waiting for {what}")

    async def close(self) -> None:
        for gate in self.gates.values():
            gate.set()
        for task in self.tasks:
            task.cancel()
        watchers = list(self.manager._idle_tasks.values())
        for watcher in watchers:
            watcher.cancel()
        await asyncio.gather(*self.tasks, *watchers, return_exceptions=True)


async def test_loaded_model_is_served_while_another_cold_starts_with_start_stubbed(
    tmp_path: Path,
) -> None:
    """AC1 as written in #115: C's whole _start blocks, A is still claimed at once."""
    config = Config(models_dir=tmp_path / "models", listen_port=8080, max_loaded_models=2)
    config.models_dir.mkdir()
    config.llama_server_bin = sys.executable  # Executable preflight before the stubbed start.
    manager = ServerManager(config)
    inst_a = make_fake_instance("model-a", make_model(config, "model-a"), (0.0, 0.0))
    manager._instances["model-a"] = inst_a
    make_model(config, "model-c")
    release_c = asyncio.Event()
    started_c = asyncio.Event()

    async def blocking_start(_name: str) -> None:
        started_c.set()
        await release_c.wait()

    with patch.object(manager, "_start", new_callable=AsyncMock, side_effect=blocking_start):
        cold = asyncio.create_task(manager.ensure_running("model-c", claim=True))
        try:
            await asyncio.wait_for(started_c.wait(), 1)
            slot = await asyncio.wait_for(manager.ensure_running("model-a", claim=True), 1)
            assert slot is inst_a
            assert inst_a.active_requests == 1
            assert not release_c.is_set()
            assert not cold.done()
        finally:
            release_c.set()
            cold.cancel()
            await asyncio.gather(cold, return_exceptions=True)


async def test_health_wait_and_cache_restore_run_outside_the_lock(tmp_path: Path) -> None:
    """While C waits for health or restores its cache, the manager lock is free."""
    gate = ColdStartGate(tmp_path, max_loaded_models=2, gated=("model-c",))
    manager = gate.manager
    manager._config.prompt_cache = True
    inst_a = gate.add_loaded("model-a")
    make_model(gate.config, "model-c")
    restore_gate = asyncio.Event()
    lock_held_during_restore: list[bool] = []

    async def restore(_inst: _ModelInstance, _cache_dir: Path) -> None:
        lock_held_during_restore.append(manager._lock.locked())
        await restore_gate.wait()

    with (
        gate.patched(),
        patch.object(manager, "_prepare_prompt_cache_dir", return_value=tmp_path),
        patch.object(manager, "_detect_sliding_window", new=AsyncMock(return_value=False)),
        patch.object(manager, "_restore_prompt_cache", new=restore),
    ):
        try:
            cold = gate.request("model-c")
            await gate.until(lambda: "model-c" in manager._starting, "model-c to spawn")
            assert not manager._lock.locked()
            # A loaded model is claimed while C is still unhealthy.
            slot_a = await asyncio.wait_for(manager.ensure_running("model-a", claim=True), 1)
            assert slot_a is inst_a

            gate.gates["model-c"].set()
            await gate.until(lambda: lock_held_during_restore, "the cache restore")
            assert lock_held_during_restore == [False]
            # Not claimable before its cache is restored: a second request waits.
            peer = gate.request("model-c")
            await asyncio.sleep(0)
            assert not peer.done()
            assert manager._instances["model-c"].active_requests == 0

            restore_gate.set()
            slot_1, slot_2 = await asyncio.wait_for(asyncio.gather(cold, peer), 1)
            inst_c = manager._instances["model-c"]
            assert slot_1 is inst_c and slot_2 is inst_c
            assert inst_c.active_requests == 2
            assert len(gate.spawned) == 1
            assert manager._starting == {}
        finally:
            restore_gate.set()
            await gate.close()


async def test_starting_model_is_never_evicted(tmp_path: Path) -> None:
    """At capacity with only a starting model loaded, a new model waits for it."""
    gate = ColdStartGate(tmp_path, max_loaded_models=1, gated=("model-c",))
    manager = gate.manager
    make_model(gate.config, "model-c")
    make_model(gate.config, "model-d")
    with gate.patched():
        try:
            cold = gate.request("model-c", claim=False)
            await gate.until(lambda: "model-c" in manager._starting, "model-c to spawn")
            proc_c = gate.spawned[0][1]
            other = gate.request("model-d")
            for _ in range(20):
                await asyncio.sleep(0)
            assert not other.done()
            proc_c.send_signal.assert_not_called()
            assert [name for name, _ in gate.spawned] == ["model-c"]

            gate.gates["model-c"].set()
            await asyncio.wait_for(cold, 1)
            # C is ready and idle, so D may now evict it under the usual rules.
            slot_d = await asyncio.wait_for(other, 1)
            assert slot_d is manager._instances["model-d"]
            proc_c.send_signal.assert_called_once()
            assert set(manager._instances) == {"model-d"}
        finally:
            await gate.close()


async def test_stop_during_start_fails_the_start_and_keeps_the_cache(tmp_path: Path) -> None:
    """stop_model while C is starting stops it once, skips the cache save, and settles."""
    gate = ColdStartGate(tmp_path, max_loaded_models=2, gated=("model-c",))
    manager = gate.manager
    make_model(gate.config, "model-c")
    save = AsyncMock()
    with gate.patched(), patch.object(manager, "_save_prompt_cache", new=save):
        try:
            cold = gate.request("model-c")
            peer = gate.request("model-c")
            await gate.until(lambda: "model-c" in manager._starting, "model-c to spawn")
            await asyncio.wait_for(manager.stop_model("model-c"), 1)
            gate.gates["model-c"].set()

            with pytest.raises(RuntimeError, match="stopped while starting"):
                await asyncio.wait_for(cold, 1)
            # The waiting peer is not stranded: it starts the model afresh.
            slot = await asyncio.wait_for(peer, 1)
            assert slot is manager._instances["model-c"]
            assert len(gate.spawned) == 2
            gate.spawned[0][1].send_signal.assert_called_once()
            save.assert_not_awaited()
            assert manager._starting == {}
        finally:
            await gate.close()


async def test_failed_start_settles_waiting_requests(tmp_path: Path) -> None:
    """A health failure stops the process, raises to its starter, and frees waiters."""
    gate = ColdStartGate(tmp_path, max_loaded_models=2, gated=("model-c",))
    gate.health_failures["model-c"] = 1
    manager = gate.manager
    make_model(gate.config, "model-c")
    with gate.patched():
        try:
            gate.gates["model-c"].set()
            cold = gate.request("model-c")
            peer = gate.request("model-c")
            with pytest.raises(RuntimeError, match="exited unexpectedly"):
                await asyncio.wait_for(cold, 1)
            slot = await asyncio.wait_for(peer, 1)
            assert slot is manager._instances["model-c"]
            assert len(gate.spawned) == 2
            gate.spawned[0][1].send_signal.assert_called_once()
            assert manager._starting == {}
            assert not manager._lock.locked()
        finally:
            await gate.close()


async def _idle_watcher_race(tmp_path: Path, claim: Any) -> None:
    """Hold the lock, queue A's watcher on it, claim A, then release the lock."""
    config = Config(models_dir=tmp_path / "models", listen_port=8080, idle_timeout_seconds=1)
    config.models_dir.mkdir()
    manager = ServerManager(config)
    inst = make_fake_instance("model-a", make_model(config, "model-a"), (0.0, 0.0))
    inst.last_request_time = time.monotonic() - 60  # idle well past the timeout
    manager._instances["model-a"] = inst

    with (
        patch("drove.server_manager.IDLE_CHECK_INTERVAL_SECONDS", 0),
        patch_stop_instance(manager) as mock_stop,
    ):
        await manager._lock.acquire()  # e.g. another model's eviction
        manager._start_idle_watcher("model-a")
        watcher = manager._idle_tasks["model-a"]
        try:
            for _ in range(200):
                if manager._lock._waiters:  # the watcher queued on the lock
                    break
                await asyncio.sleep(0)
            else:
                raise AssertionError("watcher never queued on the lock")

            slot = await asyncio.wait_for(claim(manager), 1)
            assert slot is inst
            assert inst.active_requests == 1

            manager._lock.release()
            for _ in range(50):
                await asyncio.sleep(0)
            mock_stop.assert_not_awaited()
            assert manager._instances["model-a"] is inst
            assert not watcher.done()
        finally:
            if manager._lock.locked():
                manager._lock.release()
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)


async def test_idle_watcher_spares_model_claimed_while_it_waited_for_lock(tmp_path: Path) -> None:
    """AC2: a request claims A between the watcher's check and its lock."""
    await _idle_watcher_race(tmp_path, lambda m: m.ensure_running("model-a", claim=True))


async def test_idle_watcher_spares_model_claimed_by_model_less_request(tmp_path: Path) -> None:
    """AC3: the same race through the model-less request_started fallback."""

    async def claim(manager: ServerManager) -> object | None:
        return manager.request_started("model-a")

    await _idle_watcher_race(tmp_path, claim)


async def test_idle_watcher_stops_model_still_idle_after_lock(tmp_path: Path) -> None:
    """With no claim in the window, the re-check still stops an idle model."""
    config = Config(models_dir=tmp_path / "models", listen_port=8080, idle_timeout_seconds=1)
    config.models_dir.mkdir()
    manager = ServerManager(config)
    inst = make_fake_instance("model-a", make_model(config, "model-a"), (0.0, 0.0))
    inst.last_request_time = time.monotonic() - 60
    manager._instances["model-a"] = inst

    with (
        patch("drove.server_manager.IDLE_CHECK_INTERVAL_SECONDS", 0),
        patch_stop_instance(manager) as mock_stop,
    ):
        await asyncio.wait_for(manager._idle_watcher("model-a"), 1)

    mock_stop.assert_awaited_once_with("model-a")


async def test_idle_watcher_leaves_a_replacement_instance_alone(tmp_path: Path) -> None:
    """A watcher whose instance was replaced exits without stopping the new one."""
    config = Config(models_dir=tmp_path / "models", listen_port=8080, idle_timeout_seconds=1)
    config.models_dir.mkdir()
    manager = ServerManager(config)
    model_path = make_model(config, "model-a")
    old = make_fake_instance("model-a", model_path, (0.0, 0.0))
    manager._instances["model-a"] = old
    with (
        patch("drove.server_manager.IDLE_CHECK_INTERVAL_SECONDS", 0),
        patch_stop_instance(manager) as mock_stop,
    ):
        await manager._lock.acquire()
        watcher = asyncio.create_task(manager._idle_watcher("model-a"))
        old.last_request_time = time.monotonic() - 60
        for _ in range(200):
            if manager._lock._waiters:
                break
            await asyncio.sleep(0)
        new = make_fake_instance("model-a", model_path, (0.0, 0.0))
        new.last_request_time = time.monotonic() - 60
        manager._instances["model-a"] = new
        manager._lock.release()
        await asyncio.wait_for(watcher, 1)

    mock_stop.assert_not_awaited()
    assert manager._instances["model-a"] is new


async def test_fallback_model_prefers_ready_and_waits_out_a_start(tmp_path: Path) -> None:
    """The model-less fallback skips a starting model, or waits for it when it is the only one."""
    gate = ColdStartGate(tmp_path, max_loaded_models=2, gated=("model-c",))
    manager = gate.manager
    make_model(gate.config, "model-c")
    with gate.patched():
        try:
            cold = gate.request("model-c")
            await gate.until(lambda: "model-c" in manager._starting, "model-c to spawn")
            waiter = asyncio.create_task(manager.fallback_model())
            gate.tasks.append(waiter)
            await asyncio.sleep(0)
            assert not waiter.done()

            inst_a = gate.add_loaded("model-a")
            # A ready model is preferred over the starting one.
            assert manager.current_model == "model-a"
            assert await manager.fallback_model() == "model-a"
            assert inst_a.active_requests == 0

            gate.gates["model-c"].set()
            await asyncio.wait_for(cold, 1)
            # Once C is ready it is first in load order again.
            assert await asyncio.wait_for(waiter, 1) == "model-c"
        finally:
            await gate.close()


async def test_drain_resuming_while_peer_starts_target_waits_for_it(tmp_path: Path) -> None:
    """R2's drain resumes while R1's model-c is spawned but unhealthy (#115 plan PC2).

    R2 must neither claim the starting instance nor stop it, and only one
    process is spawned; once model-c is ready both requests share it.
    """
    race = ColdStartRace(tmp_path)
    manager = race.manager
    health_gate = asyncio.Event()
    real_sleep = asyncio.sleep  # the race parks every other sleep while patched

    async def health(_inst: _ModelInstance) -> None:
        await health_gate.wait()

    with race.patched(), patch.object(manager, "_wait_for_health", new=health):
        try:
            r1 = asyncio.create_task(manager.ensure_running("model-c", claim=True))
            race.requests.append(r1)
            await asyncio.wait_for(race.draining[0].wait(), 5)
            r2 = asyncio.create_task(manager.ensure_running("model-c", claim=True))
            race.requests.append(r2)
            await asyncio.wait_for(race.draining[1].wait(), 5)

            race.inst_a.active_requests = 0
            race.drain_gates[0].set()  # R1 evicts A, spawns C, waits for health
            for _ in range(50):
                await real_sleep(0)
            assert "model-c" in manager._starting
            race.drain_gates[1].set()  # R2's drain resumes with C still starting
            for _ in range(50):
                await real_sleep(0)
            inst_c = manager._instances["model-c"]
            assert not r1.done() and not r2.done()
            assert inst_c.active_requests == 0
            inst_c.process.send_signal.assert_not_called()
            assert len(race.spawned) == 1

            health_gate.set()
            slot_1, slot_2 = await asyncio.wait_for(asyncio.gather(r1, r2), 5)
            assert slot_1 is inst_c and slot_2 is inst_c
            assert inst_c.active_requests == 2
            assert len(race.spawned) == 1
            race.assert_no_orphans()
        finally:
            health_gate.set()
            await race.close()


async def test_cancelled_start_cleans_up_and_frees_waiters(tmp_path: Path) -> None:
    """Cancelling the starter mid-health stops C, settles the start and frees the lock."""
    gate = ColdStartGate(tmp_path, max_loaded_models=2, gated=("model-c",))
    manager = gate.manager
    make_model(gate.config, "model-c")
    with gate.patched():
        try:
            leader = gate.request("model-c")
            await gate.until(lambda: "model-c" in manager._starting, "model-c to spawn")
            follower = gate.request("model-c")
            await asyncio.sleep(0)
            leader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(leader, 1)
            gate.spawned[0][1].send_signal.assert_called_once()
            # The follower is not stranded: it starts model-c itself.
            await gate.until(lambda: len(gate.spawned) == 2, "the follower's start")
            gate.gates["model-c"].set()
            slot = await asyncio.wait_for(follower, 1)
            assert slot is manager._instances["model-c"]
            assert manager._instances["model-c"].process is gate.spawned[1][1]
            assert manager._starting == {}
            assert set(manager._idle_tasks) == {"model-c"}
            assert not manager._lock.locked()
        finally:
            await gate.close()


async def test_cancel_while_relocking_never_releases_another_tasks_lock(tmp_path: Path) -> None:
    """A starter cancelled while queued to re-take the lock waits for it, then cleans up."""
    gate = ColdStartGate(tmp_path, max_loaded_models=2, gated=("model-c",))
    manager = gate.manager
    make_model(gate.config, "model-c")
    with gate.patched():
        try:
            leader = gate.request("model-c")
            await gate.until(lambda: "model-c" in manager._starting, "model-c to spawn")
            await manager._lock.acquire()  # another task holds the lock
            gate.gates["model-c"].set()  # C is healthy; the starter queues for the lock
            for _ in range(20):
                await asyncio.sleep(0)
            leader.cancel()
            for _ in range(20):
                await asyncio.sleep(0)
            # The holder's lock is untouched and the starter is still waiting for it.
            assert manager._lock.locked()
            assert not leader.done()
            assert "model-c" in manager._starting

            manager._lock.release()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(leader, 1)
            assert "model-c" not in manager._instances
            gate.spawned[0][1].send_signal.assert_called_once()
            assert manager._starting == {}
            assert manager._idle_tasks == {}
            assert not manager._lock.locked()
        finally:
            if manager._lock.locked():
                manager._lock.release()
            await gate.close()


async def test_cancelled_follower_does_not_disturb_the_start(tmp_path: Path) -> None:
    """A request waiting on a peer's start can be cancelled without affecting it."""
    gate = ColdStartGate(tmp_path, max_loaded_models=2, gated=("model-c",))
    manager = gate.manager
    make_model(gate.config, "model-c")
    with gate.patched():
        try:
            leader = gate.request("model-c")
            await gate.until(lambda: "model-c" in manager._starting, "model-c to spawn")
            follower = gate.request("model-c")
            other = gate.request("model-c")
            await asyncio.sleep(0)
            follower.cancel()
            await asyncio.gather(follower, return_exceptions=True)

            gate.gates["model-c"].set()
            slot, other_slot = await asyncio.wait_for(asyncio.gather(leader, other), 1)
            inst_c = manager._instances["model-c"]
            assert slot is inst_c and other_slot is inst_c
            assert inst_c.active_requests == 2
            assert len(gate.spawned) == 1
        finally:
            await gate.close()


async def test_drain_cancelled_while_relocking_keeps_lock_ownership(tmp_path: Path) -> None:
    """Eviction's drain wait cancelled while queued for the lock never frees a held lock."""
    config = Config(models_dir=tmp_path / "models", listen_port=8080, max_loaded_models=1)
    config.models_dir.mkdir()
    config.llama_server_bin = sys.executable  # Executable preflight before the stubbed start.
    manager = ServerManager(config)
    busy = make_fake_instance("model-a", make_model(config, "model-a"), (0.0, 0.0), 1)
    manager._instances["model-a"] = busy
    make_model(config, "model-b")
    request = asyncio.create_task(manager.ensure_running("model-b"))
    try:
        await asyncio.sleep(0.1)  # the request is now polling model-a's drain
        assert not manager._lock.locked()  # the drain released the lock
        await manager._lock.acquire()  # another task takes it
        busy.active_requests = 0
        await asyncio.sleep(0.6)  # the drain poll ends and queues for the lock
        request.cancel()
        for _ in range(20):
            await asyncio.sleep(0)
        assert manager._lock.locked()
        assert not request.done()
        manager._lock.release()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(request, 1)
        assert not manager._lock.locked()
        assert manager._instances["model-a"] is busy
    finally:
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        if manager._lock.locked():
            manager._lock.release()


# ── Hardware auto-tuning, multi-model residency, speculative decoding ────────


def test_server_manager_auto_tunes_llama_args_on_mac_studio(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model = models_dir / "qwen.gguf"
    model.write_bytes(b"x" * 1024)

    # Auto-tuning is opt-in: the default config adds no hardware flags.
    default_mgr = ServerManager(
        isolated_config(tmp_path, models_dir=models_dir, prompt_cache=False),
        hardware=mac_studio_128gb(),
    )
    default_args = default_mgr._build_args(model, ModelConfig(), 8081)
    for flag in ("--flash-attn", "--cache-reuse", "--cache-ram", "--batch-size", "--no-warmup"):
        assert flag not in default_args

    config = isolated_config(tmp_path, models_dir=models_dir, prompt_cache=False, auto_tune=True)
    manager = ServerManager(config, hardware=mac_studio_128gb())
    args = manager._build_args(model, ModelConfig(), 8081)

    assert args[args.index("--flash-attn") + 1] == "on"
    assert args[args.index("--cache-reuse") + 1] == "256"
    assert args[args.index("--cache-ram") + 1] == "32768"
    assert args[args.index("--batch-size") + 1] == "2048"
    assert args[args.index("--ubatch-size") + 1] == "512"
    assert args[args.index("--threads") + 1] == "12"
    assert "--no-warmup" in args

    # Per-model sidecar overrides win cleanly over hardware defaults
    override = ModelConfig(flash_attn="off", threads=8, cache_reuse=512)
    overridden_args = manager._build_args(model, override, 8081)
    assert overridden_args[overridden_args.index("--flash-attn") + 1] == "off"
    assert overridden_args[overridden_args.index("--threads") + 1] == "8"
    assert overridden_args[overridden_args.index("--cache-reuse") + 1] == "512"


def test_server_manager_lifts_single_model_cap_on_mac_studio_unless_explicit(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    hw = mac_studio_128gb()

    # Default (auto_tune off) keeps the single-model cap even on a Mac Studio
    default_mgr = ServerManager(isolated_config(tmp_path, models_dir=models_dir), hardware=hw)
    assert default_mgr._effective_eviction_limits() == (1, 0, "0")

    # auto_tune with unset limits → multi-model residency bounded by 86 GiB Metal budget
    auto_mgr = ServerManager(
        isolated_config(tmp_path, models_dir=models_dir, auto_tune=True), hardware=hw
    )
    assert auto_mgr._effective_eviction_limits() == (0, 86 * GIB, "86GiB")

    # Explicit max_loaded_models in config wins over auto_tune
    explicit_mgr = ServerManager(
        isolated_config(tmp_path, models_dir=models_dir, max_loaded_models=2, auto_tune=True),
        hardware=hw,
    )
    assert explicit_mgr._effective_eviction_limits() == (2, 0, "0")

    # auto_tune=False restores single-model default
    untuned_mgr = ServerManager(
        isolated_config(tmp_path, models_dir=models_dir, auto_tune=False), hardware=hw
    )
    assert untuned_mgr._effective_eviction_limits() == (1, 0, "0")


def test_idle_timeout_zero_keeps_model_loaded(tmp_path: Path) -> None:
    config = isolated_config(tmp_path, models_dir=tmp_path / "models", idle_timeout_seconds=0)
    manager = ServerManager(config)
    model = tmp_path / "models" / "m.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")

    proc = MagicMock(returncode=None, stderr=None)
    from drove.server_manager import _ModelInstance

    inst = _ModelInstance("m", proc, 9001, model, manager._get_config_mtimes(model))
    inst.last_request_time -= 999_999
    assert manager._idle_stop_reason(inst) is None

    # Config edits still trigger a reload when idle
    model.with_suffix(".toml").write_text("ctx_size = 8192\n")
    assert manager._idle_stop_reason(inst) == "config"


# ── Speculative decoding (draft models + n-gram lookup) ──────────────────────


def test_speculative_decoding_resolves_store_draft_and_counts_memory(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    target = models_dir / "big.gguf"
    target.write_bytes(b"t" * 1000)
    draft_dir = models_dir / "org" / "draft"
    draft_dir.mkdir(parents=True)
    draft = draft_dir / "small.gguf"
    draft.write_bytes(b"d" * 250)

    cfg = set_model_config_key(target, "model_draft", "org/draft")
    cfg = set_model_config_key(target, "draft_max", "16")
    cfg = set_model_config_key(target, "draft_min", "2")
    cfg = set_model_config_key(target, "draft_p_min", "0.75")

    assert _estimate_model_memory(target, cfg, models_dir) == 1250

    manager = ServerManager(
        isolated_config(tmp_path, models_dir=models_dir, auto_tune=False, prompt_cache=False),
        hardware=HardwareProfile("FreeBSD", "x86_64", 32 * GIB),
    )
    args = manager._build_args(target, cfg, 8090)
    assert args[args.index("--model-draft") + 1] == str(draft)
    # Offloads draft layers to GPU automatically when target uses GPU offload
    assert args[args.index("--gpu-layers-draft") + 1] == "-1"
    assert args[args.index("--spec-draft-n-max") + 1] == "16"
    assert args[args.index("--spec-draft-n-min") + 1] == "2"
    assert args[args.index("--spec-draft-p-min") + 1] == "0.75"


def test_speculative_decoding_ngram_lookup_flags(tmp_path: Path) -> None:
    model = tmp_path / "coder.gguf"
    model.write_bytes(b"x")
    cfg = set_model_config_key(model, "spec_type", "ngram-simple")
    cfg = set_model_config_key(model, "spec_ngram_size_n", "12")
    cfg = set_model_config_key(model, "spec_ngram_size_m", "48")
    args = cfg.to_llama_args()
    assert args[args.index("--spec-type") + 1] == "ngram-simple"
    assert args[args.index("--spec-ngram-simple-size-n") + 1] == "12"
    assert args[args.index("--spec-ngram-simple-size-m") + 1] == "48"

    with pytest.raises(ValueError):
        set_model_config_key(model, "spec_type", "invalid-spec")


def test_speculative_ngram_mod_flags() -> None:
    config = ModelConfig(spec_type="ngram-mod", draft_min=16, draft_max=32, spec_ngram_size_n=12)
    args = config.to_llama_args()
    assert args[args.index("--spec-ngram-mod-n-min") + 1] == "16"
    assert args[args.index("--spec-ngram-mod-n-max") + 1] == "32"
    assert args[args.index("--spec-ngram-mod-n-match") + 1] == "12"


def test_speculative_draft_context_override_is_rejected() -> None:
    with pytest.raises(ValueError, match="ctx_size_draft"):
        ModelConfig(ctx_size_draft=4096).to_llama_args()


def test_linux_auto_tune_pins_selected_physical_cpus(tmp_path: Path) -> None:
    hardware = HardwareProfile("Linux", "x86_64", 32 * GIB, perf_cores=2, preferred_cpus=(2, 5))
    manager = ServerManager(isolated_config(tmp_path, auto_tune=True), hardware=hardware)
    args = manager._build_args(tmp_path / "model.gguf", ModelConfig(), 8081)
    assert args[args.index("--cpu-mask") + 1] == "0x24"
    assert args[args.index("--cpu-strict") + 1] == "1"
    assert args[args.index("--threads") + 1] == "2"


def test_speculative_draft_rejects_outside_models_dir(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    outside = tmp_path / "secret.gguf"
    outside.write_bytes(b"s")
    target = models_dir / "big.gguf"
    target.write_bytes(b"t")
    target.with_suffix(".toml").write_text(f'model_draft = "{outside}"\n')

    manager = ServerManager(isolated_config(tmp_path, models_dir=models_dir, auto_tune=False))
    with pytest.raises(ValueError, match="Draft model"):
        manager._prepare_start("big")


def test_server_manager_passes_coreml_to_asr_on_apple_silicon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drove.server_manager._onnx_asr_available", lambda: True)
    models_dir = tmp_path / "models" / "parakeet-tdt-0.6b-v3"
    models_dir.mkdir(parents=True)
    primary = models_dir / "encoder.onnx"
    primary.write_bytes(b"onnx")

    manager = ServerManager(
        isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=True),
        hardware=mac_studio_128gb(),
    )
    cmd = manager._build_asr_command("parakeet-tdt-0.6b-v3", primary, ModelConfig(), 9100)
    assert cmd[cmd.index("--device") + 1] == "coreml"

    linux_cuda_hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * GIB,
        gpu_backend="cuda",
        gpu_vram_bytes=24 * GIB,
        gpu_count=1,
    )
    cuda_mgr = ServerManager(
        isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=True),
        hardware=linux_cuda_hw,
    )
    cuda_cmd = cuda_mgr._build_asr_command("parakeet-tdt-0.6b-v3", primary, ModelConfig(), 9101)
    assert cuda_cmd[cuda_cmd.index("--device") + 1] == "cuda"


async def test_server_manager_resolves_relative_ple_and_auto_tunes_moe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities

    model_dir = tmp_path / "models" / "qwen4"
    model_dir.mkdir(parents=True)
    primary = model_dir / "qwen4.gguf"
    primary.write_bytes(b"")
    engram = model_dir / "engram-Q8_0.gguf"
    engram.write_bytes(b"")

    profile = GGUFModelProfile(
        metadata=ModelMetadata(architecture="qwen4moe", expert_count=256, has_ple=True),
        total_bytes=35 * GIB,
        ple_bytes=20 * GIB,
        has_ple=True,
    )
    caps = LlamaServerCapabilities(
        cpu_moe=True,
        n_cpu_moe=True,
        moe_cache_mib=True,
        moe_cache_cpu_share=True,
        lazy_mode=True,
        override_tensor=True,
        fit=True,
        probed=True,
    )
    inspected: list[list[Path]] = []

    def fake_inspect(
        _path: Path, *, ple_paths: list[Path], mmproj_path: Path | None = None, **_kw: object
    ) -> GGUFModelProfile:
        inspected.append(list(ple_paths))
        return profile

    monkeypatch.setattr("drove.server_manager.inspect_gguf_model", fake_inspect)
    monkeypatch.setattr("drove.server_manager.detect_llama_capabilities", lambda _bin: caps)

    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=16 * GIB,
        perf_cores=8,
        gpu_backend="cuda",
        gpu_name="NVIDIA GeForce RTX 4070 Laptop GPU",
        gpu_vram_bytes=8 * GIB,
        gpu_count=1,
    )
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=True),
        hardware=hw,
    )

    ple_cfg = ModelConfig(ple=["engram-Q8_0.gguf"])
    tuning = await manager._model_tuning(primary, ple_cfg)
    assert inspected == [[engram]]  # relative --ple resolved before inspection
    assert await manager._model_tuning(primary, ple_cfg) is tuning
    assert len(inspected) == 1  # cached per file revision

    # Without a precomputed recommendation, _build_args adds no per-model tuning.
    assert "--cpu-moe" not in manager._build_args(primary, ple_cfg, 8081)

    args = manager._build_args(primary, ple_cfg, 8081, tuning=tuning)
    assert "--cpu-moe" in args
    assert args[args.index("--moe-cache-mib") + 1] == "3072"
    assert args[args.index("--lazy-mode") + 1] == "on"
    assert args[args.index("--override-tensor") + 1] == "per_layer_token_embd=CPU"
    assert args[args.index("--ple") + 1] == str(engram)

    # Explicit n_cpu_moe suppresses conflicting auto-injected --cpu-moe
    args_partial = manager._build_args(primary, ModelConfig(n_cpu_moe=16), 8081, tuning=tuning)
    assert "--cpu-moe" not in args_partial
    assert args_partial[args_partial.index("--n-cpu-moe") + 1] == "16"

    # Explicit cpu_moe=False suppresses auto-injected --moe-cache-mib
    args_no_cpu_moe = manager._build_args(primary, ModelConfig(cpu_moe=False), 8081, tuning=tuning)
    assert "--cpu-moe" not in args_no_cpu_moe
    assert "--moe-cache-mib" not in args_no_cpu_moe


async def test_model_tuning_runs_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities

    primary = tmp_path / "models" / "m.gguf"
    primary.parent.mkdir(parents=True)
    primary.write_bytes(b"")
    loop_thread = threading.get_ident()
    threads: list[int] = []

    def fake_inspect(
        _path: Path, *, ple_paths: list[Path], mmproj_path: Path | None = None, **_kw: object
    ) -> GGUFModelProfile:
        threads.append(threading.get_ident())
        return GGUFModelProfile(metadata=ModelMetadata(), total_bytes=GIB)

    def fake_caps(_bin: str) -> LlamaServerCapabilities:
        threads.append(threading.get_ident())
        return LlamaServerCapabilities()

    monkeypatch.setattr("drove.server_manager.inspect_gguf_model", fake_inspect)
    monkeypatch.setattr("drove.server_manager.detect_llama_capabilities", fake_caps)
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=True),
        hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB),
    )
    assert await manager._model_tuning(primary, ModelConfig()) is not None
    assert len(threads) == 2
    assert loop_thread not in threads


async def test_model_tuning_is_skipped_without_auto_tune(tmp_path: Path) -> None:
    primary = tmp_path / "models" / "m.gguf"
    primary.parent.mkdir(parents=True)
    primary.write_bytes(b"")
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=False)
    )
    assert await manager._model_tuning(primary, ModelConfig()) is None


def test_fit_warns_when_n_gpu_layers_is_explicit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from drove.hardware import ModelTuningRecommendation

    primary = tmp_path / "models" / "dense.gguf"
    primary.parent.mkdir(parents=True)
    primary.write_bytes(b"")
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=True),
        hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB),
    )
    fit = ModelTuningRecommendation(
        settings={"fit": "on"}, reasons={}, clear_keys=("n_gpu_layers",)
    )
    with caplog.at_level("WARNING", logger="drove.server_manager"):
        args = manager._build_args(primary, ModelConfig(n_gpu_layers=99), 8081, tuning=fit)
    assert args[args.index("--fit") + 1] == "on"
    assert "n_gpu_layers = 99 is set explicitly" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING", logger="drove.server_manager"):
        default_args = manager._build_args(primary, ModelConfig(), 8081, tuning=fit)
    # The built-in [llama_server] n_gpu_layers = -1 default must not defeat --fit.
    assert "explicitly" not in caplog.text
    assert "--n-gpu-layers" not in default_args
    assert default_args[default_args.index("--fit") + 1] == "on"

    # A value the user set in config.toml [llama_server] is kept, with the warning.
    caplog.clear()
    configured = ServerManager(
        isolated_config(
            tmp_path,
            models_dir=tmp_path / "models",
            auto_tune=True,
            llama_server={"n_gpu_layers": 20},
        ),
        hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB),
    )
    with caplog.at_level("WARNING", logger="drove.server_manager"):
        kept = configured._build_args(primary, ModelConfig(), 8081, tuning=fit)
    assert kept[kept.index("--n-gpu-layers") + 1] == "20"
    assert "n_gpu_layers = 20 is set explicitly" in caplog.text

    # An initialized config.toml (which writes n_gpu_layers = -1) must not defeat --fit.
    from drove.config import load_config, set_config_value, write_default_config

    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(tmp_path / "models"), cfg_path)
    set_config_value("auto_tune", True, cfg_path)
    initialized = ServerManager(
        load_config(cfg_path),
        hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB),
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger="drove.server_manager"):
        init_args = initialized._build_args(primary, ModelConfig(), 8081, tuning=fit)
    assert "explicitly" not in caplog.text
    assert "--n-gpu-layers" not in init_args
    assert init_args[init_args.index("--fit") + 1] == "on"

    # Explicit fit = "off" in the sidecar keeps the default n_gpu_layers = -1.
    caplog.clear()
    with caplog.at_level("WARNING", logger="drove.server_manager"):
        fit_off_args = initialized._build_args(primary, ModelConfig(fit="off"), 8081, tuning=fit)
    assert "explicitly" not in caplog.text
    assert fit_off_args[fit_off_args.index("--fit") + 1] == "off"
    assert fit_off_args[fit_off_args.index("--n-gpu-layers") + 1] == "-1"


def test_flash_attn_off_drops_recommended_quantized_v_cache(tmp_path: Path) -> None:
    from drove.hardware import ModelTuningRecommendation

    primary = tmp_path / "models" / "dense.gguf"
    primary.parent.mkdir(parents=True)
    primary.write_bytes(b"")
    manager = ServerManager(
        isolated_config(
            tmp_path,
            models_dir=tmp_path / "models",
            auto_tune=True,
            llama_server={"flash_attn": "off"},
        ),
        hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB),
    )
    rec = ModelTuningRecommendation(
        settings={"cache_type_k": "q8_0", "cache_type_v": "q8_0"}, reasons={}
    )
    args = manager._build_args(primary, ModelConfig(), 8081, tuning=rec)
    assert args[args.index("--flash-attn") + 1] == "off"
    assert args[args.index("--cache-type-k") + 1] == "q8_0"
    assert "--cache-type-v" not in args  # llama-server rejects a quantized V cache without FA

    # A V cache type the user chose explicitly is theirs to keep.
    explicit = manager._build_args(primary, ModelConfig(cache_type_v="q4_0"), 8081, tuning=rec)
    assert explicit[explicit.index("--cache-type-v") + 1] == "q4_0"

    # With Flash Attention on (the auto_tune default) both caches are quantized.
    default_fa = ServerManager(
        isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=True),
        hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB),
    )
    on_args = default_fa._build_args(primary, ModelConfig(), 8081, tuning=rec)
    assert on_args[on_args.index("--cache-type-v") + 1] == "q8_0"


def test_tuning_honors_raw_flags_from_effective_config(tmp_path: Path) -> None:
    from drove.hardware import ModelTuningRecommendation

    cfg = isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=True)
    cfg.models_dir.mkdir()
    original_args = ["-fit", "off", "--flash-attn", "on", "-fa", "off"]
    (cfg.models_dir / "_global.toml").write_text(
        'fit = "on"\nextra_args = ["-fit", "off", "--flash-attn", "on", "-fa", "off"]\n'
    )
    primary = cfg.models_dir / "dense.gguf"
    primary.touch()
    manager = ServerManager(
        cfg, hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB)
    )
    rec = ModelTuningRecommendation(
        settings={"fit": "on", "cache_type_v": "q8_0"}, reasons={}, clear_keys=("n_gpu_layers",)
    )

    args = manager._build_args(primary, ModelConfig(), 8081, tuning=rec)
    assert "--cache-type-v" not in args
    assert args[args.index("--n-gpu-layers") + 1] == "-1"
    assert args[-len(original_args) :] == original_args

    # A sidecar's extra_args replaces the global list in the actual command.
    replaced = manager._build_args(primary, ModelConfig(extra_args=[]), 8081, tuning=rec)
    assert replaced[replaced.index("--cache-type-v") + 1] == "q8_0"
    assert "--n-gpu-layers" not in replaced


def test_sidecar_fit_on_drops_default_n_gpu_layers_without_auto_tune(tmp_path: Path) -> None:
    primary = tmp_path / "models" / "dense.gguf"
    primary.parent.mkdir(parents=True)
    primary.write_bytes(b"")
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=tmp_path / "models", auto_tune=False)
    )
    args = manager._build_args(primary, ModelConfig(fit="on"), 8081)
    assert args[args.index("--fit") + 1] == "on"
    assert "--n-gpu-layers" not in args  # the built-in -1 default would defeat --fit

    # Without fit the built-in default still applies.
    plain = manager._build_args(primary, ModelConfig(), 8081)
    assert plain[plain.index("--n-gpu-layers") + 1] == "-1"

    # A value the user set in config.toml is kept.
    configured = ServerManager(
        isolated_config(
            tmp_path,
            models_dir=tmp_path / "models",
            auto_tune=False,
            llama_server={"n_gpu_layers": 20},
        )
    )
    kept = configured._build_args(primary, ModelConfig(fit="on"), 8081)
    assert kept[kept.index("--n-gpu-layers") + 1] == "20"


async def test_model_tuning_retries_after_failed_probe_and_tracks_ple_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    primary = model_dir / "m.gguf"
    primary.write_bytes(b"")
    engram = model_dir / "engram.gguf"

    probes: list[LlamaServerCapabilities] = [
        LlamaServerCapabilities(),  # --help timed out
        LlamaServerCapabilities(fit=True, probed=True),
    ]
    probe_calls: list[int] = []
    inspect_calls: list[int] = []

    def fake_caps(_bin: str) -> LlamaServerCapabilities:
        probe_calls.append(1)
        return probes[min(len(probe_calls), len(probes)) - 1]

    def fake_inspect(
        _path: Path, *, ple_paths: list[Path], mmproj_path: Path | None = None, **_kw: object
    ) -> GGUFModelProfile:
        inspect_calls.append(1)
        return GGUFModelProfile(metadata=ModelMetadata(), total_bytes=GIB)

    monkeypatch.setattr("drove.server_manager.inspect_gguf_model", fake_inspect)
    monkeypatch.setattr("drove.server_manager.detect_llama_capabilities", fake_caps)
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=model_dir, auto_tune=True),
        hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB),
    )
    cfg = ModelConfig(ple=["engram.gguf"])

    await manager._model_tuning(primary, cfg)
    assert manager._tuning_cache == {}  # a failed probe is not remembered
    # ...but the next caller (the locked start after the warm-up) reuses it once
    # instead of paying for another --help timeout.
    await manager._model_tuning(primary, cfg)
    assert len(probe_calls) == 1
    await manager._model_tuning(primary, cfg)  # a later start probes again
    await manager._model_tuning(primary, cfg)
    assert len(probe_calls) == 2  # succeeded, then cached
    assert len(inspect_calls) == 2

    # The PLE file appearing changes the profile, so the cached entry no longer applies.
    engram.write_bytes(b"")
    await manager._model_tuning(primary, cfg)
    assert len(inspect_calls) == 3


async def test_model_tuning_updates_when_secondary_gguf_shard_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.hardware import LlamaServerCapabilities
    from tests.test_gguf import write_gguf

    primary = write_gguf(tmp_path / "dense-00001-of-00002.gguf", [])
    secondary = write_gguf(tmp_path / "dense-00002-of-00002.gguf", [])
    monkeypatch.setattr(
        "drove.server_manager.detect_llama_capabilities",
        lambda _bin: LlamaServerCapabilities(fit=True, probed=True),
    )
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=tmp_path, auto_tune=True),
        hardware=HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            total_memory_bytes=16 * GIB,
            gpu_backend="cuda",
            gpu_vram_bytes=8 * GIB,
            gpu_count=1,
        ),
    )

    before = await manager._model_tuning(primary, ModelConfig())
    assert before is not None
    assert "fit" not in before.settings
    assert await manager._model_tuning(primary, ModelConfig()) is before

    # Replace shard 2 while preserving its timestamp. The sparse file uses no extra disk space.
    replacement = write_gguf(tmp_path / "replacement.gguf", [])
    with replacement.open("r+b") as f:
        f.truncate(10 * GIB)
    old_stat = secondary.stat()
    os.utime(replacement, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    replacement.replace(secondary)

    after = await manager._model_tuning(primary, ModelConfig())
    assert after is not None
    assert after.settings["fit"] == "on"


async def test_model_tuning_handoff_expires_instead_of_serving_a_later_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A warm-up whose locked start never ran must not hand a stale probe to a later start."""
    from drove import server_manager as sm
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    primary = model_dir / "m.gguf"
    primary.write_bytes(b"")
    probe_calls: list[int] = []

    def fake_caps(_bin: str) -> LlamaServerCapabilities:
        probe_calls.append(1)
        return LlamaServerCapabilities()  # --help failed: uncacheable

    monkeypatch.setattr(
        "drove.server_manager.inspect_gguf_model",
        lambda _path, *, ple_paths, mmproj_path=None, **_kw: GGUFModelProfile(
            metadata=ModelMetadata(), total_bytes=GIB
        ),
    )
    monkeypatch.setattr("drove.server_manager.detect_llama_capabilities", fake_caps)
    now = [1000.0]
    monkeypatch.setattr(sm.time, "monotonic", lambda: now[0])
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=model_dir, auto_tune=True),
        hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB),
    )

    await manager._model_tuning(primary, ModelConfig())  # warm-up; locked start never runs
    assert len(manager._tuning_handoff) == 1
    now[0] += sm._TUNING_HANDOFF_TTL_SECONDS + 1
    await manager._model_tuning(primary, ModelConfig())  # a much later start
    assert len(probe_calls) == 2  # probed again rather than reusing the stale result


async def test_ensure_running_computes_tuning_before_taking_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "m.gguf").write_bytes(b"GGUF")
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=model_dir, auto_tune=True),
        hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB),
    )
    lock_held: list[bool] = []

    async def fake_tuning(_path: Path, _cfg: ModelConfig) -> None:
        lock_held.append(manager._lock.locked())

    async def fake_locked(_name: str, *, claim: bool) -> None:
        return None

    monkeypatch.setattr(manager, "_model_tuning", fake_tuning)
    monkeypatch.setattr(manager, "_ensure_running_locked", fake_locked)
    await manager.ensure_running("m")
    assert lock_held == [False]

    # A model that cannot be resolved is left for the locked path to report.
    await manager.ensure_running("missing")
    assert lock_held == [False]


async def test_concurrent_cold_starts_share_one_tuning_computation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    primary = model_dir / "m.gguf"
    primary.write_bytes(b"")
    inspect_calls: list[int] = []

    def slow_inspect(
        _path: Path, *, ple_paths: list[Path], mmproj_path: Path | None = None, **_kw: object
    ) -> GGUFModelProfile:
        inspect_calls.append(1)
        time.sleep(0.05)
        return GGUFModelProfile(metadata=ModelMetadata(), total_bytes=GIB)

    monkeypatch.setattr("drove.server_manager.inspect_gguf_model", slow_inspect)
    monkeypatch.setattr(
        "drove.server_manager.detect_llama_capabilities",
        lambda _bin: LlamaServerCapabilities(probed=True),
    )
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=model_dir, auto_tune=True),
        hardware=HardwareProfile(os_name="Linux", arch="x86_64", total_memory_bytes=16 * GIB),
    )
    results = await asyncio.gather(
        *(manager._model_tuning(primary, ModelConfig()) for _ in range(4))
    )
    assert len(inspect_calls) == 1
    assert all(r is results[0] for r in results)
    assert manager._tuning_inflight == {}


def test_estimate_model_memory_includes_active_mmproj_unless_disabled(tmp_path: Path) -> None:
    model = tmp_path / "vision.gguf"
    model.write_bytes(b"\x00" * 1000)
    mmproj = tmp_path / "mmproj-BF16.gguf"
    mmproj.write_bytes(b"\x00" * 400)

    assert _estimate_model_memory(model, ModelConfig(mmproj="mmproj-BF16.gguf")) == 1400
    assert (
        _estimate_model_memory(
            model, ModelConfig(mmproj="mmproj-BF16.gguf", extra_args=["--no-mmproj"])
        )
        == 1000
    )
    assert (
        _estimate_model_memory(
            model,
            ModelConfig(extra_args=["--no-mmproj", f"--mmproj={mmproj}"]),
        )
        == 1400
    )

    # An external mmproj is ignored rather than statted or zeroing out primary shard bytes.
    sub = tmp_path / "models"
    sub.mkdir()
    sub_model = sub / "vision.gguf"
    sub_model.write_bytes(b"\x00" * 1000)
    assert _estimate_model_memory(sub_model, ModelConfig(mmproj=str(mmproj)), sub) == 1000


def test_server_manager_suppresses_conflicting_n_cpu_moe_moe_cache_fit_and_draft_mtp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.hardware import ModelTuningRecommendation

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    primary = models_dir / "qwen4.gguf"
    primary.write_bytes(b"")
    draft = models_dir / "draft.gguf"
    draft.write_bytes(b"")

    manager = ServerManager(
        isolated_config(tmp_path, models_dir=models_dir, auto_tune=True),
        hardware=mac_studio_128gb(),
    )
    tuning = ModelTuningRecommendation(
        settings={"n_cpu_moe": 8, "spec_type": "draft-mtp"},
        reasons={},
    )

    # Default with no user conflicts emits both --n-cpu-moe and --spec-type draft-mtp.
    args = manager._build_args(primary, ModelConfig(), 8081, tuning=tuning)
    assert args[args.index("--n-cpu-moe") + 1] == "8"
    assert args[args.index("--spec-type") + 1] == "draft-mtp"

    # Explicit cpu_moe suppresses auto-tuned n_cpu_moe.
    with_cpu_moe = manager._build_args(primary, ModelConfig(cpu_moe=True), 8081, tuning=tuning)
    assert "--cpu-moe" in with_cpu_moe
    assert "--n-cpu-moe" not in with_cpu_moe

    # Explicit n_cpu_moe suppresses BOTH auto-tuned cpu_moe AND full-VRAM moe_cache_mib.
    cache_tuning = ModelTuningRecommendation(
        settings={"cpu_moe": True, "moe_cache_mib": 6656, "moe_cache_cpu_share": 0.5},
        reasons={},
    )
    with_partial = manager._build_args(
        primary, ModelConfig(n_cpu_moe=24), 8081, tuning=cache_tuning
    )
    assert with_partial[with_partial.index("--n-cpu-moe") + 1] == "24"
    assert "--cpu-moe" not in with_partial
    assert "--moe-cache-mib" not in with_partial
    assert "--moe-cache-cpu-share" not in with_partial

    # Explicit tensor override (cpu_moe=True) suppresses auto-tuned --fit so n_gpu_layers=-1 stays.
    fit_tuning = ModelTuningRecommendation(
        settings={"fit": "on"}, reasons={}, clear_keys=("n_gpu_layers",)
    )
    with_override = manager._build_args(primary, ModelConfig(cpu_moe=True), 8081, tuning=fit_tuning)
    assert "--fit" not in with_override
    assert with_override[with_override.index("--n-gpu-layers") + 1] == "-1"

    # Inline --flag=value syntax in extra_args (--flash-attn=off, --model-draft=...) works too.
    fa_tuning = ModelTuningRecommendation(
        settings={"cache_type_k": "q8_0", "cache_type_v": "q8_0", "spec_type": "draft-mtp"},
        reasons={},
    )
    with_inline = manager._build_args(
        primary,
        ModelConfig(extra_args=["--flash-attn=off", f"--model-draft={draft}"]),
        8081,
        tuning=fa_tuning,
    )
    assert "--cache-type-v" not in with_inline
    assert "--spec-type" not in with_inline

    # ~-prefixed mmproj expands against HOME when HOME/path stays inside models_dir,
    # and companion paths (mmproj, ple, outward symlinks) outside models_dir are rejected.
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(b"s")
    outward_link = models_dir / "link-outside.gguf"
    outward_link.symlink_to(outside)
    for bad_cfg in (
        ModelConfig(mmproj=str(outside)),
        ModelConfig(mmproj="link-outside.gguf"),
        ModelConfig(ple=["../outside.gguf"]),
    ):
        with pytest.raises(ValueError, match="resolves outside"):
            manager._build_args(primary, bad_cfg, 8081)
    # A raw extra_args --mmproj is the verbatim escape hatch: it never blocks startup,
    # and one outside models_dir is not inspected or counted.
    primary.with_suffix(".toml").write_text(f"extra_args = ['--mmproj={outside}']\n")
    manager._prepare_start("qwen4")
    assert (
        resolve_active_mmproj_path(primary, None, [f"--mmproj={outside}"], models_dir=models_dir)
        is None
    )
    primary.with_suffix(".toml").unlink(missing_ok=True)

    monkeypatch.setenv("HOME", str(models_dir))
    tilde_args = manager._build_args(primary, ModelConfig(mmproj="~/proj.gguf"), 8081)
    assert tilde_args[tilde_args.index("--mmproj") + 1] == str(models_dir / "proj.gguf")


async def test_model_tuning_invalidates_cache_when_mmproj_changes_or_disables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.gguf import GGUFModelProfile, ModelMetadata
    from drove.hardware import LlamaServerCapabilities

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    primary = models_dir / "vision.gguf"
    primary.write_bytes(b"")
    mmproj = models_dir / "mmproj.gguf"
    mmproj.write_bytes(b"\x00" * 100)
    seen_mmproj: list[Path | None] = []

    def fake_inspect(
        _path: Path, *, ple_paths: list[Path], mmproj_path: Path | None = None, **_kw: object
    ) -> GGUFModelProfile:
        seen_mmproj.append(mmproj_path)
        extra = mmproj_path.stat().st_size if mmproj_path and mmproj_path.exists() else 0
        return GGUFModelProfile(metadata=ModelMetadata(), total_bytes=8 * GIB + extra)

    monkeypatch.setattr("drove.server_manager.inspect_gguf_model", fake_inspect)
    monkeypatch.setattr(
        "drove.server_manager.detect_llama_capabilities",
        lambda _bin: LlamaServerCapabilities(fit=True, probed=True),
    )
    manager = ServerManager(
        isolated_config(tmp_path, models_dir=models_dir, auto_tune=True),
        hardware=HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            total_memory_bytes=32 * GIB,
            gpu_backend="cuda",
            gpu_vram_bytes=9 * GIB,
            gpu_count=1,
        ),
    )
    cfg = ModelConfig(mmproj="mmproj.gguf")
    first = await manager._model_tuning(primary, cfg)
    assert await manager._model_tuning(primary, cfg) is first
    assert len(seen_mmproj) == 1 and seen_mmproj[0] == mmproj

    # Growing mmproj even with preserved mtime invalidates the cache via st_size/st_ctime_ns.
    orig_stat = mmproj.stat()
    mmproj.write_bytes(b"\x00" * 200)
    os.utime(mmproj, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    await manager._model_tuning(primary, cfg)
    assert len(seen_mmproj) == 2

    # Disabling via --no-mmproj inspects with mmproj_path=None.
    await manager._model_tuning(
        primary, ModelConfig(mmproj="mmproj.gguf", extra_args=["--no-mmproj"])
    )
    assert len(seen_mmproj) == 3 and seen_mmproj[-1] is None


def test_server_manager_auto_tunes_mlx_kv_bits_under_metal_memory_pressure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    model_dir = models_dir / "big-mlx"
    model_dir.mkdir(parents=True)
    marker = model_dir / "model.mlx"
    marker.write_bytes(b"")
    weights = model_dir / "weights.safetensors"
    weights.write_bytes(b"\x00" * 16)

    # Fake a 24 GiB Mac (16 GiB Metal ceiling) and a 14 GiB MLX checkpoint (>75% of 16 GiB).
    mac_24 = HardwareProfile(
        os_name="Darwin",
        arch="arm64",
        total_memory_bytes=24 * GIB,
        gpu_backend="metal",
    )
    monkeypatch.setattr("drove.server_manager._mlx_lm_available", lambda: True)
    monkeypatch.setattr("drove.server_manager._estimate_primary_memory", lambda *_a: 14 * GIB)

    manager = ServerManager(
        isolated_config(tmp_path, models_dir=models_dir, auto_tune=True),
        hardware=mac_24,
    )
    cmd, _ = manager._build_mlx_command("big-mlx", marker, ModelConfig(), 9200)
    assert cmd[cmd.index("--kv-bits") + 1] == "8"

    # Explicit mlx_kv_bits in the model config wins over auto_tune.
    custom_cmd, _ = manager._build_mlx_command("big-mlx", marker, ModelConfig(mlx_kv_bits=4), 9201)
    assert custom_cmd[custom_cmd.index("--kv-bits") + 1] == "4"


@pytest.mark.parametrize("sidecar_spec_type", ["ngram-cache", "none"])
def test_sidecar_spec_type_drops_global_ngram_size(tmp_path: Path, sidecar_spec_type: str) -> None:
    """A sidecar spec_type supersedes the n-gram size _global.toml set for its own type."""
    config = make_config(tmp_path)
    (config.models_dir / "_global.toml").write_text(
        'spec_type = "ngram-mod"\nspec_ngram_size_n = 12\ndraft_max = 16\n'
    )
    model = make_model(config)
    set_model_config_key(model, "spec_type", sidecar_spec_type)
    manager = ServerManager(config)

    model_cfg = manager._effective_model_config(model)
    assert model_cfg.spec_ngram_size_n is None
    args = manager._build_args(model, model_cfg, 8081)
    assert args[args.index("--spec-type") + 1] == sidecar_spec_type
    assert not any(a.startswith("--spec-ngram") for a in args)
    assert args[args.index("--spec-draft-n-max") + 1] == "16"

    # Without a sidecar spec_type the global n-gram settings still apply.
    set_model_config_key(model, "spec_type", "ngram-mod")
    inherited = manager._build_args(model, manager._effective_model_config(model), 8081)
    assert inherited[inherited.index("--spec-ngram-mod-n-match") + 1] == "12"


async def test_invalid_flash_attn_in_sidecar_fails_before_eviction(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.max_loaded_models = 1
    manager = ServerManager(config)
    other = make_model(config, "other")
    manager._instances["other"] = make_fake_instance("other", other, (0.0, 0.0))
    model_path = make_model(config, "bad")
    model_path.with_suffix(".toml").write_text('flash_attn = "none"\n')

    with (
        patch_stop_instance(manager) as stop,
        pytest.raises(ValueError, match="Invalid flash_attn 'none'"),
    ):
        await manager.ensure_running("bad")

    stop.assert_not_awaited()
    assert list(manager._instances) == ["other"]


def test_qwen_template_defaults_respect_explicit_flags(tmp_path):
    config = make_config(tmp_path)
    manager = ServerManager(config)
    model = make_model(config, "Qwen4")
    args = manager._build_args(model, ModelConfig(), 8081)
    assert "--jinja" in args and args[args.index("--reasoning-format") + 1] == "deepseek"
    flags = ["--jinja", "--reasoning-format=none"]
    override = manager._build_args(model, ModelConfig(extra_args=flags), 8081)
    assert override.count("--jinja") == 1 and "--reasoning-format" not in override
    disabled = manager._build_args(model, ModelConfig(extra_args=["--no-jinja"]), 8081)
    assert "--jinja" not in disabled and "--reasoning-format" not in disabled


async def test_unload_specific_and_all_models(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.prompt_cache = True
    manager = ServerManager(config)
    alpha = make_model(config, "alpha")
    beta = make_model(config, "beta")
    manager._instances["alpha"] = make_fake_instance("alpha", alpha, (0.0, 0.0))
    manager._instances["beta"] = make_fake_instance("beta", beta, (0.0, 0.0))

    saved: list[str] = []

    async def fake_save(inst) -> None:
        saved.append(inst.model_name)

    with patch.object(manager, "_save_prompt_cache", side_effect=fake_save):
        missing = await manager.unload("gamma")
        assert missing.unloaded == []
        assert missing.busy == []
        assert missing.not_loaded == ["gamma"]
        assert set(manager._instances) == {"alpha", "beta"}

        one = await manager.unload("alpha")
        assert one.unloaded == ["alpha"]
        assert one.busy == []
        assert one.not_loaded == []
        assert list(manager._instances) == ["beta"]
        assert saved == ["alpha"]

        rest = await manager.unload()
        assert rest.unloaded == ["beta"]
        assert rest.busy == []
        assert rest.not_loaded == []
        assert manager._instances == {}
        assert saved == ["alpha", "beta"]

        empty = await manager.unload()
        assert empty.unloaded == []
        assert empty.busy == []
        assert empty.not_loaded == []

    with pytest.raises(ValueError, match="model name"):
        await manager.unload("../escape")


async def test_unload_skips_busy_and_starting_unless_forced(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.prompt_cache = True
    manager = ServerManager(config)
    idle_path = make_model(config, "idle")
    busy_path = make_model(config, "busy")
    starting_path = make_model(config, "starting")

    idle_inst = make_fake_instance("idle", idle_path, (0.0, 0.0))
    busy_inst = make_fake_instance("busy", busy_path, (0.0, 0.0))
    busy_inst.active_requests = 1
    starting_inst = make_fake_instance("starting", starting_path, (0.0, 0.0))

    manager._instances["idle"] = idle_inst
    manager._instances["busy"] = busy_inst
    manager._instances["starting"] = starting_inst
    manager._starting["starting"] = asyncio.Event()

    saved: list[str] = []

    async def fake_save(inst) -> None:
        saved.append(inst.model_name)

    with patch.object(manager, "_save_prompt_cache", side_effect=fake_save):
        single_busy = await manager.unload("busy")
        assert single_busy.unloaded == []
        assert single_busy.busy == ["busy"]
        assert single_busy.not_loaded == []
        assert "busy" in manager._instances

        partial = await manager.unload()
        assert partial.unloaded == ["idle"]
        assert set(partial.busy) == {"busy", "starting"}
        assert set(manager._instances) == {"busy", "starting"}
        assert saved == ["idle"]

        forced = await manager.unload(force=True)
        assert set(forced.unloaded) == {"busy", "starting"}
        assert forced.busy == []
        assert manager._instances == {}
        # Forced stops of busy/starting models must skip prompt cache saves.
        assert saved == ["idle"]
        assert busy_inst.stopping is True
        assert starting_inst.stopping is True


async def test_unload_ignores_exiting_backend_without_saving_cache(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.prompt_cache = True
    manager = ServerManager(config)
    dying_path = make_model(config, "dying")
    dying_inst = make_fake_instance("dying", dying_path, (0.0, 0.0))
    dying_inst.exiting = True
    manager._instances["dying"] = dying_inst

    save = AsyncMock()
    with patch.object(manager, "_save_prompt_cache", save):
        by_name = await manager.unload("dying")
        assert by_name.unloaded == []
        assert by_name.busy == []
        assert by_name.not_loaded == ["dying"]

        all_res = await manager.unload()
        assert all_res.unloaded == []
        assert all_res.busy == []
        assert all_res.not_loaded == []

    save.assert_not_awaited()
