"""The host memory check before a model starts: what it counts, when it refuses."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

import drove.server_manager as sm
from drove import host_memory
from drove.config import Config
from drove.gguf import GGUFModelProfile, ModelMetadata
from drove.hardware import HardwareProfile
from drove.proxy import create_app
from drove.server_manager import ServerManager
from drove.startup_errors import BackendStartupError
from tests.hardware_helpers import GIB

_LINUX = HardwareProfile(
    os_name="Linux",
    arch="x86_64",
    total_memory_bytes=60 * GIB,
    gpu_backend="cuda",
    gpu_vram_bytes=10 * GIB,
    gpu_count=1,
)


def _profile(total: int, experts: int = 0, ple: int = 0) -> GGUFModelProfile:
    return GGUFModelProfile(
        metadata=ModelMetadata(architecture="x", expert_count=64 if experts else None),
        total_bytes=total * GIB,
        ple_bytes=ple * GIB,
        has_ple=bool(ple),
        expert_bytes=experts * GIB,
        expert_block_bytes=tuple((i, GIB) for i in range(experts)),
    )


# ── What counts ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("settings", "memlock", "held"),
    [
        ({}, True, False),
        ({"load_mode": "auto"}, True, False),
        ({"load_mode": "mmap"}, True, False),
        ({"load_mode": "none"}, False, True),
        ({"load_mode": "dio"}, False, True),
        ({"load_mode": "mlock"}, False, True),
        ({"load_mode": "mmap+mlock"}, True, True),
        ({"load_mode": "mmap+mlock"}, False, False),  # llama-server only warns
        ({"mlock": True}, True, True),
        ({"mlock": True}, False, False),
        ({"mlock": False}, True, False),
    ],
)
def test_only_unmapped_or_locked_weights_count(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any], memlock: bool, held: bool
) -> None:
    monkeypatch.setattr(host_memory, "_unlimited_memlock", lambda: memlock)
    assert host_memory.holds_weights(settings) is held


@pytest.mark.parametrize(
    ("profile", "settings", "vram", "expected"),
    [
        (_profile(36, 32), {"cpu_moe": True}, 10, 32),
        (_profile(36, 32), {"n_cpu_moe": 28}, 10, 28),
        (_profile(36, 32), {"n_cpu_moe": 4}, 10, 26),  # the rest cannot all be in VRAM
        (_profile(36, 32), {"fit": "on"}, 10, 26),
        (_profile(36, 32), {"cpu_moe": True, "override_tensor": ["exps=CUDA0"]}, 10, 26),
        (
            _profile(56, 32, ple=20),
            {"cpu_moe": True, "override_tensor": ["per_layer_token_embd=CPU"]},
            10,
            32,
        ),
        (_profile(56, 32, ple=20), {"cpu_moe": True, "lazy_mode": "off"}, 10, 46),
        (_profile(8), {"n_gpu_layers": -1}, 10, 0),
        (_profile(8), {"n_gpu_layers": 0}, 10, 8),
        (_profile(8), {"device": "none"}, 10, 8),
        (_profile(8), {}, 0, 8),
    ],
)
def test_held_weights_are_a_lower_bound(
    profile: GGUFModelProfile, settings: dict[str, Any], vram: int, expected: int
) -> None:
    assert host_memory.held_weight_bytes(profile, settings, vram * GIB) == expected * GIB


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"cpu_moe": True}, 32),
        ({"n_cpu_moe": 40}, 32),
        ({"cpu_moe": True, "spec_type": "draft-mtp"}, 40),
        ({"n_gpu_layers": 0}, 40),
        ({"n_gpu_layers": 0, "spec_type": "draft-mtp"}, 50),
    ],
)
def test_mtp_layers_count_only_when_they_are_used(settings: dict[str, Any], expected: int) -> None:
    """The last block is an MTP layer, which llama-server skips unless it drafts with it."""
    model = GGUFModelProfile(
        metadata=ModelMetadata(
            architecture="x", expert_count=64, block_count=5, nextn_predict_layers=1
        ),
        total_bytes=50 * GIB,
        expert_bytes=40 * GIB,
        expert_block_bytes=tuple((i, 8 * GIB) for i in range(5)),
    )
    assert host_memory.held_weight_bytes(model, settings, 10 * GIB) == expected * GIB


def test_unscanned_experts_are_not_guessed() -> None:
    moe = GGUFModelProfile(
        metadata=ModelMetadata(architecture="x", expert_count=64), total_bytes=36 * GIB
    )
    assert moe.routed_expert_bytes > 26 * GIB  # the estimate drove uses for tuning
    assert host_memory.held_weight_bytes(moe, {"cpu_moe": True}, 10 * GIB) == 26 * GIB


@pytest.fixture
def proc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proc"
    root.mkdir()
    monkeypatch.setattr(host_memory, "_PROC", root)
    return root


def test_available_memory_counts_free_swap_and_the_zfs_cache(proc: Path) -> None:
    assert host_memory.available_bytes() is None
    (proc / "meminfo").write_text("MemTotal:  100 kB\nSwapFree:  8 kB\n")
    assert host_memory.available_bytes() is None  # a kernel without MemAvailable
    (proc / "meminfo").write_text(
        "MemTotal:  100 kB\nMemAvailable:   30 kB\nSwapFree:  8 kB\nActive(anon):  5 kB\n"
    )
    assert host_memory.available_bytes() == 38 * 1024
    (proc / "spl/kstat/zfs").mkdir(parents=True)
    (proc / "spl/kstat/zfs/arcstats").write_text(
        "9 1 0x01 147 39984\nname type data\nc_min  4  1024\nsize   4  5120\n"
    )
    assert host_memory.available_bytes() == 42 * 1024


def _process(proc: Path, pid: int, name: str, anon: int, shmem: int = 0) -> None:
    (proc / str(pid)).mkdir()
    (proc / str(pid) / "cmdline").write_text("db\0--password=hunter2\0")
    mib = 1024
    (proc / str(pid) / "status").write_text(
        f"Name:\t{name}\nPid:\t{pid}\nRssAnon:\t{anon * mib} kB\nRssShmem:\t{shmem * mib} kB\n"
    )


def test_largest_users_are_grouped_by_name(proc: Path) -> None:
    _process(proc, 10, "db", 1024, shmem=2048)
    _process(proc, 11, "db", 1024, shmem=2048)  # the same shared segment
    _process(proc, 12, "browser", 3072)
    _process(proc, 13, "tiny", 10)
    _process(proc, 14, "a\x1b[31m<b>", 600)
    (proc / "15").mkdir()
    (proc / "15" / "status").write_text("Name:\tkthreadd\nPid:\t15\n")
    assert host_memory.largest_users() == [
        ("db", 2, 4096 * 1024**2),
        ("browser", 1, 3072 * 1024**2),
        ("a??31m?b?", 1, 600 * 1024**2),
    ]
    message = host_memory.shortage(32 * GIB, 30 * GIB).message("m")
    assert "34.0 GiB" in message and "30.0 GiB is available" in message
    assert "db (2 processes) 4.0 GiB, browser 3.0 GiB" in message
    assert "hunter2" not in message and "<model>" not in message


# ── When a start is refused ───────────────────────────────────────────────────


class _Host:
    """A manager with one MoE model of 36 GiB, 32 of it experts kept in host RAM."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.available: int | None = 30
        self.devices: Any = (10 * GIB,)
        models = tmp_path / "models"
        (models / "m").mkdir(parents=True)
        model = models / "m" / "m.gguf"
        model.write_bytes(b"")
        self.sidecar = model.with_suffix(".toml")
        self.sidecar.write_text('load_mode = "dio"\ncpu_moe = true\n')
        self.config = Config(models_dir=models, prompt_cache=False)
        self.manager = ServerManager(self.config, hardware=_LINUX)
        process = MagicMock(returncode=None, pid=4242, stderr=None, wait=AsyncMock(return_value=0))
        self.spawn = AsyncMock(return_value=process)

        def available() -> int | None:
            return None if self.available is None else self.available * GIB

        def devices(binary: str) -> tuple[int, ...]:
            if isinstance(self.devices, Exception):
                raise self.devices
            return self.devices

        monkeypatch.setattr(host_memory, "available_bytes", available)
        monkeypatch.setattr(host_memory, "largest_users", lambda: [("db", 9, 14 * GIB)])
        monkeypatch.setattr(sm, "runtime_free_memory", devices)
        monkeypatch.setattr(sm, "_estimate_model_memory", lambda *_: 36 * GIB)
        monkeypatch.setattr(sm, "inspect_gguf_model", lambda *_, **__: _profile(36, 32))
        monkeypatch.setattr(sm.asyncio, "create_subprocess_exec", self.spawn)
        monkeypatch.setattr(sm.shutil, "which", lambda _: "/usr/bin/llama-server")
        monkeypatch.setattr(self.manager, "_wait_for_health", AsyncMock())
        monkeypatch.setattr(self.manager, "_start_idle_watcher", lambda _: None)


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Host]:
    yield _Host(tmp_path, monkeypatch)


async def test_a_start_that_cannot_fit_is_refused_before_it_runs(host: _Host) -> None:
    with pytest.raises(BackendStartupError) as refused:
        await host.manager.ensure_running("m")
    host.spawn.assert_not_awaited()
    assert host.manager.loaded_models == []
    assert refused.value.diagnosis is not None
    assert "34.0 GiB of memory" in refused.value.diagnosis.reason
    assert "db (9 processes) 14.0 GiB" in refused.value.diagnosis.reason


@pytest.mark.parametrize(
    "case",
    [
        "enough",
        "unknown",
        "turned off",
        "mapped",
        "raw mmap flag",
        "other machines",
        "not linux",
        "gpu",
        "no devices",
    ],
)
async def test_a_start_that_may_fit_is_not_refused(host: _Host, case: str) -> None:
    match case:
        case "enough":
            host.available = 34
        case "unknown":
            host.available = None
        case "turned off":
            host.config.memory_check = False
        case "mapped":
            host.sidecar.write_text('load_mode = "mmap"\ncpu_moe = true\n')
        case "raw mmap flag":  # extra_args come last, so they win
            host.sidecar.write_text(
                'load_mode = "dio"\ncpu_moe = true\nextra_args = ["--load-mode", "mmap"]\n'
            )
        case "other machines":
            host.sidecar.write_text(
                'load_mode = "dio"\nextra_args = ["--rpc", "192.0.2.1:50052"]\n'
            )
            host.available = 20
        case "not linux":
            host.manager._hardware = HardwareProfile("Darwin", "arm64", 60 * GIB)
        case "gpu":  # one that only the runtime knows about
            host.sidecar.write_text('load_mode = "dio"\n')
            host.manager._hardware = HardwareProfile("Linux", "x86_64", 60 * GIB)
            host.devices = (24 * GIB,)
        case "no devices":
            host.devices = ValueError("could not list them")
    await host.manager.ensure_running("m")
    host.spawn.assert_awaited_once()


async def test_memory_is_checked_after_eviction(host: _Host) -> None:
    async def evict(*_: Any, **__: Any) -> None:
        host.available = 49  # the evicted model's memory is back

    host.manager._evict_if_needed = evict  # type: ignore[method-assign]
    await host.manager.ensure_running("m")
    host.spawn.assert_awaited_once()


async def test_the_refusal_reaches_api_clients(
    host: _Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("drove.proxy.ServerManager", lambda _: host.manager)
    app = create_app(host.config)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/v1/chat/completions", json={"model": "m", "messages": []})
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail.startswith("Model 'm' failed to start: it needs about 34.0 GiB of memory")
    assert "Stop other models or programs" in detail
    assert "drove config memory_check false" in detail
    assert "drove models config m load_mode mmap" in detail
