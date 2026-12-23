"""Tests for the persistent prompt (KV) cache across model sleep/wake."""

from __future__ import annotations

import os
import stat
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from drove.backend import BACKEND_ASR, BACKEND_LLAMA, BACKEND_MLX
from drove.config import Config
from drove.model_config import ModelConfig
from drove.server_manager import (
    MLX_STOP_TIMEOUT_SECONDS,
    STOP_TIMEOUT_SECONDS,
    ServerManager,
    _ModelInstance,
    _prompt_cache_slug,
)


def make_config(tmp_path: Path, **overrides: Any) -> Config:
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    defaults: dict[str, Any] = {
        "models_dir": models_dir,
        "prompt_cache": True,
        "prompt_cache_dir": tmp_path / "prompt-cache",
        "prompt_cache_ttl_seconds": 3600,
    }
    defaults.update(overrides)
    return Config(**defaults)


def make_instance(
    tmp_path: Path, backend: str = BACKEND_LLAMA, model_name: str = "org/mymodel"
) -> _ModelInstance:
    process = MagicMock()
    process.returncode = None
    process.pid = 4242
    model_path = tmp_path / "models" / "mymodel.gguf"
    return _ModelInstance(model_name, process, 9999, model_path, (0.0, 0.0), backend)


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._payload: dict[str, Any] = payload if payload is not None else {}

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPError(f"HTTP {self.status_code}")


def fake_client(get: Any = None, post: Any = None) -> tuple[Any, MagicMock]:
    """Return (patcher, client_mock) for httpx.AsyncClient used as a context manager."""
    client = MagicMock()
    client.get = AsyncMock(return_value=get)
    client.post = AsyncMock(return_value=post)
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=client)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return patch("drove.server_manager.httpx.AsyncClient", return_value=ctx), client


def write_cache_file(cache_dir: Path, name: str, age_seconds: float = 0.0, size: int = 2) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / name
    path.write_bytes(b"k" * size)
    if age_seconds:
        stamp = time.time() - age_seconds
        os.utime(path, (stamp, stamp))
    return path


# ── Directory naming ──────────────────────────────────────────────────────────


def test_slug_is_filesystem_safe() -> None:
    slug = _prompt_cache_slug("unsloth/Qwen3-8B-GGUF")
    assert "/" not in slug
    assert slug.startswith("unsloth_Qwen3-8B-GGUF-")


def test_slug_distinguishes_names_that_sanitize_alike() -> None:
    assert _prompt_cache_slug("a/b") != _prompt_cache_slug("a:b")


# ── --slot-save-path wiring ───────────────────────────────────────────────────


def test_slot_save_path_not_passed_when_disabled(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache=False))
    assert manager._prepare_prompt_cache_dir("mymodel") is None

    args = manager._build_args(tmp_path / "m.gguf", ModelConfig(), 1234, None)
    assert "--slot-save-path" not in args


def test_slot_save_path_passed_and_directory_created(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = ServerManager(config)

    cache_dir = manager._prepare_prompt_cache_dir("org/mymodel")
    assert cache_dir is not None
    assert cache_dir.is_dir()
    assert cache_dir.parent == config.prompt_cache_dir

    args = manager._build_args(tmp_path / "m.gguf", ModelConfig(), 1234, cache_dir)
    # llama-server joins the path with the filename verbatim, so it needs a
    # trailing separator.
    assert args[args.index("--slot-save-path") + 1] == f"{cache_dir}/"


# ── TTL expiry ────────────────────────────────────────────────────────────────


def test_expired_cache_files_are_dropped_before_start(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache_ttl_seconds=3600))
    cache_dir = manager._prompt_cache_dir_for("org/mymodel")
    stale = write_cache_file(cache_dir, "slot-0.bin", age_seconds=7200)
    fresh = write_cache_file(cache_dir, "slot-1.bin")

    manager._prepare_prompt_cache_dir("org/mymodel")

    assert not stale.exists()
    assert fresh.exists()


def test_ttl_zero_keeps_cache_forever(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache_ttl_seconds=0))
    cache_dir = manager._prompt_cache_dir_for("org/mymodel")
    ancient = write_cache_file(cache_dir, "slot-0.bin", age_seconds=10_000_000)

    manager._prepare_prompt_cache_dir("org/mymodel")

    assert ancient.exists()


def test_prune_prompt_cache_sweeps_every_model(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache_ttl_seconds=60))
    stale_a = write_cache_file(manager._prompt_cache_dir_for("a"), "slot-0.bin", age_seconds=600)
    stale_b = write_cache_file(manager._prompt_cache_dir_for("b"), "slot-0.bin", age_seconds=600)
    fresh = write_cache_file(manager._prompt_cache_dir_for("b"), "slot-1.bin")

    manager.prune_prompt_cache()

    assert not stale_a.exists()
    assert not stale_b.exists()
    assert fresh.exists()


def test_abandoned_mlx_temp_files_are_pruned_even_without_ttl(tmp_path: Path) -> None:
    # A temp file older than the MLX stop timeout is a save that was killed: it
    # can be many GB, so it goes whatever the TTL. A recent one may be a save
    # still in progress and stays, as does the finished cache with TTL 0.
    manager = ServerManager(make_config(tmp_path, prompt_cache_ttl_seconds=0))
    cache_dir = manager._prompt_cache_dir_for("org/mymodel")
    abandoned = write_cache_file(
        cache_dir,
        ".mlx-cache.0123abcd.tmp.safetensors",
        age_seconds=MLX_STOP_TIMEOUT_SECONDS + 60,
    )
    in_progress = write_cache_file(cache_dir, ".mlx-cache.4567ef01.tmp.safetensors")
    finished = write_cache_file(cache_dir, "mlx-cache.safetensors", age_seconds=10_000_000)

    manager._prepare_prompt_cache_dir("org/mymodel")

    assert not abandoned.exists()
    assert in_progress.exists()
    assert finished.exists()


@pytest.mark.parametrize(
    ("backend", "timeout", "label"),
    [
        (BACKEND_LLAMA, STOP_TIMEOUT_SECONDS, "llama-server"),
        (BACKEND_MLX, MLX_STOP_TIMEOUT_SECONDS, "mlx worker"),
    ],
)
async def test_terminate_gives_mlx_time_to_save_its_cache(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    backend: str,
    timeout: float,
    label: str,
) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache=False))
    inst = make_instance(tmp_path, backend=backend)
    inst.process.wait = AsyncMock(return_value=0)
    timeouts: list[float] = []

    async def fake_wait_for(aw: Any, timeout: float) -> Any:
        timeouts.append(timeout)
        return await aw

    caplog.set_level("INFO", logger="drove.server_manager")
    with patch("drove.server_manager.asyncio.wait_for", new=fake_wait_for):
        await manager._terminate(inst)

    assert timeouts == [timeout]
    assert f"Stopping {label} (model=org/mymodel" in caplog.text


# ── Size limit ────────────────────────────────────────────────────────────────


def test_the_oldest_caches_go_first_over_the_size_limit(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache_max_size="250"))
    oldest = write_cache_file(manager._prompt_cache_dir_for("a"), "slot-0.bin", 300, size=100)
    older = write_cache_file(
        manager._prompt_cache_dir_for("b"), "mlx-cache.safetensors", 200, size=100
    )
    newer = write_cache_file(manager._prompt_cache_dir_for("a"), "slot-1.bin", 100, size=100)
    newest = write_cache_file(manager._prompt_cache_dir_for("c"), "slot-0.bin", size=50)

    manager.prune_prompt_cache()

    assert not oldest.exists()
    assert older.exists() and newer.exists() and newest.exists()


def test_the_size_limit_spares_caches_in_use(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache_max_size="100"))
    wanted = write_cache_file(manager._prompt_cache_dir_for("wanted"), "slot-0.bin", 300, size=400)
    restoring = write_cache_file(manager._prompt_cache_dir_for("busy"), "slot-0.bin", 7200, size=90)
    other = write_cache_file(manager._prompt_cache_dir_for("other"), "slot-0.bin", size=50)
    manager._starting["busy"] = MagicMock()

    # The model about to start keeps its cache, even one bigger than the limit. So does a
    # model that is reading its own now, although that file is past the age limit too.
    manager._prepare_prompt_cache_dir("wanted")

    assert wanted.exists() and restoring.exists()
    assert not other.exists()


def test_a_size_limit_of_zero_keeps_everything(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache_max_size="0"))
    path = write_cache_file(manager._prompt_cache_dir_for("a"), "slot-0.bin", size=5000)
    manager.prune_prompt_cache()
    assert path.exists()


async def test_a_save_enforces_the_limit_and_keeps_the_new_file(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache_max_size="100"))
    inst = make_instance(tmp_path)
    old = write_cache_file(manager._prompt_cache_dir_for("other"), "slot-0.bin", 60, size=80)
    saved = write_cache_file(manager._prompt_cache_dir_for(inst.model_name), "slot-0.bin", size=150)

    slots = FakeResponse(payload=[{"id": 0, "is_processing": False}])  # type: ignore[arg-type]
    patcher, _ = fake_client(get=slots, post=FakeResponse(payload={"n_saved": 9}))
    with patcher:
        await manager._save_prompt_cache(inst)

    assert saved.exists()
    assert not old.exists()


async def test_making_room_for_a_model_keeps_its_saved_cache(tmp_path: Path) -> None:
    # Stopping "a" saves its cache, which takes the directory over the limit just before
    # "b" would restore the oldest file in it.
    manager = ServerManager(make_config(tmp_path, prompt_cache_max_size="250", max_loaded_models=1))
    running = make_instance(tmp_path, model_name="a")
    running.process.wait = AsyncMock(return_value=0)
    manager._instances["a"] = running
    wanted = write_cache_file(manager._prompt_cache_dir_for("b"), "slot-0.bin", 300, size=100)
    other = write_cache_file(manager._prompt_cache_dir_for("c"), "slot-0.bin", 200, size=100)
    saved = write_cache_file(manager._prompt_cache_dir_for("a"), "slot-0.bin", size=100)

    slots = FakeResponse(payload=[{"id": 0, "is_processing": False}])  # type: ignore[arg-type]
    patcher, _ = fake_client(get=slots, post=FakeResponse(payload={"n_saved": 9}))
    prepared = (tmp_path / "models" / "b.gguf", ModelConfig(), BACKEND_MLX)
    with (
        patcher,
        patch.object(manager, "_prepare_start", return_value=prepared),
        patch("drove.server_manager._estimate_model_memory", return_value=0),
        patch.object(manager, "_start", new_callable=AsyncMock) as start,
    ):
        async with manager._lock:
            await manager._ensure_running_locked("b", claim=False)

    start.assert_awaited_once_with("b")
    assert wanted.exists() and saved.exists()
    assert not other.exists()
    assert not manager._incoming


# ── Permissions ───────────────────────────────────────────────────────────────


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_new_cache_directories_are_private(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    cache_dir = ServerManager(config)._prepare_prompt_cache_dir("org/mymodel")
    assert cache_dir is not None
    assert mode(cache_dir) == mode(config.prompt_cache_dir) == 0o700

    # One left empty by an earlier version is about to get a file again.
    cache_dir.chmod(0o755)
    ServerManager(config)._prepare_prompt_cache_dir("org/mymodel")
    assert mode(cache_dir) == 0o700


def test_existing_caches_are_made_private_in_a_directory_the_user_shares(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    root = config.prompt_cache_dir
    manager = ServerManager(config)
    cache = write_cache_file(manager._prompt_cache_dir_for("a"), "slot-0.bin")
    foreign = write_cache_file(root / "shared", "slot-0.bin", age_seconds=10_000_000)
    dated = write_cache_file(root / "photos-20240101", "beach.jpg")  # looks like drove's names
    moved = write_cache_file(tmp_path / "other-disk", "slot-0.bin")
    manager._prompt_cache_dir_for("moved").symlink_to(moved.parent)
    for path in (root, cache.parent, foreign.parent, dated.parent, moved.parent):
        path.chmod(0o755)
    for path in (cache, foreign, dated, moved):
        path.chmod(0o644)

    manager.prune_prompt_cache()

    assert mode(cache.parent) == 0o700 and mode(cache) == mode(moved) == 0o600
    # The directory itself, and anything drove did not put there, stays as the user set it.
    assert mode(root) == mode(moved.parent) == mode(foreign.parent) == 0o755
    assert mode(dated.parent) == 0o755
    assert mode(foreign) == mode(dated) == 0o644


def test_the_default_cache_directory_is_made_private(tmp_path: Path, monkeypatch) -> None:
    config = make_config(tmp_path)
    config.prompt_cache_dir.mkdir(mode=0o755)
    monkeypatch.setattr("drove.server_manager.DEFAULT_PROMPT_CACHE_DIR", config.prompt_cache_dir)
    ServerManager(config).prune_prompt_cache()
    assert mode(config.prompt_cache_dir) == 0o700


async def test_a_file_the_server_wrote_is_made_private(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    inst = make_instance(tmp_path)
    cache_dir = manager._prepare_prompt_cache_dir(inst.model_name)
    assert cache_dir is not None
    saved = write_cache_file(cache_dir, "slot-0.bin")
    saved.chmod(0o664)

    slots = FakeResponse(payload=[{"id": 0, "is_processing": False}])  # type: ignore[arg-type]
    patcher, _ = fake_client(get=slots, post=FakeResponse(payload={"n_saved": 9}))
    with patcher:
        await manager._save_prompt_cache(inst)

    assert mode(saved) == 0o600


def test_prune_prompt_cache_noop_when_disabled(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache=False, prompt_cache_ttl_seconds=60))
    stale = write_cache_file(manager._prompt_cache_dir_for("a"), "slot-0.bin", age_seconds=600)

    manager.prune_prompt_cache()

    assert stale.exists()


# ── Saving ────────────────────────────────────────────────────────────────────


async def test_save_posts_one_request_per_idle_slot(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    inst = make_instance(tmp_path)
    slots = FakeResponse(payload=[{"id": 0, "is_processing": False}])  # type: ignore[arg-type]
    saved = FakeResponse(payload={"n_saved": 1745})

    patcher, client = fake_client(get=slots, post=saved)
    with patcher:
        await manager._save_prompt_cache(inst)

    client.post.assert_awaited_once()
    url, kwargs = client.post.await_args[0][0], client.post.await_args[1]
    assert url.endswith("/slots/0")
    assert kwargs["params"] == {"action": "save"}
    assert kwargs["json"] == {"filename": "slot-0.bin"}


async def test_save_skips_busy_slots(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    inst = make_instance(tmp_path)
    slots = FakeResponse(payload=[{"id": 0, "is_processing": True}])  # type: ignore[arg-type]

    patcher, client = fake_client(get=slots, post=FakeResponse(payload={"n_saved": 1}))
    with patcher:
        await manager._save_prompt_cache(inst)

    client.post.assert_not_awaited()


async def test_save_skipped_for_asr_backend(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    inst = make_instance(tmp_path, backend=BACKEND_ASR)

    patcher, client = fake_client(get=FakeResponse(payload=[]))  # type: ignore[arg-type]
    with patcher:
        await manager._save_prompt_cache(inst)

    client.get.assert_not_awaited()


async def test_save_skipped_when_disabled(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache=False))
    inst = make_instance(tmp_path)

    patcher, client = fake_client(get=FakeResponse(payload=[]))  # type: ignore[arg-type]
    with patcher:
        await manager._save_prompt_cache(inst)

    client.get.assert_not_awaited()


async def test_empty_slot_leaves_no_cache_file(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    cache_dir = manager._prompt_cache_dir_for("org/mymodel")
    leftover = write_cache_file(cache_dir, "slot-0.bin")

    client = MagicMock()
    client.post = AsyncMock(return_value=FakeResponse(payload={"n_saved": 0}))
    await manager._save_slot(client, "http://x", "org/mymodel", {"id": 0})

    assert not leftover.exists()


async def test_save_failure_does_not_raise(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    inst = make_instance(tmp_path)

    patcher, _ = fake_client(get=FakeResponse(status_code=503))
    with patcher:
        await manager._save_prompt_cache(inst)  # must not raise


async def test_stop_saves_cache_before_terminating(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    inst = make_instance(tmp_path, model_name="mymodel")
    inst.process.wait = AsyncMock(return_value=0)
    manager._instances["mymodel"] = inst

    order: list[str] = []
    inst.process.send_signal.side_effect = lambda _sig: order.append("terminate")

    async def record_save(_inst: _ModelInstance) -> None:
        order.append("save")

    with patch.object(manager, "_save_prompt_cache", side_effect=record_save) as save:
        await manager._stop_instance("mymodel")

    save.assert_awaited_once()
    assert save.await_args[0][0] is inst
    # Saving after SIGTERM would race the dying process out of its own cache.
    assert order == ["save", "terminate"]


# ── Restoring ─────────────────────────────────────────────────────────────────


async def test_restore_posts_for_each_saved_slot(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    inst = make_instance(tmp_path)
    cache_dir = manager._prompt_cache_dir_for(inst.model_name)
    write_cache_file(cache_dir, "slot-0.bin")
    write_cache_file(cache_dir, "slot-1.bin")

    patcher, client = fake_client(post=FakeResponse(payload={"n_restored": 1745}))
    with patcher:
        await manager._restore_prompt_cache(inst, cache_dir)

    assert client.post.await_count == 2
    first = client.post.await_args_list[0]
    assert first[0][0].endswith("/slots/0")
    assert first[1]["params"] == {"action": "restore"}
    assert first[1]["json"] == {"filename": "slot-0.bin"}


async def test_restore_is_a_noop_without_cache_files(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    inst = make_instance(tmp_path)
    cache_dir = manager._prompt_cache_dir_for(inst.model_name)
    cache_dir.mkdir(parents=True)

    patcher, client = fake_client(post=FakeResponse())
    with patcher:
        await manager._restore_prompt_cache(inst, cache_dir)

    client.post.assert_not_awaited()


async def test_rejected_cache_file_is_deleted(tmp_path: Path) -> None:
    """A file the server refuses (ctx_size or slot count changed) is dead weight."""
    manager = ServerManager(make_config(tmp_path))
    cache_dir = manager._prompt_cache_dir_for("org/mymodel")
    path = write_cache_file(cache_dir, "slot-0.bin")

    client = MagicMock()
    client.post = AsyncMock(return_value=FakeResponse(status_code=400))
    await manager._restore_slot(client, "http://x", "org/mymodel", path, 0)

    assert not path.exists()


async def test_restore_failure_does_not_raise(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    inst = make_instance(tmp_path)
    cache_dir = manager._prompt_cache_dir_for(inst.model_name)
    write_cache_file(cache_dir, "slot-0.bin")

    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(side_effect=httpx.ConnectError("refused"))
    ctx.__aexit__ = AsyncMock(return_value=False)
    with patch("drove.server_manager.httpx.AsyncClient", return_value=ctx):
        await manager._restore_prompt_cache(inst, cache_dir)  # must not raise


@pytest.mark.parametrize("name", ["notes.txt", "slot-x.bin", "slot.bin"])
async def test_unrecognized_files_are_ignored(tmp_path: Path, name: str) -> None:
    manager = ServerManager(make_config(tmp_path))
    inst = make_instance(tmp_path)
    cache_dir = manager._prompt_cache_dir_for(inst.model_name)
    write_cache_file(cache_dir, name)

    patcher, client = fake_client(post=FakeResponse())
    with patcher:
        await manager._restore_prompt_cache(inst, cache_dir)

    client.post.assert_not_awaited()


# ── Sliding-window models ─────────────────────────────────────────────────────


def test_swa_model_gets_full_swa_cache(tmp_path: Path) -> None:
    """Without --swa-full a restored cache is unusable on sliding-window models."""
    manager = ServerManager(make_config(tmp_path))
    args = manager._build_args(
        tmp_path / "m.gguf", ModelConfig(), 1234, tmp_path / "pc", uses_swa=True
    )
    assert "--swa-full" in args


def test_non_swa_model_does_not_pay_for_a_full_swa_cache(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    args = manager._build_args(
        tmp_path / "m.gguf", ModelConfig(), 1234, tmp_path / "pc", uses_swa=False
    )
    assert "--swa-full" not in args


def test_explicit_swa_full_setting_is_respected(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    args = manager._build_args(
        tmp_path / "m.gguf", ModelConfig(swa_full=False), 1234, tmp_path / "pc", uses_swa=True
    )
    assert "--swa-full" not in args


def test_no_swa_full_without_prompt_cache(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path, prompt_cache=False))
    args = manager._build_args(tmp_path / "m.gguf", ModelConfig(), 1234, None)
    assert "--swa-full" not in args


async def test_sliding_window_detection_is_cached_per_file(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"not a gguf")

    with patch("drove.server_manager.uses_sliding_window_attention", return_value=True) as detect:
        assert await manager._detect_sliding_window(model) is True
        assert await manager._detect_sliding_window(model) is True

    detect.assert_called_once()


async def test_unreadable_model_reports_unknown(tmp_path: Path) -> None:
    manager = ServerManager(make_config(tmp_path))
    assert await manager._detect_sliding_window(tmp_path / "missing.gguf") is None


async def test_idle_shutdown_does_not_cancel_itself(tmp_path: Path) -> None:
    """The idle watcher must survive its own _stop_instance call.

    Cancelling the calling task there raises CancelledError at the first await
    and the llama-server process is never signalled — an orphaned model.
    """
    import asyncio

    manager = ServerManager(make_config(tmp_path, idle_timeout_seconds=0))
    inst = make_instance(tmp_path, model_name="mymodel")
    inst.process.wait = AsyncMock(return_value=0)
    manager._instances["mymodel"] = inst

    reached: list[str] = []

    async def slow_save(_inst: _ModelInstance) -> None:
        await asyncio.sleep(0)  # a cancel scheduled on this task would fire here
        reached.append("saved")

    async def caller() -> None:
        manager._idle_tasks["mymodel"] = asyncio.current_task()  # type: ignore[assignment]
        with patch.object(manager, "_save_prompt_cache", side_effect=slow_save):
            await manager._stop_instance("mymodel")
        reached.append("stopped")

    await asyncio.create_task(caller())

    assert reached == ["saved", "stopped"]
    inst.process.send_signal.assert_called_once()


def test_prompt_cache_is_on_by_default(tmp_path: Path) -> None:
    config = Config(models_dir=tmp_path)
    assert config.prompt_cache is True
    assert config.prompt_cache_ttl_seconds == 24 * 3600
    assert config.prompt_cache_max_bytes == 20 * 1000**3


def test_a_cache_outlives_a_break_but_not_a_day(tmp_path: Path) -> None:
    manager = ServerManager(Config(models_dir=tmp_path, prompt_cache_dir=tmp_path / "prompt-cache"))
    after_lunch = write_cache_file(manager._prompt_cache_dir_for("a"), "slot-0.bin", 2 * 3600)
    old = write_cache_file(manager._prompt_cache_dir_for("b"), "slot-0.bin", 25 * 3600)
    manager.prune_prompt_cache()
    assert after_lunch.exists()
    assert not old.exists()
