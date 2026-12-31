"""Tests for the Python control plane: status, model listing, routing and startup errors."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from drove.config import Config
from drove.startup_errors import LOG_HINT, BackendStartupError, StartupDiagnosis
from tests.proxy_helpers import HEADERS, claim, claim_payload, control_app, release


def make_config(tmp_path: Path) -> Config:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    return Config(
        models_dir=models_dir,
        listen_port=8080,
    )


def test_proxy_no_model_returns_400(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    app = control_app(config)

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = claim(
            client,
            {"messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == 400
    assert "model" in resp.json()["detail"].lower()


def test_proxy_unknown_model_returns_404(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    app = control_app(config)

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = claim(
            client,
            {"model": "ghost-model", "messages": []},
        )
    assert resp.status_code == 404


def test_health_endpoint_no_model(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    app = control_app(config)

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["models"] == []
    assert body["server_running"] is False


async def test_model_listing_checks_config_files_off_event_loop(tmp_path: Path) -> None:
    from drove.server_manager import _ModelInstance

    config = make_config(tmp_path)
    primary = config.models_dir / "qwen.gguf"
    primary.touch()
    configs = {primary.with_suffix(".toml"), config.models_dir / "_global.toml"}
    for path in configs:
        path.touch()
    app = control_app(config)
    manager = app.state.manager
    inst = _ModelInstance(
        "qwen", _fake_backend(None, b""), 9999, primary, manager._get_config_mtimes(primary)
    )
    inst.context_length = 64000
    manager._instances["qwen"] = inst
    loop_thread = threading.get_ident()
    checks = []
    stat = Path.stat

    def track_stat(path: Path, **kwargs: Any):
        if path in configs:
            checks.append((path, threading.get_ident()))
        return stat(path, **kwargs)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://proxy"
    ) as client:
        with patch.object(Path, "stat", track_stat):
            response = await client.get("/v1/models")
    assert response.json()["data"][0]["drove"]["context_length"] == 64000
    assert {path for path, _ in checks} == configs
    assert all(thread != loop_thread for _, thread in checks)


def test_status_endpoint_no_model(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    app = control_app(config)

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/status")

    assert resp.status_code == 200
    body = resp.json()
    assert body["models"] == []
    assert body["requests"]["total"] == 0
    assert body["tokens"]["total"] == 0
    assert "uptime_seconds" in body["server"]


def test_model_listing_keeps_core_fields_and_adds_trustworthy_chat_metadata(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    (config.models_dir / "chat.gguf").write_bytes(b"chat")
    (config.models_dir / "vision.gguf").write_bytes(b"vision")
    (config.models_dir / "vision.toml").write_text('mmproj = "projector.gguf"\nctx_size = 8192\n')
    for name, extension in (("speech", ".onnx"), ("voice", ".tts")):
        folder = config.models_dir / name
        folder.mkdir()
        (folder / (name + extension)).write_bytes(b"data")
    (config.models_dir / "override.gguf").write_bytes(b"data")
    (config.models_dir / "override.toml").write_text('backend = "asr"\n')
    (config.models_dir / "broken.gguf").write_bytes(b"data")
    (config.models_dir / "broken.toml").write_text('ctx_size = "bad"\n')
    from unittest.mock import AsyncMock, PropertyMock

    with (
        patch(
            "drove.server_manager.ServerManager.loaded_models",
            new_callable=PropertyMock,
            return_value=["chat"],
        ),
        patch(
            "drove.server_manager.ServerManager.ensure_running", new_callable=AsyncMock
        ) as ensure_running,
        TestClient(control_app(config)) as client,
    ):
        response = client.get("/v1/models")
    assert response.status_code == 200
    ensure_running.assert_not_awaited()
    rows = {row["id"]: row for row in response.json()["data"]}
    assert set(rows) == {"chat", "vision", "speech", "voice", "override", "broken"}
    for name, row in rows.items():
        assert {key: row[key] for key in ("id", "object", "created", "owned_by")} == {
            "id": name,
            "object": "model",
            "created": 0,
            "owned_by": "local",
        }
    assert rows["chat"]["drove"] == {
        "chat": True,
        "loaded": True,
        "size_bytes": 4,
        "capabilities": ["text", "tools"],
        "context_length": None,
    }
    assert "vision" in rows["vision"]["drove"]["capabilities"]
    assert rows["vision"]["drove"]["context_length"] == 8192
    assert rows["vision"]["drove"]["loaded"] is False
    assert all(rows[name]["drove"]["chat"] is False for name in ("speech", "voice", "override"))
    assert rows["broken"]["drove"]["chat"] is None


@pytest.mark.parametrize("loaded", [False, True])
def test_missing_default_returns_actionable_404(tmp_path: Path, loaded: bool) -> None:
    config = make_config(tmp_path).model_copy(update={"default_model": "missing"})
    app = control_app(config)
    with (
        patch.object(
            type(app.state.manager), "is_running", new_callable=PropertyMock, return_value=loaded
        ),
        TestClient(app) as client,
    ):
        response = claim(client, {"messages": []})
        assert response.status_code == 404
        assert "missing" in response.json()["detail"]
        assert "drove models list" in response.json()["detail"]
        assert app.state.stats.active_requests == 0
        assert app.state.stats.error_count == 1


@pytest.mark.parametrize("error", [TimeoutError("startup timed out"), RuntimeError("failed")])
def test_default_startup_error_returns_503(tmp_path: Path, error: Exception) -> None:
    config = make_config(tmp_path).model_copy(update={"default_model": "preferred"})
    app = control_app(config)
    with (
        patch.object(app.state.manager, "ensure_running", side_effect=error),
        TestClient(app) as client,
    ):
        response = claim(client, {"messages": []})
        assert response.status_code == 503
        assert app.state.stats.active_requests == 0
        assert app.state.stats.error_count == 1


def _write_config(config: Config, path: Path) -> None:
    import tomli_w

    path.write_text(tomli_w.dumps(config.model_dump(mode="json", exclude_none=True)))


def test_default_model_reload_change_and_removal(tmp_path: Path) -> None:
    from drove.proxy import _reload_config

    config = make_config(tmp_path).model_copy(update={"default_model": "first"})
    app = control_app(config)
    path = tmp_path / "config.toml"
    with (
        patch.object(
            app.state.manager, "ensure_running", side_effect=FileNotFoundError("not downloaded")
        ) as ensure,
        TestClient(app) as client,
    ):
        assert claim(client, {}).status_code == 404
        ensure.assert_awaited_with("first", claim=True)
        _write_config(config.model_copy(update={"default_model": "second"}), path)
        _reload_config(app, path)
        assert claim(client, {}).status_code == 404
        ensure.assert_awaited_with("second", claim=True)
        _write_config(config.model_copy(update={"default_model": None}), path)
        _reload_config(app, path)
        assert claim(client, {}).status_code == 400
        assert ensure.await_count == 2
        assert app.state.stats.active_requests == 0


# ── model name validation (#110) ─────────────────────────────────────────────

_INVALID_JSON_MODELS = ["/", "../x", "../../some/dir", "/abs", "", "./m", "m/", "a\\b", "a/b/c"]


def _forbid_disk_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("model lookup touched the disk")

    monkeypatch.setattr(Path, "rglob", forbidden)
    monkeypatch.setattr(Path, "glob", forbidden)


@pytest.mark.parametrize(
    "model", [*_INVALID_JSON_MODELS, None, 1, 123, 1.5, True, [], ["m"], {"name": "m"}]
)
@pytest.mark.parametrize("default", [None, "preferred"])
def test_proxy_rejects_invalid_json_model_with_400(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: object, default: str | None
) -> None:
    config = make_config(tmp_path).model_copy(update={"default_model": default})
    app = control_app(config)
    manager = app.state.manager
    with (
        patch.object(manager, "ensure_running", new_callable=AsyncMock) as ensure,
        patch.object(type(manager), "is_running", new_callable=PropertyMock, return_value=True),
        patch.object(
            type(manager), "current_model", new_callable=PropertyMock, return_value="loaded"
        ),
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        _forbid_disk_walk(monkeypatch)
        resp = claim(client, {"model": model, "messages": []})
        status = client.get("/status").json()
    assert resp.status_code == 400, resp.text
    assert "model" in resp.json()["detail"].lower()
    ensure.assert_not_awaited()
    assert status["requests"]["active"] == 0
    assert status["requests"]["errors"] == 1


def test_proxy_rejects_invalid_default_model_with_400(tmp_path: Path) -> None:
    app = control_app(make_config(tmp_path).model_copy(update={"default_model": "../escape"}))
    with (
        patch.object(app.state.manager, "ensure_running", new_callable=AsyncMock) as ensure,
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        resp = claim(client, {"messages": []})
    assert resp.status_code == 400, resp.text
    ensure.assert_not_awaited()


def test_proxy_treats_traversal_to_a_real_gguf_as_invalid(tmp_path: Path) -> None:
    """Even when the traversal target holds a real model, nothing is loaded."""
    config = make_config(tmp_path)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "model.gguf").write_bytes(b"GGUF")
    app = control_app(config)
    with (
        patch.object(app.state.manager, "_start", new_callable=AsyncMock) as start,
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        resp = claim(client, {"model": "../elsewhere", "messages": []})
    assert resp.status_code == 400
    start.assert_not_awaited()


def test_models_endpoint_hides_names_the_api_would_reject(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    for name in ("good", "bad name"):
        (config.models_dir / name).mkdir()
        (config.models_dir / name / "model.gguf").write_bytes(b"")
    with TestClient(control_app(config)) as client:
        ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["good"]


# ── Startup failures: deliberate statuses, balanced accounting, private stderr ─────

_LIST_HINT = "Run 'drove models list' to see available models."
_SENTINEL = "SECRET-STDERR-/home/user/.cache/model.gguf"


def _toml_error() -> Exception:
    import tomllib

    try:
        tomllib.loads("ctx_size = = 1")
    except tomllib.TOMLDecodeError as e:
        return e
    raise AssertionError("expected a TOML error")


def _validation_error() -> Exception:
    from pydantic import ValidationError

    from drove.model_config import ModelConfig

    try:
        ModelConfig(ctx_size="bad")  # type: ignore[arg-type]
    except ValidationError as e:
        return e
    raise AssertionError("expected a validation error")


class _OddError(Exception):
    pass


def _startup_cases() -> list[Any]:
    from drove.server_manager import BackendUnavailableError

    config_detail = (
        "invalid model config for 'm'. Fix it with 'drove models config m'; "
        "the server log names the bad key."
    )
    failed = f"Model 'm' failed to start. {LOG_HINT}"
    unexpected = (
        "Model 'm' failed to start because of an unexpected error. "
        "The server log has the traceback; please report it if it persists."
    )
    return [
        (FileNotFoundError(_SENTINEL), 404, "Model 'm' not found. " + _LIST_HINT),
        (TypeError(_SENTINEL), 500, unexpected),
        (ValueError(_SENTINEL), 500, config_detail),
        (_toml_error(), 500, config_detail),
        (_validation_error(), 500, config_detail),
        (OSError(8, _SENTINEL), 503, failed),
        (RuntimeError(_SENTINEL), 503, failed),
        (TimeoutError(_SENTINEL), 503, failed),
        (
            BackendUnavailableError(_SENTINEL, diagnosis=StartupDiagnosis("gone", "Fix <model>.")),
            503,
            "Model 'm' failed to start: gone. Fix m.",
        ),
        (BackendStartupError(_SENTINEL), 503, failed),
        (
            BackendStartupError(_SENTINEL, diagnosis=StartupDiagnosis("a reason", "A hint.")),
            503,
            "Model 'm' failed to start: a reason. A hint.",
        ),
        (_OddError(_SENTINEL), 500, unexpected),
    ]


@pytest.mark.parametrize(("error", "status", "detail"), _startup_cases())
@pytest.mark.parametrize("baseline", [0, 2])
def test_startup_failure_maps_to_deliberate_status_and_balances_stats(
    tmp_path: Path, error: Exception, status: int, detail: str, baseline: int
) -> None:
    app = control_app(make_config(tmp_path))
    stats = app.state.stats
    for _ in range(baseline):
        stats.request_started()
    errors_before = stats.error_count
    with (
        patch.object(app.state.manager, "ensure_running", side_effect=error),
        TestClient(app) as client,
    ):
        resp = claim(client, {"model": "m", "messages": []})
        reported = client.get("/status").json()["requests"]
    assert resp.status_code == status
    assert resp.json() == {"detail": detail}
    assert _SENTINEL not in resp.text
    assert reported["active"] == baseline
    assert stats.error_count == errors_before + 1


def test_startup_failure_leaves_other_models_claims_alone(tmp_path: Path) -> None:
    app = control_app(make_config(tmp_path))
    manager = app.state.manager
    other = _live_instance(tmp_path, "other")
    other.active_requests = 1
    manager._instances["other"] = other
    with (
        patch.object(manager, "ensure_running", side_effect=_OddError("boom")),
        TestClient(app) as client,
    ):
        resp = claim(client, {"model": "m", "messages": []})
        assert resp.status_code == 500
        assert other.active_requests == 1
        manager._instances.clear()  # keep the lifespan shutdown away from the fake process


def test_unknown_model_still_returns_404_with_balanced_stats(tmp_path: Path) -> None:
    app = control_app(make_config(tmp_path))
    with TestClient(app) as client:
        resp = claim(client, {"model": "ghost", "messages": []})
        reported = client.get("/status").json()["requests"]
    assert resp.status_code == 404
    assert reported["active"] == 0
    assert reported["errors"] == 1
    # The store's own message names models_dir; clients get only the model name.
    assert resp.json() == {"detail": "Model 'ghost' not found. " + _LIST_HINT}
    assert str(app.state.config.models_dir) not in resp.text


def _real_manager_app(tmp_path: Path, **updates: Any) -> tuple[Any, Path]:
    config = make_config(tmp_path).model_copy(update=updates)
    model_dir = config.models_dir / "m"
    model_dir.mkdir()
    model_path = model_dir / "m.gguf"
    model_path.write_bytes(b"")
    return control_app(config), model_path


def _post_chat(app: Any) -> tuple[Any, dict[str, int]]:
    with TestClient(app) as client:
        resp = claim(client, {"model": "m", "messages": []})
        return resp, client.get("/status").json()["requests"]


def _assert_clean_failure(app: Any, requests: dict[str, int], errors_before: int = 0) -> None:
    assert requests["active"] == 0
    assert requests["errors"] == errors_before + 1
    assert not app.state.manager._instances
    assert not app.state.manager._idle_tasks


def test_missing_llama_server_binary_returns_503(tmp_path: Path) -> None:
    app, _ = _real_manager_app(tmp_path)
    with patch("drove.server_manager.shutil.which", return_value=None):
        resp, requests = _post_chat(app)
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail.startswith("Model 'm' failed to start: llama-server was not found")
    assert "drove config llama_server_bin" in detail
    _assert_clean_failure(app, requests)


@pytest.mark.parametrize("error", [OSError(8, "Exec format error"), FileNotFoundError("gone")])
def test_exec_failure_returns_503(tmp_path: Path, error: OSError) -> None:
    app, _ = _real_manager_app(tmp_path)
    with (
        patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
        patch(
            "drove.server_manager.asyncio.create_subprocess_exec",
            new=AsyncMock(side_effect=error),
        ),
    ):
        resp, requests = _post_chat(app)
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail.startswith("Model 'm' failed to start: the backend executable could not be")
    assert "drove doctor" in detail
    assert "Exec format error" not in detail and "gone" not in detail
    _assert_clean_failure(app, requests)


def _live_instance(tmp_path: Path, name: str) -> Any:
    from drove.server_manager import _ModelInstance

    process = MagicMock()
    process.returncode = None
    process.pid = 4242
    return _ModelInstance(name, process, 9999, tmp_path / f"{name}.gguf", (0.0, 0.0))


def _healthy_loaded_instance(app: Any, tmp_path: Path) -> Any:
    healthy = _live_instance(tmp_path, "healthy")
    app.state.manager._instances["healthy"] = healthy
    return healthy


@pytest.mark.parametrize(
    "sidecar",
    ['backend = "nope"\n', "ctx_size = = 1\n", 'ctx_size = "bad"\n'],
    ids=["unknown-backend", "malformed-toml", "wrong-type"],
)
def test_broken_sidecar_returns_500_without_evicting_loaded_model(
    tmp_path: Path, sidecar: str
) -> None:
    app, model_path = _real_manager_app(tmp_path, max_loaded_models=1)
    model_path.with_suffix(".toml").write_text(sidecar)
    manager = app.state.manager
    healthy = _healthy_loaded_instance(app, tmp_path)
    with (
        patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
        patch.object(manager, "_stop_instance", new_callable=AsyncMock) as stop,
        patch(
            "drove.server_manager.asyncio.create_subprocess_exec", new_callable=AsyncMock
        ) as spawn,
        TestClient(app) as client,
    ):
        resp = claim(client, {"model": "m", "messages": []})
        requests = client.get("/status").json()["requests"]
        stop.assert_not_awaited()  # checked before the lifespan shutdown stops everything
        spawn.assert_not_awaited()
        assert manager._instances == {"healthy": healthy}
        manager._instances.clear()
    assert resp.status_code == 500
    assert resp.json()["detail"].startswith("invalid model config for 'm'. Fix it with")
    assert requests["active"] == 0
    assert requests["errors"] == 1


def _fake_backend(returncode: int | None, stderr: bytes) -> MagicMock:
    process = MagicMock()
    process.returncode = returncode
    process.pid = 4242
    process.wait = AsyncMock(return_value=0)
    process.stderr.read = AsyncMock(side_effect=[stderr, b""])

    def exit_on_signal(_sig: int) -> None:
        process.returncode = 0

    process.send_signal.side_effect = exit_on_signal
    return process


@pytest.mark.parametrize("mode", ["exit", "timeout"])
def test_health_failure_returns_503_without_stderr_but_logs_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, mode: str
) -> None:
    app, _ = _real_manager_app(tmp_path, startup_timeout_seconds=0.3)
    process = _fake_backend(1 if mode == "exit" else None, _SENTINEL.encode())
    with (
        patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
        patch(
            "drove.server_manager.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=process),
        ),
        patch(
            "httpx.AsyncClient.get",
            new_callable=AsyncMock,
            side_effect=httpx.ConnectError("refused"),
        ),
        caplog.at_level("ERROR", logger="drove"),
    ):
        resp, requests = _post_chat(app)
    assert resp.status_code == 503
    reason = "the backend exited during startup" if mode == "exit" else "did not become ready"
    assert reason in resp.json()["detail"]
    assert "drove doctor" in resp.json()["detail"]
    assert _SENTINEL not in resp.text
    assert caplog.text.count(_SENTINEL) == 1  # logged once, not by both layers
    _assert_clean_failure(app, requests)


def test_unsupported_mlx_model_type_tells_client_why_and_what_to_do(tmp_path: Path) -> None:
    """The reported qwen4 failure: mlx-lm exits on a model type it does not know."""
    stderr = (
        f'Traceback (most recent call last):\n  File "{_SENTINEL}/mlx_lm/utils.py"\n'
        "ModuleNotFoundError: No module named 'mlx_lm.models.qwen4_moe'\n"
        "ValueError: Model type qwen4_moe not supported.\n"
    )
    app, _ = _real_manager_app(tmp_path, startup_timeout_seconds=0.3)
    process = _fake_backend(1, stderr.encode())
    with (
        patch("drove.server_manager.shutil.which", return_value="/usr/bin/llama-server"),
        patch(
            "drove.server_manager.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=process),
        ),
        patch(
            "httpx.AsyncClient.get",
            new_callable=AsyncMock,
            side_effect=httpx.ConnectError("refused"),
        ),
    ):
        resp, requests = _post_chat(app)
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail.startswith(
        "Model 'm' failed to start: the installed mlx-lm does not support model type 'qwen4_moe'."
    )
    assert "make install" in detail and "GGUF" in detail
    assert _SENTINEL not in resp.text and "Traceback" not in resp.text
    _assert_clean_failure(app, requests)


def test_unservable_and_incomplete_downloads_are_hidden_and_never_started(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    models = config.models_dir
    (models / "ready").mkdir()
    (models / "ready" / "model.gguf").write_bytes(b"GGUF")
    (models / "org" / "cache-only" / ".cache" / "huggingface").mkdir(parents=True)
    (models / "org" / "cache-only" / ".cache" / "huggingface" / "x.incomplete").write_bytes(b"")
    (models / "raw").mkdir()
    (models / "raw" / "model.safetensors").write_bytes(b"weights")
    (models / "split").mkdir()
    (models / "split" / "split-00001-of-00002.gguf").write_bytes(b"GGUF")
    app = control_app(config)
    with (
        patch.object(app.state.manager, "_start", new_callable=AsyncMock) as start,
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
        resp = claim(client, {"model": "split", "messages": []})
    assert ids == ["ready"]
    assert resp.status_code == 404
    assert resp.json()["detail"] == (
        "Model 'split' is incomplete. Rerun 'drove models download' to finish it; "
        "'drove models info split' shows what is missing."
    )
    assert str(models) not in resp.json()["detail"]
    start.assert_not_awaited()


def test_claim_reports_the_serving_window_during_config_change(tmp_path: Path) -> None:
    from drove.server_manager import _ModelInstance
    from tests.test_gguf import _kv_uint32, write_gguf

    config = make_config(tmp_path)
    config.prompt_cache = False
    primary = config.models_dir / "qwen.gguf"
    write_gguf(primary, [_kv_uint32("qwen.context_length", 1048576)])
    app = control_app(config)
    manager = app.state.manager
    inst = _ModelInstance("qwen", _fake_backend(None, b""), 9999, primary, (0.0, 0.0))
    inst.context_length = 64000
    manager._instances["qwen"] = inst
    with TestClient(app) as client:
        assert client.get("/v1/models").json()["data"][0]["drove"]["context_length"] == 64000
        # A busy worker keeps serving requests until it can restart with the new config.
        inst.active_requests = 1
        primary.with_suffix(".toml").write_text("ctx_size = 32768\n")
        assert client.get("/v1/models").json()["data"][0]["drove"]["context_length"] == 32768
        assert claim(client, {"model": "qwen"}).json()["context_length"] == 64000
        release(client)
        assert inst.active_requests == 1
        inst.active_requests = 0


@pytest.mark.parametrize("endpoint", ["transcriptions", "speech"])
@pytest.mark.parametrize("status", [200, 400])
@pytest.mark.parametrize("duration", [2.5, -1, "invalid", None])
def test_audio_status(tmp_path: Path, endpoint: str, status: int, duration: object) -> None:
    app = control_app(make_config(tmp_path))
    with (
        patch.object(app.state.manager, "ensure_running", new_callable=AsyncMock),
        TestClient(app) as client,
    ):
        assert claim(client, {"model": "voice"}).status_code == 200
        release(
            client,
            endpoint=f"v1/audio/{endpoint}",
            response_status=status,
            duration_seconds=1,
            upstream_duration_seconds=4,  # inference happens before streaming
            ttft_seconds=0.5,
            audio_seconds=duration,
        )
        data = client.get("/status").json()
    metrics = data["audio"][endpoint]
    assert metrics["requests"] == (1 if status == 200 else 0)
    assert metrics["audio_seconds"] == (2.5 if status == 200 and duration == 2.5 else 0)
    assert metrics["processing_seconds"] == (4 if status == 200 else 0)
    assert data["tokens"]["total"] == 0
    assert data["tokens"]["ttft"]["last_seconds"] is None
    assert data["requests"] == {"total": 1, "active": 0, "errors": 0}


@pytest.mark.parametrize(
    "default,explicit,loaded,expected",
    [
        ("preferred", None, None, "preferred"),
        ("preferred", None, "other", "preferred"),
        ("missing", "chosen", "other", "chosen"),
        (None, None, "other", "other"),
        ("org/model:Q4_K_M", None, None, "org/model:Q4_K_M"),
    ],
)
def test_default_model_routing_and_claims(
    tmp_path: Path,
    default: str | None,
    explicit: str | None,
    loaded: str | None,
    expected: str,
) -> None:
    app = control_app(make_config(tmp_path).model_copy(update={"default_model": default}))
    manager = app.state.manager
    with (
        patch.object(manager, "ensure_running", new_callable=AsyncMock) as ensure,
        patch.object(
            type(manager), "is_running", new_callable=PropertyMock, return_value=loaded is not None
        ),
        patch.object(
            type(manager), "current_model", new_callable=PropertyMock, return_value=loaded
        ),
        patch.object(manager, "base_url_for", return_value="http://backend:9999") as url,
        patch.object(manager, "request_context_length", return_value=None),
        patch.object(manager, "request_started") as started,
        patch.object(manager, "request_finished") as finished,
        TestClient(app) as client,
    ):
        claimed = claim(client, {} if explicit is None else {"model": explicit})
        assert claimed.status_code == 200
        assert claimed.json()["model"] == expected
        assert claimed.json()["upstream_url"] == "http://backend:9999"
        # Only a request that omitted the model may have the default written into its body.
        assert claimed.json()["used_default"] is (explicit is None and default is not None)
        url.assert_called_once_with(expected)
        finished.assert_not_called()
        release(client)
        if default is None and explicit is None:
            ensure.assert_not_awaited()
            started.assert_called_once_with(expected)
            slot = started.return_value
        else:
            ensure.assert_awaited_once_with(expected, claim=True)
            started.assert_not_called()
            slot = ensure.return_value
        finished.assert_called_once_with(expected, slot)
        assert app.state.stats.active_requests == 0
        assert app.state.stats.error_count == 0


@pytest.mark.parametrize("outcome", ["ready", "failed"])
async def test_model_less_request_waits_for_a_starting_model(tmp_path: Path, outcome: str) -> None:
    """A request naming no model is never sent to a backend still starting (#115)."""
    app = control_app(make_config(tmp_path))
    manager = app.state.manager
    inst = manager._instances["model-c"] = _live_instance(tmp_path, "model-c")
    settled = manager._starting["model-c"] = asyncio.Event()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://proxy", headers=HEADERS
    ) as client:
        request = asyncio.create_task(client.post("/internal/v1/claim", json=claim_payload({})))
        for _ in range(50):
            await asyncio.sleep(0)
        assert not request.done()
        assert inst.active_requests == 0

        if outcome == "failed":
            del manager._instances["model-c"]
        del manager._starting["model-c"]
        settled.set()
        response = await asyncio.wait_for(request, 2)

    if outcome == "ready":
        assert response.status_code == 200
        assert response.json()["upstream_url"] == "http://127.0.0.1:9999"
        assert inst.active_requests == 1
        assert app.state.proxy_control.release_all(manager, app.state.stats) == 1
    else:
        assert response.status_code == 400
    assert inst.active_requests == 0
    assert app.state.stats.active_requests == 0


def test_only_the_control_and_read_only_routes_exist(tmp_path: Path) -> None:
    """Requests are forwarded by drove-proxy alone."""
    with TestClient(control_app(make_config(tmp_path))) as client:
        response = client.post("/v1/chat/completions", json={"model": "m"}, headers=HEADERS)
    assert response.status_code == 404


def _stoppable_instance(tmp_path: Path, name: str):
    inst = _live_instance(tmp_path, name)
    inst.process.pid = 999999

    def _signal(_sig: int) -> None:
        inst.process.returncode = 0

    inst.process.send_signal = MagicMock(side_effect=_signal)
    inst.process.wait = AsyncMock(return_value=0)
    return inst


def test_unload_endpoint_unloads_all_or_specific_model(tmp_path: Path) -> None:
    app = control_app(make_config(tmp_path))
    manager = app.state.manager
    manager._instances["alpha"] = _stoppable_instance(tmp_path, "alpha")
    manager._instances["beta"] = _stoppable_instance(tmp_path, "beta")

    with TestClient(app) as client:
        # Unload a single model
        r1 = client.post("/unload", json={"model": "alpha"})
        assert r1.status_code == 200
        assert r1.json() == {"unloaded": ["alpha"], "busy": [], "not_loaded": []}

        # Unloading an already-unloaded model succeeds idempotently
        r2 = client.post("/unload", json={"model": "alpha"})
        assert r2.status_code == 200
        assert r2.json() == {"unloaded": [], "busy": [], "not_loaded": ["alpha"]}

        # Empty body unloads all remaining loaded models
        r3 = client.post("/unload")
        assert r3.status_code == 200
        assert r3.json() == {"unloaded": ["beta"], "busy": [], "not_loaded": []}

        # When nothing is loaded, returns empty lists
        r4 = client.post("/unload", json={})
        assert r4.status_code == 200
        assert r4.json() == {"unloaded": [], "busy": [], "not_loaded": []}


def test_unload_endpoint_reports_busy_with_409_and_supports_force(tmp_path: Path) -> None:
    app = control_app(make_config(tmp_path))
    manager = app.state.manager
    manager._instances["idle"] = _stoppable_instance(tmp_path, "idle")
    busy = _stoppable_instance(tmp_path, "busy")
    busy.active_requests = 1
    manager._instances["busy"] = busy

    with TestClient(app) as client:
        r1 = client.post("/unload")
        assert r1.status_code == 409
        body = r1.json()
        assert body["unloaded"] == ["idle"]
        assert body["busy"] == ["busy"]
        assert body["not_loaded"] == []
        assert "busy" in body["detail"]

        r2 = client.post("/unload", json={"model": "busy", "force": True})
        assert r2.status_code == 200
        assert r2.json() == {"unloaded": ["busy"], "busy": [], "not_loaded": []}


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"not-json", "valid JSON"),
        (b'["alpha"]', "JSON object"),
        (b'{"model": null}', "string"),
        (b'{"model": ""}', "invalid model name"),
        (b'{"model": "../escape"}', "model name"),
        (b'{"force": "yes"}', "boolean"),
        (b'{"force": 1}', "boolean"),
        (b'{"models": ["alpha"]}', "unknown unload field"),
    ],
)
def test_unload_endpoint_rejects_invalid_payloads(
    tmp_path: Path, content: bytes, expected: str
) -> None:
    app = control_app(make_config(tmp_path))
    with TestClient(app) as client:
        resp = client.post("/unload", content=content, headers={"Content-Type": "application/json"})
    assert resp.status_code == 400
    assert expected.lower() in resp.json()["detail"].lower()


def test_unload_endpoint_rejects_query_parameters(tmp_path: Path) -> None:
    app = control_app(make_config(tmp_path))
    app.state.manager._instances["alpha"] = _stoppable_instance(tmp_path, "alpha")
    with TestClient(app) as client:
        resp = client.post("/unload?model=alpha")
        assert resp.status_code == 400
        assert "query parameters" in resp.json()["detail"].lower()
        assert "alpha" in app.state.manager._instances
