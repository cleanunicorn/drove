"""Python control plane behind the Go streaming proxy.

Owns the ServerManager, request stats, config hot-reload and observe records.
``drove-proxy`` forwards the requests themselves and reaches this app over a
private Unix socket (see ``proxy_runner`` and ``proxy_control``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from drove.config import Config, load_config
from drove.model_store import IncompleteModelError, validate_model_name
from drove.observe import ObserveContext, prune_records, save_record
from drove.proxy_control import register_control_routes
from drove.server_manager import ServerManager
from drove.startup_errors import LOG_HINT, BackendStartupError
from drove.stats import ProxyStats

logger = logging.getLogger(__name__)

# Poll interval for config file change detection
_CONFIG_POLL_SECONDS = 5

# Settings that cannot be changed without restarting the proxy process
_RESTART_REQUIRED = {"listen_host", "listen_port"}

# Observe records are written by worker threads; at most this many may be
# pending per app before new ones are dropped (with a warning) instead of
# piling up in memory behind a slow disk.
_OBSERVE_MAX_PENDING = 64

# How often expired observe records are pruned while serving.
_OBSERVE_PRUNE_SECONDS = 3600


class _ObserveWriter:
    """Writes observe records off the event loop, with a bounded backlog."""

    def __init__(self, limit: int = _OBSERVE_MAX_PENDING) -> None:
        self._limit = limit
        self._tasks: set[asyncio.Task[None]] = set()

    def submit(self, obs_ctx: ObserveContext, observe_dir: Path) -> None:
        if len(self._tasks) >= self._limit:
            logger.warning("Observe writer backlog full; dropping record for %s", obs_ctx.endpoint)
            return
        task = asyncio.create_task(asyncio.to_thread(_write_observe_record, obs_ctx, observe_dir))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        """Wait for every pending write (used at shutdown so no record is lost)."""
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)


def create_app(
    config: Config,
    config_path: Path | None = None,
    *,
    control_token: str,
) -> FastAPI:
    manager = ServerManager(config)
    observe_writer = _ObserveWriter()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        tasks: list[asyncio.Task[None]] = []

        if config_path is not None:
            tasks.append(
                asyncio.create_task(
                    _config_watcher(_app, config_path),
                    name="config-watcher",
                )
            )
            _setup_sighup(_app, config_path)

        # Drop prompt caches that outlived their TTL while drove was not running.
        manager.prune_prompt_cache()

        await _prune_observe_once(_app)
        tasks.append(asyncio.create_task(_observe_retention(_app), name="observe-retention"))

        try:
            yield
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            _app.state.proxy_control.release_all(manager, stats)
            await observe_writer.drain()
            await manager.stop()

    stats = ProxyStats()

    app = FastAPI(title="drove", lifespan=lifespan)
    app.state.manager = manager
    app.state.config = config
    app.state.stats = stats
    app.state.observe_writer = observe_writer

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "models": manager.loaded_models,
                "server_running": manager.is_running,
            }
        )

    @app.get("/status")
    async def status() -> JSONResponse:
        now = time.time()

        models_info = manager.get_all_model_info()

        return JSONResponse(
            {
                "server": {
                    "uptime_seconds": round(now - stats.started_at, 1),
                    "listen": f"{config.listen_host}:{config.listen_port}",
                },
                "models": models_info,
                "process": manager.get_process_stats(),
                "requests": {
                    "total": stats.request_count,
                    "active": stats.active_requests,
                    "errors": stats.error_count,
                },
                "audio": {
                    "transcriptions": asdict(stats.transcriptions),
                    "speech": asdict(stats.speech),
                },
                "tokens": {
                    "prompt": stats.tokens_prompt,
                    "completion": stats.tokens_completion,
                    "total": stats.tokens_prompt + stats.tokens_completion,
                    "speed": {
                        "last_tok_per_sec": (
                            round(stats.last_tokens_per_second, 1)
                            if stats.last_tokens_per_second is not None
                            else None
                        ),
                        "avg_tok_per_sec": (
                            round(stats.avg_tokens_per_second, 1)
                            if stats.avg_tokens_per_second is not None
                            else None
                        ),
                    },
                    "ttft": {
                        "last_seconds": (
                            round(stats.last_ttft, 3) if stats.last_ttft is not None else None
                        ),
                        "avg_seconds": (
                            round(stats.avg_ttft, 3) if stats.avg_ttft is not None else None
                        ),
                    },
                },
            }
        )

    @app.get("/v1/models")
    async def list_models() -> JSONResponse:
        """OpenAI-compatible model listing."""
        from drove.chat_models import model_catalog

        model_objects = await asyncio.to_thread(
            model_catalog, app.state.config, set(manager.loaded_models), manager.context_snapshot()
        )
        return JSONResponse({"object": "list", "data": model_objects})

    @app.post("/unload")
    async def unload(request: Request) -> JSONResponse:
        """Unload one loaded model or all loaded models from memory."""
        if request.query_params:
            raise HTTPException(
                status_code=400,
                detail="Pass 'model' and 'force' in a JSON request body, not query parameters.",
            )
        raw_body = await request.body()
        payload: dict[str, object] = {}
        if raw_body.strip():
            try:
                parsed = json.loads(raw_body)
            except ValueError as e:
                raise HTTPException(
                    status_code=400, detail="Unload request body must be valid JSON."
                ) from e
            if not isinstance(parsed, dict):
                raise HTTPException(
                    status_code=400, detail="Unload request body must be a JSON object."
                )
            payload = parsed

        unknown_keys = sorted(set(payload) - {"model", "force"})
        if unknown_keys:
            names = ", ".join(repr(k) for k in unknown_keys)
            raise HTTPException(
                status_code=400,
                detail=f"Unknown unload field(s): {names}. Supported fields: 'model', 'force'.",
            )

        model_name: str | None = None
        if "model" in payload:
            try:
                model_name = validate_model_name(payload["model"])
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

        force = False
        if "force" in payload:
            raw_force = payload["force"]
            if not isinstance(raw_force, bool):
                raise HTTPException(status_code=400, detail="'force' must be a boolean.")
            force = raw_force

        result = await manager.unload(model_name, force=force)
        body: dict[str, object] = {
            "unloaded": result.unloaded,
            "busy": result.busy,
            "not_loaded": result.not_loaded,
        }
        if result.busy:
            if len(result.busy) == 1:
                body["detail"] = (
                    f"Model '{result.busy[0]}' is busy. "
                    "Wait for active requests to finish or retry with force=true."
                )
            else:
                names = ", ".join(repr(n) for n in result.busy)
                body["detail"] = (
                    f"Models {names} are busy. "
                    "Wait for active requests to finish or retry with force=true."
                )
            return JSONResponse(status_code=409, content=body)
        return JSONResponse(status_code=200, content=body)

    register_control_routes(app, token=control_token, startup_error_fn=_startup_error)
    return app


async def _prune_observe_once(app: FastAPI) -> None:
    """Delete expired observe records in a worker thread, using the current config."""
    config: Config = app.state.config
    if not config.observe or config.observe_max_age_days <= 0:
        return
    try:
        removed = await asyncio.to_thread(
            prune_records, config.observe_dir, config.observe_max_age_days
        )
    except Exception as e:
        logger.warning("Observe retention pass failed: %s", e)
        return
    if removed:
        logger.info(
            "Pruned %d observe records older than %d days", removed, config.observe_max_age_days
        )


async def _observe_retention(app: FastAPI) -> None:
    """Background task: prune expired observe records periodically."""
    while True:
        await asyncio.sleep(_OBSERVE_PRUNE_SECONDS)
        await _prune_observe_once(app)


async def _config_watcher(app: FastAPI, config_path: Path) -> None:
    """Background task: reload config when the file's mtime changes."""
    mtime = _mtime(config_path)
    while True:
        await asyncio.sleep(_CONFIG_POLL_SECONDS)
        new_mtime = _mtime(config_path)
        if new_mtime != mtime:
            mtime = new_mtime
            _reload_config(app, config_path)


def _startup_error(model_name: str, error: Exception) -> HTTPException:
    """Map an ``ensure_running`` failure to a deliberate, actionable response.

    Every detail says what went wrong and what to do next. It is built only from
    fixed text, the model name, and a :class:`StartupDiagnosis` (whose stderr-derived
    values are allowlisted): exception messages and notes (backend stderr, paths,
    parser output) go to the server log only, never to the client.
    """
    # The traceback carries the exception's notes (backend stderr) exactly once.
    logger.error("Startup failed for model=%s: %s", model_name, error, exc_info=error)
    if isinstance(error, BackendStartupError) and error.diagnosis is not None:
        message = error.diagnosis.message(model_name)
        logger.error("Reported to client: %s", message)
        return HTTPException(status_code=503, detail=message)
    if isinstance(error, IncompleteModelError):
        return HTTPException(
            status_code=404,
            detail=(
                f"Model {model_name!r} is incomplete. Rerun 'drove models download' to finish "
                f"it; 'drove models info {model_name}' shows what is missing."
            ),
        )
    if isinstance(error, FileNotFoundError):
        return HTTPException(
            status_code=404,
            detail=(
                f"Model {model_name!r} not found. Run 'drove models list' to see available models."
            ),
        )
    if isinstance(error, ValueError):  # includes TOMLDecodeError and ValidationError
        return HTTPException(
            status_code=500,
            detail=(
                f"invalid model config for {model_name!r}. Fix it with "
                f"'drove models config {model_name}'; the server log names the bad key."
            ),
        )
    if isinstance(error, RuntimeError | OSError):  # OSError includes TimeoutError
        return HTTPException(
            status_code=503,
            detail=f"Model {model_name!r} failed to start. {LOG_HINT}",
        )
    return HTTPException(
        status_code=500,
        detail=(
            f"Model {model_name!r} failed to start because of an unexpected error. "
            "The server log has the traceback; please report it if it persists."
        ),
    )


def _reload_config(app: FastAPI, config_path: Path) -> None:
    """Load config from disk and apply hot-reloadable fields to the running app."""
    try:
        new_config = load_config(config_path)
    except Exception as e:
        logger.error("Failed to reload config: %s", e)
        return

    old_config: Config = app.state.config
    changed: list[str] = []
    skipped: list[str] = []

    new_dump = new_config.model_dump()
    old_dump = old_config.model_dump()

    for field, new_val in new_dump.items():
        if new_val == old_dump.get(field):
            continue
        if field in _RESTART_REQUIRED:
            skipped.append(f"{field} (restart required)")
        else:
            changed.append(f"{field}: {old_dump.get(field)!r} → {new_val!r}")

    if not changed and not skipped:
        return

    # Build updated config preserving non-reloadable fields from the old config
    merged = new_config.model_copy(update={f: old_dump[f] for f in _RESTART_REQUIRED})

    app.state.config = merged
    app.state.manager._config = merged

    if changed:
        logger.info("Config reloaded — changed: %s", "; ".join(changed))
    if skipped:
        logger.warning("Config changes ignored (restart required): %s", "; ".join(skipped))


def _setup_sighup(app: FastAPI, config_path: Path) -> None:
    """Reload config on SIGHUP (kill -HUP <pid>)."""
    loop = asyncio.get_event_loop()

    def _handler() -> None:
        logger.info("SIGHUP received — reloading config")
        _reload_config(app, config_path)

    try:
        loop.add_signal_handler(signal.SIGHUP, _handler)
    except OSError, NotImplementedError:
        pass  # Windows or environments without SIGHUP


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return 0.0


def _write_observe_record(obs_ctx: ObserveContext, observe_dir: Path) -> None:
    """Build, encode and write an observe record (runs in a worker thread)."""
    try:
        record = obs_ctx.to_record()
        save_record(observe_dir, record)
        logger.debug("Observe record saved: %s", record.id)
    except Exception as e:
        logger.warning("Failed to save observe record: %s", e)
