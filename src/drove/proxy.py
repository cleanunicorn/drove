"""FastAPI reverse proxy to llama-server."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import signal
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive

from drove.config import Config, load_config
from drove.model_store import IncompleteModelError, validate_model_name
from drove.observe import (
    MAX_BODY_BYTES,
    ObserveContext,
    content_type,
    is_binary_content_type,
    prune_records,
    save_record,
)
from drove.server_manager import ServerManager
from drove.startup_errors import (
    LOG_HINT,
    MODEL_LOST_FIELD,
    MODEL_LOST_HEADER,
    BackendStartupError,
)
from drove.stats import ProxyStats

logger = logging.getLogger(__name__)

# Poll interval for config file change detection
_CONFIG_POLL_SECONDS = 5

# Settings that cannot be changed without restarting the proxy process
_RESTART_REQUIRED = {"listen_host", "listen_port"}

# Strong references to fire-and-forget tasks so they are not garbage-collected.
_background_tasks: set[asyncio.Task[None]] = set()

# Observe records are written by worker threads; at most this many may be
# pending per app before new ones are dropped (with a warning) instead of
# piling up in memory behind a slow disk.
_OBSERVE_MAX_PENDING = 64

# How often expired observe records are pruned while serving.
_OBSERVE_PRUNE_SECONDS = 3600

# Token usage is parsed from at most the last this-many response bytes, so the
# proxy never holds a whole response in memory; usage sits at the end of a stream.
_USAGE_TAIL_BYTES = 1024 * 1024

# Header names to strip when forwarding (hop-by-hop)
_HOP_BY_HOP = frozenset(
    [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
    ]
)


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
    control_token: str | None = None,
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
            proxy_control = getattr(_app.state, "proxy_control", None)
            if proxy_control is not None:
                proxy_control.release_all(manager, stats)
            await observe_writer.drain()
            await manager.stop()
            await client.aclose()

    stats = ProxyStats()

    app = FastAPI(title="drove", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.manager = manager
    app.state.config = config
    app.state.stats = stats
    app.state.observe_writer = observe_writer

    client = httpx.AsyncClient(timeout=300.0)
    app.state.client = client  # kept here so lifespan can close it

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

    if control_token is not None:
        from drove.proxy_control import register_control_routes

        register_control_routes(app, token=control_token, startup_error_fn=_startup_error)

    @app.api_route(
        "/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
    )
    async def proxy(request: Request, path: str) -> Response:
        stats.request_started()
        claim = _Claim()
        try:
            return await _forward(request, path, claim)
        except Exception:
            raise  # _forward settled the accounting for its own failures
        except BaseException:
            # Cancellation (or another BaseException) skips _forward's Exception
            # handlers: release the claimed instance, if any, and settle once.
            if claim.model is not None:
                manager.request_finished(claim.model, claim.slot)
            stats.request_finished()
            raise

    async def _forward(request: Request, path: str, claim: _Claim) -> Response:
        requested = await _extract_model(request)
        current_config: Config = app.state.config
        used_default = requested is _ABSENT and current_config.default_model is not None
        selected = current_config.default_model if requested is _ABSENT else requested
        model_name: str | None = None
        if requested is not _ABSENT or selected is not None:
            # Validate before any lookup: a name is joined onto models_dir, so an
            # unsafe one must never reach the store, the manager or the disk.
            try:
                model_name = validate_model_name(selected)
            except ValueError as e:
                stats.request_finished()
                stats.request_error()
                raise HTTPException(status_code=400, detail=str(e)) from e

        slot: object | None = None
        if model_name is None:
            if not manager.is_running:
                stats.request_finished()
                stats.request_error()
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "No model is loaded. Specify a 'model' field in your request "
                        "or load a model first."
                    ),
                )
            # Use the first loaded model as fallback for the upstream URL, once
            # it is ready: a model still starting is waited for, never forwarded to.
            fallback = await manager.fallback_model()
            if fallback is None:
                # The only loaded model stopped or failed to start meanwhile.
                stats.request_finished()
                stats.request_error()
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "No model is loaded. Specify a 'model' field in your request "
                        "or load a model first."
                    ),
                )
            resolved_model = fallback
        else:
            resolved_model = model_name
            try:
                # claim=True atomically reserves a request slot before releasing
                # the manager lock, so a concurrent ensure_running for another
                # model cannot evict this one while we're mid-request.
                slot = await manager.ensure_running(model_name, claim=True)
            except Exception as e:
                # Whatever failed, no slot was claimed (the manager claims only
                # on return), so only the global counters need settling.
                stats.request_finished()
                stats.request_error()
                raise _startup_error(model_name, e) from e

        # For the "no model_name in body" fallback path, we still need to
        # claim a slot. request_started claims synchronously without the lock,
        # like ensure_running's fast path: every stop either removes the model
        # before this runs or re-checks under the lock that it is unclaimed.
        if model_name is None:
            slot = manager.request_started(resolved_model)
        claim.model, claim.slot = resolved_model, slot

        def abandon() -> Response:
            # The client left before the response started: release its slot and
            # drop the request. Nobody reads the status, and it is not an error.
            manager.request_finished(resolved_model, slot)
            stats.request_finished()
            return Response(status_code=_CLIENT_CLOSED_REQUEST)

        try:
            manager.record_request(resolved_model)

            headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP}
            body = await request.body()
            if await request.is_disconnected():
                # The client left while the model was starting: never forward.
                return abandon()
            if (
                used_default
                and path == "v1/audio/speech"
                and "application/json" in request.headers.get("content-type", "")
            ):
                # The bundled speech worker requires the selected model in JSON.
                # Leave malformed/non-object payloads for its normal validation.
                try:
                    speech_body = json.loads(body)
                except ValueError, UnicodeDecodeError:
                    speech_body = None
                if isinstance(speech_body, dict):
                    speech_body["model"] = resolved_model
                    body = json.dumps(speech_body).encode()
                    headers.pop("content-length", None)

            # Build observe context if observation is enabled
            obs_ctx: ObserveContext | None = None
            if current_config.observe:
                from datetime import datetime

                obs_ctx = ObserveContext(
                    timestamp=datetime.now().isoformat(timespec="seconds"),
                    model=resolved_model,
                    endpoint=path,
                    method=request.method,
                    request_headers=dict(headers),
                    # Keep only what can be stored, not a copy of a large upload.
                    request_body=body[:MAX_BODY_BYTES],
                    request_body_size=len(body),
                )

            try:
                timeout = client.timeout
                if path == "v1/audio/speech":
                    # Speech workers buffer synthesis before sending any headers.
                    timeout = httpx.Timeout(
                        connect=timeout.connect,
                        read=current_config.speech_timeout_seconds,
                        write=timeout.write,
                        pool=timeout.pool,
                    )
                upstream = client.build_request(
                    method=request.method,
                    url=f"{manager.base_url_for(resolved_model)}/{path}",
                    params=request.query_params,
                    headers=headers,
                    content=body,
                    timeout=timeout,
                )
                upstream_started = time.monotonic()
                resp = await _send_unless_disconnected(client, upstream, request.receive)
            except httpx.TransportError as e:
                # str(e) is empty for some httpx errors (e.g. ReadError);
                # include the exception class name for diagnostics.
                detail = f"Upstream error: {type(e).__name__}: {e}".rstrip(": ")
                lost = None
                if not isinstance(e, httpx.TimeoutException):
                    reason = await manager.lost_backend_message(resolved_model, slot)
                    detail = f"{reason} ({detail})"
                    lost = {MODEL_LOST_HEADER: "true"}
                raise HTTPException(status_code=502, detail=detail, headers=lost) from e
            if resp is None:
                return abandon()

            response_headers = {
                k: v for k, v in resp.headers.items() if k.lower() not in _HOP_BY_HOP
            }
            if path == "v1/chat/completions":
                length = manager.request_context_length(slot)
                if length is not None:
                    response_headers["x-drove-context-length"] = str(length)

            if obs_ctx is not None:
                obs_ctx.response_status = resp.status_code
                obs_ctx.response_headers = dict(response_headers)

            return StreamingResponse(
                content=_counting_stream(
                    resp.aiter_raw(),
                    stats,
                    manager,
                    resolved_model,
                    obs_ctx,
                    current_config.observe_dir,
                    endpoint=path,
                    response_status=resp.status_code,
                    audio_duration=resp.headers.get("x-drove-audio-seconds"),
                    upstream_started=upstream_started,
                    slot=slot,
                    observe_writer=observe_writer,
                    event_stream=content_type(dict(resp.headers)).startswith("text/event-stream"),
                ),
                status_code=resp.status_code,
                headers=response_headers,
                media_type=resp.headers.get("content-type"),
                background=None,
            )
        except Exception:
            manager.request_finished(resolved_model, slot)
            stats.request_finished()
            stats.request_error()
            raise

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


_ABSENT = object()  # the request body carries no 'model' field
_CLIENT_CLOSED_REQUEST = 499  # nginx's status for a client that left before the response


@dataclass
class _Claim:
    """The model slot a proxied request holds, once it has claimed one."""

    model: str | None = None
    slot: object | None = None


async def _extract_model(request: Request) -> object:
    """Try to read the 'model' field from the request body without consuming the stream.

    Supports JSON bodies (chat/completions) and multipart form bodies
    (OpenAI-style audio endpoints, where 'model' is a form field).  Returns
    the raw value, unvalidated (JSON null included), or ``_ABSENT`` when there
    is no such field or the body cannot be parsed.
    """
    request_type = request.headers.get("content-type", "")
    if "application/json" in request_type:
        try:
            body = await request.json()
        except Exception:
            return _ABSENT
        return body["model"] if isinstance(body, dict) and "model" in body else _ABSENT
    if "multipart/form-data" in request_type:
        try:
            # Cache the raw body first so the multipart parser consumes the
            # cached copy and the proxy can still forward the original bytes.
            await request.body()
            form = await request.form()
        except Exception:
            return _ABSENT
        return form["model"] if "model" in form else _ABSENT
    return _ABSENT


async def _send_unless_disconnected(
    client: httpx.AsyncClient, upstream: httpx.Request, receive: Receive
) -> httpx.Response | None:
    """Send *upstream*, unless the client disconnects before the response arrives.

    Races the send against the client's ``http.disconnect``; the disconnect
    wins a tie. Returns None when the client left, after cancelling the send
    and closing any response it already produced. Call only after the request
    body has been read, so the watcher can consume nothing but the disconnect.
    """
    send = asyncio.ensure_future(client.send(upstream, stream=True))
    watch = asyncio.ensure_future(_wait_for_disconnect(receive))
    handed_over = False
    try:
        await asyncio.wait((send, watch), return_when=asyncio.FIRST_COMPLETED)
        if watch.done():
            watch.result()  # re-raise a failed watcher rather than report a disconnect
            return None
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)
        response = send.result()
        handed_over = True
        return response
    finally:
        if not handed_over:
            # Disconnected, failed or cancelled (possibly mid-handoff): stop both
            # tasks and close any response nobody will read. Shielded, so a repeated
            # cancellation cannot abandon the upstream connection half-closed.
            cleanup = asyncio.ensure_future(_discard_send(send, watch))
            _background_tasks.add(cleanup)
            cleanup.add_done_callback(_background_tasks.discard)
            await asyncio.shield(cleanup)


async def _discard_send(send: asyncio.Future[httpx.Response], watch: asyncio.Future[None]) -> None:
    """Cancel a send race and close the upstream response if one arrived anyway."""
    send.cancel()
    watch.cancel()
    await asyncio.gather(send, watch, return_exceptions=True)
    if not send.cancelled() and send.exception() is None:
        await send.result().aclose()


async def _wait_for_disconnect(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


async def _counting_stream(
    raw_iter: AsyncIterator[bytes],
    stats: ProxyStats,
    manager: ServerManager,
    model_name: str,
    obs_ctx: ObserveContext | None = None,
    observe_dir: Path | None = None,
    *,
    endpoint: str = "",
    response_status: int = 200,
    audio_duration: str | None = None,
    upstream_started: float | None = None,
    slot: object | None = None,
    observe_writer: _ObserveWriter | None = None,
    event_stream: bool = False,
) -> AsyncIterator[bytes]:
    """Wrap a response stream, keeping bounded bytes for token usage and observe logging.

    Only the last _USAGE_TAIL_BYTES (non-audio) and, when observing a text
    response, the first MAX_BODY_BYTES are retained; everything else is
    forwarded and forgotten.

    When the backend dies mid-reply, an *event_stream* ends with an error event;
    any other response is cut off, so the client sees that it is incomplete.
    """
    try:
        is_audio = endpoint in {"v1/audio/transcriptions", "v1/audio/speech"}
        capture = obs_ctx is not None and not is_binary_content_type(
            content_type(obs_ctx.response_headers)
        )
        captured = bytearray()
        tail = bytearray()
        total = 0
        t_start = time.monotonic()
        t_first_chunk: float | None = None
        async for chunk in raw_iter:
            if t_first_chunk is None:
                t_first_chunk = time.monotonic()
            total += len(chunk)
            if capture and len(captured) < MAX_BODY_BYTES:
                captured += chunk[: MAX_BODY_BYTES - len(captured)]
            if not is_audio:
                tail += chunk
                if len(tail) > 2 * _USAGE_TAIL_BYTES:
                    del tail[:-_USAGE_TAIL_BYTES]
            yield chunk
        t_end = time.monotonic()
        duration = t_end - t_start
        ttft = (t_first_chunk - t_start) if t_first_chunk is not None else None
        if ttft is not None and not is_audio:
            stats.record_ttft(ttft)
        if is_audio and 200 <= response_status < 300:
            audio = stats.transcriptions if endpoint.endswith("transcriptions") else stats.speech
            audio.requests += 1
            audio.processing_seconds += t_end - (
                upstream_started if upstream_started is not None else t_start
            )
            try:
                seconds = float(audio_duration) if audio_duration is not None else 0.0
            except ValueError:
                seconds = 0.0
            if math.isfinite(seconds) and seconds >= 0:
                audio.audio_seconds += seconds
        del tail[:-_USAGE_TAIL_BYTES]
        tokens = (
            {"prompt": 0, "completion": 0, "speed": None}
            if is_audio
            else _record_usage(bytes(tail), stats, duration)
        )

        # Observe logging runs in a worker thread; the response is already sent.
        if obs_ctx is not None and observe_dir is not None and observe_writer is not None:
            obs_ctx.response_body = bytes(captured)
            obs_ctx.response_body_size = total
            obs_ctx.duration_seconds = duration
            obs_ctx.ttft_seconds = ttft
            obs_ctx.tokens_prompt = int(tokens.get("prompt") or 0)
            obs_ctx.tokens_completion = int(tokens.get("completion") or 0)
            speed = tokens.get("speed")
            obs_ctx.tokens_per_second = float(speed) if speed is not None else None
            observe_writer.submit(obs_ctx, observe_dir)
    except httpx.TransportError as e:
        stats.request_error()
        message = await manager.lost_backend_message(model_name, slot)
        if not event_stream:
            raise
        # The blank line ends any event the backend left half-written.
        error = {"message": message, "type": "server_error", "code": 502}
        if not isinstance(e, httpx.TimeoutException):  # a slow model is still alive
            error[MODEL_LOST_FIELD] = True
        yield f"\n\ndata: {json.dumps({'error': error})}\n\n".encode()
    except Exception:
        stats.request_error()
        raise
    finally:
        manager.request_finished(model_name, slot)
        stats.request_finished()


def _write_observe_record(obs_ctx: ObserveContext, observe_dir: Path) -> None:
    """Build, encode and write an observe record (runs in a worker thread)."""
    try:
        record = obs_ctx.to_record()
        save_record(observe_dir, record)
        logger.debug("Observe record saved: %s", record.id)
    except Exception as e:
        logger.warning("Failed to save observe record: %s", e)


def _extract_tokens_from_obj(data: dict[str, object], out: dict[str, int | float | None]) -> None:
    """Extract token counts and speed from a response object (usage or timings)."""
    # OpenAI-style usage
    usage = data.get("usage")
    if isinstance(usage, dict):
        out["prompt"] = usage.get("prompt_tokens", 0) or out["prompt"]
        out["completion"] = usage.get("completion_tokens", 0) or out["completion"]

    # llama.cpp timings (always present in last streaming chunk)
    timings = data.get("timings")
    if isinstance(timings, dict):
        if not out["prompt"]:
            out["prompt"] = timings.get("prompt_n", 0)
        if not out["completion"]:
            out["completion"] = timings.get("predicted_n", 0)
        if timings.get("predicted_per_second"):
            out["speed"] = timings["predicted_per_second"]


def _extract_trailing_objects(text: str, out: dict[str, int | float | None]) -> None:
    """Parse the last ``"usage"`` and ``"timings"`` objects found in a JSON fragment."""
    decoder = json.JSONDecoder()
    for key in ("usage", "timings"):
        idx = text.rfind(f'"{key}"')
        if idx < 0:
            continue
        colon = text.find(":", idx + len(key) + 2)
        if colon < 0:
            continue
        start = colon + 1
        while start < len(text) and text[start].isspace():
            start += 1
        try:
            obj, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError, ValueError:
            continue
        if isinstance(obj, dict):
            _extract_tokens_from_obj({key: obj}, out)


def _record_usage(
    body: bytes, stats: ProxyStats, duration: float = 0.0
) -> dict[str, int | float | None]:
    """Best-effort extraction of token usage from a response body.

    Returns the extracted token dict with keys: prompt, completion, speed.
    """
    text = body.decode("utf-8", errors="replace")
    tokens_out: dict[str, int | float | None] = {"prompt": 0, "completion": 0, "speed": None}

    # Non-streaming: plain JSON with a top-level "usage" field
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            _extract_tokens_from_obj(data, tokens_out)
    except json.JSONDecodeError, ValueError:
        pass

    # Streaming SSE: scan backwards for the last data: line containing usage/timings
    if not tokens_out["completion"]:
        for line in reversed(text.splitlines()):
            stripped = line.strip()
            if not stripped.startswith("data: ") or stripped == "data: [DONE]":
                continue
            try:
                data = json.loads(stripped[6:])
                if not isinstance(data, dict):
                    continue
                _extract_tokens_from_obj(data, tokens_out)
                if tokens_out["completion"]:
                    break
            except json.JSONDecodeError, ValueError:
                continue

    # A non-streaming JSON body longer than the usage tail arrives cut at the
    # front; its trailing usage/timings objects are still whole, so parse them.
    if not tokens_out["completion"]:
        _extract_trailing_objects(text, tokens_out)

    prompt_tokens = int(tokens_out["prompt"] or 0)
    completion_tokens = int(tokens_out["completion"] or 0)
    tok_per_sec = tokens_out["speed"]

    if prompt_tokens or completion_tokens:
        stats.add_tokens(prompt_tokens, completion_tokens)

    # Record speed: prefer server-reported timing, fall back to our own measurement
    if tok_per_sec and tok_per_sec > 0:
        stats.record_completion_speed(completion_tokens, completion_tokens / tok_per_sec)
    elif completion_tokens > 0 and duration > 0:
        stats.record_completion_speed(completion_tokens, duration)

    return tokens_out
