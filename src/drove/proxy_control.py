"""Private control-plane endpoints for the opt-in Go streaming proxy.

Python remains the sole owner of ServerManager (backend subprocesses, LRU
eviction, idle unload, prompt cache), ProxyStats, config hot-reload, and
ObserveWriter. The Go proxy talks to these endpoints over a private 0600 Unix
domain socket authenticated with a per-launch token.
"""

from __future__ import annotations

import base64
import hmac
import logging
import math
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from drove.config import Config
from drove.model_store import validate_model_name
from drove.observe import MAX_BODY_BYTES, ObserveContext
from drove.server_manager import ServerManager
from drove.stats import ProxyStats

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
PROXY_TOKEN_HEADER = "x-drove-proxy-token"


class ProxyControlState:
    """Tracks active Go proxy claims so every slot is released exactly once."""

    def __init__(self) -> None:
        self._active: dict[str, tuple[str, object]] = {}
        self._pending: set[str] = set()
        self._cancelled_while_pending: set[str] = set()

    @property
    def active_count(self) -> int:
        return len(self._active)

    def mark_pending(self, claim_id: str) -> bool:
        """Reserve *claim_id* while startup is in progress; False if already in use."""
        if claim_id in self._active or claim_id in self._pending:
            return False
        self._pending.add(claim_id)
        return True

    def activate(self, claim_id: str, model: str, slot: object) -> bool:
        """Register an acquired slot.

        Returns False if a release already arrived while startup was pending
        (caller must immediately release the slot).
        """
        self._pending.discard(claim_id)
        if claim_id in self._cancelled_while_pending:
            self._cancelled_while_pending.discard(claim_id)
            return False
        self._active[claim_id] = (model, slot)
        return True

    def finish_pending_without_slot(self, claim_id: str) -> None:
        self._pending.discard(claim_id)
        self._cancelled_while_pending.discard(claim_id)

    def pop_active(self, claim_id: str) -> tuple[str, object] | None:
        """Pop an active claim, or mark a pending claim as cancelled."""
        entry = self._active.pop(claim_id, None)
        if entry is not None:
            return entry
        if claim_id in self._pending:
            self._cancelled_while_pending.add(claim_id)
        return None

    def release_all(self, manager: ServerManager, stats: ProxyStats) -> int:
        """Release every active claim (used if the Go proxy process exits unexpectedly)."""
        self._cancelled_while_pending.update(self._pending)
        items = list(self._active.items())
        self._active.clear()
        for _claim_id, (model, slot) in items:
            manager.request_finished(model, slot)
            stats.request_finished()
        return len(items)


def _verify_token(request: Request, expected: str) -> None:
    provided = request.headers.get(PROXY_TOKEN_HEADER, "")
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Unauthorized control request.")


def register_control_routes(
    app: FastAPI,
    *,
    token: str,
    startup_error_fn: Any,
) -> ProxyControlState:
    """Mount private /internal/v1/claim and /internal/v1/release routes on *app*."""
    state = ProxyControlState()
    app.state.proxy_control = state

    @app.post("/internal/v1/claim")
    async def internal_claim(request: Request) -> JSONResponse:
        _verify_token(request, token)
        try:
            payload = await request.json()
        except Exception as e:
            raise HTTPException(status_code=400, detail="Invalid JSON claim payload.") from e
        if not isinstance(payload, dict) or payload.get("version") != PROTOCOL_VERSION:
            raise HTTPException(status_code=400, detail="Unsupported control protocol version.")

        claim_id = payload.get("claim_id")
        if not isinstance(claim_id, str) or not claim_id:
            raise HTTPException(status_code=400, detail="Missing claim_id.")

        model_present = bool(payload.get("model_present", False))
        requested = payload.get("model") if model_present else None

        manager: ServerManager = app.state.manager
        stats: ProxyStats = app.state.stats
        current_config: Config = app.state.config

        if not state.mark_pending(claim_id):
            raise HTTPException(status_code=409, detail="Duplicate active claim_id.")
        stats.request_started()

        used_default = (not model_present) and (current_config.default_model is not None)
        selected = current_config.default_model if not model_present else requested

        model_name: str | None = None
        if model_present or selected is not None:
            try:
                model_name = validate_model_name(selected)
            except ValueError as e:
                state.finish_pending_without_slot(claim_id)
                stats.request_finished()
                stats.request_error()
                raise HTTPException(status_code=400, detail=str(e)) from e

        slot: object | None = None
        resolved_model: str
        try:
            if model_name is None:
                if not manager.is_running:
                    state.finish_pending_without_slot(claim_id)
                    stats.request_finished()
                    stats.request_error()
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "No model is loaded. Specify a 'model' field in your request "
                            "or load a model first."
                        ),
                    )
                fallback = await manager.fallback_model()
                if fallback is None:
                    state.finish_pending_without_slot(claim_id)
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
                slot = manager.request_started(resolved_model)
            else:
                resolved_model = model_name
                try:
                    slot = await manager.ensure_running(model_name, claim=True)
                except Exception as e:
                    state.finish_pending_without_slot(claim_id)
                    stats.request_finished()
                    stats.request_error()
                    raise startup_error_fn(model_name, e) from e
        except HTTPException:
            raise
        except BaseException:
            state.finish_pending_without_slot(claim_id)
            stats.request_finished()
            raise

        if not state.activate(claim_id, resolved_model, slot):
            # Release already arrived while we were waiting on ensure_running.
            manager.request_finished(resolved_model, slot)
            stats.request_finished()
            return JSONResponse(status_code=499, content={"detail": "Claim cancelled."})

        manager.record_request(resolved_model)
        context_length = manager.request_context_length(slot)

        return JSONResponse(
            {
                "version": PROTOCOL_VERSION,
                "claim_id": claim_id,
                "model": resolved_model,
                "used_default": used_default,
                "upstream_url": manager.base_url_for(resolved_model),
                "context_length": context_length,
                "speech_timeout_seconds": current_config.speech_timeout_seconds,
                "observe": current_config.observe,
            }
        )

    @app.post("/internal/v1/release")
    async def internal_release(request: Request) -> JSONResponse:
        _verify_token(request, token)
        try:
            payload = await request.json()
        except Exception as e:
            raise HTTPException(status_code=400, detail="Invalid JSON release payload.") from e
        if not isinstance(payload, dict) or payload.get("version") != PROTOCOL_VERSION:
            raise HTTPException(status_code=400, detail="Unsupported control protocol version.")

        claim_id = payload.get("claim_id")
        if not isinstance(claim_id, str) or not claim_id:
            raise HTTPException(status_code=400, detail="Missing claim_id.")

        manager: ServerManager = app.state.manager
        stats: ProxyStats = app.state.stats
        current_config: Config = app.state.config
        observe_writer = app.state.observe_writer

        entry = state.pop_active(claim_id)
        if entry is None:
            return JSONResponse({"released": False})

        resolved_model, slot = entry
        abandoned = bool(payload.get("abandoned", False))
        is_error = bool(payload.get("error", False))

        released: dict[str, Any] = {"released": True}
        try:
            if is_error and not abandoned:
                stats.request_error()
                released["message"] = await manager.lost_backend_message(resolved_model, slot)
            elif not abandoned:
                _record_completed_metrics(
                    payload, resolved_model, stats, current_config, observe_writer
                )
        finally:
            manager.request_finished(resolved_model, slot)
            stats.request_finished()

        return JSONResponse(released)

    return state


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, int | float) and math.isfinite(value):
        return float(value)
    return default


def _record_completed_metrics(
    payload: dict[str, Any],
    resolved_model: str,
    stats: ProxyStats,
    current_config: Config,
    observe_writer: Any,
) -> None:
    endpoint = str(payload.get("endpoint") or "")
    method = str(payload.get("method") or "POST")
    response_status = _safe_int(payload.get("response_status"))
    duration = max(0.0, _safe_float(payload.get("duration_seconds")))
    upstream_duration = max(0.0, _safe_float(payload.get("upstream_duration_seconds"), duration))
    is_audio = endpoint in {"v1/audio/transcriptions", "v1/audio/speech"}

    ttft_raw = payload.get("ttft_seconds")
    ttft = (
        float(ttft_raw)
        if not isinstance(ttft_raw, bool)
        and isinstance(ttft_raw, int | float)
        and math.isfinite(ttft_raw)
        and ttft_raw >= 0
        else None
    )
    if ttft is not None and not is_audio:
        stats.record_ttft(ttft)

    if is_audio and 200 <= response_status < 300:
        audio = stats.transcriptions if endpoint.endswith("transcriptions") else stats.speech
        audio.requests += 1
        audio.processing_seconds += upstream_duration
        audio_sec = payload.get("audio_seconds")
        if (
            not isinstance(audio_sec, bool)
            and isinstance(audio_sec, int | float)
            and math.isfinite(audio_sec)
            and audio_sec >= 0
        ):
            audio.audio_seconds += float(audio_sec)

    prompt_tokens = max(0, _safe_int(payload.get("prompt_tokens")))
    completion_tokens = max(0, _safe_int(payload.get("completion_tokens")))
    speed_raw = payload.get("tokens_per_second")
    speed = (
        float(speed_raw)
        if not isinstance(speed_raw, bool)
        and isinstance(speed_raw, int | float)
        and math.isfinite(speed_raw)
        and speed_raw > 0
        else None
    )

    if not is_audio:
        if prompt_tokens or completion_tokens:
            stats.add_tokens(prompt_tokens, completion_tokens)
        if speed is not None and completion_tokens > 0:
            stats.record_completion_speed(completion_tokens, completion_tokens / speed)
        elif completion_tokens > 0 and duration > 0:
            stats.record_completion_speed(completion_tokens, duration)

    obs_raw = payload.get("observe")
    if isinstance(obs_raw, dict) and current_config.observe and observe_writer is not None:
        try:
            req_bytes = base64.b64decode(str(obs_raw.get("request_body_b64") or ""))[
                :MAX_BODY_BYTES
            ]
            resp_bytes = base64.b64decode(str(obs_raw.get("response_body_b64") or ""))[
                :MAX_BODY_BYTES
            ]
        except Exception:
            req_bytes = b""
            resp_bytes = b""

        obs_ctx = ObserveContext(
            timestamp=str(obs_raw.get("timestamp") or ""),
            model=resolved_model,
            endpoint=endpoint,
            method=method,
            request_headers=_string_dict(obs_raw.get("request_headers")),
            request_body=req_bytes,
            request_body_size=_safe_int(obs_raw.get("request_body_size"), len(req_bytes)),
            response_status=response_status,
            response_headers=_string_dict(obs_raw.get("response_headers")),
            response_body=resp_bytes,
            response_body_size=_safe_int(obs_raw.get("response_body_size"), len(resp_bytes)),
            ttft_seconds=ttft,
            duration_seconds=duration,
            tokens_prompt=prompt_tokens,
            tokens_completion=completion_tokens,
            tokens_per_second=speed,
        )
        observe_writer.submit(obs_ctx, current_config.observe_dir)


def _string_dict(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items()}
