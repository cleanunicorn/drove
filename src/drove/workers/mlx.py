"""Built-in Apple Silicon MLX worker with an OpenAI-compatible text API.

Spawned by ServerManager for ``.mlx`` / ``backend = "mlx"`` models::

    python -m drove.workers.mlx --model-dir <dir> --model-name <name> --port <port>

Serves ``mlx-lm`` models directly on Apple Silicon unified memory with:
- ``GET /health`` — readiness barrier (bound only after model load completes)
- ``GET /v1/models`` — OpenAI-compatible model metadata
- ``POST /v1/chat/completions`` — streaming (SSE) and non-streaming chat,
  accepting drove's local model name without rewriting request payloads
- ``POST /v1/completions`` — streaming (SSE) and non-streaming text completion
- In-memory prefix KV-cache reuse across turns (only new tokens are prefilled)
- Optional disk prompt-cache persistence across idle shutdowns
- Optional speculative decoding with a local MLX draft model
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationStep:
    """One streamed step emitted by an MLX generation engine."""

    text: str
    prompt_tokens: int
    generation_tokens: int
    generation_tps: float = 0.0
    finish_reason: str | None = None


class MlxEngine(Protocol):
    """Minimal interface the HTTP worker needs from an MLX text engine."""

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]: ...

    def encode_text(self, prompt: str) -> list[int]: ...

    def generate_stream(
        self,
        prompt_tokens: list[int],
        *,
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        stop: list[str] | None = None,
    ) -> Iterator[GenerationStep]: ...

    def close(self) -> None: ...


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _atomic_write_json(target: Path, payload: object) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class MlxLmRuntime:
    """Apple Silicon ``mlx-lm`` runtime with prefix KV caching and speculative decoding."""

    def __init__(
        self,
        model_dir: Path,
        *,
        ctx_size: int | None = None,
        default_temp: float = 0.7,
        default_top_p: float = 1.0,
        default_top_k: int = 0,
        kv_bits: int | None = None,
        draft_model_dir: Path | None = None,
        num_draft_tokens: int = 4,
        prompt_cache_file: Path | None = None,
    ) -> None:
        try:
            self._mlx_lm = import_module("mlx_lm")
            self._cache_mod = import_module("mlx_lm.models.cache")
            self._sample_mod = import_module("mlx_lm.sample_utils")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "The 'mlx-lm' package is required for MLX models on Apple Silicon."
            ) from exc

        logger.info("Loading MLX model from %s", model_dir)
        self._model, self._tokenizer = self._mlx_lm.load(str(model_dir))
        self._draft_model: Any = None
        if draft_model_dir is not None:
            logger.info("Loading MLX draft model from %s", draft_model_dir)
            self._draft_model, _ = self._mlx_lm.load(str(draft_model_dir))

        self._ctx_size = ctx_size
        self.default_temp = default_temp
        self.default_top_p = default_top_p
        self.default_top_k = default_top_k
        self._kv_bits = kv_bits
        self._num_draft_tokens = max(1, num_draft_tokens)
        self._prompt_cache_file = prompt_cache_file

        self._cache: Any = self._new_cache()
        self._cached_tokens: list[int] = []
        self._dirty_cache = False
        self._restore_disk_cache()
        logger.info("MLX model ready")

    def _new_cache(self) -> Any:
        make_cache = getattr(self._cache_mod, "make_prompt_cache", None)
        if make_cache is None:
            return None
        if self._ctx_size is not None and self._ctx_size > 0:
            try:
                return make_cache(self._model, max_kv_size=self._ctx_size)
            except TypeError:
                return make_cache(self._model)
        return make_cache(self._model)

    def _tokens_sidecar(self) -> Path | None:
        if self._prompt_cache_file is None:
            return None
        return self._prompt_cache_file.with_name(self._prompt_cache_file.name + ".tokens.json")

    def _restore_disk_cache(self) -> None:
        sidecar = self._tokens_sidecar()
        if (
            self._prompt_cache_file is None
            or sidecar is None
            or not self._prompt_cache_file.is_file()
            or not sidecar.is_file()
        ):
            return
        load_cache = getattr(self._cache_mod, "load_prompt_cache", None)
        if load_cache is None:
            return
        try:
            tokens = json.loads(sidecar.read_text(encoding="utf-8"))
            if not isinstance(tokens, list) or not all(type(t) is int for t in tokens):
                return
            self._cache = load_cache(str(self._prompt_cache_file))
            self._cached_tokens = tokens
            logger.info("Restored MLX prompt cache (%d tokens)", len(tokens))
        except Exception as exc:
            logger.warning("Discarding unreadable MLX prompt cache: %s", exc)
            self._prompt_cache_file.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)
            self._cache = self._new_cache()
            self._cached_tokens = []

    def close(self) -> None:
        """Persist the active prompt cache to disk before shutdown."""
        sidecar = self._tokens_sidecar()
        if (
            not self._dirty_cache
            or self._prompt_cache_file is None
            or sidecar is None
            or self._cache is None
            or not self._cached_tokens
        ):
            return
        save_cache = getattr(self._cache_mod, "save_prompt_cache", None)
        if save_cache is None:
            return
        try:
            self._prompt_cache_file.parent.mkdir(parents=True, exist_ok=True)
            save_cache(str(self._prompt_cache_file), self._cache)
            _atomic_write_json(sidecar, self._cached_tokens)
            logger.info("Saved MLX prompt cache (%d tokens)", len(self._cached_tokens))
        except Exception as exc:
            logger.warning("Could not save MLX prompt cache: %s", exc)

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        if hasattr(self._tokenizer, "apply_chat_template"):
            kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
            if tools:
                try:
                    tokens = self._tokenizer.apply_chat_template(messages, tools=tools, **kwargs)
                    return [int(t) for t in tokens]
                except TypeError:
                    pass
            tokens = self._tokenizer.apply_chat_template(messages, **kwargs)
            return [int(t) for t in tokens]
        rendered = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
        return self.encode_text(rendered + "\nassistant:")

    def encode_text(self, prompt: str) -> list[int]:
        encoded = self._tokenizer.encode(prompt)
        return [int(t) for t in encoded]

    def _prepare_prefix_cache(self, prompt_tokens: list[int]) -> list[int]:
        """Reuse longest matching KV prefix; always leave >=1 token to score logits."""
        if self._cache is None or not prompt_tokens:
            return prompt_tokens
        if not self._cached_tokens:
            return prompt_tokens

        common = _common_prefix_len(self._cached_tokens, prompt_tokens)
        # Keep at least one prompt token for the forward pass.
        reusable = min(common, max(0, len(prompt_tokens) - 1))
        if reusable == 0:
            self._cache = self._new_cache()
            self._cached_tokens = []
            return prompt_tokens

        to_trim = len(self._cached_tokens) - reusable
        if to_trim > 0:
            can_trim = getattr(self._cache_mod, "can_trim_prompt_cache", None)
            trim_fn = getattr(self._cache_mod, "trim_prompt_cache", None)
            if trim_fn is None or (can_trim is not None and not can_trim(self._cache)):
                self._cache = self._new_cache()
                self._cached_tokens = []
                return prompt_tokens
            trimmed = trim_fn(self._cache, to_trim)
            if trimmed != to_trim:
                self._cache = self._new_cache()
                self._cached_tokens = []
                return prompt_tokens
            self._cached_tokens = self._cached_tokens[:reusable]

        return prompt_tokens[reusable:]

    def _make_sampler(self, temp: float, top_p: float, top_k: int) -> Any:
        make_sampler = getattr(self._sample_mod, "make_sampler", None)
        if make_sampler is None:
            return None
        try:
            return make_sampler(temp=temp, top_p=top_p, top_k=top_k)
        except TypeError:
            return make_sampler(temp=temp, top_p=top_p)

    def generate_stream(
        self,
        prompt_tokens: list[int],
        *,
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        stop: list[str] | None = None,
    ) -> Iterator[GenerationStep]:
        total_prompt = len(prompt_tokens)
        suffix_tokens = self._prepare_prefix_cache(prompt_tokens)
        sampler = self._make_sampler(temp, top_p, top_k)

        kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
        }
        if self._cache is not None:
            kwargs["prompt_cache"] = self._cache
        if sampler is not None:
            kwargs["sampler"] = sampler
        if self._kv_bits is not None and self._draft_model is None:
            kwargs["kv_bits"] = self._kv_bits
        if self._draft_model is not None and self._cache is None:
            # When draft_model is active without a pre-built cache, mlx-lm manages
            # both models' caches internally; with a cache, pass draft_model only if
            # supported by the installed mlx-lm release.
            kwargs["draft_model"] = self._draft_model
            kwargs["num_draft_tokens"] = self._num_draft_tokens

        generated_ids: list[int] = []
        accumulated = ""
        stop_list = [s for s in (stop or []) if s]
        gen_tokens = 0
        tps = 0.0
        finish_reason: str | None = None

        stream = self._mlx_lm.stream_generate(
            self._model,
            self._tokenizer,
            prompt=suffix_tokens,
            **kwargs,
        )
        for resp in stream:
            piece = str(getattr(resp, "text", ""))
            token_id = getattr(resp, "token", None)
            if isinstance(token_id, int):
                generated_ids.append(token_id)
            gen_tokens = int(getattr(resp, "generation_tokens", gen_tokens + 1))
            tps = float(getattr(resp, "generation_tps", tps))
            raw_finish = getattr(resp, "finish_reason", None)
            if isinstance(raw_finish, str):
                finish_reason = raw_finish

            if stop_list:
                candidate = accumulated + piece
                hit = next((s for s in stop_list if s in candidate), None)
                if hit is not None:
                    before = candidate.split(hit, 1)[0]
                    delta = before[len(accumulated) :]
                    if delta:
                        yield GenerationStep(
                            text=delta,
                            prompt_tokens=total_prompt,
                            generation_tokens=gen_tokens,
                            generation_tps=tps,
                        )
                    finish_reason = "stop"
                    break
                accumulated = candidate

            if piece:
                yield GenerationStep(
                    text=piece,
                    prompt_tokens=total_prompt,
                    generation_tokens=gen_tokens,
                    generation_tps=tps,
                )

        if self._cache is not None:
            self._cached_tokens = [*prompt_tokens, *generated_ids]
            self._dirty_cache = True

        yield GenerationStep(
            text="",
            prompt_tokens=total_prompt,
            generation_tokens=gen_tokens,
            generation_tps=tps,
            finish_reason=finish_reason or ("length" if gen_tokens >= max_tokens else "stop"),
        )


def _normalize_stop(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
        return raw
    raise HTTPException(status_code=400, detail="'stop' must be a string or list of strings.")


def _normalize_messages(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise HTTPException(status_code=400, detail="'messages' must be a non-empty list.")
    normalized: list[dict[str, Any]] = []
    for msg in raw:
        if not isinstance(msg, dict) or not isinstance(msg.get("role"), str):
            raise HTTPException(status_code=400, detail="Each message must have a string 'role'.")
        content = msg.get("content", "")
        if isinstance(content, list):
            # Flatten OpenAI content-part arrays into text for text-only templates.
            parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            msg = {**msg, "content": "".join(parts)}
        normalized.append(msg)
    return normalized


def create_mlx_app(
    engine: MlxEngine,
    model_name: str = "mlx",
    *,
    default_temp: float = 0.7,
    default_top_p: float = 1.0,
    default_top_k: int = 0,
) -> FastAPI:
    lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            engine.close()

    app = FastAPI(title="drove-mlx-worker", lifespan=lifespan)

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "model": model_name})

    @app.get("/v1/models")
    def models() -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": model_name,
                        "object": "model",
                        "created": 0,
                        "owned_by": "mlx",
                    }
                ],
            }
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object.")

        messages = _normalize_messages(body.get("messages"))
        tools = body.get("tools") if isinstance(body.get("tools"), list) else None
        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        if max_tokens <= 0:
            raise HTTPException(status_code=400, detail="'max_tokens' must be positive.")
        temp = (
            float(body["temperature"])
            if "temperature" in body and body["temperature"] is not None
            else default_temp
        )
        top_p = (
            float(body["top_p"]) if "top_p" in body and body["top_p"] is not None else default_top_p
        )
        top_k = (
            int(body["top_k"]) if "top_k" in body and body["top_k"] is not None else default_top_k
        )
        stop = _normalize_stop(body.get("stop"))
        resp_model = str(body.get("model") or model_name)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        prompt_tokens = engine.format_chat(messages, tools=tools)

        if not stream:
            async with lock:
                started = time.perf_counter()
                steps = await asyncio.to_thread(
                    lambda: list(
                        engine.generate_stream(
                            prompt_tokens,
                            max_tokens=max_tokens,
                            temp=temp,
                            top_p=top_p,
                            top_k=top_k,
                            stop=stop,
                        )
                    )
                )
                elapsed = max(1e-6, time.perf_counter() - started)

            text = "".join(s.text for s in steps)
            last = steps[-1] if steps else GenerationStep("", len(prompt_tokens), 0, 0.0, "stop")
            tps = last.generation_tps or (
                last.generation_tokens / elapsed if last.generation_tokens else 0.0
            )
            return JSONResponse(
                {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": resp_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": last.finish_reason or "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": last.prompt_tokens,
                        "completion_tokens": last.generation_tokens,
                        "total_tokens": last.prompt_tokens + last.generation_tokens,
                    },
                    "timings": {
                        "prompt_n": last.prompt_tokens,
                        "predicted_n": last.generation_tokens,
                        "predicted_per_second": round(tps, 2),
                    },
                }
            )

        async def event_stream() -> AsyncIterator[bytes]:
            async with lock:
                role_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resp_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(role_chunk)}\n\n".encode()

                started = time.perf_counter()
                queue: asyncio.Queue[GenerationStep | BaseException | None] = asyncio.Queue()
                loop = asyncio.get_running_loop()

                def producer() -> None:
                    try:
                        for step in engine.generate_stream(
                            prompt_tokens,
                            max_tokens=max_tokens,
                            temp=temp,
                            top_p=top_p,
                            top_k=top_k,
                            stop=stop,
                        ):
                            loop.call_soon_threadsafe(queue.put_nowait, step)
                    except BaseException as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, exc)
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, None)

                fut = loop.run_in_executor(None, producer)
                last = GenerationStep("", len(prompt_tokens), 0, 0.0, "stop")
                try:
                    while True:
                        item = await queue.get()
                        if item is None:
                            break
                        if isinstance(item, BaseException):
                            raise item
                        last = item
                        if item.text:
                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": resp_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": item.text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n".encode()
                finally:
                    await asyncio.wrap_future(fut)

                elapsed = max(1e-6, time.perf_counter() - started)
                tps = last.generation_tps or (
                    last.generation_tokens / elapsed if last.generation_tokens else 0.0
                )
                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resp_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": last.finish_reason or "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": last.prompt_tokens,
                        "completion_tokens": last.generation_tokens,
                        "total_tokens": last.prompt_tokens + last.generation_tokens,
                    },
                    "timings": {
                        "prompt_n": last.prompt_tokens,
                        "predicted_n": last.generation_tokens,
                        "predicted_per_second": round(tps, 2),
                    },
                }
                yield f"data: {json.dumps(final_chunk)}\n\n".encode()
                yield b"data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from exc
        if not isinstance(body, dict) or not isinstance(body.get("prompt"), str):
            raise HTTPException(status_code=400, detail="'prompt' must be a string.")

        prompt_tokens = engine.encode_text(body["prompt"])
        max_tokens = int(body.get("max_tokens") or 512)
        temp = (
            float(body["temperature"])
            if "temperature" in body and body["temperature"] is not None
            else default_temp
        )
        top_p = (
            float(body["top_p"]) if "top_p" in body and body["top_p"] is not None else default_top_p
        )
        top_k = (
            int(body["top_k"]) if "top_k" in body and body["top_k"] is not None else default_top_k
        )
        stop = _normalize_stop(body.get("stop"))
        resp_model = str(body.get("model") or model_name)

        async with lock:
            steps = await asyncio.to_thread(
                lambda: list(
                    engine.generate_stream(
                        prompt_tokens,
                        max_tokens=max_tokens,
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                        stop=stop,
                    )
                )
            )
        text = "".join(s.text for s in steps)
        last = steps[-1] if steps else GenerationStep("", len(prompt_tokens), 0, 0.0, "stop")
        return JSONResponse(
            {
                "id": f"cmpl-{uuid.uuid4().hex[:24]}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": resp_model,
                "choices": [
                    {
                        "index": 0,
                        "text": text,
                        "finish_reason": last.finish_reason or "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": last.prompt_tokens,
                    "completion_tokens": last.generation_tokens,
                    "total_tokens": last.prompt_tokens + last.generation_tokens,
                },
            }
        )

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m drove.workers.mlx",
        description="drove Apple Silicon MLX text worker (mlx-lm).",
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ctx-size", type=int, default=None)
    parser.add_argument("--temp", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--kv-bits", type=int, default=None)
    parser.add_argument("--draft-model-dir", type=Path, default=None)
    parser.add_argument("--num-draft-tokens", type=int, default=4)
    parser.add_argument("--prompt-cache-file", type=Path, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    engine = MlxLmRuntime(
        args.model_dir,
        ctx_size=args.ctx_size,
        default_temp=args.temp,
        default_top_p=args.top_p,
        default_top_k=args.top_k,
        kv_bits=args.kv_bits,
        draft_model_dir=args.draft_model_dir,
        num_draft_tokens=args.num_draft_tokens,
        prompt_cache_file=args.prompt_cache_file,
    )
    app = create_mlx_app(
        engine,
        model_name=args.model_name,
        default_temp=args.temp,
        default_top_p=args.top_p,
        default_top_k=args.top_k,
    )

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
