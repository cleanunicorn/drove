"""Built-in Apple Silicon MLX worker with an OpenAI-compatible text API.

Spawned by ServerManager for ``.mlx`` / ``backend = "mlx"`` models::

    python -m drove.workers.mlx_worker --model-dir <dir> --model-name <name> --port <port>

When ``mlx-lm`` is not installed in drove's environment the file is run as a
standalone script under ``uv run``, so it imports only the standard library,
FastAPI/Starlette and anyio — never ``drove`` itself. (It is deliberately not
named ``mlx.py``: as a script its directory is ``sys.path[0]`` and that name
would shadow the ``mlx`` package.)

Serves ``mlx-lm`` models directly on Apple Silicon unified memory with:
- ``GET /health`` — readiness barrier (bound only after model load completes)
- ``GET /v1/models`` — OpenAI-compatible model metadata
- ``POST /v1/chat/completions`` — streaming (SSE) and non-streaming chat,
  accepting drove's local model name without rewriting request payloads
- ``POST /v1/completions`` — streaming (SSE) and non-streaming text completion
- In-memory prefix KV-cache reuse across turns (only new tokens are prefilled)
- Optional disk prompt-cache persistence across idle shutdowns
- Optional speculative decoding with a local MLX draft model

Text only: tool calls are not parsed and image/audio content parts are rejected.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import threading
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

logger = logging.getLogger(__name__)

# Upper bound for ``max_tokens`` when the model has no configured ``ctx_size``.
MAX_TOKENS_CAP = 32768
DEFAULT_CHAT_MAX_TOKENS = 4096
DEFAULT_COMPLETION_MAX_TOKENS = 512
# Safetensors metadata key holding the token ids the saved prompt cache covers.
CACHE_TOKENS_KEY = "drove_cached_tokens"
CACHE_MODEL_KEY = "drove_model_fingerprint"
_CHECKPOINT_SUFFIXES = {".safetensors", ".json", ".model", ".tiktoken", ".txt", ".jinja", ".py"}

Choice = dict[str, Any]


@dataclass(frozen=True)
class GenerationStep:
    """One streamed step emitted by an MLX generation engine."""

    text: str
    prompt_tokens: int
    generation_tokens: int
    generation_tps: float = 0.0
    finish_reason: str | None = None


@dataclass(frozen=True)
class SamplingParams:
    """Validated per-request generation settings."""

    max_tokens: int
    temp: float
    top_p: float
    top_k: int
    stop: list[str] | None


class MlxEngine(Protocol):
    """Minimal interface the HTTP worker needs from an MLX text engine.

    ``format_chat`` raises ``ValueError`` for prompts the chat template rejects.
    ``generate_stream`` must check ``cancel`` between steps and stop once it is set.
    """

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
        cancel: threading.Event | None = None,
    ) -> Iterator[GenerationStep]: ...

    def close(self) -> None: ...


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _earliest_stop(text: str, stops: list[str]) -> int | None:
    """Index of the earliest occurrence of any stop string in ``text``."""
    hits = [idx for idx in (text.find(s) for s in stops) if idx >= 0]
    return min(hits) if hits else None


def _stop_holdback(text: str, stops: list[str]) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of a stop string."""
    longest = 0
    for stop in stops:
        for size in range(min(len(stop) - 1, len(text)), longest, -1):
            if text.endswith(stop[:size]):
                longest = size
                break
    return longest


def _cache_offset(half: list[Any]) -> int | None:
    """Tokens held by a KV-cache list, or ``None`` when its entries expose no offset."""
    offsets = [o for o in (getattr(c, "offset", None) for c in half) if type(o) is int]
    return min(offsets) if offsets else None


def _decode_cached_tokens(raw: object) -> list[int] | None:
    if not isinstance(raw, str):
        return None
    try:
        tokens = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(tokens, list) or not tokens or not all(type(t) is int for t in tokens):
        return None
    return tokens


def _checkpoint_files(model_dir: Path, cache_path: Path) -> list[tuple[object, ...]]:
    """Identify local weights and tokenizer/config files without reading the full weights."""
    files: list[tuple[object, ...]] = []
    for path in sorted(model_dir.iterdir()):
        if path.name.startswith(".") or path.suffix not in _CHECKPOINT_SUFFIXES:
            continue
        if not path.is_file() or path.resolve() == cache_path:
            continue
        stat = path.stat()
        files.append(
            (path.name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        )
    return files


def _is_template_error(exc: BaseException) -> bool:
    # jinja2 ships with mlx-lm's transformers dependency, not with drove, so
    # match by module rather than importing it.
    return type(exc).__module__.split(".", 1)[0] == "jinja2"


class MlxLmRuntime:
    """Apple Silicon ``mlx-lm`` runtime with prefix KV caching and speculative decoding.

    ``_cached_tokens`` always describes exactly what ``_cache`` holds; an empty
    list means the contents are unknown and the next request starts from a
    fresh cache.
    """

    def __init__(
        self,
        model_dir: Path,
        *,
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

        if kv_bits is not None and draft_model_dir is not None:
            # mlx-lm quantizes a sliced copy of the speculative prompt cache.
            logger.warning(
                "Ignoring kv_bits=%d: KV-cache quantization is disabled with a draft model",
                kv_bits,
            )
            kv_bits = None
        self._kv_bits = kv_bits
        self._cache_fingerprint: str | None = None
        if prompt_cache_file is not None:
            try:
                cache_path = prompt_cache_file.resolve()
                checkpoints = [
                    (str(path.resolve()), _checkpoint_files(path, cache_path))
                    for path in (model_dir, draft_model_dir)
                    if path is not None
                ]
                manifest = [checkpoints, kv_bits, getattr(self._mlx_lm, "__version__", None)]
                self._cache_fingerprint = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
            except OSError as exc:
                logger.warning("Could not identify model files for disk prompt caching: %s", exc)

        logger.info("Loading MLX model from %s", model_dir)
        self._model, self._tokenizer = self._mlx_lm.load(str(model_dir))
        self._draft_model: Any = None
        if draft_model_dir is not None:
            logger.info("Loading MLX draft model from %s", draft_model_dir)
            self._draft_model, _ = self._mlx_lm.load(str(draft_model_dir))

        self.default_temp = default_temp
        self.default_top_p = default_top_p
        self.default_top_k = default_top_k
        self._num_draft_tokens = max(1, num_draft_tokens)
        self._prompt_cache_file = prompt_cache_file

        self._main_cache_len = 0
        self._cache: list[Any] | None = self._new_cache()
        self._cached_tokens: list[int] = []
        self._dirty_cache = False
        self._restore_disk_cache()
        logger.info("MLX model ready")

    # ── Prompt (KV) cache bookkeeping ─────────────────────────────────────────

    def _new_cache(self) -> list[Any] | None:
        """A plain, unbounded cache; with a draft model, main layers then draft layers.

        ``ctx_size`` is enforced per request, never by a rotating (sliding-window)
        cache, which cannot be quantized and would silently drop context.
        """
        make_cache = getattr(self._cache_mod, "make_prompt_cache", None)
        if make_cache is None:
            return None
        cache = list(make_cache(self._model))
        self._main_cache_len = len(cache)
        if self._draft_model is not None:
            cache.extend(make_cache(self._draft_model))
        return cache

    def _reset_cache(self) -> None:
        self._cache = self._new_cache()
        self._cached_tokens = []

    def _cache_halves(self) -> list[list[Any]]:
        """The main-model cache and (with speculative decoding) the draft cache."""
        if not self._cache:
            return []
        if self._draft_model is None:
            return [self._cache]
        halves = [self._cache[: self._main_cache_len], self._cache[self._main_cache_len :]]
        return [half for half in halves if half]

    def _trim_half(self, half: list[Any], num_tokens: int) -> bool:
        can_trim = getattr(self._cache_mod, "can_trim_prompt_cache", None)
        trim_fn = getattr(self._cache_mod, "trim_prompt_cache", None)
        if trim_fn is None or (can_trim is not None and not can_trim(half)):
            return False
        return bool(trim_fn(half, num_tokens) == num_tokens)

    def _record_cache(self, tokens: list[int]) -> None:
        """Set ``_cached_tokens`` to the prefix of ``tokens`` every cache half holds.

        The speculative decoder may leave the last sampled token unprocessed, or
        the draft half a token behind, so trust the caches' own offsets and trim
        the longer half to match.
        """
        halves = self._cache_halves()
        keep = len(tokens)
        for half in halves:
            offset = _cache_offset(half)
            if offset is not None:
                keep = min(keep, offset)
        for half in halves:
            offset = _cache_offset(half)
            if offset is not None and offset > keep and not self._trim_half(half, offset - keep):
                self._reset_cache()
                return
        self._cached_tokens = tokens[:keep]

    def _restore_disk_cache(self) -> None:
        path = self._prompt_cache_file
        load_cache = getattr(self._cache_mod, "load_prompt_cache", None)
        if (
            path is None
            or self._cache_fingerprint is None
            or load_cache is None
            or self._cache is None
            or not path.is_file()
        ):
            return
        try:
            cache, metadata = load_cache(str(path), return_metadata=True)
            if (
                not isinstance(metadata, dict)
                or metadata.get(CACHE_MODEL_KEY) != self._cache_fingerprint
            ):
                raise ValueError("it was saved for different model weights or cache settings")
            tokens = _decode_cached_tokens(metadata.get(CACHE_TOKENS_KEY))
            if tokens is None:
                raise ValueError("it carries no token record")
            if len(cache) != len(self._cache):
                raise ValueError("its layout does not match the loaded model(s)")
            self._cache = list(cache)
            self._record_cache(tokens)
            logger.info("Restored MLX prompt cache (%d tokens)", len(self._cached_tokens))
        except Exception as exc:
            logger.warning("Discarding unusable MLX prompt cache: %s", exc)
            path.unlink(missing_ok=True)
            self._reset_cache()

    def close(self) -> None:
        """Persist the prompt cache, with the tokens it covers in its metadata, atomically."""
        path = self._prompt_cache_file
        save_cache = getattr(self._cache_mod, "save_prompt_cache", None)
        if (
            not self._dirty_cache
            or path is None
            or self._cache_fingerprint is None
            or save_cache is None
            or self._cache is None
            or not self._cached_tokens
        ):
            return
        # mlx appends ".safetensors" to names lacking it, so the temp name keeps it.
        tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.safetensors")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            save_cache(
                str(tmp),
                self._cache,
                {
                    CACHE_MODEL_KEY: self._cache_fingerprint,
                    CACHE_TOKENS_KEY: json.dumps(self._cached_tokens),
                },
            )
            os.replace(tmp, path)
            logger.info("Saved MLX prompt cache (%d tokens)", len(self._cached_tokens))
        except Exception as exc:
            logger.warning("Could not save MLX prompt cache: %s", exc)
        finally:
            tmp.unlink(missing_ok=True)

    # ── Tokenization ──────────────────────────────────────────────────────────

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Render and tokenize a chat; template failures surface as ``ValueError``."""
        try:
            return self._apply_chat_template(messages, tools)
        except ValueError:
            raise
        except Exception as exc:
            if _is_template_error(exc):
                raise ValueError(f"Chat template error: {exc}") from exc
            raise

    def _apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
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

    # ── Generation ────────────────────────────────────────────────────────────

    def _prepare_prefix_cache(self, prompt_tokens: list[int]) -> list[int]:
        """Reuse longest matching KV prefix; always leave >=1 token to score logits."""
        if self._cache is None or not prompt_tokens:
            return prompt_tokens
        if not self._cached_tokens:
            # Unknown contents (first request or an aborted generation): start clean.
            self._reset_cache()
            return prompt_tokens

        common = _common_prefix_len(self._cached_tokens, prompt_tokens)
        # Keep at least one prompt token for the forward pass.
        reusable = min(common, max(0, len(prompt_tokens) - 1))
        if reusable == 0:
            self._reset_cache()
            return prompt_tokens

        to_trim = len(self._cached_tokens) - reusable
        if to_trim > 0 and not all(self._trim_half(half, to_trim) for half in self._cache_halves()):
            self._reset_cache()
            return prompt_tokens
        self._cached_tokens = self._cached_tokens[:reusable]
        return prompt_tokens[reusable:]

    def _make_sampler(self, temp: float, top_p: float, top_k: int) -> Any:
        make_sampler = getattr(self._sample_mod, "make_sampler", None)
        if make_sampler is None:
            return None
        vocab_size = getattr(self._tokenizer, "vocab_size", None)
        if type(vocab_size) is int and top_k >= vocab_size:
            # mlx-lm raises mid-generation for top_k >= vocab; keeping every token
            # is what such a top_k means anyway.
            top_k = 0
        try:
            return make_sampler(temp=temp, top_p=top_p, top_k=top_k)
        except TypeError:
            return make_sampler(temp=temp, top_p=top_p)

    def _generation_kwargs(self, max_tokens: int, temp: float, top_p: float, top_k: int) -> Any:
        kwargs: dict[str, Any] = {"max_tokens": max_tokens}
        if self._cache is not None:
            kwargs["prompt_cache"] = self._cache
        sampler = self._make_sampler(temp, top_p, top_k)
        if sampler is not None:
            kwargs["sampler"] = sampler
        if self._kv_bits is not None:
            kwargs["kv_bits"] = self._kv_bits
        if self._draft_model is not None:
            # mlx-lm splits ``prompt_cache`` into main and draft halves itself.
            kwargs["draft_model"] = self._draft_model
            kwargs["num_draft_tokens"] = self._num_draft_tokens
        return kwargs

    def generate_stream(
        self,
        prompt_tokens: list[int],
        *,
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        stop: list[str] | None = None,
        cancel: threading.Event | None = None,
    ) -> Iterator[GenerationStep]:
        total_prompt = len(prompt_tokens)
        stop_list = [s for s in (stop or []) if s]
        generated_ids: list[int] = []
        gen_tokens = 0
        tps = 0.0
        finish_reason: str | None = None

        def step(text: str) -> GenerationStep:
            return GenerationStep(text, total_prompt, gen_tokens, tps)

        try:
            suffix_tokens = self._prepare_prefix_cache(prompt_tokens)
            # Until generation finishes cleanly the cache contents are unknown.
            self._cached_tokens = []
            kwargs = self._generation_kwargs(max_tokens, temp, top_p, top_k)

            pending = ""
            interrupted = False
            stream = self._mlx_lm.stream_generate(
                self._model, self._tokenizer, prompt=suffix_tokens, **kwargs
            )
            try:
                for resp in stream:
                    token_id = getattr(resp, "token", None)
                    if isinstance(token_id, int):
                        generated_ids.append(token_id)
                    gen_tokens = int(getattr(resp, "generation_tokens", gen_tokens + 1))
                    tps = float(getattr(resp, "generation_tps", tps))
                    raw_finish = getattr(resp, "finish_reason", None)
                    if isinstance(raw_finish, str):
                        finish_reason = raw_finish
                    if cancel is not None and cancel.is_set():
                        interrupted, finish_reason = True, "stop"
                        break

                    # Never stream text that could still turn into a stop string.
                    text = pending + str(getattr(resp, "text", ""))
                    cut = _earliest_stop(text, stop_list) if stop_list else None
                    if cut is not None:
                        text, pending = text[:cut], ""
                        interrupted, finish_reason = True, "stop"
                    else:
                        hold = _stop_holdback(text, stop_list) if stop_list else 0
                        text, pending = text[: len(text) - hold], text[len(text) - hold :]
                    if text:
                        yield step(text)
                    if interrupted:
                        break
            finally:
                # Closing runs mlx-lm's own cleanup (the speculative cache rewind).
                close_stream = getattr(stream, "close", None)
                if callable(close_stream):
                    close_stream()

            if pending and not interrupted:
                yield step(pending)
            self._record_cache([*prompt_tokens, *generated_ids])
            self._dirty_cache = self._dirty_cache or bool(self._cached_tokens)
        except BaseException:
            # The cache may hold a partial forward pass that no token list describes.
            self._reset_cache()
            raise

        yield GenerationStep(
            text="",
            prompt_tokens=total_prompt,
            generation_tokens=gen_tokens,
            generation_tps=tps,
            finish_reason=finish_reason or ("length" if gen_tokens >= max_tokens else "stop"),
        )


# ── Request validation ────────────────────────────────────────────────────────


def _bad_request(detail: str) -> HTTPException:
    return HTTPException(status_code=400, detail=detail)


def _number_field(body: dict[str, Any], key: str) -> float | None:
    value = body.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _bad_request(f"'{key}' must be a number.")
    try:
        number = float(value)
    except OverflowError:
        raise _bad_request(f"'{key}' is out of range.") from None
    if not math.isfinite(number):
        raise _bad_request(f"'{key}' must be a finite number.")
    return number


def _int_field(body: dict[str, Any], key: str) -> int | None:
    value = _number_field(body, key)
    if value is None:
        return None
    if not value.is_integer():
        raise _bad_request(f"'{key}' must be an integer.")
    return int(value)


def _requested_max_tokens(body: dict[str, Any], keys: tuple[str, ...], cap: int) -> int | None:
    for key in keys:
        value = _int_field(body, key)
        if value is None:
            continue
        if not 1 <= value <= cap:
            raise _bad_request(f"'{key}' must be an integer between 1 and {cap}.")
        return value
    return None


def _resolve_max_tokens(
    requested: int | None, default: int, prompt_len: int, ctx_size: int | None
) -> int:
    """Fit the generation budget into the context window.

    An explicit ``max_tokens`` that would overflow ``ctx_size`` is rejected; the
    default budget is clamped to the room left after the prompt instead.
    """
    if ctx_size is None:
        return requested if requested is not None else default
    available = ctx_size - prompt_len
    if available < 1:
        raise _bad_request(
            f"The prompt is {prompt_len} tokens, which fills the model's context size "
            f"({ctx_size} tokens)."
        )
    if requested is None:
        return min(default, available)
    if requested > available:
        raise _bad_request(
            f"The prompt ({prompt_len} tokens) plus max_tokens ({requested}) exceeds the "
            f"model's context size ({ctx_size} tokens)."
        )
    return requested


def _normalize_stop(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
        return raw
    raise _bad_request("'stop' must be a string or list of strings.")


def _normalize_messages(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise _bad_request("'messages' must be a non-empty list.")
    normalized: list[dict[str, Any]] = []
    for msg in raw:
        if not isinstance(msg, dict) or not isinstance(msg.get("role"), str):
            raise _bad_request("Each message must have a string 'role'.")
        content = msg.get("content", "")
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                part_type = part.get("type") if isinstance(part, dict) else None
                if not isinstance(part, dict) or part_type != "text":
                    raise _bad_request(
                        "This MLX model accepts text only; content part type "
                        f"'{part_type}' is not supported."
                    )
                parts.append(str(part.get("text", "")))
            msg = {**msg, "content": "".join(parts)}
        normalized.append(msg)
    return normalized


async def _read_json_object(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError as exc:
        raise _bad_request("Request body must be valid JSON.") from exc
    if not isinstance(body, dict):
        raise _bad_request("Request body must be a JSON object.")
    return body


async def _tokenize(lock: asyncio.Lock, fn: Callable[[], list[int]]) -> list[int]:
    """Tokenize off the event loop, one request at a time; template rejections are HTTP 400."""
    try:
        async with lock:
            return await asyncio.to_thread(fn)
    except ValueError as exc:
        raise _bad_request(str(exc) or "The prompt could not be rendered.") from exc


# ── Generation driver shared by every endpoint ────────────────────────────────


async def stream_generation(
    engine: MlxEngine,
    lock: asyncio.Lock,
    prompt_tokens: list[int],
    params: SamplingParams,
) -> AsyncGenerator[GenerationStep]:
    """Run one generation in a worker thread, holding ``lock`` until it has finished.

    The engine owns a single KV cache, so the lock must never be released while
    the producer thread is still inside ``generate_stream``. When the consumer
    goes away (cancellation or ``aclose``), the cancel flag stops the producer at
    its next step and the wait for it is shielded from repeated cancellation.
    """
    async with lock:
        cancel = threading.Event()
        queue: asyncio.Queue[GenerationStep | BaseException | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def put(item: GenerationStep | BaseException | None) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def producer() -> None:
            try:
                for item in engine.generate_stream(
                    prompt_tokens,
                    max_tokens=params.max_tokens,
                    temp=params.temp,
                    top_p=params.top_p,
                    top_k=params.top_k,
                    stop=params.stop,
                    cancel=cancel,
                ):
                    put(item)
            except BaseException as exc:
                put(exc)
            finally:
                put(None)

        fut = loop.run_in_executor(None, producer)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            cancel.set()
            with anyio.CancelScope(shield=True):
                await asyncio.wrap_future(fut)


class _GenerationStreamingResponse(StreamingResponse):
    """Always closes the body generator, so a disconnect stops generation at once.

    Starlette leaves the body generator suspended when ``send`` fails on a
    disconnected client; closing it here runs its cleanup within the request.
    """

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                with anyio.CancelScope(shield=True):
                    await aclose()


def _sse(payload: object) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


def _usage(last: GenerationStep) -> dict[str, int]:
    return {
        "prompt_tokens": last.prompt_tokens,
        "completion_tokens": last.generation_tokens,
        "total_tokens": last.prompt_tokens + last.generation_tokens,
    }


def _timings(last: GenerationStep, elapsed: float) -> dict[str, float | int]:
    tps = last.generation_tps or (
        last.generation_tokens / max(1e-6, elapsed) if last.generation_tokens else 0.0
    )
    return {
        "prompt_n": last.prompt_tokens,
        "predicted_n": last.generation_tokens,
        "predicted_per_second": round(tps, 2),
    }


def create_mlx_app(
    engine: MlxEngine,
    model_name: str = "mlx",
    *,
    ctx_size: int | None = None,
    default_temp: float = 0.7,
    default_top_p: float = 1.0,
    default_top_k: int = 0,
) -> FastAPI:
    lock = asyncio.Lock()
    # Hugging Face tokenizers are not safe to drive from several threads at once.
    tokenize_lock = asyncio.Lock()
    context_limit = ctx_size if ctx_size is not None and ctx_size > 0 else None
    max_tokens_cap = context_limit or MAX_TOKENS_CAP

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            engine.close()

    app = FastAPI(title="drove-mlx-worker", lifespan=lifespan)

    def parse_sampling(
        body: dict[str, Any], max_tokens_keys: tuple[str, ...]
    ) -> tuple[int | None, float, float, int, list[str] | None]:
        """Validate sampling fields before any prompt work; bad values are HTTP 400."""
        requested_max = _requested_max_tokens(body, max_tokens_keys, max_tokens_cap)
        temp = _number_field(body, "temperature")
        if temp is not None and temp < 0:
            raise _bad_request("'temperature' must be >= 0.")
        top_p = _number_field(body, "top_p")
        if top_p is not None and not 0 <= top_p <= 1:
            raise _bad_request("'top_p' must be between 0 and 1.")
        top_k = _int_field(body, "top_k")
        return (
            requested_max,
            default_temp if temp is None else temp,
            default_top_p if top_p is None else top_p,
            default_top_k if top_k is None else max(0, top_k),
            _normalize_stop(body.get("stop")),
        )

    def build_params(
        parsed: tuple[int | None, float, float, int, list[str] | None],
        prompt_len: int,
        default_max: int,
    ) -> SamplingParams:
        requested_max, temp, top_p, top_k, stop = parsed
        max_tokens = _resolve_max_tokens(requested_max, default_max, prompt_len, context_limit)
        return SamplingParams(max_tokens, temp, top_p, top_k, stop)

    async def collect(
        prompt_tokens: list[int], params: SamplingParams
    ) -> tuple[str, GenerationStep, float]:
        started = time.perf_counter()
        last = GenerationStep("", len(prompt_tokens), 0, 0.0, "stop")
        parts: list[str] = []
        async with aclosing(stream_generation(engine, lock, prompt_tokens, params)) as steps:
            async for item in steps:
                parts.append(item.text)
                last = item
        return "".join(parts), last, time.perf_counter() - started

    def sse_response(
        prompt_tokens: list[int],
        params: SamplingParams,
        *,
        wrap: Callable[[Choice], dict[str, Any]],
        text_choice: Callable[[str], Choice],
        final_choice: Callable[[str], Choice],
        preamble: list[Choice],
    ) -> Response:
        async def events() -> AsyncIterator[bytes]:
            for choice in preamble:
                yield _sse(wrap(choice))
            started = time.perf_counter()
            last = GenerationStep("", len(prompt_tokens), 0, 0.0, "stop")
            async with aclosing(stream_generation(engine, lock, prompt_tokens, params)) as steps:
                async for item in steps:
                    last = item
                    if item.text:
                        yield _sse(wrap(text_choice(item.text)))
            final = wrap(final_choice(last.finish_reason or "stop"))
            final["usage"] = _usage(last)
            final["timings"] = _timings(last, time.perf_counter() - started)
            yield _sse(final)
            yield b"data: [DONE]\n\n"

        return _GenerationStreamingResponse(events(), media_type="text/event-stream")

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
        body = await _read_json_object(request)
        messages = _normalize_messages(body.get("messages"))
        tools = body.get("tools") if isinstance(body.get("tools"), list) else None
        parsed = parse_sampling(body, ("max_tokens", "max_completion_tokens"))
        prompt_tokens = await _tokenize(
            tokenize_lock, lambda: engine.format_chat(messages, tools=tools)
        )
        params = build_params(parsed, len(prompt_tokens), DEFAULT_CHAT_MAX_TOKENS)

        resp_model = str(body.get("model") or model_name)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if body.get("stream"):

            def wrap(choice: Choice) -> dict[str, Any]:
                return {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resp_model,
                    "choices": [choice],
                }

            return sse_response(
                prompt_tokens,
                params,
                wrap=wrap,
                text_choice=lambda text: {
                    "index": 0,
                    "delta": {"content": text},
                    "finish_reason": None,
                },
                final_choice=lambda reason: {"index": 0, "delta": {}, "finish_reason": reason},
                preamble=[
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": None,
                    }
                ],
            )

        text, last, elapsed = await collect(prompt_tokens, params)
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
                "usage": _usage(last),
                "timings": _timings(last, elapsed),
            }
        )

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        body = await _read_json_object(request)
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise _bad_request("'prompt' must be a string.")
        parsed = parse_sampling(body, ("max_tokens",))
        prompt_tokens = await _tokenize(tokenize_lock, lambda: engine.encode_text(prompt))
        params = build_params(parsed, len(prompt_tokens), DEFAULT_COMPLETION_MAX_TOKENS)

        resp_model = str(body.get("model") or model_name)
        completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        def wrap(choice: Choice) -> dict[str, Any]:
            return {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": resp_model,
                "choices": [choice],
            }

        def text_choice(text: str, reason: str | None = None) -> Choice:
            return {"index": 0, "text": text, "logprobs": None, "finish_reason": reason}

        if body.get("stream"):
            return sse_response(
                prompt_tokens,
                params,
                wrap=wrap,
                text_choice=text_choice,
                final_choice=lambda reason: text_choice("", reason),
                preamble=[],
            )

        text, last, elapsed = await collect(prompt_tokens, params)
        response = wrap(text_choice(text, last.finish_reason or "stop"))
        response["usage"] = _usage(last)
        response["timings"] = _timings(last, elapsed)
        return JSONResponse(response)

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m drove.workers.mlx_worker",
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
        ctx_size=args.ctx_size,
        default_temp=args.temp,
        default_top_p=args.top_p,
        default_top_k=args.top_k,
    )

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
