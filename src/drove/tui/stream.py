"""OpenAI-compatible SSE streaming client and error formatters for drove chat."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import AsyncGenerator, Mapping
from typing import Any

import httpx

from drove.compaction import RESTATED, outgoing_messages
from drove.resend import ModelLostError
from drove.startup_errors import MODEL_LOST_FIELD, MODEL_LOST_HEADER
from drove.tool_policy import is_local_endpoint
from drove.tools import TOOL_DEFINITIONS

# UI-only metadata recorded on saved messages (assistant model/stopped/thinking, user
# file snapshot id, the restated mark on a user message carried past a mid-turn
# summary); never forwarded to the endpoint. Thinking is mapped to
# reasoning_content and a compaction summary is joined into content by outgoing_messages().
_LOCAL_MESSAGE_KEYS = frozenset(
    {"stopped", "model", "summary", "snapshot", "typed", "thinking", "automated_check", RESTATED}
)


class ContextOverflowError(RuntimeError):
    """The endpoint rejected the request because it does not fit the model's context."""


# Error markers for a request longer than the context: llama-server's error type and
# message, and the OpenAI-compatible error code and message.
_OVERFLOW_TYPES = frozenset({"exceed_context_size_error", "context_length_exceeded"})
_OVERFLOW_PHRASES = ("exceeds the available context size", "maximum context length")


def _is_context_overflow(body: bytes | str) -> bool:
    try:
        data = json.loads(body)
    except ValueError, UnicodeDecodeError:
        return False
    error = data.get("error") if isinstance(data, dict) else None
    if error is None and isinstance(data, dict) and "message" in data:
        error = data  # llama-server's SSE "error:" event carries the error object itself
    if not isinstance(error, dict):
        return False
    if error.get("type") in _OVERFLOW_TYPES or error.get("code") in _OVERFLOW_TYPES:
        return True
    message = error.get("message")
    return isinstance(message, str) and any(p in message.lower() for p in _OVERFLOW_PHRASES)


# Proxy details that start this way already end with the next step to take.
_SELF_EXPLAINED = ("Model '", "invalid model config for ")


def _http_error(status: int, body: bytes) -> str:
    """Extract known proxy/OpenAI messages without exposing a raw response envelope."""
    try:
        data = json.loads(body)
    except ValueError, UnicodeDecodeError:
        data = None
    message = ""
    if isinstance(data, dict):
        error = data.get("error")
        candidates = [
            data.get("detail"),
            error.get("message") if isinstance(error, dict) else error,
            data.get("message"),
        ]
        message = next((value for value in candidates if isinstance(value, str) and value), "")
    prefix = f"Request failed (HTTP {status})"
    if message.startswith(_SELF_EXPLAINED):
        return f"{prefix}: {message}"
    explanation = f": {message}" if message else "."
    if status == 404:
        advice = "Check the model with drove models list."
    elif status in (401, 403):
        advice = "Check the endpoint and API key configuration."
    else:
        advice = "Check drove server status and the server logs."
    return f"{prefix}{explanation} {advice}"


def _chat_error(error: Exception, base_url: str) -> str:
    if isinstance(error, httpx.ConnectError):
        return (
            f"Cannot reach drove server at {base_url}. "
            "Try drove server status; start it with drove serve if needed."
        )
    if isinstance(error, httpx.RemoteProtocolError | httpx.ReadError):
        detail = f" ({error})" if str(error) else ""
        return (
            f"Lost the connection to drove server at {base_url} mid-reply{detail}. "
            "Check drove server status and the server logs, then retry."
        )
    if isinstance(error, httpx.TimeoutException):
        return "The server request timed out. Check drove server status and retry."
    return str(error) or f"Chat request failed ({type(error).__name__}). Check drove server status."


# drove's proxies end a reply this way when its model process dies (startup_errors.py).
_BACKEND_DIED = "before it finished replying"
_HTTP_STATUS_RE = re.compile(r"Request failed \(HTTP (\d{3})\)")


def error_kind(error: BaseException) -> str:
    """A short fixed label for what ended a chat request, saved with the turn it ended."""
    if isinstance(error, ContextOverflowError):
        return "overflow"
    if isinstance(error, httpx.TimeoutException | TimeoutError):
        return "timeout"
    if isinstance(error, httpx.TransportError):
        return "connection"
    message = str(error)
    # A reply that ends without a finish reason lost its connection without an error.
    if message.startswith("The reply was cut off"):
        return "connection"
    # Older servers say it only in the message.
    if isinstance(error, ModelLostError) or _BACKEND_DIED in message:
        return "backend_died"
    if status := _HTTP_STATUS_RE.match(message):
        return f"http_{status[1]}"
    return "other"


def _stream_error(error: object) -> str:
    """The message of an error event sent after the reply started."""
    message = error.get("message") if isinstance(error, dict) else error
    if isinstance(message, str) and message:
        return message
    return "The model stopped with an error. Check drove server status and the server logs."


def _parse_timings(timings: dict[str, Any]) -> dict[str, int | float]:
    """llama-server's speeds, token counts and rounded times, without any malformed value."""
    parsed: dict[str, int | float] = {}
    for key in ("predicted_per_second", "prompt_per_second", "prompt_ms", "predicted_ms"):
        value = timings.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if not math.isfinite(value) or value < 0:
            continue
        if key.endswith("_ms"):
            parsed[key] = round(value)
        elif value > 0:
            parsed[key] = float(value)
    for key in ("prompt_n", "cache_n", "predicted_n"):
        if type(count := timings.get(key)) is int and count >= 0:
            parsed[key] = count
    if "cache_n" not in parsed:
        # drove's MLX worker counts the whole prompt here, with the part it had cached.
        parsed.pop("prompt_n", None)
    return parsed


async def stream_chat_events(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    api_key: str | None = None,
    client_factory: Any = None,
    tools: bool = True,
    request_options: Mapping[str, Any] | None = None,
    report_completion: bool = False,
) -> AsyncGenerator[dict[str, Any]]:
    """Yield event dicts for context_length, thinking, content, tool_call, usage, and timings.

    *tools* False omits the tool definitions (used for compaction summaries).
    *request_options* adds top-level fields (reasoning controls) to the request body.
    *report_completion* adds a final "done" event only for a clean, explicit end.
    Callers saving generated metadata can then distinguish success from a partial reply.
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {k: v for k, v in msg.items() if k not in _LOCAL_MESSAGE_KEYS}
            for msg in outgoing_messages(messages, keep_reasoning=is_local_endpoint(base_url))
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = TOOL_DEFINITIONS
    if request_options:
        payload.update(request_options)
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    factory = client_factory or httpx.AsyncClient
    sent = time.monotonic()
    first_event: float | None = None
    async with factory(timeout=300.0) as client:
        async with client.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            json=payload,
            headers=headers,
        ) as resp:
            # A smaller window may cause the very first request after a restart to overflow.
            window = resp.headers.get("x-drove-context-length", "")
            if window.isascii() and window.isdecimal() and len(window) <= 10:
                if length := int(window):
                    yield {"kind": "context_length", "context_length": length}
            if resp.status_code != 200:
                body = await resp.aread()
                message = _http_error(resp.status_code, body)
                if _is_context_overflow(body):
                    raise ContextOverflowError(message)
                if MODEL_LOST_HEADER in resp.headers:
                    raise ModelLostError(message)
                raise RuntimeError(message)
            # Some providers send [DONE] even after reporting a failure.
            finished = failed = False
            ended = tool_called = False
            async for line in resp.aiter_lines():
                if first_event is None and line.startswith("data:"):
                    first_event = time.monotonic()
                if report_completion and (
                    line.startswith("error:")
                    or (line.startswith("event:") and line[6:].strip() == "error")
                ):
                    failed = True
                # An error after the stream started: only a context overflow is raised.
                if line.startswith(("error:", "data:")) and "error" in line:
                    payload_text = line.split(":", 1)[1].strip()
                    if _is_context_overflow(payload_text):
                        raise ContextOverflowError(
                            "Request failed: the conversation exceeds the model's context."
                        )
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    finished = ended = True
                    break
                try:
                    obj = json.loads(data)
                    if (error := obj.get("error")) is not None:
                        lost = isinstance(error, dict) and error.get(MODEL_LOST_FIELD) is True
                        raise (ModelLostError if lost else RuntimeError)(_stream_error(error))
                    if report_completion and obj.get("type") == "error":
                        failed = True
                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        parsed_usage: dict[str, int | float] = {
                            key: value
                            for key, value in usage.items()
                            if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
                            and type(value) is int
                            and value >= 0
                        }
                        raw_cost = usage.get("cost")
                        if (
                            isinstance(raw_cost, int | float)
                            and not isinstance(raw_cost, bool)
                            and math.isfinite(raw_cost)
                            and raw_cost >= 0
                        ):
                            parsed_usage["cost"] = float(raw_cost)
                        yield {
                            "kind": "usage",
                            "usage": parsed_usage,
                        }
                    timings = obj.get("timings")
                    if isinstance(timings, dict):
                        parsed_timings = _parse_timings(timings)
                        if first_event is not None and "prompt_ms" in parsed_timings:
                            # The rest of the time before the reply starts: a queue for the
                            # slot, loading the model, and restoring its prompt cache.
                            before = round((first_event - sent) * 1000)
                            parsed_timings["wait_ms"] = max(0, before - parsed_timings["prompt_ms"])
                        if parsed_timings:
                            yield {"kind": "timings", "timings": parsed_timings}
                    if not obj.get("choices"):
                        continue
                    choice = obj["choices"][0]
                    reason = choice.get("finish_reason")
                    ended = ended or reason is not None
                    if report_completion and reason is not None:
                        if reason == "stop":
                            finished = True
                        else:
                            failed = True
                    if reason in ("length", "content_filter"):
                        yield {
                            "kind": "stop_reason",
                            "reason": "max_tokens" if reason == "length" else "refusal",
                        }
                    if reason is not None and "delta" not in choice:
                        continue  # Some endpoints send a standalone finish reason.
                    delta = choice["delta"]
                    if delta.get("refusal"):
                        failed = True
                        yield {"kind": "stop_reason", "reason": "refusal"}
                        yield {"kind": "content", "chunk": delta["refusal"]}

                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if isinstance(reasoning, str) and reasoning:
                        yield {"kind": "thinking", "chunk": reasoning}

                    content = delta.get("content", "")
                    if content:
                        yield {"kind": "content", "chunk": content}

                    for tc in delta.get("tool_calls", []):
                        tool_called = True
                        yield {
                            "kind": "tool_call",
                            "index": tc.get("index", 0),
                            "id": tc.get("id", ""),
                            "name": tc.get("function", {}).get("name", ""),
                            "arguments": tc.get("function", {}).get("arguments", ""),
                        }
                except KeyError, json.JSONDecodeError:
                    failed = True
                    continue
            if tool_called and not ended:
                # The arguments may be cut off, so the call must not run.
                raise ModelLostError(
                    "The reply was cut off during a tool call, so the call was not run. "
                    "Check drove server status and the server logs, then retry."
                )
            if report_completion and finished and not failed:
                yield {"kind": "done"}
