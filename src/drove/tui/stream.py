"""OpenAI-compatible SSE streaming client and error formatters for drove chat."""

from __future__ import annotations

import json
import math
import re
from collections.abc import AsyncGenerator, Mapping
from typing import Any

import httpx

from drove.chat_http import chat_http_options
from drove.compaction import RESTATED, outgoing_messages
from drove.tools import TOOL_DEFINITIONS

# UI-only metadata recorded on saved messages (assistant model/stopped/thinking, user
# file snapshot id, the restated mark on a user message carried past a mid-turn
# summary); never forwarded to the endpoint. Active-turn thinking is mapped to
# reasoning_content and a compaction summary is joined into content by outgoing_messages().
_LOCAL_MESSAGE_KEYS = frozenset(
    {"stopped", "model", "summary", "snapshot", "typed", "thinking", "automated_check", RESTATED}
)


class ContextOverflowError(RuntimeError):
    """The endpoint rejected the request because it does not fit the model's context."""


# Error markers for a request longer than the context: llama-server's error type and
# message, and the OpenAI-compatible error code and message.
_OVERFLOW_TYPES = ("exceed_context_size_error", "context_length_exceeded")
_OVERFLOW_PHRASES = (
    "exceeds the available context size",
    "context size has been exceeded",
    "maximum context length",
)


def _error_payload(body: bytes | str) -> object:
    """HTTP and explicit SSE errors can carry plain text instead of JSON."""
    try:
        return json.loads(body)
    except ValueError, UnicodeDecodeError:
        return body.decode(errors="replace") if isinstance(body, bytes) else body


def _is_context_overflow(data: object) -> bool:
    # An SSE error can be a bare error object, an envelope or a string in "error".
    error = data.get("error") if isinstance(data, dict) else None
    if error is None:  # Some servers include a null error alongside the message.
        error = data
    if isinstance(error, dict):
        if error.get("type") in _OVERFLOW_TYPES or error.get("code") in _OVERFLOW_TYPES:
            return True
        message = error.get("message") or error.get("detail")
    else:
        message = error
    return isinstance(message, str) and any(p in message.lower() for p in _OVERFLOW_PHRASES)


# Proxy details that start this way already end with the next step to take.
_SELF_EXPLAINED = ("Model '", "invalid model config for ")


def _http_error(status: int, body: bytes) -> str:
    """Extract known proxy/OpenAI messages without exposing a raw response envelope."""
    data = _error_payload(body)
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
        if not 0 <= value <= 2**53 - 1:
            continue
        if key.endswith("_ms"):
            parsed[key] = round(value)
        elif value > 0:
            parsed[key] = float(value)
    for key in ("prompt_n", "cache_n", "predicted_n"):
        if type(count := timings.get(key)) is int and 0 <= count <= 2**53 - 1:
            parsed[key] = count
    if "cache_n" not in parsed:
        # drove's MLX worker counts the whole prompt here, with the part it had cached.
        parsed.pop("prompt_n", None)
    return parsed


def _whole(text: str) -> str:
    """*text* with pairs of surrogates joined and single ones replaced.

    Half a character can neither be sent back to the endpoint nor be saved.
    """
    if not re.search("[\ud800-\udfff]", text):
        return text
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


class _Halves:
    """Joins characters that an endpoint split over two chunks of the same text."""

    def __init__(self) -> None:
        self._held: dict[str | int, str] = {}

    def join(self, source: str | int, text: str) -> str:
        text = self._held.pop(source, "") + text
        if text and "\ud800" <= text[-1] <= "\udbff":
            self._held[source] = text[-1]
            text = text[:-1]
        return _whole(text)

    def rest(self) -> list[dict[str, Any]]:
        """Events for the halves that nothing completed."""
        return [
            {"kind": "tool_call", "index": source, "id": "", "name": "", "arguments": _whole(half)}
            if isinstance(source, int)
            else {"kind": source, "chunk": _whole(half)}
            for source, half in self._held.items()
        ]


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
            for msg in outgoing_messages(messages)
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
    async with factory(timeout=300.0, **chat_http_options(base_url)) as client:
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
                if _is_context_overflow(_error_payload(body)):
                    raise ContextOverflowError(message)
                raise RuntimeError(message)
            # Some providers send [DONE] even after reporting a failure.
            finished = failed = malformed = False
            ended = tool_called = False
            halves = _Halves()
            error_event = False
            async for line in resp.aiter_lines():
                if not line:
                    if error_event:  # An error event with no data.
                        raise RuntimeError(_stream_error(None))
                    continue
                if line.startswith("event:"):
                    error_event = line[6:].strip() == "error"
                    continue
                error_line = line.startswith("error:")
                if not error_line and not line.startswith("data:"):
                    continue
                explicit_error = error_event or error_line
                data = line.partition(":")[2].strip()
                if not explicit_error and data == "[DONE]":
                    finished = ended = True
                    break
                if not data and not explicit_error:
                    continue  # An empty keep-alive carries no delta to lose.
                try:
                    obj = _error_payload(data) if explicit_error else json.loads(data)
                    # Check the envelope, never text inside an assistant delta.
                    envelope = isinstance(obj, dict) and ("error" in obj or "choices" not in obj)
                    if (explicit_error or envelope) and _is_context_overflow(obj):
                        raise ContextOverflowError(
                            "Request failed: the conversation exceeds the model's context."
                        )
                    # A later [DONE] must never release pending calls from a failed stream.
                    if isinstance(obj, dict) and obj.get("error") is not None:
                        raise RuntimeError(_stream_error(obj["error"]))
                    if explicit_error or (isinstance(obj, dict) and obj.get("type") == "error"):
                        raise RuntimeError(_stream_error(obj))
                    if not isinstance(obj, dict):
                        malformed = True
                        continue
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
                        if parsed_timings:
                            yield {"kind": "timings", "timings": parsed_timings}
                    if not obj.get("choices"):
                        continue
                    choice = obj["choices"][0]
                    reason = choice.get("finish_reason")
                    if reason == "error":
                        raise RuntimeError(_stream_error(choice.get("error")))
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
                        yield {"kind": "content", "chunk": halves.join("content", delta["refusal"])}

                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if isinstance(reasoning, str) and reasoning:
                        yield {"kind": "thinking", "chunk": halves.join("thinking", reasoning)}

                    content = delta.get("content", "")
                    if content:
                        yield {"kind": "content", "chunk": halves.join("content", content)}

                    for tc in delta.get("tool_calls", []):
                        tool_called = True
                        index, function = tc.get("index", 0), tc.get("function", {})
                        yield {
                            "kind": "tool_call",
                            "index": index,
                            "id": _whole(str(tc.get("id") or "")),
                            "name": _whole(function.get("name") or ""),
                            "arguments": halves.join(index, function.get("arguments") or ""),
                        }
                except KeyError, json.JSONDecodeError:
                    malformed = True
                    continue
            if error_event:
                raise RuntimeError(_stream_error(None))
            for event in halves.rest():
                yield event
            if tool_called and (not ended or malformed):
                # Missing deltas can change the arguments even when the stream ends cleanly.
                raise RuntimeError(
                    "The reply was cut off during a tool call, so the call was not run. "
                    "Check drove server status and the server logs, then retry."
                )
            if report_completion and finished and not failed and not malformed:
                yield {"kind": "done"}
