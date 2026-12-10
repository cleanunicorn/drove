"""Context-window compaction for drove chat: pure history rewriting, no I/O.

A summary compaction replaces the conversation with a model-written summary. The
summary lives in its own ``summary`` field on the leading system message, beside
that message's own ``content``; :func:`outgoing_message` joins the two only when a
request is sent, because the one position every chat template accepts for extra
instructions is a single leading system message.

Between turns the whole conversation is summarised (:func:`summary_span`). Inside a
turn that is still calling tools (:func:`turn_summary_span`) everything is
summarised except the latest assistant tool call and its results, which the model
needs verbatim to take its next step; the turn's user message is carried after the
summary as a copy marked ``restated``, because chat templates expect a user message
before the assistant's. The cut always falls before an assistant or user message,
so a tool call is never separated from its results.

A tool compaction keeps every message but replaces the content of older tool
results with a short stub, which keeps each call paired with its result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from drove.chat_images import content_text

CompactionKind = Literal["summary", "tools"]

# Most recent tool results kept verbatim by a tool compaction.
KEEP_TOOL_RESULTS = 2
# Per-item character budget in the summary request, so a context that is already
# nearly full does not overflow again while being summarised.
TOOL_RESULT_PREVIEW = 2000
TOOL_ARGUMENTS_PREVIEW = 500

SUMMARY_HEADER = "Summary of the earlier conversation (older turns were compacted):"
TOOL_OUTPUT_DROPPED = "[Tool output removed from context by /compact tools.]"
# Marks the copy of a turn's user message carried after a mid-turn summary; the
# original is archived, so exports and replays of the full conversation skip it.
RESTATED = "restated"
SUMMARY_INSTRUCTIONS = (
    "You compress chat transcripts. The summary you write replaces the whole "
    "conversation: the assistant continues from it alone, possibly in the middle of a "
    "task. Keep the user's goals and constraints, decisions made, facts learned, file "
    "paths, commands, code identifiers, errors, what has been done so far, and the "
    "open tasks and next step. Omit pleasantries and anything superseded. Write "
    "concise Markdown, under 800 words, and reply with the summary only."
)


@dataclass(frozen=True)
class Compaction:
    """A rewritten history and the original messages it replaced, in order."""

    history: list[dict[str, Any]]
    archived: list[dict[str, Any]]


def summary_block(summary: str) -> str:
    return f"{SUMMARY_HEADER}\n{summary}"


def _valid_arguments(arguments: object) -> bool:
    if not isinstance(arguments, str):
        return False
    try:
        return isinstance(json.loads(arguments, parse_constant=_reject_constant), dict)
    except ValueError:
        return False


def _reject_constant(name: str) -> Any:
    # NaN and Infinity parse in Python but not in llama-server's strict JSON parser.
    raise ValueError(name)


def _outgoing_call(call: Any) -> Any:
    """A tool call whose ``arguments`` is not a JSON object is sent with ``{}`` instead.

    llama-server parses every earlier call's arguments while applying the chat
    template and rejects the whole request (HTTP 500) when one does not parse, so a
    single malformed call -- a model that broke its own JSON escaping, or a reply cut
    off mid-call -- would block the conversation for good. The tool's error result
    still quotes the original arguments, so the model sees what went wrong.
    """
    if not isinstance(call, dict):
        return call
    function = call.get("function")
    if not isinstance(function, dict) or _valid_arguments(function.get("arguments")):
        return call
    return {**call, "function": {**function, "arguments": "{}"}}


def outgoing_message(message: dict[str, Any]) -> dict[str, Any]:
    """Return *message* as the endpoint should see it.

    The summary is joined to the content, and tool calls whose arguments are not a
    JSON object carry ``{}`` instead (the saved message keeps the original).
    """
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        message = {**message, "tool_calls": [_outgoing_call(call) for call in calls]}
    summary = message.get("summary")
    if not isinstance(summary, str):
        return message
    base = message.get("content") or ""
    block = summary_block(summary)
    return {**message, "content": f"{base}\n\n{block}" if base else block}


def _start(history: list[dict[str, Any]]) -> int:
    return 1 if history and history[0].get("role") == "system" else 0


def summary_span(history: list[dict[str, Any]]) -> slice | None:
    """Everything after the leading system message, or None when there is nothing."""
    start = _start(history)
    return slice(start, len(history)) if len(history) > start else None


@dataclass(frozen=True)
class TurnCut:
    """What a mid-turn summary replaces, and the turn's user message it carries after it."""

    span: slice
    carried: int


def turn_summary_span(history: list[dict[str, Any]]) -> TurnCut | None:
    """The messages a summary inside a running turn replaces, or None.

    The latest assistant message (its tool calls and their results) is kept; the
    latest user message before it is carried after the summary. None when that would
    replace nothing but the user message itself.
    """
    start = _start(history)
    steps = [i for i in range(start, len(history)) if history[i].get("role") == "assistant"]
    if not steps:
        return None
    cut = steps[-1]
    users = [i for i in range(start, cut) if history[i].get("role") == "user"]
    if not users or cut - start < 2:
        return None
    return TurnCut(slice(start, cut), users[-1])


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}… [{len(text) - limit:,} more characters]"


def render_transcript(messages: list[dict[str, Any]], previous_summary: str | None) -> str:
    """Plain-text transcript of *messages* for the summary request, with long items clipped."""
    parts: list[str] = []
    if previous_summary:
        parts.append(f"Summary of the conversation before this:\n{previous_summary}")
    for message in messages:
        role = message.get("role")
        content = content_text(message.get("content"))
        if role == "user":
            parts.append(f"User:\n{content}")
        elif role == "assistant":
            if content:
                parts.append(f"Assistant:\n{content}")
            for call in message.get("tool_calls", []):
                function = call.get("function", {})
                arguments = _clip(function.get("arguments", ""), TOOL_ARGUMENTS_PREVIEW)
                parts.append(f"Assistant called {function.get('name', '')}({arguments})")
        elif role == "tool":
            parts.append(f"Tool result:\n{_clip(content, TOOL_RESULT_PREVIEW)}")
        elif role == "system" and content:
            parts.append(f"System:\n{content}")
    return "\n\n".join(parts)


def summary_request(history: list[dict[str, Any]], span: slice) -> list[dict[str, Any]]:
    """Messages asking the model to summarise ``history[span]`` (and any earlier summary)."""
    head = history[0] if span.start == 1 else {}
    previous = head.get("summary")
    transcript = render_transcript(history[span], previous if isinstance(previous, str) else None)
    return [
        {"role": "system", "content": SUMMARY_INSTRUCTIONS},
        {"role": "user", "content": f"Summarise this conversation:\n\n{transcript}"},
    ]


def apply_summary(
    history: list[dict[str, Any]], span: slice, summary: str, carried: int | None = None
) -> Compaction:
    """Replace ``history[span]`` with *summary* on the leading system message.

    A later compaction replaces an earlier summary (whose text the request already
    carried) rather than nesting it; the system message's own content is unchanged.
    With *carried*, a copy of that message (marked ``restated``) follows the summary.
    """
    if span.start == 1:
        head = {**history[0], "summary": summary}
    else:
        head = {"role": "system", "content": "", "summary": summary}
    kept = [{**history[carried], RESTATED: True}] if carried is not None else []
    return Compaction([head, *kept, *history[span.stop :]], list(history[span]))


def drop_tool_outputs(
    history: list[dict[str, Any]], keep_results: int = KEEP_TOOL_RESULTS
) -> Compaction:
    """Stub every tool result except the latest *keep_results*; archive the originals."""
    tools = [i for i, message in enumerate(history) if message.get("role") == "tool"]
    older = tools[: max(len(tools) - keep_results, 0)]
    rewritten = list(history)
    archived: list[dict[str, Any]] = []
    for index in older:
        message = history[index]
        content = message.get("content")
        if isinstance(content, str) and len(content) > len(TOOL_OUTPUT_DROPPED):
            archived.append(message)
            rewritten[index] = {**message, "content": TOOL_OUTPUT_DROPPED}
    return Compaction(rewritten, archived)
