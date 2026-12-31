"""Context-window compaction for drove chat: pure history rewriting, no I/O.

A summary compaction replaces the conversation with a model-written summary. The
summary lives in its own ``summary`` field on the leading system message, beside
that message's own ``content``; :func:`outgoing_message` joins the two only when a
request is sent, because the one position every chat template accepts for extra
instructions is a single leading system message.

Between turns the whole conversation is summarised (:func:`summary_span`). Inside a
turn that is still calling tools (:func:`turn_summary_span`) everything is
summarised except the latest assistant tool call and its results, which still use
the usual previews. The turn's user message is carried after the
summary as a copy marked ``restated``, because chat templates expect a user message
before the assistant's. The cut always falls before an assistant or user message,
so a tool call is never separated from its results.

A tool compaction keeps every message but replaces the content of older tool
results with a short stub, which keeps each call paired with its result.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from drove.chat_images import content_text
from drove.tool_output import INLINE_CHARS, output_id, output_key, preview_output

CompactionKind = Literal["summary", "tools"]

# Most recent results kept by /compact tools and the overflow fallback.
KEEP_TOOL_RESULTS = 2
# Most recent tool observations kept verbatim by automatic Tier-1 observation masking.
KEEP_RECENT_OBSERVATIONS = 6
# Minimum character length of an older tool observation worth masking automatically.
MIN_MASKABLE_OBSERVATION_CHARS = 300
# Per-item character budget in the summary request, so a context that is already
# nearly full does not overflow again while being summarised.
TOOL_RESULT_PREVIEW = 2000
# Reserve part of the preview for final diagnostics and the command's exit status.
TOOL_RESULT_TAIL = 500
TOOL_ARGUMENTS_PREVIEW = 500
# Characters per token used to estimate tool output the endpoint has not counted yet.
CHARS_PER_TOKEN = 4
# A mid-turn summary must replace at least this share of the history's characters.
MIN_SUMMARY_SHARE = 0.25
# Minimum share of the context window that automatic masking must reclaim before it
# is worth firing, so KV-cache invalidation happens in substantial batches. Every mask
# rewrites tool outputs near the start of the kept window, which busts llama-server's
# prompt (KV prefix) cache for the whole suffix and forces a large re-ingestion; on a
# single-user local server that re-ingestion latency dominates, so we prefer to mask
# rarely and reclaim a lot each time. 0.15 (vs the earlier 0.10) means a mask must free
# at least ~15% of the window — e.g. three bulky observations rather than two — trading
# a little context frugality for a longer-lived prefix cache. This floor is waived only
# when we are already at/above the summary limit, where masking must fire to avoid an
# otherwise-forced (and far more expensive) LLM summary (see automatic_mask).
MIN_AUTO_MASK_SHARE = 0.15

THRESHOLD_CHECKS_PAUSED = (
    "Threshold checks are paused. Drove will still try to compact on context overflow."
)
SUMMARY_HEADER = "Summary of the earlier conversation (older turns were compacted):"
TOOL_OUTPUT_DROPPED = "[Tool output removed from context by /compact tools.]"
TOOL_OUTPUT_MASKED_PREFIX = "[Tool output masked from context:"
# Marks the copy of a turn's user message carried after a mid-turn summary; the
# original is archived, so exports and replays of the full conversation skip it.
RESTATED = "restated"
SUMMARY_INSTRUCTIONS = (
    "You compress chat transcripts. The summary you write replaces the whole "
    "conversation: the assistant continues from it alone, possibly in the middle of a "
    "task. Keep the user's goals and constraints, decisions made, facts learned, file "
    "paths, commands, code identifiers, errors, what has been done so far, and the "
    "open tasks and next step. Omit pleasantries and anything superseded. Write "
    "concise Markdown, under 800 words, and reply with the summary only. "
    "Use headings Goal, Constraints, Changes, Verification, and Next steps."
)


@dataclass(frozen=True)
class Compaction:
    """A rewritten history and the original messages it replaced, in order."""

    history: list[dict[str, Any]]
    archived: list[dict[str, Any]]
    # Only a new summary. A tool compaction can retain an earlier one in history.
    summary: str | None = None

    @property
    def kind(self) -> CompactionKind:
        return "summary" if self.summary is not None else "tools"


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


def _without_tool_runs(message: dict[str, Any]) -> dict[str, Any]:
    """Local execution metadata belongs neither in the prompt nor its size estimate."""
    if "tool_runs" not in message and "progress" not in message:
        return message
    return {k: v for k, v in message.items() if k not in {"tool_runs", "progress"}}


def outgoing_message(message: dict[str, Any], *, keep_thinking: bool = False) -> dict[str, Any]:
    """Return *message* as the endpoint should see it.

    The summary is joined to the content, and tool calls whose arguments are not a
    JSON object carry ``{}`` instead (the saved message keeps the original). When
    *keep_thinking* is True (assistant steps inside the active user turn), non-empty
    saved ``thinking`` is exposed as ``reasoning_content`` so interleaved-thinking
    templates retain reasoning continuity and prefix KV-cache alignment.
    """
    message = _without_tool_runs(message)
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        message = {**message, "tool_calls": [_outgoing_call(call) for call in calls]}
    if keep_thinking and message.get("role") == "assistant" and "reasoning_content" not in message:
        thinking = message.get("thinking")
        if isinstance(thinking, str) and thinking:
            message = {**message, "reasoning_content": thinking}
    summary = message.get("summary")
    if not isinstance(summary, str):
        return message
    base = message.get("content") or ""
    block = summary_block(summary)
    return {**message, "content": f"{base}\n\n{block}" if base else block}


def outgoing_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform *messages* for an outgoing chat request, keeping active-turn reasoning."""
    last_user = -1
    for index, msg in enumerate(messages):
        if msg.get("role") == "user" and not msg.get("automated_check"):
            last_user = index
    outgoing = []
    visible: set[str] = set()
    todo_ids: set[str] = set()
    for index, msg in enumerate(messages):
        item = outgoing_message(msg, keep_thinking=last_user >= 0 and index > last_user)
        if msg.get("role") == "user" and not msg.get("automated_check"):
            visible.clear()
        if msg.get("role") != "tool":
            # IDs can be reused by the next batch. Only shorten a successful result
            # paired with its complete arguments in this request, never in summaries.
            todo_ids.clear()
            for call in item.get("tool_calls") or ():
                if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                    continue
                fn = call.get("function")
                if isinstance(fn, dict) and fn.get("name") == "todo_write":
                    # outgoing_message replaces malformed arguments with {}.
                    if isinstance(json.loads(fn["arguments"]).get("todos"), list):
                        todo_ids.add(call["id"])
        else:
            raw = msg.get("content")
            if (
                msg.get("tool_call_id") in todo_ids
                and isinstance(raw, str)
                and raw.startswith("Todo list updated (")
            ):
                msg = {**msg, "content": raw.partition("\n")[0]}
            content = _prompt_result(msg, visible)
            if content != item.get("content"):
                item = {**item, "content": content}
        outgoing.append(item)
    return outgoing


def _prompt_result(
    message: dict[str, Any], visible: set[str], *, preview: int | None = None
) -> str:
    """Only point to a visible result and use the same excerpts in summaries."""
    content = message.get("content", "")
    if not isinstance(content, str):
        return ""
    progress = message.get("progress", {})
    notice = str(progress.get("notice", ""))
    key = progress.get("read_key")
    if isinstance(key, str) and not is_masked_tool_output(content):
        if len(content) > 100 and progress.get("repeat_read") and key in visible:
            content = "[Unchanged. See prior read_file result or request a narrower range.]"
        else:
            visible.add(key)
    content = preview_output(content, focus_line=progress.get("focus_line"))
    if preview is not None:
        content = _clip(content, preview, tail=TOOL_RESULT_TAIL)
    return content + notice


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


def turn_summary_span(history: list[dict[str, Any]], *, keep_latest: bool = True) -> TurnCut | None:
    """The messages a summary inside a running turn replaces, or None.

    With *keep_latest*, the turn's latest assistant message (its tool calls and their
    results) is kept; otherwise, and before the turn's first reply, everything after
    the user message is summarised too. The latest user message is carried after the
    summary. None when that would replace nothing but the user message itself.
    """
    start = _start(history)
    users = [
        i
        for i in range(start, len(history))
        if history[i].get("role") == "user" and not history[i].get("automated_check")
    ]
    if not users:
        return None
    steps = [i for i in range(users[-1], len(history)) if history[i].get("role") == "assistant"]
    cut = steps[-1] if steps and keep_latest else len(history)
    if cut - start < 2:
        return None
    return TurnCut(slice(start, cut), users[-1])


def is_masked_tool_output(content: object) -> bool:
    """True when *content* is a manual or automatic masked tool-output placeholder."""
    return isinstance(content, str) and (
        content == TOOL_OUTPUT_DROPPED or content.startswith(TOOL_OUTPUT_MASKED_PREFIX)
    )


def _masked(message: dict[str, Any], stub: str) -> dict[str, Any]:
    """*message* with *stub* for its output, and a local key to find the original by."""
    progress = {**message.get("progress", {}), "output_key": output_key(message["content"])}
    return {**message, "content": stub, "progress": progress}


def _unmasked(message: dict[str, Any], content: str) -> dict[str, Any]:
    """Undo :func:`_masked`."""
    restored = {**message, "content": content}
    progress = {k: v for k, v in message.get("progress", {}).items() if k != "output_key"}
    restored.pop("progress", None)
    return {**restored, "progress": progress} if progress else restored


def restore_tool_outputs(
    messages: list[dict[str, Any]], archives: list[dict[str, Any]], *, undo_latest: bool = False
) -> list[dict[str, Any]]:
    """Restore only unambiguous matches, leaving unresolved placeholders intact.

    Call IDs can repeat, so each placeholder carries a hash of the output it replaced.
    Older sessions lack it. Theirs are matched by call ID and order, which is ambiguous
    across archives: automatic masking may have selected a large result before a manual
    pass took a smaller, earlier one with the same ID.
    """

    type ResultKey = tuple[str, str | None]

    positions: dict[ResultKey, list[int]] = defaultdict(list)
    for i, message in enumerate(messages):
        if message.get("role") == "tool" and is_masked_tool_output(message.get("content")):
            key = message.get("progress", {}).get("output_key")
            positions[message["tool_call_id"], key].append(i)

    originals: dict[ResultKey, list[str]] = defaultdict(list)
    ambiguous: set[ResultKey] = set()
    for archive in archives:
        if archive["kind"] != "tools":
            continue
        batch: dict[ResultKey, list[str]] = defaultdict(list)
        for tool in archive["messages"]:
            if tool.get("role") == "tool" and isinstance(tool.get("content"), str):
                call_id, content = tool["tool_call_id"], tool["content"]
                exact = (call_id, output_key(content))
                batch[exact if exact in positions else (call_id, None)].append(content)
        for identity, contents in batch.items():
            if identity[1] is None and identity in originals:
                ambiguous.add(identity)
            originals[identity].extend(contents)

    restored = list(messages)
    for identity, indices in positions.items():
        contents = originals[identity]
        if undo_latest and identity[1] and contents:
            # Identical outputs meet the same masking criteria, oldest first.
            # Earlier placeholders belong to compactions still in effect.
            indices = indices[-len(contents) :]
        if identity in ambiguous or len(indices) != len(contents):
            continue
        for index, content in zip(indices, contents, strict=True):
            restored[index] = _unmasked(messages[index], content)
    return restored


def revert_compaction(
    history: list[dict[str, Any]], record: dict[str, Any], previous_summary: str | None
) -> list[dict[str, Any]]:
    """*history* as it was before the compaction *record* (the latest one) rewrote it.

    A summary's archived messages go back after the leading system message, whose
    summary becomes *previous_summary* (the one before it, if any); a carried
    ``restated`` copy is dropped, since its original is among them. Stubbed tool
    results get their output back.
    """
    archived: list[dict[str, Any]] = record["messages"]
    if record.get("kind") == "tools":
        return restore_tool_outputs(history, [record], undo_latest=True)
    head, rest = history[0], history[1:]
    if rest and rest[0].get(RESTATED):
        rest = rest[1:]
    base = {key: value for key, value in head.items() if key != "summary"}
    if previous_summary is not None:
        restored = [{**base, "summary": previous_summary}]
    elif base == {"role": "system", "content": ""}:
        restored = []  # apply_summary added this head to a history without a system message
    else:
        restored = [base]
    return [*restored, *archived, *rest]


def pending_tokens(history: list[dict[str, Any]]) -> int:
    """Estimated tokens of the tool results after the latest assistant message.

    They were appended after the endpoint last reported usage, so it has not counted
    them; about four characters make a token.
    """
    start = len(history)
    while start and history[start - 1].get("role") == "tool":
        start -= 1
    pending_messages = history[start:]
    if any(m.get("progress", {}).get("repeat_read") for m in pending_messages):
        # This already applies previews, references and checkpoint notices.
        pending = sum(len(m["content"]) for m in outgoing_messages(history)[start:])
    elif start and any(
        content_text(m.get("content")).startswith("Todo list updated (")
        or m.get("progress", {}).get("notice")
        for m in pending_messages
    ):
        # The preceding assistant call identifies checklist acknowledgements.
        pending = sum(len(m["content"]) for m in outgoing_messages(history[start - 1 :])[1:])
    else:
        pending = sum(
            len(
                preview_output(
                    content_text(m.get("content")),
                    focus_line=m.get("progress", {}).get("focus_line"),
                )
            )
            for m in pending_messages
        )
    return pending // CHARS_PER_TOKEN


def threshold_tokens(total: int, threshold: float) -> int:
    """First integer token count that reaches the configured fraction."""
    return math.ceil(threshold * total)


def masking_threshold(summary_threshold: float) -> float:
    """Try local masking at 70%, or earlier if the user set a lower summary limit."""
    return min(0.70, summary_threshold)


def past_threshold(used: int | None, pending: int, total: int | None, threshold: float) -> bool:
    """Whether *used* plus *pending* tokens reach *threshold* of a *total* context."""
    if used is None or total is None or total <= 0:
        return False
    return used + pending >= threshold_tokens(total, threshold)


_LOCAL_ONLY_KEYS = frozenset(
    {"thinking", "summary", "model", "stopped", "snapshot", "typed", "automated_check", RESTATED}
)


def outgoing_payload_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Outgoing message dicts stripped of local-only persistence metadata."""
    return [
        {k: v for k, v in msg.items() if k not in _LOCAL_ONLY_KEYS}
        for msg in outgoing_messages(messages)
    ]


def worth_summarising(history: list[dict[str, Any]], span: slice) -> bool:
    """Whether ``history[span]`` holds enough of the text for a mid-turn summary to pay.

    When the kept tool call dominates, summarising after every call gains little.
    """
    outgoing = outgoing_payload_messages(history)

    def chars(messages: list[dict[str, Any]]) -> int:
        return len(json.dumps(messages, ensure_ascii=False))

    total = chars(outgoing)
    return total > 0 and chars(outgoing[span]) >= MIN_SUMMARY_SHARE * total


def _clip(text: str, limit: int, *, tail: int = 0) -> str:
    if len(text) <= limit:
        return text
    tail = min(tail, limit)
    clipped = f"{text[: limit - tail]}… [{len(text) - limit:,} more characters]"
    return f"{clipped}\n{text[-tail:]}" if tail else clipped


def render_transcript(messages: list[dict[str, Any]], previous_summary: str | None) -> str:
    """Plain-text transcript of *messages* for the summary request, with long items clipped."""
    parts: list[str] = []
    visible: set[str] = set()
    if previous_summary:
        parts.append(f"Summary of the conversation before this:\n{previous_summary}")
    for message in messages:
        role = message.get("role")
        content = content_text(message.get("content"))
        if role == "user":
            if not message.get("automated_check"):
                visible.clear()
            parts.append(f"User:\n{content}")
        elif role == "assistant":
            if content:
                parts.append(f"Assistant:\n{content}")
            for call in message.get("tool_calls", []):
                function = call.get("function", {})
                arguments = _clip(function.get("arguments", ""), TOOL_ARGUMENTS_PREVIEW)
                parts.append(f"Assistant called {function.get('name', '')}({arguments})")
        elif role == "tool":
            preview = _prompt_result(message, visible, preview=TOOL_RESULT_PREVIEW)
            parts.append(f"Tool result:\n{preview}")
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
    return Compaction([head, *kept, *history[span.stop :]], list(history[span]), summary)


def _result_calls(history: list[dict[str, Any]]) -> dict[int, tuple[str, str]]:
    """Map each tool result's index to the name and arguments of its call.

    IDs can be reused by a later batch, so match only within the same batch.
    """
    found: dict[int, tuple[str, str]] = {}
    calls: dict[str, tuple[str, str]] = {}
    for index, message in enumerate(history):
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id in calls:
                found[index] = calls[call_id]
            continue
        calls.clear()
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or ():
            if isinstance(call, dict) and isinstance(call.get("id"), str):
                fn = call.get("function", {})
                if isinstance(fn, dict):
                    calls[call["id"]] = (str(fn.get("name", "")), str(fn.get("arguments", "")))
    return found


def _is_short_todo(call: tuple[str, str] | None, content: str) -> bool:
    """Whether requests already carry this result as one line, shorter than any stub."""
    return (
        call is not None
        and call[0] == "todo_write"
        and content.startswith("Todo list updated (")
        and _valid_arguments(call[1])
        and isinstance(json.loads(call[1]).get("todos"), list)
    )


def drop_tool_outputs(
    history: list[dict[str, Any]], keep_results: int = KEEP_TOOL_RESULTS
) -> Compaction:
    """Stub every tool result except the latest *keep_results*; archive the originals."""
    tools = [i for i, message in enumerate(history) if message.get("role") == "tool"]
    older = tools[: max(len(tools) - keep_results, 0)]
    calls = _result_calls(history)
    rewritten = list(history)
    archived: list[dict[str, Any]] = []
    for index in older:
        message = history[index]
        content = message.get("content")
        if (
            isinstance(content, str)
            and not is_masked_tool_output(content)
            and len(content) > len(TOOL_OUTPUT_DROPPED)
            and not _is_short_todo(calls.get(index), content)
        ):
            archived.append(message)
            rewritten[index] = _masked(message, TOOL_OUTPUT_DROPPED)
    return Compaction(rewritten, archived)


def _numbered_read_span(content: str) -> str | None:
    """Recognize only consecutive read_file prefixes followed by the tool's footer."""
    body, _, footer = content.rpartition("\n")
    if not footer.startswith(("[total lines: ", "[more lines: showing ")):
        return None
    match = re.match(r"([1-9][0-9]{0,18})\| ", body)
    if not match:
        return None
    first = int(match[1])
    # A paginated read adds a blank line before the footer. Only LF separates
    # numbered lines, even when the file contains other Unicode line separators.
    lines = body.removesuffix("\n").split("\n")
    if not all(line.startswith(f"{n}| ") for n, line in enumerate(lines, first)):
        return None
    return f"line {first}" if len(lines) == 1 else f"lines {first}-{first + len(lines) - 1}"


def _observation_breadcrumb(call_info: tuple[str, str] | None, content: str) -> str:
    line_count = len(content.splitlines()) or 1
    lines_label = f"{line_count} line{'s' if line_count != 1 else ''}"
    label = "tool"
    target = ""
    if call_info is not None:
        name, raw_args = call_info
        label = name or "tool"
        try:
            args = json.loads(raw_args)
        except ValueError:
            args = None
        if isinstance(args, dict):
            if label == "read_file" and args.get("numbered", True) is True:
                lines_label = _numbered_read_span(content) or lines_label
            raw_target = (
                args.get("path")
                or args.get("command")
                or args.get("content_query")
                or args.get("url")
            )
            if isinstance(raw_target, str) and raw_target.strip():
                flat = " ".join(raw_target.split())
                target = f" {flat[:47]}…" if len(flat) > 48 else f" {flat}"
    exit_note = ""
    if label == "shell_execute":
        _, sep, code = content.rpartition("Return code:")
        if sep and code.strip().splitlines():
            exit_code = code.strip().splitlines()[0].strip()
            if exit_code.removeprefix("-").isdigit():
                exit_note = f"exit {exit_code}, "
    hint = (
        f"Use read_tool_output with output_id={output_id(content)} if needed."
        if len(content) > INLINE_CHARS
        else "Re-read or re-run if needed."
    )
    return f"{TOOL_OUTPUT_MASKED_PREFIX} {label}{target} ({exit_note}{lines_label}). {hint}]"


def mask_old_observations(
    history: list[dict[str, Any]],
    keep_results: int = KEEP_RECENT_OBSERVATIONS,
    min_chars: int = MIN_MASKABLE_OBSERVATION_CHARS,
) -> tuple[Compaction, int]:
    """Replace bulky tool outputs older than *keep_results* with 1-line breadcrumbs.

    Returns ``(Compaction, estimated_tokens_saved)``. Preserves conversation structure,
    user messages, assistant reasoning/tool calls, and recent observations verbatim.
    """
    tools = [i for i, message in enumerate(history) if message.get("role") == "tool"]
    older = tools[: max(len(tools) - keep_results, 0)]
    rewritten = list(history)
    archived: list[dict[str, Any]] = []
    chars_saved = 0
    calls = _result_calls(history)
    for index in older:
        message = history[index]
        content = message.get("content")
        if (
            not isinstance(content, str)
            or is_masked_tool_output(content)
            or len(content) < min_chars
        ):
            continue
        call = calls.get(index)
        if _is_short_todo(call, content):
            continue
        stub = _observation_breadcrumb(call, content)
        if len(stub) >= len(content):
            continue
        archived.append(message)
        rewritten[index] = _masked(message, stub)
        chars_saved += len(
            preview_output(content, focus_line=message.get("progress", {}).get("focus_line"))
        ) - len(stub)
    if archived and any(history[i].get("progress", {}).get("repeat_read") for i in tools):
        # Masking the first copy may expand a later reference back to full text.
        def tool_chars(messages: list[dict[str, Any]]) -> int:
            return sum(
                len(m["content"]) for m in outgoing_messages(messages) if m["role"] == "tool"
            )

        chars_saved = max(0, tool_chars(history) - tool_chars(rewritten))
    return Compaction(rewritten, archived), chars_saved // CHARS_PER_TOKEN


def automatic_mask(
    history: list[dict[str, Any]],
    used: int | None,
    total: int | None,
    summary_threshold: float,
) -> Compaction | None:
    """Choose local masking only when it can keep the next request below summary size."""
    if used is None or total is None or total <= 0:
        return None
    current = used + pending_tokens(history)
    mask_limit = threshold_tokens(total, masking_threshold(summary_threshold))
    if current < mask_limit:
        return None
    summary_limit = threshold_tokens(total, summary_threshold)
    masked, saved = mask_old_observations(history)
    if saved <= 0 or current - saved >= summary_limit:
        # Nothing reclaimable, or masking cannot keep the next request below the summary
        # limit: leave it to the summary path. This is the hard overflow-safety contract.
        return None
    # A mask rewrites tool outputs near the start of the kept window, invalidating the
    # prefix KV cache for the whole suffix, so require each mask to reclaim a meaningful
    # batch before busting the cache. The one exception: once we are at/above the summary
    # limit, masking MUST fire if it brings us under (the guard above already proved it
    # does), because the alternative is a far costlier LLM summary -- so the floor is
    # waived there and never blocks a mask that is actually needed to avoid overflow.
    if current < summary_limit:
        min_batch = max(1, int(MIN_AUTO_MASK_SHARE * total))
        if saved < min_batch:
            return None
    return masked
