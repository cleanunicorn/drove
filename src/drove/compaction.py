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

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from drove.chat_images import content_text

CompactionKind = Literal["summary", "tools"]

# Most recent tool results kept verbatim by a manual /compact tools command.
KEEP_TOOL_RESULTS = 2
# Most recent tool observations kept verbatim by automatic Tier-1 observation masking.
KEEP_RECENT_OBSERVATIONS = 6
# Minimum character length of an older tool observation worth masking automatically.
MIN_MASKABLE_OBSERVATION_CHARS = 300
# Minimum character length of an older assistant tool argument or thinking block worth masking.
MIN_MASKABLE_ARG_CHARS = 500
MIN_MASKABLE_THINKING_CHARS = 300
# Per-item character budget in the summary request, so a context that is already
# nearly full does not overflow again while being summarised.
TOOL_RESULT_PREVIEW = 2000
TOOL_ARGUMENTS_PREVIEW = 500
# Characters per token used to estimate tool output the endpoint has not counted yet.
CHARS_PER_TOKEN = 4
# A mid-turn summary must replace at least this share of the history's characters.
MIN_SUMMARY_SHARE = 0.25
# Minimum share of the context window that automatic masking must reclaim before it
# is worth firing, so KV-cache invalidation happens in substantial batches. Every mask
# rewrites older entries in the kept window, which busts llama-server's prompt (KV
# prefix) cache for the whole suffix and forces a large re-ingestion; on a single-user
# local server that re-ingestion latency dominates, so we prefer to mask rarely and
# reclaim a lot each time.
MIN_AUTO_MASK_SHARE = 0.15
# Minimum share of the context window that masking must reclaim even at/above the
# summary limit. Without a ceiling floor, masking 1-2 tiny observations drops context
# just under 85% and busts the entire KV prefix cache every few steps instead of letting
# a clean summary compaction reset the window.
MIN_CEILING_MASK_SHARE = 0.08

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
    masked_arg_ids: tuple[str, ...] = ()
    masked_thinking_ids: tuple[str, ...] = ()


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


def _stub_tool_call_arguments(name: str, raw_arguments: str) -> str | None:
    """Compact valid JSON replacement for bulky older write/edit/todo tool arguments."""
    try:
        parsed = json.loads(raw_arguments, parse_constant=_reject_constant)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    if name == "write_file":
        content = parsed.get("content")
        path = parsed.get("path", "")
        if isinstance(content, str) and len(raw_arguments) >= MIN_MASKABLE_ARG_CHARS:
            return json.dumps(
                {
                    "path": path,
                    "content": f"[wrote {len(content):,} chars; omitted from older context]",
                }
            )
    elif name == "edit_file":
        path = parsed.get("path", "")
        if len(raw_arguments) >= MIN_MASKABLE_ARG_CHARS:
            return json.dumps({"path": path, "note": "[earlier edit omitted from older context]"})
    elif name == "todo_write":
        return json.dumps({"todos": [], "note": "[superseded by later todo_write]"})
    return None


def _outgoing_call(call: Any, *, masked_args: set[str] | None = None) -> Any:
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
    if not isinstance(function, dict):
        return call
    raw_arguments = function.get("arguments")
    if not _valid_arguments(raw_arguments):
        return {**call, "function": {**function, "arguments": "{}"}}
    call_id = call.get("id")
    if masked_args and isinstance(call_id, str) and call_id in masked_args:
        stub = _stub_tool_call_arguments(str(function.get("name", "")), str(raw_arguments))
        if stub is not None:
            return {**call, "function": {**function, "arguments": stub}}
    return call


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
    templates retain reasoning continuity and prefix KV-cache alignment unless
    tier-1 masking already stripped it.
    """
    progress = message.get("progress")
    raw_masked = progress.get("masked_args") if isinstance(progress, dict) else None
    masked_args = (
        {cid for cid in raw_masked if isinstance(cid, str)}
        if isinstance(raw_masked, list)
        else None
    )
    masked_thinking = isinstance(progress, dict) and progress.get("masked_thinking") is True
    message = _without_tool_runs(message)
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        updated_calls = [_outgoing_call(call, masked_args=masked_args) for call in calls]
        if any(new is not old for new, old in zip(updated_calls, calls, strict=True)):
            message = {**message, "tool_calls": updated_calls}
    if (
        keep_thinking
        and not masked_thinking
        and message.get("role") == "assistant"
        and "reasoning_content" not in message
    ):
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
    for index, msg in enumerate(messages):
        item = outgoing_message(msg, keep_thinking=last_user >= 0 and index > last_user)
        if msg.get("role") == "user" and not msg.get("automated_check"):
            visible.clear()
        if msg.get("role") == "tool":
            content = _prompt_result(msg, visible)
            if content != msg.get("content"):
                item = {**item, "content": content}
        outgoing.append(item)
    return outgoing


def _prompt_result(
    message: dict[str, Any], visible: set[str], *, preview: int | None = None
) -> str:
    """Only point to a full result that survived the latest compaction."""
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
    if preview is not None:
        content = _clip(content, preview)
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


def _output_key(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()


def _masked(message: dict[str, Any], stub: str) -> dict[str, Any]:
    """*message* with *stub* for its output, and a local key to find the original by."""
    progress = {**message.get("progress", {}), "output_key": _output_key(message["content"])}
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
            output_key = message.get("progress", {}).get("output_key")
            positions[message["tool_call_id"], output_key].append(i)

    originals: dict[ResultKey, list[str]] = defaultdict(list)
    ambiguous: set[ResultKey] = set()
    for archive in archives:
        if archive["kind"] != "tools":
            continue
        batch: dict[ResultKey, list[str]] = defaultdict(list)
        for tool in archive["messages"]:
            if tool.get("role") == "tool" and isinstance(tool.get("content"), str):
                call_id, content = tool["tool_call_id"], tool["content"]
                exact = (call_id, _output_key(content))
                batch[exact if exact in positions else (call_id, None)].append(content)
        for identity, contents in batch.items():
            if identity[1] is None and identity in originals:
                ambiguous.add(identity)
            originals[identity].extend(contents)

    restored = list(messages)
    restored_ids: set[str] = set()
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
            restored_ids.add(identity[0])

    # Clear assistant-side masking flags when restoring all compactions or when
    # undoing a specific tools compaction. Newer records list the exact call IDs
    # they masked; older records fall back to restored tool IDs (or all if empty).
    target_arg_ids: set[str] = set()
    target_thinking_ids: set[str] = set()
    has_explicit_targets = False
    for archive in archives:
        if archive.get("kind") != "tools":
            continue
        for key, dest in (
            ("masked_args", target_arg_ids),
            ("masked_thinking", target_thinking_ids),
        ):
            raw = archive.get(key)
            if isinstance(raw, list):
                has_explicit_targets = True
                dest.update(cid for cid in raw if isinstance(cid, str))

    clear_all_assistant_masks = not undo_latest or (not has_explicit_targets and not restored_ids)
    for i, message in enumerate(restored):
        if message.get("role") != "assistant":
            continue
        progress = message.get("progress")
        if not isinstance(progress, dict) or (
            "masked_args" not in progress and "masked_thinking" not in progress
        ):
            continue
        call_ids = {
            c["id"]
            for c in message.get("tool_calls", [])
            if isinstance(c, dict) and isinstance(c.get("id"), str)
        }
        cleaned = dict(progress)
        changed = False
        if clear_all_assistant_masks:
            removed_args = cleaned.pop("masked_args", None) is not None
            removed_thinking = cleaned.pop("masked_thinking", None) is not None
            changed = removed_args or removed_thinking
        elif has_explicit_targets:
            existing_args = cleaned.get("masked_args")
            if isinstance(existing_args, list) and target_arg_ids:
                kept = [
                    cid
                    for cid in existing_args
                    if isinstance(cid, str) and cid not in target_arg_ids
                ]
                if len(kept) != len(existing_args):
                    changed = True
                    if kept:
                        cleaned["masked_args"] = kept
                    else:
                        cleaned.pop("masked_args", None)
            if cleaned.get("masked_thinking") is True and (call_ids & target_thinking_ids):
                cleaned.pop("masked_thinking", None)
                changed = True
        elif call_ids & restored_ids:
            removed_args = cleaned.pop("masked_args", None) is not None
            removed_thinking = cleaned.pop("masked_thinking", None) is not None
            changed = removed_args or removed_thinking
        if not changed:
            continue
        updated = {k: v for k, v in message.items() if k != "progress"}
        if cleaned:
            updated["progress"] = cleaned
        restored[i] = updated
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
        # Count references and checkpoint notices as the endpoint sees them.
        pending_messages = outgoing_messages(history)[start:]
    pending = sum(len(content_text(m.get("content"))) for m in pending_messages)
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
    {"thinking", "summary", "model", "stopped", "snapshot", "automated_check", "restated"}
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


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}… [{len(text) - limit:,} more characters]"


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
        if (
            isinstance(content, str)
            and not is_masked_tool_output(content)
            and len(content) > len(TOOL_OUTPUT_DROPPED)
        ):
            archived.append(message)
            rewritten[index] = _masked(message, TOOL_OUTPUT_DROPPED)
    return Compaction(rewritten, archived)


def _observation_breadcrumb(call_info: tuple[str, str] | None, content: str) -> str:
    line_count = len(content.splitlines()) or 1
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
    elif label == "read_file":
        lines_list = content.splitlines()
        first_num = (
            lines_list[0].split("|", 1)[0].strip() if lines_list and "|" in lines_list[0] else ""
        )
        last_line = next(
            (
                ln
                for ln in reversed(lines_list)
                if "|" in ln and ln.split("|", 1)[0].strip().isdigit()
            ),
            "",
        )
        last_num = last_line.split("|", 1)[0].strip() if last_line else ""
        if first_num.isdigit() and last_num.isdigit():
            exit_note = f"lines {first_num}-{last_num}, "
    lines_label = f"{line_count} line{'s' if line_count != 1 else ''}"
    action_hint = (
        "Only re-read a narrow line range if a specific detail is missing."
        if label == "read_file"
        else "Re-read or re-run if needed."
    )
    return f"{TOOL_OUTPUT_MASKED_PREFIX} {label}{target} ({exit_note}{lines_label}). {action_hint}]"


def _outgoing_chars(messages: list[dict[str, Any]]) -> int:
    return len(json.dumps(outgoing_payload_messages(messages), ensure_ascii=False))


def mask_old_observations(
    history: list[dict[str, Any]],
    keep_results: int = KEEP_RECENT_OBSERVATIONS,
    min_chars: int = MIN_MASKABLE_OBSERVATION_CHARS,
) -> tuple[Compaction, int]:
    """Replace bulky tool outputs older than *keep_results* with 1-line breadcrumbs.

    Also marks older bulky assistant tool arguments (``write_file``, ``edit_file``,
    superseded ``todo_write``) and older active-turn ``thinking`` blocks for omission
    from outgoing requests while preserving the originals on disk.

    Returns ``(Compaction, estimated_tokens_saved)``. Preserves conversation structure,
    user messages, and recent observations verbatim.
    """
    tools = [i for i, message in enumerate(history) if message.get("role") == "tool"]
    older = tools[: max(len(tools) - keep_results, 0)]
    if not older:
        return Compaction(list(history), []), 0

    cutoff = older[-1]
    rewritten = list(history)
    archived: list[dict[str, Any]] = []
    calls_by_id: dict[str, tuple[str, str]] = {}

    # Track the latest todo_write call so older superseded ones can be stubbed,
    # and check which tool calls succeeded so we never hide arguments of a failed edit.
    last_todo_call_id: str | None = None
    last_user = -1
    tool_failed_by_id: dict[str, bool] = {}
    for index, message in enumerate(history):
        role = message.get("role")
        if role == "user" and not message.get("automated_check"):
            last_user = index
        elif role == "assistant":
            runs = message.get("tool_runs") or []
            for idx, call in enumerate(message.get("tool_calls", [])):
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    call_id = call["id"]
                    fn = call.get("function", {})
                    if isinstance(fn, dict) and fn.get("name") == "todo_write":
                        last_todo_call_id = call_id
                    if idx < len(runs) and isinstance(runs[idx], dict):
                        if runs[idx].get("state") in {"failed", "denied", "stopped"}:
                            tool_failed_by_id[call_id] = True
        elif role == "tool":
            cid = message.get("tool_call_id")
            text = message.get("content")
            if isinstance(cid, str) and isinstance(text, str) and text.startswith("Error:"):
                tool_failed_by_id[cid] = True

    assistant_changed = False
    newly_masked_args: list[str] = []
    newly_masked_thinking: list[str] = []
    for index, message in enumerate(history):
        if index > cutoff:
            break
        role = message.get("role")
        if role != "tool":
            calls_by_id.clear()
        if role == "assistant":
            progress = dict(message.get("progress") or {})
            existing_masked = progress.get("masked_args")
            masked_ids: list[str] = (
                [cid for cid in existing_masked if isinstance(cid, str)]
                if isinstance(existing_masked, list)
                else []
            )
            masked_set = set(masked_ids)
            updated_assistant = False
            first_call_id: str | None = None
            for call in message.get("tool_calls", []):
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    fn = call.get("function", {})
                    if isinstance(fn, dict):
                        name = str(fn.get("name", ""))
                        raw_args = str(fn.get("arguments", ""))
                        call_id = call["id"]
                        if first_call_id is None:
                            first_call_id = call_id
                        calls_by_id[call_id] = (name, raw_args)
                        if call_id in masked_set or tool_failed_by_id.get(call_id, False):
                            continue
                        if name == "todo_write" and call_id == last_todo_call_id:
                            continue
                        stub_args = _stub_tool_call_arguments(name, raw_args)
                        if stub_args is not None and len(stub_args) < len(raw_args):
                            masked_ids.append(call_id)
                            masked_set.add(call_id)
                            newly_masked_args.append(call_id)
                            updated_assistant = True
            thinking = message.get("thinking")
            if (
                last_user >= 0
                and index > last_user
                and isinstance(thinking, str)
                and len(thinking) >= MIN_MASKABLE_THINKING_CHARS
                and progress.get("masked_thinking") is not True
            ):
                progress["masked_thinking"] = True
                if first_call_id is not None:
                    newly_masked_thinking.append(first_call_id)
                updated_assistant = True
            if updated_assistant:
                if masked_ids:
                    progress["masked_args"] = masked_ids
                rewritten[index] = {**message, "progress": progress}
                assistant_changed = True
            continue
        if role != "tool":
            continue
        content = message.get("content")
        if (
            not isinstance(content, str)
            or is_masked_tool_output(content)
            or len(content) < min_chars
        ):
            continue
        call_id = message.get("tool_call_id")
        stub = _observation_breadcrumb(
            calls_by_id.get(call_id) if isinstance(call_id, str) else None,
            content,
        )
        if len(stub) >= len(content):
            continue
        archived.append(message)
        rewritten[index] = _masked(message, stub)

    if not archived and not assistant_changed:
        return Compaction(list(history), []), 0
    chars_saved = max(0, _outgoing_chars(history) - _outgoing_chars(rewritten))
    return (
        Compaction(
            rewritten,
            archived,
            tuple(newly_masked_args),
            tuple(newly_masked_thinking),
        ),
        chars_saved // CHARS_PER_TOKEN,
    )


def automatic_mask(
    history: list[dict[str, Any]],
    used: int | None,
    total: int | None,
    summary_threshold: float,
) -> Compaction | None:
    """Choose local masking only when it reclaims meaningful headroom below summary size."""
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
    # Below the summary limit require a substantial batch (MIN_AUTO_MASK_SHARE = 15%)
    # before busting the prefix KV cache. At/above the summary limit, still require
    # meaningful headroom (MIN_CEILING_MASK_SHARE = 8%) so we never bust a nearly-full
    # KV cache for 1-2 tiny messages and thrash every step; if older observations cannot
    # reclaim at least 8%, yield to a clean summary compaction instead.
    min_share = MIN_AUTO_MASK_SHARE if current < summary_limit else MIN_CEILING_MASK_SHARE
    min_batch = max(1, int(min_share * total))
    if saved < min_batch:
        return None
    return masked
