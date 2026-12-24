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
results with a short stub, which keeps each call paired with its result. After an
automatic one, :func:`outgoing_messages` also leaves out the reasoning and shortens the
long arguments of the calls before the newest stub; the history itself keeps them.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from drove.chat_images import content_text
from drove.tools import launched_task

CompactionKind = Literal["summary", "tools"]

# Most recent tool results kept verbatim by a manual /compact tools command.
KEEP_TOOL_RESULTS = 2
# Most recent tool observations kept verbatim by automatic Tier-1 observation masking.
KEEP_RECENT_OBSERVATIONS = 6
# Minimum character length of an older tool observation worth masking automatically.
MIN_MASKABLE_OBSERVATION_CHARS = 300
# Per-item character budget in the summary request, so a context that is already
# nearly full does not overflow again while being summarised.
TOOL_RESULT_PREVIEW = 2000
# The part of it taken from the end of the output, where the outcome of a command is.
TOOL_RESULT_TAIL = 500
TOOL_ARGUMENTS_PREVIEW = 500
# Characters per token used to estimate tool output the endpoint has not counted yet.
CHARS_PER_TOKEN = 4
# A mid-turn summary must replace at least this share of the history's characters.
MIN_SUMMARY_SHARE = 0.25
# Automatic masking starts at this share of the context window.
MASK_THRESHOLD = 0.80
# Minimum share of the context window that an automatic mask must reclaim. A mask rewrites
# the prompt near its start, so llama-server has to process everything after that again,
# which takes over a minute on a large local context. Without the floor, a session near the
# summary limit masks one result per step and pays that every time. Replaying saved
# sessions, a summary at that point costs less than a run of small masks.
MIN_AUTO_MASK_SHARE = 0.15

SUMMARY_HEADER = "Summary of the earlier conversation (older turns were compacted):"
TOOL_OUTPUT_DROPPED = "[Tool output removed from context by /compact tools.]"
TOOL_OUTPUT_MASKED_PREFIX = "[Tool output masked from context:"
# Before the newest masked output, longer strings in tool-call arguments are sent as
# this many leading characters: enough to recognise the call, not to repeat its payload.
ELIDED_ARGUMENT_CHARS = 200
# Shorter strings are not worth cutting.
MIN_ELIDABLE_ARGUMENT_CHARS = 400
_ELIDED_ARGUMENT = re.compile(r"\[[\d,]+ characters left out of context\]")
# Marks the copy of a turn's user message carried after a mid-turn summary; the
# original is archived, so exports and replays of the full conversation skip it.
RESTATED = "restated"
_SUMMARY_RULES = (
    "Keep the user's goals and constraints, decisions made, facts learned, file "
    "paths, commands, code identifiers, errors, what has been done so far, and the "
    "open tasks and next step. Keep every refusal that trying again cannot change, such "
    "as something the user ruled out, a permission denied for good, or a block only "
    "another person can lift: quote its message exactly and say what it rules out. "
    "Omit pleasantries and anything superseded. Write "
    "concise Markdown, under 800 words, and reply with the summary only. Use headings "
    "Goal, Constraints, Changes, Verification, Blocked (if anything is), and Next steps."
)
SUMMARY_INSTRUCTIONS = (
    "You compress chat transcripts. The summary you write replaces the whole "
    "conversation: the assistant continues from it alone, possibly in the middle of a "
    f"task. {_SUMMARY_RULES}"
)
# The same request as the last message of the conversation itself, see cached_summary_options().
SUMMARY_PROMPT = (
    "[Context limit] Stop working on the task here: do not continue it, and do not call "
    "any tool. Write a summary of the whole conversation above, including any earlier "
    "summary in the system message. It replaces the conversation: you will continue from "
    "it alone, possibly in the middle of the task. The rest of the system message stays, "
    f"so do not repeat it. {_SUMMARY_RULES}"
)
# Room for the reply to SUMMARY_PROMPT. The conversation nearly fills the window by then, so
# the reply needs a cap. Summaries measured on real sessions had up to 2,400 tokens of text,
# after anything from 600 to 9,600 tokens of reasoning.
SUMMARY_TEXT_TOKENS = 3072
SUMMARY_REASONING_TOKENS = 4096
MIN_SUMMARY_REASONING_TOKENS = 1024
# For the prompt itself, the template around it, and an estimate that is a little too low.
SUMMARY_MARGIN_TOKENS = 768
# A tool call written as text, which is what llama-server returns with tool_choice "none".
# Taking one for the summary would replace the conversation with it, while rejecting a real
# summary only costs a second request, so an example of a call in a summary counts too.
_CALL_TEXT = re.compile(
    r"<tool_call>\s*[{<]"
    r"|^[ \t]*(?:<tool_call|<function=|<invoke\b|<\|tool_call|<｜tool|\[TOOL_CALLS\])"
    r"|^[ \t]*\[?\s*\{\s*\"name\"\s*:\s*\"[^\"]*\"\s*,\s*\"(?:arguments|parameters)\"\s*:"
    r"|^[ \t]*\[?\s*\{\s*\"type\"\s*:\s*\"function\"\s*,\s*\"(?:name|function)\"\s*:"
    r"|\A\s*\{\s*\"name\"\s*:",
    re.MULTILINE,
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


def _elide(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MIN_ELIDABLE_ARGUMENT_CHARS:
        left = len(value) - ELIDED_ARGUMENT_CHARS
        return f"{value[:ELIDED_ARGUMENT_CHARS]}… [{left:,} characters left out of context]"
    if isinstance(value, list):
        return [_elide(item) for item in value]
    if isinstance(value, dict):
        return {key: _elide(item) for key, item in value.items()}
    return value


def _elided_call(call: Any) -> Any:
    """*call* with long argument strings cut short. Expects :func:`_outgoing_call` output.

    Arguments that would not survive being written again are sent whole: a number too big
    for a float would become ``Infinity``, and an escaped lone surrogate has no UTF-8 form.
    """
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict):
        return call
    arguments = function.get("arguments")
    if not isinstance(arguments, str) or len(arguments) <= MIN_ELIDABLE_ARGUMENT_CHARS:
        return call
    parsed = json.loads(arguments)
    elided = _elide(parsed)
    if elided == parsed:
        return call
    try:
        shortened = json.dumps(elided, ensure_ascii=False, allow_nan=False)
        shortened.encode("utf-8")
    except ValueError:
        return call
    return {**call, "function": {**function, "arguments": shortened}}


def has_elided_argument(name: str, arguments: str) -> bool:
    """Whether a new call copied the placeholder of an elided one instead of real text."""
    if _ELIDED_ARGUMENT.search(arguments) is None:
        return False
    if name != "edit_file":
        return True
    # The text to replace is matched against the file, never written to it, and a file may
    # really contain the placeholder.
    try:
        kept = json.loads(
            arguments, object_hook=lambda o: {k: v for k, v in o.items() if k != "old_string"}
        )
    except ValueError:
        return True
    return _ELIDED_ARGUMENT.search(json.dumps(kept)) is not None


def _without_tool_runs(message: dict[str, Any]) -> dict[str, Any]:
    """Local execution metadata belongs neither in the prompt nor its size estimate."""
    if "tool_runs" not in message and "progress" not in message:
        return message
    return {k: v for k, v in message.items() if k not in {"tool_runs", "progress"}}


def outgoing_message(message: dict[str, Any], *, keep_thinking: bool = False) -> dict[str, Any]:
    """Return *message* as the endpoint should see it.

    The summary is joined to the content, and tool calls whose arguments are not a
    JSON object carry ``{}`` instead (the saved message keeps the original). When
    *keep_thinking* is True (see :func:`outgoing_messages`), non-empty saved
    ``thinking`` is exposed as ``reasoning_content`` so interleaved-thinking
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


def outgoing_messages(
    messages: list[dict[str, Any]], *, keep_reasoning: bool = False
) -> list[dict[str, Any]]:
    """Transform *messages* for an outgoing chat request.

    With *keep_reasoning*, for local endpoints, the reasoning of every turn with tool calls is
    sent. Without it, only that of the active turn is: some remote APIs charge for the rest or
    reject it, and some reject a turn that lacks part of its own.
    Dropping it when a turn ends would change the prompt from the start of that turn, and
    llama-server would have to process all of it again before the next reply. In a turn without
    tool calls that is one answer, which is not worth the context its reasoning takes.

    Steps before the newest automatically masked output lose the bulk of their call arguments
    and, with *keep_reasoning*, their reasoning too; before one that /compact tools dropped,
    only their reasoning. Nothing else moves that boundary, so the prompt prefix changes only when a
    mask has already invalidated it, and undoing the mask undoes this.
    """
    last_user = masked_until = dropped_until = -1
    turns: list[int] = []  # for each message, the user message that began its turn
    with_calls: set[int] = set()
    for index, msg in enumerate(messages):
        if msg.get("role") == "user" and not msg.get("automated_check"):
            last_user = index
        elif msg.get("tool_calls"):
            with_calls.add(last_user)
        elif msg.get("role") == "tool" and _was_masked(msg):
            if msg.get("content") == TOOL_OUTPUT_DROPPED:
                dropped_until = index
            elif is_masked_tool_output(msg.get("content")):
                masked_until = index
        turns.append(last_user)
    if keep_reasoning:
        reasoning_after = max(masked_until, dropped_until)
    else:
        reasoning_after = last_user if last_user >= 0 else len(messages)
    with_calls.add(last_user)  # the active turn may still get some
    outgoing = []
    visible: set[str] = set()
    for index, msg in enumerate(messages):
        elided = index < masked_until
        item = outgoing_message(
            msg, keep_thinking=index > reasoning_after and turns[index] in with_calls
        )
        if elided and isinstance(calls := item.get("tool_calls"), list):
            item["tool_calls"] = [_elided_call(call) for call in calls]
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


def _output_key(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()


def _masked(message: dict[str, Any], stub: str) -> dict[str, Any]:
    """*message* with *stub* for its output, and a local key to find the original by."""
    progress = {**message.get("progress", {}), "output_key": _output_key(message["content"])}
    return {**message, "content": stub, "progress": progress}


def _was_masked(message: dict[str, Any]) -> bool:
    """Whether :func:`_masked` made *message*. A tool can print a stub, but not set the key."""
    return "output_key" in message.get("progress", {})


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
        # Count references and checkpoint notices as the endpoint sees them.
        pending_messages = outgoing_messages(history)[start:]
    pending = sum(len(content_text(m.get("content"))) for m in pending_messages)
    return pending // CHARS_PER_TOKEN


def threshold_tokens(total: int, threshold: float) -> int:
    """First integer token count that reaches the configured fraction."""
    return math.ceil(threshold * total)


def masking_threshold(summary_threshold: float) -> float:
    """Try local masking at 80%, or earlier if the user set a lower summary limit."""
    return min(MASK_THRESHOLD, summary_threshold)


def past_threshold(used: int | None, pending: int, total: int | None, threshold: float) -> bool:
    """Whether *used* plus *pending* tokens reach *threshold* of a *total* context."""
    if used is None or total is None or total <= 0:
        return False
    return used + pending >= threshold_tokens(total, threshold)


_LOCAL_ONLY_KEYS = frozenset(
    {"thinking", "summary", "model", "stopped", "snapshot", "automated_check", "restated"}
)


def outgoing_payload_messages(
    messages: list[dict[str, Any]], *, keep_reasoning: bool = False
) -> list[dict[str, Any]]:
    """Outgoing message dicts stripped of local-only persistence metadata."""
    return [
        {k: v for k, v in msg.items() if k not in _LOCAL_ONLY_KEYS}
        for msg in outgoing_messages(messages, keep_reasoning=keep_reasoning)
    ]


def worth_summarising(
    history: list[dict[str, Any]], span: slice, *, keep_reasoning: bool = False
) -> bool:
    """Whether ``history[span]`` holds enough of the text for a mid-turn summary to pay.

    When the kept tool call dominates, summarising after every call gains little.
    """
    outgoing = outgoing_payload_messages(history, keep_reasoning=keep_reasoning)

    def chars(messages: list[dict[str, Any]]) -> int:
        return len(json.dumps(messages, ensure_ascii=False))

    total = chars(outgoing)
    return total > 0 and chars(outgoing[span]) >= MIN_SUMMARY_SHARE * total


def _clip(text: str, limit: int, *, tail: int = 0) -> str:
    if len(text) <= limit:
        return text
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


def cached_summary_options(
    history: list[dict[str, Any]], used: int | None, total: int | None, model: str
) -> dict[str, Any] | None:
    """Request fields for a summary that continues the prompt the server has cached, or None.

    llama-server reuses only the unchanged start of a prompt. :func:`summary_request` has
    another system message and no tools, so all of it is new. Sending the conversation as it
    is, followed by :data:`SUMMARY_PROMPT`, leaves only that message to process. The tools
    have to stay, because templates render them first; ``tool_choice`` changes how
    llama-server reads the reply, not the prompt. The reasoning budget acts on sampling, so
    it does not change the prompt either.

    None when the reply may not fit after *used* tokens and the pending tool results, when
    either size is unknown, or when *model* did not write the last reply and so has nothing
    cached. Ask with :func:`summary_request` then.
    """
    if used is None or total is None:
        return None
    last = next((m for m in reversed(history) if m.get("role") == "assistant"), None)
    if last is None or last.get("model", model) != model:
        return None
    pending = pending_tokens(history)
    # Code and logs often take more tokens than the estimate.
    room = total - used - pending - pending // 4 - SUMMARY_MARGIN_TOKENS
    reasoning = min(SUMMARY_REASONING_TOKENS, room - SUMMARY_TEXT_TOKENS)
    if reasoning < MIN_SUMMARY_REASONING_TOKENS:
        return None
    return {
        "tool_choice": "none",
        "max_tokens": SUMMARY_TEXT_TOKENS + reasoning,
        "reasoning_budget_tokens": reasoning,
    }


def with_summary_prompt(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """*messages* followed by :data:`SUMMARY_PROMPT`.

    It is marked as automated because it is not a new user turn, which could change how
    the turn before it is sent.
    """
    return [*messages, {"role": "user", "content": SUMMARY_PROMPT, "automated_check": True}]


def is_tool_call_text(reply: str) -> bool:
    """Whether *reply* contains a tool call written out as text."""
    return _CALL_TEXT.search(reply) is not None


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
    if label == "shell_execute" and (task_id := launched_task(content)):
        # Its result is read by this ID, so dropping it would mean running it again.
        return (
            f"{TOOL_OUTPUT_MASKED_PREFIX} {label}{target}. It went on as background task"
            f" {task_id}.]"
        )
    if label == "shell_execute":
        _, sep, code = content.rpartition("Return code:")
        if sep and code.strip().splitlines():
            exit_code = code.strip().splitlines()[0].strip()
            if exit_code.removeprefix("-").isdigit():
                exit_note = f"exit {exit_code}, "
    lines_label = f"{line_count} line{'s' if line_count != 1 else ''}"
    return (
        f"{TOOL_OUTPUT_MASKED_PREFIX} {label}{target} ({exit_note}{lines_label})."
        " Re-read or re-run if needed.]"
    )


def mask_old_observations(
    history: list[dict[str, Any]],
    keep_results: int = KEEP_RECENT_OBSERVATIONS,
    min_chars: int = MIN_MASKABLE_OBSERVATION_CHARS,
    *,
    keep_reasoning: bool = False,
) -> tuple[Compaction, int]:
    """Replace bulky tool outputs older than *keep_results* with 1-line breadcrumbs.

    Returns ``(Compaction, estimated_tokens_saved)``. Preserves conversation structure,
    user messages, assistant reasoning/tool calls, and recent observations verbatim.
    """
    tools = [i for i, message in enumerate(history) if message.get("role") == "tool"]
    older = tools[: max(len(tools) - keep_results, 0)]
    rewritten = list(history)
    archived: list[dict[str, Any]] = []
    calls_by_id: dict[str, tuple[str, str]] = {}
    for index, message in enumerate(history):
        if not older or index > older[-1]:
            break
        if message.get("role") != "tool":
            calls_by_id.clear()
        if message.get("role") == "assistant":
            for call in message.get("tool_calls", []):
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    fn = call.get("function", {})
                    if isinstance(fn, dict):
                        calls_by_id[call["id"]] = (
                            str(fn.get("name", "")),
                            str(fn.get("arguments", "")),
                        )
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if (
            not isinstance(content, str)
            or _was_masked(message)
            or len(content) < min_chars  # also skips stubs from sessions without the key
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
    if not archived:
        return Compaction(rewritten, archived), 0
    # Compare whole requests: masking also elides older arguments and reasoning, and may
    # expand a later reference to a masked read back to full text.
    before = _payload_chars(history, keep_reasoning)
    saved = max(0, before - _payload_chars(rewritten, keep_reasoning))
    return Compaction(rewritten, archived), saved // CHARS_PER_TOKEN


def _payload_chars(history: list[dict[str, Any]], keep_reasoning: bool) -> int:
    """Characters of *history* that vary with masking, as the endpoint sees them."""
    total = 0
    for message in outgoing_messages(history, keep_reasoning=keep_reasoning):
        total += len(content_text(message.get("content")))
        total += len(message.get("reasoning_content") or "")
        for call in message.get("tool_calls") or []:
            total += len(call.get("function", {}).get("arguments") or "")
    return total


def automatic_mask(
    history: list[dict[str, Any]],
    used: int | None,
    total: int | None,
    summary_threshold: float,
    *,
    min_share: float = MIN_AUTO_MASK_SHARE,
    keep_reasoning: bool = False,
) -> Compaction | None:
    """Mask older outputs when that frees *min_share* of the context and avoids a summary."""
    if used is None or total is None or total <= 0:
        return None
    current = used + pending_tokens(history)
    mask_limit = threshold_tokens(total, masking_threshold(summary_threshold))
    if current < mask_limit:
        return None
    summary_limit = threshold_tokens(total, summary_threshold)
    masked, saved = mask_old_observations(history, keep_reasoning=keep_reasoning)
    if saved < max(1, int(min_share * total)) or current - saved >= summary_limit:
        # Too little to be worth processing the prompt again, or not enough to stay below
        # the summary limit. Below that limit carry on as is; past it, summarise.
        return None
    return masked
