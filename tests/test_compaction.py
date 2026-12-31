"""Compaction: which turns are summarised, tool pairing, payloads and saved archives."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from drove.compaction import (
    RESTATED,
    SUMMARY_HEADER,
    TOOL_OUTPUT_DROPPED,
    TOOL_RESULT_PREVIEW,
    apply_summary,
    drop_tool_outputs,
    outgoing_message,
    past_threshold,
    pending_tokens,
    revert_compaction,
    summary_request,
    summary_span,
    turn_summary_span,
    worth_summarising,
)
from drove.session_export import full_conversation
from drove.sessions import list_all_sessions, load_session, new_session, save_session
from drove.tui.stream import ContextOverflowError, stream_chat_events


def tool_turn(n: int, output: str = "x" * 100) -> list[dict]:
    """One user turn in which the assistant calls a tool and then answers."""
    call = {"id": f"c{n}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    return [
        {"role": "user", "content": f"question {n}"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": f"c{n}", "content": output},
        {"role": "assistant", "content": f"answer {n}"},
    ]


def conversation(turns: int, system: str | None = "be brief") -> list[dict]:
    history = [{"role": "system", "content": system}] if system else []
    for n in range(1, turns + 1):
        history += tool_turn(n)
    return history


def assert_paired(history: list[dict]) -> None:
    """Every tool result follows the assistant message that called it, and vice versa."""
    open_calls: set[str] = set()
    for message in history:
        if message["role"] == "assistant":
            assert not open_calls, "a tool call lost its result"
            open_calls = {call["id"] for call in message.get("tool_calls", [])}
        elif message["role"] == "tool":
            assert message["tool_call_id"] in open_calls, "a tool result lost its call"
            open_calls.discard(message["tool_call_id"])
        else:
            assert not open_calls, "a tool call lost its result"
    assert not open_calls


def test_span_covers_the_whole_conversation_after_the_system_message():
    assert summary_span(conversation(4)) == slice(1, 17)
    # A single turn is compacted too: between turns nothing needs to stay verbatim.
    assert summary_span(conversation(1)) == slice(1, 5)
    assert summary_span(conversation(3, system=None)) == slice(0, 12)
    assert summary_span([{"role": "system", "content": "s"}]) is None
    assert summary_span([]) is None


def test_summary_replaces_the_whole_history_and_archives_originals():
    history = conversation(5)
    span = summary_span(history)
    assert span is not None
    result = apply_summary(history, span, "the gist")
    assert result.history == [{"role": "system", "content": "be brief", "summary": "the gist"}]
    assert result.archived == history[1:]
    assert_paired(result.archived)


def running_turn(steps: int, output: str = "x" * 100) -> list[dict]:
    """A user message and *steps* tool calls with their results, still in progress."""
    history: list[dict] = [{"role": "user", "content": "do the task", "snapshot": "s" * 40}]
    for n in range(steps):
        history += tool_turn(n, output)[1:3]
    return history


def test_turn_span_keeps_the_latest_call_and_carries_the_user_message():
    history = conversation(2) + running_turn(3)
    cut = turn_summary_span(history)
    assert cut is not None
    assert cut.carried == 9
    assert cut.span == slice(1, len(history) - 2)
    result = apply_summary(history, cut.span, "gist", cut.carried)
    head, carried, *rest = result.history
    assert head["summary"] == "gist"
    assert carried == {**history[9], RESTATED: True}
    assert rest == history[-2:]
    assert [m["role"] for m in result.history] == ["system", "user", "assistant", "tool"]
    assert_paired(result.history)
    assert result.archived == history[1:-2]


def test_turn_span_needs_something_besides_the_user_message():
    assert turn_summary_span(running_turn(1)) is None
    assert turn_summary_span([{"role": "system", "content": "s"}, *running_turn(1)]) is None
    assert turn_summary_span([{"role": "user", "content": "hi"}]) is None
    cut = turn_summary_span(running_turn(2))
    assert cut is not None and cut.span == slice(0, 3) and cut.carried == 0


def test_two_compactions_in_one_turn_export_the_user_message_once(tmp_path: Path):
    session = new_session("m", "be brief", endpoint="http://localhost:8080")
    history = conversation(1) + running_turn(3)
    original = list(history)
    for summary in ("FIRST", "SECOND"):
        cut = turn_summary_span(history)
        assert cut is not None
        request = summary_request(history, cut.span)
        if summary == "SECOND":
            assert "FIRST" in request[1]["content"]
            assert "do the task" in request[1]["content"]
        result = apply_summary(history, cut.span, summary, cut.carried)
        session.compactions.append(
            {"kind": "summary", "summary": summary, "messages": result.archived}
        )
        history = result.history + tool_turn(9 + len(session.compactions))[1:3]
    session.messages = history
    save_session(tmp_path, session)
    [loaded] = list_all_sessions(tmp_path)
    assert [m["content"] for m in loaded.messages if m["role"] == "user"] == ["do the task"]
    assert loaded.messages[1][RESTATED] is True
    assert loaded.message_count == 2
    assert loaded.title == "question 1"
    exported = full_conversation(loaded)
    assert [m.get("content") for m in exported if m["role"] == "user"] == [
        "question 1",
        "do the task",
    ]
    # Originals come back in their place, behind the live head (which carries the summary).
    assert exported[1 : len(original)] == original[1:]


def test_summary_without_a_system_prompt_adds_one_leading_system_message():
    history = conversation(3, system=None)
    span = summary_span(history)
    assert span is not None
    result = apply_summary(history, span, "gist")
    assert result.history[0] == {"role": "system", "content": "", "summary": "gist"}
    assert [m["role"] for m in result.history].count("system") == 1
    assert outgoing_message(result.history[0])["content"] == f"{SUMMARY_HEADER}\ngist"


def test_second_compaction_replaces_the_summary_and_feeds_the_old_one_in():
    history = conversation(4)
    first = apply_summary(history, summary_span(history), "FIRST")
    grown = first.history + tool_turn(5) + tool_turn(6)
    span = summary_span(grown)
    request = summary_request(grown, span)
    assert "FIRST" in request[1]["content"]
    second = apply_summary(grown, span, "SECOND")
    head = second.history[0]
    assert head == {"role": "system", "content": "be brief", "summary": "SECOND"}
    sent = outgoing_message(head)["content"]
    assert sent == f"be brief\n\n{SUMMARY_HEADER}\nSECOND"
    assert "FIRST" not in sent


def test_summary_request_clips_long_tool_output_and_has_no_tools():
    outcome = "HTTP 403: this device was removed by an administrator\nReturn code: 1"
    # Full inline observations can still exceed the smaller summary budget.
    output = "begin log\n" + "y" * 3000 + outcome
    history = conversation(1) + tool_turn(2, output=output)
    request = summary_request(history, summary_span(history))
    assert [m["role"] for m in request] == ["system", "user"]
    assert "question 1" in request[1]["content"] and "question 2" in request[1]["content"]
    assert len(request[1]["content"]) < TOOL_RESULT_PREVIEW + 2000
    assert "more characters" in request[1]["content"]
    assert "begin log" in request[1]["content"] and outcome in request[1]["content"]
    assert f"{len(output) - TOOL_RESULT_PREVIEW:,} more characters" in request[1]["content"]
    assert history[-2]["content"] == output


def test_drop_tool_outputs_keeps_latest_results_and_pairs():
    history = conversation(4)
    result = drop_tool_outputs(history)
    tools = [m for m in result.history if m["role"] == "tool"]
    assert [m["content"] for m in tools] == [TOOL_OUTPUT_DROPPED] * 2 + ["x" * 100] * 2
    assert [m["tool_call_id"] for m in result.archived] == ["c1", "c2"]
    assert len(result.history) == len(history)
    assert_paired(result.history)
    # Already-stubbed results are not archived twice.
    assert drop_tool_outputs(result.history).archived == []


def test_drop_tool_outputs_works_inside_one_long_turn():
    history = [{"role": "user", "content": "do it"}]
    for n in range(4):
        history += tool_turn(n)[1:3]
    result = drop_tool_outputs(history)
    assert len(result.archived) == 2


async def test_request_payload_joins_summary_and_strips_local_keys():
    seen: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, text="data: [DONE]\n\n")

    real = httpx.AsyncClient
    messages = [
        {"role": "system", "content": "be brief", "summary": "gist"},
        {"role": "user", "content": "hi", "restated": True},
        {"role": "assistant", "content": "ok", "tool_runs": [{"duration_ms": 120}]},
    ]
    for tools in (True, False):
        async for _ in stream_chat_events(
            base_url="http://x",
            model="m",
            messages=messages,
            client_factory=lambda **kw: real(transport=httpx.MockTransport(handle), **kw),
            tools=tools,
        ):
            pass
    with_tools, without_tools = seen
    assert with_tools["messages"][0] == {
        "role": "system",
        "content": f"be brief\n\n{SUMMARY_HEADER}\ngist",
    }
    assert "tools" in with_tools and "tools" not in without_tools
    assert with_tools["messages"][1] == {"role": "user", "content": "hi"}
    for payload in seen:
        assert payload["messages"][2] == {"role": "assistant", "content": "ok"}
    assert messages[0]["content"] == "be brief"


# Arguments a model actually streamed: its JSON escaping broke inside a shell command.
BROKEN_ARGUMENTS = (
    '{"command": "cd /tmp && while read -r c; do b=$(basename \\"$c\\"); '
    'curl -sS \\"https://example.com/$c\\" -o \\"chunks/$b\\"; done < chunks'
)


def call(call_id: str, arguments: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "run_shell", "arguments": arguments},
    }


@pytest.mark.parametrize(
    "arguments", [BROKEN_ARGUMENTS, "", "[1, 2]", '"text"', "null", '{"x": NaN}']
)
def test_outgoing_message_replaces_arguments_that_are_not_a_json_object(arguments: str):
    message = {"role": "assistant", "content": "", "tool_calls": [call("a", arguments)]}
    sent = outgoing_message(message)
    assert sent["tool_calls"] == [call("a", "{}")]
    assert message["tool_calls"][0]["function"]["arguments"] == arguments


def test_outgoing_message_keeps_valid_tool_calls_untouched():
    good = call("a", '{"command": "ls"}')
    message = {"role": "assistant", "content": "", "tool_calls": [good, call("b", "{oops")]}
    sent = outgoing_message(message)
    assert sent["tool_calls"][0] is good
    assert sent["tool_calls"][1] == call("b", "{}")
    clean = {"role": "assistant", "content": "", "tool_calls": [good]}
    assert outgoing_message(clean)["tool_calls"] == [good]


async def test_request_payload_repairs_a_malformed_earlier_tool_call():
    seen: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, text="data: [DONE]\n\n")

    real = httpx.AsyncClient
    messages = [
        {"role": "user", "content": "fetch the chunks"},
        {"role": "assistant", "content": "", "tool_calls": [call("c1", BROKEN_ARGUMENTS)]},
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": f"Error: invalid JSON arguments: {BROKEN_ARGUMENTS}",
        },
        {"role": "user", "content": "try again"},
    ]
    async for _ in stream_chat_events(
        base_url="http://x",
        model="m",
        messages=messages,
        client_factory=lambda **kw: real(transport=httpx.MockTransport(handle), **kw),
    ):
        pass
    (payload,) = seen
    for message in payload["messages"]:
        for tool_call in message.get("tool_calls", []):
            assert isinstance(json.loads(tool_call["function"]["arguments"]), dict)
    assert payload["messages"][1]["tool_calls"] == [call("c1", "{}")]
    assert BROKEN_ARGUMENTS in payload["messages"][2]["content"]
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == BROKEN_ARGUMENTS


def test_session_round_trip_keeps_compacted_originals(tmp_path: Path):
    session = new_session("m", "be brief", endpoint="http://localhost:8080")
    history = conversation(3)
    result = apply_summary(history, summary_span(history), "gist")
    session.messages = result.history
    session.compactions.append(
        {
            "kind": "summary",
            "at": "2026-01-01T00:00:00",
            "summary": "gist",
            "messages": result.archived,
        }
    )
    save_session(tmp_path, session)
    [loaded] = list_all_sessions(tmp_path)
    assert loaded.messages == result.history
    assert loaded.compactions[0]["messages"] == history[1:]
    assert loaded.title == "question 1"
    assert loaded.message_count == 3


def test_old_session_files_without_compactions_still_load(tmp_path: Path):
    path = tmp_path / "old.json"
    path.write_text(
        json.dumps({"id": "old", "model": "m", "messages": [{"role": "user", "content": "hi"}]})
    )
    session = load_session(path)
    assert session.compactions == []
    assert "compactions" not in session.to_dict()


def test_legacy_tool_archive_without_history_length_still_loads(tmp_path: Path):
    history = conversation(4)
    compacted = drop_tool_outputs(history)
    session = new_session("m")
    session.messages = compacted.history
    session.compactions = [{"kind": "tools", "messages": compacted.archived}]
    save_session(tmp_path, session)
    saved = load_session(next(tmp_path.rglob("*.json")))
    assert full_conversation(saved) == history


@pytest.mark.parametrize(
    "compactions",
    [
        {},
        [{"kind": "other", "messages": []}],
        [{"kind": "summary"}],
        [{"kind": "tools", "messages": [{"role": "nobody"}]}],
        [{"kind": "tools", "messages": [], "history_length": -1}],
        [{"kind": "tools", "messages": [], "history_length": "5"}],
        [{"kind": "summary", "messages": [], "summary": 3}],
    ],
)
def test_malformed_compactions_are_rejected(tmp_path: Path, compactions):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"id": "bad", "model": "m", "messages": [], "compactions": compactions})
    )
    with pytest.raises(ValueError):
        load_session(path)


def test_summary_transcript_shows_image_messages_as_text() -> None:
    image = {"type": "image", "asset": "a" * 64 + ".png", "name": "cat.png"}
    history = [
        {"role": "user", "content": [{"type": "text", "text": "Look"}, image]},
        {"role": "assistant", "content": "A cat."},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "three"},
        {"role": "assistant", "content": "c"},
    ]
    span = summary_span(history)
    assert span is not None
    transcript = summary_request(history, span)[-1]["content"]
    assert "User:\nLook\n[image: cat.png]" in transcript
    assert "'type'" not in transcript


def test_turn_span_before_the_first_reply_summarises_up_to_the_user_message():
    history = conversation(2) + [{"role": "user", "content": "next"}]
    cut = turn_summary_span(history)
    assert cut is not None and cut.span == slice(1, 10) and cut.carried == 9
    result = apply_summary(history, cut.span, "gist", cut.carried)
    assert [m["role"] for m in result.history] == ["system", "user"]


def test_turn_span_without_keep_latest_summarises_the_latest_call_too():
    history = conversation(1) + running_turn(2)
    cut = turn_summary_span(history, keep_latest=False)
    assert cut is not None and cut.span == slice(1, len(history)) and cut.carried == 5
    result = apply_summary(history, cut.span, "gist", cut.carried)
    assert [m["role"] for m in result.history] == ["system", "user"]
    assert turn_summary_span(running_turn(0), keep_latest=False) is None


def summary_record(result, summary: str) -> dict:
    return {"kind": "summary", "summary": summary, "messages": result.archived}


def test_revert_undoes_a_whole_history_summary():
    history = conversation(3)
    result = apply_summary(history, summary_span(history), "gist")
    assert revert_compaction(result.history, summary_record(result, "gist"), None) == history


def test_revert_without_a_system_message_drops_the_added_head():
    history = conversation(2, system=None)
    result = apply_summary(history, summary_span(history), "gist")
    assert revert_compaction(result.history, summary_record(result, "gist"), None) == history


def test_revert_chained_mid_turn_summaries_restores_each_step():
    history = conversation(1) + running_turn(3)
    first_cut = turn_summary_span(history)
    first = apply_summary(history, first_cut.span, "FIRST", first_cut.carried)
    grown = first.history + tool_turn(7)[1:3]
    second_cut = turn_summary_span(grown)
    second = apply_summary(grown, second_cut.span, "SECOND", second_cut.carried)
    back = revert_compaction(second.history, summary_record(second, "SECOND"), "FIRST")
    assert back == grown
    assert revert_compaction(back, summary_record(first, "FIRST"), None) == (
        history + tool_turn(7)[1:3]
    )


def test_revert_restores_stubbed_tool_output():
    history = conversation(4)
    result = drop_tool_outputs(history)
    record = {"kind": "tools", "messages": result.archived}
    assert revert_compaction(result.history, record, None) == history


def test_threshold_counts_pending_tool_output():
    history = running_turn(1, output="r" * 400)
    assert pending_tokens(history) == 100
    assert pending_tokens(conversation(1)) == 0
    assert past_threshold(700, 100, 1000, 0.8) is True
    assert past_threshold(690, 100, 1000, 0.8) is False
    assert past_threshold(None, 900, 1000, 0.8) is False
    assert past_threshold(900, 0, None, 0.8) is False


def test_worth_summarising_needs_a_quarter_of_the_text():
    history = conversation(1) + running_turn(2, output="r" * 100)
    cut = turn_summary_span(history)
    assert worth_summarising(history, cut.span)
    history[-1] = {**history[-1], "content": "r" * 4000}
    assert not worth_summarising(history, cut.span)
    # Above the inline threshold only the preview contributes to the denominator.
    history[-1] = {**history[-1], "content": "r" * 20_000}
    assert worth_summarising(history, cut.span)


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"code": 400, "type": "exceed_context_size_error", "message": "x"}},
        {"error": {"code": "context_length_exceeded", "message": "x"}},
        {"error": {"message": "This model's maximum context length is 8192 tokens"}},
        {"error": {"type": "server_error", "message": "Context size has been exceeded."}},
        {"detail": "Context size has been exceeded."},
        {"error": None, "message": "This request exceeds the available context size."},
        {"error": None, "code": "context_length_exceeded", "message": "Too long."},
        {"type": {"name": "server_error"}, "detail": "Context size has been exceeded."},
        "Context size has been exceeded.",
    ],
)
async def test_context_overflow_is_its_own_error(body):
    real = httpx.AsyncClient

    def handle(request: httpx.Request) -> httpx.Response:
        if isinstance(body, str):
            return httpx.Response(400, text=body)
        return httpx.Response(400, json=body)

    with pytest.raises(ContextOverflowError, match="HTTP 400"):
        async for _ in stream_chat_events(
            base_url="http://x",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            client_factory=lambda **kw: real(transport=httpx.MockTransport(handle), **kw),
        ):
            pass


@pytest.mark.parametrize("plain_text", [False, True])
async def test_other_http_errors_are_not_context_overflow(plain_text):
    real = httpx.AsyncClient

    def handle(request: httpx.Request) -> httpx.Response:
        if plain_text:
            return httpx.Response(400, text="bad request")
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    with pytest.raises(RuntimeError) as raised:
        async for _ in stream_chat_events(
            base_url="http://x",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            client_factory=lambda **kw: real(transport=httpx.MockTransport(handle), **kw),
        ):
            pass
    assert not isinstance(raised.value, ContextOverflowError)


@pytest.mark.parametrize(
    "line",
    [
        'error: {"code": 400, "message": "the request exceeds the available context size",'
        ' "type": "exceed_context_size_error"}',
        'data: {"error": {"code": "context_length_exceeded", "message": "x"}}',
        'data: {"error": {"type": "server_error", "message": "Context size has been exceeded."}}',
        'data: {"error": "Context size has been exceeded."}',
        'data: {"error": null, "message": "This request exceeds the available context size."}',
        'data: {"code": "context_length_exceeded", "message": "Too long."}',
        'error: {"message": "Context size has been exceeded."}',
        "event: error\ndata: Context size has been exceeded.",
        'event: error\ndata: {"message": "Context size has been exceeded."}',
        'event: error\ndata: {"code": "context_length_exceeded"}',
    ],
)
async def test_context_overflow_inside_the_stream_is_raised(line):
    real = httpx.AsyncClient

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=f"{line}\n\ndata: [DONE]\n\n")

    with pytest.raises(ContextOverflowError):
        async for _ in stream_chat_events(
            base_url="http://x",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            client_factory=lambda **kw: real(transport=httpx.MockTransport(handle), **kw),
        ):
            pass


@pytest.mark.parametrize("report_completion", [False, True])
@pytest.mark.parametrize(
    "failure",
    [
        'error: {"message":"interrupted"}',
        'event: error\ndata: {"message":"interrupted"}',
        "event: error\ndata: interrupted",
        "event: error",
        'data: {"type":"error","message":"interrupted"}',
        'data: {"choices":[{"finish_reason":"error"}]}',
        'data: {"choices":',
        "data: null",
    ],
)
async def test_done_after_stream_failure_rejects_pending_tools(failure, report_completion):
    call = {"index": 0, "id": "a", "function": {"name": "list_files", "arguments": "{}"}}
    chunk = {"choices": [{"delta": {"tool_calls": [call]}}]}
    body = f"data: {json.dumps(chunk)}\n\n{failure}\n\ndata: [DONE]\n\n"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    events = []
    with pytest.raises(RuntimeError) as raised:
        async for event in stream_chat_events(
            base_url="http://x",
            model="m",
            messages=[],
            report_completion=report_completion,
            client_factory=lambda **kw: httpx.AsyncClient(transport=transport, **kw),
        ):
            events.append(event["kind"])
    assert not isinstance(raised.value, ContextOverflowError)
    assert events == ["tool_call"]


async def test_clean_tool_finish_is_valid_with_completion_reporting():
    call = {"index": 0, "id": "a", "function": {"name": "list_files", "arguments": "{}"}}
    chunk = {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
    body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    events = [
        event["kind"]
        async for event in stream_chat_events(
            base_url="http://x",
            model="m",
            messages=[],
            report_completion=True,
            client_factory=lambda **kw: httpx.AsyncClient(transport=transport, **kw),
        )
    ]
    assert events == ["tool_call"]


@pytest.mark.parametrize(
    "text",
    [
        "an error: maximum context length",
        "Context size has been exceeded.",
        "context_length_exceeded",
    ],
)
async def test_content_mentioning_errors_is_not_an_overflow(text):
    real = httpx.AsyncClient
    chunk = {"choices": [{"delta": {"content": text}}]}

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    events = [
        e
        async for e in stream_chat_events(
            base_url="http://x",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            client_factory=lambda **kw: real(transport=httpx.MockTransport(handle), **kw),
        )
    ]
    assert events == [{"kind": "content", "chunk": text}]


def test_summary_share_counts_an_existing_summary_once_and_ignores_tool_clocks():
    history = [
        {"role": "system", "content": "", "summary": "s" * 1000},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a" * 600},
        {"role": "assistant", "content": "x" * 300, "tool_runs": [{"start": "t" * 2000}]},
    ]
    cut = turn_summary_span(history)
    # About a third of the actual text is in the span. Counting either the
    # local metadata or a second copy of the summary would put it below 25%.
    assert worth_summarising(history, cut.span)


async def test_active_turn_thinking_maps_to_reasoning_content_and_prior_turns_strip_it():
    seen: list[dict] = []
    real = httpx.AsyncClient

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, text="data: [DONE]\n\n")

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "first reply", "thinking": "old chain of thought"},
        {"role": "user", "content": "fix foo.py"},
        {
            "role": "assistant",
            "content": "",
            "thinking": "inspect foo.py before editing",
            "tool_calls": [call("c1", '{"path": "foo.py"}')],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "def foo(): pass"},
    ]
    async for _ in stream_chat_events(
        base_url="http://x",
        model="m",
        messages=messages,
        client_factory=lambda **kw: real(transport=httpx.MockTransport(handle), **kw),
    ):
        pass

    sent = seen[0]["messages"]
    assert "thinking" not in sent[2]
    assert "reasoning_content" not in sent[2]
    assert sent[2] == {"role": "assistant", "content": "first reply"}
    assert "thinking" not in sent[4]
    assert sent[4]["reasoning_content"] == "inspect foo.py before editing"
    # Saved history records keep their original "thinking" field untouched.
    assert messages[2]["thinking"] == "old chain of thought"
    assert messages[4]["thinking"] == "inspect foo.py before editing"


async def test_stream_accepts_both_reasoning_content_and_reasoning_deltas():
    real = httpx.AsyncClient
    body = (
        'data: {"choices":[{"delta":{"reasoning_content":"part1 "}}]}\n\n'
        'data: {"choices":[{"delta":{"reasoning":"part2"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"done"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body)

    events = [
        e
        async for e in stream_chat_events(
            base_url="http://x",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            client_factory=lambda **kw: real(transport=httpx.MockTransport(handle), **kw),
        )
    ]
    assert events == [
        {"kind": "thinking", "chunk": "part1 "},
        {"kind": "thinking", "chunk": "part2"},
        {"kind": "content", "chunk": "done"},
    ]


def test_mask_old_observations_leaves_breadcrumbs_keeps_recent_six_and_reverts():
    from drove.compaction import mask_old_observations

    history: list[dict] = [{"role": "user", "content": "refactor module"}]
    for idx in range(8):
        cid = f"call_{idx}"
        history.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": f"src/mod_{idx}.py"}),
                        },
                    }
                ],
            }
        )
        history.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": "".join(f"{line}| code {idx}\n" for line in range(1, 61)),
            }
        )

    compaction, tokens_saved = mask_old_observations(history)
    assert len(compaction.archived) == 2
    assert tokens_saved > 150
    tool_msgs = [m for m in compaction.history if m["role"] == "tool"]
    assert "read_file" in tool_msgs[0]["content"] and "src/mod_0.py" in tool_msgs[0]["content"]
    assert "60 lines" in tool_msgs[0]["content"]
    assert "src/mod_1.py" in tool_msgs[1]["content"]
    # Latest 6 tool outputs remain verbatim.
    for kept_msg in tool_msgs[2:]:
        assert kept_msg["content"].startswith("1| code ")
    assert_paired(compaction.history)

    # Second pass is a no-op: already-masked entries are neither re-archived nor
    # rewritten, so the byte-identical history keeps the prefix KV cache intact.
    again, again_saved = mask_old_observations(compaction.history)
    assert again.archived == []
    assert again_saved == 0
    assert again.history == compaction.history

    # revert_compaction restores exact original tool outputs for /undo.
    restored = revert_compaction(
        compaction.history,
        {"kind": "tools", "messages": compaction.archived},
        previous_summary=None,
    )
    assert restored == history


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"start_line": 5, "end_line": 9}, "lines 5-9"),
        ({"offset": 6}, "lines 7-10"),
        ({"numbered": False}, None),
    ],
)
def test_masked_read_range_uses_only_tool_line_numbers(tmp_path, options, expected):
    from drove.compaction import mask_old_observations
    from drove.tools import ToolContext, execute_tool

    # Even a file that looks like numbered output must not supply its own range.
    (tmp_path / "log").write_text(
        "\n".join(f"{n}| {'x' * 100}\u2028999| text" for n in range(10, 20))
    )
    args = json.dumps({"path": "log", **options})
    output = execute_tool("read_file", args, context=ToolContext(cwd=tmp_path))
    history = tool_turn(1, output)
    history[1]["tool_calls"][0]["function"]["arguments"] = args
    masked, _ = mask_old_observations(history, keep_results=0)
    stub = masked.history[2]["content"]
    assert "read_file log" in stub
    if expected is None:
        assert "lines " not in stub
    else:
        assert f"({expected})" in stub
    assert masked.archived == [history[2]]


def test_automatic_mask_precedes_summary_and_respects_user_threshold():
    from drove.compaction import automatic_mask

    history = [{"role": "tool", "tool_call_id": str(i), "content": "x" * 800} for i in range(7)] + [
        {"role": "assistant", "content": "finished"}
    ]
    assert automatic_mask(history, 699, 1000, 0.85) is None
    masked = automatic_mask(history, 700, 1000, 0.85)
    assert masked is not None and masked.archived == history[:1]
    assert masked.history[1:] == history[1:]
    assert automatic_mask(history, 600, 1000, 0.6) is not None
    assert automatic_mask(history, 1100, 1000, 0.85) is None


def test_verification_prompt_preserves_the_original_turn_when_compacting():
    from drove.compaction import outgoing_messages

    history = running_turn(2)
    history[1]["thinking"] = "active"
    history.extend(
        [
            {"role": "assistant", "content": "Done"},
            {
                "role": "user",
                "content": "[Verification] Check",
                "automated_check": True,
                "restated": True,
            },
        ]
    )
    assert outgoing_messages(history)[1]["reasoning_content"] == "active"
    cut = turn_summary_span(history)
    assert cut is not None and cut.carried == 0
    result = apply_summary(history, cut.span, "gist", cut.carried)
    assert result.history[1]["snapshot"] == history[0]["snapshot"]
    assert result.history[-1]["automated_check"]


def test_automatic_mask_avoids_single_observation_thrashing_below_summary_threshold():
    from drove.compaction import automatic_mask

    # 1 old observation saving ~105 tokens (< 10% of 10,000 = 1,000) should not thrash
    # the prefix KV cache below the 85% summary limit — even when hovering just above the
    # 70% mask_limit where masking would drop current - saved back below 70%.
    history = [{"role": "tool", "tool_call_id": str(i), "content": "x" * 500} for i in range(7)] + [
        {"role": "assistant", "content": "working"}
    ]
    assert automatic_mask(history, 7050, 10000, 0.85) is None
    assert automatic_mask(history, 7500, 10000, 0.85) is None
    # Once at the summary threshold, even a small mask is taken to avoid LLM summarization
    # as long as it brings the request below summary_limit.
    assert automatic_mask(history, 8500, 10000, 0.85) is not None
    # If the small mask cannot bring current below summary_limit, return None so summary runs.
    assert automatic_mask(history, 8700, 10000, 0.85) is None


def test_automatic_mask_triggers_once_savings_reach_min_batch():
    from drove.compaction import automatic_mask, mask_old_observations

    # The min-batch floor is MIN_AUTO_MASK_SHARE (0.15) of the window = 1,500 tokens here.
    # Two old 2,100-char observations save ~1,011 tokens total (below the floor): masking
    # them is not worth busting the prefix KV cache while we are still below summary_limit.
    small_history = [
        {"role": "tool", "tool_call_id": str(i), "content": "x" * 2100} for i in range(8)
    ] + [{"role": "assistant", "content": "working"}]
    _, small_saved = mask_old_observations(small_history)
    assert small_saved < 1500
    assert automatic_mask(small_history, 7100, 10000, 0.85) is None

    # Three old observations save ~1,516 tokens (>= the 1,500 floor): a batch big enough
    # that reclaiming it is worth the single cache invalidation, so masking fires.
    batch_history = [
        {"role": "tool", "tool_call_id": str(i), "content": "x" * 2100} for i in range(9)
    ] + [{"role": "assistant", "content": "working"}]
    _, batch_saved = mask_old_observations(batch_history)
    assert batch_saved >= 1500
    masked = automatic_mask(batch_history, 7100, 10000, 0.85)
    assert masked is not None
    assert masked.archived == batch_history[:3]


def test_automatic_mask_floor_is_waived_at_the_summary_threshold():
    from drove.compaction import automatic_mask, mask_old_observations

    # One old 2,100-char observation saves ~505 tokens, far below the 1,500-token floor.
    history = [
        {"role": "tool", "tool_call_id": str(i), "content": "x" * 2100} for i in range(7)
    ] + [{"role": "assistant", "content": "working"}]
    _, saved = mask_old_observations(history)
    assert saved < 1500
    # Below the summary limit the floor blocks this sub-floor batch (cache stability wins).
    assert automatic_mask(history, 7200, 10000, 0.85) is None
    # At/above the summary limit the floor is waived: the modest mask fires because it
    # brings the next request back under summary_limit, avoiding a costlier LLM summary.
    masked = automatic_mask(history, 8500, 10000, 0.85)
    assert masked is not None
    assert masked.archived == history[:1]
    # But if even that mask cannot get us back under the summary limit, we yield to summary.
    assert automatic_mask(history, 9100, 10000, 0.85) is None


def test_worth_summarising_ignores_stripped_prior_turn_thinking():
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "short", "thinking": "t" * 5000},
        {"role": "user", "content": "new question"},
        {"role": "assistant", "content": "c" * 2000},
    ]
    # Span [1:3] has almost no outgoing text once prior-turn thinking is stripped.
    assert not worth_summarising(history, slice(1, 3))


def test_checklist_uses_short_ack_only_with_visible_arguments(tmp_path):
    from drove.compaction import mask_old_observations, outgoing_payload_messages
    from drove.sessions import session_plan
    from drove.tools import execute_tool

    todos = [{"content": f"step {i} " + "x" * 50, "status": "pending"} for i in range(12)]
    args = json.dumps({"todos": todos})
    result = execute_tool("todo_write", args)
    ack = result.splitlines()[0]
    history = tool_turn(1, result)[:-1]
    history[1]["tool_calls"][0]["function"] = {"name": "todo_write", "arguments": args}
    assert outgoing_payload_messages(history)[-1]["content"] == ack
    assert pending_tokens(history) == len(ack) // 4
    assert not mask_old_observations(history, keep_results=0)[0].archived
    assert not drop_tool_outputs(history, keep_results=0).archived
    # Without its call, the full checklist is sent, so dropping it saves space.
    assert drop_tool_outputs(history[2:], keep_results=0).archived
    assert "step 11" in summary_request(history, slice(0, 3))[1]["content"]
    assert outgoing_payload_messages(history[2:])[-1]["content"] == result
    assert outgoing_payload_messages(history + tool_turn(1, result))[-2]["content"] == result
    session = new_session("m")
    session.messages = history
    save_session(tmp_path, session)
    saved = load_session(next(tmp_path.rglob("*.json")))
    assert saved.messages[-1]["content"] == result
    assert len(session_plan(saved)) == len(todos)
    assert outgoing_payload_messages(saved.messages)[-1]["content"] == ack
    history[-1]["progress"] = {"notice": "\nCheckpoint"}
    assert outgoing_payload_messages(history)[-1]["content"] == ack + "\nCheckpoint"
    history[-1].pop("progress")
    for message in ("Error: todos invalid\nmessage", "Todo list cleared (0 items)."):
        history[-1]["content"] = message
        assert outgoing_payload_messages(history)[-1]["content"] == message


def test_typed_shell_draft_excluded_from_summary_decision():
    from drove.compaction import outgoing_payload_messages

    history = [
        {"role": "user", "content": "$ make test\nfailed\n" + "x" * 600, "typed": "x" * 600},
        {"role": "assistant", "content": "I will check."},
        *tool_turn(1, "y" * 3000)[:-1],
    ]
    assert not worth_summarising(history, turn_summary_span(history).span)
    assert "typed" not in outgoing_payload_messages(history)[0]
    assert history[0]["typed"] == "x" * 600
