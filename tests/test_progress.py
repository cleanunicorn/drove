from drove.compaction import (
    TOOL_OUTPUT_DROPPED,
    automatic_mask,
    outgoing_message,
    outgoing_messages,
)
from drove.progress import TurnProgress, adaptive_options


def test_repeated_observations_across_shell_and_compaction():
    tracker = TurnProgress()
    metrics = {}
    read = {"name": "read_file", "arguments": '{"path":"file","offset":null,"limit":null}'}
    body = "x" * 6000
    history = [tracker.observe(read, body, "done", metrics)]
    for _ in range(5):
        history.append(tracker.observe({"name": "shell_execute"}, "ok", "done", metrics))
    history.append(tracker.observe(read, body, "done", metrics))
    assert "Unchanged" in outgoing_messages(history)[-1]["content"]
    assert history[-1]["content"] == body
    assert automatic_mask(history, 8000, 10000, 0.85) is None
    history.insert(0, {"role": "tool", "content": "y" * 6000, "tool_call_id": "other"})
    history.insert(-1, {"role": "assistant", "content": ""})
    masked = automatic_mask(history, 8000, 10000, 0.85)
    assert masked is not None
    assert outgoing_messages(masked.history)[-1]["content"] == body
    assert outgoing_messages(history[-1:])[0]["content"] == body
    assert "progress" not in outgoing_messages(history)[-1]
    tracker.observe(read, body, "done", metrics)
    assert tracker.observe(read, body + "!", "done", metrics)["content"] == body + "!"
    assert tracker.totals()["duplicate_reads"] == 2
    for i in range(12):
        tracker.observe(read, body + "!", "done", metrics)
        if i % 3 == 0:
            tracker.observe({"name": "shell_execute"}, "", "done", metrics)
    assert tracker.totals()["recoveries"] == 1
    tracker.observe({"name": "edit_file"}, "done", "done", metrics)
    assert tracker.stalls == 0


def test_local_metrics_and_reasoning_opt_in(monkeypatch):
    record = {"role": "assistant", "content": "", "progress": {"next_effort": "low"}}
    history = [record, {"role": "tool", "content": "read"}]
    assert "progress" not in outgoing_message(record)
    monkeypatch.setenv("DROVE_ADAPTIVE_REASONING", "model")
    assert adaptive_options("model", history, {}) == {"reasoning_effort": "low"}
    assert adaptive_options("other", history, {}) == {}
    for opts in (
        {"reasoning_effort": "medium"},
        {"chat_template_kwargs": {"enable_thinking": False}},
    ):
        assert adaptive_options("model", history, opts) == opts


def test_replay_across_mask_and_summary_with_equivalent_ranges():
    from scripts.replay_progress import replay

    def read(index):
        args = '{"path":"a","start_line":1,"end_line":200}' if index else '{"path":"a"}'
        return [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": str(index), "function": {"name": "read_file", "arguments": args}}
                ],
                "tool_runs": [{"state": "done"}],
            },
            {"role": "tool", "tool_call_id": str(index), "content": "same"},
        ]

    old = read(0)
    original = old[-1]
    old[-1] = {**original, "content": TOOL_OUTPUT_DROPPED}
    session = {
        "id": "test",
        "compactions": [
            {"kind": "tools", "messages": [original]},
            {"kind": "summary", "messages": [{"role": "user"}, *old]},
        ],
        "messages": [
            {"role": "user", "restated": True},
            *(m for i in range(1, 13) for m in read(i)),
            {"role": "user"},
            *read(13),
        ],
    }
    assert replay(session) == dict(
        session="test", calls=14, missing=0, duplicates=12, first_checkpoint=13
    )


def test_replay_reused_id_and_ambiguous_results():
    from scripts.replay_progress import replay

    call = {"id": "same", "function": {"name": "read_file", "arguments": '{"path":"file"}'}}
    assistant = {"role": "assistant", "tool_calls": [call], "tool_runs": [{"state": "done"}]}

    def result(body):
        return {"role": "tool", "tool_call_id": "same", "content": body}

    session = {"id": "test", "messages": [assistant, result("a"), assistant, result("b")]}
    assert replay(session)["duplicates"] == 0
    session["messages"] = [
        assistant,
        result(TOOL_OUTPUT_DROPPED),
        assistant,
        result("b"),
        assistant,
        result(TOOL_OUTPUT_DROPPED),
        assistant,
        result("c"),
    ]
    session["compactions"] = [{"kind": "tools", "messages": [result("a"), result("c")]}]
    assert replay(session)["duplicates"] == 1
    session["compactions"][0]["messages"].pop()
    assert replay(session)["missing"] == 2
    session["messages"] = [assistant, assistant, result("b"), result("a")]
    assert replay(session)["missing"] == 2


def test_checkpoint_survives_masking_in_a_long_batch():
    from drove.compaction import mask_old_observations

    tracker = TurnProgress()
    read = {"name": "read_file", "arguments": '{"path":"file"}'}
    history = [tracker.observe({**read, "id": str(i)}, "a" * 500, "done", {}) for i in range(37)]
    masked, _ = mask_old_observations(history)
    payload = outgoing_messages(masked.history)
    assert sum("[Recovery checkpoint]" in msg["content"] for msg in payload) == 1
    assert sum(msg["content"] == "a" * 500 for msg in payload) == 1
    assert tracker.stalls == 1
    tracker.begin_batch()
    for _ in range(12):
        tracker.observe(read, "a" * 500, "done", {})
    assert tracker.stalls == 2
