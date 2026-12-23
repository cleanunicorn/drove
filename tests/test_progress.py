import json

import pytest

from drove.compaction import (
    TOOL_OUTPUT_DROPPED,
    automatic_mask,
    drop_tool_outputs,
    mask_old_observations,
    outgoing_message,
    outgoing_messages,
    restore_tool_outputs,
    revert_compaction,
    summary_request,
)
from drove.progress import TurnProgress, adaptive_options
from scripts.replay_progress import replay


def _read(tracker, args, text, key="r", status="done"):
    tracker.begin_batch()
    fn = {"name": "read_file", "arguments": json.dumps(args)}
    return [
        {
            "role": "assistant",
            "tool_calls": [{"id": key, "type": "function", "function": fn}],
            "tool_runs": [{"state": status} if status != "denied" else None],
        },
        tracker.observe({**fn, "id": key}, text, status, {}),
    ]


@pytest.mark.parametrize(
    "other", [{"path": "b"}, {"path": "a", "offset": 1}, {"path": "a", "numbered": False}]
)
def test_matching_text_from_another_read_does_not_replace_a_masked_source(other):
    tracker = TurnProgress()
    body = "matching text" * 50
    history = _read(tracker, {"path": "a"}, body)
    history += _read(tracker, other, body)
    for _ in range(2):
        history += _read(tracker, {"path": "a", "start_line": 1, "end_line": 200}, body)
    masked, _ = mask_old_observations(history, keep_results=3)
    payload = outgoing_messages(masked.history)
    assert payload[-3]["content"] == body
    assert "Unchanged" in payload[-1]["content"]
    assert all("progress" not in msg for msg in payload)
    assert summary_request(masked.history, slice(0, len(history)))[-1]["content"].count(body) == 2


def test_reused_id_in_separate_archives_out_of_order():
    tracker = TurnProgress()
    history = _read(tracker, {"path": "a"}, "a" * 100)
    history += _read(tracker, {"path": "b"}, "b" * 1000)
    history += _read(tracker, {"path": "a"}, "a" * 100)
    auto, _ = mask_old_observations(history, keep_results=1)
    manual = drop_tool_outputs(auto.history, keep_results=1)
    archives = [{"kind": "tools", "messages": c.archived} for c in (auto, manual)]
    session = {"id": "test", "messages": manual.history, "compactions": archives}
    assert replay(session) == dict(
        session="test", calls=3, missing=0, duplicates=1, first_checkpoint=None
    )
    assert "read_file b " in auto.history[3]["content"]
    assert revert_compaction(manual.history, archives[-1], None) == auto.history
    # Older sessions have no fingerprint tying the placeholder to the original.
    for msg in [*manual.history, *auto.archived, *manual.archived]:
        msg.pop("progress", None)
    assert replay(session)["missing"] == 2


def test_denied_calls_still_occupy_the_replay_window():
    tracker = TurnProgress()
    history = _read(tracker, {"path": "a"}, "same")
    # Interleaving 2 denied calls per duplicate read keeps repeats in the 12-call window at 4 (< 5).
    for _ in range(12):
        history += _read(tracker, {"path": "b"}, "denied", status="denied")
        history += _read(tracker, {"path": "c"}, "denied", status="denied")
        history += _read(tracker, {"path": "a"}, "same")
    report = replay({"id": "test", "messages": history})
    assert report["missing"] == 24 and report["duplicates"] == 12
    assert report["first_checkpoint"] is None


def test_undo_only_restores_reads_masked_by_the_last_compaction():
    tracker = TurnProgress()
    history = []
    for _ in range(4):
        history += _read(tracker, {"path": "a"}, "a" * 1000)
    first, _ = mask_old_observations(history, keep_results=3)
    second = drop_tool_outputs(first.history, keep_results=1)
    record = {"kind": "tools", "messages": second.archived}
    assert revert_compaction(second.history, record, None) == first.history


def test_undo_restores_outputs_when_call_ids_repeat():
    history = [
        {"role": "tool", "tool_call_id": "call_0", "content": str(i) * 1000} for i in range(4)
    ]
    first, _ = mask_old_observations(history, keep_results=3)
    second = drop_tool_outputs(first.history, keep_results=1)
    archives = [{"kind": "tools", "messages": c.archived} for c in (first, second)]
    assert restore_tool_outputs(second.history, archives) == history
    assert revert_compaction(second.history, archives[1], None) == first.history
    assert revert_compaction(first.history, archives[0], None) == history
    assert all("progress" not in message for message in outgoing_messages(second.history))


def test_repeated_observations_across_shell_and_compaction():
    tracker = TurnProgress()
    metrics = {}
    read = {"name": "read_file", "arguments": '{"path":"file","offset":null,"limit":null}'}
    body = "x" * 7000
    history = [tracker.observe(read, body, "done", metrics)]
    for _ in range(5):
        history.append(tracker.observe({"name": "shell_execute"}, "ok", "done", metrics))
    history.append(tracker.observe(read, body, "done", metrics))
    assert "Unchanged" in outgoing_messages(history)[-1]["content"]
    assert history[-1]["content"] == body
    assert automatic_mask(history, 8000, 10000, 0.85) is None
    history.insert(0, {"role": "tool", "content": "y" * 7000, "tool_call_id": "other"})
    history.insert(-1, {"role": "assistant", "content": ""})
    masked = automatic_mask(history, 8000, 10000, 0.85)
    assert masked is not None
    assert outgoing_messages(masked.history)[-1]["content"] == body
    assert outgoing_messages(history[-1:])[0]["content"] == body
    assert "progress" not in outgoing_messages(history)[-1]
    tracker.observe(read, body, "done", metrics)
    assert tracker.observe(read, body + "!", "done", metrics)["content"] == body + "!"
    assert tracker.totals()["duplicate_reads"] == 2
    for i in range(5):
        tracker.observe(read, body + "!", "done", metrics)
        if i % 3 == 0:
            tracker.observe({"name": "shell_execute"}, "", "done", metrics)
    assert tracker.totals()["recoveries"] == 1
    tracker.observe({"name": "edit_file"}, "done", "done", metrics)
    assert tracker.stalls == 0


def test_turn_progress_canonicalizes_relative_and_absolute_paths(tmp_path):
    tracker = TurnProgress(cwd=tmp_path)
    body = "line 1\nline 2\n[total lines: 2]"
    rel = {"name": "read_file", "arguments": json.dumps({"path": "sub/a.py"})}
    abs_call = {"name": "read_file", "arguments": json.dumps({"path": str(tmp_path / "sub/a.py")})}
    dotdot = {"name": "read_file", "arguments": json.dumps({"path": "sub/../sub/a.py"})}
    m1 = tracker.observe(rel, body, "done", {})
    m2 = tracker.observe(abs_call, body, "done", {})
    m3 = tracker.observe(dotdot, body, "done", {})
    assert not m1["progress"].get("repeat_read")
    assert m2["progress"].get("repeat_read") is True
    assert m3["progress"].get("repeat_read") is True
    assert tracker.totals()["duplicate_reads"] == 2


def test_local_metrics_and_reasoning_opt_in(monkeypatch):
    record = {"role": "assistant", "content": "", "progress": {"next_effort": "low"}}
    history = [record, {"role": "tool", "content": "read"}]
    assert "progress" not in outgoing_message(record)
    monkeypatch.setenv("DROVE_ADAPTIVE_REASONING", "model")
    assert adaptive_options("model", history, {}) == {"reasoning_effort": "low"}
    assert adaptive_options("other", history, {}) == {}
    assert adaptive_options("other", history, {}, enabled=True) == {"reasoning_effort": "low"}
    assert adaptive_options(
        "other", history, {}, enabled=True, reasoning_budget=2048, local_endpoint=True
    ) == {"reasoning_effort": "low", "reasoning_budget": 2048}
    assert (
        adaptive_options(
            "other", history, {}, enabled=False, reasoning_budget=2048, local_endpoint=False
        )
        == {}
    )
    for opts in (
        {"reasoning_effort": "medium"},
        {"chat_template_kwargs": {"enable_thinking": False}},
    ):
        assert adaptive_options("model", history, opts, enabled=True) == opts


def test_replay_across_mask_and_summary_with_equivalent_ranges():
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
        session="test", calls=14, missing=0, duplicates=12, first_checkpoint=6
    )


def test_replay_reused_id_and_ambiguous_results():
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
    session["messages"] = [{**assistant, "tool_runs": [None]}, result("denied")]
    assert replay(session)["missing"] == 1


def test_summary_shortens_repeated_reads_and_keeps_checkpoint():
    tracker = TurnProgress()
    history = [{"role": "user", "content": "go"}]
    for i in range(6):
        history += _read(tracker, {"path": "file"}, "file text" * 500, str(i))
    transcript = summary_request(history, slice(0, len(history)))[-1]["content"]
    assert transcript.count("Tool result:\nfile text") == 1
    assert transcript.count("[Recovery checkpoint]") == 1


def test_checkpoint_survives_masking_in_a_long_batch():
    tracker = TurnProgress()
    read = {"name": "read_file", "arguments": '{"path":"file"}'}
    history = [tracker.observe({**read, "id": str(i)}, "a" * 500, "done", {}) for i in range(15)]
    masked, _ = mask_old_observations(history)
    payload = outgoing_messages(masked.history)
    assert sum("[Recovery checkpoint]" in msg["content"] for msg in payload) == 1
    assert sum(msg["content"] == "a" * 500 for msg in payload) == 1
    assert tracker.stalls == 1
    tracker.begin_batch()
    for _ in range(5):
        tracker.observe(read, "a" * 500, "done", {})
    assert tracker.stalls == 2
    # The same response can make progress after it reaches a checkpoint.
    for i in range(12):
        tracker.observe(read, str(i), "done", {})
    assert tracker.stalls == 0
