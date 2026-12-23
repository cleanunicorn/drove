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
    for _ in range(12):
        history += _read(tracker, {"path": "b"}, "denied", status="denied")
        history += _read(tracker, {"path": "a"}, "same")
    report = replay({"id": "test", "messages": history})
    assert report["missing"] == report["duplicates"] == 12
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
    for i in range(13):
        history += _read(tracker, {"path": "file"}, "file text" * 500, str(i))
    transcript = summary_request(history, slice(0, len(history)))[-1]["content"]
    assert transcript.count("Tool result:\nfile text") == 1
    assert transcript.count("[Recovery checkpoint]") == 1


def test_checkpoint_survives_masking_in_a_long_batch():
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
    # The same response can make progress after it reaches a checkpoint.
    for i in range(20):
        tracker.observe(read, str(i), "done", {})
    assert tracker.stalls == 0


def _batch(tracker, *calls, verification="not_run"):
    tracker.begin_batch()
    metrics = {"verification": verification}
    for name, args, result, status in calls:
        message = tracker.observe(
            {"name": name, "arguments": json.dumps(args)}, result, status, metrics
        )
    paused = tracker.finish_batch(message, metrics)
    return paused, metrics, message


def test_recovery_counts_replies_and_requires_a_full_recurrence_after_the_hint(monkeypatch):
    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "recovery")
    tracker = TurnProgress()
    a = ("shell_execute", {"command": "build"}, "error", "failed")
    b = ("search_files", {"content_query": "fix"}, "No matches found.", "done")
    for call in [a, b, a, b]:
        paused, metrics, _ = _batch(tracker, call)
        assert not paused and "recovery_checkpoint" not in metrics
    paused, metrics, message = _batch(tracker, a)
    assert not paused and metrics["recovery_checkpoint"] == "failed"
    assert "[Recovery checkpoint]" in outgoing_messages([message])[0]["content"]
    monkeypatch.delenv("DROVE_HARNESS_EXPERIMENTS")
    assert outgoing_messages([message])[0]["content"] == "error"
    assert not _batch(tracker, b)[0]
    assert _batch(tracker, a)[0]
    assert tracker.totals()["recoveries"] == 1


def test_recovery_is_per_reply_and_preserves_terminal_job_evidence(monkeypatch):
    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "wait,recovery")
    tracker = TurnProgress()

    def check(task, wait):
        return (
            "check_background_task",
            {"task_id": task, "wait_seconds": wait},
            f"Task {task} status: timed out after 30.0s\nCommand: build\n",
            "done",
        )

    for index in range(3):
        paused, metrics, message = _batch(tracker, *[check("x", index)] * 4)
        assert not paused
        assert ("recovery_checkpoint" in metrics) == (index == 2)
    assert metrics["recovery_checkpoint"] == "terminal"
    assert message["progress"]["terminal_task"] == "x"
    assert "terminal" in message["progress"]["recovery_notice"]
    assert not _batch(tracker, *[check("x", 4)] * 3, check("y", 1))[0]


def test_recovery_does_not_limit_active_jobs_changed_results_or_productive_turns():
    tracker = TurnProgress(recovery=True)
    for i in range(64):
        checking = ("check_background_task", {}, "Task x status: running for 2.0s", "done")
        # A status may oscillate between two values while the job is live.
        probe = ("shell_execute", {"command": "status"}, f"step {i if i < 32 else i % 2}", "done")
        paused, metrics, _ = _batch(tracker, checking if i < 12 else probe, verification="failed")
        assert not paused and "recovery_checkpoint" not in metrics
        if i == 31:
            assert metrics["recovery_review"] == "new_evidence"


def test_recovery_forgets_failed_test_after_edit_and_uses_changed_evidence():
    tracker = TurnProgress(recovery=True)
    fail = ("shell_execute", {"command": "pytest"}, "error", "failed")
    edit = ("edit_file", {"path": "app.py"}, "edited", "done")
    for call in [fail, fail, edit, fail, fail, (*fail[:2], "different", "failed"), fail]:
        paused, metrics, _ = _batch(tracker, call)
        assert not paused and "recovery_checkpoint" not in metrics
    assert tracker.recoveries == 0


def test_recovery_warns_once_for_recurring_terminal_poll_with_other_work():
    tracker = TurnProgress(recovery=True)
    poll = ("check_background_task", {}, "Task t status: timed out after 30.0s", "done")
    for i in range(5):
        paused, metrics, _ = _batch(tracker, poll)
        assert not paused
        assert ("recovery_checkpoint" in metrics) == (i == 2)
        for job in ("a", "b"):
            assert not _batch(tracker, ("shell_execute", {}, f"{job} {i}", "done"))[0]


def test_recovery_does_not_infer_a_stall_from_silent_success_or_a_new_scope():
    tracker = TurnProgress(recovery=True)
    for i in range(12):
        args = {"command": "next", "workdir": "a" if i % 2 else "b"}
        paused, metrics, _ = _batch(
            tracker, ("shell_execute", args, "STDOUT:\n\nReturn code: 0", "done")
        )
        assert not paused and "recovery_checkpoint" not in metrics
    for i in range(9):
        args = {"command": "build", "workdir": str(i)}
        paused, metrics, _ = _batch(tracker, ("shell_execute", args, "Denied", "denied"))
        assert not paused and "recovery_checkpoint" not in metrics


def test_recovery_cannot_stop_successful_shell_or_unknown_side_effects():
    tracker = TurnProgress(recovery=True)
    for i in range(24):
        name = "shell_execute" if i % 2 else "extension"
        paused, _, _ = _batch(tracker, (name, {"command": "advance"}, "ok", "done"))
        assert not paused
    assert tracker.recoveries == 1


def test_recovery_can_stop_repeated_local_rejections_after_silent_success():
    tracker = TurnProgress(recovery=True)
    command = ("shell_execute", {"command": "next"})
    for _ in range(3):
        assert not _batch(tracker, (*command, "Return code: 0", "done"))[0]
    for i in range(4):
        paused, _, _ = _batch(tracker, (*command, "Error: Loop detected", "failed"))
        assert paused == (i == 3)


def test_recovery_review_does_not_stop_on_length():
    tracker = TurnProgress(recovery=True)
    for i in range(32):
        call = ("shell_execute", {}, f"step {min(i, 30)}", "failed")
        paused, metrics, _ = _batch(tracker, call, verification="failed")
        assert not paused
    assert metrics["recovery_review"] == "unmet"
    assert metrics["recovery_checkpoint"] == "review"


def test_replay_recovery_groups_denials_and_preserves_turn_boundaries():
    fn = {"name": "shell_execute", "arguments": '{"command":"build"}'}
    denied = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "a", "function": fn}],
            "tool_runs": [{"state": "denied"}],
        },
        {"role": "tool", "tool_call_id": "a", "content": "denied"},
    ]
    session = {
        "id": "sample",
        "compactions": [{"kind": "summary", "messages": denied * 2}],
        "messages": [
            {"role": "user", "restated": True},
            *denied,
            {"role": "user", "automated_check": True},
            *denied,
            {"role": "user"},
            *denied,
        ],
    }
    assert "recovery" not in replay(session)
    report = replay(session, recovery=True)["recovery"]
    assert report["checkpoints"] == {"denied": 1}
    assert report["first_checkpoint"] == 3
    assert report["pauses"] == 1
    assert report["reviews"] == {}
