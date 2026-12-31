import json

import pytest

from drove.compaction import (
    TOOL_OUTPUT_DROPPED,
    automatic_mask,
    drop_tool_outputs,
    mask_old_observations,
    outgoing_message,
    outgoing_messages,
    pending_tokens,
    restore_tool_outputs,
    revert_compaction,
    summary_request,
)
from drove.progress import TurnProgress, adaptive_options, focused_reads
from drove.tool_output import output_id, preview_output, read_tool_output
from drove.tool_policy import TRUNCATION_NOTICE
from drove.tools import ToolContext, ToolLoopBlocked, ToolLoopGuard, execute_tool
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


def test_focused_read_model_selection(monkeypatch):
    monkeypatch.delenv("DROVE_FOCUSED_READ_MODELS", raising=False)
    assert focused_reads("dealignai/Qwen4-35B-A3B-Q4_K_M.gguf")
    assert focused_reads("qwen4-q4")
    assert focused_reads("Qwen4.Q4_K_M.gguf")
    assert not focused_reads("qwen40-q4")
    assert not focused_reads("unsloth/Qwen4.5-35B-A3B-GGUF:Q4_K_M")
    assert not focused_reads("qwen4-q8_0")
    assert not focused_reads("qwen3:4b")
    monkeypatch.setenv("DROVE_FOCUSED_READ_MODELS", "local, custom")
    assert focused_reads("custom")
    assert not focused_reads("qwen4-q4")
    monkeypatch.setenv("DROVE_FOCUSED_READ_MODELS", "")
    assert not focused_reads("qwen4-q4")


def test_focused_preview_says_the_file_continues_past_the_capture(tmp_path):
    source = "".join(f"def function_{n}(): return {n}\n" for n in range(1, 501))
    (tmp_path / "lib.py").write_text(source)
    body = execute_tool(
        "read_file", json.dumps({"path": "lib.py"}), context=ToolContext(cwd=tmp_path)
    )
    preview = preview_output(body, focus_line=40)
    assert "40| def function_40()" in preview and "200| " not in preview
    assert "[more lines: showing 1-200 of 500; continue with start_line=201]" in preview


def test_qwen_read_follows_verified_hit_and_preserves_capture(monkeypatch):
    monkeypatch.delenv("DROVE_FOCUSED_READ_MODELS", raising=False)
    tracker = TurnProgress("qwen4-q4")
    body = "".join(f"{n}| def function_{n}(): pass\n" for n in range(1, 201))
    args = {"path": "src/lib.py"}
    search = {"name": "search_files", "arguments": '{"path":"src","content_query":"function"}'}
    tracker.observe(
        search,
        "lib.py-83- context\n"
        "lib.py:84: def function_84(): pass [read_file start_line=84 end_line=84]",
        "done",
        {},
    )
    history = _read(tracker, args, body)
    preview = outgoing_messages(history)[-1]["content"]
    assert "84| def function_84(): pass" in preview
    assert "100| def function_100(): pass" in preview
    assert "200| " not in preview and "1| def function_1()" not in preview
    assert output_id(body) in preview and history[-1]["content"] == body
    assert pending_tokens(history) == len(preview) // 4
    assert preview in summary_request(history, slice(0, len(history)))[-1]["content"]
    query = json.dumps({"output_id": output_id(body), "query": "function_200"})
    assert "function_200" in read_tool_output(query, history, [])
    history += _read(tracker, args, body)
    assert "Unchanged" in outgoing_messages(history)[-1]["content"]
    tracker.observe(search, "lib.py:150: def function_150(): pass", "done", {})
    history += _read(tracker, args, body)
    assert "150| def function_150()" in outgoing_messages(history)[-1]["content"]
    tracker.observe({"name": "edit_file"}, "", "done", {})
    history += _read(tracker, args, body)
    assert outgoing_messages(history)[-1]["content"] == preview_output(body)


def test_qwen_focus_requires_a_matching_default_numbered_read(monkeypatch):
    monkeypatch.delenv("DROVE_FOCUSED_READ_MODELS", raising=False)
    body = "1| target\n" + "2| " + "x" * 5000 + "\n"
    search = {"name": "search_files", "arguments": '{"content_query":"target"}'}
    for model, extra, text in [
        ("other", {}, body),
        ("qwen4-q4", {"path": "other.py"}, body),
        ("qwen4-q4", {"start_line": 1}, body),
        ("qwen4-q4", {"limit": 200}, body),
        ("qwen4-q4", {"numbered": False}, body),
        ("qwen4-q4", {}, body.replace("target", "changed")),
        ("qwen4-q4", {}, body + TRUNCATION_NOTICE),
    ]:
        tracker = TurnProgress(model)
        tracker.observe(search, "a.py:1: target", "done", {})
        history = _read(tracker, {"path": "a.py", **extra}, text)
        assert outgoing_messages(history)[-1]["content"] == preview_output(text)


def test_replay_respects_qwen_preview_changes(monkeypatch):
    monkeypatch.delenv("DROVE_FOCUSED_READ_MODELS", raising=False)
    body = "".join(f"{n}| def function_{n}(): pass\n" for n in range(1, 201))
    messages = []
    for line in (1, 91, 91):
        query = {"content_query": f"function_{line}"}
        for name, args, result in [
            ("search_files", query, f"a.py:{line}: def function_{line}(): pass"),
            ("read_file", {"path": "a.py"}, body),
        ]:
            fn = {"name": name, "arguments": json.dumps(args)}
            messages.append(
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "call", "function": fn}],
                    "tool_runs": [{"state": "done"}],
                }
            )
            messages.append({"role": "tool", "tool_call_id": "call", "content": result})
    session = {"id": "test", "messages": messages, "model": "qwen4-q4"}
    assert replay(session)["duplicates"] == 1
    assert replay({**session, "model": "other"})["duplicates"] == 2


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
    # Only the preview can be reclaimed. Below the threshold that is too little.
    assert automatic_mask(history, 8000, 10000, 0.85) is None
    masked = automatic_mask(history, 8500, 10000, 0.85)
    assert masked is not None
    assert outgoing_messages(masked.history)[-1]["content"] == preview_output(body)
    assert outgoing_messages(history[-1:])[0]["content"] == preview_output(body)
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


def test_search_guidance_is_limited_to_consecutive_misses_and_once_per_response():
    tracker = TurnProgress()
    empty = "No matches found.\n[skipped 1 binary, oversized or undecodable files]"

    def search(result=empty, status="done"):
        return tracker.observe({"name": "search_files"}, result, status, {})

    assert "progress" not in search()
    assert "progress" not in search("found.py:1: match")
    assert "progress" not in search()
    assert "progress" not in search(status="failed")
    assert "progress" not in search()
    hint = search()
    assert hint["content"] == empty
    sent = outgoing_messages([hint])[0]["content"]
    assert "exact identifier" in sent and "start_line=1 and end_line=24" in sent
    search("a.py")
    assert "progress" not in search()
    assert "progress" not in search()
    tracker.begin_batch()
    assert "progress" not in search()
    tracker.observe({"name": "list_files"}, "b.py", "done", {})
    assert "progress" not in search()
    assert "notice" in search()["progress"]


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
    assert transcript.count(preview_output("file text" * 500)) == 1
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


@pytest.mark.parametrize(
    ("search", "read"),
    [
        (None, "{cwd}/lib/lib"),
        ("{cwd}", "lib/lib"),
        ("lib", "./lib/../lib/lib"),
        ("~/repo/lib", "lib/lib"),
        ("lib/lib", "~/repo/lib/lib"),
        ("{cwd}/lib/lib", "lib/lib"),
    ],
)
def test_focus_matches_any_spelling_of_the_same_path(tmp_path, monkeypatch, search, read):
    monkeypatch.delenv("DROVE_FOCUSED_READ_MODELS", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    cwd = tmp_path / "repo"
    (cwd / "lib").mkdir(parents=True)
    # The directory and its file share a name, like a search of one file would.
    (cwd / "lib" / "lib").write_text("".join(f"value_{n} = {n}  # setting\n" for n in range(190)))
    tracker = TurnProgress("qwen4-q4", cwd)
    context = ToolContext(cwd=cwd)

    def run(name, **args):
        call = {"name": name, "arguments": json.dumps(args), "id": name}
        result = execute_tool(name, call["arguments"], context=context)
        return tracker.observe(call, result, "done", {})

    path = {} if search is None else {"path": search.format(cwd=cwd)}
    run("search_files", content_query="value_90 ", **path)
    message = run("read_file", path=read.format(cwd=cwd))
    assert message["progress"]["focus_line"] == 91


def test_blocked_calls_do_not_hide_repeated_reads():
    tracker = TurnProgress()
    guard = ToolLoopGuard()
    for _ in range(guard.MAX_REPEAT_READS):
        guard.record("list_files", "{}", failed=False)
    blocked = guard.check("list_files", "{}")
    assert isinstance(blocked, ToolLoopBlocked)
    history = _read(tracker, {"path": "a"}, "same")
    for _ in range(36):
        history += _read(tracker, {"path": "a"}, "same")
        tracker.begin_batch()
        fn = {"name": "list_files", "arguments": "{}"}
        history += [
            {
                "role": "assistant",
                "tool_calls": [{"id": "l", "function": fn}],
                "tool_runs": [{"state": "failed"}],
            },
            {**tracker.observe({**fn, "id": "l"}, blocked, "failed", {}), "content": str(blocked)},
        ]
    assert tracker.stalls == tracker.recoveries == 3
    # A saved session has only the text of the blocked result.
    report = replay({"id": "test", "messages": history})
    assert report["duplicates"] == 36 and report["first_checkpoint"] == 24


def test_blocked_search_keeps_the_hits_it_repeats(monkeypatch):
    monkeypatch.delenv("DROVE_FOCUSED_READ_MODELS", raising=False)
    tracker = TurnProgress("qwen4-q4")
    body = "".join(f"{n}| def function_{n}(): pass\n" for n in range(1, 201))
    search = {"name": "search_files", "arguments": '{"content_query":"function_90"}'}
    tracker.observe(search, "lib.py:90: def function_90(): pass", "done", {})
    tracker.observe(search, ToolLoopBlocked("Error: Loop detected"), "failed", {})
    [_, read] = _read(tracker, {"path": "lib.py"}, body)
    assert read["progress"]["focus_line"] == 90


def test_replay_uses_the_session_directory_and_counts_refused_launches(tmp_path, monkeypatch):
    monkeypatch.delenv("DROVE_FOCUSED_READ_MODELS", raising=False)
    body = "".join(f"{n}| def function_{n}(): pass\n" for n in range(1, 201))
    search = {"content_query": "function_90"}
    read = ("read_file", {"path": str(tmp_path / "a.py")}, body, "done")
    launch = "Error: Loop detected — 5 launches in a row were refused because all slots are in use"
    messages = []
    for name, args, result, status in [
        read,
        ("search_files", search, "a.py:90: def function_90(): pass", "done"),
        read,
        *[("shell_execute", {"command": "make", "background": True}, launch, "failed")] * 12,
        *[read] * 12,
    ]:
        fn = {"name": name, "arguments": json.dumps(args)}
        call = {"id": "call", "function": fn}
        runs = [{"state": status}]
        messages.append({"role": "assistant", "tool_calls": [call], "tool_runs": runs})
        messages.append({"role": "tool", "tool_call_id": "call", "content": result})
    session = {"id": "test", "messages": messages[:6], "model": "qwen4-q4", "cwd": str(tmp_path)}
    # The search moved the focus, so the second read is new.
    assert replay(session)["duplicates"] == 0
    # Refused launches occupy the window, as they do live.
    report = replay({**session, "messages": messages, "model": "other"})
    assert report["duplicates"] == 13 and report["first_checkpoint"] == 27
