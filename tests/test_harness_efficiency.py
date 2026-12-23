"""Prompt previews and scope of experimental harness tools."""

from drove.efficiency import enabled, tool_definitions
from drove.tools import TOOL_DEFINITIONS


def test_experiments_are_independent_and_do_not_mutate_builtin_schemas(monkeypatch):
    monkeypatch.delenv("DROVE_HARNESS_EXPERIMENTS", raising=False)
    assert not enabled("preview")
    before = len(TOOL_DEFINITIONS)
    assert tool_definitions() == TOOL_DEFINITIONS
    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview, recovery")
    assert enabled("recovery") and not enabled("wait")
    assert tool_definitions()[-1]["function"]["name"] == "read_tool_output"
    assert len(TOOL_DEFINITIONS) == before


def result(text, *, status="done", name="shell_execute"):
    from drove.efficiency import mark_output

    msg = {"role": "tool", "content": text, "tool_call_id": "reused"}
    mark_output(msg, {"name": name}, status)
    return msg


def test_preview_preserves_transcript_diagnostics_and_token_estimates(monkeypatch):
    from drove.compaction import (
        mask_old_observations,
        outgoing_messages,
        pending_tokens,
        summary_request,
    )

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")
    text = "STDOUT:\n" + "漢字\n" * 800 + "WARNING: almost full\n" + "z" * 3000 + "\nReturn code: 0"
    msg = result(text)
    shown = outgoing_messages([msg])[0]
    assert len(shown["content"].encode()) <= 2048
    assert "WARNING: almost full" in shown["content"]
    assert "read_tool_output" in shown["content"]
    assert "progress" not in shown and msg["content"] == text
    assert shown["content"].endswith("Return code: 0")
    assert pending_tokens([msg]) == len(shown["content"]) // 4
    masked, savings = mask_old_observations([msg], keep_results=0)
    reduced = outgoing_messages(masked.history)[0]["content"]
    assert savings == (len(shown["content"]) - len(reduced)) // 4
    failed = result(text[:-1] + "1", status="failed")
    assert outgoing_messages([failed])[0]["content"] == failed["content"]
    summary = summary_request([msg, failed], slice(0, 2))[-1]["content"]
    assert "Return code: 0" in summary and "Return code: 1" in summary
    monkeypatch.delenv("DROVE_HARNESS_EXPERIMENTS")
    assert outgoing_messages([msg])[0]["content"] == text


def test_repeat_status_only_shortens_when_terminal_result_is_visible(monkeypatch):
    from drove.compaction import mask_old_observations, outgoing_messages

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "wait")
    text = "Task 12345678 status: timed out after 3s\n" + "details" * 100
    msg = result(text, name="check_background_task")
    repeated = outgoing_messages([msg, msg])
    assert repeated[0]["content"] == text
    assert "timed out" in repeated[1]["content"] and "details" not in repeated[1]["content"]
    masked, _ = mask_old_observations([msg, msg], keep_results=1)
    assert outgoing_messages(masked.history)[1]["content"] == text
    assert outgoing_messages([msg, {"role": "user", "content": "next"}, msg])[-1]["content"] == text
    running = result("Task 12345678 status: running for 3s\n", name="check_background_task")
    assert outgoing_messages([running, running])[-1]["content"] == running["content"]


def test_summary_respects_its_smaller_budget_and_disabled_wait(monkeypatch):
    from drove.compaction import TOOL_RESULT_PREVIEW, render_transcript

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview,wait")
    text = "STDOUT:\n" + "step\n" * 1000 + "Return code: 0"
    shown = render_transcript([result(text)], None).removeprefix("Tool result:\n")
    assert len(shown.encode()) <= TOOL_RESULT_PREVIEW
    assert "read_tool_output" in shown and shown.endswith("Return code: 0")
    task = result("Task abc status: finished\n" + text, name="check_background_task")
    assert "Return code: 0" in render_transcript([task], None)
    monkeypatch.delenv("DROVE_HARNESS_EXPERIMENTS")
    assert render_transcript([task], None) == render_transcript([result(task["content"])], None)


def test_preview_budgets_include_recovery_notices(monkeypatch):
    from drove.compaction import TOOL_RESULT_PREVIEW, outgoing_messages, render_transcript

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview,recovery")
    msg = result("STDOUT:\n" + "step\n" * 1000 + "Return code: 0")
    notice = "\n[Verification] Check passed. Finish if all requested outcomes are covered."
    msg["progress"]["recovery_notice"] = notice
    outgoing = outgoing_messages([msg])[0]["content"]
    summary = render_transcript([msg], None).removeprefix("Tool result:\n")
    for shown, budget in [(outgoing, 2048), (summary, TOOL_RESULT_PREVIEW)]:
        assert len(shown.encode()) <= budget
        assert "read_tool_output" in shown and shown.endswith("Return code: 0" + notice)


def test_disabled_preview_needs_no_remote_approval(monkeypatch, tmp_path):
    from drove.tool_policy import PolicyContext, decide

    monkeypatch.delenv("DROVE_HARNESS_EXPERIMENTS", raising=False)
    assert not decide(
        "read_tool_output", "{}", PolicyContext(tmp_path, remote_endpoint=True)
    ).prompt


async def test_schema_wire_and_cache_coverage(monkeypatch):
    import json

    import httpx

    from drove.tui.stream import stream_chat_events

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")

    def send(request):
        payload = json.loads(request.content)
        assert "read_tool_output" in [t["function"]["name"] for t in payload["tools"]]
        usage = {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 7}}
        return httpx.Response(
            200, text="data: " + json.dumps({"usage": usage}) + "\n\ndata: [DONE]\n"
        )

    events = [
        e
        async for e in stream_chat_events(
            base_url="http://localhost",
            model="m",
            messages=[],
            client_factory=lambda **kw: httpx.AsyncClient(
                transport=httpx.MockTransport(send), **kw
            ),
        )
    ]
    assert [e["usage"]["cached_tokens"] for e in events if e["kind"] == "usage"] == [7]


def test_retrieve_saved_lines_after_mask_resume_and_export(tmp_path, monkeypatch):
    import json

    from drove.compaction import drop_tool_outputs
    from drove.efficiency import read_tool_output
    from drove.session_export import export_markdown
    from drove.sessions import load_session, new_session, save_session, session_path
    from drove.tools import ToolFailure

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")
    first = result("a" * 3000 + "\nimportant\n" + "b" * 3000)
    second = result("other\n" * 700)
    assert first["progress"]["output_id"] != second["progress"]["output_id"]
    session = new_session("m")
    compacted = drop_tool_outputs([first, second], keep_results=0)
    session.messages.extend(compacted.history)
    session.record_compaction("tools", compacted.archived, None)
    save_session(tmp_path, session)
    loaded = load_session(session_path(tmp_path, session))
    assert "important" in export_markdown(loaded)

    def read(**overrides):
        args = {"output_id": first["progress"]["output_id"], **overrides}
        return read_tool_output(json.dumps(args), loaded.messages, loaded.compactions)

    assert read(start_line=2, end_line=2).strip() == "important"
    assert read(offset=3001, limit=9) == "important"
    assert len(read().encode()) <= 2048 and "offset=" in read()
    for args in ({"offset": -1}, {"start_line": False}, {"offset": 1, "end_line": 4}, {"limit": 0}):
        assert isinstance(read(**args), ToolFailure)
    assert isinstance(read(output_id="../../other-session"), ToolFailure)
    loaded.compactions.clear()
    assert isinstance(read(), ToolFailure)


def test_retrieval_requires_a_retained_reference_after_undo(monkeypatch):
    import json

    from drove.compaction import drop_tool_outputs
    from drove.efficiency import read_tool_output
    from drove.tools import ToolFailure

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")
    old, undone = result("before\n" * 500), result("after\n" * 500)
    duplicate = result(old["content"])
    compacted = drop_tool_outputs([old, undone, duplicate], keep_results=0)
    archives = [{"kind": "tools", "messages": compacted.archived}]
    kept = compacted.history[:1]

    def read(message):
        args = {"output_id": message["progress"]["output_id"], "end_line": 1}
        return read_tool_output(json.dumps(args), kept, archives)

    assert read(old) == "before\n"
    assert isinstance(read(undone), ToolFailure)
    assert isinstance(read(duplicate), ToolFailure)
    archives.append({"kind": "summary", "messages": kept})
    kept = []
    assert read(old) == "before\n"
    old["content"] = "mismatched output"
    assert isinstance(read(old), ToolFailure)


async def test_real_loop_recovers_middle_without_a_second_execution(tmp_path, monkeypatch):
    import json

    from drove.agent_loop import AgentLoop, AgentRun
    from drove.compaction import outgoing_messages
    from drove.tool_policy import PolicyContext, decide

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")
    body = "STDOUT:\n" + "head\n" * 500 + "important\n" + "tail\n" * 500 + "Return code: 0"
    calls = []

    def execute(name, arguments, **kw):
        calls.append(name)
        return body

    class Output:
        async def event(self, *args, **kw):
            pass

        def progress(self, text):
            pass

        def note(self, text):
            pass

    async def stream(messages, **kw):
        results = [m for m in messages if m["role"] == "tool"]
        if not results:
            name, args = "shell_execute", {"command": "fake-build"}
        elif len(results) == 1:
            shown = outgoing_messages(messages)[-1]["content"]
            assert "important" not in shown and results[0]["content"] == body
            name = "read_tool_output"
            handle = results[0]["progress"]["output_id"]
            assert handle in shown
            args = {"output_id": handle, "start_line": 502, "end_line": 502}
        else:
            assert results[-1]["content"].strip() == "important"
            yield {"kind": "content", "chunk": "found"}
            return
        yield {
            "kind": "tool_call",
            "index": 0,
            "name": name,
            "id": "a",
            "arguments": json.dumps(args),
        }

    run = AgentRun("http://localhost", "m", "go", tmp_path, skip_permissions=True)
    agent = AgentLoop(run, Output(), stream=stream, execute=execute)
    await agent.prompt("go")
    assert calls == ["shell_execute"] and agent.reply == "found"
    assert decide("read_tool_output", "{}", PolicyContext(tmp_path, remote_endpoint=True)).prompt


def test_masked_handle_respects_resume_mode_and_archived_content(monkeypatch):
    from drove.compaction import drop_tool_outputs, mask_old_observations, outgoing_messages

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")
    original = result("x" * 8000)
    key = original["progress"]["output_id"]
    auto, _ = mask_old_observations([original], keep_results=0)
    manual = drop_tool_outputs([original], keep_results=0)
    for remaining in (auto.history, manual.history):
        assert key not in remaining[0]["content"]
        assert key in outgoing_messages(remaining)[0]["content"]
        monkeypatch.delenv("DROVE_HARNESS_EXPERIMENTS")
        assert "read_tool_output" not in outgoing_messages(remaining)[0]["content"]
        monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")
        assert key in outgoing_messages(remaining)[0]["content"]


def test_automatic_mask_keeps_command_and_exit_with_preview(monkeypatch):
    import json

    from drove.compaction import mask_old_observations, outgoing_messages, render_transcript

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")
    fn = {"name": "shell_execute", "arguments": json.dumps({"command": "make build"})}
    request = {"role": "assistant", "tool_calls": [{"id": "reused", "function": fn}]}
    original = result("STDOUT:\n" + "ok\n" * 1000 + "Return code: 0")
    masked, _ = mask_old_observations([request, original], keep_results=0)
    for shown in [
        outgoing_messages(masked.history)[-1]["content"],
        render_transcript(masked.history, None),
    ]:
        assert "make build" in shown and "exit 0" in shown and "1002 lines" in shown
        assert "read_tool_output" in shown and "re-run" not in shown


def test_multibyte_pages_are_contiguous_and_requests_are_guarded(monkeypatch):
    import json
    import re

    from drove.efficiency import read_tool_output
    from drove.tools import ToolLoopGuard

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")
    original = result("start漢🙂" * 1000)
    found = ""
    guard = ToolLoopGuard()
    while len(found) < len(original["content"]):
        args = json.dumps({"output_id": original["progress"]["output_id"], "offset": len(found)})
        assert not guard.check("read_tool_output", args)
        chunk = read_tool_output(args, [original], [])
        assert 0 < len(chunk.encode()) <= 2048
        notice = re.search(r"\n\[More available from offset=(\d+)\.\]$", chunk)
        if notice:
            assert int(notice[1]) == len(found) + notice.start()
            chunk = chunk[: notice.start()]
        found += chunk
    assert found == original["content"]
    for _ in range(3):
        guard.record("read_tool_output", args, failed=False, result=chunk)
    assert guard.check("read_tool_output", args)


def test_disabling_recovery_removes_hints_but_keeps_read_notices(monkeypatch):
    from drove.compaction import outgoing_messages

    msg = result("log")
    msg["progress"] = {"notice": " read", "recovery_notice": " trial"}
    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "recovery")
    assert outgoing_messages([msg])[0]["content"] == "log read trial"
    monkeypatch.delenv("DROVE_HARNESS_EXPERIMENTS")
    assert outgoing_messages([msg])[0]["content"] == "log read"


async def test_paused_exploration_is_not_a_successful_tool_result(tmp_path, monkeypatch):
    from drove.agent_loop import run_explore_subagent
    from drove.tools import ToolContext, ToolFailure

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "recovery")

    async def stream(**kw):
        yield {
            "kind": "tool_call",
            "index": 0,
            "name": "search_files",
            "arguments": '{"pattern":"a"}',
            "id": "a",
        }

    output = await run_explore_subagent(
        '{"question":"Find a"}',
        ToolContext(cwd=tmp_path),
        base_url="http://localhost",
        model="m",
        stream=stream,
        execute=lambda *args, **kw: "unchanged",
    )
    assert isinstance(output, ToolFailure) and "Paused" in output
