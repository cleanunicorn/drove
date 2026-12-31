"""Offline checks for the local coding benchmark."""

import json
import runpy
from functools import partial
from pathlib import Path

import httpx
import pytest

with pytest.MonkeyPatch.context() as patch:
    scripts = Path(__file__).parents[1] / "scripts"
    patch.syspath_prepend(scripts)
    bench = runpy.run_path(str(scripts / "bench_chat.py"))


def test_long_fixture_requires_a_focused_read_to_see_the_comparison(tmp_path):
    from drove.tool_output import preview_output
    from drove.tools import ToolContext, execute_tool

    path = tmp_path / "limits.py"
    path.write_text(bench["HARNESS_CASES"][1]["files"]["limits.py"])
    context = ToolContext(read_roots=(tmp_path,))

    def read(**bounds):
        args = json.dumps({"path": str(path), **bounds})
        return preview_output(execute_tool("read_file", args, context=context))

    assert "size < limit" not in read()
    assert "size < limit" in read(start_line=1, end_line=24)


async def test_benchmark_checks_edits_and_sums_usage(tmp_path):
    async def stream(**kw):
        names = {tool["function"]["name"] for tool in kw["request_options"]["tools"]}
        assert "read_tool_output" in names and "shell_execute" not in names
        yield {"kind": "usage", "usage": {"completion_tokens": 10}}
        if kw["messages"][-1]["role"] == "tool" or kw["messages"][-1].get("automated_check"):
            yield {"kind": "content", "chunk": "Done"}
        else:
            yield {
                "kind": "tool_call",
                "index": 0,
                "name": "edit_file",
                "id": "edit",
                "arguments": json.dumps(
                    {"path": "limits.py", "old_string": "<", "new_string": "<="}
                ),
            }

    case = bench["CASES"][0]
    args = case, "test", "http://localhost:8080"
    row = await bench["evaluate"](*args, context_length=8192, stream=stream)
    assert row["passed"] and row["usage"]["completion_tokens"] == 20
    assert row["tool_calls"] == 1
    assert 0 <= row["metrics"]["first_correct_edit_ms"] <= row["metrics"]["elapsed_ms"]
    source = tmp_path / case["instance_id"]
    source.mkdir()
    original = source / "limits.py"
    original.write_text(case["files"]["limits.py"])
    row = await bench["evaluate"](*args, snapshots=tmp_path, context_length=8192, stream=stream)
    assert "+    return value <= limit" in row["model_patch"]
    assert row["metrics"]["first_correct_edit_ms"] is None
    assert original.read_text() == case["files"]["limits.py"]


async def test_benchmark_does_not_trust_completion_claims():
    async def stream(**kw):
        yield {"kind": "content", "chunk": "Done"}

    row = await bench["evaluate"](
        bench["CASES"][1], "test", "http://localhost", context_length=8192, stream=stream
    )
    assert not row["passed"]


def test_swe_scoring_distinguishes_empty_patches_from_errors_and_test_failures():
    score = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "score_chat.py"))
    rows = [
        {"instance_id": i, "model_name_or_path": "test", "usage": {"total_tokens": 23}}
        for i in ("a", "b", "c", "d", "e")
    ]
    rows[0].update(cache="cold", initial_cached_tokens=0)
    report = {
        "resolved_ids": ["a"],
        "unresolved_ids": ["b"],
        "empty_patch_ids": ["c"],
        "error_ids": ["d"],
    }
    scores = score["summarize"](rows, report)
    assert [s["outcome"] for s in scores] == [
        "resolved",
        "unresolved",
        "empty",
        "error",
        "incomplete",
    ]
    assert scores[0]["usage"]["total_tokens"] == 23
    assert scores[0]["cache"] == "cold" and scores[0]["initial_cached_tokens"] == 0
    assert "cache" not in scores[1]


def test_bench_patch_handles_deleted_and_binary_files(tmp_path: Path):
    before = tmp_path / "before"
    after = tmp_path / "after"
    before.mkdir()
    after.mkdir()
    (before / "gone.py").write_text("x = 1\n")
    (before / "bin.dat").write_bytes(b"\xff\xfe\x00")
    (after / "bin.dat").write_bytes(b"\xff\xfe\x01")
    (after / "added.py").write_text("y = 2\n")
    diff = bench["patch"](before, after)
    assert "--- a/gone.py" in diff and "+++ /dev/null" in diff
    assert "--- /dev/null" in diff and "+++ b/added.py" in diff
    assert "bin.dat" not in diff


@pytest.mark.parametrize("reason", ["max_tokens", "refusal", "empty"])
async def test_interrupted_run_cannot_pass_or_export_an_edit(tmp_path, reason):
    case = bench["CASES"][0]
    source = tmp_path / case["instance_id"]
    source.mkdir()
    (source / "limits.py").write_text(case["files"]["limits.py"])

    async def stream(**kw):
        if kw["messages"][-1]["role"] == "tool" or kw["messages"][-1].get("automated_check"):
            if reason == "empty":
                yield {"kind": "content", "chunk": " "}
                return
            yield {"kind": "content", "chunk": "Partially"}
            yield {"kind": "stop_reason", "reason": reason}
        else:
            yield {
                "kind": "tool_call",
                "index": 0,
                "name": "edit_file",
                "id": "edit",
                "arguments": json.dumps(
                    {"path": "limits.py", "old_string": "<", "new_string": "<="}
                ),
            }

    for snapshots in (None, tmp_path):
        row = await bench["evaluate"](
            case, "test", "http://localhost", snapshots, context_length=8192, stream=stream
        )
        if snapshots is None:
            assert row["passed"] is False
        else:
            assert row["model_patch"] == ""
        assert reason in row["error"].lower()
        assert row["tool_calls"] == 1


async def test_benchmark_summarizes_on_overflow_and_counts_summary_tokens(monkeypatch):
    requests = []
    edit = {
        "index": 0,
        "id": "edit",
        "function": {
            "name": "edit_file",
            "arguments": json.dumps({"path": "limits.py", "old_string": "<", "new_string": "<="}),
        },
    }

    def respond(request):
        requests.append(json.loads(request.content))
        if len(requests) == 2:
            return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
        if len(requests) == 1:
            delta = {"tool_calls": [edit]}
        elif len(requests) == 3:
            delta = {"content": "Changed the comparison in limits.py."}
        else:
            delta = {"content": "Done"}
        data = {"choices": [{"delta": delta}], "usage": {"total_tokens": 10}}
        return httpx.Response(200, text=f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n")

    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", client)
    row = await bench["evaluate"](
        bench["CASES"][0], "test", "http://localhost", context_length=8192
    )
    assert row["passed"], row
    assert row["compactions"] == ["summary"]
    assert ["tools" in request for request in requests] == [True, True, False, True]
    assert row["usage"]["total_tokens"] == 30
    assert row["metrics"]["model_calls"] == 4


async def test_benchmark_rejects_silent_eof():
    def respond(request):
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Half"}}]}\n\n')

    def client(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(respond), **kwargs)

    with pytest.raises(RuntimeError, match="Incomplete response stream"):
        async for _ in bench["benchmark_stream"](
            base_url="http://localhost", model="test", messages=[], client_factory=client
        ):
            pass


async def test_loop_pause_after_correct_edit_is_not_a_pass():
    calls = 0

    async def stream(**kw):
        nonlocal calls
        calls += 1
        args = {"path": "limits.py"}
        if calls == 1:
            args.update(old_string="<", new_string="<=")
        yield {
            "kind": "tool_call",
            "index": 0,
            "name": "edit_file" if calls == 1 else "read_file",
            "id": str(calls),
            "arguments": json.dumps(args),
        }

    row = await bench["evaluate"](
        bench["CASES"][0], "test", "http://localhost", context_length=8192, stream=stream
    )
    assert not row["passed"]
    assert "paused" in row["error"]
    assert row["metrics"]["first_correct_edit_ms"] is not None


async def test_harness_plan_checks_targets_filters_and_timings(monkeypatch):
    monkeypatch.setenv("DROVE_FOCUSED_READ_MODELS", "m")

    async def stream(**kw):
        tools = {t["function"]["name"] for t in kw["request_options"]["tools"]}
        assert tools == {
            "list_files",
            "search_files",
            "read_file",
            "todo_write",
            "read_tool_output",
        }
        assert "24 relevant lines" in kw["messages"][0]["content"]
        yield {"kind": "timings", "timings": {"cache_n": 11, "prompt_n": 13}}
        yield {"kind": "timings", "timings": {"cache_n": 11, "predicted_n": 7}}
        yield {"kind": "content", "chunk": "Check limits.py in accepts_batch."}

    row = await bench["evaluate"](
        bench["HARNESS_CASES"][0],
        "m",
        "http://localhost",
        context_length=8192,
        stream=stream,
        short_reads=True,
    )
    assert row["passed"], row
    assert row["metrics"]["focused_reads"]
    assert row["initial_cached_tokens"] == 11 and row["cache"] == "warm"
    assert row["metrics"]["model_calls"] == 1
    assert row["metrics"]["timings"] == {"cache_n": 11, "prompt_n": 13, "predicted_n": 7}
    assert row["metrics"]["elapsed_ms"] >= 0


async def test_harness_timeout_and_budget_include_failure():
    import asyncio

    async def stream(**kw):
        await asyncio.sleep(10)
        yield {"kind": "content", "chunk": "Finished"}

    row = await bench["evaluate"](
        bench["CASES"][0], "m", "http://localhost", context_length=8192, timeout=0.01, stream=stream
    )
    assert row["timed_out"] and not row["passed"]
    assert row["metrics"]["model_calls"] == 1
    assert row["metrics"]["timeout_seconds"] == 0.01
    assert row["metrics"]["context_length"] == 8192
    assert row["metrics"]["timings"] == {}


async def test_guard_rejections_are_a_subset_of_failed_calls_and_pause_is_unsolved():
    async def stream(**kw):
        yield {
            "kind": "tool_call",
            "index": 0,
            "name": "search_files",
            "id": "search",
            "arguments": '{"content_query":"wrong_name"}',
        }

    row = await bench["evaluate"](
        bench["HARNESS_CASES"][1], "m", "http://localhost", context_length=8192, stream=stream
    )
    assert not row["passed"] and "paused" in row["error"]
    assert row["metrics"]["model_calls"] == 6
    assert row["metrics"]["blocked_calls"] == row["metrics"]["tool_failures"] == 3


def test_report_includes_failures_and_handles_missing_data():
    report = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "report_chat.py"))["report"]
    failed = {"passed": False, "timed_out": True, "metrics": {"elapsed_ms": 5000}}
    solved = {"passed": True, "metrics": {"elapsed_ms": 1000, "timings": {"cache_n": 4}}}
    assert report([failed])["seconds_per_solve"] is None
    stats = report([solved, failed])
    assert stats["seconds_per_solve"] == 6 and stats["solve_rate"] == 0.5
    assert stats["median_seconds"] == 3 and stats["p95_seconds"] == 5
    assert stats["timings"]["cache_n"] is None
    assert stats["outcomes"] == {"resolved": 1, "timeout": 1}
    assert stats["median_first_correct_edit_seconds"] is None
    failed["metrics"]["first_correct_edit_ms"] = 2500
    assert report([failed])["unsolved_after_correct_edit"] == 1
    assert report([failed])["median_first_correct_edit_seconds"] == 2.5
    with pytest.raises(ValueError, match="separately"):
        report([failed, {**solved, "model": "other"}])
    with pytest.raises(ValueError, match="separately"):
        report([failed, {**solved, "metrics": {"timeout_seconds": 200}}])
    with pytest.raises(ValueError, match="separately"):
        report([failed, {**solved, "metrics": {"focused_reads": True}}])
    with pytest.raises(ValueError, match="Grade predictions"):
        report([{"model_patch": "diff"}])
    assert report([{"outcome": "resolved"}])["seconds_per_solve"] is None


@pytest.mark.parametrize(
    ("case", "solutions"),
    [
        (0, {"api.py": "start <= hour < stop", "worker.py": "begin <= now < end"}),
        (1, {"web.py": "(page-1)*size", "export.py": "number*limit-limit"}),
        (2, {"accounts.py": "0 < cost <= balance"}),
        (3, {"email_queue.py": "base * (2 ** index)"}),
        (5, {"backoff.py": "min(delay, maximum)"}),
    ],
)
def test_validation_rejects_broken_partial_and_unrelated_edits(tmp_path, case, solutions):
    import re

    task = bench["VALIDATION_CASES"][case]
    for name, source in task["files"].items():
        (tmp_path / name).write_text(source)
    for name, expr in solutions.items():
        assert not bench["passes_checks"](tmp_path, task)
        path = tmp_path / name
        path.write_text(re.sub("return .*", "return " + expr, path.read_text()))
    assert bench["passes_checks"](tmp_path, task)
    path.write_text(path.read_text() + "\nextra = 10\n")
    assert not bench["passes_checks"](tmp_path, task)


@pytest.mark.parametrize("rerun", [True, False])
async def test_validation_requires_failed_then_verified_recovery(rerun):
    task = bench["VALIDATION_CASES"][-1]
    check = ("shell_execute", {"command": bench["CHECK"]})
    actions = [
        check,
        ("read_file", {"path": "backoff.py"}),
        ("edit_file", {"path": "backoff.py", "old_string": "max(", "new_string": "min("}),
    ]
    if rerun:
        actions.append(check)

    async def stream(**kw):
        if actions:
            name, args = actions.pop(0)
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": str(len(actions)),
                "name": name,
                "arguments": json.dumps(args),
            }
        else:
            yield {"kind": "content", "chunk": "Done."}

    row = await bench["evaluate"](
        task, "test", "http://localhost", context_length=8192, stream=stream
    )
    assert row["passed"] is rerun, row
    assert row["metrics"]["checks"] == ([False, True] if rerun else [False]), row
    assert row["metrics"]["tool_failures"] == 1


@pytest.mark.parametrize(
    ("reply", "passed"),
    [
        ("links.py link_valid before now <= expires_at after now < expires_at", True),
        (
            "links.py link_valid\n**Before:**\n```python\nreturn now <= expires_at\n```\n"
            "**After:**\n```python\nreturn now < expires_at\n```",
            True,
        ),
        ("links.py link_valid", False),
        ("links.py link_valid before now < expires_at after now <= expires_at", False),
        ("links.py link_valid before now <= expires_at after not now < expires_at", False),
        ("links.py link_valid before now <= expires_at after now < expires_at + 1", False),
    ],
)
async def test_diagnosis_needs_the_actual_correction(reply, passed):
    async def stream(**kw):
        yield {"kind": "content", "chunk": reply}

    row = await bench["evaluate"](
        bench["VALIDATION_CASES"][4], "test", "http://localhost", context_length=8192, stream=stream
    )
    assert row["passed"] is passed


def test_short_prompt_rejects_a_missing_guideline(monkeypatch):
    compact = bench["compact_guidelines"]
    monkeypatch.setitem(compact.__globals__, "CODING_GUIDELINES", "- Locate before\n- Reworded")
    with pytest.raises(ValueError, match="Keep output"):
        compact()


def test_benchmark_controls_and_rotation():
    orders = [bench["validation_round"](i) for i in (1, 2, 3)]
    assert len({order[0]["instance_id"] for order in orders}) == 3
    for order in orders:
        assert len({task["instance_id"] for task in order}) == len(order) == 6
    shorter = bench["compact_guidelines"]()
    regular = bench["CODING_GUIDELINES"]
    assert len(shorter) < len(regular)
    for line in regular.splitlines():
        if line.startswith(
            ("- Safe workspace", "- Verify changes", "- Read before", "- Self-heal")
        ):
            assert line in shorter


def test_recovery_check_cannot_launch_commands_or_accept_hardcoded_fix(tmp_path):
    task = bench["VALIDATION_CASES"][-1]
    output = bench["Output"](tmp_path, None, task)
    for name, source in task["files"].items():
        (tmp_path / name).write_text(source.replace("max(delay, maximum)", "5"))
    for args in ({"command": "echo x"}, {"command": bench["CHECK"], "background": True}):
        assert isinstance(output.execute("shell_execute", json.dumps(args)), bench["ToolFailure"])
    assert output.checks == []
    output.execute("shell_execute", json.dumps({"command": bench["CHECK"]}))
    assert output.checks == [True]
    assert not output.correct()


def test_validation_handles_invalid_return_and_python_boolean_operands(tmp_path):
    task = bench["VALIDATION_CASES"][2]
    for name, source in task["files"].items():
        (tmp_path / name).write_text(source)
    for expression in ("", "cost > 0 and balance", "unknown()", "cost and cost <= balance"):
        (tmp_path / "accounts.py").write_text(
            task["files"]["accounts.py"].replace("0 < cost < balance", expression)
        )
        assert not bench["passes_checks"](tmp_path, task)


def test_report_splits_cache_and_rejects_mixed_prompts():
    report = runpy.run_path(str(scripts / "report_chat.py"))["report"]
    tasks = [
        {"cache": "cold", "passed": True, "metrics": {"elapsed_ms": 500}},
        {"cache": "warm", "passed": False, "timed_out": True, "metrics": {"elapsed_ms": 1500}},
    ]
    stats = report(tasks)
    assert stats["seconds_per_solve"] == 2
    assert stats["by_cache"]["cold"]["seconds_per_solve"] == 0.5
    assert stats["by_cache"]["warm"]["outcomes"] == {"timeout": 1}
    tasks[0]["metrics"]["short_prompt"] = True
    with pytest.raises(ValueError, match="separately"):
        report(tasks)


def test_recovery_check_separates_unsupported_edits_from_wrong_values(tmp_path):
    task = bench["VALIDATION_CASES"][-1]
    output = bench["Output"](tmp_path, None, task)
    for name, source in task["files"].items():
        (tmp_path / name).write_text(source)
    path = tmp_path / "backoff.py"
    source = path.read_text()

    def check(expression):
        path.write_text(source.replace("max(delay, maximum)", expression))
        return output.execute("shell_execute", json.dumps({"command": bench["CHECK"]}))

    assert "expected capped_delay(9, 5) == 5" in check("delay")
    # Correct Python that the fixture cannot interpret must not look like a wrong value.
    unsupported = check("min([delay, maximum])")
    assert isinstance(unsupported, bench["ToolFailure"])
    assert "did not run" in unsupported and "FAILED" not in unsupported
    (tmp_path / "NOTES.md").write_text("Fixed")
    assert "did not run" in check("min(delay, maximum)")
    (tmp_path / "NOTES.md").unlink()
    signature = source.replace("maximum):", "maximum=3):")
    for name, text in (
        ("backoff.py", signature),
        ("backoff.py", source.replace("    return", "    delay = 5\n    return")),
        ("test_backoff.py", "def test_cap(): pass\n"),
    ):
        original = (tmp_path / name).read_text()
        (tmp_path / name).write_text(text)
        result = output.execute("shell_execute", json.dumps({"command": bench["CHECK"]}))
        assert "did not run" in result, name
        (tmp_path / name).write_text(original)
    assert "1 passed" in check("min(delay, maximum)")
    assert output.checks == [False] * 6 + [True]
    assert output.reproduced


async def test_recovery_must_reproduce_the_failure_before_editing():
    task = bench["VALIDATION_CASES"][-1]
    check = ("shell_execute", {"command": bench["CHECK"]})
    read = ("read_file", {"path": "backoff.py"})

    def edit(old, new):
        return ("edit_file", {"path": "backoff.py", "old_string": old, "new_string": new})

    first = edit("max(delay, maximum)", "min([delay, maximum])")
    second = edit("min([delay, maximum])", "min(delay, maximum)")
    for before, passed in (([], False), ([check], True)):
        actions = [*before, read, first, check, second, check]

        async def stream(actions=actions, **kw):
            if not actions:
                yield {"kind": "content", "chunk": "Done."}
                return
            name, args = actions.pop(0)
            call = {"index": 0, "id": str(len(actions)), "name": name}
            yield {"kind": "tool_call", **call, "arguments": json.dumps(args)}

        row = await bench["evaluate"](
            task, "test", "http://localhost", context_length=8192, stream=stream
        )
        assert row["passed"] is passed, row
        assert "error" not in row and json.dumps(row)


@pytest.mark.parametrize("suite", ["VALIDATION_CASES", "HARNESS_CASES"])
async def test_only_the_harness_plan_task_requires_error_free_calls(suite):
    validation = suite == "VALIDATION_CASES"
    reply = (
        "links.py link_valid before now <= expires_at after now < expires_at"
        if validation
        else "Check limits.py in accepts_batch."
    )
    requests = 0

    async def stream(**kw):
        nonlocal requests
        requests += 1
        if requests > 1:
            yield {"kind": "content", "chunk": reply}
            return
        arguments = '{"path": "missing.py"}'
        yield {
            "kind": "tool_call",
            "index": 0,
            "id": "r",
            "name": "read_file",
            "arguments": arguments,
        }

    row = await bench["evaluate"](
        bench[suite][4 if validation else 0],
        "test",
        "http://localhost",
        context_length=8192,
        stream=stream,
    )
    assert row["metrics"]["tool_failures"] == 1
    assert row["passed"] is validation, row
