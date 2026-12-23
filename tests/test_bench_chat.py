"""Offline checks for the local coding benchmark."""

import json
import runpy
from pathlib import Path

bench = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "bench_chat.py"))


async def test_benchmark_checks_edits_and_sums_usage(tmp_path):
    async def stream(**kw):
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
    source = tmp_path / case["instance_id"]
    source.mkdir()
    original = source / "limits.py"
    original.write_text(case["files"]["limits.py"])
    row = await bench["evaluate"](*args, snapshots=tmp_path, context_length=8192, stream=stream)
    assert "+    return value <= limit" in row["model_patch"]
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


def _script(*steps):
    steps = iter(steps)

    async def stream(**kw):
        step = next(steps)
        if isinstance(step, str):
            yield {"kind": "content", "chunk": step}
        else:
            name, args = step
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "call",
                "name": name,
                "arguments": json.dumps(args),
            }

    return stream


async def _run(name, *steps):
    case = next(case for case in bench["CASES"] if case["instance_id"] == name)
    return await bench["evaluate"](
        case, "test", "http://localhost", context_length=8192, stream=_script(*steps)
    )


async def test_job_clock_and_timeout(monkeypatch):
    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "wait")
    for case, timeout, answer in [
        ("slow-build", 30, "release-4021"),
        ("timeout", 3, "timed out index-79"),
    ]:
        poll = ("check_background_task", {"task_id": "job00001", "wait_seconds": 60})
        launch = (
            "shell_execute",
            {"command": "make build", "background": True, "timeout": timeout},
        )
        row = await _run(case, launch, poll, answer)
        assert row["passed"] and row["tool_calls"] == 2
        assert row["wait_ms"] == (2000 if case == "slow-build" else 3000)
        assert row["verified_ms"] >= row["wait_ms"]
        assert row["elapsed_ms"] >= row["verified_ms"]
        assert row["calls_after_verification"] == row["repeat_polls"] == 0
        assert not (await _run(case, answer))["passed"]


async def test_benchmark_rejects_spurious_success_and_cannot_execute_commands(tmp_path):
    unsafe = ("shell_execute", {"command": f"touch {tmp_path}/sentinel"})
    row = await _run("large-log", unsafe, "Done")
    assert not row["passed"] and row["failed_calls"] == 1
    assert not (tmp_path / "sentinel").exists()
    check = ("shell_execute", {"command": "pytest -q"})
    edit = ("edit_file", {"path": "limits.py", "old_string": "<", "new_string": "<="})
    row = await _run("short-fix", edit, check, ("list_files", {}), "Done")
    assert row["passed"] and row["calls_after_verification"] == 1
    row = await _run("short-fix", edit, "Done", "Done")
    assert not row["passed"]


async def test_pause_or_timeout_cannot_pass_even_after_a_correct_edit():
    edit = ("edit_file", {"path": "limits.py", "old_string": "<", "new_string": "<="})
    read = ("read_file", {"path": "limits.py"})
    row = await _run("inclusive-limit", edit, *[read] * 37)
    assert row["outcome"] == "paused" and not row["passed"]

    async def slow(**kw):
        if kw["messages"][-1]["role"] == "tool":
            raise TimeoutError
        async for event in _script(edit)(**kw):
            yield event

    row = await bench["evaluate"](
        bench["CASES"][0], "test", "http://localhost", context_length=8192, stream=slow
    )
    assert row["outcome"] == "timeout" and not row["passed"]


async def test_benchmark_costs_include_failures_and_missing_usage_is_unknown():
    row = await _run("inclusive-limit", "Done")
    summary = bench["summarize"]([row])
    assert summary["solves"] == 0 and summary["ms_per_solve"] is None
    solved = dict(row, passed=True, elapsed_ms=21)
    failed = dict(row, elapsed_ms=13)
    for r in (solved, failed):
        r["usage"] = {"prompt_tokens": 23}
        r["usage_coverage"]["prompt_tokens"] = 1
    summary = bench["summarize"]([solved, failed])
    assert summary["ms_per_solve"] == 34
    assert summary["prompt_tokens_per_solve"] == 46
    assert summary["completion_tokens_per_solve"] is None
    failed["usage_coverage"]["prompt_tokens"] = 0
    assert bench["summarize"]([solved, failed])["prompt_tokens_per_solve"] is None


async def test_nested_requests_retry_and_summary_are_all_metered_once(monkeypatch):
    from unittest.mock import AsyncMock

    from drove.tui.stream import ContextOverflowError

    monkeypatch.setattr("drove.chat_models.fetch_models_async", AsyncMock(return_value=[]))
    calls = []

    async def stream(**kw):
        calls.append(kw)
        yield {"kind": "usage", "usage": {"prompt_tokens": 10, "cached_tokens": 6}}
        yield {"kind": "usage", "usage": {"prompt_tokens": 11, "completion_tokens": 2}}
        if len(calls) == 1:
            step = ("explore_codebase", {"question": "Which file?"})
        elif len(calls) == 3:
            raise ContextOverflowError("force a summary and retry")
        else:
            step = "limits.py"
        async for event in _script(step)(**kw):
            yield event

    row = await bench["evaluate"](
        bench["CASES"][0], "test", "http://localhost", context_length=8192, stream=stream
    )
    assert row["requests"] == len(calls) == 5
    assert "Question: Which file?" in calls[1]["messages"][1]["content"]
    assert calls[3]["tools"] is False
    assert row["compactions"] == ["summary"]
    assert row["usage"] == {"prompt_tokens": 55, "cached_tokens": 30, "completion_tokens": 10}
    assert row["usage_coverage"] == dict.fromkeys(row["usage"], 5)
    assert row["ttft_ms"] is not None


async def test_fake_shell_does_not_grant_workspace_escape_or_swe_shell(tmp_path):
    target = tmp_path / "outside.txt"
    write = ("write_file", {"path": str(target), "content": "not allowed"})
    row = await _run("slow-build", write, "Done")
    assert row["failed_calls"] == 1 and not target.exists()
    case = next(c for c in bench["CASES"] if c["instance_id"] == "slow-build")
    (tmp_path / case["instance_id"]).mkdir()

    async def stream(**kw):
        assert not any(
            t["function"]["name"] == "shell_execute" for t in kw["request_options"]["tools"]
        )
        if kw["messages"][-1]["role"] == "tool":
            assert "denied" in kw["messages"][-1]["content"]
            yield {"kind": "content", "chunk": "Done"}
        else:
            async for event in _script(("shell_execute", {"command": "make build"}))(**kw):
                yield event

    row = await bench["evaluate"](
        case, "test", "http://localhost", snapshots=tmp_path, context_length=8192, stream=stream
    )
    assert row["outcome"] == "prediction" and row["failed_calls"] == 1


async def test_preview_requires_reading_the_hidden_line(monkeypatch):
    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")
    report = ("shell_execute", {"command": "build-report"})
    assert not (await _run("large-log", report, "widget-72b4"))["passed"]

    async def stream(**kw):
        msg = kw["messages"][-1]
        if msg["role"] == "user":
            step = report
        elif key := msg.get("progress", {}).get("output_id"):
            step = ("read_tool_output", {"output_id": key, "start_line": 132, "end_line": 132})
        else:
            step = msg["content"].split()[-1]
        async for event in _script(step)(**kw):
            yield event

    case = next(c for c in bench["CASES"] if c["instance_id"] == "large-log")
    row = await bench["evaluate"](
        case, "test", "http://localhost", context_length=8192, stream=stream
    )
    assert row["passed"] and row["retrievals"] == 1 and row["tool_calls"] == 2


async def test_productive_long_task_and_fallback_require_observed_results(monkeypatch):
    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "recovery")
    stages = [("shell_execute", {"command": f"stage {i}"}) for i in range(1, 34)]
    row = await _run("long-progress", *stages, "applied-017")
    assert row["passed"] and row["tool_calls"] == 33
    assert not (await _run("long-progress", *stages[-1:], "applied-017"))["passed"]
    commands = [
        ("shell_execute", {"command": c}) for c in ("status-a", "status-b", "release-label")
    ]
    row = await _run("alternating-failures", *commands, "canary-422")
    assert row["passed"] and row["failed_calls"] == 2


async def test_visible_tail_and_sleep_metrics(monkeypatch):
    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "preview")
    report = ("shell_execute", {"command": "build-report"})
    row = await _run("log-tail", report, "widget-238d")
    assert row["passed"] and row["retrievals"] == 0
    assert not (await _run("log-tail", report, report, "widget-238d"))["passed"]

    launch = ("shell_execute", {"command": "make build", "background": True})
    sleep = ("shell_execute", {"command": "sleep 20"})
    poll = ("check_background_task", {"task_id": "job00001"})
    row = await _run("slow-build", launch, sleep, poll, poll, "release-4021")
    assert row["passed"] and row["wait_ms"] == 20000
    assert row["fixed_sleeps"] == row["repeat_polls"] == 1


async def test_last_invalid_command_overrides_previously_correct_check():
    edit = ("edit_file", {"path": "limits.py", "old_string": "<", "new_string": "<="})
    check = ("shell_execute", {"command": "pytest -q"})
    bad = ("shell_execute", {"command": "unknown-check"})
    row = await _run("short-fix", edit, check, bad, "All tests passed")
    assert row["verified_ms"] is not None and not row["passed"]


async def test_fake_shell_rejects_unsupported_execution_modes():
    for args in ({"background": True}, {"workdir": "missing/path"}):
        report = ("shell_execute", {"command": "build-report", **args})
        row = await _run("log-tail", report, "widget-238d")
        assert row["failed_calls"] == 1 and not row["passed"]
    report = ("shell_execute", {"command": "build-report", "workdir": "."})
    assert (await _run("log-tail", report, "widget-238d"))["passed"]


async def test_simulated_wait_consumes_the_task_budget():
    case = next(c for c in bench["CASES"] if c["instance_id"] == "slow-build")
    stream = _script(
        ("shell_execute", {"command": "make build", "background": True}),
        ("shell_execute", {"command": "sleep 20"}),
        ("check_background_task", {"task_id": "job00001"}),
        "release-4021",
    )
    row = await bench["evaluate"](
        case, "test", "http://localhost", context_length=8192, timeout=5, stream=stream
    )
    assert row["outcome"] == "timeout" and not row["passed"]
    assert row["requests"] == 2


async def test_summary_cli_keeps_cache_states_separate_and_charges_errors(
    tmp_path, monkeypatch, capsys
):
    row = await _run("log-tail", ("shell_execute", {"command": "build-report"}), "widget-238d")
    warm = dict(row, elapsed_ms=20, cache_state="warm")
    error = dict(warm, passed=False, elapsed_ms=40, outcome="error", error="failed")
    rows = (warm, error, dict(error, cache_state="cold"))
    report = tmp_path / "report.jsonl"
    report.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr("sys.argv", ["bench_chat", "--summarize", str(report)])
    await bench["main"]()
    warm, cold = map(json.loads, capsys.readouterr().out.splitlines())
    assert warm["attempts"] == 2 and warm["solves"] == 1 and warm["ms_per_solve"] == 60
    assert cold["solves"] == 0 and cold["ms_per_solve"] is None


async def test_paired_cli_uses_same_seeds_and_restores_experiments(monkeypatch, capsys):
    import os

    import pytest

    async def evaluate(case, *args, seed, **kwargs):
        return dict(
            case=case["instance_id"],
            seed=seed,
            outcome="solved",
            variant=os.getenv("DROVE_HARNESS_EXPERIMENTS") or "baseline",
        )

    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "recovery")
    monkeypatch.setitem(bench["main"].__globals__, "evaluate", evaluate)
    monkeypatch.setattr(
        "sys.argv", ["bench_chat", "m", "--case", "slow-build", "--paired", "wait", "--seed", "41"]
    )
    with pytest.raises(SystemExit) as exc:
        await bench["main"]()
    assert exc.value.code == 0
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert len(rows) == 10
    for i, seed in enumerate(range(41, 46)):
        pair = rows[2 * i : 2 * i + 2]
        assert {r["case"] for r in pair} == {"slow-build"}
        assert {r["seed"] for r in pair} == {seed}
        assert {r["variant"] for r in pair} == {"wait", "baseline"}
    assert os.environ["DROVE_HARNESS_EXPERIMENTS"] == "recovery"
