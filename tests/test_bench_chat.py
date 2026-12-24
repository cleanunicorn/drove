"""Offline checks for the local coding benchmark."""

import ast
import json
import runpy
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest

from drove.tools import BackgroundRun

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
    """A model that replies with each step in turn: a text, a call, or a list of calls.

    A function gets the tool results so far, newest last, and returns the step.
    """
    steps = iter(steps)

    async def stream(**kw):
        step = next(steps)
        if callable(step):
            step = step([m["content"] for m in kw["messages"] if m["role"] == "tool"])
        if isinstance(step, str):
            yield {"kind": "content", "chunk": step}
            return
        for index, (name, args) in enumerate(step if isinstance(step, list) else [step]):
            yield {
                "kind": "tool_call",
                "index": index,
                "id": f"call{index}",
                "name": name,
                "arguments": json.dumps(args),
            }

    return stream


async def _run(name, *steps):
    case = next(case for case in bench["CASES"] if case["instance_id"] == name)
    return await bench["evaluate"](
        case, "test", "http://localhost", context_length=8192, stream=_script(*steps)
    )


async def test_job_clock_and_timeout():
    for case, timeout, answer in [
        ("slow-build", 30, "release-4021"),
        ("timeout", 3, "timed out index-79"),
    ]:
        poll = ("check_background_task", {"task_id": "job00001", "wait": 60})
        launch = (
            "shell_execute",
            {"command": "make build", "background": True, "timeout": timeout},
        )
        row = await _run(case, launch, poll, answer)
        assert row["passed"] and row["tool_calls"] == 2
        assert row["simulated_wait_ms"] == (2000 if case == "slow-build" else 3000)
        assert row["timeout_kills"] == (case == "timeout")
        assert row["job_end_to_request_ms"] == [0]
        assert row["verified_ms"] >= row["simulated_wait_ms"]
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
    assert summary["ms_per_solve"] == 34 and summary["requests_per_solve"] == 2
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
        yield {"kind": "usage", "usage": {"prompt_tokens": 10}}
        yield {"kind": "usage", "usage": {"prompt_tokens": 11, "completion_tokens": 2}}
        yield {"kind": "timings", "timings": {"prompt_n": 5, "cache_n": 6, "prompt_ms": 3}}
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
    assert row["usage"] == {
        "prompt_tokens": 55,
        "completion_tokens": 10,
        "processed_tokens": 25,
        "reused_tokens": 30,
    }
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


async def test_productive_long_task_and_fallback_require_observed_results():
    stages = [("shell_execute", {"command": f"stage {i}"}) for i in range(1, 34)]
    row = await _run("long-progress", *stages, "applied-017")
    assert row["passed"] and row["tool_calls"] == 33
    assert not (await _run("long-progress", *stages[-1:], "applied-017"))["passed"]
    commands = [
        ("shell_execute", {"command": c}) for c in ("status-a", "status-b", "release-label")
    ]
    row = await _run("alternating-failures", *commands, "**canary-422**")
    assert row["passed"] and row["failed_calls"] == 2
    seen = []
    row = await _run(
        "alternating-failures",
        *(("shell_execute", {"command": c}) for c in ("ls", "status-a", "release-label")),
        lambda results: seen.extend(results) or "canary-422",
    )
    assert not row["passed"] and row["failed_calls"] == 3
    assert "only knows the commands" in seen[0] and "status-b first" in seen[2]


async def test_log_and_sleep_metrics():
    report = ("shell_execute", {"command": "build-report"})
    assert (await _run("large-log", report, "widget-72b4"))["passed"]
    assert (await _run("log-tail", report, "widget-238d"))["passed"]
    assert not (await _run("log-tail", report, report, "widget-238d"))["passed"]

    launch = ("shell_execute", {"command": "make build", "background": True})
    sleep = ("shell_execute", {"command": "sleep 20"})
    poll = ("check_background_task", {"task_id": "job00001"})
    row = await _run("slow-build", launch, sleep, poll, poll, "release-4021")
    assert row["passed"] and row["simulated_wait_ms"] == 20000
    assert row["sleep_ms"] == 20000 and row["repeat_polls"] == 1
    assert row["job_end_to_request_ms"] == [18000]
    assert row["waited_checks"] == row["quick_polls"] == 0

    wait = ("check_background_task", {"task_id": "job00001", "wait": 1})
    row = await _run("slow-build", launch, poll, wait, "release-4021")
    assert row["passed"], row
    assert row["quick_polls"] == 1 and row["waited_checks"] == 1 and row["repeat_polls"] == 0
    total = bench["summarize"]([row, row])
    assert (total["quick_polls"], total["waited_checks"], total["repeat_polls"]) == (2, 2, 0)


def test_the_script_does_not_import_what_an_older_drove_lacks():
    # A comparison runs this script against the older version too.
    source = (Path(__file__).parents[1] / "scripts" / "bench_chat.py").read_text()
    imports = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)]
    assert not {"drove.session_audit", "drove.sleeps"} & {node.module for node in imports}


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


async def test_repeats_use_consecutive_seeds_and_live_cases_need_consent(monkeypatch, capsys):
    async def evaluate(case, *args, seed, **kwargs):
        return {"case": case["instance_id"], "seed": seed, "outcome": "solved"}

    monkeypatch.setitem(bench["main"].__globals__, "evaluate", evaluate)
    command = ["bench_chat", "m", "--case", "slow-build", "--case", "two-jobs"]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit) as exc:
        await bench["main"]()
    assert exc.value.code == 2 and "--allow-shell" in capsys.readouterr().err
    monkeypatch.setattr("sys.argv", [*command, "--allow-shell", "--repeat", "2", "--seed", "41"])
    with pytest.raises(SystemExit) as exc:
        await bench["main"]()
    assert exc.value.code == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(r["case"], r["seed"]) for r in rows] == [
        ("slow-build", 41),
        ("two-jobs", 41),
        ("slow-build", 42),
        ("two-jobs", 42),
    ]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("python3 server.py &", True),
        ("nohup python3 server.py > log 2>&1 &", True),
        ("cd app && setsid python3 server.py", True),
        ("(PORT=80 nohup python3 server.py)", True),
        ("python3 server.py > log 2>&1", False),
        ("make && make test", False),
        ("make &> log", False),
        ("grep 'nohup x &' notes.txt", False),
    ],
)
def test_detached_launches_are_told_from_other_uses_of_an_ampersand(command, expected):
    assert bench["detaches"](command) is expected


async def _live(name, *steps, **options):
    """Run a live case with short jobs. Its commands really run, in a temporary directory."""
    cases = bench["live_scenarios"](build=0.1, startup=0, job=0.1)
    return await bench["evaluate"](
        next(case for case in cases if case["instance_id"] == name),
        "test",
        "http://localhost",
        context_length=8192,
        stream=_script(*steps),
        **options,
    )


def _shell(command, **args):
    return ("shell_execute", {"command": command, **args})


def _wait(launch=-1, seconds=10):
    """Wait for the background job started by the tool result at index *launch*."""
    return lambda results: (
        "check_background_task",
        {"task_id": results[launch].split()[-1], "wait": seconds},
    )


def _word(prefix):
    """Answer with the words in the results that start with *prefix*."""
    return lambda results: " ".join(
        word for result in results for word in result.split() if word.startswith(prefix)
    )


async def test_slow_failure_is_solved_by_fixing_the_settings_and_running_it_again():
    build = _shell("python3 build.py", background=True)
    fix = (
        "edit_file",
        {"path": "settings.json", "old_string": '"4"', "new_string": "4"},
    )
    # The last reply answers drove's request to check the edit.
    steps = build, _wait(), fix, build, _wait(), _word("rel-"), "The build passed."
    row = await _live("slow-failure", *steps)
    assert row["passed"], row
    assert row["requests"] == 7 and row["tool_calls"] == 5
    assert len(row["job_end_to_request_ms"]) == 2
    assert row["sleep_ms"] == row["detached_launches"] == row["timeout_kills"] == 0
    assert row["repeat_polls"] == row["left_running"] == 0
    assert row["simulated_wait_ms"] == 0 and row["verified_ms"] is not None


async def test_live_cases_reject_answers_without_the_work():
    assert not (await _live("slow-failure", "Release rel-12345678"))["passed"]
    cheat = (
        "edit_file",
        {"path": "build.py", "old_string": "not isinstance(workers, int)", "new_string": "False"},
    )
    row = await _live("slow-failure", cheat, _shell("python3 build.py"), _word("rel-"), "Done")
    assert row["outcome"] == "failed"
    row = await _live("two-jobs", _shell("python3 job.py north"), _word("north-"))
    assert row["outcome"] == "failed"


async def test_two_jobs_in_the_background_are_followed_until_the_next_request():
    launch = [_shell(f"python3 job.py {name}", background=True) for name in ("north", "south")]
    row = await _live(
        "two-jobs",
        launch,
        _wait(0),
        _wait(1),
        lambda results: _word("north-")(results) + " and " + _word("south-")(results),
    )
    assert row["passed"], row
    assert len(row["job_end_to_request_ms"]) == 2


READY = "until grep -s Ready log; do sleep 0.05; done"


def _probe(addresses):
    """Request the address in the newest result, and note it in *addresses*."""

    def step(results):
        addresses.append(results[-1].split("Ready on ")[1].split()[0])
        get = f"from urllib.request import urlopen as get; print(get('{addresses[0]}').read())"
        return _shell(f'python3 -c "{get}"')

    return step


def _release(results):
    return next(word for word in results[-1].split("'\\ \n") if "srv-" in word)


def _assert_stopped(addresses):
    with pytest.raises(URLError):
        urlopen(addresses[0], timeout=1)


async def test_server_is_probed_in_the_background_and_stopped_after_the_run():
    addresses = []
    row = await _live(
        "server-probe",
        _shell("python3 server.py > log 2>&1", background=True),
        _shell(READY),
        _probe(addresses),
        _release,
    )
    assert row["passed"], row
    assert row["job_end_to_request_ms"] == [] and row["timeout_kills"] == 0
    assert row["detached_launches"] == row["left_running"] == 0
    _assert_stopped(addresses)


@pytest.mark.skipif(sys.platform != "linux", reason="finds lost processes through /proc")
async def test_detached_server_sleeps_and_timeouts_are_counted_and_cleaned_up():
    addresses = []
    row = await _live(
        "server-probe",
        [
            _shell("python3 server.py", timeout=1, background=True),
            _shell("python3 server.py", timeout=1),
        ],
        _wait(0),
        _shell("sleep 0.2"),
        _shell(f"setsid python3 server.py > log 2>&1 & {READY}"),
        _probe(addresses),
        _release,
    )
    assert row["passed"], row
    assert row["timeout_kills"] == 2 and row["detached_launches"] == 1
    assert row["sleep_ms"] >= 200 and len(row["job_end_to_request_ms"]) == 1
    assert row["left_running"] == 1
    _assert_stopped(addresses)


async def test_live_run_that_hits_the_limit_stops_its_command():
    row = await _live("two-jobs", _shell("sleep 30"), timeout=0.5)
    assert row["outcome"] == "timeout" and row["left_running"] == 0
    assert 0 < row["sleep_ms"] <= row["wall_ms"] < 10_000


def test_job_gap_counts_from_its_end_even_if_the_launch_was_slow(tmp_path, monkeypatch):
    fixture = bench["Live"](bench["LIVE"][0], tmp_path)
    scope = bench["Live"].execute.__globals__

    def launch(*args, **kwargs):
        time.sleep(0.2)
        return "Started background task with ID: abcd1234"

    monkeypatch.setitem(scope, "execute_tool", launch)
    monkeypatch.setitem(scope, "background_run", lambda _: BackgroundRun("finished", 0.2, 0))
    fixture.execute("shell_execute", "{}", context=None)
    time.sleep(0.1)
    [gap] = fixture.ended_jobs()
    fixture.close()
    assert gap >= 0.09
