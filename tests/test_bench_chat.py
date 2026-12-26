"""Offline checks for the local coding benchmark."""

import json
import runpy
from functools import partial
from pathlib import Path

import httpx
import pytest

bench = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "bench_chat.py"))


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
