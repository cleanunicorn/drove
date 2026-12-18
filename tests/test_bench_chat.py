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
