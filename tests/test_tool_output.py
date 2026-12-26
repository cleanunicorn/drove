"""Model views of tool results and selection from the conversation's own captures."""

import json
import re

import pytest

from drove.agent_loop import AgentRun, _ExploreLoop, _SilentOutput
from drove.compaction import (
    drop_tool_outputs,
    mask_old_observations,
    outgoing_messages,
    pending_tokens,
    summary_request,
)
from drove.tool_output import INLINE_CHARS, output_id, preview_output, read_tool_output
from drove.tool_policy import TOOL_OUTPUT_LIMIT, cap_output
from drove.tools import ToolContext, ToolFailure


def _result(text):
    return {"role": "tool", "tool_call_id": "call_0", "content": text}


def _read(text, **selectors):
    args = {"output_id": output_id(text), **selectors}
    return read_tool_output(json.dumps(args), [_result(text)], [])


def test_tools_inline_through_limit_and_preview_keeps_diagnostics():
    inline = "x" * INLINE_CHARS
    content = f"STDOUT:\n{inline}\nhidden\n{inline}\nReturn code: 1"
    history = [_result(inline), _result(content)]
    short, preview = outgoing_messages(history)
    assert short["content"] == inline
    shown = preview["content"]
    assert "STDOUT:" in shown and shown.endswith("Return code: 1")
    assert f"output_id={output_id(content)}" in shown and "read_tool_output" in shown
    assert "5 lines" in shown and f"{len(content)} characters" in shown
    assert len(shown) < INLINE_CHARS and "hidden" not in shown
    assert history[1]["content"] == content
    assert pending_tokens(history) == (len(inline) + len(shown)) // 4
    summary = summary_request(history, slice(0, 2))[-1]["content"]
    assert shown in summary and "hidden" not in summary


def test_literal_query_and_ranges_count_captured_lines():
    text = "first\n[.*] A\n\n[.*] B\n[.*] b\n" + "x" * INLINE_CHARS
    assert _read(text, query="[.*] B") == "4| [.*] B"
    assert _read(text, query="[.*]", start_line=3, end_line=4) == "4| [.*] B"
    assert _read(text, start_line=2, end_line=4) == "2| [.*] A\n3| \n4| [.*] B"
    assert _read(text, start_line=4, start_column=6, end_line=5) == "4:6| B\n5| [.*] b"
    assert "No matching" in _read(text, query="missing")


def test_pending_estimate_keeps_recovery_notes_outside_the_preview_limit():
    # The original read was compacted away, so the repeat must carry the evidence.
    content = "x" * INLINE_CHARS
    progress = {"repeat_read": True, "read_key": "file", "notice": "\n[Recovery checkpoint]"}
    history = [{**_result(content), "progress": progress}]
    assert pending_tokens(history) == len(content + progress["notice"]) // 4


def test_source_numbers_and_output_coordinates_only_appear_once_when_they_match():
    text = "1| first\n2| second\n3| " + "x" * INLINE_CHARS + "\n[total lines: 3]"
    assert _read(text, query="second") == "2| second"
    assert _read(text, end_line=2) == "1| first\n2| second"
    later = "91| first\n92| second\n93| " + "x" * INLINE_CHARS + "\n[total lines: 93]"
    assert _read(later, query="second") == "2| 92| second"


def test_long_lines_have_searchable_interiors_and_lossless_pagination():
    text = "😀" * 1000 + "a" * 4400 + "target" + "ø" * 4000 + "target" + "!" * 1500
    matches = _read(text, query="target")
    assert len(matches) < 1000 and matches.count("target") == 2
    remaining = text
    column = 1
    while remaining:
        page = _read(text, start_column=column)
        assert len(page) <= INLINE_CHARS and preview_output(page) == page
        line, _, hint = page.partition("\n")
        chunk = line.split("| ", 1)[1]
        assert chunk and remaining.startswith(chunk)
        remaining = remaining[len(chunk) :]
        column += len(chunk)
        if remaining:
            assert f"start_line=1, start_column={column}" in hint
        else:
            assert not hint


def test_filtered_pagination_resumes_at_first_unreturned_match():
    text = "".join(f"{i} {'hit' if i % 2 else 'miss'}\n" for i in range(1, 1801))
    start = 1
    matches = []
    while True:
        page = _read(text, query="hit", start_line=start)
        assert len(page) <= INLINE_CHARS and "miss" not in page
        matches.extend(int(line) for line in re.findall(r"^(\d+)\| ", page, re.MULTILINE))
        if not (more := re.search(r"start_line=(\d+), start_column=1", page)):
            break
        assert int(more[1]) > start
        start = int(more[1])
    assert matches == list(range(1, 1801, 2))


def test_reused_call_ids_and_compaction_preserve_the_exact_capture():
    contents = ["first\n" + "x" * INLINE_CHARS, "second\n" + "y" * INLINE_CHARS]
    history = [_result(c) for c in contents]
    masked, saved = mask_old_observations(history, keep_results=1)
    stub = masked.history[0]["content"]
    assert output_id(contents[0]) in stub
    assert saved == (len(preview_output(contents[0])) - len(stub)) // 4
    archives = [
        {"kind": "tools", "messages": masked.archived},
        {"kind": "summary", "messages": masked.history},
    ]
    for text in contents:
        args = json.dumps({"output_id": output_id(text), "end_line": 1})
        expected = "1| " + text.split("\n", 1)[0]
        assert read_tool_output(args, masked.history, archives[:1]) == expected
        assert read_tool_output(args, [], archives) == expected
        # A second chat cannot look up other sessions, user input, or assistant messages.
        other = [{"role": role, "content": text} for role in ("system", "user", "assistant")]
        assert isinstance(read_tool_output(args, other, []), ToolFailure)


def test_undo_makes_unreferenced_tool_archives_unavailable():
    kept = "kept\n" + "k" * INLINE_CHARS
    removed = "removed\n" + "r" * INLINE_CHARS
    # /undo can drop a turn's placeholder while retaining the same archive for
    # an earlier turn. Both calls used the same model-generated call ID.
    masked = drop_tool_outputs([_result(kept), _result(removed)], keep_results=0)
    archives = [{"kind": "tools", "messages": masked.archived}]
    before = json.dumps({"output_id": output_id(kept), "end_line": 1})
    after = json.dumps({"output_id": output_id(removed), "end_line": 1})
    assert read_tool_output(after, masked.history, archives) == "1| removed"
    rewound = masked.history[:1]
    assert read_tool_output(before, rewound, archives) == "1| kept"
    assert isinstance(read_tool_output(after, rewound, archives), ToolFailure)
    archives.append({"kind": "summary", "messages": rewound})
    assert read_tool_output(before, [], archives) == "1| kept"
    assert isinstance(read_tool_output(after, [], archives), ToolFailure)


def test_legacy_archives_cannot_return_data_beyond_the_capture_limit():
    raw = "x" * TOOL_OUTPUT_LIMIT + "missing" + "y" * TOOL_OUTPUT_LIMIT
    captured = cap_output(raw)
    assert "capture truncated" in preview_output(captured)
    records = [{"kind": "summary", "messages": [_result(raw)]}]
    args = {"output_id": output_id(raw), "query": "missing"}
    assert isinstance(read_tool_output(json.dumps(args), [], records), ToolFailure)
    args["output_id"] = output_id(captured)
    assert "No matching" in read_tool_output(json.dumps(args), [], records)


@pytest.mark.parametrize(
    "selectors",
    [
        {"output_id": "../path"},
        {"output_id": "a" * 16},
        {"path": "file"},
        {"query": ["a"]},
        {"query": None},
        {"query": "a\nb"},
        {"query": ""},
        {"query": "x" * 513},
        {"start_line": True},
        {"start_line": 0},
        {"start_line": 3},
        {"end_line": 1.5},
        {"start_line": 2, "end_line": 1},
        {"start_column": 0},
        {"start_column": 3},
    ],
)
def test_invalid_selectors_fail_without_including_output(selectors):
    text = "x\n" + "sensitive" * 1000
    response = _read(text, **selectors)
    assert isinstance(response, ToolFailure) and "sensitive" not in response


async def test_explorer_selects_only_from_its_own_captures(tmp_path):
    content = "x" * INLINE_CHARS + "\nuseful\n" + "y" * INLINE_CHARS
    run = AgentRun("http://localhost", "m", "inspect", tmp_path, cwd=tmp_path)
    child = _ExploreLoop(run, _SilentOutput())
    child.context = ToolContext(cwd=tmp_path)
    call = {
        "id": "select",
        "name": "read_tool_output",
        "arguments": json.dumps({"output_id": output_id(content), "query": "useful"}),
    }
    assert (await child._run_tool(call))[1] == "failed"
    child.history.append(_result(content))
    assert await child._run_tool(call) == ("2| useful", "done")
