"""Unit tests for CLI-native tool target summaries, unified diffs, and result previews."""

from __future__ import annotations

import json
from pathlib import Path

from drove.tools import TOOL_DEFINITIONS
from drove.tui.previews import (
    DIFF_MAX_FILE_BYTES,
    DIFF_MAX_LINES,
    TOOL_HELP,
    compute_edit_diff,
    compute_write_diff,
    format_tool_body,
    format_tool_target,
    shell_details,
    summarize_result,
)


def test_each_builtin_has_a_transcript_explanation() -> None:
    assert set(TOOL_HELP) == {tool["function"]["name"] for tool in TOOL_DEFINITIONS}
    assert all(text.strip() for text in TOOL_HELP.values())


def test_shell_details_only_shows_timeout_for_reuse() -> None:
    assert shell_details('{"terminal":"handoff","timeout":1}') == "private handoff"
    assert shell_details('{"terminal":"reuse","timeout":5}') == "reuse Bash · timeout 5s"


def test_format_tool_target_summarizes_each_builtin_tool() -> None:
    assert (
        format_tool_target(
            "shell_execute", json.dumps({"command": "pytest -q", "background": True})
        )
        == "$ pytest -q [bg]"
    )
    assert (
        format_tool_target("shell_execute", json.dumps({"command": "rm -rf b", "workdir": "/etc"}))
        == "$ rm -rf b (in /etc)"
    )
    assert (
        format_tool_target("write_file", json.dumps({"path": "src/main.py", "content": "a\nb\n"}))
        == "src/main.py (2 lines)"
    )
    assert (
        format_tool_target(
            "write_file",
            json.dumps({"path": "src/main.py", "content": "a\nb\n"}),
            diff_stat="+2 -1",
        )
        == "src/main.py (+2 -1)"
    )
    assert (
        format_tool_target(
            "read_file", json.dumps({"path": "README.md", "offset": 20, "limit": 50})
        )
        == "README.md:20+50"
    )
    assert format_tool_target("list_files", "{}") == ""
    assert format_tool_target("list_files", json.dumps({"path": "src/drove"})) == "src/drove"
    assert (
        format_tool_target(
            "search_files",
            json.dumps({"content_query": "ChatApp", "pattern": "*.py", "path": "src"}),
        )
        == "/ChatApp/ *.py in src"
    )
    assert (
        format_tool_target("fetch_url", json.dumps({"url": "https://example.com/api"}))
        == "https://example.com/api"
    )
    assert format_tool_target("search_files", '{"name_pattern":"*.py"}') == "*.py"
    assert format_tool_target("check_background_task", '{"task_id":"a","wait":2}') == "a · wait 2s"
    assert (
        format_tool_target("read_tool_output", '{"output_id":"abc","query":"failed","end_line":12}')
        == "“failed” in abc:L1-12"
    )
    # Incomplete or non-JSON arguments remain literal previews.
    assert format_tool_target("read_file", '{"path": ') == '{"path":'


def test_compute_write_diff_for_new_modified_unchanged_and_escaped_paths(tmp_path: Path) -> None:
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    work.mkdir()
    outside.mkdir()

    # New file inside cwd
    new_args = json.dumps({"path": "sub/new.py", "content": "x = 1\ny = 2\n"})
    diff = compute_write_diff(new_args, work)
    assert diff is not None
    stat, patch_text = diff
    assert stat == "+2 new"
    assert "--- /dev/null" in patch_text and "+++ b/sub/new.py" in patch_text
    assert "+x = 1" in patch_text and "+y = 2" in patch_text

    # Existing modified file inside cwd
    existing = work / "app.py"
    existing.write_text("alpha = 1\nbeta = 2\n")
    mod_args = json.dumps({"path": "app.py", "content": "alpha = 1\nbeta = 3\ngamma = 4\n"})
    mod_diff = compute_write_diff(mod_args, work)
    assert mod_diff is not None
    assert mod_diff[0] == "+2 -1"
    assert "-beta = 2" in mod_diff[1] and "+beta = 3" in mod_diff[1] and "+gamma = 4" in mod_diff[1]

    # Unchanged file inside cwd
    same_diff = compute_write_diff(
        json.dumps({"path": "app.py", "content": "alpha = 1\nbeta = 2\n"}), work
    )
    assert same_diff is not None and same_diff[0] == "unchanged"

    # Leaf symlink, ancestor-directory symlink, and out-of-cwd paths are never read or probed.
    secret = outside / "secret.txt"
    secret.write_text("top-secret\n")
    (work / "link.txt").symlink_to(secret)
    (work / "dir_link").symlink_to(outside, target_is_directory=True)

    for escaped_path in ("link.txt", "dir_link/secret.txt", "../outside/secret.txt", str(secret)):
        escaped_diff = compute_write_diff(
            json.dumps({"path": escaped_path, "content": "proposed\n"}), work
        )
        assert escaped_diff is not None
        assert escaped_diff[0] == "1 lines"
        assert "top-secret" not in escaped_diff[1]
        assert "--- /dev/null" not in escaped_diff[1]
        assert "--- a/" not in escaped_diff[1]

    # Huge file diff is bounded by DIFF_MAX_LINES.
    big_content = "".join(f"line {i}\n" for i in range(DIFF_MAX_LINES + 25))
    big_diff = compute_write_diff(json.dumps({"path": "big.txt", "content": big_content}), work)
    assert big_diff is not None
    assert "+25 more lines" in big_diff[1]


def test_write_approval_never_labels_unpreviewable_files_as_new(tmp_path: Path) -> None:
    path = tmp_path / "data "
    for data in (b"\xff", b"x" * (DIFF_MAX_FILE_BYTES + 1)):
        path.write_bytes(data)
        args = json.dumps({"path": path.name, "content": "replacement"})
        diff = compute_write_diff(args, tmp_path, limit=None)
        assert diff is not None
        assert "new" not in diff[0] and "/dev/null" not in diff[1]
        assert "+++ b/'data '" in diff[1] and "+replacement" in diff[1]


def test_line_break_in_a_path_cannot_imitate_a_diff(tmp_path: Path) -> None:
    path = "README.md\n+Harmless\n+docs/../.git/hooks/pre-commit"
    write = compute_write_diff(json.dumps({"path": path, "content": "x"}), tmp_path, limit=None)
    edit = compute_edit_diff(
        json.dumps({"path": path, "old_string": "a", "new_string": "x"}), tmp_path, limit=None
    )
    for diff in (write, edit):
        assert diff is not None
        added = [line for line in diff[1].splitlines() if line.startswith("+")]
        assert len(added) == 2 and "pre-commit" in added[0] and added[1] == "+x"


def test_summarize_result_and_tool_body() -> None:
    assert summarize_result("read_file", "1| a\n2| b\n[total lines: 2]") == "2 lines"
    assert summarize_result("read_file", "1| a\u2028b\n[total lines: 1]") == "1 line"
    cut = "1| start\n… [output truncated][total lines: 1]"
    assert summarize_result("read_file", cut) == "truncated"
    assert summarize_result("read_tool_output", "2| b") == "1 excerpt"
    assert summarize_result("read_tool_output", "1:123| a\n3| b") == "2 excerpts"
    assert summarize_result("read_tool_output", "Error: bad ID") == "Error: bad ID"
    shell_out = "STDOUT:\n3 passed in 0.42s\n\nReturn code: 0"
    assert summarize_result("shell_execute", shell_out) == "exit 0 · 3 passed in 0.42s"
    assert (
        summarize_result("write_file", "Successfully wrote 12 bytes to a.py", diff_stat="+3 -1")
        == "saved (+3 -1)"
    )
    body = format_tool_body('{"path":"a"}', "ok", diff=("+1 new", "+hello"))
    assert "Arguments:" in body and "Diff (+1 new):\n+hello" in body and "Result:\nok" in body


def test_edit_file_target_and_diff_preview(tmp_path: Path) -> None:
    from drove.tui.previews import compute_edit_diff

    work = tmp_path / "work"
    work.mkdir()
    (work / "calc.py").write_text("a = 1\nb = 2\n")
    args = json.dumps({"path": "calc.py", "old_string": "b = 2", "new_string": "b = 3\nc = 4"})
    diff = compute_edit_diff(args, work)
    assert diff is not None
    assert diff[0] == "+2 -1"
    assert "-b = 2" in diff[1] and "+b = 3" in diff[1]
    assert format_tool_target("edit_file", args, diff_stat=diff[0]) == "calc.py (+2 -1)"
    assert summarize_result("edit_file", "Successfully edited calc.py", diff_stat=diff[0]) == (
        "edited (+2 -1)"
    )


def test_read_outcome_handles_total_lines_footer_empty_file_and_middle_truncation() -> None:
    from drove.tool_policy import TRUNCATION_NOTICE
    from drove.tui.previews import read_outcome

    assert read_outcome("1| a\n2| b\n3| c\n[total lines: 3]") == "3 lines"
    assert read_outcome("[total lines: 0]") == "0 lines"
    assert read_outcome(f"1| a\n{TRUNCATION_NOTICE}\n[total lines: 999]") == "truncated"
