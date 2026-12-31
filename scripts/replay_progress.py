"""Replay saved calls through the current progress detector without executing tools."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from drove.compaction import is_masked_tool_output, restore_tool_outputs
from drove.progress import TurnProgress
from drove.tools import ToolLoopBlocked


def replay(session: dict[str, Any]) -> dict[str, Any]:
    archives = session.get("compactions", [])
    messages = [m for c in archives if c["kind"] == "summary" for m in c["messages"]]
    messages.extend(session["messages"])
    messages = restore_tool_outputs(messages, archives)
    tracker = None
    calls = duplicates = unknown = 0
    first = None
    for index, message in enumerate(messages):
        if message["role"] == "user" and not message.get("restated"):
            tracker = None
        batch = message.get("tool_calls", [])
        if not batch:
            continue
        if tracker is None:
            tracker = TurnProgress(
                message.get("model") or session.get("model") or "",
                Path(session.get("cwd") or "."),
            )
        tracker.begin_batch()
        # A call ID is local to this response. Never borrow another batch's output.
        results: dict[str, list[str | None]] = defaultdict(list)
        for pos in range(index + 1, len(messages)):
            tool = messages[pos]
            if tool["role"] != "tool":
                break
            results[tool["tool_call_id"]].append(tool.get("content"))
        counts = Counter(c.get("id") for c in batch)
        runs = message.get("tool_runs", [])
        for i, call in enumerate(batch):
            calls += 1
            key = call.get("id")
            run = runs[i] if isinstance(runs, list) and i < len(runs) else None
            status = run.get("state") if isinstance(run, dict) else None
            matches = results[key] if key and counts[key] == 1 else []
            content = matches[0] if len(matches) == 1 else None
            if not isinstance(status, str) or content is None or is_masked_tool_output(content):
                # Skipped TUI calls have no clock. They still occupy a slot in
                # the detector's window, even when their outcome is unknown.
                unknown += 1
                tracker.observe(call["function"], "", "unknown", {})
                continue
            # Saved sessions keep only the text of a blocked call. Refused background
            # launches also report a loop, but the guard does not count them as blocked.
            if status == "failed" and re.match(
                r"Error: Loop detected — \S+ (?:was called|already) ", content
            ):
                content = ToolLoopBlocked(content)
            before = tracker.duplicates
            tracker.observe(call["function"], content, status, {})
            duplicates += tracker.duplicates - before
            if tracker.recoveries and first is None:
                first = calls
    return dict(
        session=session["id"],
        calls=calls,
        missing=unknown,
        duplicates=duplicates,
        first_checkpoint=first,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([replay(json.loads(file.read_text())) for file in args.files], indent=2))
