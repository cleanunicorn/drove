"""Replay saved calls through the current progress detector without executing tools."""

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from drove.compaction import is_masked_tool_output
from drove.progress import TurnProgress


def replay(session: dict[str, Any]) -> dict[str, Any]:
    archives = session.get("compactions", [])
    messages = [m for c in archives if c["kind"] == "summary" for m in c["messages"]]
    messages.extend(session["messages"])
    # Archives contain only the masked occurrences, in conversation order.
    originals: dict[str, deque[str]] = defaultdict(deque)
    for archive in archives:
        if archive["kind"] == "tools":
            for tool in archive["messages"]:
                originals[tool["tool_call_id"]].append(tool["content"])
    masked = Counter(
        m["tool_call_id"]
        for m in messages
        if m["role"] == "tool" and is_masked_tool_output(m.get("content"))
    )
    ambiguous = {key for key, count in masked.items() if len(originals[key]) != count}
    tracker = TurnProgress()
    calls = duplicates = unknown = 0
    first = None
    for index, message in enumerate(messages):
        if message["role"] == "user" and not message.get("restated"):
            tracker = TurnProgress()
        batch = message.get("tool_calls", [])
        if not batch:
            continue
        tracker.begin_batch()
        # A call ID is local to this response. Never borrow another batch's output.
        results: dict[str, list[str]] = defaultdict(list)
        for pos in range(index + 1, len(messages)):
            tool = messages[pos]
            if tool["role"] != "tool":
                break
            key = tool["tool_call_id"]
            content = tool["content"]
            if is_masked_tool_output(content):
                if key in ambiguous:
                    continue
                content = originals[key].popleft()
            results[key].append(content)
        counts = Counter(c.get("id") for c in batch)
        runs = message.get("tool_runs", [])
        for i, call in enumerate(batch):
            calls += 1
            key = call.get("id")
            if i >= len(runs) or not key or counts[key] != 1 or len(results[key]) != 1:
                unknown += 1
                continue
            before = tracker.duplicates
            tracker.observe(call["function"], results[key][0], runs[i]["state"], {})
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
