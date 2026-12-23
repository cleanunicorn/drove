"""Replay saved calls through the current progress detector without executing tools."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from drove.compaction import is_masked_tool_output, restore_tool_outputs
from drove.progress import TurnProgress


def replay(session: dict[str, Any], *, recovery: bool = False) -> dict[str, Any]:
    archives = session.get("compactions", [])
    messages = [m for c in archives if c["kind"] == "summary" for m in c["messages"]]
    messages.extend(session["messages"])
    messages = restore_tool_outputs(messages, archives)
    tracker = TurnProgress(recovery=recovery)
    calls = duplicates = unknown = 0
    first = None
    checkpoints: Counter[str] = Counter()
    reviews: Counter[str] = Counter()
    pauses = 0
    first_recovery = None
    paused = False
    for index, message in enumerate(messages):
        if (
            message["role"] == "user"
            and not message.get("restated")
            and not message.get("automated_check")
        ):
            tracker = TurnProgress(recovery=recovery)
            paused = False
        batch = message.get("tool_calls", [])
        if not batch:
            continue
        tracker.begin_batch()
        metrics = {"verification": message.get("progress", {}).get("verification")}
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
                observed = tracker.observe(call["function"], "", "unknown", metrics)
                continue
            before = tracker.duplicates
            observed = tracker.observe(call["function"], content, status, metrics)
            duplicates += tracker.duplicates - before
            if tracker.checkpoint_sent and first is None:
                first = calls
        # A real pause would end this turn. Count remaining calls in the legacy
        # totals, without charging the detector for attempts it wouldn't see.
        if recovery and not paused:
            paused = tracker.finish_batch(observed, metrics)
            if kind := metrics.get("recovery_checkpoint"):
                checkpoints[kind] += 1
                first_recovery = first_recovery or calls
            if review := metrics.get("recovery_review"):
                reviews[review] += 1
            pauses += int(paused)
    report: dict[str, Any] = dict(
        session=session["id"],
        calls=calls,
        missing=unknown,
        duplicates=duplicates,
        first_checkpoint=first,
    )
    if recovery:
        report["recovery"] = dict(
            checkpoints=dict(checkpoints),
            first_checkpoint=first_recovery,
            pauses=pauses,
            reviews=dict(reviews),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery", action="store_true", help="Trial cross-tool checkpoints")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    reports = [replay(json.loads(file.read_text()), recovery=args.recovery) for file in args.files]
    print(json.dumps(reports, indent=2))
