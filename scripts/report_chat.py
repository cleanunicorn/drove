"""Summarize graded bench_chat JSONL or score_chat scores.json, including failed attempts."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def outcome(row):
    if "outcome" in row:
        return row["outcome"]
    if "passed" not in row:
        raise ValueError("Grade predictions with score_chat.py before reporting results")
    if row.get("timed_out"):
        return "timeout"
    if row.get("error"):
        return "error"
    return "resolved" if row["passed"] else "unresolved"


def report(rows, *, by_cache=True):
    if not rows:
        raise ValueError("No graded tasks")
    outcomes = Counter(outcome(row) for row in rows)
    solved = outcomes["resolved"]
    metrics = [row.get("metrics", {}) for row in rows]
    configs = {
        (
            row.get("model", row.get("model_name_or_path")),
            m.get("short_reads"),
            m.get("python_ranges"),
            m.get("focused_reads", False),
            m.get("short_prompt", False),
            m.get("timeout_seconds"),
            m.get("context_length"),
        )
        for row, m in zip(rows, metrics, strict=True)
    }
    if len(configs) != 1:
        raise ValueError("Report each model, retrieval configuration and budget separately")
    times = [m.get("elapsed_ms") for m in metrics]
    seconds = sorted(t / 1000 for t in times) if None not in times else []
    correct = [
        (outcome(row), m["first_correct_edit_ms"] / 1000)
        for row, m in zip(rows, metrics, strict=True)
        if m.get("first_correct_edit_ms") is not None
    ]

    def total(records, key):
        values = [record.get(key) for record in records]
        return sum(values) if None not in values else None

    model, short, ranges, focused, short_prompt, timeout, context_length = configs.pop()
    result = {
        "model": model,
        "short_reads": short,
        "python_ranges": ranges,
        "focused_reads": focused,
        "short_prompt": short_prompt,
        "timeout_seconds": timeout,
        "context_length": context_length,
        "attempts": len(rows),
        "outcomes": dict(outcomes),
        "solved": solved,
        "solve_rate": solved / len(rows),
        "seconds_per_solve": sum(seconds) / solved if seconds and solved else None,
        "median_seconds": statistics.median(seconds) if seconds else None,
        "p95_seconds": seconds[math.ceil(0.95 * len(seconds)) - 1] if seconds else None,
        "median_first_correct_edit_seconds": (
            statistics.median(t for _, t in correct) if correct else None
        ),
        "unsolved_after_correct_edit": (
            sum(result != "resolved" for result, _ in correct) if correct else None
        ),
        "tool_calls": total(rows, "tool_calls"),
        "verification": dict(Counter(m["verification"] for m in metrics if "verification" in m)),
        **{
            key: total(metrics, key)
            for key in (
                "model_calls",
                "tool_failures",
                "blocked_calls",
                "file_reads",
                "range_reads",
                "focused_previews",
            )
        },
        "timings": {
            key: total([m.get("timings", {}) for m in metrics], key)
            for key in ("prompt_n", "cache_n", "predicted_n", "prompt_ms", "predicted_ms")
        },
    }
    if by_cache and any("cache" in row for row in rows):
        result["by_cache"] = {
            state: report(group, by_cache=False)
            for state in ("cold", "warm", "unknown")
            if (group := [r for r in rows if r.get("cache", "unknown") == state])
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    rows = []
    try:
        for path in args.results:
            text = path.read_text().strip()
            if text.startswith("["):
                rows.extend(json.loads(text))
            else:
                rows.extend(json.loads(line) for line in text.splitlines() if line.strip())
        print(json.dumps(report(rows), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
