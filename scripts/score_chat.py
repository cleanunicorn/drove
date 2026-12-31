# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["swebench==4.1.0"]
# ///
"""Score Drove JSONL predictions with the official SWE-bench Docker harness."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def summarize(rows, report):
    resolved = set(report["resolved_ids"])
    empty = set(report["empty_patch_ids"])
    errors = set(report["error_ids"])
    unresolved = set(report["unresolved_ids"])
    scores = []
    for row in rows:
        instance = row["instance_id"]
        if row.get("timed_out"):
            outcome = "timeout"
        elif row.get("error") or instance in errors:
            outcome = "error"
        elif instance in empty:
            outcome = "empty"
        elif instance in resolved:
            outcome = "resolved"
        elif instance in unresolved:
            outcome = "unresolved"
        else:
            outcome = "incomplete"
        scores.append(
            {
                "instance_id": instance,
                "model": row["model_name_or_path"],
                "outcome": outcome,
                "usage": row.get("usage", {}),
                "tool_calls": row.get("tool_calls"),
                "metrics": row.get("metrics", {}),
                "compactions": row.get("compactions", []),
                **{k: row[k] for k in ("cache", "initial_cached_tokens") if k in row},
            }
        )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path, help="New directory for scores and evaluator logs")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()]
    ids = {row["instance_id"] for row in rows}
    if not rows or len(ids) != len(rows) or len({r["model_name_or_path"] for r in rows}) != 1:
        parser.error("Provide one prediction per task for a single model")
    args.output.mkdir(parents=True, exist_ok=False)
    # A stable label avoids model names containing slashes or other path syntax.
    predictions = args.output / "predictions.jsonl"
    predictions.write_text(
        "".join(
            json.dumps(
                {
                    "instance_id": row["instance_id"],
                    "model_name_or_path": "drove",
                    "model_patch": row["model_patch"],
                }
            )
            + "\n"
            for row in rows
        )
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name",
            str(args.instances.resolve()),
            "--predictions_path",
            str(predictions.resolve()),
            "--max_workers",
            "1",
            "--run_id",
            "chat",
        ],
        cwd=args.output,
        check=True,
        stdout=sys.stderr,
    )
    report = json.loads((args.output / "drove.chat.json").read_text())
    scores = summarize(rows, report)
    (args.output / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    for score in scores:
        print(json.dumps(score))
    if any(s["outcome"] != "resolved" for s in scores):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
