"""Run isolated coding fixtures or generate SWE-bench predictions from local snapshots."""

import argparse
import ast
import asyncio
import difflib
import json
import os
import re
import shutil
import tempfile
import time
from contextlib import aclosing
from pathlib import Path
from typing import Any

from drove.agent_loop import AgentLoop, AgentRun
from drove.progress import focused_reads
from drove.project_context import CODING_GUIDELINES
from drove.tool_policy import Grant
from drove.tools import TOOL_DEFINITIONS, ToolFailure, ToolLoopBlocked, execute_tool
from drove.tui.stream import stream_chat_events

if __package__:
    from .bench_validation import CHECK, VALIDATION_CASES, check_edits, passes_checks
else:
    from bench_validation import CHECK, VALIDATION_CASES, check_edits, passes_checks


CASES = [
    {
        "instance_id": "inclusive-limit",
        "problem_statement": "Make limits.py inclusive. Change only the comparison operator.",
        "files": {"limits.py": "def allowed(value, limit):\n    return value < limit\n"},
        "expected": {"limits.py": "def allowed(value, limit):\n    return value <= limit\n"},
    },
    {
        "instance_id": "rename-helper",
        "problem_statement": "Rename slug to slugify throughout this package. Preserve behavior.",
        "files": {
            "util.py": "def slug(s):\n    return s.lower()\n",
            "app.py": "from util import slug\nkey = slug('Hi')\n",
        },
        "expected": {
            "util.py": "def slugify(s):\n    return s.lower()\n",
            "app.py": "from util import slugify\nkey = slugify('Hi')\n",
        },
    },
]


# The target is followed by enough unrelated code to trigger a default read preview.
_LONG_FILE = (
    "def accepts_batch(size, limit):\n"
    '    """Check whether a nonempty batch fits in one request.\n\n'
    "    The caller counts records after removing duplicates. A batch that\n"
    "    contains only duplicates is empty and must never reach the queue.\n"
    "    Negative sizes indicate an upstream accounting error and must also\n"
    "    be rejected. The caller handles both conditions in the same way.\n\n"
    "    Each worker advertises its own limit when it registers with the\n"
    "    scheduler. Use the supplied value even when another worker has more\n"
    "    capacity. A zero limit indicates a worker in maintenance mode.\n"
    '    """\n'
    "    return 0 < size < limit\n\n"
    + "".join(f"def worker_{i}_capacity():\n    return {100 + i}\n\n" for i in range(100))
)
HARNESS_CASES = [
    {
        "instance_id": "locate-batch",
        "problem_statement": (
            "Find the function that checks batch sizes. Give its filename and function name "
            "and propose how to allow a batch exactly at the limit. Do not edit."
        ),
        "files": {"limits.py": _LONG_FILE, "app.py": "import limits\n"},
        "plan_targets": ("limits.py", "accepts_batch"),
    },
    {
        "instance_id": "long-batch",
        "problem_statement": (
            "Make accepts_batch accept sizes equal to the limit. Keep the lower bound. "
            "Change only the upper comparison operator."
        ),
        "files": {"limits.py": _LONG_FILE},
        "expected": {"limits.py": _LONG_FILE.replace("size < limit", "size <= limit")},
    },
]


class Output:
    def __init__(self, root: Path, expected: dict[str, str] | None, case=None) -> None:
        self.calls = self.failures = self.blocked = self.reads = self.ranges = 0
        self.root = root
        self.expected = expected
        self.case = case
        self.checks = []
        self.reproduced = False
        self.first_correct_edit: float | None = None

    def correct(self) -> bool:
        if self.case:
            return passes_checks(self.root, self.case)
        return self.expected is not None and matches(self.root, self.expected)

    def execute(self, name: str, arguments: str, **kwargs) -> str:
        if name != "shell_execute":
            return execute_tool(name, arguments, **kwargs)
        # No shell or submitted source runs. Even an unexpected grant cannot
        # run a different command through the recovery fixture.
        args = json.loads(arguments)
        if (
            not isinstance(args, dict)
            or args.get("command") != CHECK
            or args.get("background")
            or args.get("terminal")
            or not self.case
            or not self.case.get("recovery")
        ):
            return ToolFailure("Unsupported fixture command")
        passed = check_edits(self.root, self.case, visible_only=True)
        if not self.checks:
            self.reproduced = passed is False  # A check that could not run shows nothing.
        self.checks.append(passed is True)
        if passed:
            return "1 passed\nReturn code: 0"
        if passed is None:
            return ToolFailure(
                "ERROR test_backoff.py - test_cap did not run. This fixture can only evaluate a "
                "changed return expression in backoff.py that uses its parameters, integers, "
                "+ - * ** <<, comparisons, and, or, if/else and two-argument min or max calls. "
                "Leave the rest of the code and the other files unchanged.\nReturn code: 2"
            )
        return ToolFailure(
            "FAILED test_backoff.py::test_cap - expected capped_delay(9, 5) == 5\nReturn code: 1"
        )

    async def event(self, kind: str, **data: Any) -> None:
        if kind == "tool_start":
            self.calls += 1
            if self.calls > 40:
                raise RuntimeError("Tool budget exceeded")
            if data["name"] == "read_file":
                self.reads += 1
                try:
                    args = json.loads(data["arguments"])
                except ValueError:
                    return
                if isinstance(args, dict) and "start_line" in args and "end_line" in args:
                    self.ranges += 1
        elif kind == "tool_end":
            if data["status"] != "done":
                self.failures += 1
                if isinstance(data.get("output"), ToolLoopBlocked):
                    self.blocked += 1
            elif (
                (self.expected or self.case)
                and self.first_correct_edit is None
                and data["name"] in {"edit_file", "write_file"}
            ):
                edited = time.monotonic()
                if self.correct():
                    self.first_correct_edit = edited

    def progress(self, message: str) -> None:
        pass

    def note(self, message: str) -> None:
        pass


def matches(root: Path, expected: dict[str, str]) -> bool:
    files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if files != set(expected):
        return False
    try:
        return all(
            ast.dump(ast.parse((root / name).read_text())) == ast.dump(ast.parse(source))
            for name, source in expected.items()
        )
    except SyntaxError, ValueError:
        return False


def patch(before: Path, after: Path) -> str:
    changes = []
    rel_paths = {
        p.relative_to(before)
        for p in before.rglob("*")
        if p.is_file() and ".git" not in p.relative_to(before).parts
    } | {
        p.relative_to(after)
        for p in after.rglob("*")
        if p.is_file() and ".git" not in p.relative_to(after).parts
    }
    for name in sorted(rel_paths):
        original = before / name
        updated = after / name
        old_exists = original.is_file()
        new_exists = updated.is_file()
        old = original.read_bytes() if old_exists else b""
        new = updated.read_bytes() if new_exists else b""
        if old == new:
            continue
        try:
            old_text = old.decode("utf-8")
            new_text = new.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for line in difflib.unified_diff(
            old_text.splitlines(True),
            new_text.splitlines(True),
            f"a/{name}" if old_exists else "/dev/null",
            f"b/{name}" if new_exists else "/dev/null",
        ):
            changes.append(
                line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            )
    return "".join(changes)


async def benchmark_stream(**kwargs):
    """Reject silent EOF on text replies. The tool stream parser checks cut-off calls."""
    ended = False
    kwargs["report_completion"] = True
    async with aclosing(stream_chat_events(**kwargs)) as events:
        async for event in events:
            if event["kind"] in {"done", "tool_call", "stop_reason"}:
                ended = True
            yield event
    if not ended:
        raise RuntimeError("Incomplete response stream")


def plan_matches(case, reply: str) -> bool:
    if not all(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", reply) for t in case["plan_targets"]):
        return False
    if "diagnosis" not in case:
        return True
    # Match the labeled code itself. Simply mentioning both comparisons in
    # the explanation is insufficient, as is proposing the reverse change.
    for label, expression in zip(("before", "after"), case["diagnosis"], strict=True):
        code = re.search(
            rf"(?i:\b{label}\b)"
            rf"[\s*:~`-]*(?:python\s+)?(?:def [^\n]+:\s*)?(?:return\s+)?{expression}"
            r"[ \t]*(?=[`~*\n]|$|(?i:\bafter\b))",
            reply,
        )
        if not code:
            return False
        reply = reply[code.end() :]
    return True


def compact_guidelines() -> str:
    """Vary only tool guidance, leaving the other instructions unchanged."""
    replacements = {
        "- Locate before": (
            "- Locate with `search_files` or `list_files`, then use ranged `read_file` calls."
            " Prefer these over shell commands. Batch independent reads."
        ),
        "- Keep output": (
            "- Filter output at source. Use previews and `read_tool_output` for details."
            " Avoid rerunning or paging through entire results."
        ),
        "- Surgical edits": (
            "- Prefer unique, targeted `edit_file` changes. "
            "Reserve `write_file` for new or tiny files."
        ),
    }
    lines = CODING_GUIDELINES.splitlines()
    for key in replacements:
        if not any(line.startswith(key) for line in lines):
            raise ValueError(f"No coding guideline starts with {key!r}")
    return "\n".join(
        next((text for key, text in replacements.items() if line.startswith(key)), line)
        for line in lines
    )


async def evaluate(
    case,
    model,
    endpoint,
    snapshots=None,
    timeout=300,
    context_length=None,
    *,
    short_reads=False,
    short_prompt=False,
    **hooks,
):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve() / "repo"
        if snapshots is None:
            root.mkdir()
            for name, content in case["files"].items():
                (root / name).write_text(content)
        else:
            source = snapshots / case["instance_id"]
            if source.parent != snapshots or source.name in ("", "..") or source.is_symlink():
                raise ValueError("Invalid snapshot path")
            if any(
                p.is_symlink()
                for p in source.rglob("*")
                if ".git" not in p.relative_to(source).parts
            ):
                raise ValueError("Use source snapshots without symlinks")
            shutil.copytree(source, root, ignore=shutil.ignore_patterns(".git"))
        allowed = {
            "read_file",
            "read_tool_output",
            "list_files",
            "search_files",
            "write_file",
            "edit_file",
            "todo_write",
        }
        validation = case if snapshots is None and "checks" in case else None
        output = Output(root, case.get("expected") if snapshots is None else None, validation)
        grants = frozenset()
        if validation and validation.get("recovery"):
            allowed.add("shell_execute")
            grants = frozenset({Grant("shell_execute", directory=str(root), command=CHECK)})
            hooks["execute"] = output.execute
        tools = [t for t in TOOL_DEFINITIONS if t["function"]["name"] in allowed]
        targets = case.get("plan_targets") if snapshots is None else None
        context = compact_guidelines() if short_prompt else CODING_GUIDELINES
        if short_reads:
            context += "\nStart with up to 24 relevant lines per read_file call."
        task = case["problem_statement"]
        if snapshots is not None:
            task = (
                "Fix the following issue in the current repository. Inspect the relevant "
                "source and make a minimal change to the implementation using file tools. "
                "Do not modify tests. Shell commands are unavailable.\n\n" + task
            )
        run = AgentRun(
            endpoint,
            model,
            task,
            root.parent / "sessions",
            cwd=root,
            auto_compact=True,
            context=context,
            plan_mode=bool(targets),
            accept_edits=True,
            grants=grants,
            request_options={"tools": tools},
        )
        usage: dict[str, int] = {}
        stream = hooks.pop("stream", benchmark_stream)

        requests = 0
        initial_cache = None
        timing_totals = dict.fromkeys(
            ("prompt_n", "cache_n", "predicted_n", "prompt_ms", "predicted_ms"), 0
        )

        async def measured_stream(**kwargs):
            nonlocal requests, initial_cache
            requests += 1
            timings = {}
            # Summaries and child requests also consume model tokens.
            request_usage = {}
            try:
                async with aclosing(stream(**kwargs)) as events:
                    async for event in events:
                        if event["kind"] == "usage":
                            request_usage.update(event["usage"])
                        elif event["kind"] == "timings":
                            timings.update(event["timings"])
                        yield event
            finally:
                if requests == 1:
                    initial_cache = timings.get("cache_n")
                # Missing timings stay unknown, even when only one request lacked them.
                for key in list(timing_totals):
                    if key in timings:
                        timing_totals[key] += timings[key]
                    else:
                        del timing_totals[key]
                for key, value in request_usage.items():
                    usage[key] = usage.get(key, 0) + value

        hooks["stream"] = measured_stream
        agent = AgentLoop(run, output, **hooks)
        agent.context_length = context_length
        if agent.policy.remote_endpoint:
            raise ValueError("Benchmark requires a local endpoint")
        result = {"instance_id": case["instance_id"], "model_name_or_path": model}
        started = time.monotonic()
        try:
            try:
                async with asyncio.timeout(timeout):
                    await agent.prompt(run.task)
            finally:
                elapsed_ms = round((time.monotonic() - started) * 1000)
            # A matching intermediate edit is insufficient for either benchmark.
            if agent.paused or agent.stop_reason != "end_turn":
                reason = "paused" if agent.paused else agent.stop_reason
                raise RuntimeError(f"Incomplete run ({reason})")
            if not agent.reply.strip():
                raise RuntimeError("Empty final reply")
            if targets:
                # A diagnosis is graded on its answer. tool_failures still counts any errors.
                result["passed"] = (
                    ("diagnosis" in case or not output.failures)
                    and matches(root, case["files"])
                    and plan_matches(case, agent.reply)
                )
            elif snapshots is None:
                result["passed"] = output.correct()
                if case.get("recovery"):
                    result["passed"] &= (
                        output.reproduced
                        and output.checks[-1]
                        and agent.verification.outcome == "passed"
                        and not agent.verification.unresolved()
                    )
            else:
                result["model_patch"] = patch(source, root)
        except Exception as exc:
            result["error"] = repr(exc)
            result["timed_out"] = isinstance(exc, TimeoutError)
            if snapshots is None:
                result["passed"] = False
            else:
                result["model_patch"] = ""
        if isinstance(initial_cache, int):
            result["initial_cached_tokens"] = initial_cache
            result["cache"] = "warm" if initial_cache else "cold"
        # A summary moves whole messages into an archive. Tool masking
        # leaves the preview metadata in place, so skip those archives.
        histories = [agent.history] + [
            item["messages"] for item in agent.session.compactions if item["kind"] == "summary"
        ]
        return {
            **result,
            "usage": usage,
            "tool_calls": output.calls,
            "metrics": {
                "elapsed_ms": elapsed_ms,
                "first_correct_edit_ms": (
                    round((output.first_correct_edit - started) * 1000)
                    if output.first_correct_edit is not None
                    else None
                ),
                "model_calls": requests,
                "tool_failures": output.failures,
                "blocked_calls": output.blocked,
                "file_reads": output.reads,
                "range_reads": output.ranges,
                "timings": timing_totals if requests else {},
                "python_ranges": os.getenv("DROVE_PYTHON_RANGES") == "1",
                "focused_reads": focused_reads(model),
                "short_reads": short_reads,
                "short_prompt": short_prompt,
                "checks": output.checks,
                "verification": agent.verification.outcome,
                "focused_previews": sum(
                    bool(m.get("progress", {}).get("focus_line"))
                    for history in histories
                    for m in history
                ),
                "timeout_seconds": timeout,
                "context_length": context_length,
            },
            "compactions": [item["kind"] for item in agent.session.compactions],
        }


def validation_round(number: int):
    """Keep the same order within each pair, rotating which task goes first."""
    order = [2, 0, 4, 1, 3, 5]
    start = 2 * (number - 1)
    return [VALIDATION_CASES[i] for i in order[start:] + order[:start]]


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--instances", type=Path)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument("--context-length", type=int, help="Serving window when not advertised")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--harness", action="store_true", help="Include plan and long-file tasks")
    parser.add_argument("--short-reads", action="store_true", help="Suggest 24-line reads")
    parser.add_argument(
        "--validation", action="store_true", help="Run the six validation tasks only"
    )
    parser.add_argument("--round", type=int, choices=(1, 2, 3), help="Rotate validation task order")
    parser.add_argument(
        "--short-prompt", action="store_true", help="Shorten redundant tool guidance"
    )
    args = parser.parse_args()
    if args.validation and (args.instances or args.harness):
        parser.error("--validation is a separate built-in suite")
    if args.round and not args.validation:
        parser.error("--round requires --validation")
    if args.harness and args.instances:
        parser.error("--harness uses built-in fixtures only")
    if bool(args.instances) != bool(args.snapshots):
        parser.error("Supply both --instances and --snapshots")
    if args.validation:
        cases = validation_round(args.round or 1)
    elif args.instances:
        cases = [
            json.loads(line) for line in args.instances.read_text().splitlines() if line.strip()
        ]
    else:
        cases = CASES + (HARNESS_CASES if args.harness else [])
    failed = False
    for pos, case in enumerate(cases):
        row = await evaluate(
            case,
            args.model,
            args.endpoint,
            args.snapshots,
            args.timeout,
            args.context_length,
            short_reads=args.short_reads,
            short_prompt=args.short_prompt,
        )
        if args.validation:
            row.update(repetition=args.round or 1, position=pos)
        print(json.dumps(row), flush=True)
        failed |= "error" in row or not row.get("passed", True)
    raise SystemExit(int(failed))


if __name__ == "__main__":
    asyncio.run(main())
