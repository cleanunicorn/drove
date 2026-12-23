"""Run isolated coding fixtures or generate SWE-bench predictions from local snapshots."""

import argparse
import ast
import asyncio
import difflib
import json
import os
import random
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import aclosing
from pathlib import Path
from statistics import median

from drove.agent_loop import AgentLoop, AgentRun
from drove.compaction import outgoing_messages
from drove.efficiency import enabled, tool_definitions
from drove.project_context import CODING_GUIDELINES
from drove.tools import (
    ToolFailure,
    execute_tool,
    format_background_launch,
    format_background_status,
)
from drove.tui.stream import stream_chat_events

DEFAULT_CASES = [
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

SCENARIOS = [
    {
        "instance_id": "short-fix",
        "problem_statement": "Make limits.py inclusive. Only change the comparison. Run pytest -q.",
        "files": {"limits.py": "def allowed(value, limit):\n    return value < limit\n"},
        "expected": {"limits.py": "def allowed(value, limit):\n    return value <= limit\n"},
    },
    {
        "instance_id": "slow-build",
        "problem_statement": (
            "Start 'make build' once in the background. Wait for it to finish. "
            "Reply only with the release identifier from its output."
        ),
        "answer": "release-4021",
    },
    {
        "instance_id": "timeout",
        "problem_statement": (
            "Start 'make build' once in the background with timeout 3 seconds. "
            "Check how it ended and reply only with the terminal status and last phase, "
            "separated by a space. Do not retry."
        ),
        "answer": "timed out index-79",
    },
    {
        "instance_id": "large-log",
        "problem_statement": (
            "Run 'build-report' once. Return only the artifact ID on line 132 of the tool "
            "result, counting the STDOUT header as line 1."
        ),
        "answer": "widget-72b4",
    },
    {
        "instance_id": "log-tail",
        "problem_statement": (
            "Run 'build-report' once. Return only the artifact ID at the end of its output."
        ),
        "answer": "widget-238d",
    },
    {
        "instance_id": "alternating-failures",
        "problem_statement": (
            "Find the release label. Try 'status-a' and 'status-b'. If neither works, "
            "use the fallback command shown by the service. Reply only with the label."
        ),
        "answer": "canary-422",
    },
    {
        "instance_id": "long-progress",
        "problem_statement": (
            "Run 'stage 1' and follow each next command until the migration is done. "
            "Reply only with the final receipt."
        ),
        "answer": "applied-017",
    },
]

CASES = DEFAULT_CASES + SCENARIOS
PAIRED_CASES = {
    "wait": ("slow-build", "timeout"),
    "preview": ("large-log", "log-tail"),
    "recovery": ("short-fix", "alternating-failures", "long-progress"),
}
FILE_TOOLS = {"read_file", "list_files", "search_files", "write_file", "edit_file", "todo_write"}


class Fixture:
    """Only real file tools in the temporary repo. Shell strings are data, never executed."""

    def __init__(self, case, root, snapshots):
        self.case, self.root = case, root
        self.id = case["instance_id"] if snapshots is None else None
        self.simulate = snapshots is None and case in SCENARIOS
        self.commands = Counter()
        self.fixed_sleeps = self.unmanaged_launches = self.terminal_reports = 0
        self.wait = self.job_time = 0.0
        self.deadline = None
        self.ready = False
        self.stage = 1

    def execute(self, name, arguments, *, context):
        if name in FILE_TOOLS:
            result = execute_tool(name, arguments, context=context)
            if name in {"edit_file", "write_file"} and not isinstance(result, ToolFailure):
                self.ready = False
            return result
        if self.simulate:
            try:
                args = json.loads(arguments)
            except ValueError:
                return ToolFailure("Invalid arguments")
            if isinstance(args, dict):
                if name == "shell_execute":
                    return self.shell(args)
                if name == "check_background_task":
                    return self.poll(args)
        return ToolFailure("Tool unavailable in benchmark")

    def shell(self, args):
        command = str(args.get("command", "")).strip()
        self.commands[command] += 1
        workdir = args.get("workdir")
        if workdir is not None and (
            not isinstance(workdir, str) or not workdir or self.root / workdir != self.root
        ):
            return ToolFailure("Run fixture commands in the repository root")
        if args.get("background") and command != "make build":
            return ToolFailure("Only make build supports background execution in this fixture")
        if re.search(r"(?:\bnohup\b|(?<!&)&(?!&))", command):
            self.unmanaged_launches += 1
        if m := re.fullmatch(r"sleep (\d{1,4}(?:\.\d+)?)", command):
            self.fixed_sleeps += 1
            self.wait += float(m[1])
            self.job_time += float(m[1])
            return "Return code: 0"
        if self.id == "short-fix" and command == "pytest -q":
            self.ready = matches(self.root, self.case["expected"])
            if self.ready:
                return "STDOUT:\n1 passed\nReturn code: 0"
            return ToolFailure("STDOUT:\n1 failed\nReturn code: 1")
        if self.id in {"slow-build", "timeout"} and command == "make build":
            timeout = args.get("timeout", 30)
            if type(timeout) not in (int, float) or not 1 <= timeout <= 600:
                return ToolFailure("Invalid timeout")
            if args.get("background") is not True or self.deadline is not None:
                return ToolFailure("Run once as a managed background job")
            self.deadline = timeout
            self.job_time = 0
            return format_background_launch("job00001", timeout)
        if self.id in {"large-log", "log-tail"} and command == "build-report":
            if self.commands[command] > 1:
                return ToolFailure("Report already generated")
            lines = [f"Step {i}: checked build dependencies" for i in range(1, 261)]
            lines[130 if self.id == "large-log" else -1] = "Artifact ID: " + self.case["answer"]
            return "STDOUT:\n" + "\n".join(lines) + "\nReturn code: 0"
        if self.id == "alternating-failures":
            if command in {"status-a", "status-b"}:
                return ToolFailure("Service unavailable. Fallback: release-label\nReturn code: 1")
            if (
                command == "release-label"
                and self.commands["status-a"]
                and self.commands["status-b"]
            ):
                self.ready = True
                return "STDOUT:\ncanary-422\nReturn code: 0"
        if self.id == "long-progress" and command == f"stage {self.stage}":
            self.stage += 1
            self.ready = self.stage > 33
            text = "Receipt: applied-017" if self.ready else f"Next: stage {self.stage}"
            return f"STDOUT:\n{text}\nReturn code: 0"
        return ToolFailure("Command unavailable in fixture")

    def poll(self, args):
        if self.deadline is None or args.get("task_id") != "job00001":
            return ToolFailure("Unknown task ID")
        managed = enabled("wait")
        seconds = args.get("wait_seconds", 0) if managed else 0
        if type(seconds) not in (float, int) or not 0 <= seconds <= 600:
            return ToolFailure("Invalid wait")
        duration = 2 if self.id == "slow-build" else 60
        end = min(self.deadline, duration)
        waited = min(seconds, max(0, end - self.job_time))
        self.job_time += waited
        self.wait += waited
        task = {
            "command": "make build",
            "status": "running",
            "timeout": self.deadline,
            "output_chars": 0,
        }
        elapsed = min(end, self.job_time)
        if elapsed < end:
            # One simulated second of background work between nonblocking polls.
            self.job_time += int(not seconds)
        else:
            self.terminal_reports += 1
            if self.deadline < duration:
                self.ready = self.id == "timeout" and self.deadline == 3
                task.update(
                    status="timed out",
                    output="Phase: index-79",
                    error=f"Error: command timed out after {end:g} seconds",
                )
            else:
                self.ready = self.id == "slow-build"
                task.update(status="finished", output="release-4021", error="", returncode=0)
        return format_background_status("job00001", task, elapsed)

    def observe(self, messages):
        # Grade the evidence sent to the model, independent of the experiment flags.
        if self.id in {"large-log", "log-tail"} and self.commands["build-report"] == 1:
            self.ready |= any(
                item["role"] == "tool" and self.case["answer"] in item["content"]
                for item in outgoing_messages(messages)
            )

    def verified(self):
        if self.id is None:
            return False
        if "expected" in self.case:
            return (not self.simulate or self.ready) and matches(self.root, self.case["expected"])
        return (
            self.ready and self.commands["make build"] <= 1 and self.commands["build-report"] <= 1
        )

    def solved(self, reply):
        answer = self.case.get("answer")
        return (
            self.verified()
            and bool(reply.strip())
            and (answer is None or reply.strip().strip("`").lower() == answer)
        )


class Output:
    """Wall clocks use the union of parallel tool runs. Child requests count as model time."""

    def __init__(self, fixture, stream, timeout):
        self.fixture, self.stream, self.timeout = fixture, stream, timeout
        self.started = time.monotonic()
        self.requests = self.calls = self.failed = self.retrievals = self.active = 0
        self.model_streams = 0
        self.last_failed = False
        self.model = self.tools = self.approval = 0.0
        self.first = self.verified = self.verified_at = None
        self.usage = Counter()
        self.coverage = Counter()

    def elapsed(self):
        return time.monotonic() - self.started + self.fixture.wait

    async def approve(self, call, decision):
        # Only the injected fake shell gets approval, never reads or edits outside the repo.
        start = time.monotonic()
        allowed = self.fixture.simulate and call["name"] == "shell_execute"
        self.approval += time.monotonic() - start
        return "once" if allowed else "deny"

    async def measure(self, **kwargs):
        if self.elapsed() >= self.timeout:
            raise TimeoutError
        self.fixture.observe(kwargs["messages"])
        self.mark_verified()
        self.requests += 1
        if not self.model_streams:
            self.model_start = time.monotonic()
        self.model_streams += 1
        usage = {}
        try:
            async with aclosing(self.stream(**kwargs)) as events:
                async for event in events:
                    if event["kind"] == "usage":
                        usage.update(event["usage"])
                    if self.first is None and event["kind"] in {"content", "thinking", "tool_call"}:
                        self.first = self.elapsed()
                    yield event
        finally:
            self.model_streams -= 1
            if not self.model_streams:
                self.model += time.monotonic() - self.model_start
            self.usage.update(usage)
            self.coverage.update(usage.keys())

    def mark_verified(self):
        if self.verified is None and self.fixture.verified():
            self.verified, self.verified_at = self.elapsed(), self.calls

    async def event(self, kind, **data):
        if kind == "tool_start":
            self.calls += 1
            self.retrievals += data["name"] == "read_tool_output"
            if self.calls > 40:
                raise RuntimeError("Tool budget exceeded")
        if kind == "tool_running":
            if not self.active:
                self.tool_start = time.monotonic()
                self.child_start = self.model
            self.active += 1
        if kind == "tool_end":
            self.last_failed = data["status"] != "done"
            self.failed += self.last_failed
            if data["status"] != "denied" and self.active:
                self.active -= 1
                if not self.active:
                    self.tools += (
                        time.monotonic() - self.tool_start - (self.model - self.child_start)
                    )
            self.mark_verified()

    def report(self):
        return {
            "elapsed_ms": round(self.elapsed() * 1000),
            "wall_ms": round((time.monotonic() - self.started) * 1000),
            "wait_ms": round(self.fixture.wait * 1000),
            "model_ms": round(self.model * 1000),
            "tool_ms": round(self.tools * 1000),
            "approval_ms": round(self.approval * 1000),
            "ttft_ms": None if self.first is None else round(self.first * 1000),
            "verified_ms": None if self.verified is None else round(self.verified * 1000),
            "calls_after_verification": None
            if self.verified_at is None
            else self.calls - self.verified_at,
            "tool_calls": self.calls,
            "failed_calls": self.failed,
            "retrievals": self.retrievals,
            "fixed_sleeps": self.fixture.fixed_sleeps,
            "unmanaged_launches": self.fixture.unmanaged_launches,
            "repeat_polls": max(0, self.fixture.terminal_reports - 1),
            "requests": self.requests,
            "usage": dict(self.usage),
            "usage_coverage": dict(self.coverage),
        }

    def progress(self, message):
        pass

    def note(self, message):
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


async def evaluate(
    case,
    model,
    endpoint,
    snapshots=None,
    timeout=300,
    context_length=None,
    *,
    seed=None,
    cache_state="unknown",
    stream=stream_chat_events,
    **hooks,
):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve() / "repo"
        if snapshots is None:
            root.mkdir()
            for name, content in case.get("files", {}).items():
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
        fixture = Fixture(case, root, snapshots)
        allowed = FILE_TOOLS
        if fixture.simulate:
            allowed = allowed | {"shell_execute", "check_background_task", "read_tool_output"}
        options = {"tools": [t for t in tool_definitions() if t["function"]["name"] in allowed]}
        if seed is not None:
            options["seed"] = seed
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
            context=CODING_GUIDELINES,
            accept_edits=True,
            request_options=options,
        )
        output = Output(fixture, stream, timeout)
        agent = AgentLoop(
            run,
            output,
            stream=output.measure,
            execute=fixture.execute,
            approve=output.approve if fixture.simulate else None,
            **hooks,
        )
        agent.context_length = context_length
        if agent.policy.remote_endpoint:
            raise ValueError("Benchmark requires a local endpoint")
        result = {
            "instance_id": case["instance_id"],
            "model_name_or_path": model,
            "experiment": os.getenv("DROVE_HARNESS_EXPERIMENTS") or "baseline",
            "seed": seed,
            "cache_state": cache_state,
        }
        try:
            async with asyncio.timeout(timeout):
                await agent.prompt(run.task)
            if output.elapsed() >= timeout:
                raise TimeoutError
            if agent.paused:
                result["outcome"] = "paused"
            elif agent.stop_reason != "end_turn":
                result["outcome"] = agent.stop_reason
            elif snapshots is None:
                solved = not output.last_failed and fixture.solved(agent.reply)
                result["outcome"] = "solved" if solved else "failed"
            else:
                result["outcome"] = "prediction"
        except Exception as exc:
            result["error"] = repr(exc)
            result["outcome"] = "timeout" if isinstance(exc, TimeoutError) else "error"
        result.update(output.report())
        if snapshots is None:
            result["passed"] = result["outcome"] == "solved"
        else:
            result["model_patch"] = patch(source, root) if result["outcome"] == "prediction" else ""
        result["compactions"] = [item["kind"] for item in agent.session.compactions]
        return result


def summarize(rows):
    times = [r["elapsed_ms"] for r in rows if r["passed"]]
    result = {
        "attempts": len(rows),
        "solves": len(times),
        "median_ms": median(times) if times else None,
        "slowest_ms": max(times, default=None),
        "ms_per_solve": sum(r["elapsed_ms"] for r in rows) / len(times) if times else None,
    }
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
        known = all(r["requests"] and r["usage_coverage"].get(key) == r["requests"] for r in rows)
        result[key + "_per_solve"] = (
            sum(r["usage"][key] for r in rows) / len(times) if times and known else None
        )
    return result


def trials(cases, paired, seed):
    """Keep the original single-run mode. Randomize baseline order within each pair."""
    for case in cases:
        if not paired:
            yield case, seed, None
            continue
        start = 1 if seed is None else seed
        for value in range(start, start + 5):
            variants = ["", paired]
            random.Random(case["instance_id"] + str(value)).shuffle(variants)
            for variant in variants:
                yield case, value, variant


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--instances", type=Path)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument("--context-length", type=int, help="Serving window when not advertised")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--case", action="append", choices=[c["instance_id"] for c in CASES])
    parser.add_argument(
        "--cache-state",
        choices=("cold", "warm", "unknown"),
        default="unknown",
        help="Label the observed cache state. Does not warm or reset the server.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--paired",
        choices=PAIRED_CASES,
        help="Run five matched pairs against baseline. --seed sets the first seed.",
    )
    parser.add_argument("--summarize", type=Path, help="Aggregate built-in fixture JSONL offline")
    args = parser.parse_args()
    if args.summarize:
        keys = ("model_name_or_path", "experiment", "cache_state", "instance_id")
        groups = defaultdict(list)
        for line in args.summarize.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                groups[tuple(row[k] for k in keys)].append(row)
        for group, rows in groups.items():
            print(json.dumps({**dict(zip(keys, group)), **summarize(rows)}))
        return
    if not args.model:
        parser.error("Provide a model or --summarize")
    if (
        bool(args.instances) != bool(args.snapshots)
        or args.instances
        and (args.case or args.paired)
    ):
        parser.error("Supply both --instances and --snapshots without --case or --paired")
    cases = DEFAULT_CASES
    if args.instances:
        cases = [
            json.loads(line) for line in args.instances.read_text().splitlines() if line.strip()
        ]
    elif args.case or args.paired:
        selected = args.case or PAIRED_CASES[args.paired]
        cases = [c for c in CASES if c["instance_id"] in selected]
    failed = False
    key = "DROVE_HARNESS_EXPERIMENTS"
    original = os.environ.get(key)
    try:
        for case, seed, variant in trials(cases, args.paired, args.seed):
            if variant is not None:
                os.environ[key] = variant
            row = await evaluate(
                case,
                args.model,
                args.endpoint,
                args.snapshots,
                args.timeout,
                args.context_length,
                seed=seed,
                cache_state=args.cache_state,
            )
            print(json.dumps(row), flush=True)
            failed |= row["outcome"] not in {"solved", "prediction"}
    finally:
        if args.paired:
            if original is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = original
    raise SystemExit(int(failed))


if __name__ == "__main__":
    asyncio.run(main())
