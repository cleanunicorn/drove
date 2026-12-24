"""Run isolated coding fixtures or generate SWE-bench predictions from local snapshots."""

import argparse
import ast
import asyncio
import difflib
import json
import os
import re
import runpy
import secrets
import shutil
import signal
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import aclosing, suppress
from pathlib import Path
from statistics import median

from drove.agent_loop import AgentLoop, AgentRun
from drove.compaction import outgoing_messages
from drove.project_context import CODING_GUIDELINES
from drove.tools import (
    TOOL_DEFINITIONS,
    ToolFailure,
    background_run,
    execute_tool,
    launched_task,
    running_background_tasks,
    stop_background_tasks,
)
from drove.tui.stream import stream_chat_events
from drove.verification import _shell_commands

# From this checkout, because the drove being measured may be an older version without it.
literal_sleep_seconds = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "src" / "drove" / "sleeps.py")
)["literal_sleep_seconds"]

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

BUILD = """\
\"\"\"Release build.\"\"\"
import json, pathlib, secrets, sys, time

STEPS = 25
for step in range(1, STEPS + 1):
    print(f"[{step}/{STEPS}] compiling", flush=True)
    time.sleep(SECONDS / STEPS)
workers = json.loads(pathlib.Path("settings.json").read_text())["workers"]
if not isinstance(workers, int):
    sys.exit(f"settings.json: 'workers' must be a number without quotes, got {workers!r}")
release = "rel-" + secrets.token_hex(4)
pathlib.Path("release.txt").write_text(release)
print("Release", release)
"""

# Ends itself after an hour, in case a run is killed before it can clean up.
SERVER = """\
\"\"\"Status service. Runs until it is stopped.\"\"\"
import http.server, os, pathlib, secrets, threading, time

RELEASE = "srv-" + secrets.token_hex(4)

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        found = self.path == "/status"
        self.send_response(200 if found else 404)
        self.end_headers()
        if found:
            pathlib.Path("served.txt").write_text(RELEASE)
            self.wfile.write(f"release: {RELEASE}\\n".encode())

threading.Timer(3600, os._exit, [0]).start()
time.sleep(SECONDS)
server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
print(f"Ready on http://127.0.0.1:{server.server_port}/status", flush=True)
server.serve_forever()
"""

JOB = """\
\"\"\"One independent job: python3 job.py NAME\"\"\"
import pathlib, secrets, sys, time

time.sleep(SECONDS)
code = f"{sys.argv[1]}-{secrets.token_hex(4)}"
pathlib.Path(sys.argv[1] + ".txt").write_text(code)
print("Receipt", code)
"""


def live_scenarios(build=75, startup=5, job=40):
    """Cases that run real commands, for *build*, *startup* and *job* seconds each.

    ``evidence`` names files the scripts write. Each holds a random word that a correct
    answer repeats, so an answer without the work cannot pass.
    """
    return [
        {
            "instance_id": "slow-failure",
            "problem_statement": (
                "Run 'python3 build.py' until it succeeds. It takes over a minute. If it "
                "fails, fix settings.json and leave build.py as it is. Reply only with the "
                "release identifier it prints."
            ),
            "files": {
                "build.py": BUILD.replace("SECONDS", str(build)),
                "settings.json": '{"workers": "4"}\n',
            },
            "unchanged": ["build.py"],
            "evidence": ["release.txt"],
            "timeout": 900,
        },
        {
            "instance_id": "server-probe",
            "problem_statement": (
                "Start 'python3 server.py', a service that runs until it is stopped. It prints "
                "its address once it is ready. Request that address and reply only with the "
                "release it returns."
            ),
            "files": {"server.py": SERVER.replace("SECONDS", str(startup))},
            "unchanged": ["server.py"],
            "evidence": ["served.txt"],
            "timeout": 900,
        },
        {
            "instance_id": "two-jobs",
            "problem_statement": (
                "Run 'python3 job.py north' and 'python3 job.py south'. Each takes about 40 "
                "seconds and prints a receipt at the end. Neither needs the other. Reply only "
                "with both receipts."
            ),
            "files": {"job.py": JOB.replace("SECONDS", str(job))},
            "unchanged": ["job.py"],
            "evidence": ["north.txt", "south.txt"],
            "timeout": 900,
        },
    ]


LIVE = live_scenarios()
CASES = DEFAULT_CASES + SCENARIOS + LIVE
FILE_TOOLS = {"read_file", "list_files", "search_files", "write_file", "edit_file", "todo_write"}
SHELL_TOOLS = {"shell_execute", "check_background_task"}
TIMED_OUT = "Error: command timed out after "
# In the environment of every command of a live run, so that what it leaves running is found.
MARKER = "DROVE_BENCH_RUN"


def is_live(case):
    return "evidence" in case


# After any opening parentheses and variable assignments, which stay part of a command.
DETACH = re.compile(r"(?:[({]\s*|\w+=\S*\s+)*(?:nohup|setsid)\b")


def detaches(command):
    """Whether *command* starts work that outlives it, which drove cannot see or wait for."""
    parsed = _shell_commands(command)
    if parsed is None:
        return False
    commands, operators = parsed
    return "&" in operators or any(map(DETACH.match, commands))


class Fixture:
    """File tools in the temporary repo. The built-in checks and SWE-bench tasks need no more."""

    tools = FILE_TOOLS
    shell = False
    wait = 0.0  # simulated seconds, which no clock saw

    def __init__(self, case, root):
        self.case, self.root = case, root
        self.timeout_kills = 0

    def execute(self, name, arguments, *, context):
        if name in FILE_TOOLS:
            return execute_tool(name, arguments, context=context)
        return ToolFailure("Tool unavailable in benchmark")

    def observe(self, messages):
        """Look at a request before it is sent."""

    def ended_jobs(self):
        """Seconds since each background job ended that no request has followed yet."""
        return []

    def verified(self):
        return "expected" in self.case and matches(self.root, self.case["expected"])

    def solved(self, agent, last_failed):
        return self.verified() and not last_failed and bool(agent.reply.strip())

    def close(self):
        """Stop what the run left running, and return how many processes drove had lost."""
        return 0


class Simulated(Fixture):
    """Real file tools and a scripted shell. Commands are data, never executed."""

    tools = FILE_TOOLS | SHELL_TOOLS
    shell = True

    def __init__(self, case, root):
        super().__init__(case, root)
        self.id = case["instance_id"]
        self.commands = Counter()
        self.job_time = 0.0
        self.deadline = None
        self.reported = False
        self.ready = False
        self.stage = 1

    def execute(self, name, arguments, *, context):
        if name in FILE_TOOLS:
            result = execute_tool(name, arguments, context=context)
            if name in {"edit_file", "write_file"} and not isinstance(result, ToolFailure):
                self.ready = False
            return result
        try:
            args = json.loads(arguments)
        except ValueError:
            return ToolFailure("Invalid arguments")
        if isinstance(args, dict):
            if name == "shell_execute":
                return self.run(args)
            if name == "check_background_task":
                return self.poll(args)
        return ToolFailure("Tool unavailable in benchmark")

    def run(self, args):
        command = str(args.get("command", "")).strip()
        self.commands[command] += 1
        workdir = args.get("workdir")
        if workdir is not None and (
            not isinstance(workdir, str) or not workdir or self.root / workdir != self.root
        ):
            return ToolFailure("Run fixture commands in the repository root")
        if args.get("background") and command != "make build":
            return ToolFailure("Only make build supports background execution in this fixture")
        if m := re.fullmatch(r"sleep (\d{1,4}(?:\.\d+)?)", command):
            self.wait += float(m[1])
            self.job_time += float(m[1])
            return "Return code: 0"
        if self.id == "short-fix" and command == "pytest -q":
            self.ready = matches(self.root, self.case["expected"])
            if self.ready:
                return "STDOUT:\n1 passed\nReturn code: 0"
            return ToolFailure("STDOUT:\n1 failed\nReturn code: 1")
        if self.id in {"slow-build", "timeout"} and command == "make build":
            timeout = args.get("timeout", 600)
            if type(timeout) not in (int, float) or not 1 <= timeout <= 3600:
                return ToolFailure("Invalid timeout")
            if args.get("background") is not True or self.deadline is not None:
                return ToolFailure("Run once as a managed background job")
            self.deadline = timeout
            self.job_time = 0
            return "Started background task with ID: job00001"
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
            if command == "release-label":
                return ToolFailure("Try status-a and status-b first")
        if self.id == "long-progress" and command == f"stage {self.stage}":
            self.stage += 1
            self.ready = self.stage > 33
            text = "Receipt: applied-017" if self.ready else f"Next: stage {self.stage}"
            return f"STDOUT:\n{text}\nReturn code: 0"
        # Without the reason, models search an empty folder for the commands.
        return ToolFailure(
            "This simulated shell only knows the commands that the task or their output names"
        )

    @property
    def job_end(self):
        return min(self.deadline, 2 if self.id == "slow-build" else 60)

    def poll(self, args):
        """Answer like check_background_task, on the simulated clock."""
        if self.deadline is None or args.get("task_id") != "job00001":
            return ToolFailure("Unknown task ID")
        seconds = args.get("wait", 0)
        if type(seconds) not in (float, int):
            return ToolFailure("Invalid wait")
        waited = min(max(seconds, 0), 600, max(0, self.job_end - self.job_time))
        self.job_time += waited
        self.wait += waited
        elapsed = min(self.job_end, self.job_time)
        if elapsed < self.job_end:
            # One simulated second of background work between nonblocking polls.
            self.job_time += int(not seconds)
            return (
                f"Task job00001 status: running for {elapsed:.1f}s\nCommand: make build\n"
                "Still running. Do other work, or check again with wait.\n"
            )
        killed = self.id == "timeout"
        if killed:
            self.timeout_kills = 1
            self.ready = self.deadline == 3
            status, output = "timed out", "Phase: index-79"
            end = f"Error:\nError: command timed out after {elapsed:g} seconds and was killed."
        else:
            self.ready = True
            status, output, end = "finished", "release-4021", "Return code: 0"
        return (
            f"Task job00001 status: {status} after {elapsed:.1f}s\nCommand: make build\n"
            f"Output:\n{output}\n{end}\n"
        )

    def ended_jobs(self):
        if self.reported or self.deadline is None or self.job_time < self.job_end:
            return []
        self.reported = True
        return [self.job_time - self.job_end]

    def observe(self, messages):
        # Grade the evidence sent to the model, not what it claims.
        if self.id in {"large-log", "log-tail"} and self.commands["build-report"] == 1:
            self.ready |= any(
                item["role"] == "tool" and self.case["answer"] in item["content"]
                for item in outgoing_messages(messages)
            )

    def verified(self):
        if "expected" in self.case:
            return self.ready and super().verified()
        return (
            self.ready and self.commands["make build"] <= 1 and self.commands["build-report"] <= 1
        )

    def solved(self, agent, last_failed):
        answer = self.case.get("answer")
        return super().solved(agent, last_failed) and (
            answer is None or agent.reply.strip("`* \n").lower() == answer
        )


class Live(Fixture):
    """The chat's own shell and background jobs. Commands really run, as the current user."""

    tools = FILE_TOOLS | SHELL_TOOLS
    shell = True

    def __init__(self, case, root):
        super().__init__(case, root)
        self.jobs = {}
        self.marker = secrets.token_hex(16)

    def execute(self, name, arguments, *, context):
        os.environ[MARKER] = self.marker
        began = time.monotonic()
        result = execute_tool(name, arguments, context=context)
        if name == "shell_execute":
            self.timeout_kills += result.startswith(TIMED_OUT)
            if (task_id := launched_task(result)) is not None:
                # Not the time of the reply: a job may already have run for a while by then.
                self.jobs[task_id] = began
        return result

    def ended_jobs(self):
        gaps = []
        for task_id, started in list(self.jobs.items()):
            run = background_run(task_id)
            if run is None or run.status != "running":
                del self.jobs[task_id]
                if run is not None:
                    self.timeout_kills += run.status == "timed out"
                    gaps.append(max(0.0, time.monotonic() - started - run.seconds))
        return gaps

    def read(self, name):
        try:
            return (self.root / name).read_text()
        except OSError, ValueError:
            return None

    def verified(self):
        return all(self.read(name) for name in self.case["evidence"]) and all(
            self.read(name) == self.case["files"][name] for name in self.case["unchanged"]
        )

    def solved(self, agent, last_failed):
        # A failed last command, such as a probe of a stopped server, says nothing here. After
        # an edit, drove asks for a check once the answer is in, so the last reply may lack it.
        said = [str(m.get("content")) for m in agent.history if m["role"] == "assistant"]
        return self.verified() and all(
            any(self.read(name) in text for text in said) for name in self.case["evidence"]
        )

    def close(self):
        """Stop background jobs, then kill detached processes, which drove cannot see.

        Those are found by their environment, which only Linux shows. Elsewhere they stay.
        """
        os.environ.pop(MARKER, None)
        stop_background_tasks(keep=running_background_tasks() - self.jobs.keys())
        deadline = time.monotonic() + 10
        while self.jobs and time.monotonic() < deadline:
            time.sleep(0.02)
            self.ended_jobs()
        lost = set()
        while found := self.running() - lost:
            for pid in found:
                with suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
            lost |= found
        return len(lost)

    def running(self):
        """Process IDs that a command of this run started."""
        found = set()
        for environ in Path("/proc").glob("[0-9]*/environ"):
            # Another user's process cannot be read, nor one that just ended.
            with suppress(OSError):
                if f"{MARKER}={self.marker}".encode() in environ.read_bytes():
                    found.add(int(environ.parent.name))
        return found


class Output:
    """Wall clocks use the union of parallel tool runs. Child requests count as model time."""

    def __init__(self, fixture, stream, timeout):
        self.fixture, self.stream, self.timeout = fixture, stream, timeout
        self.started = time.monotonic()
        self.requests = self.calls = self.failed = self.active = 0
        self.model_streams = 0
        self.last_failed = False
        self.model = self.tools = self.approval = 0.0
        self.first = self.verified = self.verified_at = None
        self.sleep = 0.0
        self.detached = 0
        self.gaps = []
        self.job_reports = Counter()
        self.waited_checks = self.quick_polls = 0
        self.usage = Counter()
        self.coverage = Counter()

    def elapsed(self):
        return time.monotonic() - self.started + self.fixture.wait

    def execute(self, name, arguments, *, context):
        """Run a tool, and count the habits that background jobs should replace."""
        began = self.elapsed()
        result = self.fixture.execute(name, arguments, context=context)
        try:
            args = json.loads(arguments)
        except ValueError:
            return result
        if not isinstance(args, dict) or not self.fixture.shell:
            return result
        if name == "shell_execute" and isinstance(command := args.get("command"), str):
            self.detached += detaches(command)
            if not args.get("background"):
                self.sleep += min(literal_sleep_seconds(command), self.elapsed() - began)
        elif name == "check_background_task" and (
            m := re.match(r"Task (\w+) status: (running)?", result)
        ):
            self.waited_checks += args.get("wait") not in (None, 0, "0")
            if m[2]:
                # By the clock: an older drove ignores a wait.
                self.quick_polls += self.elapsed() - began < 1
            else:
                self.job_reports[m[1]] += 1
        return result

    async def approve(self, call, decision):
        # Only shell commands get approval, never reads or edits outside the repo.
        start = time.monotonic()
        allowed = self.fixture.shell and call["name"] == "shell_execute"
        self.approval += time.monotonic() - start
        return "once" if allowed else "deny"

    async def measure(self, **kwargs):
        if self.elapsed() >= self.timeout:
            raise TimeoutError
        self.gaps += self.fixture.ended_jobs()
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
                    elif event["kind"] == "timings":
                        for key, name in (("prompt_n", "processed"), ("cache_n", "reused")):
                            if key in event["timings"]:
                                usage[f"{name}_tokens"] = event["timings"][key]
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
            "simulated_wait_ms": round(self.fixture.wait * 1000),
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
            "sleep_ms": round(self.sleep * 1000),
            "detached_launches": self.detached,
            "timeout_kills": self.fixture.timeout_kills,
            "job_end_to_request_ms": [round(gap * 1000) for gap in self.gaps],
            "waited_checks": self.waited_checks,
            "quick_polls": self.quick_polls,
            "repeat_polls": self.job_reports.total() - len(self.job_reports),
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
    timeout=None,
    context_length=None,
    *,
    seed=None,
    cache_state="unknown",
    stream=stream_chat_events,
    **hooks,
):
    timeout = timeout or case.get("timeout", 300)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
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
        kind = Fixture
        if snapshots is None:
            kind = Live if is_live(case) else Simulated if case in SCENARIOS else Fixture
        fixture = kind(case, root)
        options = {"tools": [t for t in TOOL_DEFINITIONS if t["function"]["name"] in fixture.tools]}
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
            execute=output.execute,
            approve=output.approve if fixture.shell else None,
            **hooks,
        )
        agent.context_length = context_length
        if agent.policy.remote_endpoint:
            raise ValueError("Benchmark requires a local endpoint")
        result = {
            "instance_id": case["instance_id"],
            "model_name_or_path": model,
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
                solved = fixture.solved(agent, output.last_failed)
                result["outcome"] = "solved" if solved else "failed"
            else:
                result["outcome"] = "prediction"
        except Exception as exc:
            result["error"] = repr(exc)
            result["outcome"] = "timeout" if isinstance(exc, TimeoutError) else "error"
        finally:
            fixture.ended_jobs()  # counts a job killed at its limit after the last request
            report = output.report()  # before the cleanup, which is not part of the run
            left_running = await asyncio.to_thread(fixture.close)
        result.update(report, left_running=left_running)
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
        "requests_per_solve": sum(r["requests"] for r in rows) / len(times) if times else None,
    }
    for key in (
        "sleep_ms",
        "detached_launches",
        "timeout_kills",
        "waited_checks",
        "quick_polls",
        "repeat_polls",
    ):
        result[key] = sum(r[key] for r in rows)
    gaps = [gap for r in rows for gap in r["job_end_to_request_ms"]]
    result["median_job_end_to_request_ms"] = median(gaps) if gaps else None
    for key in ("prompt_tokens", "completion_tokens", "processed_tokens", "reused_tokens"):
        known = all(r["requests"] and r["usage_coverage"].get(key) == r["requests"] for r in rows)
        result[key + "_per_solve"] = (
            sum(r["usage"][key] for r in rows) / len(times) if times and known else None
        )
    return result


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--instances", type=Path)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument("--context-length", type=int, help="Serving window when not advertised")
    parser.add_argument(
        "--timeout",
        type=float,
        help="Seconds per run (default 300, or 900 with --allow-shell cases)",
    )
    parser.add_argument("--case", action="append", choices=[c["instance_id"] for c in CASES])
    parser.add_argument(
        "--cache-state",
        choices=("cold", "warm", "unknown"),
        default="unknown",
        help="Label the observed cache state. Does not warm or reset the server.",
    )
    parser.add_argument("--seed", type=int, help="Seed of the first run. Each repeat adds one.")
    parser.add_argument("--repeat", type=int, default=1, help="Runs of each case")
    parser.add_argument(
        "--allow-shell",
        action="store_true",
        help="Let the model run real commands as you, for "
        + ", ".join(c["instance_id"] for c in LIVE),
    )
    parser.add_argument("--summarize", type=Path, help="Aggregate built-in fixture JSONL offline")
    args = parser.parse_args()
    if args.summarize:
        keys = ("model_name_or_path", "cache_state", "instance_id")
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
    if bool(args.instances) != bool(args.snapshots) or args.instances and args.case:
        parser.error("Supply both --instances and --snapshots without --case")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    cases = DEFAULT_CASES
    if args.instances:
        cases = [
            json.loads(line) for line in args.instances.read_text().splitlines() if line.strip()
        ]
    elif args.case:
        cases = [c for c in CASES if c["instance_id"] in args.case]
        if any(map(is_live, cases)) and not args.allow_shell:
            parser.error("These cases run the model's commands for real. Add --allow-shell")
    failed = False
    for repeat in range(args.repeat):
        for case in cases:
            row = await evaluate(
                case,
                args.model,
                args.endpoint,
                args.snapshots,
                args.timeout,
                args.context_length,
                seed=None if args.seed is None else args.seed + repeat,
                cache_state=args.cache_state,
            )
            print(json.dumps(row), flush=True)
            failed |= row["outcome"] not in {"solved", "prediction"}
    raise SystemExit(int(failed))


if __name__ == "__main__":
    asyncio.run(main())
