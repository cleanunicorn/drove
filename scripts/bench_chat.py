"""Run isolated coding fixtures or generate SWE-bench predictions from local snapshots."""

import argparse
import ast
import asyncio
import difflib
import json
import shutil
import tempfile
from contextlib import aclosing
from pathlib import Path
from typing import Any

from drove.agent_loop import AgentLoop, AgentRun
from drove.project_context import CODING_GUIDELINES
from drove.tools import TOOL_DEFINITIONS
from drove.tui.stream import stream_chat_events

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


class Output:
    calls = 0

    async def event(self, kind: str, **data: Any) -> None:
        if kind == "tool_start":
            self.calls += 1
            if self.calls > 40:
                raise RuntimeError("Tool budget exceeded")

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


async def evaluate(
    case, model, endpoint, snapshots=None, timeout=300, context_length=None, **hooks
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
        tools = [t for t in TOOL_DEFINITIONS if t["function"]["name"] in allowed]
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
            request_options={"tools": tools},
        )
        output = Output()
        usage: dict[str, int] = {}
        stream = hooks.pop("stream", benchmark_stream)

        async def measured_stream(**kwargs):
            # Summaries and child requests also consume model tokens.
            if kwargs.get("tools") is False:
                kwargs["request_options"] = {
                    k: v for k, v in kwargs.get("request_options", {}).items() if k != "tools"
                }
            request_usage = {}
            try:
                async with aclosing(stream(**kwargs)) as events:
                    async for event in events:
                        if event["kind"] == "usage":
                            request_usage.update(event["usage"])
                        yield event
            finally:
                for key, value in request_usage.items():
                    usage[key] = usage.get(key, 0) + value

        hooks["stream"] = measured_stream
        agent = AgentLoop(run, output, **hooks)
        agent.context_length = context_length
        if agent.policy.remote_endpoint:
            raise ValueError("Benchmark requires a local endpoint")
        result = {"instance_id": case["instance_id"], "model_name_or_path": model}
        try:
            async with asyncio.timeout(timeout):
                await agent.prompt(run.task)
            # A matching intermediate edit is insufficient for either benchmark.
            if agent.paused or agent.stop_reason != "end_turn":
                reason = "paused" if agent.paused else agent.stop_reason
                raise RuntimeError(f"Incomplete run ({reason})")
            if not agent.reply.strip():
                raise RuntimeError("Empty final reply")
            if snapshots is None:
                result["passed"] = matches(root, case["expected"])
            else:
                result["model_patch"] = patch(source, root)
        except Exception as exc:
            result["error"] = repr(exc)
            if snapshots is None:
                result["passed"] = False
            else:
                result["model_patch"] = ""
        return {
            **result,
            "usage": usage,
            "tool_calls": output.calls,
            "compactions": [item["kind"] for item in agent.session.compactions],
        }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--instances", type=Path)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument("--context-length", type=int, help="Serving window when not advertised")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if bool(args.instances) != bool(args.snapshots):
        parser.error("Supply both --instances and --snapshots")
    cases = (
        CASES
        if not args.instances
        else [json.loads(line) for line in args.instances.read_text().splitlines() if line.strip()]
    )
    failed = False
    for case in cases:
        row = await evaluate(
            case, args.model, args.endpoint, args.snapshots, args.timeout, args.context_length
        )
        print(json.dumps(row), flush=True)
        failed |= "error" in row or not row.get("passed", True)
    raise SystemExit(int(failed))


if __name__ == "__main__":
    asyncio.run(main())
