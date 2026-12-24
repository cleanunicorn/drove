"""Unit tests for TurnVerification."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from drove.snapshots import SnapshotStore
from drove.tools import (
    ToolContext,
    ToolFailure,
    ToolStopped,
    execute_tool,
    launched_task,
    stop_background_tasks,
)
from drove.verification import TurnVerification


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filename",
    [
        ".gitignore",
        ".dockerignore",
        ".npmignore",
        ".editorconfig",
        "README.md",
        "docs/notes.txt",
        "CHANGELOG.rst",
        "LICENSE",
        "LICENSE-MIT",
    ],
)
async def test_non_code_edits_do_not_trigger_verification(tmp_path: Path, filename: str) -> None:
    target = tmp_path / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("hello\n")

    verification = TurnVerification()
    call = {
        "name": "write_file",
        "arguments": json.dumps({"path": filename, "content": "hello\n"}),
    }

    async def run() -> str:
        return "Successfully wrote file"

    await verification.execute(call, run, tmp_path, snapshots=None)
    assert not verification.needs_check
    assert not verification.touched
    assert await verification.reminder() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("app.py", "x = 1\n"),
        ("index.ts", "export const x = 1;\n"),
        ("main.go", "package main\n"),
        ("package.json", '{"name": "demo"}\n'),
        ("pyproject.toml", '[project]\nname = "demo"\n'),
        ("config.yaml", "key: value\n"),
        ("Makefile", "all:\n\t@true\n"),
    ],
)
async def test_code_edits_trigger_verification(tmp_path: Path, filename: str, content: str) -> None:
    target = tmp_path / filename
    target.write_text(content)

    verification = TurnVerification()
    call = {
        "name": "edit_file",
        "arguments": json.dumps({"path": filename, "old_string": "1", "new_string": "2"}),
    }

    async def run() -> str:
        return "Successfully edited file"

    await verification.execute(call, run, tmp_path, snapshots=None)
    assert verification.needs_check
    assert target.resolve() in verification.touched
    reminder = await verification.reminder()
    assert reminder is not None
    assert reminder.startswith("[Verification]")


@pytest.mark.asyncio
async def test_timed_out_verification_command_clears_needs_check(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\n")

    verification = TurnVerification()
    edit_call = {
        "name": "write_file",
        "arguments": json.dumps({"path": "app.py", "content": "x = 1\n"}),
    }

    async def ok_write() -> str:
        return "Successfully wrote file"

    await verification.execute(edit_call, ok_write, tmp_path, snapshots=None)
    assert verification.needs_check

    # A permission error does not clear needs_check.
    test_call = {
        "name": "shell_execute",
        "arguments": json.dumps({"command": "npx vitest run"}),
    }

    async def denied() -> str:
        return ToolFailure("Error: permission denied")

    await verification.execute(test_call, denied, tmp_path, snapshots=None)
    assert verification.needs_check

    # A timed-out verification command clears needs_check.
    async def timed_out() -> str:
        return ToolFailure(
            "Error: command timed out after 120 seconds\nOutput so far:\nReturn code: 0"
        )

    await verification.execute(test_call, timed_out, tmp_path, snapshots=None)
    assert not verification.needs_check
    assert verification.outcome == "inconclusive"
    assert "inconclusive" in (await verification.reminder() or "")


async def test_failed_check_then_success(tmp_path):
    verification = TurnVerification(needs_check=True, outcome="unverified")
    call = {"name": "shell_execute", "arguments": json.dumps({"command": "pytest"})}

    async def fail():
        return ToolFailure("STDOUT:\nfailed\nReturn code: 1")

    async def passed():
        return "STDOUT:\nok\nReturn code: 0"

    await verification.execute(call, fail, tmp_path, None)
    assert verification.outcome == "failed"
    assert "failed" in (await verification.reminder() or "")
    await verification.execute(call, passed, tmp_path, None)
    assert verification.outcome == "passed"
    assert await verification.reminder() is None


@pytest.mark.parametrize(
    "command",
    [
        "python -m pytest -q | tail -n 2",
        "pytest -q || true",
        "true || pytest",
        "pytest; echo done",
        "pytest\necho done",
        "pytest& wait",
        "cd src && pytest -q | tee results",
        "pytest $(echo tests)|tail -n 2",
    ],
)
async def test_compound_status_does_not_prove_check_passed(tmp_path: Path, command: str) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    call = {"name": "shell_execute", "arguments": json.dumps({"command": command})}

    async def run() -> str:
        return "STDOUT:\n\nReturn code: 0"

    await verification.execute(call, run, tmp_path, snapshots=None)
    assert verification.outcome == "inconclusive"
    assert "inconclusive" in (await verification.reminder() or "")


@pytest.mark.parametrize("command", ["go test -run 'One|Two' ./...", "uv run pytest -q 2>&1"])
async def test_quoted_arguments_and_redirections_keep_check_status(
    tmp_path: Path, command: str
) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    call = {"name": "shell_execute", "arguments": json.dumps({"command": command})}

    async def run() -> str:
        return "STDOUT:\nok\nReturn code: 0"

    await verification.execute(call, run, tmp_path, snapshots=None)
    assert verification.outcome == "passed"
    assert await verification.reminder() is None


async def test_quoted_check_is_not_a_command(tmp_path: Path) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    call = {"name": "shell_execute", "arguments": json.dumps({"command": "echo 'x; pytest -q'"})}

    async def run() -> str:
        return "STDOUT:\nx; pytest -q\nReturn code: 0"

    await verification.execute(call, run, tmp_path, snapshots=None)
    assert verification.outcome == "unverified"
    assert verification.needs_check


async def _run(verification: TurnVerification, command: str, cwd: Path, code: int = 0) -> None:
    async def run() -> str:
        output = f"STDOUT:\nok\nReturn code: {code}"
        return ToolFailure(output) if code else output

    call = {"name": "shell_execute", "arguments": json.dumps({"command": command})}
    await verification.execute(call, run, cwd, snapshots=None)


@pytest.mark.parametrize(
    ("command", "code", "outcome"),
    [
        ("pytest -q", 1, "failed"),
        ("pytest -q | tail -5", 0, "inconclusive"),
        ("cd go && go test ./...", 1, "inconclusive"),
    ],
)
async def test_check_without_file_changes_sends_no_reminder(
    tmp_path: Path, command: str, code: int, outcome: str
) -> None:
    verification = TurnVerification()
    await _run(verification, command, tmp_path, code)
    assert verification.outcome == outcome
    assert await verification.reminder() is None


@pytest.mark.parametrize(
    "command",
    [
        "cd go && go test ./...",
        "ruff check . && pytest -q",
        "cd go &&\n  go test ./...",
        "cd go && \\\n  go test ./...",
        "(cd src && pytest)",
        "pytest -q &> out.log",
        "pytest -q # it's quick; really",
    ],
)
async def test_successful_and_chain_passes(tmp_path: Path, command: str) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    await _run(verification, command, tmp_path)
    assert verification.outcome == "passed"
    assert await verification.reminder() is None


async def test_failed_and_chain_after_changes_is_inconclusive(tmp_path: Path) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    await _run(verification, "cd go && go test ./...", tmp_path, 1)
    assert verification.outcome == "inconclusive"
    assert "inconclusive" in (await verification.reminder() or "")


@pytest.mark.parametrize(
    "command",
    [
        'rg -n "mypy|pytest|ruff" . | head',
        "grep -E --regexp='a|pytest ' f && sed -i s/a/b/ f",
        'git commit -m "x; pytest " && git push',
        "grep '|' pytest",
        r'echo "a\"; pytest " | cat',
        "cat > run.sh <<'EOF'\npytest -q\nit's done\nEOF\nchmod +x run.sh",
    ],
)
async def test_naming_a_check_does_not_run_it(tmp_path: Path, command: str) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    await _run(verification, command, tmp_path)
    assert verification.outcome == "unverified"
    assert verification.needs_check


def _background(cwd: Path, script: str, *, prefix: str = "", **extra: object) -> dict[str, str]:
    (cwd / "test_it.py").write_text(script)
    command = f"{prefix}python3 {cwd / 'test_it.py'}"
    return {
        "name": "shell_execute",
        "arguments": json.dumps({"command": command, "background": True, **extra}),
    }


def _shell(command: str) -> dict[str, str]:
    return {"name": "shell_execute", "arguments": json.dumps({"command": command})}


async def _launch(verification: TurnVerification, call: dict[str, str], cwd: Path) -> str:
    task_id = launched_task(await _call(verification, call, cwd))
    assert task_id is not None
    return task_id


async def _call(
    verification: TurnVerification,
    call: dict[str, str],
    cwd: Path,
    snapshots: SnapshotStore | None = None,
) -> str:
    async def run() -> str:
        return await asyncio.to_thread(
            execute_tool, call["name"], call["arguments"], context=ToolContext(cwd=cwd)
        )

    return await verification.execute(call, run, cwd, snapshots)


async def _read(verification: TurnVerification, task_id: str, cwd: Path, wait: int = 30) -> str:
    arguments = json.dumps({"task_id": task_id, "wait": wait})
    return await _call(verification, {"name": "check_background_task", "arguments": arguments}, cwd)


@pytest.mark.parametrize(
    ("script", "prefix", "extra", "outcome"),
    [
        ("", "", {}, "passed"),
        ("raise SystemExit(3)", "", {}, "failed"),
        ("", "cd . && ", {}, "passed"),
        ("raise SystemExit(3)", "cd . && ", {}, "inconclusive"),
        ("", "true; ", {}, "inconclusive"),
        ("import time; time.sleep(60)", "", {"timeout": 1}, "inconclusive"),
    ],
)
async def test_background_check_counts_once_its_result_is_read(
    tmp_path: Path, script: str, prefix: str, extra: dict[str, object], outcome: str
) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    task_id = await _launch(
        verification, _background(tmp_path, script, prefix=prefix, **extra), tmp_path
    )
    # Starting a check proves nothing yet, and the reminder points at the task to read.
    assert verification.outcome == "unverified"
    assert task_id in (await verification.reminder() or "")

    await _read(verification, task_id, tmp_path)
    assert verification.outcome == outcome
    assert not verification.needs_check
    reminder = await verification.reminder()
    assert reminder is None if outcome == "passed" else outcome in (reminder or "")


async def test_background_check_still_running_does_not_count(tmp_path: Path) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    call = _background(tmp_path, "import time; time.sleep(60)")
    task_id = await _launch(verification, call, tmp_path)
    try:
        assert "status: running" in await _read(verification, task_id, tmp_path, wait=0)
        assert verification.needs_check
        assert task_id in (await verification.reminder() or "")
        # Clients that cannot run commands cannot act on it.
        assert await verification.reminder(can_run_shell=False) is None
    finally:
        stop_background_tasks()
    # A stopped check proves nothing, so the general reminder is back.
    assert "status: stopped" in await _read(verification, task_id, tmp_path)
    assert verification.needs_check
    assert "without a subsequent check" in (await verification.reminder() or "")


async def test_stopping_the_wait_keeps_the_background_check(tmp_path: Path) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    call = _background(tmp_path, "import time; time.sleep(60)")
    task_id = await _launch(verification, call, tmp_path)
    try:
        arguments = json.dumps({"task_id": task_id, "wait": 30})
        stopped = {"name": "check_background_task", "arguments": arguments}

        async def stop() -> str:
            return ToolStopped("Error: the user stopped the wait")

        await verification.execute(stopped, stop, tmp_path, None)
        assert task_id in (await verification.reminder() or "")
    finally:
        stop_background_tasks()


@pytest.mark.parametrize("code", [0, 3])
async def test_edit_after_the_launch_makes_a_background_check_stale(
    tmp_path: Path, code: int
) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    call = _background(tmp_path, f"raise SystemExit({code})")
    task_id = await _launch(verification, call, tmp_path)
    edit = {
        "name": "write_file",
        "arguments": json.dumps({"path": "app.py", "content": "x = 1\n"}),
    }
    await _call(verification, edit, tmp_path)
    assert "without a subsequent check" in (await verification.reminder() or "")

    await _read(verification, task_id, tmp_path)
    assert verification.needs_check
    assert verification.outcome == "unverified"


async def test_shell_change_after_the_launch_makes_a_background_check_stale(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    snapshots = SnapshotStore(tmp_path.parent / f"{tmp_path.name}-store", tmp_path)
    verification = TurnVerification(needs_check=True, outcome="unverified")
    task_id = await _launch(verification, _background(tmp_path, ""), tmp_path)

    # Neither a read nor the log that a running check writes changes what it covers.
    await _call(verification, _shell("echo ok > test.log; tail test.log"), tmp_path, snapshots)
    assert task_id in (await verification.reminder() or "")
    await _call(verification, _shell("echo 1 > data.py"), tmp_path, snapshots)
    await _read(verification, task_id, tmp_path)
    assert verification.needs_check


async def test_forgotten_background_check_asks_for_a_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    task_id = await _launch(verification, _background(tmp_path, ""), tmp_path)
    monkeypatch.setattr("drove.tools._background_tasks", {})
    # Before the model asks for it in vain, too.
    assert "without a subsequent check" in (await verification.reminder() or "")
    assert "not found" in await _read(verification, task_id, tmp_path)
    assert "without a subsequent check" in (await verification.reminder() or "")


async def test_check_that_changes_files_makes_a_background_check_stale(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    snapshots = SnapshotStore(tmp_path.parent / f"{tmp_path.name}-store", tmp_path)
    verification = TurnVerification(needs_check=True, outcome="unverified")
    task_id = await _launch(verification, _background(tmp_path, ""), tmp_path)
    command = "echo 'x = 2' > app.py && git diff --check"
    await _call(verification, _shell(command), tmp_path, snapshots)
    assert verification.background[task_id].stale
    # The foreground check itself ran after the change, so nothing else is needed.
    assert verification.outcome == "passed" and await verification.reminder() is None


@pytest.mark.parametrize("failed_in_background", [True, False])
async def test_a_pass_does_not_hide_a_failure_that_came_after_its_start(
    tmp_path: Path, failed_in_background: bool
) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    passing = await _launch(verification, _background(tmp_path, ""), tmp_path)
    if failed_in_background:
        (tmp_path / "other").mkdir()
        call = _background(tmp_path / "other", "raise SystemExit(3)")
        await _read(verification, await _launch(verification, call, tmp_path), tmp_path)
    else:
        await _run(verification, "ruff check .", tmp_path, 1)
    assert verification.outcome == "failed"
    await _read(verification, passing, tmp_path)
    assert "failed" in (await verification.reminder() or "")

    # One started after the failure does settle it.
    rerun = await _launch(verification, _background(tmp_path, ""), tmp_path)
    assert rerun in (await verification.reminder() or "")
    await _read(verification, rerun, tmp_path)
    assert await verification.reminder() is None


async def test_unread_background_check_is_named_after_another_check_passed(tmp_path: Path) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    await _run(verification, "git diff --check", tmp_path)
    task_id = await _launch(verification, _background(tmp_path, "raise SystemExit(3)"), tmp_path)
    assert task_id in (await verification.reminder() or "")
    await _read(verification, task_id, tmp_path)
    assert "failed" in (await verification.reminder() or "")


async def test_unread_background_check_without_changes_sends_no_reminder(tmp_path: Path) -> None:
    verification = TurnVerification()
    await _launch(verification, _background(tmp_path, ""), tmp_path)
    assert await verification.reminder() is None


@pytest.mark.parametrize(
    ("command", "tracked"),
    [
        ("tsc --noEmit --watch", False),
        ("tsc -w", False),
        ("npm run build -- --watch", False),
        ("jest --watchAll", False),
        ("jest --watchAll=false", True),
        ("npm test -w packages/app", True),
    ],
)
async def test_a_watcher_is_not_waited_for(tmp_path: Path, command: str, tracked: bool) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")

    async def started() -> str:
        return "Started background task with ID: abc12345"

    await verification.execute(_shell(command), started, tmp_path, None)
    assert bool(verification.background) is tracked
