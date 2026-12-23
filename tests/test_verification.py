"""Unit tests for TurnVerification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from drove.tools import ToolFailure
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


async def test_file_exists_does_not_verify_code_behavior(tmp_path, monkeypatch):
    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "recovery")
    verification = TurnVerification(
        needs_check=True, touched={tmp_path / "main.py"}, outcome="unverified"
    )
    await _run(verification, "test -f main.py", tmp_path)
    assert verification.outcome == "unverified"
    assert verification.needs_check


async def test_recovery_check_scope_is_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("DROVE_HARNESS_EXPERIMENTS", raising=False)
    verification = TurnVerification()
    await _run(verification, "test -d output", tmp_path)
    assert verification.outcome == "not_run"
    await _run(verification, "git diff --check", tmp_path)
    assert verification.outcome == "passed"


async def test_unrelated_state_check_or_denial_cannot_erase_a_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("DROVE_HARNESS_EXPERIMENTS", "recovery")
    verification = TurnVerification()
    await _run(verification, "pytest", tmp_path, 1)
    await _run(verification, "test -f unrelated", tmp_path)
    assert verification.outcome == "failed"
    call = {"name": "shell_execute", "arguments": '{"command":"pytest"}'}
    assert "denied" in verification.hint(call, "denied", can_run_shell=True)
    assert verification.outcome == "failed"
    assert verification.hint(call, "denied", can_run_shell=True) is None
    await _run(verification, "git diff --check", tmp_path)
    assert verification.outcome == "failed"
    await _run(verification, "ruff check .", tmp_path)
    assert verification.outcome == "failed"
    await _run(verification, "pytest", tmp_path)
    assert verification.outcome == "passed"
