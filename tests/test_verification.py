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
    verification = TurnVerification()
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
