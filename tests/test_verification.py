"""Unit tests for TurnVerification."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from drove.checks import read_check_script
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


async def test_handoff_status_cannot_verify_edits_after_the_check(tmp_path: Path) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    call = {
        "name": "shell_execute",
        "arguments": json.dumps({"command": "pytest", "terminal": "handoff"}),
    }

    async def handoff() -> str:
        # A user can edit at the prompt after pytest exits, before returning control.
        (tmp_path / "app.py").write_text("x = 2\n")
        return "Private terminal returned.\nReturn code: 0"

    await verification.execute(call, handoff, tmp_path, snapshots=None)
    assert verification.outcome == "unverified"
    assert verification.needs_check
    assert await verification.reminder() is not None

    async def reuse() -> str:
        return "ok\nReturn code: 0"

    call["arguments"] = json.dumps({"command": "pytest", "terminal": "reuse"})
    await verification.execute(call, reuse, tmp_path, snapshots=None)
    assert verification.outcome == "passed"
    assert await verification.reminder() is None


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
        "pytest -q &> out.log",  # sh runs this in the background, so it always succeeds.
        "(cd src; pytest -q)",
        "pytest -q $(ls tests) && ls | cat",
        "cat <<<x\npytest -q\nx",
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
        "pytest -q > out.log 2>&1",
        "pytest -q # it's quick; really",
        "# it's quick\npytest -q;",
        "pytest -q $(ls tests | head -1)",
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
        "cat > run.sh <<\\EOF\npytest -q\nEOF",
        "cat > run.sh <<-EOF\n\tpytest -q\n\tEOF",
    ],
)
async def test_naming_a_check_does_not_run_it(tmp_path: Path, command: str) -> None:
    verification = TurnVerification(needs_check=True, outcome="unverified")
    await _run(verification, command, tmp_path)
    assert verification.outcome == "unverified"
    assert verification.needs_check


@pytest.mark.parametrize("lint_first", [False, True])
async def test_failure_survives_unrelated_checks_and_edits(tmp_path, lint_first):
    verification = TurnVerification(needs_check=True)
    if lint_first:
        await _run(verification, "ruff check .", tmp_path)
    await _run(verification, "pytest -q", tmp_path, 1)
    if not lint_first:
        await _run(verification, "ruff check .", tmp_path)
    assert verification.outcome == "failed"
    assert "1 failed" in await verification.reminder()
    assert await verification.reminder(can_run_shell=False) is None
    assert verification.warning()

    async def success():
        return "ok"

    await verification.execute(
        {"name": "edit_file", "arguments": '{"path":"app.py"}'}, success, tmp_path, None
    )
    assert verification.outcome == "unverified"
    await _run(verification, "pytest -q", tmp_path / "other")
    assert verification.outcome == "failed"
    assert verification.unresolved() == [{"id": "", "outcome": "failed", "stale": True}]
    await _run(verification, "  pytest -q\n", tmp_path)
    assert verification.outcome == "passed"
    assert not verification.unresolved()
    assert not verification.warning()


async def test_check_key_resolves_workdir_and_retains_inconclusive_results(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "pkg", target_is_directory=True)
    verification = TurnVerification(needs_check=True)

    async def timeout():
        return ToolFailure("Error: command timed out after 5 seconds")

    async def success():
        return "ok"

    def check(directory):
        return {
            "name": "shell_execute",
            "id": "test1",
            "arguments": json.dumps({"command": "pytest", "workdir": directory}),
        }

    await verification.execute(check("pkg"), timeout, tmp_path, None)
    await verification.execute(check("."), success, tmp_path, None)
    assert verification.outcome == "inconclusive"
    assert verification.unresolved() == [{"id": "test1", "outcome": "inconclusive", "stale": False}]
    await verification.execute(check("alias"), success, tmp_path, None)
    assert verification.outcome == "passed"


async def test_terminal_check_needs_a_matching_known_terminal_directory(tmp_path):
    verification = TurnVerification(needs_check=True)
    call = {"name": "shell_execute", "arguments": '{"command":"pytest","terminal":"reuse"}'}

    async def fail():
        return ToolFailure("error\nReturn code: 1")

    async def success():
        return "ok"

    await verification.execute(call, fail, tmp_path, None)
    await _run(verification, "pytest", tmp_path)
    assert verification.outcome == "failed"
    await verification.execute(call, success, tmp_path, None)
    assert verification.outcome == "passed"
    unavailable = Path("(unavailable)")
    await verification.execute(call, fail, unavailable, None)
    await verification.execute(call, success, unavailable, None)
    assert verification.outcome == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [126, 127])
async def test_command_that_cannot_start_is_not_a_check(tmp_path: Path, code: int) -> None:
    verification = TurnVerification(needs_check=True)

    async def check(command: str, result: str) -> None:
        async def run() -> str:
            return result

        call = {"name": "shell_execute", "arguments": json.dumps({"command": command})}
        await verification.execute(call, run, tmp_path, snapshots=None)

    await check("pytest -q", ToolFailure(f"pytest: not found\nReturn code: {code}"))
    assert verification.needs_check and verification.outcome == "unverified"
    assert verification.unresolved() == []
    await check("python -m pytest -q", "1 passed\nReturn code: 0")
    assert verification.outcome == "passed"
    assert await verification.reminder() is None


async def test_reminder_names_the_checks_to_rerun(tmp_path: Path) -> None:
    verification = TurnVerification(needs_check=True)
    other = tmp_path / "sub"

    async def check(code: int, **args: str) -> None:
        async def run() -> str:
            text = f"output\nReturn code: {code}"
            return ToolFailure(text) if code else text

        call = {"id": "c", "name": "shell_execute", "arguments": json.dumps(args)}
        await verification.execute(call, run, tmp_path, snapshots=None)

    await check(0, command="pytest -q | tail -5")
    await check(1, command="pytest -q", workdir="sub")
    await check(1, command="pytest  -q", terminal="reuse")
    await check(0, command="ruff check .")
    reminder = await verification.reminder()
    assert reminder is not None
    assert reminder.splitlines()[1:] == [
        f"- failed: pytest -q (in {other})",
        f"- failed: pytest -q (interactive shell in {tmp_path})",
        "- inconclusive: pytest -q",
    ]
    # The notice and saved progress must not repeat commands or paths.
    shown = f"{verification.warning()} {verification.unresolved()}"
    assert "pytest" not in shown and str(tmp_path) not in shown


async def test_reminder_limits_the_commands_it_repeats(tmp_path: Path) -> None:
    verification = TurnVerification(needs_check=True)
    for number in range(7):
        await _run(verification, f"pytest -k '\udc80{number}{'x' * 400}'", tmp_path, 1)
    reminder = await verification.reminder()
    assert reminder is not None
    lines = reminder.splitlines()
    assert len(lines) == 7 and lines[-1] == "- and 2 more"
    assert max(map(len, lines[1:])) < 200
    reminder.encode()  # A request cannot carry the half character from the arguments.


async def test_reminder_keeps_commands_exact_on_one_line(tmp_path: Path) -> None:
    verification = TurnVerification(needs_check=True)
    commands = [
        "pytest -q \\\n  test_a.py",
        "f() {\n  cd src; }; f && pytest -q",
        "pytest  -k 'é  b'",
    ]
    for command in commands:
        await _run(verification, command, tmp_path, 1)
    odd = tmp_path / "a\n- passed: pytest" / ("d" * 200)

    async def run() -> str:
        return ToolFailure("output\nReturn code: 1")

    arguments = json.dumps({"command": "pytest", "workdir": str(odd)})
    call = {"id": "c", "name": "shell_execute", "arguments": arguments}
    await verification.execute(call, run, tmp_path, snapshots=None)
    reminder = await verification.reminder()
    assert reminder is not None
    lines = [line.split(": ", 1)[1] for line in reminder.splitlines()[1:]]
    # Drove can't tell where the function leaves the shell, so it names that whole script.
    continued, spaced, elsewhere, unclear = lines
    assert [continued, spaced] == ["pytest -q test_a.py", "pytest -k 'é  b'"]
    assert json.loads(unclear) == commands[1]
    assert elsewhere.startswith("pytest (in …ddd")
    assert max(map(len, lines)) < 200


@pytest.fixture
def project(tmp_path: Path) -> Path:
    for folder in ("sub", "tests/unit", "build", "real/deep"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "real" / "deep")
    for name in ("test_a.py", "check_a.py", "unit/test_c.py", "../build/test_b.py"):
        (tmp_path / "tests" / name).write_text("")
    return tmp_path


async def _unresolved_after(project: Path, *steps: tuple[str, int]) -> list[str]:
    verification = TurnVerification(needs_check=True)
    for command, code in steps:
        await _run(verification, command, project, code)
    reminder = await verification.reminder()
    assert bool(reminder) == bool(verification.unresolved())
    assert reminder is not None or verification.outcome == "passed"
    return [line.removeprefix("- ") for line in (reminder or "").splitlines()[1:]]


@pytest.mark.parametrize(
    "steps",
    [
        # The same check, written differently.
        [("pytest -q 2>&1 | tail -20", 0), ("pytest -q", 0)],
        [("set -o pipefail; pytest -q | tail -5", 0), ("pytest -q", 0)],
        [("python - <<'EOF'\nx = 1\nEOF\npytest -q", 0), ("pytest -q", 0)],
        [("pytest -q", 1), ("pytest  -q 2>&1", 0)],
        [("pytest -q", 1), ("pytest -q > 'my log'/$(date +%s).txt 2>&1 # again", 0)],
        [("pytest -q \\\n  2>&1 \\\n  | tail -20", 0), ("pytest -q", 0)],
        [("pytest -q", 1), ("pytest \\\n  -q \\\n  && ruff check .", 0)],
        [("(cd sub && pytest -q 2>&1 | tail -5)", 0), ("cd sub && pytest -q", 0)],
        [
            ("cd sub && mypy . | tail; cd - && pytest | tail", 0),
            ("cd sub && mypy .", 0),
            ("pytest", 0),
        ],
        [('cd "$(git rev-parse)" && pytest | tail', 0), ('cd "$(git rev-parse)" && pytest', 0)],
        [
            ("export $(cat .env | xargs) && pytest | tail", 0),
            ("export $(cat .env | xargs) && pytest", 0),
        ],
        [("{ cd sub; go test ./... | tail; }; ls", 0), ("cd sub && go test ./...", 0)],
        [("cd sub && pytest -q | tail", 0), ("cd sub && pytest -q", 0)],
        [(". .venv/bin/activate && pytest | tail", 0), (". .venv/bin/activate && pytest", 0)],
        # As part of a chain that succeeds.
        [("pytest -q", 1), ("ruff check . && pytest -q", 0)],
        [("pytest -q", 1), ("pytest -q && git add -A && git commit -m 'a > b'", 0)],
        [("pytest -q", 1), ("pytest -q && ruff format . && pytest -q", 0)],
        [("pytest -q", 1), ("(cd sub && export A=1 && go test ./...) && pytest -q", 0)],
        [("pytest -q", 1), ("pytest -q && ruff format --check . 2>&1 && ls 2>/dev/null", 0)],
        [("python test_repro.py", 1), ("python test_repro.py && rm -f test_repro.py", 0)],
        [("pytest -q", 1), ("PATH=/other ./build.sh && pytest -q", 0)],
        [("go test ./...", 1), ("go test ./... && go vet ./... && gofmt -l .", 0)],
        # A variable that the check cannot see, and a function that changes nothing.
        [("rc=0; mypy . || rc=1; pytest || rc=1; exit $rc", 0), ("mypy .", 0), ("pytest", 0)],
        [("START=$(date +%s); pytest -q; echo $START", 0), ("pytest -q", 0)],
        [("say() { echo $1; }\nsay tests\npytest -q | tail", 0), ("pytest -q", 0)],
        [("case a in a) ls;; esac; pytest -q", 0), ("pytest -q", 0)],
        [("case a in a) ls;; esac; mypy .", 0), ("mypy .", 0)],
        [("ruff check --fix .", 1), ("ruff check --fix . 2>&1", 0)],
        # Each part of a chain that failed.
        [("ruff check . && pytest -q", 1), ("ruff check .", 0), ("pytest -q", 0)],
        [("cd sub && pytest && cd .. && mypy .", 1), ("cd sub && pytest", 0), ("mypy .", 0)],
        # The identical script, whatever it does.
        [("pytest - <<'EOF'\na\nEOF", 1), ("pytest - <<'EOF'\na\nEOF", 0)],
        [("pytest -q && ruff format .", 1), ("pytest -q && ruff format .", 0)],
        # Edits set aside with git stash and restored, or given up.
        [("pytest -q", 1), ("git stash", 0), ("git stash pop", 0), ("pytest -q", 0)],
        [("pytest -q", 1), ("git stash -u && git stash drop && pytest -q", 0)],
        # A full pytest run after part of it.
        [("pytest tests/test_a.py::test_x -x", 1), ("pytest -q", 0)],
        [("pytest -q tests -k foo", 1), ("ruff check . && pytest", 0)],
        [("pytest -q", 1), ("pytest -v --tb=short", 0)],
        # Or a run of the folder or file that holds it.
        [("pytest tests/test_a.py::test_x -xvs", 1), ("pytest tests/ -q --tb short", 0)],
        [("pytest tests/unit tests/test_a.py --maxfail=1", 1), ("pytest tests", 0)],
        [("pytest tests/test_a.py -k foo", 1), ("pytest tests/test_a.py", 0)],
    ],
)
async def test_passing_rerun_settles_the_check(project: Path, steps: list[tuple[str, int]]) -> None:
    assert await _unresolved_after(project, *steps[:-1])
    assert await _unresolved_after(project, *steps) == []


@pytest.mark.parametrize(
    ("first", "then"),
    [
        # The status may belong to another command, or the check to another place.
        ("pytest -q", "pytest -q | tail"),
        ("pytest -q", "pytest -q; echo done"),
        ("pytest -q", "cd sub && pytest -q"),
        ("pytest -q", "(cd sub && pytest -q)"),
        ("pytest -q", "cd - && pytest -q"),
        ("cd real && pytest", "cd link && cd .. && pytest"),
        ("pytest -k 'a  b'", "pytest -k 'a b'"),
        ("pytest - <<'EOF'\na\nEOF", "pytest - <<'EOF'\nb\nEOF"),
        # Another environment.
        ("pytest -q", "export SKIP=1 && pytest -q"),
        ("pytest -q", "PATH=/other && pytest -q"),
        ("pytest -q", "ulimit -n 4096 && pytest -q"),
        ("case x in x) cd sub;; esac; pytest -q", "pytest -q"),
        ("(case x in x) cd sub;; esac; mypy .)", "mypy ."),
        ("case x in a) ls;; x) cd sub;; esac; pytest -q", "pytest -q"),
        ("( (case x in x) cd sub;; a) ls;; esac; mypy .; ls) )", "mypy ."),
        ("cd sub & pytest -q", "cd sub && pytest -q"),
        ("cd sub && ls & pytest -q", "cd sub && pytest -q"),
        ("cd sub && (ls; ls) & pytest -q", "cd sub && pytest -q"),
        ("cd sub | cat; pytest -q", "cd sub && pytest -q"),
        ("ls | cd sub; pytest -q", "cd sub && pytest -q"),
        ("{ cd sub; ls; } | cat; pytest -q", "cd sub && pytest -q"),
        ("A=1; export A; pytest -q", "A=2 && export A && pytest -q"),
        ("eval 'export A=1' && pytest -q", "eval 'export A=1' && A=2 && pytest -q"),
        ("export A=1 && pytest -q", "export A=1 && A=2 && pytest -q"),
        ("cd sub && . ./env && cd .. && mypy .", ". ./env && cd .. && mypy ."),
        ("cd sub && . ./env && cd /tmp && mypy .", ". ./env && cd /tmp && mypy ."),
        ("pytest -q", "export SKIP=$(cat .env | head -1) && pytest -q"),
        ("pytest -q", "cd $(find . -name sub | head -1) && pytest -q"),
        ("cd sub || export A=1; mypy .", "cd sub && export A=1 && mypy ."),
        ("ruff check $FILES", "FILES=$(git diff --name-only -- '*.py') && ruff check $FILES"),
        ("pytest -q", "source other/bin/activate && pytest -q"),
        # The files changed after the check passed.
        ("pytest -q", "git stash && pytest -q && git stash pop"),
        ("pytest -q", "git stash push -u && pytest -q"),
        ("pytest -q", "pytest -q && echo x > app.py"),
        ("pytest -q", "pytest -q && rm app.py"),
        ("python test_a.py", "python test_a.py && ruff format . && rm test_a.py"),
        ("pytest -q", "pytest -q && ruff check --fix ."),
        # Not a full pytest run, or one that would not collect the earlier tests.
        ("pytest -q", "pytest tests/test_a.py"),
        ("pytest tests/test_a.py", "pytest -k b"),
        ("pytest tests/test_a.py", "pytest --lf"),
        ("pytest -q", "pytest tests"),
        ("pytest -k foo", "pytest tests"),
        ("pytest tests/test_a.py", "pytest tests/unit"),
        ("pytest tests/test_a.py", "pytest tests/unit/test_c.py"),
        ("pytest tests/unit/test_c.py", "pytest tests/test_a.py"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py::test_x"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py tests/unit/test_c.py"),
        ("pytest tests/test_a.py", "pytest -s"),
        ("pytest tests/test_a.py", "uv run pytest"),
        ("pytest tests/test_a.py", "cd sub && pytest"),
        ("pytest -m slow", "pytest"),
        ("cd sub && pytest ../tests/test_a.py", "cd sub && pytest"),
        ("pytest tests/check_a.py", "pytest"),
        ("pytest build/test_b.py", "pytest"),
        ("pytest tests/test_deleted.py", "pytest"),
    ],
)
async def test_other_passes_leave_the_failure(project: Path, first: str, then: str) -> None:
    before = await _unresolved_after(project, (first, 1))
    assert before[0] in await _unresolved_after(project, (first, 1), (then, 0))


@pytest.mark.parametrize(
    ("name", "text", "covered"),
    [
        ("pytest.ini", "[pytest]\ntestpaths = tests\n", True),
        ("setup.cfg", "[tool:pytest]\ntestpaths =\n    sub\n    tests\n", True),
        ("pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["sub", "tests"]\n', True),
        ("pyproject.toml", '[tool.pytest.ini_options]\ntestpaths = ["sub"]\n', False),
        ("pytest.ini", "[pytest]\ntestpaths =\n    sub\n    # tests\n", False),
        ("pytest.toml", '[pytest]\ntestpaths = [\n  "sub",  # not "tests"\n]\n', False),
        ("pyproject.toml", '[tool.other]\ntestpaths = ["sub"]\n', True),
        ("pyproject.toml", "not toml", False),
        ("tox.ini", "[pytest]\naddopts = --ignore=tests/unit/test_c.py\n", False),
        ("pytest.ini", "[pytest]\naddopts = -q sub\n", False),
        ("pytest.ini", "[pytest]\naddopts = --cov=sub --cov sub --color=yes -m 'not x'\n", True),
        ("pytest.ini", "[pytest]\ntestpaths = te*/unit\n", True),
        ("pytest.ini", "[pytest]\npython_files = test_*.py check_*.py\n", True),
        ("pytest.ini", "[pytest]\nnorecursedirs = tests\n", False),
        ("tests/pytest.ini", "[pytest]\n", False),
        ("tests/unit/conftest.py", 'collect_ignore = ["test_c.py"]\n', False),
        ("pytest.ini", "[pytest]\npython_files = check_*.py\n", False),
        ("tests/conftest.py", 'collect_ignore = ["unit"]\n', False),
    ],
)
async def test_pytest_settings_decide_what_a_full_run_covers(
    project: Path, name: str, text: str, covered: bool
) -> None:
    (project / name).write_text(text)
    left = await _unresolved_after(project, ("pytest tests/unit/test_c.py", 1), ("pytest", 0))
    assert left == ([] if covered else ["failed: pytest tests/unit/test_c.py"])


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("pytest.ini", "[pytest]\naddopts = -k 'not slow'\n"),
        ("tests/conftest.py", "def pytest_configure(config):\n    config.getoption('-k')\n"),
        ("tests/unit/conftest.py", "import sys\nSLOW = 'slow' in str(sys.argv)\n"),
    ],
)
async def test_full_run_must_not_treat_a_filtered_test_differently(
    project: Path, name: str, text: str
) -> None:
    steps = ("pytest -k slow", 1), ("pytest", 0)
    assert await _unresolved_after(project, *steps) == []
    (project / name).write_text(text)
    assert await _unresolved_after(project, *steps) == ["failed: pytest -k slow"]


async def test_full_run_uses_only_the_settings_pytest_reads(project: Path) -> None:
    (project / "pyproject.toml").write_text("[tool.other]\n")
    (project / "tox.ini").write_text("[pytest]\ntestpaths = sub\naddopts = --ignore=x\n")
    part = ("pytest tests/test_a.py", 1), ("pytest", 0)
    assert await _unresolved_after(project, *part) == ["failed: pytest tests/test_a.py"]
    assert await _unresolved_after(project, ("pytest -q", 1), ("pytest -v", 0)) == []
    # testpaths applies only where the settings are.
    (project / "tox.ini").write_text("[pytest]\ntestpaths = sub\n")
    inside = ("cd tests && pytest test_a.py", 1), ("cd tests && pytest", 0)
    assert await _unresolved_after(project, *inside) == []


async def test_a_run_of_a_folder_uses_the_settings_above_it(project: Path) -> None:
    steps = ("pytest tests/unit/test_c.py", 1), ("pytest tests", 0)
    (project / "pytest.ini").write_text("[pytest]\ntestpaths = sub\naddopts = -q sub\n")
    assert await _unresolved_after(project, *steps) == []
    (project / "pytest.ini").write_text("[pytest]\nnorecursedirs = unit\n")
    assert await _unresolved_after(project, *steps) == ["failed: pytest tests/unit/test_c.py"]


async def test_full_run_reads_every_conftest_above_the_earlier_tests(project: Path) -> None:
    deep = project / "tests/unit/more/deep"
    deep.mkdir(parents=True)
    (deep / "test_d.py").write_text("")
    steps = ("pytest tests/unit/more/deep/test_d.py", 1), ("pytest", 0)
    assert await _unresolved_after(project, *steps) == []
    (deep / "conftest.py").write_text('collect_ignore = ["test_d.py"]\n')
    assert len(await _unresolved_after(project, *steps)) == 1


@pytest.mark.parametrize(
    ("command", "code", "output"),
    [
        ("pytest tests/test_a.py", 5, "1 deselected in 0.01s"),
        ("pytest tests/test_a.py | tail", 0, "===== 1 deselected in 0.01s ====="),
        ("pytest tests/test_a.py | tail", 0, "no tests ran in 0.01s"),
    ],
)
async def test_full_run_does_not_cover_a_run_that_selected_no_tests(
    project: Path, command: str, code: int, output: str
) -> None:
    verification = TurnVerification(needs_check=True)

    async def run() -> str:
        text = f"STDOUT:\n{output}\n\nReturn code: {code}"
        return ToolFailure(text) if code else text

    call = {"name": "shell_execute", "arguments": json.dumps({"command": command})}
    await verification.execute(call, run, project, snapshots=None)
    await _run(verification, "pytest", project)
    assert len(verification.unresolved()) == 1


async def test_stashing_edits_does_not_settle_their_failure(project: Path) -> None:
    before = [("pytest -q", 1), ("git stash", 0), ("pytest -q", 0)]
    assert await _unresolved_after(project, *before) == ["failed: pytest -q"]
    assert await _unresolved_after(project, *before, ("git stash pop", 0)) == ["failed: pytest -q"]

    verification = TurnVerification(needs_check=True)
    await _run(verification, "pytest -q", project, 1)

    async def nothing_to_stash() -> str:
        return "No local changes to save\nReturn code: 0"

    async def denied() -> str:
        return ToolFailure("Error: permission denied")

    call = {"name": "shell_execute", "arguments": '{"command": "git stash"}'}
    await verification.execute(call, nothing_to_stash, project, snapshots=None)
    await verification.execute(call, denied, project, snapshots=None)
    await _run(verification, "pytest -q", project)
    assert verification.outcome == "passed"

    async def stashed_then_nothing_left() -> str:
        return "Saved working directory and index state\nNo local changes to save\nReturn code: 0"

    await _run(verification, "pytest -q", project, 1)
    call["arguments"] = json.dumps({"command": "git stash && git stash -u"})
    await verification.execute(call, stashed_then_nothing_left, project, snapshots=None)
    await _run(verification, "pytest -q", project)
    assert verification.outcome == "failed"
    await _run(verification, "git stash pop", project)

    # The stash can stay in place after a check in the same command, until a new edit.
    await _run(verification, "pytest -q", project, 1)
    await _run(verification, "git stash && pytest -q", project)
    await _run(verification, "pytest -q", project)
    assert verification.outcome == "failed"

    async def edited() -> str:
        return "Edited app.py"

    edit = {"name": "edit_file", "arguments": '{"path": "app.py"}'}
    await verification.execute(edit, edited, project, snapshots=None)
    await _run(verification, "pytest -q", project)
    assert verification.outcome == "passed"


@pytest.mark.parametrize(
    "script",
    [
        "for d in sub real; do (cd $d && pytest -q); done",
        "for d in sub real; do\n  cd $d\n  pytest -q\ndone",
        "for t in tests sub; do\n  pytest -q $t\ndone",
        "if [ -f .env ]; then export A=1; fi; pytest -q",
        "go() { cd sub; }; go; pytest -q",
    ],
)
async def test_check_after_a_conditional_change_is_named_by_its_script(
    project: Path, script: str
) -> None:
    left = await _unresolved_after(project, (script, 0), ("pytest -q", 0))
    assert left == [f"inconclusive: {json.dumps(script) if chr(10) in script else script}"]


@pytest.mark.parametrize(
    ("command", "code", "output"),
    [
        ("python9 -m pytest -q 2>&1 | tail -3", 0, "/bin/sh: 1: python9: not found"),
        ("pytest -q 2>&1 | tail -3", 0, "bash: line 1: pytest: command not found"),
        ("source .venv/bin/activate && pytest -q", 127, "/bin/sh: 1: source: not found"),
        ("pytest -k (a or b)", 2, '/bin/sh: 1: Syntax error: "(" unexpected'),
        ("pytest -k (a or b)", 2, "bash: -c: line 1: syntax error near unexpected token `('"),
        ("python3 -m pytest -q", 1, "/usr/bin/python3: No module named pytest"),
        ("uv run mypy .", 2, "error: Failed to spawn: `mypy`"),
        ("cd gone; pytest -q", 0, "/bin/sh: 1: cd: can't cd to gone"),
        ("pytest test/a.py -q", 4, "ERROR: file or directory not found: test/a.py"),
        ("pytest test/a.py -q | tail", 0, "ERROR: file or directory not found: test/a.py"),
    ],
)
async def test_check_that_never_ran_is_not_recorded(
    project: Path, command: str, code: int, output: str
) -> None:
    verification = TurnVerification(needs_check=True)

    async def run() -> str:
        text = f"{output}\n\nReturn code: {code}"
        return ToolFailure(text) if code else text

    call = {"name": "shell_execute", "arguments": json.dumps({"command": command})}
    await verification.execute(call, run, project, snapshots=None)
    assert verification.needs_check and verification.unresolved() == []
    # The same words from another command, such as a test's own output, change nothing.
    call["arguments"] = json.dumps({"command": "ruff check . | tail"})
    await verification.execute(call, run, project, snapshots=None)
    assert bool(verification.unresolved()) == ("yntax error" not in output)


def test_long_commands_are_read_in_linear_time(project: Path) -> None:
    pairs = ",".join(f"key{n}=value{n}" for n in range(5000))
    for command in (
        f"LABELS={pairs} ./deploy.sh && npm test",
        "cd /a;pytest;" * 5000,
        "pytest;x;" * 5000,
        f"npm test{' ' * 50_000}x && A={'b=' * 25_000} run",
        "pytest " + "(" * 50_000,
    ):
        call = {"name": "shell_execute", "arguments": json.dumps({"command": command})}
        started = time.monotonic()
        read_check_script(call, project, stashed=False)
        assert time.monotonic() - started < 2


async def test_unclear_results_name_each_check_and_keep_a_failure(project: Path) -> None:
    """The reminder has to name commands whose own pass clears them."""
    script = "source env && cd sub && pytest -q 2>&1; ruff check . | tail"
    assert await _unresolved_after(
        project, ("cd sub && pytest", 1), ("cd sub && pytest; ls", 0)
    ) == [f"inconclusive: pytest (in {project / 'sub'})"]
    assert await _unresolved_after(project, ("mypy .", 1), ("mypy . | tail", 0)) == [
        "failed: mypy ."
    ]
    assert await _unresolved_after(project, (script, 0)) == [
        "inconclusive: source env && cd sub && pytest -q",
        "inconclusive: source env && cd sub && ruff check .",
    ]
