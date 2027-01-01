"""Shell completion generation, detection, and install failure contracts."""

import contextlib
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import typer.completion
from typer.main import get_command
from typer.testing import CliRunner

from drove.cli import completions
from drove.cli.main import app

_SHELLS = completions._SHELLS


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def _no_real_home_writes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep tests from touching the real home directory.

    `_COMPLETION_DIRS` and `_SHELL_RC` bind `Path.home()` at import time, so
    patching `Path.home` alone would leave them pointing at the real home.
    """
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(
        completions,
        "_COMPLETION_DIRS",
        {
            "zsh": tmp_path / ".zfunc",
            "fish": tmp_path / ".config" / "fish" / "completions",
        },
    )
    monkeypatch.setattr(
        completions,
        "_SHELL_RC",
        {
            "zsh": tmp_path / ".zshrc",
            "bash": tmp_path / ".bashrc",
            "powershell": tmp_path / ".config" / "powershell" / "Microsoft.PowerShell_profile.ps1",
        },
    )


def test_guard_redirects_every_install_target(tmp_path: Path) -> None:
    """No completion script or shell rc path may resolve outside tmp_path."""
    targets = [completions._completion_path(shell) for shell in _SHELLS]
    targets += list(completions._SHELL_RC.values())
    assert set(completions._SHELL_RC) == {"zsh", "bash", "powershell"}
    for target in targets:
        assert target.is_relative_to(tmp_path), target


# --- shell detection -------------------------------------------------------


@pytest.mark.parametrize(
    ("shell_bin", "expected"),
    [
        ("/usr/bin/zsh", "zsh"),
        ("/usr/bin/bash", "bash"),
        ("/usr/bin/fish", "fish"),
        ("/usr/local/bin/MyZsh", "zsh"),  # case-insensitive name match
        ("/usr/bin/my-bash-thing", "bash"),  # substring fallback
        ("/usr/bin/tcsh", None),  # unsupported shell
        ("", None),  # unset SHELL
    ],
)
def test_detect_shell(
    monkeypatch: pytest.MonkeyPatch, shell_bin: str, expected: str | None
) -> None:
    monkeypatch.setenv("SHELL", shell_bin)
    assert completions._detect_shell() == expected


# --- script generation -----------------------------------------------------


_SCRIPT_MARKERS = {
    "bash": ("complete -o default -F _drove_completion drove", "complete_bash"),
    "zsh": ("#compdef drove", "compdef _drove_completion drove", "complete_zsh"),
    "fish": ("complete --command drove", "complete_fish"),
    "powershell": ("Register-ArgumentCompleter", "complete_powershell"),
}


def test_generate_script_returns_real_completion_source() -> None:
    """The real generator must produce each shell's own completion script."""
    assert set(_SCRIPT_MARKERS) == set(_SHELLS)
    for shell, markers in _SCRIPT_MARKERS.items():
        script = completions._generate_script(shell)
        for marker in markers:
            assert marker in script, f"{shell} script lacks {marker!r}"
        assert f"{shell}_complete" not in script
    assert completions._generate_script("zsh").startswith("#compdef drove\n")


def test_generate_script_delegates_to_typer_shell_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generation must go through Typer's shell_complete, not standalone click."""
    calls: list[tuple[str, str, str]] = []

    def fake_shell_complete(
        _cli: object,
        _ctx_args: object,
        prog_name: str,
        complete_var: str,
        instruction: str,
    ) -> int:
        calls.append((prog_name, complete_var, instruction))
        print(f"# generated for {instruction}")
        return 0

    monkeypatch.setattr(typer.completion, "shell_complete", fake_shell_complete)
    script = completions._generate_script("zsh")
    assert script == "# generated for source_zsh\n"
    assert calls == [("drove", "_DROVE_COMPLETE", "source_zsh")]


@pytest.mark.skipif(shutil.which("zsh") is None, reason="zsh is not installed")
@pytest.mark.parametrize(
    ("load", "expected"),
    [
        ("fpath=($PWD $fpath); autoload -Uz _drove; _drove", "completed drove models "),
        ("source ./_drove", "registered _drove_completion drove"),
    ],
    ids=["autoload", "source"],
)
def test_zsh_script_completes_on_first_autoload_and_registers_when_sourced(
    tmp_path: Path, load: str, expected: str
) -> None:
    """The first Tab autoloads the script, so that load must already complete."""
    (tmp_path / "_drove").write_text(completions._generate_script("zsh"))
    stub = tmp_path / "drove"
    stub.write_text("#!/bin/sh\necho \"print -r -- completed '$_TYPER_COMPLETE_ARGS'\"\n")
    stub.chmod(0o755)
    setup = (
        'compdef() { print -r -- registered "$@" }; '
        "path=($PWD $path); words=(drove models ''); CURRENT=3; "
    )

    result = subprocess.run(
        ["zsh", "-fc", setup + load],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.stderr == ""
    assert result.stdout == f"{expected}\n"


def test_generate_script_raises_when_shell_complete_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_shell_complete(*_args: object) -> int:
        print("boom", file=sys.stderr)
        return 1

    monkeypatch.setattr(typer.completion, "shell_complete", failing_shell_complete)
    with pytest.raises(RuntimeError, match="boom"):
        completions._generate_script("zsh")


@pytest.mark.parametrize(
    ("shell", "env"),
    [
        ("bash", {"COMP_WORDS": "drove ", "COMP_CWORD": "1"}),
        ("zsh", {"_TYPER_COMPLETE_ARGS": "drove "}),
        ("fish", {"_TYPER_COMPLETE_ARGS": "drove ", "_TYPER_COMPLETE_FISH_ACTION": "get-args"}),
        ("powershell", {"_TYPER_COMPLETE_ARGS": "drove ", "_TYPER_COMPLETE_WORD_TO_COMPLETE": ""}),
    ],
)
def test_generated_instruction_completes_subcommands(
    monkeypatch: pytest.MonkeyPatch,
    shell: str,
    env: dict[str, str],
) -> None:
    """The instruction embedded in each shell's script must work with Typer's runtime handler."""
    script = completions._generate_script(shell)
    match = re.search(r'_DROVE_COMPLETE\s*=\s*"?([a-z_]+)"?', script)
    assert match is not None
    instruction = match.group(1)

    for key, value in env.items():
        monkeypatch.setenv(key, value)
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        exit_code = typer.completion.shell_complete(
            get_command(app), {}, "drove", "_DROVE_COMPLETE", instruction
        )

    assert exit_code == 0, stderr.getvalue()
    assert "not supported" not in stderr.getvalue()
    assert "models" in stdout.getvalue()
    assert "completions" in stdout.getvalue()


def test_generate_script_rejects_unsupported_shell() -> None:
    with pytest.raises(ValueError, match="Unsupported shell"):
        completions._generate_script("tcsh")


# --- generate command ------------------------------------------------------


def test_generate_explicit_shell_prints_exact_script(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(completions, "_generate_script", lambda _: "# script\n")
    result = runner.invoke(app, ["completions", "generate", "bash"])
    assert result.exit_code == 0
    assert result.stdout == "# script\n"


def test_generate_defaults_to_zsh_when_shell_undetectable(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHELL", "/usr/bin/tcsh")
    generated: list[str] = []
    monkeypatch.setattr(
        completions, "_generate_script", lambda shell: generated.append(shell) or "# s\n"
    )
    result = runner.invoke(app, ["completions", "generate"])
    assert result.exit_code == 0
    assert generated == ["zsh"]
    assert "Detected shell" not in result.stderr


def test_generate_announces_detected_shell(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHELL", "/usr/bin/fish")
    monkeypatch.setattr(completions, "_generate_script", lambda _: "# s\n")
    result = runner.invoke(app, ["completions", "generate"])
    assert result.exit_code == 0
    assert "# Detected shell: fish" in result.stderr


def test_generate_failure_exits_with_error(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_: str) -> str:
        raise RuntimeError("nope")

    monkeypatch.setattr(completions, "_generate_script", boom)
    result = runner.invoke(app, ["completions", "generate", "bash"])
    assert result.exit_code == 1
    assert "Error:" in result.stderr and "nope" in result.stderr


# --- install command -------------------------------------------------------


def test_install_unknown_shell_lists_supported(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHELL", "/usr/bin/zsh")
    result = runner.invoke(app, ["completions", "install", "tcsh"])
    assert result.exit_code == 1
    assert "Error:" in result.stderr
    for shell in _SHELLS:
        assert shell in result.stderr


def test_install_without_shell_and_undetectable_exits(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHELL", "/usr/bin/tcsh")
    result = runner.invoke(app, ["completions", "install"])
    assert result.exit_code == 1
    assert "Could not detect current shell." in result.stderr


def test_install_dry_run_reports_detection(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHELL", "/usr/bin/zsh")
    monkeypatch.setattr(completions, "_generate_script", lambda _: "# s\n")
    result = runner.invoke(app, ["completions", "install", "--dry-run"])
    assert result.exit_code == 0
    assert "Detected shell: zsh" in result.stdout
    assert "Writing completion script" in result.stdout


def test_install_generation_failure_exits(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHELL", "/usr/bin/zsh")

    def boom(_: str) -> str:
        raise RuntimeError("kaboom")

    monkeypatch.setattr(completions, "_generate_script", boom)
    result = runner.invoke(app, ["completions", "install", "zsh"])
    assert result.exit_code == 1
    assert "Error:" in result.stderr and "kaboom" in result.stderr


def test_install_oserror_exits_with_retry_hint(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SHELL", "/usr/bin/zsh")
    monkeypatch.setattr(completions, "_generate_script", lambda _: "# s\n")
    dest = tmp_path / "completion" / "_drove"
    monkeypatch.setattr(completions, "_completion_path", lambda _: dest)
    monkeypatch.setattr(completions, "_SHELL_RC", {})
    real_write = Path.write_text

    def fail_write(self: Path, *args: object, **kwargs: object) -> int:
        if self == dest:
            raise OSError("read-only file system")
        return real_write(self, *args, **kwargs)  # type: ignore[arg-type,return-value]

    monkeypatch.setattr(Path, "write_text", fail_write)
    result = runner.invoke(app, ["completions", "install", "zsh"])
    assert result.exit_code == 1
    assert "Could not finish installing completions" in result.stderr
    assert "read-only file system" in result.stderr


# --- dry-run activation transcript -----------------------------------------


def test_dry_run_shows_missing_activation_lines(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rc = tmp_path / ".zshrc"
    monkeypatch.setattr(completions, "_generate_script", lambda _: "# s\n")
    monkeypatch.setattr(completions, "_completion_path", lambda _: tmp_path / "_drove")
    monkeypatch.setattr(completions, "_SHELL_RC", {"zsh": rc})
    result = runner.invoke(app, ["completions", "install", "zsh", "--dry-run"])
    assert result.exit_code == 0
    for line in completions._ACTIVATION["zsh"]:
        assert line in result.stdout
    assert not rc.exists()  # dry run must not write


def test_dry_run_reports_existing_activation(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rc = tmp_path / ".zshrc"
    rc.write_text("\n".join(completions._ACTIVATION["zsh"]) + "\n")
    monkeypatch.setattr(completions, "_generate_script", lambda _: "# s\n")
    monkeypatch.setattr(completions, "_completion_path", lambda _: tmp_path / "_drove")
    monkeypatch.setattr(completions, "_SHELL_RC", {"zsh": rc})
    result = runner.invoke(app, ["completions", "install", "zsh", "--dry-run"])
    assert result.exit_code == 0
    assert "Activation lines already present" in result.stdout


# --- install activation writing --------------------------------------------


def test_install_appends_missing_activation_once(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rc = tmp_path / ".zshrc"
    rc.write_text("# existing config\n")
    dest = tmp_path / "completion" / "_drove"
    monkeypatch.setattr(completions, "_generate_script", lambda _: "# s\n")
    monkeypatch.setattr(completions, "_completion_path", lambda _: dest)
    monkeypatch.setattr(completions, "_SHELL_RC", {"zsh": rc})
    result = runner.invoke(app, ["completions", "install", "zsh"])
    assert result.exit_code == 0
    content = rc.read_text()
    assert content.count("# drove shell completions") == 1
    for line in completions._ACTIVATION["zsh"]:
        assert content.count(line) == 1
    assert "# existing config" in content


# --- completion path mapping -----------------------------------------------


def test_completion_path_per_shell(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dirs = {"zsh": tmp_path / ".zfunc", "fish": tmp_path / "fish-completions"}
    monkeypatch.setattr(completions, "_COMPLETION_DIRS", dirs)
    expected = {
        "bash": tmp_path / ".bash_completions" / "drove",
        "zsh": tmp_path / ".zfunc" / "_drove",
        "fish": tmp_path / "fish-completions" / "drove.fish",
        "powershell": tmp_path / ".config" / "powershell" / "drove.ps1",
    }
    for shell, path in expected.items():
        assert completions._completion_path(shell) == path


# --- shells command ----------------------------------------------------------


def test_shells_marks_detected(runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/usr/bin/fish")
    result = runner.invoke(app, ["completions", "shells"])
    assert result.exit_code == 0
    assert "fish (detected)" in result.stdout
    for shell in _SHELLS:
        if shell != "fish":
            assert f"  {shell}\n" in result.stdout


# --- helper contracts ---------------------------------------------------------


def test_missing_activation_lines(tmp_path: Path) -> None:
    rc = tmp_path / "rc"
    lines = ["a", "b"]
    assert completions._missing_activation_lines(rc, lines) == lines  # missing file
    rc.write_text("a\n")
    assert completions._missing_activation_lines(rc, lines) == ["b"]


def test_append_activation_creates_parent(tmp_path: Path) -> None:
    rc = tmp_path / "deep" / "rc"
    completions._append_activation(rc, ["line1", "line2"])
    assert rc.read_text() == "\n# drove shell completions\nline1\nline2\n"
