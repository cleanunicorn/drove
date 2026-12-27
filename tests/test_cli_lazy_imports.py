"""Ensure CLI startup stays lazy and avoids heavy modules until needed."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from typer.testing import CliRunner

_EAGER_FORBIDDEN = (
    "drove.bench",
    "drove.cli.doctor",
    "drove.cli.models",
    "drove.cli.server",
    "drove.cli.runtime",
    "drove.cli.integrate",
    "drove.cli.upgrade",
    "drove.config",
    "drove.hardware",
    "httpx",
    "uvicorn",
    "pydantic",
    "rich.console",
)


def test_cli_main_import_stays_lazy() -> None:
    code = (
        "import json, sys, drove.cli.main\n"
        f"forbidden = {list(_EAGER_FORBIDDEN)!r}\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert json.loads(result.stdout) == []


@pytest.mark.parametrize(
    ("typo", "expected"),
    [("modls", "models"), ("docter", "doctor"), ("sesions", "sessions"), ("confg", "config")],
)
def test_mistyped_command_suggests_lazy_and_eager_commands(typo: str, expected: str) -> None:
    from drove.cli.main import app

    result = CliRunner().invoke(app, [typo], env={"COLUMNS": "200"})
    assert result.exit_code == 2
    assert result.output.count("Did you mean") == 1
    assert f"'{expected}'" in result.output


def test_mistyped_command_does_not_suggest_hidden_commands() -> None:
    from drove.cli.main import app

    result = CliRunner().invoke(app, ["serv"], env={"COLUMNS": "200"})
    assert "'server'" in result.output
    assert "'serve'" not in result.output
