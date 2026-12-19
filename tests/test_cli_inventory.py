"""Contract, isolation and failure tests for the optional inventory helper."""

import json
import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from drove.cli import app, inventory

_ARGS = ["models", "list"]


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "private store"
    root.mkdir()
    (root / "ready.gguf").write_bytes(b"GGUF")
    (root / "partial-00001-of-00002.gguf").touch()
    monkeypatch.setenv("DROVE_MODELS_DIR", str(root))
    monkeypatch.delenv("DROVE_INVENTORY_IMPL", raising=False)
    monkeypatch.delenv("DROVE_GO_HELPER", raising=False)
    monkeypatch.setenv("COLUMNS", "150")
    return root


def _helper(models: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> Path:
    # Use an argument-free shebang even for long macOS temporary paths.
    script = models.parent / "test helper"
    marker = models.parent / "calls"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys, time\n"
        "assert sys.argv[1:] == ['inventory']\n"
        f"assert json.load(sys.stdin) == {{'version': 1, 'root': {str(models)!r}}}\n"
        f"with open({str(marker)!r}, 'a') as f: print(os.getpid(), file=f)\n" + body
    )
    script.chmod(0o700)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("DROVE_GO_HELPER", str(script))
    return marker


def _response(**overrides: object) -> str:
    payload = {
        "version": 1,
        "entries": [{"name": "ready", "primary": "ready.gguf", "total_bytes": 4}],
        "incomplete": ["partial-00001-of-00002"],
        **overrides,
    }
    return f"print({json.dumps(payload)!r})"


@pytest.mark.parametrize("verbose", [False, True])
def test_compare_always_renders_python(
    models: Path, monkeypatch: pytest.MonkeyPatch, verbose: bool
) -> None:
    args = _ARGS + (["--verbose"] if verbose else [])
    runner = CliRunner()
    calls = _helper(models, monkeypatch, _response())
    expected = runner.invoke(app, args)
    assert expected.exit_code == 0 and not expected.stderr and not calls.exists()

    monkeypatch.setenv("DROVE_INVENTORY_IMPL", "compare")
    equal = runner.invoke(app, args)
    assert (equal.exit_code, equal.stdout, equal.stderr) == (0, expected.stdout, "")
    assert len(calls.read_text().splitlines()) == 1

    _helper(models, monkeypatch, _response(entries=[], incomplete=["private"]))
    different = runner.invoke(app, args)
    assert (different.exit_code, different.stdout) == (0, expected.stdout)
    assert "entries (Python 1, Go 0)" in different.stderr
    assert "incomplete (Python 1, Go 1)" in different.stderr
    assert all(value not in different.stderr for value in ("private", "ready", "partial"))
    assert len(calls.read_text().splitlines()) == 2


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("print('private details', file=sys.stderr); sys.exit(1)", "helper failed"),
        ("print('x' * 8192)", "reply too large"),
        ("print('private details')", "invalid reply"),
        (_response() + "\nprint('{}')", "invalid reply"),
        (_response(version=2), "invalid reply"),
        (_response(version=True), "invalid reply"),
        (_response(incomplete=["../bad"]), "invalid reply"),
        (
            _response(entries=[{"name": "ready", "primary": "ready.gguf", "total_bytes": -1}]),
            "invalid reply",
        ),
        ("time.sleep(30)", "timed out"),
        ("os.close(1); time.sleep(30)", "timed out"),
    ],
)
def test_failure_is_bounded_and_reaped(
    models: Path, monkeypatch: pytest.MonkeyPatch, body: str, reason: str
) -> None:
    monkeypatch.setattr(inventory, "_TIMEOUT", 1.0)
    monkeypatch.setattr(inventory, "_MAX_REPLY", 1024)
    calls = _helper(models, monkeypatch, body)
    result = CliRunner().invoke(app, _ARGS, env={"DROVE_INVENTORY_IMPL": "compare"})
    assert result.exit_code == 0 and "ready" in result.stdout
    assert reason in result.stderr and "Using Python" in result.stderr
    assert len(result.stderr) < 200 and "private" not in result.stderr
    with pytest.raises(ChildProcessError):
        os.waitpid(int(calls.read_text()), os.WNOHANG)
