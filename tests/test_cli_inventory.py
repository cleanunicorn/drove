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
@pytest.mark.parametrize("mode", ["compare", "go"])
def test_failure_is_bounded_and_reaped(
    mode: str, models: Path, monkeypatch: pytest.MonkeyPatch, body: str, reason: str
) -> None:
    monkeypatch.setattr(inventory, "_TIMEOUT", 1.0)
    monkeypatch.setattr(inventory, "_MAX_REPLY", 1024)
    calls = _helper(models, monkeypatch, body)
    result = CliRunner().invoke(app, _ARGS, env={"DROVE_INVENTORY_IMPL": mode})
    assert result.exit_code == 0 and "ready" in result.stdout
    assert reason in result.stderr and "Using Python" in result.stderr
    assert len(result.stderr) < 200 and "private" not in result.stderr
    with pytest.raises(ChildProcessError):
        os.waitpid(int(calls.read_text()), os.WNOHANG)


def test_only_list_uses_helper_and_rollback_needs_no_restart(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from drove.config import Config
    from drove.model_store import ModelStore
    from drove.proxy import create_app

    calls = _helper(models, monkeypatch, _response(entries=[]))
    monkeypatch.setenv("DROVE_INVENTORY_IMPL", "go")
    runner = CliRunner()
    store = ModelStore(models)
    assert store.complete("") == ["ready"]
    assert store.resolve("ready") == models / "ready.gguf"
    assert runner.invoke(app, ["models", "info", "ready"]).exit_code == 0
    with TestClient(create_app(Config(models_dir=models))) as client:
        assert [row["id"] for row in client.get("/v1/models").json()["data"]] == ["ready"]
    assert not calls.exists()

    result = runner.invoke(app, _ARGS)
    assert result.exit_code == 0 and "No models found" in result.stdout and not result.stderr
    assert len(calls.read_text().splitlines()) == 1

    monkeypatch.setenv("DROVE_INVENTORY_IMPL", "python")
    rolled_back = runner.invoke(app, _ARGS)
    assert rolled_back.exit_code == 0 and "ready" in rolled_back.stdout and not rolled_back.stderr
    assert len(calls.read_text().splitlines()) == 1

    monkeypatch.delenv("DROVE_INVENTORY_IMPL")
    Path(os.environ["DROVE_GO_HELPER"]).unlink()
    removed = runner.invoke(app, _ARGS)
    assert (removed.exit_code, removed.stdout, removed.stderr) == (0, rolled_back.stdout, "")


@pytest.mark.parametrize("helper", [None, "drove-helper", "/does/not/exist/drove-helper"])
def test_missing_or_relative_helper_falls_back(models: Path, helper: str | None) -> None:
    env = {"DROVE_INVENTORY_IMPL": "go", "DROVE_GO_HELPER": helper}
    result = CliRunner().invoke(app, _ARGS, env=env)
    assert result.exit_code == 0 and "ready" in result.stdout
    assert "Using Python" in result.stderr


@pytest.mark.parametrize(
    "bad_path",
    [
        "escape",
        "sidecar",
        "missing",
        "../outside.gguf",
        "/outside.gguf",
        "unsafe/../ready.gguf",
        "other.gguf",
        "unsafe/.hidden/w.gguf",
        "unsafe/mmproj.gguf",
        "unsafe/link/back.gguf",
        "duplicate",
    ],
)
def test_reject_entire_reply_before_rendering(
    models: Path, monkeypatch: pytest.MonkeyPatch, bad_path: str
) -> None:
    outside = models.parent / "outside.gguf"
    outside.touch()
    (models / "other.gguf").touch()
    (models / "escape.gguf").symlink_to(outside)
    (models / "sidecar.gguf").touch()
    (models / "sidecar.toml").symlink_to(outside)
    (models / "unsafe/.hidden").mkdir(parents=True)
    (models / "unsafe/.hidden/w.gguf").touch()
    (models / "unsafe/mmproj.gguf").touch()
    external = models.parent / "outside"
    external.mkdir()
    (external / "back.gguf").symlink_to(models / "ready.gguf")
    (models / "unsafe/link").symlink_to(external)
    name = bad_path if bad_path in ("escape", "sidecar", "missing") else "unsafe"
    primary = f"{name}.gguf" if name != "unsafe" else bad_path
    if bad_path == "duplicate":
        name, primary = "ready", "ready.gguf"
    rows = [
        {"name": "ready", "primary": "ready.gguf", "total_bytes": 1000000000},
        {"name": name, "primary": primary, "total_bytes": 1},
    ]
    _helper(models, monkeypatch, _response(entries=rows))
    runner = CliRunner()
    baseline = runner.invoke(app, _ARGS)
    result = runner.invoke(app, _ARGS, env={"DROVE_INVENTORY_IMPL": "go"})
    assert result.exit_code == 0 and result.stdout == baseline.stdout
    assert "invalid primary path" in result.stderr and "Using Python" in result.stderr


@pytest.mark.skipif("DROVE_TEST_GO_HELPER" not in os.environ, reason="requires built Go helper")
@pytest.mark.parametrize("mode", ["compare", "go"])
@pytest.mark.parametrize("verbose", [False, True])
def test_real_helper_cli(
    models: Path, monkeypatch: pytest.MonkeyPatch, mode: str, verbose: bool
) -> None:
    from drove.model_store import ModelStore

    def unexpected_fallback(*args):
        pytest.fail("the Go result must be used without falling back to Python")

    (models / "org/example").mkdir(parents=True)
    (models / "org/example/模型.gguf").touch()
    (models / "org/example/模型.toml").write_text(
        '[download]\nrepo_id="org/m"\nfiles=["模型.gguf"]'
    )
    args = _ARGS + (["--verbose"] if verbose else [])
    runner = CliRunner()
    expected = runner.invoke(app, args)
    assert expected.exit_code == 0 and "org/example" in expected.stdout
    monkeypatch.setenv("DROVE_GO_HELPER", os.environ["DROVE_TEST_GO_HELPER"])
    monkeypatch.setenv("DROVE_INVENTORY_IMPL", mode)
    if mode == "go":
        monkeypatch.setattr(ModelStore, "inventory", unexpected_fallback)
    result = runner.invoke(app, args)
    assert (result.exit_code, result.stdout, result.stderr) == (0, expected.stdout, "")


def test_unknown_mode_warns_without_starting_helper(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _helper(models, monkeypatch, _response())
    result = CliRunner().invoke(app, _ARGS, env={"DROVE_INVENTORY_IMPL": "typo"})
    assert result.exit_code == 0 and "ready" in result.stdout
    assert "unknown DROVE_INVENTORY_IMPL" in result.stderr
    assert not calls.exists()


@pytest.mark.skipif("DROVE_TEST_GO_HELPER" not in os.environ, reason="requires built Go helper")
def test_real_helper_rejects_unsupported_tree_and_python_recovers(models: Path) -> None:
    # Noncanonical shard numbering is understood by Python but unsupported by Go.
    (models / "unusual").mkdir()
    (models / "unusual/m-00001-of-0000２.gguf").touch()
    runner = CliRunner()
    baseline = runner.invoke(app, _ARGS)
    assert baseline.exit_code == 0 and "2 incomplete" in baseline.stdout
    result = runner.invoke(
        app,
        _ARGS,
        env={"DROVE_GO_HELPER": os.environ["DROVE_TEST_GO_HELPER"], "DROVE_INVENTORY_IMPL": "go"},
    )
    assert result.exit_code == 0 and result.stdout == baseline.stdout
    assert "Using Python" in result.stderr
