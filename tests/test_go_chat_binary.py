"""Offline tests for the Go client shipped with the Python package."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from drove import chat_binary


@pytest.fixture
def source(tmp_path, monkeypatch):
    source = tmp_path / "package/_go_chat"
    source.mkdir(parents=True)
    for name in ("go.mod", "go.sum", "main.go"):
        (source / name).write_text(name)
    monkeypatch.setattr(chat_binary, "__file__", str(source.parent / "chat_binary.py"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GOWORK", str(tmp_path / "go.work"))
    return source


def test_cache_builds_from_package_and_tracks_sources(source, tmp_path, monkeypatch):
    # An unrelated working directory must never supply code or a client.
    workspace = tmp_path / "project"
    (workspace / "go/chat").mkdir(parents=True)
    (workspace / "build").mkdir()
    (workspace / "build/drove-chat").touch(mode=0o755)
    monkeypatch.chdir(workspace)
    calls = []

    def build(args, *, cwd, env, **kwargs):
        assert cwd == source
        assert env["GOWORK"] == "off"
        assert "-mod=readonly" in args
        output = Path(args[args.index("-o") + 1])
        calls.append(output)
        output.touch(mode=0o755)

    with patch("shutil.which", return_value="/tools/go"), patch("subprocess.run", build):
        first = chat_binary.bundled_client()
        assert first.is_file() and first.is_relative_to(Path.home())
        assert first != calls[0] and not calls[0].exists()
        with patch("shutil.which", return_value=None):
            assert chat_binary.bundled_client() == first
        (source / "main_test.go").touch()
        assert chat_binary.bundled_client() == first
        (source / "main.go").write_text("new version")
        second = chat_binary.bundled_client()
        assert second != first
        (source / "go.sum").write_text("new dependencies")
        assert chat_binary.bundled_client() != second
        assert len(calls) == 3


@pytest.mark.parametrize("go", [None, "./go"])
def test_missing_or_relative_compiler_cannot_run(source, go):
    with (
        patch("shutil.which", return_value=go),
        patch("subprocess.run") as run,
        pytest.raises(chat_binary.BuildUnavailable, match="Go 1.25"),
    ):
        chat_binary.bundled_client()
    run.assert_not_called()


def test_failed_build_does_not_publish_a_partial_client(source):
    def fail(args, **kwargs):
        Path(args[args.index("-o") + 1]).touch(mode=0o755)
        raise subprocess.CalledProcessError(1, args)

    with (
        patch("shutil.which", return_value="/tools/go"),
        patch("subprocess.run", fail),
        pytest.raises(chat_binary.BuildUnavailable, match="Could not build"),
    ):
        chat_binary.bundled_client()
    assert not list(Path.home().rglob("drove-chat"))
