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
    monkeypatch.setattr(chat_binary, "_SYSTEM_GO_PATHS", ())
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("GOWORK", str(tmp_path / "go.work"))
    return source


def _ok_version(args, **kwargs):
    return subprocess.CompletedProcess(
        args, 0, stdout="go version go1.26.0 linux/amd64\n", stderr=""
    )


def test_cache_builds_from_package_and_tracks_sources(source, tmp_path, monkeypatch):
    # An unrelated working directory must never supply code or a client.
    workspace = tmp_path / "project"
    (workspace / "go/chat").mkdir(parents=True)
    (workspace / "build").mkdir()
    (workspace / "build/drove-chat").touch(mode=0o755)
    monkeypatch.chdir(workspace)
    calls = []

    def run(args, *, cwd=None, env=None, **kwargs):
        if args[1:] == ["version"]:
            return _ok_version(args)
        assert cwd == source
        assert env["GOWORK"] == "off"
        assert "-mod=readonly" in args
        output = Path(args[args.index("-o") + 1])
        calls.append(output)
        output.touch(mode=0o755)
        return subprocess.CompletedProcess(args, 0)

    with patch("shutil.which", return_value="/tools/go"), patch("subprocess.run", run):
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


def test_older_go_toolchain_reports_version_and_hint(source):
    def old_version(args, **kwargs):
        return subprocess.CompletedProcess(
            args, 0, stdout="go version go1.23.4 linux/amd64\n", stderr=""
        )

    with (
        patch("shutil.which", return_value="/tools/go"),
        patch("subprocess.run", old_version),
        pytest.raises(chat_binary.BuildUnavailable, match=r"found go1\.23\.4") as exc_info,
    ):
        chat_binary.bundled_client()
    assert exc_info.value.next_step and "make install-go" in exc_info.value.next_step


def test_prerelease_version_comparison_and_later_path_entry(source, tmp_path, monkeypatch):
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    for directory, ver in ((old_dir, "go1.25rc1"), (new_dir, "go1.26rc1")):
        directory.mkdir()
        binary = directory / "go"
        binary.write_text(f"#!/bin/sh\necho 'go version {ver} linux/amd64'\n")
        binary.chmod(0o755)

    monkeypatch.setenv("PATH", str(old_dir))
    working, outdated = chat_binary.inspect_go_toolchain()
    assert working is None
    assert outdated == (str(old_dir / "go"), "go1.25rc1")

    monkeypatch.setenv("PATH", f"{old_dir}:{new_dir}")
    found = chat_binary.find_go_toolchain()
    assert found is not None
    assert found[0] == str(new_dir / "go")
    assert found[1] == (1, 26, -1)


def test_falls_back_to_local_bin_go_when_not_on_path(source, tmp_path):
    local_go = tmp_path / "home/.local/bin/go"
    local_go.parent.mkdir(parents=True)
    local_go.touch(mode=0o755)
    seen = []

    def run(args, **kwargs):
        seen.append(args)
        if args[1:] == ["version"]:
            return _ok_version(args)
        Path(args[args.index("-o") + 1]).touch(mode=0o755)
        return subprocess.CompletedProcess(args, 0)

    with patch("shutil.which", return_value=None), patch("subprocess.run", run):
        built = chat_binary.bundled_client()
    assert built.is_file()
    assert seen[0] == [str(local_go), "version"]
    assert seen[1][0] == str(local_go)


def test_failed_build_does_not_publish_a_partial_client(source):
    def fail(args, **kwargs):
        if args[1:] == ["version"]:
            return _ok_version(args)
        Path(args[args.index("-o") + 1]).touch(mode=0o755)
        raise subprocess.CalledProcessError(1, args)

    with (
        patch("shutil.which", return_value="/tools/go"),
        patch("subprocess.run", fail),
        pytest.raises(chat_binary.BuildUnavailable, match="Could not build"),
    ):
        chat_binary.bundled_client()
    assert not list(Path.home().rglob("drove-chat"))
