"""@file mention helpers: the mention under the cursor, the file listing, fuzzy matching."""

import subprocess
from pathlib import Path

import pytest

from drove import file_mentions
from drove.file_mentions import fuzzy_match, list_files, mention_at


@pytest.mark.parametrize(
    "line,column,expected",
    [
        ("@", 1, (0, "")),
        ("look at @src/ma", 15, (8, "src/ma")),
        ("two\t@x", 6, (4, "x")),
        ("look at @src/ma", 10, (8, "s")),
        ("mail me@example.com", 19, None),  # an @ inside a word is not a mention
        ("@done ", 6, None),  # a space ends the mention
        ("no mention", 10, None),
    ],
)
def test_mention_at_finds_the_query_ending_at_the_cursor(line, column, expected):
    assert mention_at(line, column) == expected


def test_fuzzy_match_ranks_name_then_path_then_subsequence():
    paths = ["docs/cli.md", "src/drove/cli/main.py", "src/drove/client.py", "tests/test_cli.py"]
    # name contains "cli" (shorter first), then path contains it
    assert fuzzy_match("cli", paths) == [
        "docs/cli.md",
        "tests/test_cli.py",
        "src/drove/client.py",
        "src/drove/cli/main.py",
    ]
    assert fuzzy_match("sdm", paths) == ["src/drove/cli/main.py"]
    assert fuzzy_match("MAIN", paths) == ["src/drove/cli/main.py"]
    assert fuzzy_match("zzz", paths) == []


def test_fuzzy_match_limits_results_and_keeps_order_for_an_empty_query():
    paths = [f"f{i:03}.txt" for i in range(50)]
    assert fuzzy_match("", paths, limit=3) == ["f000.txt", "f001.txt", "f002.txt"]
    assert len(fuzzy_match("f", paths)) == file_mentions.MAX_MATCHES


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_git_listing_respects_gitignore_and_includes_untracked_files(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("ignored.log\nbuild/\n")
    (tmp_path / "tracked.py").write_text("x")
    _git(tmp_path, "add", "tracked.py")
    (tmp_path / "untracked.md").write_text("x")
    (tmp_path / "ignored.log").write_text("x")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "out.o").write_text("x")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("x")

    assert list_files(tmp_path) == [".gitignore", "pkg/mod.py", "tracked.py", "untracked.md"]
    # From a subdirectory, paths are relative to it
    assert list_files(tmp_path / "pkg") == ["mod.py"]


def test_walk_outside_git_skips_hidden_and_regenerable_directories(tmp_path, monkeypatch):
    # /tmp may sit inside a stray repository: keep git from looking above tmp_path.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    for name in ["a.py", ".env", "sub/b.py", ".git/config", "node_modules/x.js", "__pycache__/c"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")

    assert list_files(tmp_path) == ["a.py", "sub/b.py"]


def test_walk_falls_back_when_git_is_missing(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("x")

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(file_mentions.subprocess, "run", no_git)
    assert list_files(tmp_path) == ["a.py"]


@pytest.mark.parametrize("use_git", [True, False])
def test_listing_stops_at_the_candidate_cap(tmp_path, monkeypatch, use_git):
    if use_git:
        _git(tmp_path, "init", "-q")
    else:
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    for i in range(30):
        (tmp_path / f"f{i:02}.txt").write_text("x")

    assert len(list_files(tmp_path, limit=10)) == 10
