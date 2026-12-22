"""Per-turn file snapshots: capture, diff and restore without touching the user's repository."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import pytest

from drove import snapshots
from drove.snapshots import (
    MAX_FILE_BYTES,
    SnapshotError,
    SnapshotMissing,
    SnapshotStore,
    disabled_reason,
    is_snapshot_id,
)


@pytest.fixture(autouse=True)
def _contained_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let git discover a repository above the test directory (/tmp may hold one)."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    for key in list(os.environ):
        if key.startswith("GIT_") and key != "GIT_CEILING_DIRECTORIES":
            monkeypatch.delenv(key)


def user_git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_DIR": str(repo / ".git"),
        "GIT_WORK_TREE": str(repo),
        "GIT_INDEX_FILE": str(repo / ".git" / "index"),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    return subprocess.run(
        ["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True
    ).stdout


def init_user_repo(repo: Path) -> None:
    repo.mkdir(exist_ok=True)
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(repo)],
        check=True,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def store(tmp_path: Path, project: Path) -> SnapshotStore:
    return SnapshotStore(tmp_path / "store", project, home=tmp_path / "home")


def test_optional_count_does_not_lock_out_the_next_snapshot(store, project, monkeypatch):
    base = store.snapshot()
    (project / "new.txt").write_text("new")
    started, release = Event(), Event()
    changes = store._changes

    def slow_changes(*args):
        started.set()
        release.wait(10)
        return changes(*args)

    monkeypatch.setattr(store, "_changes", slow_changes)
    with ThreadPoolExecutor(max_workers=2) as pool:
        count = pool.submit(store.changed_count, base)
        try:
            assert started.wait(5)
            current = pool.submit(store.snapshot).result(timeout=5)
            assert current != base
            assert not count.done()
        finally:
            release.set()
        assert count.result() == 1


def test_restore_reverts_modified_created_and_deleted_files(
    store: SnapshotStore, project: Path
) -> None:
    (project / "keep.txt").write_text("original\n")
    (project / "gone.txt").write_text("will be deleted\n")
    (project / "pkg").mkdir()
    (project / "pkg" / "mod.py").write_text("x = 1\n")
    script = project / "run.sh"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    base = store.snapshot()
    assert is_snapshot_id(base)

    (project / "keep.txt").write_text("edited by the model\n")
    (project / "gone.txt").unlink()
    (project / "new").mkdir()
    (project / "new" / "created.txt").write_text("new file\n")
    (project / "pkg" / "mod.py").unlink()
    (project / "pkg").rmdir()

    result = store.restore(base)

    assert (project / "keep.txt").read_text() == "original\n"
    assert (project / "gone.txt").read_text() == "will be deleted\n"
    assert (project / "pkg" / "mod.py").read_text() == "x = 1\n"
    assert not (project / "new").exists()
    assert os.access(script, os.X_OK)
    assert sorted(result.restored) == ["gone.txt", "keep.txt", "pkg/mod.py"]
    assert result.removed == ["new/created.txt"]
    assert result.failed == []


def test_restore_leaves_ignored_large_and_regenerable_files_alone(
    store: SnapshotStore, project: Path
) -> None:
    (project / ".gitignore").write_text("*.log\nbuild/\n")
    (project / "tracked.txt").write_text("v1\n")
    base = store.snapshot()

    # Created after the snapshot, but never snapshotted, so undo must not delete them.
    (project / "debug.log").write_text("log\n")
    (project / "build").mkdir()
    (project / "build" / "out.bin").write_text("artifact\n")
    for name in ("node_modules", ".venv", "venv", "__pycache__", ".mypy_cache"):
        (project / name).mkdir()
        (project / name / "file").write_text("regenerable\n")
    big = project / "big.bin"
    big.write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    (project / "tracked.txt").write_text("v2\n")

    stat_text, diff = store.diff(base)
    assert "1 file changed" in stat_text
    assert "tracked.txt" in diff
    for skipped in ("debug.log", "out.bin", "node_modules", "big.bin", "__pycache__"):
        assert skipped not in diff

    result = store.restore(base)

    assert (result.restored, result.removed, result.failed) == (["tracked.txt"], [], [])
    assert (project / "debug.log").exists()
    assert (project / "build" / "out.bin").exists()
    assert (project / "node_modules" / "file").exists()
    assert big.stat().st_size == MAX_FILE_BYTES + 1


def test_a_large_file_that_shrinks_is_not_treated_as_created(
    store: SnapshotStore, project: Path
) -> None:
    data = project / "data.csv"
    data.write_bytes(b"y" * (MAX_FILE_BYTES + 1))
    base = store.snapshot()
    data.write_text("small now\n")

    result = store.restore(base)

    assert data.read_text() == "small now\n"
    assert result.removed == []


def test_bytes_round_trip_despite_gitattributes(store: SnapshotStore, project: Path) -> None:
    (project / ".gitattributes").write_text("* text eol=crlf\n")
    crlf = project / "crlf.txt"
    crlf.write_bytes(b"a\r\nb\r\n")
    lf = project / "lf.txt"
    lf.write_bytes(b"a\nb\n")
    base = store.snapshot()
    crlf.write_bytes(b"changed\n")
    lf.write_bytes(b"changed\n")

    store.restore(base)

    assert crlf.read_bytes() == b"a\r\nb\r\n"
    assert lf.read_bytes() == b"a\nb\n"


def test_diff_is_empty_without_changes(store: SnapshotStore, project: Path) -> None:
    (project / "a.txt").write_text("a\n")
    base = store.snapshot()
    assert store.diff(base) == ("", "")
    assert store.changed_count(base) == 0


def test_diff_shows_unified_changes(store: SnapshotStore, project: Path) -> None:
    (project / "a.txt").write_text("one\ntwo\n")
    base = store.snapshot()
    (project / "a.txt").write_text("one\nTWO\n")
    (project / "b.txt").write_text("brand new\n")

    stat_text, diff = store.diff(base)

    assert stat_text.startswith("2 files changed")
    assert store.changed_count(base) == 2
    assert "-two\n+TWO" in diff
    assert "+brand new" in diff


def test_user_repository_state_is_never_modified(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    init_user_repo(repo)
    (repo / ".gitignore").write_text("secret.env\n")
    (repo / "committed.txt").write_text("c1\n")
    (repo / "staged.txt").write_text("s1\n")
    user_git(repo, "add", ".gitignore", "committed.txt")
    user_git(repo, "commit", "-q", "-m", "init")
    user_git(repo, "branch", "feature")
    user_git(repo, "add", "staged.txt")
    (repo / "secret.env").write_text("TOKEN=1\n")
    (repo / "sub").mkdir()
    (repo / "sub" / "inner.txt").write_text("i1\n")

    def state() -> tuple[str, ...]:
        return (
            user_git(repo, "rev-parse", "HEAD"),
            user_git(repo, "symbolic-ref", "HEAD"),
            user_git(repo, "for-each-ref"),
            user_git(repo, "ls-files", "--stage"),
            user_git(repo, "stash", "list"),
            (repo / ".git" / "index").read_bytes().hex(),
        )

    before = state()
    store = SnapshotStore(tmp_path / "store", repo, home=tmp_path / "home")
    base = store.snapshot()
    (repo / "committed.txt").write_text("c2\n")
    (repo / "sub" / "inner.txt").write_text("i2\n")
    (repo / "made.txt").write_text("new\n")
    _, diff = store.diff(base)
    assert "secret.env" not in diff
    (repo / ".gitignore").write_text("")  # un-hides secret.env until restored
    store.restore(base)

    assert state() == before
    assert (repo / "committed.txt").read_text() == "c1\n"
    assert (repo / "sub" / "inner.txt").read_text() == "i1\n"
    assert not (repo / "made.txt").exists()
    assert (repo / "secret.env").read_text() == "TOKEN=1\n"
    assert not (repo / ".git" / "refs" / "drove").exists()


def test_subdirectory_of_a_user_repository_honours_its_gitignore(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    init_user_repo(repo)
    (repo / ".gitignore").write_text("*.tmp\n")
    sub = repo / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("a\n")
    (repo / "outside.txt").write_text("outside\n")
    store = SnapshotStore(tmp_path / "store", sub, home=tmp_path / "home")
    base = store.snapshot()
    (sub / "scratch.tmp").write_text("ignored by the parent .gitignore\n")
    (sub / "a.txt").write_text("b\n")
    (repo / "outside.txt").write_text("changed outside\n")

    store.restore(base)

    assert (sub / "a.txt").read_text() == "a\n"
    assert (sub / "scratch.tmp").exists()
    assert (repo / "outside.txt").read_text() == "changed outside\n"


def test_symlinks_are_restored_as_links_and_never_followed_out(
    store: SnapshotStore, project: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim.txt").write_text("keep\n")
    (project / "link").symlink_to("target.txt")
    base = store.snapshot()
    (project / "link").unlink()
    (project / "escape").symlink_to(outside)

    store.restore(base)

    assert os.readlink(project / "link") == "target.txt"
    assert not (project / "escape").exists()
    assert (outside / "victim.txt").read_text() == "keep\n"


def test_each_working_directory_gets_its_own_private_repository(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    home = tmp_path / "home"
    store_a = SnapshotStore(tmp_path / "store", a, home=home)
    store_b = SnapshotStore(tmp_path / "store", b, home=home)
    assert store_a.repo != store_b.repo
    assert store_a.repo.parent == tmp_path / "store"
    snap = store_a.snapshot()
    with pytest.raises(SnapshotMissing, match="not in this directory"):
        store_b.restore(snap)


def test_rejects_ids_that_are_not_object_ids(store: SnapshotStore) -> None:
    store.snapshot()
    for bad in ("HEAD", "--output=/tmp/x", "refs/drove/snapshots", "abc"):
        with pytest.raises(SnapshotError, match="Invalid snapshot id"):
            store.diff(bad)


def test_disabled_in_home_and_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    assert "home directory" in (disabled_reason(home, home=home) or "")
    assert "filesystem root" in (disabled_reason(Path("/"), home=home) or "")
    assert disabled_reason(tmp_path, home=home) is None
    store = SnapshotStore(tmp_path / "store", home, home=home)
    with pytest.raises(SnapshotError, match="home directory"):
        store.snapshot()
    assert not (tmp_path / "store").exists()
    monkeypatch.setattr(snapshots.shutil, "which", lambda name: None)
    assert "git is not installed" in (disabled_reason(tmp_path, home=home) or "")


def test_too_many_files_is_refused(
    store: SnapshotStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(snapshots, "MAX_FILES", 2)
    for name in "abc":
        (project / name).write_text(name)
    with pytest.raises(SnapshotError, match="more than 2 files"):
        store.snapshot()


def test_snapshots_chain_and_survive_a_new_store_instance(tmp_path: Path, project: Path) -> None:
    home = tmp_path / "home"
    (project / "f.txt").write_text("1\n")
    first = SnapshotStore(tmp_path / "store", project, home=home).snapshot()
    (project / "f.txt").write_text("2\n")
    second = SnapshotStore(tmp_path / "store", project, home=home).snapshot()
    assert first != second
    (project / "f.txt").write_text("3\n")
    SnapshotStore(tmp_path / "store", project, home=home).restore(first)
    assert (project / "f.txt").read_text() == "1\n"


def test_a_same_size_rewrite_right_after_a_snapshot_is_seen(
    store: SnapshotStore, project: Path
) -> None:
    """The private index's stat cache must not hide an edit made within the same second."""
    f = project / "f.txt"
    f.write_text("aaaa\n")
    store.snapshot()
    base = store.snapshot()  # second run reuses the saved index
    f.write_text("bbbb\n")
    stat = os.stat(f)
    os.utime(f, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert "-aaaa\n+bbbb" in store.diff(base)[1]
    store.restore(base)
    assert f.read_text() == "aaaa\n"


@pytest.mark.parametrize("change", ["emptied", "deleted"])
def test_files_hidden_by_a_gitignore_changed_since_are_not_deleted(
    store: SnapshotStore, project: Path, change: str
) -> None:
    ignore = project / ".gitignore"
    ignore.write_text("secret.env\n")
    (project / "secret.env").write_text("TOKEN=1\n")
    base = store.snapshot()
    if change == "emptied":
        ignore.write_text("")
    else:
        ignore.unlink()

    result = store.restore(base)

    assert ignore.read_text() == "secret.env\n"
    assert (project / "secret.env").read_text() == "TOKEN=1\n"
    assert result.restored == [".gitignore"] and result.removed == []


def test_restore_keeps_a_private_file_private(store: SnapshotStore, project: Path) -> None:
    secret = project / "notes.txt"
    secret.write_text("v1\n")
    secret.chmod(0o600)
    base = store.snapshot()
    secret.write_text("v2\n")
    store.restore(base)
    assert secret.read_text() == "v1\n"
    assert stat_mode(secret) == 0o600


def stat_mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_simultaneous_first_uses_share_one_repository(tmp_path: Path, project: Path) -> None:
    (project / "f.txt").write_text("1\n")
    for attempt in range(5):
        store = SnapshotStore(tmp_path / f"fresh-{attempt}", project, home=tmp_path / "home")
        ready = Barrier(4)

        def first_use(use: Callable[[], object], ready: Barrier = ready) -> object:
            ready.wait(5)
            return use()

        with ThreadPoolExecutor(4) as pool:
            uses = [store.snapshot, store.workspace_version] * 2
            results = [future.result() for future in [pool.submit(first_use, u) for u in uses]]
        assert is_snapshot_id(results[0]) and is_snapshot_id(results[2])
        assert [p.name for p in store.repo.parent.iterdir()] == [store.repo.name]


def test_a_half_made_repository_is_completed(tmp_path: Path, project: Path) -> None:
    store = SnapshotStore(tmp_path / "partial", project, home=tmp_path / "home")
    (store.repo / "hooks").mkdir(parents=True)
    assert is_snapshot_id(store.snapshot())
