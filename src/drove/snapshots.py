"""Per-turn file snapshots of the chat's working directory, for /undo and /diff.

Before each user message, ``drove chat`` records the files in its working
directory as a commit in a private bare git repository under the configured
``snapshots_dir`` (one repository per working directory, named by a hash of
its resolved path). Every git call against that repository sets ``GIT_DIR``,
``GIT_WORK_TREE`` and a private ``GIT_INDEX_FILE`` explicitly, so the user's own
repository, index, branches and HEAD are never touched. When the working
directory is inside a user repository, that repository is only *read*
(``git ls-files``) to honour its ignore rules.

Skipped: ``.gitignore``d files, files over :data:`MAX_FILE_BYTES`, regenerable
directories (:data:`REGENERABLE_DIRS`), nested repositories, and anything that
is not a regular file or symlink. Restoring only ever writes or removes paths
that a snapshot covers, so skipped files are left alone.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from drove.atomic_write import write_bytes_atomic

MAX_FILE_BYTES = 1_000_000
MAX_FILES = 50_000
REGENERABLE_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)
_REF = "refs/drove/snapshots"
_INDEX = "drove-index"
_GIT_TIMEOUT = 300
_ID_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# Git environment that may pass through to every call: repository discovery limits.
_KEEP_GIT_ENV = frozenset({"GIT_CEILING_DIRECTORIES", "GIT_DISCOVERY_ACROSS_FILESYSTEM"})
# Store and restore bytes exactly: no EOL conversion, clean/smudge filters or
# working-tree encodings from the user's .gitattributes.
_ATTRIBUTES = "* -text -filter -ident !eol -working-tree-encoding\n"


class SnapshotError(Exception):
    """A snapshot, diff or restore could not be completed."""


class SnapshotMissing(SnapshotError):
    """The snapshot id is malformed or not in this working directory's store."""


@dataclass
class RestoreResult:
    """Paths (relative to the working directory) changed by a restore."""

    restored: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    @property
    def changed(self) -> int:
        return len(self.restored) + len(self.removed)


def is_snapshot_id(value: object) -> bool:
    """True when *value* is a full hex object id (never an option or revision expression)."""
    return isinstance(value, str) and _ID_RE.fullmatch(value) is not None


def disabled_reason(cwd: Path, *, home: Path | None = None) -> str | None:
    """Why snapshots cannot run in *cwd*, or None when they can."""
    resolved = cwd.resolve()
    try:
        home_dir = (home or Path.home()).resolve()
    except RuntimeError, OSError:
        home_dir = None
    if resolved == Path(resolved.anchor):
        return "File snapshots are off: the chat was started in the filesystem root."
    if home_dir is not None and resolved == home_dir:
        return (
            "File snapshots are off: the chat was started in your home directory. "
            "Start drove chat in a project directory to use /undo and /diff on files."
        )
    if shutil.which("git") is None:
        return "File snapshots are off: git is not installed."
    return None


def _base_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_") or k in _KEEP_GIT_ENV}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _git(args: list[str], *, cwd: Path, env: dict[str, str], stdin: bytes | None = None) -> bytes:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            env=env,
            input=stdin,
            capture_output=True,
            timeout=_GIT_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SnapshotError(f"git {args[0]} failed: {exc}") from exc
    if proc.returncode != 0:
        lines = proc.stderr.decode(errors="replace").strip().splitlines()
        raise SnapshotError(f"git {args[0]} failed: {lines[-1] if lines else proc.returncode}")
    return proc.stdout


def _nul_list(data: bytes) -> list[str]:
    return [os.fsdecode(item) for item in data.split(b"\0") if item]


def _nul_input(paths: list[str]) -> bytes:
    return b"".join(os.fsencode(path) + b"\0" for path in paths)


def _restored_mode(target: Path, *, executable: bool) -> int | None:
    """An existing regular file's permission bits with the snapshot's exec bit, else None.

    Restoring keeps a private file private instead of recreating it with the umask default.
    """
    try:
        st = os.lstat(target)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    perm = stat.S_IMODE(st.st_mode)
    return perm | (perm & 0o444) >> 2 if executable else perm & ~0o111


class SnapshotStore:
    """Snapshots of one working directory, kept in a private repository under *root*."""

    def __init__(self, root: Path, cwd: Path, *, home: Path | None = None) -> None:
        self.cwd = cwd.resolve()
        self.disabled = disabled_reason(self.cwd, home=home)
        digest = hashlib.sha256(os.fsencode(self.cwd)).hexdigest()[:24]
        self.repo = root.expanduser() / f"{digest}.git"

    # ── Public API ────────────────────────────────────────────────────────────

    def snapshot(self) -> str:
        """Record the working directory's current files; return the snapshot id."""
        self._check_enabled()
        with self._locked():
            with self._temp_index(persist=True) as index:
                tree, large = self._capture(index)
                env = self._env(index)
                parent = self._head(env)
                message = json.dumps({"cwd": str(self.cwd), "large": large})
                args = ["commit-tree", tree]
                if parent is not None:
                    args += ["-p", parent]
                commit = _git(args, cwd=self.cwd, env=env, stdin=message.encode()).decode().strip()
                _git(["update-ref", _REF, commit], cwd=self.cwd, env=env)
                return commit

    def diff(self, base: str) -> tuple[str, str]:
        """Return ``(stat, unified diff)`` from snapshot *base* to the current files.

        Both are empty when nothing changed.
        """
        self._check_enabled()
        with self._locked(), self._temp_index() as index:
            env = self._env(index)
            self._require(base, env)
            tree, _ = self._capture(index)
            common = ["--no-color", "--no-ext-diff", "--no-textconv", "--no-renames"]
            stat_text = _git(["diff", *common, "--shortstat", base, tree], cwd=self.cwd, env=env)
            text = _git(["diff", *common, base, tree], cwd=self.cwd, env=env)
            return stat_text.decode(errors="replace").strip(), text.decode(errors="replace")

    def changed_count(self, base: str) -> int:
        """Count changed paths without materializing the full patch."""
        self._check_enabled()
        with ExitStack() as stack:
            # Only seeding the private index needs the lock. The scan publishes
            # neither an index nor a ref, so the next snapshot can run alongside it.
            with self._locked():
                index = stack.enter_context(self._temp_index())
            env = self._env(index)
            self._require(base, env)
            return len(self._changes(base, index, env))

    def restore(self, base: str) -> RestoreResult:
        """Put the snapshotted files back as they were at *base*.

        Files changed or deleted since are rewritten; files created since are
        removed. Files the snapshots skip (ignored, large, regenerable) are not
        touched — including one that was too large at *base* and shrank since.
        """
        self._check_enabled()
        with self._locked(), self._temp_index() as index:
            env = self._env(index)
            self._require(base, env)
            keep = set(self._large_at(base, env))
            result = RestoreResult()
            pairs = self._changes(base, index, env)
            # Put ignore rules back first: a .gitignore edited or deleted since would
            # otherwise make files it hid at *base* look created, and remove them.
            ignores = [p for s, p in pairs if s != "A" and p.rsplit("/", 1)[-1] == ".gitignore"]
            if ignores:
                for path in ignores:
                    self._write(base, path, env, result)
                pairs = self._changes(base, index, env)
            # Removals first, so a file can replace a directory that was created since.
            for status, path in pairs:
                if status == "A" and path not in keep:
                    self._remove(path, result)
            for status, path in pairs:
                if status != "A":
                    self._write(base, path, env, result)
            return result

    def _changes(self, base: str, index: Path, env: dict[str, str]) -> list[tuple[str, str]]:
        """``(status, path)`` for every snapshotted path that differs from *base* now."""
        tree, _ = self._capture(index)
        changes = _nul_list(
            _git(
                ["diff-tree", "-r", "-z", "--no-renames", "--name-status", base, tree],
                cwd=self.cwd,
                env=env,
            )
        )
        return list(zip(changes[::2], changes[1::2], strict=True))

    # ── Internals ─────────────────────────────────────────────────────────────

    def _check_enabled(self) -> None:
        if self.disabled is not None:
            raise SnapshotError(self.disabled)

    def _env(self, index: Path) -> dict[str, str]:
        env = _base_env()
        env.update(
            GIT_DIR=str(self.repo),
            GIT_WORK_TREE=str(self.cwd),
            GIT_INDEX_FILE=str(index),
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_LITERAL_PATHSPECS="1",
            GIT_AUTHOR_NAME="drove",
            GIT_AUTHOR_EMAIL="drove@localhost",
            GIT_COMMITTER_NAME="drove",
            GIT_COMMITTER_EMAIL="drove@localhost",
        )
        return env

    def _ensure_repo(self) -> None:
        """Create the repository once, even when several threads or processes need it first.

        ``git init`` fails when two run on one path, and its lock file lives inside the
        repository. Each caller builds a complete one aside; the first rename wins.
        """
        if (self.repo / "HEAD").is_file():
            return
        parent = self.repo.parent
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(prefix="init-", dir=parent) as scratch:
            built = Path(scratch) / self.repo.name
            self._init_repo(built)
            try:
                os.rename(built, self.repo)
            except OSError:
                if (self.repo / "HEAD").is_file():
                    return  # another caller finished first
                # Left half-made by an interrupted run: git init completes it in place.
                self._init_repo(self.repo)

    def _init_repo(self, repo: Path) -> None:
        env = _base_env()
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        _git(["init", "--bare", "-q", str(repo)], cwd=repo.parent, env=env)
        info = repo / "info"
        info.mkdir(exist_ok=True)
        (info / "attributes").write_text(_ATTRIBUTES)
        (info / "exclude").write_text("".join(f"{name}/\n" for name in sorted(REGENERABLE_DIRS)))
        (repo / "drove-worktree").write_text(f"{self.cwd}\n")

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialize work on this repository across threads and drove processes."""
        self._ensure_repo()
        fd = os.open(self.repo / "drove.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    @contextmanager
    def _temp_index(self, *, persist: bool = False) -> Iterator[Path]:
        """A private index for one operation, seeded from the last snapshot's for speed."""
        fd, name = tempfile.mkstemp(prefix="index-", dir=self.repo)
        os.close(fd)
        index = Path(name)
        saved = self.repo / _INDEX
        try:
            if saved.is_file():
                shutil.copy2(saved, index)  # keep mtime: git's racy-clean check needs it
            else:
                index.unlink()
            yield index
            if persist and index.is_file():
                os.replace(index, saved)
        finally:
            index.unlink(missing_ok=True)

    def _head(self, env: dict[str, str]) -> str | None:
        try:
            out = _git(["rev-parse", "-q", "--verify", f"{_REF}^{{commit}}"], cwd=self.cwd, env=env)
        except SnapshotError:
            return None
        return out.decode().strip() or None

    def _require(self, snapshot_id: str, env: dict[str, str]) -> None:
        if not is_snapshot_id(snapshot_id):
            raise SnapshotMissing("Invalid snapshot id.")
        try:
            _git(["cat-file", "-e", f"{snapshot_id}^{{commit}}"], cwd=self.cwd, env=env)
        except SnapshotError:
            raise SnapshotMissing(
                "The snapshot is not in this directory's store (was the chat started elsewhere?)."
            ) from None

    def _large_at(self, snapshot_id: str, env: dict[str, str]) -> list[str]:
        raw = _git(["cat-file", "commit", snapshot_id], cwd=self.cwd, env=env)
        _, _, body = raw.partition(b"\n\n")
        try:
            large = json.loads(body).get("large", [])
        except ValueError, AttributeError:
            return []
        return [p for p in large if isinstance(p, str)] if isinstance(large, list) else []

    def _candidates(self, env: dict[str, str]) -> list[str]:
        """Paths git would track here, honouring the user's ignore rules when in a repo."""
        listing = ["ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        user_env = _base_env()
        try:
            inside = _git(["rev-parse", "--is-inside-work-tree"], cwd=self.cwd, env=user_env)
        except SnapshotError:
            inside = b""
        if inside.strip() == b"true":
            try:
                return _nul_list(_git(listing, cwd=self.cwd, env=user_env))
            except SnapshotError:
                pass
        # Against an empty index, so paths staged by an earlier snapshot do not stay
        # listed once ignore rules hide them.
        empty = Path(env["GIT_INDEX_FILE"] + ".empty")
        empty.unlink(missing_ok=True)
        return _nul_list(_git(listing, cwd=self.cwd, env={**env, "GIT_INDEX_FILE": str(empty)}))

    def workspace_version(self) -> dict[str, tuple[int, int, int, int]]:
        """Compare shell edits without storing another copy of the user's files."""
        self._check_enabled()
        versions: dict[str, tuple[int, int, int, int]] = {}
        self._ensure_repo()
        fd, name = tempfile.mkstemp(prefix="index-", dir=self.repo)
        os.close(fd)
        index = Path(name)
        index.unlink(missing_ok=True)
        try:
            self._select(self._env(index), versions=versions)
        finally:
            Path(f"{index}.empty").unlink(missing_ok=True)
            index.unlink(missing_ok=True)
        return versions

    def _select(
        self,
        env: dict[str, str],
        *,
        versions: dict[str, tuple[int, int, int, int]] | None = None,
    ) -> tuple[list[str], list[str]]:
        included: dict[str, None] = {}
        large: list[str] = []
        for path in self._candidates(env):
            parts = path.split("/")
            if not path or path.endswith("/") or any(p in REGENERABLE_DIRS for p in parts):
                continue
            try:
                st = os.lstat(self.cwd / path)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_size > MAX_FILE_BYTES:
                large.append(path)
            elif stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
                included[path] = None
                if versions is not None:
                    versions[path] = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if len(included) > MAX_FILES:
            raise SnapshotError(
                f"File snapshots skipped: more than {MAX_FILES:,} files in {self.cwd}."
            )
        return list(included), large

    def _capture(self, index: Path) -> tuple[str, list[str]]:
        """Stage the current files into *index*; return its tree id and skipped large files."""
        env = self._env(index)
        included, large = self._select(env)
        previous = set(_nul_list(_git(["ls-files", "-z", "--cached"], cwd=self.cwd, env=env)))
        stale = sorted(previous - set(included))
        nul = ["--pathspec-from-file=-", "--pathspec-file-nul"]
        if stale:
            _git(
                ["rm", "--cached", "-q", "--ignore-unmatch", *nul],
                cwd=self.cwd,
                env=env,
                stdin=_nul_input(stale),
            )
        if included:
            _git(["add", "-A", "-f", *nul], cwd=self.cwd, env=env, stdin=_nul_input(included))
        tree = _git(["write-tree"], cwd=self.cwd, env=env).decode().strip()
        return tree, large

    def _inside(self, path: str) -> Path | None:
        """The absolute path for *path*, or None if its directory leads outside the cwd."""
        target = self.cwd / path
        parent = target.parent
        while not parent.exists() and parent != self.cwd:
            parent = parent.parent
        if not parent.resolve().is_relative_to(self.cwd):
            return None
        return target

    def _remove(self, path: str, result: RestoreResult) -> None:
        target = self._inside(path)
        try:
            if target is None or target.is_dir() and not target.is_symlink():
                raise OSError
            target.unlink(missing_ok=True)
        except OSError:
            result.failed.append(path)
            return
        result.removed.append(path)
        parent = target.parent
        while parent != self.cwd:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

    def _write(self, base: str, path: str, env: dict[str, str], result: RestoreResult) -> None:
        target = self._inside(path)
        try:
            if target is None:
                raise OSError
            entry = _git(["ls-tree", "-z", base, "--", path], cwd=self.cwd, env=env)
            meta, _, _ = entry.partition(b"\t")
            mode, kind, blob = meta.decode().split()
            if kind != "blob" or not is_snapshot_id(blob):
                raise OSError
            data = _git(["cat-file", "blob", blob], cwd=self.cwd, env=env)
            if target.is_dir() and not target.is_symlink():
                raise OSError
            target.parent.mkdir(parents=True, exist_ok=True)
            if mode == "120000":
                target.unlink(missing_ok=True)
                os.symlink(os.fsdecode(data), target)
            else:
                perm = _restored_mode(target, executable=mode == "100755")
                write_bytes_atomic(target, data, mode=perm if perm is not None else 0o666)
                if perm is not None:
                    os.chmod(target, perm)
        except OSError, ValueError, SnapshotError:
            result.failed.append(path)
            return
        result.restored.append(path)
