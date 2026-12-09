"""@file mentions for drove chat: list the working directory's files and fuzzy-match them.

Pure functions, testable without the TUI. In a git work tree the candidates are what git
tracks plus untracked files it does not ignore (``.gitignore`` respected); elsewhere a
bounded walk skips hidden and regenerable directories. Both stop at a candidate cap.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

#: Most files offered to the picker; the listing stops here.
MAX_CANDIDATES = 5000
#: Most matches shown for one query.
MAX_MATCHES = 20
_GIT_TIMEOUT = 5.0
# Directories a bounded walk never enters: dependency trees, caches and build output.
_SKIP_DIRS = frozenset(
    {
        "__pycache__",
        "node_modules",
        "venv",
        "build",
        "dist",
        "target",
        "site-packages",
    }
)
# An @ at the start of the draft or after whitespace, up to the cursor.
_MENTION = re.compile(r"(?:^|(?<=\s))@(\S*)$")


def mention_at(line: str, column: int) -> tuple[int, str] | None:
    """The ``@query`` ending at *column* of *line*, as (column of the @, query), or None."""
    match = _MENTION.search(line[:column])
    if match is None:
        return None
    return match.start(), match.group(1)


def list_files(cwd: Path, limit: int = MAX_CANDIDATES) -> list[str]:
    """Relative paths of the files under *cwd*, at most *limit*, sorted.

    Uses git when *cwd* is inside a work tree so ignored files stay out; otherwise walks
    the directory, skipping hidden entries and regenerable directories.
    """
    paths = _git_files(cwd, limit)
    if paths is None:
        paths = _walk_files(cwd, limit)
    return sorted(paths)


def _git_files(cwd: Path, limit: int) -> list[str] | None:
    try:
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=cwd,
            capture_output=True,
            timeout=_GIT_TIMEOUT,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        return None
    seen: dict[str, None] = {}
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        seen[os.fsdecode(raw)] = None
        if len(seen) >= limit:
            break
    return list(seen)


def _walk_files(cwd: Path, limit: int) -> list[str]:
    paths: list[str] = []
    for root, dirs, files in os.walk(cwd):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in _SKIP_DIRS)
        base = Path(root).relative_to(cwd)
        for name in sorted(files):
            if name.startswith("."):
                continue
            paths.append((base / name).as_posix())
            if len(paths) >= limit:
                return paths
    return paths


def _is_subsequence(query: str, text: str) -> bool:
    remaining = iter(text)
    return all(char in remaining for char in query)


def fuzzy_match(query: str, paths: list[str], limit: int = MAX_MATCHES) -> list[str]:
    """The best *limit* of *paths* for *query*, case-insensitive.

    A query in the file name ranks first, then one elsewhere in the path, then a scattered
    subsequence; shorter paths win ties. An empty query keeps the listing's order.
    """
    if not query:
        return paths[:limit]
    needle = query.lower()
    ranked: list[tuple[int, int, str]] = []
    for path in paths:
        lowered = path.lower()
        if needle in lowered.rsplit("/", 1)[-1]:
            rank = 0
        elif needle in lowered:
            rank = 1
        elif _is_subsequence(needle, lowered):
            rank = 2
        else:
            continue
        ranked.append((rank, len(path), path))
    ranked.sort()
    return [path for _, _, path in ranked[:limit]]
