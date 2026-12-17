"""Remember the exact revision of a non-editable local uv tool install."""

import logging
import re
import subprocess
import sys
from pathlib import Path

from drove.atomic_write import write_text_atomic

REVISION_FILE = "drove_revision"
COMMIT_RE = re.compile(r"[0-9a-f]{40}")


def tool_metadata(tool: Path) -> Path | None:
    """Look in the target uv tool, which may differ from the running environment."""
    matches = list(tool.glob("lib/python*/site-packages/drove-*.dist-info"))
    return matches[0] if len(matches) == 1 else None


def clean_revision(checkout: Path) -> str | None:
    """Only identify an unmodified checkout rooted here, including Git worktrees."""
    if not (checkout / ".git").exists():
        return None
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain=v2", "--branch", "--untracked-files=normal"],
            cwd=checkout,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except OSError, subprocess.SubprocessError, UnicodeError:
        return None
    # Porcelain v2 emits headers starting with '#', then one record per change.
    commit = None
    for line in status.splitlines():
        if not line.startswith("# "):
            return None
        if line.startswith("# branch.oid "):
            commit = line.removeprefix("# branch.oid ")
    return commit if commit and COMMIT_RE.fullmatch(commit) else None


def record_checkout(tool: Path, checkout: Path, before: str) -> None:
    """Only stamp a build if the checkout stayed clean at the same commit."""
    if clean_revision(checkout) != before:
        return
    metadata = tool_metadata(tool)
    if metadata is not None:
        try:
            write_text_atomic(metadata / REVISION_FILE, before + "\n")
        except OSError as exc:
            logging.getLogger(__name__).debug("Could not record checkout revision: %s", exc)


if __name__ == "__main__":
    # make install runs this with the newly installed tool's interpreter.
    record_checkout(Path(sys.prefix), Path.cwd(), sys.argv[1])
