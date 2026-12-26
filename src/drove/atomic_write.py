"""Atomic file writes: a private temporary sibling, then a rename into place.

Readers see the old file or the new one, never a mix. The temporary file is
created exclusively under a fresh random name, so a file or symlink planted at
a predictable name can neither redirect the write nor be reused, and it is
removed again whenever the write fails. The final rename replaces a symlink at
the target itself rather than writing through it.
"""

from __future__ import annotations

import os
import secrets
import stat
from pathlib import Path

_CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_NAME_ATTEMPTS = 100


def stage_text(target: Path, text: str, *, mode: int = 0o600, keep_mode: bool = False) -> Path:
    """Write *text* (UTF-8) to a new temporary file beside *target* and return its path.

    *mode* is the creation mode, filtered by the umask as for ``open(2)``:
    ``0o600`` keeps the file private (as ``tempfile.mkstemp`` does), ``0o666``
    gives the umask default. With *keep_mode*, an existing *target*'s
    permission bits are copied instead. The new file is private until then, so
    nobody can read the text of a private file while it is being written.
    The caller renames the result into place or unlinks it; it is unlinked
    here if anything fails first. The target's directory must exist.
    """
    kept = stat.S_IMODE(target.stat().st_mode) if keep_mode and target.exists() else None
    fd, tmp = _create_temp(target, mode if kept is None else 0o600)
    try:
        try:
            f = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)  # no file object owns the descriptor yet
            raise
        with f:
            f.write(text)
        if kept is not None:
            os.chmod(tmp, kept)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def write_text_atomic(
    target: Path, text: str, *, mode: int = 0o600, keep_mode: bool = False
) -> None:
    """Replace *target* with *text* atomically; see :func:`stage_text` for *mode*."""
    tmp = stage_text(target, text, mode=mode, keep_mode=keep_mode)
    try:
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_bytes_atomic(target: Path, data: bytes, *, mode: int = 0o600) -> None:
    """Replace *target* with *data* atomically; *mode* as for :func:`stage_text`."""
    fd, tmp = _create_temp(target, mode)
    try:
        try:
            f = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with f:
            f.write(data)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_text_new(target: Path, text: str, *, mode: int = 0o600) -> None:
    """Create *target* with *text*, raising ``FileExistsError`` if anything is already there.

    The text is staged beside the target and hard-linked into place, which never
    replaces an existing file or symlink and never exposes a partial file. On
    filesystems without hard links it falls back to an exclusive ``O_EXCL`` create.
    """
    tmp = stage_text(target, text, mode=mode)
    try:
        try:
            os.link(tmp, target, follow_symlinks=False)
        except FileExistsError:
            raise
        except OSError:
            _write_exclusive(target, text, mode)
    finally:
        tmp.unlink(missing_ok=True)


def _write_exclusive(target: Path, text: str, mode: int) -> None:
    fd = os.open(target, _CREATE_FLAGS, mode)
    try:
        f = os.fdopen(fd, "w", encoding="utf-8")
    except BaseException:
        os.close(fd)
        target.unlink(missing_ok=True)
        raise
    try:
        with f:
            f.write(text)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def _create_temp(target: Path, mode: int) -> tuple[int, Path]:
    """Exclusively create ``.<target name>.<random>.tmp`` beside *target*."""
    for _ in range(_NAME_ATTEMPTS):
        tmp = target.with_name(f".{target.name}.{secrets.token_hex(6)}.tmp")
        try:
            return os.open(tmp, _CREATE_FLAGS, mode), tmp
        except FileExistsError:
            continue
    raise FileExistsError(f"No free temporary name beside {target}")
