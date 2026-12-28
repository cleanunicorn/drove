"""Find the Blood GGUF reader for the bundled sources and host platform."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Lock
from time import monotonic

from drove.go_release import current_go_platform, download_prebuilt_binary, gguf_source_digest

logger = logging.getLogger(__name__)

SOURCE = Path(__file__).resolve().with_name("_gguf")
BINARY = "gguf-blood"
OVERRIDE = "DROVE_GGUF_BLOOD_BIN"
_BUILD_RETRY_SECONDS = 60
_prepare_lock = Lock()

type FileRevision = tuple[int, int, int, int, int]

_unusable: dict[Path, FileRevision] = {}
_build_after: dict[Path, float] = {}


def file_revision(st: os.stat_result) -> FileRevision:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def build_reader(target: Path, *, intel_mac: bool = False) -> None:
    """Build beside the target so another process cannot see a partial executable."""
    compiler = shutil.which("blood")
    if not compiler or not os.path.isabs(compiler):
        raise FileNotFoundError("Install Blood 0.0.25 to build the GGUF reader")
    target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp).resolve() / BINARY
        command = [compiler, "build", "--release", "-o", str(output)]
        if intel_mac:
            command.extend(["--target", "macos-x64"])
        subprocess.run(
            command,
            cwd=SOURCE,
            env=dict(os.environ, BLOOD_CPU="generic"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=120,
        )
        output.replace(target)


def reject_unusable_reader(
    binary: str, revision: FileRevision, error: OSError | subprocess.CalledProcessError
) -> bool:
    """Reject only a failed automatic executable, never a particular input file."""
    if OVERRIDE in os.environ:
        return False
    if isinstance(error, subprocess.CalledProcessError):
        # A working reader exits with usage status 2 when no file is supplied.
        # A missing shared library can instead make the loader exit before main.
        try:
            probe = subprocess.run(
                [binary],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except OSError, subprocess.TimeoutExpired:
            return False
        if probe.returncode == 2:
            return False
    elif error.filename != binary:
        # Resource errors unrelated to the executable can be transient.
        return False
    with _prepare_lock:
        _unusable[Path(binary)] = revision
    logger.warning("Cannot launch the automatic Blood GGUF reader (%s).", type(error).__name__)
    return True


def _executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _rejected(path: Path) -> bool:
    rejected = _unusable.get(path)
    return rejected is not None and rejected == file_revision(path.stat())


def _prepare(source: Path, home: Path, build_dir: Path | None) -> str | None:
    host = current_go_platform()
    if host is None or not home.is_absolute():
        return None
    digest = gguf_source_digest(source)
    name = f"{BINARY}-{host[0]}-{host[1]}"
    # Only use build output next to the imported sources. A user can invoke
    # installed Drove from any directory, including an untrusted repository.
    editable = source.parent.parent.name == "src"
    if editable:
        build_dir = source.parents[2] / "build/gguf"
    target = home / ".cache/drove/gguf" / f"{host[0]}-{host[1]}-{digest[:24]}" / BINARY
    if build_dir is not None:
        local = build_dir / digest / name
        if _executable(local) and not _rejected(local):
            if editable:
                return str(local)
            # make install can reuse an offline build from this exact checkout.
            target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                copy = Path(tmp) / BINARY
                shutil.copy(local, copy)
                copy.replace(target)
    if _executable(target):
        if not _rejected(target):
            return str(target)
        # Skip downloading the same incompatible release and try a local build.
    elif not editable:
        downloaded = download_prebuilt_binary(
            binary_name=BINARY, source_digest=digest, target=target, remember_misses=True
        )
        if downloaded:
            return str(downloaded)
    if monotonic() >= _build_after.get(target, 0) and shutil.which("blood"):
        try:
            build_reader(target)
        finally:
            # Also throttle a successful build that cannot run on this host.
            _build_after[target] = monotonic() + _BUILD_RETRY_SECONDS
        return str(target)
    logger.debug("Blood GGUF reader unavailable, using Python")
    return None


def resolve_reader(build_dir: Path | None = None) -> str | None:
    """An empty override selects the Python compatibility reader."""
    if OVERRIDE in os.environ:
        return os.environ[OVERRIDE] or None
    try:
        home = Path.home()
        # Check the disk on each lookup, even after a miss. The release marker
        # handles network backoff and the lock prevents duplicate cold builds.
        with _prepare_lock:
            return _prepare(SOURCE, home, build_dir)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        logger.warning("Cannot prepare the Blood GGUF reader (%s). Using Python.", exc)
        return None


if __name__ == "__main__":
    # Invoked by make install with an explicit, trusted build directory.
    local = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if not resolve_reader(local) and OVERRIDE not in os.environ:
        print("[drove] Blood GGUF reader unavailable. Using Python.", file=sys.stderr)
