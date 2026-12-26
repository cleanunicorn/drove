"""Build the bundled chat frontend once per source revision and platform."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from drove.go_release import chat_source_digest, download_prebuilt_binary

MIN_GO_VERSION = (1, 25)
_GO_VERSION_RE = re.compile(r"\bgo(\d+)\.(\d+)(?:\.(\d+)|(rc|beta|alpha)\d+)?")
INSTALL_GO_HINT = "Install Go 1.25+ with `make install-go` (or https://go.dev/dl/)."
_SYSTEM_GO_PATHS: tuple[Path, ...] = (
    Path("/usr/local/go/bin/go"),
    *(
        (Path("/opt/homebrew/bin/go"), Path("/usr/local/bin/go"))
        if sys.platform == "darwin"
        else ()
    ),
)


class BuildUnavailable(Exception):
    """The bundled frontend cannot be built on this machine."""

    def __init__(self, message: str, *, next_step: str | None = None) -> None:
        super().__init__(message)
        self.next_step = next_step


def _sources() -> Path:
    # Resolve relative to the installed package, never the user's workspace.
    package = Path(__file__).resolve().parent
    bundled = package / "_go_chat"
    if not bundled.is_dir() and package.parent.name == "src":
        return package.parent.parent / "go/chat"  # Editable checkout.
    return bundled


def _cache_path(source: Path, digest: str | None = None) -> Path:
    home = Path.home()
    if not home.is_absolute():
        raise BuildUnavailable("Go chat needs an absolute home directory for its cache.")
    source_digest = digest if digest is not None else chat_source_digest(source)
    key = f"{sys.platform}-{platform.machine()}-{source_digest[:24]}"
    return home / ".cache/drove/chat" / key / "drove-chat"


def parse_go_version(text: str) -> tuple[int, int, int] | None:
    """Parse a Go version string; prereleases use patch ``-1`` (< ``.0``)."""
    match = _GO_VERSION_RE.search(text)
    if not match:
        return None
    major, minor = int(match.group(1)), int(match.group(2))
    patch = -1 if match.group(4) else int(match.group(3) or 0)
    return (major, minor, patch)


def _version_ok(version: tuple[int, int, int] | None) -> bool:
    return version is not None and version >= (MIN_GO_VERSION[0], MIN_GO_VERSION[1], 0)


def _format_version(version: tuple[int, int, int], summary: str) -> str:
    if version[2] < 0:
        match = _GO_VERSION_RE.search(summary)
        return match.group(0) if match else f"go{version[0]}.{version[1]} (prerelease)"
    return f"go{version[0]}.{version[1]}.{version[2]}"


def probe_go_toolchain(executable: Path) -> tuple[tuple[int, int, int] | None, str]:
    """Return ``(version, summary)`` for a Go executable, or ``(None, detail)``."""
    try:
        result = subprocess.run(
            [str(executable), "version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (None, str(exc))
    output = result.stdout.strip() or result.stderr.strip()
    first = next((line.strip() for line in output.splitlines() if line.strip()), "")
    if result.returncode != 0:
        return (None, first or f"exit status {result.returncode}")
    return (parse_go_version(first), first)


def _iter_go_candidates() -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        if path.is_absolute() and path not in seen:
            seen.add(path)
            candidates.append(path)

    if on_path := shutil.which("go"):
        add(Path(on_path))
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry:
            entry_path = Path(entry)
            if entry_path.is_absolute():
                candidate = entry_path / "go"
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    add(candidate)
    home = Path.home()
    if home.is_absolute():
        local_go = home / ".local/bin/go"
        if local_go.is_file() and os.access(local_go, os.X_OK):
            add(local_go)
    for system_path in _SYSTEM_GO_PATHS:
        if system_path.is_file() and os.access(system_path, os.X_OK):
            add(system_path)
    return candidates


def inspect_go_toolchain() -> tuple[
    tuple[str, tuple[int, int, int], str] | None,
    tuple[str, str] | None,
]:
    """Return ``(working, outdated)`` Go toolchain info.

    ``working`` is ``(path, version, summary)`` for the first Go >= 1.25 found.
    When none meets the minimum, ``outdated`` is ``(path, version_or_summary)``
    for the first candidate inspected, if any.
    """
    outdated: tuple[str, str] | None = None
    for candidate in _iter_go_candidates():
        version, summary = probe_go_toolchain(candidate)
        if _version_ok(version):
            assert version is not None
            return ((str(candidate), version, summary), None)
        if outdated is None:
            if version is not None:
                outdated = (str(candidate), _format_version(version, summary))
            elif summary:
                outdated = (str(candidate), summary)
    return (None, outdated)


def find_go_toolchain() -> tuple[str, tuple[int, int, int], str] | None:
    """Locate an executable Go >= 1.25 on PATH or standard install locations."""
    working, _ = inspect_go_toolchain()
    return working


def _select_go() -> str:
    working, outdated = inspect_go_toolchain()
    if working is not None:
        return working[0]
    if outdated is not None:
        raise BuildUnavailable(
            f"Go 1.25 or newer is required to build drove chat (found {outdated[1]}).",
            next_step=INSTALL_GO_HINT,
        )
    raise BuildUnavailable(
        "Go 1.25 or newer is required to build drove chat.",
        next_step=INSTALL_GO_HINT,
    )


# The client renders and reads keys; it gets the terminal and clipboard
# environment, never API keys or other secrets from the parent.
_CLIENT_ENV = frozenset(
    {
        "TERM",
        "COLORTERM",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "NO_COLOR",
        "TERM_PROGRAM",
        "PATH",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XDG_RUNTIME_DIR",
        "XAUTHORITY",
    }
)


def client_environment() -> dict[str, str]:
    """The environment passed to the Go client."""
    return {k: v for k, v in os.environ.items() if k in _CLIENT_ENV}


def standalone_client() -> Path | None:
    """A user-installed client: ``DROVE_CHAT_BIN``, else ``~/.local/bin/drove-chat``.

    Returns None when neither is installed. An invalid override raises
    instead of silently using another build.
    """
    override = os.environ.get("DROVE_CHAT_BIN")
    binary = Path(override) if override is not None else Path.home() / ".local/bin/drove-chat"
    if binary.is_absolute() and binary.is_file() and os.access(binary, os.X_OK):
        return binary
    if override is not None:
        raise BuildUnavailable(
            "Set DROVE_CHAT_BIN to an absolute path to a trusted executable.",
            next_step="Unset DROVE_CHAT_BIN or build the client with `make build-go-chat`.",
        )
    return None


def prebuilt_client(*, download: bool = True) -> Path | None:
    """Look up the matching cached client, optionally fetching a release on a cache miss."""
    source = _sources()
    try:
        digest = chat_source_digest(source)
        target = _cache_path(source, digest)
    except BuildUnavailable, OSError:
        return None
    if target.is_file() and os.access(target, os.X_OK):
        return target
    if not download:
        return None
    return download_prebuilt_binary(binary_name="drove-chat", source_digest=digest, target=target)


def bundled_client() -> Path:
    source = _sources()
    try:
        digest = chat_source_digest(source)
        target = _cache_path(source, digest)
        if target.is_file() and os.access(target, os.X_OK):
            return target
        downloaded = download_prebuilt_binary(
            binary_name="drove-chat", source_digest=digest, target=target
        )
        if downloaded is not None:
            return downloaded
        go = _select_go()
        print("Building the Go chat interface for this version…", file=sys.stderr)
        target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        # Concurrent first launches must only see a complete executable.
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            output = Path(tmp) / "drove-chat"
            env = dict(os.environ, GOWORK="off", CGO_ENABLED="0")
            for name in ("GOOS", "GOARCH"):
                env.pop(name, None)
            subprocess.run(
                [go, "build", "-mod=readonly", "-buildvcs=false", "-trimpath", "-o", output, "."],
                cwd=source,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                check=True,
                timeout=300,
            )
            if not os.access(output, os.X_OK):
                raise BuildUnavailable(
                    "The Go chat cache does not allow executable files.",
                    next_step=(
                        "Ensure ~/.cache/drove/chat is on an executable filesystem, "
                        "or set DROVE_CHAT_BIN to a built binary."
                    ),
                )
            output.replace(target)
        return target
    except BuildUnavailable:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        raise BuildUnavailable(
            "Could not build the Go chat interface.",
            next_step="Check Go 1.25+ and network access, or run `make install-go`.",
        ) from exc


if __name__ == "__main__":
    if "--prebuilt-only" in sys.argv[1:]:
        raise SystemExit(0 if prebuilt_client() is not None else 1)
    try:
        bundled_client()
    except BuildUnavailable as error:
        print(f"[drove] {error}", file=sys.stderr)
        if error.next_step:
            print(f"[drove] {error.next_step}", file=sys.stderr)
        raise SystemExit(1) from None
