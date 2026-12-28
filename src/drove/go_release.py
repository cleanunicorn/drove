"""Download and verify native binaries attached to GitHub Releases.

Used by the chat, proxy and GGUF readers before compiling local sources.
Every archive is verified against both
the package's exact source digest and the release manifest's SHA-256 checksum
so an edited local checkout never silently runs a mismatched prebuilt binary.

``scripts/release.py`` loads this file on Python 3.12, so avoid newer syntax here.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import importlib.metadata
import json
import logging
import os
import platform
import re
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RELEASE_TARGETS: tuple[tuple[str, str], ...] = (
    ("linux", "amd64"),
    ("linux", "arm64"),
    ("darwin", "amd64"),
    ("darwin", "arm64"),
)
# Check builds and tests each Blood reader on its own platform, on Linux runners only.
GGUF_RELEASE_TARGETS: tuple[tuple[str, str], ...] = (
    ("linux", "amd64"),
    ("linux", "arm64"),
)
DEFAULT_RELEASE_BASE_URL = "https://github.com/cleanunicorn/drove/releases/download"
RELEASE_BASE_URL_ENV = "DROVE_RELEASE_BASE_URL"
DISABLE_PREBUILT_ENV = "DROVE_NO_PREBUILT_BINARIES"
MANIFEST_FILENAME = "drove-binaries-manifest.json"
CHECKSUMS_FILENAME = "SHA256SUMS.txt"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_TRUTHY = frozenset({"1", "true", "yes", "on"})

_MANIFEST_TIMEOUT_SECONDS = 5.0
# After a timeout, later starts skip the check for this long instead of waiting again.
_TIMEOUT_RETRY_SECONDS = 3600.0
_TIMEOUT_MARKER = ".release-timeout"
_ARCHIVE_TIMEOUT_SECONDS = 120.0
_MAX_MANIFEST_BYTES = 256 * 1024
_MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
_MAX_BINARY_BYTES = 128 * 1024 * 1024


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme.lower() != "https":
            raise urllib.error.URLError(f"Refusing non-HTTPS redirect to {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def chat_source_digest(source: Path) -> str:
    """Return the full SHA-256 hex digest of the non-test Go chat sources."""
    digest = hashlib.sha256()
    files = [source / "go.mod", source / "go.sum", *sorted(source.glob("*.go"))]
    for path in files:
        if not path.name.endswith("_test.go"):
            digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def gguf_source_digest(source: Path) -> str:
    """Identify the reader shipped in a wheel, checkout or release tag."""
    digest = hashlib.sha256()
    for path in (source / "package.blood", source / "main.blood"):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def proxy_source_digest(go_root: Path) -> str:
    """Return the full SHA-256 hex digest of the non-test Go proxy sources."""
    digest = hashlib.sha256()
    files = [
        go_root / "go.mod",
        *sorted((go_root / "cmd/drove-proxy").glob("*.go")),
        *sorted((go_root / "internal/proxy").glob("*.go")),
    ]
    for path in files:
        if path.is_file() and not path.name.endswith("_test.go"):
            rel = path.relative_to(go_root).as_posix()
            digest.update(rel.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def current_go_platform() -> tuple[str, str] | None:
    """Map the current host OS and architecture to a Go release ``(GOOS, GOARCH)``."""
    goos = (
        "linux"
        if sys.platform.startswith("linux")
        else "darwin"
        if sys.platform == "darwin"
        else None
    )
    if goos is None:
        return None
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64", "x64"):
        goarch = "amd64"
    elif machine in ("aarch64", "arm64"):
        goarch = "arm64"
    else:
        return None
    return (goos, goarch)


def archive_name(binary_name: str, version: str, goos: str, goarch: str) -> str:
    """Canonical GitHub Release asset name for a native binary."""
    return f"{binary_name}-v{version}-{goos}-{goarch}.tar.gz"


def _package_version() -> str | None:
    try:
        ver = importlib.metadata.version("drove")
    except importlib.metadata.PackageNotFoundError:
        return None
    return ver if _VERSION_RE.fullmatch(ver) else None


def _prebuilt_disabled() -> bool:
    return os.environ.get(DISABLE_PREBUILT_ENV, "").strip().lower() in _TRUTHY


def _release_base_url() -> str:
    raw = os.environ.get(RELEASE_BASE_URL_ENV, "").strip()
    return (raw or DEFAULT_RELEASE_BASE_URL).rstrip("/")


def _fetch_bytes(url: str, *, timeout: float, max_bytes: int) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise urllib.error.URLError(f"Refusing non-HTTPS URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "drove"})
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Download exceeded {max_bytes} bytes: {url}")
            chunks.append(chunk)
        return b"".join(chunks)


def _extract_verified_binary(archive_path: Path, *, binary_name: str, output_path: Path) -> None:
    """Extract exactly one regular file named *binary_name* from a tar.gz archive."""
    with tarfile.open(archive_path, mode="r:gz") as tar:
        members = tar.getmembers()
        if len(members) != 1:
            raise ValueError(f"Expected 1 archive member, found {len(members)}")
        member = members[0]
        if not member.isfile() or member.name != binary_name:
            raise ValueError(f"Unexpected archive member {member.name!r}")
        if member.size <= 0 or member.size > _MAX_BINARY_BYTES:
            raise ValueError(f"Invalid binary size in archive: {member.size}")
        extracted = tar.extractfile(member)
        if extracted is None:
            raise ValueError("Archive member could not be read")
        with extracted, output_path.open("wb") as handle:
            written = 0
            while True:
                chunk = extracted.read(65536)
                if not chunk:
                    break
                written += len(chunk)
                if written > _MAX_BINARY_BYTES:
                    raise ValueError("Extracted binary exceeded size limit")
                handle.write(chunk)
    output_path.chmod(0o755)


def _timed_out(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or (
        isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)
    )


def _recent_failure(marker: Path, manifest_url: str) -> bool:
    """Retry immediately for a different version or mirror."""
    try:
        age = time.time() - marker.stat().st_mtime
        return 0 <= age < _TIMEOUT_RETRY_SECONDS and marker.read_bytes() == manifest_url.encode()
    except OSError:
        return False


def _remember_failure(marker: Path, manifest_url: str) -> None:
    try:
        marker.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        marker.write_bytes(manifest_url.encode())
    except OSError as exc:
        logger.debug("Could not remember the failed release lookup: %s", exc)


def download_prebuilt_binary(
    *,
    binary_name: str,
    source_digest: str,
    target: Path,
    remember_misses: bool = False,
) -> Path | None:
    """Download, verify and atomically cache a prebuilt release binary.

    Returns *target* on success, or ``None`` if prebuilt downloads are disabled,
    the platform is unsupported, the release manifest does not match the local
    sources, or the network/verification fails.
    """
    if _prebuilt_disabled():
        return None
    version = _package_version()
    if version is None:
        return None
    host = current_go_platform()
    if host is None:
        return None
    goos, goarch = host
    asset = archive_name(binary_name, version, goos, goarch)
    base_url = _release_base_url()
    manifest_url = f"{base_url}/v{version}/{MANIFEST_FILENAME}"
    asset_url = f"{base_url}/v{version}/{asset}"

    marker = target.parent / _TIMEOUT_MARKER
    if _recent_failure(marker, manifest_url):
        logger.debug("Skipping prebuilt %s after a recent lookup failure", binary_name)
        return None

    print(f"Checking for a prebuilt {binary_name} v{version}…", file=sys.stderr)
    try:
        try:
            manifest_raw = _fetch_bytes(
                manifest_url, timeout=_MANIFEST_TIMEOUT_SECONDS, max_bytes=_MAX_MANIFEST_BYTES
            )
        except OSError as exc:
            if not remember_misses and _timed_out(exc):
                _remember_failure(marker, manifest_url)
            raise
        manifest = json.loads(manifest_raw)
        if not isinstance(manifest, dict) or manifest.get("version") != version:
            logger.debug("Prebuilt manifest version mismatch for %s v%s", binary_name, version)
            return None
        sources = manifest.get("sources")
        if not isinstance(sources, dict) or sources.get(binary_name) != source_digest:
            logger.debug(
                "Prebuilt %s source digest differs from local sources; skipping", binary_name
            )
            return None
        assets = manifest.get("assets")
        expected_sha = assets.get(asset) if isinstance(assets, dict) else None
        if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
            logger.debug("Prebuilt manifest has no valid checksum for %s", asset)
            return None

        print(f"Downloading prebuilt {binary_name} v{version} ({goos}/{goarch})…", file=sys.stderr)
        archive_bytes = _fetch_bytes(
            asset_url, timeout=_ARCHIVE_TIMEOUT_SECONDS, max_bytes=_MAX_ARCHIVE_BYTES
        )
        actual_sha = hashlib.sha256(archive_bytes).hexdigest()
        if not hmac.compare_digest(actual_sha, expected_sha):
            logger.warning("Prebuilt %s checksum mismatch. Ignoring the archive.", asset)
            return None

        target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            tmp_dir = Path(tmp)
            archive_path = tmp_dir / asset
            archive_path.write_bytes(archive_bytes)
            output = tmp_dir / binary_name
            _extract_verified_binary(archive_path, binary_name=binary_name, output_path=output)
            if not os.access(output, os.X_OK):
                return None
            output.replace(target)
        return target
    except (
        OSError,
        ValueError,
        EOFError,
        http.client.HTTPException,
        urllib.error.URLError,
        tarfile.TarError,
        zlib.error,
    ) as exc:
        logger.debug("Prebuilt %s download unavailable: %s", binary_name, exc)
        return None
    finally:
        # A local metadata query should not check GitHub on every invocation
        # when this revision has no published reader or the host is offline.
        if remember_misses and not target.is_file():
            _remember_failure(marker, manifest_url)
