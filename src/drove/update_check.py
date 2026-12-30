"""Startup check for newer drove releases on GitHub, cached for 24 hours.

Reads and writes a small JSON cache file (``update_check_file`` in config) using
atomic writes. Network errors, timeouts, and malformed responses are swallowed
and logged at debug level so startup is never slowed or broken when offline.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from pathlib import Path

from drove.atomic_write import write_text_atomic

logger = logging.getLogger(__name__)

_RELEASES_API_TEMPLATE = "https://api.github.com/repos/{repo}/releases/latest"
RELEASES_API_URL = _RELEASES_API_TEMPLATE.format(repo="cleanunicorn/drove")
CHECK_INTERVAL_SECONDS = 24 * 60 * 60
REQUEST_TIMEOUT_SECONDS = 3.0
_CACHE_VERSION = 1

# Match strict major.minor(.patch...) releases, rejecting pre-release/dev suffixes.
_STABLE_VERSION_RE = re.compile(r"^v?(\d+(?:\.\d+)+)$")
# Match current version with optional pre-release/dev suffix (e.g. 0.33.1.dev0 or 0.34.0rc1).
_CURRENT_VERSION_RE = re.compile(r"^v?(\d+(?:\.\d+)+)(.*)$")


@dataclass(frozen=True)
class UpdateInfo:
    """Details about an available drove update."""

    current_version: str
    latest_version: str
    release_url: str | None = None


def _parse_release_tuple(raw: str) -> tuple[int, ...] | None:
    """Parse a stable release version string like ``v0.34.0`` or ``0.34.0``."""
    match = _STABLE_VERSION_RE.match(raw.strip())
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _parse_current_version(raw: str) -> tuple[tuple[int, ...], bool] | None:
    """Parse an installed version string into ``(numeric_parts, is_prerelease)``."""
    match = _CURRENT_VERSION_RE.match(raw.strip())
    if not match:
        return None
    parts = tuple(int(part) for part in match.group(1).split("."))
    suffix = match.group(2).strip()
    is_prerelease = bool(suffix) and not suffix.startswith("+")
    return parts, is_prerelease


def is_newer_version(current: str, latest: str) -> bool:
    """Return True when *latest* is a stable release strictly newer than *current*."""
    parsed_current = _parse_current_version(current)
    parsed_latest = _parse_release_tuple(latest)
    if parsed_current is None or parsed_latest is None:
        return False

    cur_parts, cur_is_pre = parsed_current
    width = max(len(cur_parts), len(parsed_latest))
    cur_padded = cur_parts + (0,) * (width - len(cur_parts))
    lat_padded = parsed_latest + (0,) * (width - len(parsed_latest))

    if lat_padded != cur_padded:
        return lat_padded > cur_padded
    # Same numeric version: a final release is newer than a pre-release (e.g. 0.34.0rc1 -> 0.34.0).
    return cur_is_pre


def _read_last_checked(cache_path: Path) -> float | None:
    """Return the cached ``checked_at`` epoch timestamp, or None if missing/invalid."""
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except OSError, UnicodeDecodeError, ValueError:
        return None
    if not isinstance(data, dict):
        return None
    checked_at = data.get("checked_at")
    if isinstance(checked_at, bool) or not isinstance(checked_at, int | float):
        return None
    return float(checked_at)


def _write_cache(
    cache_path: Path,
    *,
    checked_at: float,
    latest_version: str,
    release_url: str | None,
) -> None:
    """Persist the latest check timestamp and release metadata atomically."""
    payload = {
        "version": _CACHE_VERSION,
        "checked_at": checked_at,
        "latest_version": latest_version,
        "release_url": release_url,
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(cache_path, json.dumps(payload, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.debug("Could not write update check cache %s: %s", cache_path, exc)


def _installed_version() -> str | None:
    try:
        return _package_version("drove")
    except PackageNotFoundError:
        return None


def _request_headers(version: str | None) -> dict[str, str]:
    return {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"drove/{version}" if version else "drove",
    }


def _stable_tag(data: object) -> str | None:
    """Return the tag of a published, stable release from a GitHub API response."""
    if not isinstance(data, dict) or data.get("draft") or data.get("prerelease"):
        return None
    raw_tag = data.get("tag_name")
    if not isinstance(raw_tag, str) or _parse_release_tuple(raw_tag) is None:
        return None
    return raw_tag.strip()


def latest_release_tag(repo: str, *, timeout: float = 10.0) -> str | None:
    """Return the latest published release tag of a GitHub ``owner/name`` repository.

    Returns None if the repository has no stable release. Raises OSError if
    GitHub cannot be reached or gives an unusable answer.
    """
    import httpx

    try:
        response = httpx.get(
            _RELEASES_API_TEMPLATE.format(repo=repo),
            headers=_request_headers(_installed_version()),
            timeout=timeout,
            follow_redirects=True,
        )
        if response.status_code == httpx.codes.NOT_FOUND:
            return None
        response.raise_for_status()
        data = response.json()
        tag = data.get("tag_name") if isinstance(data, dict) else None
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError("the response did not contain a release tag")
        return _stable_tag(data)
    except (httpx.HTTPError, ValueError) as exc:
        raise OSError(f"Could not look up the latest release of {repo}: {exc}") from exc


async def check_for_update(
    cache_path: Path,
    *,
    current_version: str | None = None,
    interval_seconds: float = CHECK_INTERVAL_SECONDS,
    now: float | None = None,
    api_url: str = RELEASES_API_URL,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
) -> UpdateInfo | None:
    """Check GitHub for a newer drove release if at least *interval_seconds* have elapsed.

    Returns an :class:`UpdateInfo` when a newer stable release is found, or ``None``
    when up to date, checked recently, or when the check fails. Never raises.
    """
    current = current_version if current_version is not None else _installed_version()
    if not current:
        return None

    timestamp = time.time() if now is None else now
    last_checked = _read_last_checked(cache_path)
    if last_checked is not None and 0 <= (timestamp - last_checked) < interval_seconds:
        return None

    import httpx

    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            response = await client.get(api_url, headers=_request_headers(current))
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, OSError, ValueError) as exc:
        logger.debug("Update check failed: %s", exc)
        return None

    tag = _stable_tag(data)
    if tag is None:
        return None
    latest = tag.removeprefix("v")

    raw_url = data.get("html_url")
    release_url = raw_url.strip() if isinstance(raw_url, str) and raw_url.strip() else None

    _write_cache(
        cache_path,
        checked_at=timestamp,
        latest_version=latest,
        release_url=release_url,
    )

    if is_newer_version(current, latest):
        return UpdateInfo(
            current_version=current,
            latest_version=latest,
            release_url=release_url,
        )
    return None
