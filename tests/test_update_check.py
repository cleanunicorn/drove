"""Tests for the 24-hour cached GitHub update check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from drove.update_check import (
    CHECK_INTERVAL_SECONDS,
    UpdateInfo,
    check_for_update,
    is_newer_version,
    latest_release_tag,
)


@pytest.mark.parametrize(
    ("current", "latest", "expected"),
    [
        ("0.33.1", "0.34.0", True),
        ("0.33.1", "v0.34.0", True),
        ("0.33.1", "1.0.0", True),
        ("0.33.1", "0.33.2", True),
        ("0.33.1", "0.33.1", False),
        ("0.33.1", "0.33.0", False),
        ("0.33.1", "0.32.9", False),
        ("0.34.0rc1", "0.34.0", True),
        ("0.34.0.dev0", "0.34.0", True),
        ("0.34.0rc1", "0.33.9", False),
        ("0.33.1", "0.34.0-rc.1", False),
        ("0.33.1", "not-a-version", False),
        ("not-a-version", "0.34.0", False),
        ("0.33.1", "", False),
    ],
)
def test_is_newer_version(current: str, latest: str, expected: bool) -> None:
    assert is_newer_version(current, latest) is expected


def _mock_client(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> list[str]:
    calls: list[str] = []

    class _FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def get(self, url: str, **kwargs: Any) -> httpx.Response:
            calls.append(url)
            return handler(url, kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    return calls


async def test_check_finds_newer_release_and_caches_for_24h(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "update-check.json"

    def ok(url: str, _kwargs: Any) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "tag_name": "v0.34.0",
                "html_url": "https://github.com/cleanunicorn/drove/releases/tag/v0.34.0",
                "draft": False,
                "prerelease": False,
            },
            request=httpx.Request("GET", url),
        )

    calls = _mock_client(monkeypatch, ok)
    t0 = 1_700_000_000.0

    result = await check_for_update(cache, current_version="0.33.1", now=t0)
    assert result == UpdateInfo(
        current_version="0.33.1",
        latest_version="0.34.0",
        release_url="https://github.com/cleanunicorn/drove/releases/tag/v0.34.0",
    )
    assert len(calls) == 1
    stored = json.loads(cache.read_text(encoding="utf-8"))
    assert stored["checked_at"] == t0
    assert stored["latest_version"] == "0.34.0"

    # Within 24h: no network request, no repeated prompt.
    again = await check_for_update(
        cache, current_version="0.33.1", now=t0 + CHECK_INTERVAL_SECONDS - 60
    )
    assert again is None
    assert len(calls) == 1

    # After 24h: checks again.
    later = await check_for_update(
        cache, current_version="0.33.1", now=t0 + CHECK_INTERVAL_SECONDS + 1
    )
    assert later == result
    assert len(calls) == 2


async def test_check_returns_none_when_up_to_date_and_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "update-check.json"

    def ok(url: str, _kwargs: Any) -> httpx.Response:
        return httpx.Response(
            200,
            json={"tag_name": "v0.33.1"},
            request=httpx.Request("GET", url),
        )

    calls = _mock_client(monkeypatch, ok)
    t0 = 1_700_000_000.0

    assert await check_for_update(cache, current_version="0.33.1", now=t0) is None
    assert len(calls) == 1
    assert cache.is_file()


@pytest.mark.parametrize(
    "payload", [{"tag_name": "v0.34.0", "draft": True}, {"tag_name": "v0.34.0", "prerelease": True}]
)
async def test_check_ignores_draft_and_prerelease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]
) -> None:
    cache = tmp_path / "update-check.json"

    def ok(url: str, _kwargs: Any) -> httpx.Response:
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))

    _mock_client(monkeypatch, ok)
    assert await check_for_update(cache, current_version="0.33.1", now=1_700_000_000.0) is None


async def test_network_failure_returns_none_without_caching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "update-check.json"

    def fail(url: str, _kwargs: Any) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    _mock_client(monkeypatch, fail)
    assert await check_for_update(cache, current_version="0.33.1", now=1_700_000_000.0) is None
    assert not cache.exists()


async def test_corrupt_cache_is_ignored_and_rechecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "update-check.json"
    cache.write_text("{not json", encoding="utf-8")

    def ok(url: str, _kwargs: Any) -> httpx.Response:
        return httpx.Response(200, json={"tag_name": "v0.35.0"}, request=httpx.Request("GET", url))

    calls = _mock_client(monkeypatch, ok)
    result = await check_for_update(cache, current_version="0.33.1", now=1_700_000_000.0)
    assert result is not None
    assert result.latest_version == "0.35.0"
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("status", "body", "tag"),
    [
        (200, {"tag_name": "v0.65.0"}, "v0.65.0"),
        (200, {"tag_name": "v0.65.0-rc1"}, None),
        (404, {"message": "Not Found"}, None),
    ],
)
def test_latest_release_tag(
    monkeypatch: pytest.MonkeyPatch, status: int, body: dict[str, str], tag: str | None
) -> None:
    def get(url: str, **_kwargs: Any) -> httpx.Response:
        assert url == "https://api.github.com/repos/me/drove/releases/latest"
        return httpx.Response(status, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    assert latest_release_tag("me/drove") == tag


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(403),
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json={"message": "unexpected response"}),
        httpx.Response(200, json={"tag_name": ""}),
    ],
)
def test_latest_release_tag_reports_a_failed_lookup(
    monkeypatch: pytest.MonkeyPatch, response: httpx.Response
) -> None:
    response.request = httpx.Request("GET", "https://api.github.com")
    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: response)
    with pytest.raises(OSError, match="latest release of me/drove"):
        latest_release_tag("me/drove")
