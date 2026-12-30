"""Offline unit tests for prebuilt Go release binary resolution and verification."""

from __future__ import annotations

import ast
import gzip
import hashlib
import io
import json
import os
import runpy
import tarfile
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

from drove import chat_binary, go_release, proxy_binary

ROOT = Path(__file__).resolve().parents[1]


def _make_archive(member_name: str, payload: bytes, *, extra_member: bool = False) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            info = tarfile.TarInfo(name=member_name)
            info.size = len(payload)
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(payload))
            if extra_member:
                extra = tarfile.TarInfo(name="extra")
                extra.size = 1
                tar.addfile(extra, io.BytesIO(b"x"))
    return buf.getvalue()


def test_release_script_source_digests_match_runtime_digests() -> None:
    release = runpy.run_path(str(ROOT / "scripts/release.py"))
    assert release["chat_source_digest"](ROOT / "go/chat") == go_release.chat_source_digest(
        ROOT / "go/chat"
    )
    assert release["proxy_source_digest"](ROOT / "go") == go_release.proxy_source_digest(
        ROOT / "go"
    )


@pytest.mark.parametrize("path", ["scripts/release.py", "src/drove/go_release.py"])
def test_release_preparation_parses_on_python_312(path: str) -> None:
    """Semantic-release runs these on 3.12, while the rest of Drove needs 3.14."""
    ast.parse((ROOT / path).read_text("utf-8"), feature_version=(3, 12))


def test_download_prebuilt_binary_verifies_manifest_and_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(go_release.DISABLE_PREBUILT_ENV, raising=False)
    monkeypatch.setattr(go_release, "_package_version", lambda: "0.62.0")
    monkeypatch.setattr(go_release, "current_go_platform", lambda: ("linux", "amd64"))

    binary_bytes = b"#!/bin/sh\necho prebuilt-ok\n"
    archive_bytes = _make_archive("drove-chat", binary_bytes)
    asset = go_release.archive_name("drove-chat", "0.62.0", "linux", "amd64")
    digest = "a" * 64
    manifest = {
        "version": "0.62.0",
        "sources": {"drove-chat": digest},
        "assets": {asset: hashlib.sha256(archive_bytes).hexdigest()},
    }
    responses = {
        f"{go_release.DEFAULT_RELEASE_BASE_URL}/v0.62.0/{go_release.MANIFEST_FILENAME}": (
            json.dumps(manifest).encode()
        ),
        f"{go_release.DEFAULT_RELEASE_BASE_URL}/v0.62.0/{asset}": archive_bytes,
    }

    def fake_fetch(url: str, *, timeout: float, max_bytes: int) -> bytes:
        return responses[url]

    monkeypatch.setattr(go_release, "_fetch_bytes", fake_fetch)
    target = tmp_path / "cache" / "drove-chat"
    result = go_release.download_prebuilt_binary(
        binary_name="drove-chat", source_digest=digest, target=target
    )
    assert result == target
    assert target.read_bytes() == binary_bytes
    assert os.access(target, os.X_OK)


def test_download_prebuilt_skips_when_source_digest_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(go_release.DISABLE_PREBUILT_ENV, raising=False)
    monkeypatch.setattr(go_release, "_package_version", lambda: "0.62.0")
    monkeypatch.setattr(go_release, "current_go_platform", lambda: ("linux", "amd64"))

    manifest = {
        "version": "0.62.0",
        "sources": {"drove-chat": "b" * 64},
        "assets": {"drove-chat-v0.62.0-linux-amd64.tar.gz": "c" * 64},
    }
    monkeypatch.setattr(go_release, "_fetch_bytes", lambda url, **_: json.dumps(manifest).encode())
    target = tmp_path / "cache" / "drove-chat"
    assert (
        go_release.download_prebuilt_binary(
            binary_name="drove-chat", source_digest="a" * 64, target=target
        )
        is None
    )
    assert not target.exists()


def test_download_prebuilt_rejects_bad_checksum_and_unsafe_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(go_release.DISABLE_PREBUILT_ENV, raising=False)
    monkeypatch.setattr(go_release, "_package_version", lambda: "0.62.0")
    monkeypatch.setattr(go_release, "current_go_platform", lambda: ("linux", "amd64"))
    asset = go_release.archive_name("drove-proxy", "0.62.0", "linux", "amd64")
    digest = "a" * 64

    # Bad checksum
    manifest = {
        "version": "0.62.0",
        "sources": {"drove-proxy": digest},
        "assets": {asset: "0" * 64},
    }
    responses = {
        f"{go_release.DEFAULT_RELEASE_BASE_URL}/v0.62.0/{go_release.MANIFEST_FILENAME}": (
            json.dumps(manifest).encode()
        ),
        f"{go_release.DEFAULT_RELEASE_BASE_URL}/v0.62.0/{asset}": _make_archive(
            "drove-proxy", b"bin"
        ),
    }
    monkeypatch.setattr(go_release, "_fetch_bytes", lambda url, **_: responses[url])
    target = tmp_path / "cache" / "drove-proxy"
    assert (
        go_release.download_prebuilt_binary(
            binary_name="drove-proxy", source_digest=digest, target=target
        )
        is None
    )
    assert not target.exists()

    # Path traversal / unexpected member name inside archive
    bad_archive = _make_archive("../evil", b"bin")
    manifest["assets"][asset] = hashlib.sha256(bad_archive).hexdigest()
    responses[f"{go_release.DEFAULT_RELEASE_BASE_URL}/v0.62.0/{go_release.MANIFEST_FILENAME}"] = (
        json.dumps(manifest).encode()
    )
    responses[f"{go_release.DEFAULT_RELEASE_BASE_URL}/v0.62.0/{asset}"] = bad_archive
    assert (
        go_release.download_prebuilt_binary(
            binary_name="drove-proxy", source_digest=digest, target=target
        )
        is None
    )
    assert not target.exists()


def test_fetch_bytes_refuses_non_https() -> None:
    with pytest.raises(urllib.error.URLError, match="non-HTTPS"):
        go_release._fetch_bytes("http://example.com/manifest.json", timeout=1.0, max_bytes=1024)


def test_download_prebuilt_handles_incomplete_http_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.client

    monkeypatch.delenv(go_release.DISABLE_PREBUILT_ENV, raising=False)
    monkeypatch.setattr(go_release, "_package_version", lambda: "0.62.0")
    monkeypatch.setattr(go_release, "current_go_platform", lambda: ("linux", "amd64"))

    def interrupted(url: str, *, timeout: float, max_bytes: int) -> bytes:
        raise http.client.IncompleteRead(b"partial", expected=100)

    monkeypatch.setattr(go_release, "_fetch_bytes", interrupted)
    target = tmp_path / "cache" / "drove-chat"
    assert (
        go_release.download_prebuilt_binary(
            binary_name="drove-chat", source_digest="a" * 64, target=target
        )
        is None
    )
    assert not target.exists()


@pytest.mark.parametrize(
    ("failure", "remembered"),
    [
        (urllib.error.URLError(TimeoutError("timed out")), True),
        (TimeoutError("read timed out"), True),
        (urllib.error.URLError(ConnectionRefusedError()), False),
    ],
)
def test_download_prebuilt_waits_for_an_unresponsive_host_only_once(
    failure: OSError,
    remembered: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(go_release.DISABLE_PREBUILT_ENV, raising=False)
    monkeypatch.delenv(go_release.RELEASE_BASE_URL_ENV, raising=False)
    monkeypatch.setattr(go_release, "_package_version", lambda: "0.62.0")
    monkeypatch.setattr(go_release, "current_go_platform", lambda: ("linux", "amd64"))
    calls: list[str] = []

    def fail(url: str, *, timeout: float, max_bytes: int) -> bytes:
        calls.append(url)
        raise failure

    monkeypatch.setattr(go_release, "_fetch_bytes", fail)
    target = tmp_path / "cache" / "drove-proxy"

    def attempt(**kwargs: bool) -> None:
        result = go_release.download_prebuilt_binary(
            binary_name="drove-proxy", source_digest="a" * 64, target=target, **kwargs
        )
        assert result is None

    attempt()
    assert "Checking for a prebuilt drove-proxy" in capsys.readouterr().err
    attempt()
    assert len(calls) == (1 if remembered else 2)
    if not remembered:
        return

    # Another mirror, or the same one after an hour, is tried again.
    marker = target.parent / go_release._TIMEOUT_MARKER
    expired = marker.stat().st_mtime - go_release._TIMEOUT_RETRY_SECONDS - 1
    os.utime(marker, (expired, expired))
    attempt()
    assert len(calls) == 2
    monkeypatch.setenv(go_release.RELEASE_BASE_URL_ENV, "https://mirror.example")
    attempt()
    assert len(calls) == 3

    # So is a caller that has nothing else to fall back on.
    attempt(skip_after_timeout=False)
    assert len(calls) == 4


def test_bundled_client_and_proxy_prefer_prebuilt_over_local_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv(proxy_binary.PROXY_BIN_ENV, raising=False)

    chat_src = tmp_path / "pkg/_go_chat"
    chat_src.mkdir(parents=True)
    for name in ("go.mod", "go.sum", "main.go"):
        (chat_src / name).write_text(name)
    monkeypatch.setattr(chat_binary, "__file__", str(chat_src.parent / "chat_binary.py"))

    proxy_src = tmp_path / "pkg/_go_proxy"
    (proxy_src / "cmd/drove-proxy").mkdir(parents=True)
    (proxy_src / "internal/proxy").mkdir(parents=True)
    (proxy_src / "go.mod").write_text("module example.com/test\n\ngo 1.25.0\n")
    (proxy_src / "cmd/drove-proxy/main.go").write_text("package main\n")
    monkeypatch.setattr(proxy_binary, "__file__", str(proxy_src.parent / "proxy_binary.py"))

    def fake_download(
        *, binary_name: str, source_digest: str, target: Path, **kwargs: bool
    ) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"#!/bin/sh\nexit 0\n")
        target.chmod(0o755)
        return target

    with (
        patch.object(chat_binary, "download_prebuilt_binary", side_effect=fake_download),
        patch.object(proxy_binary, "download_prebuilt_binary", side_effect=fake_download),
        patch("subprocess.run") as run,
    ):
        chat_bin = chat_binary.bundled_client()
        proxy_bin = proxy_binary.resolve_proxy_binary()

    assert chat_bin.is_file() and chat_bin.name == "drove-chat"
    assert proxy_bin.is_file() and proxy_bin.name == "drove-proxy"
    run.assert_not_called()


def test_prebuilt_client_returns_cached_or_none_without_invoking_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    chat_src = tmp_path / "pkg/_go_chat"
    chat_src.mkdir(parents=True)
    for name in ("go.mod", "go.sum", "main.go"):
        (chat_src / name).write_text(name)
    monkeypatch.setattr(chat_binary, "__file__", str(chat_src.parent / "chat_binary.py"))

    with (
        patch.object(chat_binary, "download_prebuilt_binary", return_value=None),
        patch("subprocess.run") as run,
    ):
        assert chat_binary.prebuilt_client() is None
    run.assert_not_called()

    def fake_download(*, binary_name: str, source_digest: str, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"#!/bin/sh\nexit 0\n")
        target.chmod(0o755)
        return target

    with (
        patch.object(chat_binary, "download_prebuilt_binary", side_effect=fake_download),
        patch("subprocess.run") as run,
    ):
        found = chat_binary.prebuilt_client()
        assert found is not None and found.is_file()
        # Second call hits the cache directly without downloading again.
        with patch.object(
            chat_binary, "download_prebuilt_binary", side_effect=AssertionError("should use cache")
        ):
            assert chat_binary.prebuilt_client() == found
    run.assert_not_called()
