"""Tests for scripts/install_llama.py (make install-llama)."""

from __future__ import annotations

import ast
import hashlib
import http.client
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.request import Request

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "install_llama.py"
API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
DOWNLOAD = "https://github.com/ggml-org/llama.cpp/releases/download"
POINTER = "nightly-tag.txt"
CPU = "llama-b13368-bin-ubuntu-x64.tar.gz"
CUDA = "llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDART = f"cudart-{CUDA}"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("install_llama", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


install_llama = _load_module()


def _release(tag: str, files: dict[str, bytes], *, prerelease: bool = False) -> dict[str, Any]:
    return {
        "tag_name": tag,
        "draft": False,
        "prerelease": prerelease,
        "assets": [
            {
                "name": name,
                "browser_download_url": f"{DOWNLOAD}/{tag}/{name}",
                "size": len(body),
                "digest": f"sha256:{hashlib.sha256(body).hexdigest()}",
            }
            for name, body in files.items()
        ],
    }


class GitHub:
    """Serve release JSON and binary bodies offline. Unexpected requests fail the test."""

    def __init__(self) -> None:
        self.responses: dict[str, Any] = {}
        self.requests: list[str] = []

    def publish(
        self,
        tag: str,
        files: dict[str, bytes],
        *,
        endpoint: str = "latest",
        prerelease: bool = False,
    ) -> dict[str, Any]:
        release = _release(tag, files, prerelease=prerelease)
        self.responses[f"{API}/{endpoint}"] = release
        for asset in release["assets"]:
            self.responses[asset["browser_download_url"]] = files[asset["name"]]
        return release

    def open(self, request: Request, *, timeout: float) -> io.BytesIO:
        url = request.full_url
        self.requests.append(url)
        if url.startswith(f"{API}/"):
            assert request.get_header("Authorization") == "Bearer fixture-token"
            assert "Authorization" not in request.headers  # Never forwarded on redirects.
        else:
            assert request.get_header("Authorization") is None
        body = self.responses[url]
        if isinstance(body, Exception):
            raise body
        return io.BytesIO(body if isinstance(body, bytes) else json.dumps(body).encode())


@pytest.fixture(autouse=True)
def github(monkeypatch: pytest.MonkeyPatch) -> GitHub:
    github = GitHub()
    monkeypatch.setenv("GITHUB_TOKEN", "fixture-token")
    monkeypatch.setattr(install_llama.urllib.request, "urlopen", github.open)
    return github


def _sample_releases() -> list[Any]:
    asset_names = [
        "cudart-llama-b13101-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "cudart-llama-b13101-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "llama-b13101-bin-macos-arm64.tar.gz",
        "llama-b13101-bin-macos-x64.tar.gz",
        "llama-b13101-bin-ubuntu-arm64.tar.gz",
        "llama-b13101-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "llama-b13101-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "llama-b13101-bin-ubuntu-rocm-10.0-x64.tar.gz",
        "llama-b13101-bin-ubuntu-vulkan-x64.tar.gz",
        "llama-b13101-bin-ubuntu-x64.tar.gz",
    ]
    return [
        install_llama._parse_release(_release("v1.1.1", {})),
        install_llama._parse_release(_release("b13101", dict.fromkeys(asset_names, b"archive"))),
    ]


def _make_tarball(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o755 if name.endswith("llama-server") else 0o644
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize("minor", [12, 13])
def test_standalone_installer_parses_on_system_python(minor: int) -> None:
    """Make can run this script before Drove's Python 3.14 is installed."""
    ast.parse(SCRIPT_PATH.read_text("utf-8"), filename=str(SCRIPT_PATH), feature_version=(3, minor))


def test_normalize_arch() -> None:
    assert install_llama.normalize_arch("x86_64") == "x64"
    assert install_llama.normalize_arch("aarch64") == "arm64"
    assert install_llama.normalize_arch("arm64") == "arm64"
    assert install_llama.normalize_arch("riscv64") is None


def test_select_release_skips_empty_releases() -> None:
    selected = install_llama.select_release_asset(
        _sample_releases(),
        system="Darwin",
        arch="arm64",
        backend="auto",
    )
    assert selected is not None
    assert selected.tag == "b13101"
    assert selected.backend == "metal"
    assert selected.primary.name == "llama-b13101-bin-macos-arm64.tar.gz"
    assert selected.cudart is None


def test_select_linux_cuda_respects_driver_version_and_pairs_cudart() -> None:
    selected_12 = install_llama.select_release_asset(
        _sample_releases(),
        system="Linux",
        arch="x64",
        backend="cuda",
        driver_cuda=(12, 9),
    )
    assert selected_12 is not None
    assert selected_12.primary.name == "llama-b13101-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert selected_12.cudart is not None
    assert selected_12.cudart.name == "cudart-llama-b13101-bin-ubuntu-cuda-12.8-x64.tar.gz"

    selected_13 = install_llama.select_release_asset(
        _sample_releases(),
        system="Linux",
        arch="x64",
        backend="cuda",
        driver_cuda=(13, 5),
    )
    assert selected_13 is not None
    assert selected_13.primary.name == "llama-b13101-bin-ubuntu-cuda-13.5-x64.tar.gz"
    assert selected_13.cudart is not None
    assert selected_13.cudart.name == "cudart-llama-b13101-bin-ubuntu-cuda-13.5-x64.tar.gz"


def test_select_linux_rocm_vulkan_and_cpu() -> None:
    releases = _sample_releases()
    rocm = install_llama.select_release_asset(releases, system="Linux", arch="x64", backend="rocm")
    assert rocm and rocm.primary.name == "llama-b13101-bin-ubuntu-rocm-10.0-x64.tar.gz"

    vulkan = install_llama.select_release_asset(
        releases, system="Linux", arch="x64", backend="vulkan"
    )
    assert vulkan and vulkan.primary.name == "llama-b13101-bin-ubuntu-vulkan-x64.tar.gz"

    cpu = install_llama.select_release_asset(releases, system="Linux", arch="arm64", backend="cpu")
    assert cpu and cpu.primary.name == "llama-b13101-bin-ubuntu-arm64.tar.gz"


def test_install_from_archives_extracts_merges_cudart_and_symlinks(tmp_path: Path) -> None:
    primary = _make_tarball(
        tmp_path / "primary.tar.gz",
        {
            "llama-b13101/llama-server": b"#!/bin/sh\necho ok\n",
            "llama-b13101/libllama.so": b"so-bytes",
        },
    )
    cudart = _make_tarball(
        tmp_path / "cudart.tar.gz",
        {
            "cudart/libcudart.so.12": b"cuda-bytes",
        },
    )
    install_dir = tmp_path / "share" / "llama.cpp"
    bin_dir = tmp_path / "bin"

    # Python 3.14's default would hide a missing filter on older interpreters.
    with patch.object(
        tarfile.TarFile, "extractall", autospec=True, side_effect=tarfile.TarFile.extractall
    ) as extract:
        symlink = install_llama.install_from_archives(
            primary,
            install_dir=install_dir,
            bin_dir=bin_dir,
            cudart_archive=cudart,
        )
    assert [call.kwargs["filter"] for call in extract.call_args_list] == ["data", "data"]

    assert symlink == bin_dir / "llama-server"
    assert symlink.is_symlink()
    resolved = symlink.resolve()
    assert resolved == (install_dir / "llama-b13101" / "llama-server").resolve()
    assert (resolved.parent / "libllama.so").read_bytes() == b"so-bytes"
    assert (resolved.parent / "libcudart.so.12").read_bytes() == b"cuda-bytes"


def test_extract_tarball_refuses_missing_data_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _make_tarball(tmp_path / "primary.tar.gz", {"llama-server": b"binary"})
    monkeypatch.delattr(tarfile, "data_filter")
    with patch.object(tarfile.TarFile, "extractall") as extract:
        with pytest.raises(RuntimeError, match=r"tarfile\.data_filter"):
            install_llama.extract_tarball(archive, tmp_path / "stage")
    extract.assert_not_called()


@pytest.mark.parametrize("unsafe", ["primary", "cudart"])
def test_unsafe_archive_preserves_existing_installation(tmp_path: Path, unsafe: str) -> None:
    install_dir = tmp_path / "share" / "llama.cpp"
    install_dir.mkdir(parents=True)
    existing = install_dir / "llama-server"
    existing.write_bytes(b"installed")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    link = bin_dir / "llama-server"
    link.symlink_to(existing)

    primary = tmp_path / "primary.tar.gz"
    cudart = None
    if unsafe == "primary":
        _make_tarball(primary, {"../../llama.cpp/llama-server": b"bad"})
    else:
        _make_tarball(primary, {"new/llama-server": b"new"})
        cudart = tmp_path / "cudart.tar.gz"
        with tarfile.open(cudart, "w:gz") as tar:
            member = tarfile.TarInfo("libcudart.so")
            member.type = tarfile.SYMTYPE
            member.linkname = "../../llama.cpp/llama-server"
            tar.addfile(member)

    with pytest.raises(tarfile.FilterError):
        install_llama.install_from_archives(
            primary, install_dir=install_dir, bin_dir=bin_dir, cudart_archive=cudart
        )
    assert link.readlink() == existing
    assert existing.read_bytes() == b"installed"


def test_install_from_archives_raises_when_binary_missing(tmp_path: Path) -> None:
    archive = _make_tarball(tmp_path / "bad.tar.gz", {"README.txt": b"no binary"})
    with pytest.raises(RuntimeError, match="llama-server"):
        install_llama.install_from_archives(
            archive,
            install_dir=tmp_path / "share" / "llama.cpp",
            bin_dir=tmp_path / "bin",
        )


def test_main_reports_missing_filter_before_downloading(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delattr(tarfile, "data_filter")
    with (
        patch.object(install_llama.platform, "system", return_value="Linux"),
        patch.object(install_llama.platform, "machine", return_value="x86_64"),
        patch.object(install_llama.shutil, "which", return_value=None),
        patch.object(install_llama, "fetch_releases") as fetch,
    ):
        assert install_llama.main(["--backend", "cpu"]) == 1
    fetch.assert_not_called()
    assert "tarfile.data_filter" in capsys.readouterr().err


def _run_install(tmp_path: Path, backend: str = "auto") -> int:
    with (
        patch.object(install_llama.platform, "system", return_value="Linux"),
        patch.object(install_llama.platform, "machine", return_value="x86_64"),
        patch.object(install_llama, "detect_linux_backend", return_value=("cuda", (12, 9))),
        patch.object(install_llama, "detect_nvidia_cuda_version", return_value=(12, 9)),
    ):
        args = ["--backend", backend, "--force", "--install-dir", str(tmp_path / "llama.cpp")]
        return install_llama.main([*args, "--bin-dir", str(tmp_path / "bin")])


def _assert_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], message: str, *, backend: str = "auto"
) -> None:
    existing = tmp_path / "llama.cpp" / "llama-server"
    existing.parent.mkdir()
    existing.write_bytes(b"installed")
    link = tmp_path / "bin" / "llama-server"
    link.parent.mkdir()
    link.symlink_to(existing)
    with (
        patch.object(install_llama, "extract_tarball") as extract,
        patch.object(install_llama, "verify_llama_server") as verify,
    ):
        assert _run_install(tmp_path, backend) == 1
    assert message in capsys.readouterr().err
    extract.assert_not_called()
    verify.assert_not_called()
    assert link.readlink() == existing
    assert existing.read_bytes() == b"installed"


@pytest.mark.parametrize("flag", ["draft", "prerelease"])
def test_main_refuses_unstable_latest_even_for_cpu_fallback(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    release = github.publish("b13368", {CPU: b"archive", POINTER: b"b13368\n"})
    release[flag] = True
    _assert_rejected(tmp_path, capsys, "could not resolve the stable llama.cpp release")
    assert github.requests == [f"{API}/latest"]


def test_main_does_not_search_nightlies_for_a_missing_stable_build(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    github.publish("v1.2.0", {})
    _assert_rejected(tmp_path, capsys, "no stable llama.cpp archive")
    assert github.requests == [f"{API}/latest"]


@pytest.mark.parametrize("pointed", [False, True])
def test_main_auto_falls_back_to_verified_stable_cpu(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str], pointed: bool
) -> None:
    script = b'#!/bin/sh\ntest "$1" = --version && echo fixture-server\n'
    archive = _make_tarball(tmp_path / "cpu.tar.gz", {"bin/llama-server": script})
    files = {CPU: archive.read_bytes()}
    if pointed:
        github.publish("v1.2.0", {POINTER: b"b13368\n"})
        github.publish("b13368", files, endpoint="tags/b13368", prerelease=True)
    else:
        github.publish("v1.2.0", files)

    assert _run_install(tmp_path) == 0
    assert (tmp_path / "bin" / "llama-server").read_bytes() == script
    out = capsys.readouterr().out
    assert "fixture-server" in out
    assert f"llama.cpp {'b13368' if pointed else 'v1.2.0'} (cpu)" in out
    assert github.requests.count(f"{API}/latest") == 1
    assert _run_install(tmp_path, "cuda") == 1  # Explicit requests never fall back.
    assert "no stable llama.cpp archive" in capsys.readouterr().err


def test_main_rejects_corrupt_explicit_cpu_without_following_an_unused_pointer(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = github.publish("v1.2.0", {CPU: b"primary", POINTER: b"b13368\n"})
    release["assets"][1]["digest"] = None
    github.responses[f"{DOWNLOAD}/v1.2.0/{CPU}"] = b"corrupt"
    _assert_rejected(tmp_path, capsys, f"SHA-256 mismatch for {CPU}", backend="cpu")
    assert github.requests == [f"{API}/latest", f"{DOWNLOAD}/v1.2.0/{CPU}"]


@pytest.mark.parametrize("has_gpu", [True, False])
def test_auto_checks_pointed_build_for_gpu_before_stable_cpu_fallback(
    github: GitHub, tmp_path: Path, has_gpu: bool
) -> None:
    script = b"#!/bin/sh\necho fixture-server\n"
    archive = _make_tarball(tmp_path / "server.tar.gz", {"bin/llama-server": script}).read_bytes()
    github.publish("v1.2.0", {CPU: archive, POINTER: b"b13368\n"})
    github.publish(
        "b13368", {CUDA if has_gpu else CPU: archive}, endpoint="tags/b13368", prerelease=True
    )
    assert _run_install(tmp_path) == 0
    assert github.requests == [
        f"{API}/latest",
        f"{DOWNLOAD}/v1.2.0/{POINTER}",
        f"{API}/tags/b13368",
        f"{DOWNLOAD}/b13368/{CUDA}" if has_gpu else f"{DOWNLOAD}/v1.2.0/{CPU}",
    ]


@pytest.mark.parametrize("pointer", [b"b13368\n", b"b13368"])
def test_main_installs_only_the_stable_pointer_build_with_cudart(
    github: GitHub, tmp_path: Path, pointer: bytes
) -> None:
    primary = _make_tarball(tmp_path / "cuda.tar.gz", {"bin/llama-server": b"#!/bin/sh\necho ok\n"})
    runtime = _make_tarball(tmp_path / "runtime.tar.gz", {"lib/libcudart.so": b"cuda"})
    github.publish("v1.2.0", {POINTER: pointer})
    github.publish(
        "b13368",
        {CUDA: primary.read_bytes(), CUDART: runtime.read_bytes()},
        endpoint="tags/b13368",
        prerelease=True,
    )
    assert _run_install(tmp_path) == 0
    assert github.requests == [
        f"{API}/latest",
        f"{DOWNLOAD}/v1.2.0/{POINTER}",
        f"{API}/tags/b13368",
        f"{DOWNLOAD}/b13368/{CUDA}",
        f"{DOWNLOAD}/b13368/{CUDART}",
    ]
    link = tmp_path / "bin" / "llama-server"
    assert link.is_symlink()
    assert (link.resolve().parent / "libcudart.so").read_bytes() == b"cuda"


@pytest.mark.parametrize(
    "pointer",
    [b"", b"b", b"B1", b" b1", b"b1\n\n", b"b1\r\n", b"b1/other", b"https://evil.invalid/b1"],
)
def test_main_rejects_malformed_pointer(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str], pointer: bytes
) -> None:
    github.publish("v1.2.0", {POINTER: pointer})
    _assert_rejected(tmp_path, capsys, "Invalid nightly-tag.txt")


def test_main_bounds_pointer_download_independently_of_metadata(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = github.publish("v1.2.0", {POINTER: b"b" + b"1" * 1000})
    release["assets"][0]["size"] = 7
    _assert_rejected(tmp_path, capsys, "too large for nightly-tag.txt")


def test_main_rejects_foreign_pointer_url(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    release = github.publish("v1.2.0", {POINTER: b"b13368\n"})
    release["assets"][0]["browser_download_url"] = "https://evil.invalid/nightly-tag.txt"
    _assert_rejected(tmp_path, capsys, "invalid GitHub download URL for nightly-tag.txt")
    assert github.requests == [f"{API}/latest"]


@pytest.mark.parametrize(("tag", "draft"), [("b13368", True), ("b13369", False)])
def test_main_rejects_draft_or_wrong_pointer_target(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str], tag: str, draft: bool
) -> None:
    github.publish("v1.2.0", {POINTER: b"b13368\n"})
    build = github.publish(tag, {CPU: b"archive"}, endpoint="tags/b13368", prerelease=True)
    build["draft"] = draft
    _assert_rejected(tmp_path, capsys, "draft" if draft else "Expected llama.cpp build b13368")
    assert github.requests[-1] == f"{API}/tags/b13368"


@pytest.mark.parametrize("name", [POINTER, CUDA, CUDART])
@pytest.mark.parametrize(
    "digest",
    [
        None,
        42,
        "sha512:" + "a" * 64,
        "sha256:abc",
        "sha256:" + "z" * 64,
        "sha256:" + "0" * 64 + "\n",
    ],
)
def test_main_rejects_missing_or_malformed_digest(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, digest: Any
) -> None:
    files = {POINTER: b"b13368\n"} if name == POINTER else {CUDA: b"primary", CUDART: b"runtime"}
    release = github.publish("v1.2.0", files)
    asset = next(item for item in release["assets"] if item["name"] == name)
    if digest is None:
        del asset["digest"]
    else:
        asset["digest"] = digest
    _assert_rejected(tmp_path, capsys, f"invalid GitHub SHA-256 digest for {name}")
    assert github.requests == [f"{API}/latest"]


@pytest.mark.parametrize("name", [POINTER, CUDA, CUDART])
def test_main_verifies_every_download_before_any_extraction(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    github.publish("v1.2.0", {POINTER: b"b13368\n"})
    github.publish(
        "b13368",
        {CUDA: b"primary", CUDART: b"runtime", CPU: b"fallback"},
        endpoint="tags/b13368",
        prerelease=True,
    )
    if name == POINTER:
        github.responses[f"{DOWNLOAD}/v1.2.0/{POINTER}"] = b"b13369\n"
    else:
        github.responses[f"{DOWNLOAD}/b13368/{name}"] += b"corrupt"
    _assert_rejected(tmp_path, capsys, f"SHA-256 mismatch for {name}")
    assert github.requests[-1].endswith(f"/{name}")


def test_main_reports_incomplete_http_response(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    github.publish("b13368", {CPU: b"archive"})
    github.responses[f"{DOWNLOAD}/b13368/{CPU}"] = http.client.IncompleteRead(b"partial")
    _assert_rejected(tmp_path, capsys, "IncompleteRead")


def test_main_reports_truncated_download(
    github: GitHub, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    existing = tmp_path / "llama.cpp" / "llama-server"
    existing.parent.mkdir()
    existing.write_bytes(b"installed")
    # Even a digest-matching file may be invalid. Only gzip magic bytes were published.
    github.publish("b13368", {CPU: b"\x1f\x8b"})
    assert _run_install(tmp_path, "cpu") == 1
    assert "llama.cpp installation failed" in capsys.readouterr().err
    assert existing.read_bytes() == b"installed"


def test_main_skips_when_already_installed(capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch.object(install_llama.platform, "system", return_value="Linux"),
        patch.object(install_llama.shutil, "which", return_value="/usr/local/bin/llama-server"),
        patch.object(
            install_llama, "verify_llama_server", return_value=(True, "version: 1.1.1-dev")
        ),
    ):
        rc = install_llama.main([])
    assert rc == 0
    out = capsys.readouterr().out
    assert "already installed" in out


def test_verify_llama_server_reports_libgomp_hint() -> None:
    class FakeResult:
        returncode = 127
        stdout = ""
        stderr = (
            "llama-server: error while loading shared libraries: libgomp.so.1: "
            "cannot open shared object file: No such file or directory"
        )

    with patch.object(install_llama.subprocess, "run", return_value=FakeResult()):
        ok, detail = install_llama.verify_llama_server(Path("/tmp/llama-server"))
    assert not ok
    assert "libgomp1" in detail


def test_main_uses_brew_on_macos() -> None:
    def fake_which(name: str) -> str | None:
        return "/opt/homebrew/bin/brew" if name == "brew" else None

    with (
        patch.object(install_llama.platform, "system", return_value="Darwin"),
        patch.object(install_llama.shutil, "which", side_effect=fake_which),
        patch.object(install_llama.subprocess, "run") as mock_run,
    ):
        mock_run.return_value.returncode = 0
        rc = install_llama.main([])

    assert rc == 0
    mock_run.assert_called_once_with(
        ["/opt/homebrew/bin/brew", "install", "llama.cpp"], check=False
    )


def test_main_rejects_unsupported_os(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(install_llama.platform, "system", return_value="Windows"):
        rc = install_llama.main([])
    assert rc == 1
    assert "unsupported OS" in capsys.readouterr().err
