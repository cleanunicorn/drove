"""Tests for scripts/install_llama.py (make install-llama)."""

from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "install_llama.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("install_llama", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


install_llama = _load_module()


def _sample_releases() -> list[dict[str, Any]]:
    base = "https://example.invalid/releases/b13101"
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
        {"tag_name": "v1.1.1", "draft": False, "assets": []},
        {
            "tag_name": "b99999",
            "draft": True,
            "assets": [
                {
                    "name": "llama-b99999-bin-ubuntu-x64.tar.gz",
                    "browser_download_url": f"{base}/draft.tar.gz",
                }
            ],
        },
        {
            "tag_name": "b13101",
            "draft": False,
            "assets": [
                {"name": name, "browser_download_url": f"{base}/{name}"} for name in asset_names
            ],
        },
    ]


def _make_tarball(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o755 if name.endswith("llama-server") else 0o644
            tar.addfile(info, io.BytesIO(data))
    return path


def test_normalize_arch() -> None:
    assert install_llama.normalize_arch("x86_64") == "x64"
    assert install_llama.normalize_arch("aarch64") == "arm64"
    assert install_llama.normalize_arch("arm64") == "arm64"
    assert install_llama.normalize_arch("riscv64") is None


def test_select_release_skips_empty_and_draft_releases() -> None:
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

    symlink = install_llama.install_from_archives(
        primary,
        install_dir=install_dir,
        bin_dir=bin_dir,
        cudart_archive=cudart,
    )

    assert symlink == bin_dir / "llama-server"
    assert symlink.is_symlink()
    resolved = symlink.resolve()
    assert resolved == (install_dir / "llama-b13101" / "llama-server").resolve()
    assert (resolved.parent / "libllama.so").read_bytes() == b"so-bytes"
    assert (resolved.parent / "libcudart.so.12").read_bytes() == b"cuda-bytes"


def test_install_from_archives_raises_when_binary_missing(tmp_path: Path) -> None:
    archive = _make_tarball(tmp_path / "bad.tar.gz", {"README.txt": b"no binary"})
    with pytest.raises(RuntimeError, match="llama-server"):
        install_llama.install_from_archives(
            archive,
            install_dir=tmp_path / "share" / "llama.cpp",
            bin_dir=tmp_path / "bin",
        )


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
