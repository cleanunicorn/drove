"""Tests for scripts/install_go.py (make install-go)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import sys
import tarfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "install_go.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("install_go", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


install_go = _load_module()


def _sample_releases() -> list[dict[str, Any]]:
    sha = "a" * 64
    return [
        {
            "version": "go1.28rc1",
            "stable": False,
            "files": [
                {
                    "filename": "go1.28rc1.linux-amd64.tar.gz",
                    "os": "linux",
                    "arch": "amd64",
                    "kind": "archive",
                    "sha256": sha,
                }
            ],
        },
        {
            "version": "go1.26.2",
            "stable": True,
            "files": [
                {
                    "filename": "go1.26.2.src.tar.gz",
                    "os": "",
                    "arch": "",
                    "kind": "source",
                    "sha256": sha,
                },
                {
                    "filename": "go1.26.2.linux-amd64.tar.gz",
                    "os": "linux",
                    "arch": "amd64",
                    "kind": "archive",
                    "sha256": "b" * 64,
                },
                {
                    "filename": "go1.26.2.darwin-arm64.tar.gz",
                    "os": "darwin",
                    "arch": "arm64",
                    "kind": "archive",
                    "sha256": "c" * 64,
                },
            ],
        },
        {
            "version": "go1.24.9",
            "stable": True,
            "files": [
                {
                    "filename": "go1.24.9.linux-arm64.tar.gz",
                    "os": "linux",
                    "arch": "arm64",
                    "kind": "archive",
                    "sha256": sha,
                }
            ],
        },
    ]


def _make_tarball(
    path: Path, files: dict[str, bytes], symlinks: dict[str, str] | None = None
) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o755 if name.endswith(("/go", "/gofmt")) else 0o644
            tar.addfile(info, io.BytesIO(data))
        for name, target in (symlinks or {}).items():
            info = tarfile.TarInfo(name=name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tar.addfile(info)
    return path


@pytest.mark.parametrize("minor", [12, 13])
def test_standalone_installer_parses_on_system_python(minor: int) -> None:
    ast.parse(SCRIPT_PATH.read_text("utf-8"), filename=str(SCRIPT_PATH), feature_version=(3, minor))


def test_parse_go_version_and_minimum() -> None:
    assert install_go.parse_go_version("go version go1.27.5 linux/amd64") == (1, 27, 5)
    assert install_go.parse_go_version("go version go1.25 darwin/arm64") == (1, 25, 0)
    assert install_go.parse_go_version("go1.25rc1") == (1, 25, -1)
    assert install_go.parse_go_version("go1.26rc1") == (1, 26, -1)
    assert install_go.parse_go_version("not go") is None
    assert install_go.version_ok((1, 25, 0))
    assert install_go.version_ok((1, 27, 5))
    assert install_go.version_ok((1, 26, -1))
    assert not install_go.version_ok((1, 25, -1))
    assert not install_go.version_ok((1, 24, 9))
    assert not install_go.version_ok(None)


def test_normalize_os_and_arch() -> None:
    assert install_go.normalize_os("Linux") == "linux"
    assert install_go.normalize_os("Darwin") == "darwin"
    assert install_go.normalize_os("Windows") is None
    assert install_go.normalize_arch("x86_64") == "amd64"
    assert install_go.normalize_arch("aarch64") == "arm64"
    assert install_go.normalize_arch("arm64") == "arm64"
    assert install_go.normalize_arch("riscv64") is None


def test_select_release_archive_skips_unstable_and_old() -> None:
    releases = _sample_releases()
    linux = install_go.select_release_archive(releases, system="Linux", arch="amd64")
    assert linux is not None
    assert linux.version == "go1.26.2"
    assert linux.filename == "go1.26.2.linux-amd64.tar.gz"
    assert linux.sha256 == "b" * 64

    mac = install_go.select_release_archive(releases, system="Darwin", arch="arm64")
    assert mac is not None
    assert mac.filename == "go1.26.2.darwin-arm64.tar.gz"

    too_old = install_go.select_release_archive(releases, system="Linux", arch="arm64")
    assert too_old is None


def test_download_and_verify_checks_sha256(tmp_path: Path) -> None:
    payload = b"fake-go-archive-bytes"
    expected = hashlib.sha256(payload).hexdigest()

    class _Resp(io.BytesIO):
        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    dest = tmp_path / "go.tar.gz"
    with patch.object(install_go, "_urlopen", return_value=_Resp(payload)):
        install_go.download_and_verify("https://go.dev/dl/go.tar.gz", dest, expected)
    assert dest.read_bytes() == payload

    bad_dest = tmp_path / "bad.tar.gz"
    with (
        patch.object(install_go, "_urlopen", return_value=_Resp(payload)),
        pytest.raises(RuntimeError, match="SHA-256 mismatch"),
    ):
        install_go.download_and_verify("https://go.dev/dl/go.tar.gz", bad_dest, "0" * 64)
    assert not bad_dest.exists()

    # Non-HTTPS URLs and redirects must be rejected before connecting.
    handler = install_go._HttpsOnlyRedirectHandler()
    req = install_go.urllib.request.Request("https://go.dev/dl/go.tar.gz")
    with pytest.raises(install_go.urllib.error.URLError, match="non-HTTPS redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://evil.example/go.tar.gz")
    with pytest.raises(install_go.urllib.error.URLError, match="non-HTTPS URL"):
        install_go._urlopen(
            install_go.urllib.request.Request("http://go.dev/dl/go.tar.gz"), timeout=5
        )


def test_install_from_archive_extracts_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _make_tarball(
        tmp_path / "go.tar.gz",
        {
            "go/bin/go": b"#!/bin/sh\necho 'go version go1.26.2 linux/amd64'\n",
            "go/bin/gofmt": b"#!/bin/sh\nexit 0\n",
            "go/VERSION": b"go1.26.2\n",
        },
    )
    monkeypatch.chdir(tmp_path)
    # Relative paths must normalize cleanly into working absolute symlinks.
    # Python 3.14 defaults to the data filter, but earlier versions need it explicitly.
    with patch.object(
        tarfile.TarFile, "extractall", autospec=True, side_effect=tarfile.TarFile.extractall
    ) as extract:
        symlink = install_go.install_from_archive(
            archive, install_dir=Path("share/go"), bin_dir=Path("bin")
        )
    assert [call.kwargs["filter"] for call in extract.call_args_list] == ["data"]
    assert symlink == (tmp_path / "bin").resolve() / "go"
    assert symlink.is_symlink()
    assert symlink.resolve() == (tmp_path / "share" / "go" / "bin" / "go").resolve()
    assert (tmp_path / "bin" / "gofmt").is_symlink()
    ver, _ = install_go.probe_go(symlink)
    assert ver == (1, 26, 2)

    # Foreign regular files in bin_dir are protected unless force=True.
    foreign_bin = tmp_path / "foreign-bin"
    foreign_bin.mkdir()
    (foreign_bin / "go").write_text("#!/bin/sh\necho custom\n")
    with pytest.raises(RuntimeError, match="not managed by drove"):
        install_go.install_from_archive(
            archive, install_dir=tmp_path / "share2/go", bin_dir=foreign_bin
        )
    forced = install_go.install_from_archive(
        archive, install_dir=tmp_path / "share2/go", bin_dir=foreign_bin, force=True
    )
    assert forced.is_symlink()


def test_extract_tarball_refuses_missing_data_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _make_tarball(tmp_path / "go.tar.gz", {"go/bin/go": b"binary"})
    monkeypatch.delattr(tarfile, "data_filter")
    with patch.object(tarfile.TarFile, "extractall") as extract:
        with pytest.raises(RuntimeError, match=r"tarfile\.data_filter"):
            install_go.extract_tarball(archive, tmp_path / "stage")
    extract.assert_not_called()


def test_main_reports_unavailable_data_filter_before_download(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tarfile, "data_filter", None)
    with (
        patch.object(install_go.platform, "system", return_value="Linux"),
        patch.object(install_go.platform, "machine", return_value="x86_64"),
        patch.object(install_go, "find_working_go", return_value=None),
        patch.object(install_go, "fetch_releases") as fetch,
    ):
        assert install_go.main([]) == 1
    fetch.assert_not_called()
    error = capsys.readouterr().err
    assert "tarfile.data_filter" in error
    assert "Python 3.12" in error


def test_extract_tarball_rejects_traversal_links_and_special_files(tmp_path: Path) -> None:
    bad_path = _make_tarball(tmp_path / "bad.tar.gz", {"../escape": b"x"})
    with pytest.raises(RuntimeError, match="unsafe path"):
        install_go.extract_tarball(bad_path, tmp_path / "dest")

    bad_link = _make_tarball(
        tmp_path / "badlink.tar.gz",
        {"go/bin/go": b"x"},
        symlinks={"go/evil": "../../../etc/passwd"},
    )
    with pytest.raises(RuntimeError, match="escaping symlink"):
        install_go.extract_tarball(bad_link, tmp_path / "dest2")

    # Hardlink targets resolve relative to archive root, not member parent.
    bad_hardlink = tmp_path / "hardlink.tar.gz"
    with tarfile.open(bad_hardlink, "w:gz") as tar:
        info = tarfile.TarInfo(name="go/a/b/c")
        info.type = tarfile.LNKTYPE
        info.linkname = "../outside"
        tar.addfile(info)
    with pytest.raises(RuntimeError, match="unsafe hardlink"):
        install_go.extract_tarball(bad_hardlink, tmp_path / "dest3")

    # Chained symlink followed by nested write must be rejected.
    chained = tmp_path / "chained.tar.gz"
    with tarfile.open(chained, "w:gz") as tar:
        link = tarfile.TarInfo(name="d/link")
        link.type = tarfile.SYMTYPE
        link.linkname = ".."
        tar.addfile(link)
        nested = tarfile.TarInfo(name="d/link/file")
        nested.size = 1
        tar.addfile(nested, io.BytesIO(b"x"))
    with pytest.raises(RuntimeError, match="archive symlink"):
        install_go.extract_tarball(chained, tmp_path / "dest4")

    # Special files (FIFOs/devices) must be rejected.
    fifo_tar = tmp_path / "fifo.tar.gz"
    with tarfile.open(fifo_tar, "w:gz") as tar:
        fifo = tarfile.TarInfo(name="go/pipe")
        fifo.type = tarfile.FIFOTYPE
        tar.addfile(fifo)
    with pytest.raises(RuntimeError, match="special file"):
        install_go.extract_tarball(fifo_tar, tmp_path / "dest5")


def test_macos_brew_upgrades_when_outdated_go_already_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = tmp_path / "homebrew"
    brew_bin = prefix / "bin"
    brew_bin.mkdir(parents=True)
    go_bin = brew_bin / "go"
    go_bin.write_text("#!/bin/sh\necho 'go version go1.26.2 darwin/arm64'\n")
    go_bin.chmod(0o755)
    brew = brew_bin / "brew"
    brew.write_text("#!/bin/sh\nexit 0\n")
    brew.chmod(0o755)

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        calls.append(cmd)
        if cmd[1:] == ["list", "--versions", "go"]:
            return install_go.subprocess.CompletedProcess(cmd, 0, stdout="go 1.24.0\n", stderr="")
        if cmd[1:] == ["--prefix"]:
            return install_go.subprocess.CompletedProcess(cmd, 0, stdout=f"{prefix}\n", stderr="")
        if cmd[1:] == ["version"]:
            return install_go.subprocess.CompletedProcess(
                cmd, 0, stdout="go version go1.26.2 darwin/arm64\n", stderr=""
            )
        return install_go.subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    # A successful Homebrew install needs no archive support.
    monkeypatch.delattr(tarfile, "data_filter")
    monkeypatch.setattr(install_go.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(install_go, "find_working_go", lambda bin_dir: None)
    monkeypatch.setattr(install_go, "_find_brew", lambda: str(brew))
    monkeypatch.setattr(install_go.subprocess, "run", fake_run)
    assert install_go.main([]) == 0
    assert [str(brew), "upgrade", "go"] in calls
    assert [str(go_bin), "version"] in calls


def test_check_mode_reports_working_and_old_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.delattr(tarfile, "data_filter")
    monkeypatch.setattr(install_go, "_SYSTEM_GO_PATHS", ())
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("HOME", str(tmp_path))

    assert install_go.main(["--check", "--quiet", "--bin-dir", str(bin_dir)]) == 1

    fake_go = bin_dir / "go"
    fake_go.write_text("#!/bin/sh\necho 'go version go1.23.4 linux/amd64'\n")
    fake_go.chmod(0o755)
    assert install_go.main(["--check", "--quiet", "--bin-dir", str(bin_dir)]) == 1

    fake_go.write_text("#!/bin/sh\necho 'go version go1.25.1 linux/amd64'\n")
    assert install_go.main(["--check", "--quiet", "--bin-dir", str(bin_dir)]) == 0
    assert install_go.main([]) == 0
