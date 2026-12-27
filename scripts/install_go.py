#!/usr/bin/env python3
"""Install Go 1.25+ on Linux or macOS for building the drove chat client.

Uses Homebrew on macOS when available (if it provides Go 1.25+), and otherwise
downloads the latest official stable Go archive from go.dev, verifies its
SHA-256 checksum, extracts it into ~/.local/share/drove/go, and symlinks go and
gofmt into ~/.local/bin.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MIN_GO_VERSION = (1, 25)
GO_DL_JSON_URL = "https://go.dev/dl/?mode=json"
GO_DL_BASE_URL = "https://go.dev/dl/"
GO_DL_PAGE_URL = "https://go.dev/dl/"

_GO_VERSION_RE = re.compile(r"\bgo(\d+)\.(\d+)(?:\.(\d+)|(rc|beta|alpha)\d+)?")
_ARCHIVE_NAME_RE = re.compile(r"^go[0-9A-Za-z._-]+\.(?:linux|darwin)-(?:amd64|arm64)\.tar\.gz$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_SYSTEM_GO_PATHS: tuple[Path, ...] = (
    Path("/usr/local/go/bin/go"),
    *(
        (Path("/opt/homebrew/bin/go"), Path("/usr/local/bin/go"))
        if sys.platform == "darwin"
        else ()
    ),
)
_BREW_FALLBACK_PATHS: tuple[Path, ...] = (
    Path("/opt/homebrew/bin/brew"),
    Path("/usr/local/bin/brew"),
)


@dataclass(frozen=True)
class GoReleaseArchive:
    version: str
    filename: str
    url: str
    sha256: str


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


def _urlopen(req: urllib.request.Request, *, timeout: float) -> Any:
    parsed = urllib.parse.urlparse(req.full_url)
    if parsed.scheme.lower() != "https":
        raise urllib.error.URLError(f"Refusing non-HTTPS URL: {req.full_url}")
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    return opener.open(req, timeout=timeout)


def normalize_os(system: str) -> str | None:
    lowered = system.lower()
    if lowered == "linux":
        return "linux"
    if lowered == "darwin":
        return "darwin"
    return None


def normalize_arch(machine: str) -> str | None:
    lowered = machine.lower()
    if lowered in ("x86_64", "amd64", "x64"):
        return "amd64"
    if lowered in ("aarch64", "arm64"):
        return "arm64"
    return None


def parse_go_version(text: str) -> tuple[int, int, int] | None:
    """Parse a Go version string into ``(major, minor, patch)``.

    Prereleases such as ``go1.25rc1`` or ``go1.25beta1`` return patch ``-1`` so
    they sort strictly below ``go1.25.0`` (matching Go's ``go/version`` rules).
    """
    match = _GO_VERSION_RE.search(text)
    if not match:
        return None
    major, minor = int(match.group(1)), int(match.group(2))
    if match.group(4):
        patch = -1
    else:
        patch = int(match.group(3) or 0)
    return (major, minor, patch)


def version_ok(ver: tuple[int, int, int] | None, minimum: tuple[int, int] = MIN_GO_VERSION) -> bool:
    return ver is not None and ver >= (minimum[0], minimum[1], 0)


def probe_go(binary: Path) -> tuple[tuple[int, int, int] | None, str]:
    """Run ``go version`` and return ``(parsed_version, detail_line)``."""
    try:
        result = subprocess.run(
            [str(binary), "version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (None, str(exc))
    output = result.stdout.strip() or result.stderr.strip()
    first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
    if result.returncode != 0:
        return (None, first_line or f"exit status {result.returncode}")
    return (parse_go_version(first_line), first_line or "ok")


def _iter_go_candidates(bin_dir: Path | None = None) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        if path.is_absolute() and path not in seen:
            seen.add(path)
            candidates.append(path)

    if found := shutil.which("go"):
        add(Path(found))
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry:
            entry_path = Path(entry)
            if entry_path.is_absolute():
                add(entry_path / "go")
    resolved_bin = (bin_dir or Path.home() / ".local/bin").expanduser().resolve()
    add(resolved_bin / "go")
    for system_path in _SYSTEM_GO_PATHS:
        add(system_path)
    return candidates


def find_working_go(
    bin_dir: Path | None = None,
    *,
    minimum: tuple[int, int] = MIN_GO_VERSION,
) -> tuple[Path, tuple[int, int, int], str] | None:
    """Locate an executable Go toolchain meeting ``minimum`` on PATH or standard dirs."""
    for candidate in _iter_go_candidates(bin_dir):
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            continue
        ver, detail = probe_go(candidate)
        if version_ok(ver, minimum):
            assert ver is not None
            return (candidate, ver, detail)
    return None


def fetch_releases(url: str = GO_DL_JSON_URL, timeout: float = 30.0) -> list[dict[str, Any]]:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "drove-install-go",
        },
    )
    with _urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, list):
        raise RuntimeError("Unexpected response from go.dev downloads API")
    return [item for item in data if isinstance(item, dict)]


def select_release_archive(
    releases: list[dict[str, Any]],
    *,
    system: str,
    arch: str,
    minimum: tuple[int, int] = MIN_GO_VERSION,
) -> GoReleaseArchive | None:
    go_os = normalize_os(system)
    go_arch = normalize_arch(arch)
    if go_os is None or go_arch is None:
        return None
    for release in releases:
        if not release.get("stable"):
            continue
        ver_str = release.get("version")
        if not isinstance(ver_str, str) or not version_ok(parse_go_version(ver_str), minimum):
            continue
        files = release.get("files")
        if not isinstance(files, list):
            continue
        for item in files:
            if not isinstance(item, dict):
                continue
            if (
                item.get("kind") != "archive"
                or item.get("os") != go_os
                or item.get("arch") != go_arch
            ):
                continue
            filename = item.get("filename")
            sha256 = item.get("sha256")
            if (
                isinstance(filename, str)
                and _ARCHIVE_NAME_RE.match(filename)
                and isinstance(sha256, str)
                and _SHA256_RE.match(sha256.lower())
            ):
                return GoReleaseArchive(
                    version=ver_str,
                    filename=filename,
                    url=f"{GO_DL_BASE_URL}{filename}",
                    sha256=sha256.lower(),
                )
    return None


def download_and_verify(
    url: str,
    destination: Path,
    expected_sha256: str,
    timeout: float = 300.0,
) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "drove-install-go"})
    digest = hashlib.sha256()
    try:
        with _urlopen(req, timeout=timeout) as resp, destination.open("wb") as out:
            while chunk := resp.read(256 * 1024):
                digest.update(chunk)
                out.write(chunk)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    actual = digest.hexdigest().lower()
    if actual != expected_sha256.lower():
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {destination.name}: expected {expected_sha256}, got {actual}"
        )


def _validate_tar_members(members: list[tarfile.TarInfo], resolved_dest: Path) -> None:
    seen_symlinks: set[Path] = set()
    for member in members:
        if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
            raise RuntimeError(f"Refusing to extract special file from archive: {member.name}")
        member_path = Path(member.name)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise RuntimeError(f"Refusing to extract unsafe path: {member.name}")
        target = (resolved_dest / member_path).resolve()
        if resolved_dest not in target.parents and target != resolved_dest:
            raise RuntimeError(f"Refusing to extract unsafe path: {member.name}")
        if any(parent in seen_symlinks for parent in target.parents):
            raise RuntimeError(f"Refusing path through archive symlink: {member.name}")
        if member.issym():
            if target == resolved_dest:
                raise RuntimeError(f"Refusing root symlink in archive: {member.name}")
            link_target = Path(member.linkname)
            if link_target.is_absolute():
                raise RuntimeError(f"Refusing absolute symlink in archive: {member.name}")
            resolved_link = (target.parent / link_target).resolve()
            if resolved_dest not in resolved_link.parents and resolved_link != resolved_dest:
                raise RuntimeError(f"Refusing escaping symlink in archive: {member.name}")
            seen_symlinks.add(target)
        elif member.islnk():
            if target == resolved_dest:
                raise RuntimeError(f"Refusing root hardlink in archive: {member.name}")
            link_target = Path(member.linkname)
            if link_target.is_absolute() or ".." in link_target.parts:
                raise RuntimeError(f"Refusing unsafe hardlink in archive: {member.name}")
            # Tar hardlinks resolve relative to the extraction root, not target.parent.
            resolved_link = (resolved_dest / link_target).resolve()
            if resolved_dest not in resolved_link.parents:
                raise RuntimeError(f"Refusing escaping hardlink in archive: {member.name}")


def _require_data_filter() -> None:
    if not callable(getattr(tarfile, "data_filter", None)):
        raise RuntimeError(
            "Extracting Go archives requires tarfile.data_filter. "
            "Use Python 3.12 or newer, or run 'make install' first."
        )


def extract_tarball(archive_path: Path, destination: Path) -> None:
    _require_data_filter()
    resolved_dest = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        _validate_tar_members(tar.getmembers(), resolved_dest)
        try:
            tar.extractall(path=destination, filter="data")
        except tarfile.FilterError as exc:
            raise RuntimeError(f"Refusing unsafe archive member: {exc}") from exc


def _is_drove_managed_link(link: Path, install_dir: Path) -> bool:
    if not link.is_symlink():
        return False
    raw_target = Path(os.readlink(link))
    resolved = (raw_target if raw_target.is_absolute() else (link.parent / raw_target)).resolve()
    return install_dir in resolved.parents or resolved == install_dir


def _atomic_symlink(src: Path, link: Path) -> None:
    tmp_link = link.parent / f".{link.name}.{os.getpid()}.tmp"
    tmp_link.unlink(missing_ok=True)
    try:
        tmp_link.symlink_to(src)
        os.replace(tmp_link, link)
    except BaseException:
        tmp_link.unlink(missing_ok=True)
        raise


def install_from_archive(
    archive_path: Path,
    *,
    install_dir: Path,
    bin_dir: Path,
    force: bool = False,
) -> Path:
    """Extract a Go tarball into ``install_dir`` and symlink ``go`` / ``gofmt`` into ``bin_dir``."""
    install_dir = install_dir.expanduser().resolve()
    bin_dir = bin_dir.expanduser().resolve()

    for name in ("go", "gofmt"):
        link = bin_dir / name
        if link.is_dir() and not link.is_symlink():
            raise RuntimeError(f"Refusing to overwrite directory {link}")
        if (link.exists() or link.is_symlink()) and not force:
            if not _is_drove_managed_link(link, install_dir):
                raise RuntimeError(
                    f"{link} already exists and is not managed by drove; "
                    "pass GO_FORCE=1 (or --force) to replace it."
                )

    install_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="go-extract-", dir=install_dir.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        extract_tarball(archive_path, stage)
        go_root = stage / "go"
        go_bin = go_root / "bin" / "go"
        if not go_bin.is_file():
            raise RuntimeError("Downloaded archive did not contain go/bin/go")
        go_bin.chmod(go_bin.stat().st_mode | 0o755)
        gofmt_bin = go_root / "bin" / "gofmt"
        if gofmt_bin.is_file():
            gofmt_bin.chmod(gofmt_bin.stat().st_mode | 0o755)

        ver, detail = probe_go(go_bin)
        if not version_ok(ver):
            raise RuntimeError(
                f"Downloaded Go at {go_bin} did not report Go "
                f"{MIN_GO_VERSION[0]}.{MIN_GO_VERSION[1]}+: {detail}"
            )

        backup: Path | None = None
        if install_dir.exists() or install_dir.is_symlink():
            backup = Path(tmp) / "backup"
            os.replace(install_dir, backup)
        try:
            shutil.move(str(go_root), str(install_dir))
        except BaseException:
            if backup is not None and (backup.exists() or backup.is_symlink()):
                if not install_dir.exists() and not install_dir.is_symlink():
                    os.replace(backup, install_dir)
            raise

    bin_dir.mkdir(parents=True, exist_ok=True)
    installed_go = install_dir / "bin" / "go"
    for name in ("go", "gofmt"):
        src = install_dir / "bin" / name
        if not src.is_file():
            continue
        _atomic_symlink(src, bin_dir / name)
    return bin_dir / "go" if (bin_dir / "go").exists() else installed_go


def _log(msg: str) -> None:
    print(msg, flush=True)


def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _find_brew() -> str | None:
    if found := shutil.which("brew"):
        return found
    for candidate in _BREW_FALLBACK_PATHS:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _brew_go_path(brew: str) -> Path:
    try:
        res = subprocess.run(
            [brew, "--prefix"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        res = None
    if res and res.returncode == 0 and res.stdout.strip():
        return Path(res.stdout.strip()) / "bin" / "go"
    return Path(brew).resolve().parent / "go"


def _install_macos_brew(*, force: bool) -> tuple[Path, tuple[int, int, int], str] | None:
    brew = _find_brew()
    if not brew:
        return None
    installed = subprocess.run(
        [brew, "list", "--versions", "go"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    already_installed = installed.returncode == 0 and bool(installed.stdout.strip())
    primary = [brew, "upgrade", "go"] if (already_installed or force) else [brew, "install", "go"]
    fallback = [brew, "install", "go"] if primary[1] == "upgrade" else [brew, "upgrade", "go"]
    _log(f"[drove] running: {' '.join(primary)}")
    result = subprocess.run(primary, stdin=subprocess.DEVNULL, check=False)
    if result.returncode != 0:
        result = subprocess.run(fallback, stdin=subprocess.DEVNULL, check=False)
    if result.returncode != 0:
        return None
    brew_go = _brew_go_path(brew)
    if brew_go.is_file() and os.access(brew_go, os.X_OK):
        ver, detail = probe_go(brew_go)
        if version_ok(ver):
            assert ver is not None
            return (brew_go, ver, detail)
    return None


def _warn_if_not_on_path(bin_dir: Path, installed_go: Path) -> None:
    resolved_dir = bin_dir.expanduser().resolve()
    resolved_path_dirs: list[Path] = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry:
            try:
                resolved_path_dirs.append(Path(entry).expanduser().resolve())
            except OSError:
                continue
    if resolved_dir not in resolved_path_dirs:
        _log(f"[drove] warning: go was installed to {resolved_dir}, which is not on PATH.")
        _log("[drove] add the following to your shell profile (~/.bashrc, ~/.zshrc, etc.):")
        _log(f'  export PATH="{resolved_dir}:$PATH"')
        return
    if on_path := shutil.which("go"):
        try:
            if Path(on_path).resolve() != installed_go.resolve():
                ver, _ = probe_go(Path(on_path))
                if not version_ok(ver):
                    _log(
                        f"[drove] warning: {on_path} appears before {resolved_dir} on PATH "
                        f"and is older than Go {MIN_GO_VERSION[0]}.{MIN_GO_VERSION[1]}."
                    )
                    _log(f'  export PATH="{resolved_dir}:$PATH"')
        except OSError:
            pass


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install Go 1.25+ for drove.",
        epilog="Archive installs require tarfile.data_filter (included in Python 3.12+).",
    )
    parser.add_argument(
        "--install-dir",
        type=Path,
        default=Path.home() / ".local/share/drove/go",
        help="Directory where the Go toolchain is extracted.",
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=Path.home() / ".local/bin",
        help="Directory where go and gofmt symlinks are created.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Install or upgrade even if Go 1.25+ is already available.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 0 if Go 1.25+ is available, else exit 1 without installing.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress informational output when used with --check.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check:
        found = find_working_go(args.bin_dir)
        if found is None:
            return 1
        if not args.quiet:
            _log(f"[drove] Go ready: {found[0]} ({found[2]})")
        return 0

    system = platform.system()
    if system not in ("Linux", "Darwin"):
        _err(f"[drove] error: unsupported OS {system} — only Linux and macOS are supported")
        return 1

    existing = find_working_go(args.bin_dir)
    if existing and not args.force:
        _log(f"[drove] Go is already installed: {existing[0]} ({existing[2]})")
        _log("[drove] pass GO_FORCE=1 (or --force) to reinstall or upgrade.")
        return 0

    if system == "Darwin" and _find_brew():
        brew_ready = _install_macos_brew(force=args.force)
        if brew_ready is not None:
            _log(f"[drove] Go installed: {brew_ready[0]} ({brew_ready[2]})")
            _warn_if_not_on_path(brew_ready[0].parent, brew_ready[0])
            return 0
        _err("[drove] Homebrew Go install did not provide Go 1.25+; falling back to go.dev.")

    arch = normalize_arch(platform.machine())
    if arch is None:
        _err(
            f"[drove] error: unsupported architecture {platform.machine()}. "
            f"Install Go 1.25+ manually from {GO_DL_PAGE_URL}"
        )
        return 1

    try:
        _require_data_filter()
    except RuntimeError as exc:
        _err(f"[drove] error: {exc}")
        return 1

    try:
        releases = fetch_releases()
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        RuntimeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        _err(
            f"[drove] error: could not fetch Go releases ({exc}). "
            f"Install Go 1.25+ manually from {GO_DL_PAGE_URL}"
        )
        return 1

    selected = select_release_archive(releases, system=system, arch=arch)
    if selected is None:
        _err(
            f"[drove] error: no stable Go {MIN_GO_VERSION[0]}.{MIN_GO_VERSION[1]}+ archive found "
            f"for {system}/{arch}. Install manually from {GO_DL_PAGE_URL}"
        )
        return 1

    _log(f"[drove] downloading {selected.version}: {selected.filename}")
    try:
        with tempfile.TemporaryDirectory(prefix="go-download-") as tmp:
            archive_path = Path(tmp) / selected.filename
            download_and_verify(selected.url, archive_path, selected.sha256)
            symlink_path = install_from_archive(
                archive_path,
                install_dir=args.install_dir,
                bin_dir=args.bin_dir,
                force=args.force,
            )
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        tarfile.TarError,
        RuntimeError,
    ) as exc:
        _err(f"[drove] error: Go installation failed: {exc}")
        return 1

    ver, detail = probe_go(symlink_path)
    if not version_ok(ver):
        _err(f"[drove] error: installed Go at {symlink_path} did not report Go 1.25+: {detail}")
        return 1

    _log(f"[drove] Go installed: {symlink_path} ({detail})")
    _warn_if_not_on_path(args.bin_dir, symlink_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
