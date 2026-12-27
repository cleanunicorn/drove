#!/usr/bin/env python3
"""Install llama-server (llama.cpp) on Linux or macOS for drove.

Uses Homebrew on macOS when available. Otherwise verifies the latest stable
ggml-org/llama.cpp build against GitHub's SHA-256 digests and installs it
into ~/.local/share/drove/llama.cpp with a symlink in ~/.local/bin.
"""

from __future__ import annotations

import argparse
import ctypes.util
import hashlib
import http.client
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

RELEASES_API_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
RELEASES_PAGE_URL = "https://github.com/ggml-org/llama.cpp/releases"
BUILD_GUIDE_URL = "https://github.com/ggml-org/llama.cpp#build"
_NIGHTLY_TAG = "nightly-tag.txt"
_MAX_TAG_BYTES = 64

VALID_BACKENDS = ("auto", "cuda", "rocm", "vulkan", "cpu")

_CUDA_ASSET_RE = re.compile(r"^llama-[^-]+-bin-ubuntu-cuda-(\d+)\.(\d+)-([a-z0-9_]+)\.tar\.gz$")
_ROCM_ASSET_RE = re.compile(r"^llama-[^-]+-bin-ubuntu-rocm-(\d+)\.(\d+)-([a-z0-9_]+)\.tar\.gz$")
_VULKAN_ASSET_RE = re.compile(r"^llama-[^-]+-bin-ubuntu-vulkan-([a-z0-9_]+)\.tar\.gz$")
_CPU_ASSET_RE = re.compile(r"^llama-[^-]+-bin-ubuntu-([a-z0-9_]+)\.tar\.gz$")
_MACOS_ASSET_RE = re.compile(r"^llama-[^-]+-bin-macos-([a-z0-9_]+)\.tar\.gz$")
_CUDA_DRIVER_RE = re.compile(r"CUDA Version:\s*(\d+)\.(\d+)")


@dataclass(frozen=True)
class ReleaseAsset:
    name: str
    url: str
    digest: str | None

    def validate(self, tag: str) -> None:
        base = f"{RELEASES_PAGE_URL}/download/{urllib.parse.quote(tag, safe='')}"
        if self.url != f"{base}/{urllib.parse.quote(self.name, safe='')}":
            raise RuntimeError(f"Missing or invalid GitHub download URL for {self.name}")
        if not isinstance(self.digest, str) or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", self.digest
        ):
            raise RuntimeError(f"Missing or invalid GitHub SHA-256 digest for {self.name}")


@dataclass(frozen=True)
class Release:
    tag: str
    assets: list[ReleaseAsset]


@dataclass(frozen=True)
class SelectedRelease:
    tag: str
    backend: str
    primary: ReleaseAsset
    cudart: ReleaseAsset | None = None

    def __post_init__(self) -> None:
        # Reject invalid metadata for either archive before downloading the first.
        self.primary.validate(self.tag)
        if self.cudart is not None:
            self.cudart.validate(self.tag)


def normalize_arch(machine: str) -> str | None:
    lowered = machine.lower()
    if lowered in ("x86_64", "amd64", "x64"):
        return "x64"
    if lowered in ("aarch64", "arm64"):
        return "arm64"
    return None


def detect_nvidia_cuda_version() -> tuple[int, int] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return (0, 0)
    if result.returncode != 0:
        return None
    match = _CUDA_DRIVER_RE.search(result.stdout)
    if match:
        return (int(match.group(1)), int(match.group(2)))
    return (0, 0)


def detect_linux_backend() -> tuple[str, tuple[int, int] | None]:
    cuda_ver = detect_nvidia_cuda_version()
    if cuda_ver is not None:
        return ("cuda", cuda_ver)
    if Path("/dev/kfd").exists():
        return ("rocm", None)
    has_vulkan_runtime = bool(shutil.which("vulkaninfo") or ctypes.util.find_library("vulkan"))
    if has_vulkan_runtime and Path("/dev/dri/renderD128").exists():
        return ("vulkan", None)
    return ("cpu", None)


def _parse_release(payload: object, *, build_tag: str | None = None) -> Release:
    if not isinstance(payload, dict) or not isinstance(payload.get("assets"), list):
        raise RuntimeError("Unexpected response from GitHub releases API")
    tag = payload.get("tag_name")
    if not isinstance(tag, str) or not tag.strip():
        raise RuntimeError("Missing or invalid llama.cpp release tag")
    if payload.get("draft") is not False:
        raise RuntimeError(f"Refusing draft or unpublished llama.cpp release {tag}")
    if build_tag is None:
        if payload.get("prerelease") is not False:
            raise RuntimeError(f"Expected a stable llama.cpp release, got {tag}")
    elif tag != build_tag:
        raise RuntimeError(f"Expected llama.cpp build {build_tag}, got {tag}")

    assets: list[ReleaseAsset] = []
    for item in payload["assets"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise RuntimeError(f"Invalid asset metadata for llama.cpp {tag}")
        assets.append(
            ReleaseAsset(
                name=item["name"],
                url=item.get("browser_download_url", ""),
                digest=item.get("digest"),
            )
        )
    return Release(tag=tag, assets=assets)


def _pick_cuda_asset(
    assets: list[ReleaseAsset],
    arch: str,
    driver_cuda: tuple[int, int] | None,
) -> tuple[ReleaseAsset, ReleaseAsset | None] | None:
    candidates: list[tuple[tuple[int, int], ReleaseAsset]] = []
    for asset in assets:
        match = _CUDA_ASSET_RE.match(asset.name)
        if match and match.group(3) == arch:
            ver = (int(match.group(1)), int(match.group(2)))
            candidates.append((ver, asset))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    if driver_cuda and driver_cuda > (0, 0):
        compatible = [pair for pair in candidates if pair[0] <= driver_cuda]
        chosen = compatible[-1][1] if compatible else candidates[0][1]
    else:
        chosen = candidates[0][1]
    cudart_name = f"cudart-{chosen.name}"
    cudart = next((a for a in assets if a.name == cudart_name), None)
    return (chosen, cudart)


def _pick_rocm_asset(assets: list[ReleaseAsset], arch: str) -> ReleaseAsset | None:
    candidates: list[tuple[tuple[int, int], ReleaseAsset]] = []
    for asset in assets:
        match = _ROCM_ASSET_RE.match(asset.name)
        if match and match.group(3) == arch:
            ver = (int(match.group(1)), int(match.group(2)))
            candidates.append((ver, asset))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[-1][1]


def _pick_simple_asset(
    assets: list[ReleaseAsset],
    pattern: re.Pattern[str],
    arch: str,
) -> ReleaseAsset | None:
    for asset in assets:
        match = pattern.match(asset.name)
        if match and match.group(1) == arch:
            return asset
    return None


def select_release_asset(
    releases: Iterable[Release],
    *,
    system: str,
    arch: str,
    backend: str,
    driver_cuda: tuple[int, int] | None = None,
    fallback_to_cpu: bool = False,
) -> SelectedRelease | None:
    """Try both sources for the detected GPU before falling back to CPU."""
    cpu_fallback: tuple[str, ReleaseAsset] | None = None
    for release in releases:
        tag, assets = release.tag, release.assets

        if system == "Darwin":
            mac = _pick_simple_asset(assets, _MACOS_ASSET_RE, arch)
            if mac:
                return SelectedRelease(tag=tag, backend="metal", primary=mac)
            continue

        if system != "Linux":
            return None

        order: tuple[str, ...] = (backend,)
        if backend == "auto":
            order = ("cuda", "rocm", "vulkan", "cpu")
        elif fallback_to_cpu and backend != "cpu":
            order = (backend, "cpu")

        for candidate in order:
            if candidate == "cuda":
                picked = _pick_cuda_asset(assets, arch, driver_cuda)
                if picked:
                    return SelectedRelease(
                        tag=tag,
                        backend="cuda",
                        primary=picked[0],
                        cudart=picked[1],
                    )
            elif candidate == "rocm":
                rocm = _pick_rocm_asset(assets, arch)
                if rocm:
                    return SelectedRelease(tag=tag, backend="rocm", primary=rocm)
            elif candidate == "vulkan":
                vulkan = _pick_simple_asset(assets, _VULKAN_ASSET_RE, arch)
                if vulkan:
                    return SelectedRelease(tag=tag, backend="vulkan", primary=vulkan)
            elif candidate == "cpu" and cpu_fallback is None:
                cpu = _pick_simple_asset(assets, _CPU_ASSET_RE, arch)
                if cpu:
                    if backend == "cpu":
                        return SelectedRelease(tag=tag, backend="cpu", primary=cpu)
                    # The stable release may point to a matching GPU build.
                    cpu_fallback = tag, cpu
    if cpu_fallback is not None:
        tag, cpu = cpu_fallback
        return SelectedRelease(tag=tag, backend="cpu", primary=cpu)
    return None


def _fetch_release(build_tag: str | None = None) -> Release:
    endpoint = "latest" if build_tag is None else f"tags/{build_tag}"
    request = urllib.request.Request(
        f"{RELEASES_API_URL}/{endpoint}",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "drove-llama-installer"},
    )
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return _parse_release(json.load(response), build_tag=build_tag)


def download_verified(
    asset: ReleaseAsset, destination: BinaryIO, *, max_bytes: int | None = None
) -> None:
    """Stream a validated asset, checking the digest before the caller can use it."""
    request = urllib.request.Request(asset.url, headers={"User-Agent": "drove-llama-installer"})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=300) as response:
        while chunk := response.read(256 * 1024 if max_bytes is None else max_bytes + 1):
            if max_bytes is not None:
                max_bytes -= len(chunk)
                if max_bytes < 0:
                    raise RuntimeError(f"Download too large for {asset.name}")
            digest.update(chunk)
            destination.write(chunk)
    if f"sha256:{digest.hexdigest()}" != asset.digest:
        raise RuntimeError(f"SHA-256 mismatch for {asset.name}")


def fetch_releases() -> Iterator[Release]:
    """Only the stable release can authorize a specific prerelease build."""
    stable = _fetch_release()
    yield stable
    pointer = next((asset for asset in stable.assets if asset.name == _NIGHTLY_TAG), None)
    if pointer is None:
        return
    pointer.validate(stable.tag)
    data = io.BytesIO()
    download_verified(pointer, data, max_bytes=_MAX_TAG_BYTES)
    match = re.fullmatch(rb"(b[0-9]+)\n?", data.getvalue())
    if not match:
        raise RuntimeError(f"Invalid {_NIGHTLY_TAG}: expected a build tag such as b12345")
    yield _fetch_release(match.group(1).decode("ascii"))


def _require_data_filter() -> None:
    if not callable(getattr(tarfile, "data_filter", None)):
        raise RuntimeError(
            "Extracting llama.cpp archives requires tarfile.data_filter. "
            "Use Python 3.12 or newer, or run 'make install' first."
        )


def extract_tarball(archive_path: Path, destination: Path) -> None:
    _require_data_filter()
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=destination, filter="data")


def find_llama_server(root: Path) -> Path | None:
    for candidate in sorted(root.rglob("llama-server")):
        if candidate.is_file():
            return candidate
    return None


def install_from_archives(
    primary_archive: Path,
    *,
    install_dir: Path,
    bin_dir: Path,
    cudart_archive: Path | None = None,
) -> Path:
    """Extract downloaded llama.cpp tarball(s), replace install_dir, and symlink llama-server."""
    install_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="llama-extract-", dir=install_dir.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        extract_tarball(primary_archive, stage)
        binary = find_llama_server(stage)
        if binary is None:
            raise RuntimeError("Downloaded archive did not contain a llama-server binary")
        binary.chmod(binary.stat().st_mode | 0o755)

        if cudart_archive is not None:
            cudart_stage = Path(tmp) / "cudart"
            cudart_stage.mkdir()
            extract_tarball(cudart_archive, cudart_stage)
            for item in cudart_stage.rglob("*"):
                if item.is_file() or item.is_symlink():
                    dest = binary.parent / item.name
                    if dest.exists() or dest.is_symlink():
                        dest.unlink()
                    shutil.move(str(item), str(dest))

        rel_binary = binary.relative_to(stage)
        if install_dir.exists():
            shutil.rmtree(install_dir)
        shutil.move(str(stage), str(install_dir))

    installed_binary = install_dir / rel_binary
    bin_dir.mkdir(parents=True, exist_ok=True)
    symlink_path = bin_dir / "llama-server"
    if symlink_path.exists() or symlink_path.is_symlink():
        symlink_path.unlink()
    symlink_path.symlink_to(installed_binary)
    return symlink_path


def _log(msg: str) -> None:
    print(msg, flush=True)


def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _install_macos_brew(*, force: bool) -> int:
    brew = shutil.which("brew")
    if not brew:
        return 1
    cmd = [brew, "upgrade", "llama.cpp"] if force else [brew, "install", "llama.cpp"]
    _log(f"[drove] running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0 and force:
        # `brew upgrade` fails if llama.cpp wasn't installed via brew yet.
        result = subprocess.run([brew, "install", "llama.cpp"], check=False)
    if result.returncode != 0:
        return result.returncode
    found = shutil.which("llama-server")
    if found:
        _log(f"[drove] llama-server installed: {found}")
    else:
        _log("[drove] llama.cpp installed via Homebrew.")
    return 0


def _missing_library_hint(stderr_text: str) -> str | None:
    if "libgomp.so.1" in stderr_text:
        return (
            "Missing OpenMP runtime library (libgomp.so.1). Install it with:\n"
            "  Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y libgomp1\n"
            "  Fedora/RHEL:   sudo dnf install -y libgomp\n"
            "  Arch Linux:    sudo pacman -S gcc-libs"
        )
    if "libvulkan.so.1" in stderr_text:
        return (
            "Missing Vulkan loader (libvulkan.so.1). Install libvulkan1 (or vulkan-loader), "
            "or reinstall CPU build with: make install-llama LLAMA_BACKEND=cpu LLAMA_FORCE=1"
        )
    match = re.search(r"error while loading shared libraries:\s*([^\s:]+)", stderr_text)
    if match:
        return f"Missing shared library required by llama-server: {match.group(1)}"
    return None


def verify_llama_server(binary_path: Path) -> tuple[bool, str]:
    """Run ``llama-server --version`` to confirm shared libraries load cleanly."""
    try:
        result = subprocess.run(
            [str(binary_path), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (False, str(exc))
    combined = f"{result.stdout}\n{result.stderr}".strip()
    if result.returncode != 0:
        hint = _missing_library_hint(combined)
        return (False, hint or combined or f"exit status {result.returncode}")
    first_line = next((line.strip() for line in combined.splitlines() if line.strip()), "ok")
    return (True, first_line)


def _warn_if_not_on_path(bin_dir: Path) -> None:
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if str(bin_dir) not in path_entries:
        _log(f"[drove] warning: llama-server was installed to {bin_dir}, which is not on PATH.")
        _log("[drove] add the following to your shell profile (~/.bashrc, ~/.zshrc, etc.):")
        _log(f'  export PATH="{bin_dir}:$PATH"')


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install llama-server (llama.cpp) for drove.",
        epilog=(
            "Archive installs verify the stable build against GitHub's SHA-256 digests "
            "and require tarfile.data_filter (included in Python 3.12+)."
        ),
    )
    parser.add_argument(
        "--install-dir",
        type=Path,
        default=Path.home() / ".local/share/drove/llama.cpp",
        help="Directory where llama.cpp binaries and libraries are extracted.",
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=Path.home() / ".local/bin",
        help="Directory where the llama-server symlink is created.",
    )
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default="auto",
        help="Linux acceleration backend (auto, cuda, rocm, vulkan, cpu).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Install or upgrade even if llama-server is already on PATH.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    system = platform.system()
    if system not in ("Linux", "Darwin"):
        _err(f"[drove] error: unsupported OS {system} — only Linux and macOS are supported")
        return 1

    existing = shutil.which("llama-server")
    if existing and not args.force:
        ok, detail = verify_llama_server(Path(existing))
        if ok:
            _log(f"[drove] llama-server is already installed: {existing} ({detail})")
            _log("[drove] pass LLAMA_FORCE=1 (or --force) to reinstall or upgrade.")
            return 0
        _err(f"[drove] warning: found {existing} but it failed to start:\n{detail}")

    if system == "Darwin" and shutil.which("brew"):
        return _install_macos_brew(force=args.force)

    arch = normalize_arch(platform.machine())
    if arch is None:
        _err(
            f"[drove] error: unsupported architecture {platform.machine()}. "
            f"Build llama.cpp from source: {BUILD_GUIDE_URL}"
        )
        return 1

    try:
        _require_data_filter()
    except RuntimeError as exc:
        _err(f"[drove] error: {exc}")
        return 1

    backend = args.backend
    driver_cuda: tuple[int, int] | None = None
    if system == "Linux" and backend == "auto":
        backend, driver_cuda = detect_linux_backend()
        _log(f"[drove] detected Linux ({arch}) backend: {backend}")
    elif system == "Linux" and backend == "cuda":
        driver_cuda = detect_nvidia_cuda_version()

    try:
        selected = select_release_asset(
            fetch_releases(),
            system=system,
            arch=arch,
            backend=backend,
            driver_cuda=driver_cuda,
            fallback_to_cpu=args.backend == "auto",
        )
    except (OSError, EOFError, http.client.HTTPException, RuntimeError, ValueError) as exc:
        _err(
            f"[drove] error: could not resolve the stable llama.cpp release ({exc}). "
            f"Download manually from {RELEASES_PAGE_URL}"
        )
        return 1

    if selected is None:
        _err(
            f"[drove] error: no stable llama.cpp archive found for {system}/{arch} "
            f"(backend={backend}). Download manually from {RELEASES_PAGE_URL} or build: "
            f"{BUILD_GUIDE_URL}"
        )
        return 1

    _log(
        f"[drove] downloading llama.cpp {selected.tag} ({selected.backend}): "
        f"{selected.primary.name}"
    )
    try:
        with tempfile.TemporaryDirectory(prefix="llama-download-") as tmp:
            tmp_dir = Path(tmp)
            primary_path = tmp_dir / "llama.tar.gz"
            with primary_path.open("wb") as out:
                download_verified(selected.primary, out)
            cudart_path: Path | None = None
            if selected.cudart is not None:
                _log(f"[drove] downloading CUDA runtime: {selected.cudart.name}")
                cudart_path = tmp_dir / "cudart.tar.gz"
                with cudart_path.open("wb") as out:
                    download_verified(selected.cudart, out)
            symlink_path = install_from_archives(
                primary_path,
                install_dir=args.install_dir,
                bin_dir=args.bin_dir,
                cudart_archive=cudart_path,
            )
    except (OSError, EOFError, http.client.HTTPException, tarfile.TarError, RuntimeError) as exc:
        _err(f"[drove] error: llama.cpp installation failed: {exc}")
        return 1

    ok, detail = verify_llama_server(symlink_path)
    if not ok:
        _err(
            f"[drove] error: llama-server was extracted to {symlink_path} but could not start:\n"
            f"{detail}"
        )
        return 1

    _log(f"[drove] llama-server installed: {symlink_path} ({detail})")
    _warn_if_not_on_path(args.bin_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
