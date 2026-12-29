"""Resolve or build the Go streaming proxy binary (drove-proxy)."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from drove.chat_binary import INSTALL_GO_HINT, find_go_toolchain
from drove.go_release import download_prebuilt_binary, proxy_source_digest

PROXY_BIN_ENV = "DROVE_PROXY_BIN"


class ProxyBinaryError(Exception):
    """No usable drove-proxy: the server cannot start without one."""


def _go_module_root() -> Path:
    # Resolve relative to the installed package, never the user's workspace.
    package = Path(__file__).resolve().parent
    bundled = package / "_go_proxy"
    if (bundled / "go.mod").is_file():
        return bundled
    if package.parent.name == "src":
        candidate = package.parent.parent / "go"
        if (candidate / "go.mod").is_file():
            return candidate
    raise ProxyBinaryError(
        "Bundled Go proxy sources were not found; set DROVE_PROXY_BIN to a built drove-proxy."
    )


def _cache_path(go_root: Path, digest: str | None = None) -> Path:
    home = Path.home()
    if not home.is_absolute():
        raise ProxyBinaryError("Go proxy needs an absolute home directory for its cache.")
    source_digest = digest if digest is not None else proxy_source_digest(go_root)
    key = f"{sys.platform}-{platform.machine()}-{source_digest[:24]}"
    return home / ".cache/drove/proxy" / key / "drove-proxy"


def resolve_proxy_binary() -> Path:
    """Locate an explicit, installed, cached, prebuilt, or locally built drove-proxy."""
    override = os.environ.get(PROXY_BIN_ENV)
    if override is not None:
        if not override.strip():
            raise ProxyBinaryError(f"{PROXY_BIN_ENV} is set but empty.")
        candidate = Path(override)
        if not candidate.is_absolute():
            raise ProxyBinaryError(f"{PROXY_BIN_ENV} must be an absolute path: {override!r}")
        if not (candidate.is_file() and os.access(candidate, os.X_OK)):
            raise ProxyBinaryError(f"{PROXY_BIN_ENV} is not an executable file: {override!r}")
        return candidate

    installed = Path.home() / ".local/bin/drove-proxy"
    if installed.is_file() and os.access(installed, os.X_OK):
        return installed

    go_root = _go_module_root()
    digest = proxy_source_digest(go_root)
    target = _cache_path(go_root, digest)
    if target.is_file() and os.access(target, os.X_OK):
        return target

    toolchain = find_go_toolchain()
    downloaded = download_prebuilt_binary(
        binary_name="drove-proxy",
        source_digest=digest,
        target=target,
        # Without a compiler the release is the only source, so keep trying it.
        skip_after_timeout=toolchain is not None,
    )
    if downloaded is not None:
        return downloaded

    if toolchain is None:
        raise ProxyBinaryError(
            "No prebuilt drove-proxy is available for this version, and Go 1.25 or newer "
            f"is needed to build it. Check your network connection. {INSTALL_GO_HINT}"
        )
    go = toolchain[0]

    print("Building the Go streaming proxy for this version…", file=sys.stderr)
    try:
        target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            output = Path(tmp) / "drove-proxy"
            env = dict(os.environ, GOWORK="off", CGO_ENABLED="0", GOPROXY="off")
            for name in ("GOOS", "GOARCH"):
                env.pop(name, None)
            subprocess.run(
                [
                    go,
                    "build",
                    "-mod=readonly",
                    "-buildvcs=false",
                    "-trimpath",
                    "-o",
                    str(output),
                    "./cmd/drove-proxy",
                ],
                cwd=go_root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                check=True,
                timeout=300,
            )
            if not os.access(output, os.X_OK):
                raise ProxyBinaryError("The Go proxy cache does not allow executable files.")
            output.replace(target)
        return target
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProxyBinaryError(
            "Could not build drove-proxy. Check free space and permissions in "
            "~/.cache/drove/proxy, or set DROVE_PROXY_BIN to a built binary."
        ) from exc


if __name__ == "__main__":
    try:
        resolve_proxy_binary()
    except ProxyBinaryError as err:
        print(f"[drove] warning: `drove server` cannot start yet. {err}", file=sys.stderr)
