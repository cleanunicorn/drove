"""Resolve or build the Go streaming proxy binary (drove-proxy)."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

from drove.chat_binary import INSTALL_GO_HINT, find_go_toolchain
from drove.go_release import download_prebuilt_binary, proxy_source_digest

PROXY_BIN_ENV = "DROVE_PROXY_BIN"
#: ``python -m drove.proxy_binary`` exits with this when no proxy can be prepared.
#: ``drove upgrade`` runs the module from another version, so keep the value stable.
NO_PROXY_EXIT_CODE = 3
_UPDATE_PROXY_HINT = (
    "Update it with `make install-go-proxy` from a matching checkout, or remove it."
)
STALE_PROXY = f"does not match this drove version. {_UPDATE_PROXY_HINT}"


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


def _source_digest(go_root: Path) -> str:
    try:
        return proxy_source_digest(go_root)
    except OSError as exc:
        raise ProxyBinaryError(
            f"Could not read the bundled Go proxy sources: {exc}. "
            "Check file permissions or reinstall drove."
        ) from exc


def _cache_path(go_root: Path, digest: str | None = None) -> Path:
    home = Path.home()
    if not home.is_absolute():
        raise ProxyBinaryError("Go proxy needs an absolute home directory for its cache.")
    source_digest = digest if digest is not None else _source_digest(go_root)
    key = f"{sys.platform}-{platform.machine()}-{source_digest[:24]}"
    return home / ".cache/drove/proxy" / key / "drove-proxy"


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _override_binary() -> Path | None:
    """The binary ``DROVE_PROXY_BIN`` names, or None if it is unset."""
    override = os.environ.get(PROXY_BIN_ENV)
    if override is None:
        return None
    if not override.strip():
        raise ProxyBinaryError(f"{PROXY_BIN_ENV} is set but empty.")
    candidate = Path(override)
    if not candidate.is_absolute():
        raise ProxyBinaryError(f"{PROXY_BIN_ENV} must be an absolute path: {override!r}")
    if not _is_executable(candidate):
        raise ProxyBinaryError(f"{PROXY_BIN_ENV} is not an executable file: {override!r}")
    return candidate


def _matches_sources(binary: Path) -> bool:
    """Compare a standalone proxy's sources. Raise if the check cannot run."""
    try:
        proc = subprocess.run(
            [str(binary), "--source-digest"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        # Older Go builds run but reject the unknown --source-digest flag.
        if proc.returncode == 2 and proc.stderr.startswith("flag provided but not defined"):
            return False
        proc.check_returncode()
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise ProxyBinaryError(
            f"Could not run standalone proxy {binary}: {exc}. {_UPDATE_PROXY_HINT}"
        ) from exc

    return proc.stdout.strip() == _source_digest(_go_module_root())


class LocalProxy(NamedTuple):
    path: Path
    #: How it was found, for display.
    label: str
    #: Set if it was built from other sources than this drove version ships.
    problem: str | None = None


def local_proxy_binary() -> LocalProxy | None:
    """The proxy already on this machine, in launch order.

    Never downloads or builds. Raises ProxyBinaryError for an invalid override,
    an unusable standalone executable or unreadable bundled sources.
    """
    if override := _override_binary():
        return LocalProxy(override, f"{PROXY_BIN_ENV}={override}")
    standalone = Path.home() / ".local/bin/drove-proxy"
    if _is_executable(standalone):
        problem = None if _matches_sources(standalone) else STALE_PROXY
        return LocalProxy(standalone, f"standalone {standalone}", problem)
    cached = _cache_path(_go_module_root())
    return LocalProxy(cached, f"cached {cached}") if _is_executable(cached) else None


def resolve_proxy_binary() -> Path:
    """Locate an explicit, installed, cached, prebuilt, or locally built drove-proxy."""
    if local := local_proxy_binary():
        if local.problem:
            print(f"[drove] warning: {local.label} {local.problem}", file=sys.stderr)
        return local.path

    go_root = _go_module_root()
    digest = _source_digest(go_root)
    target = _cache_path(go_root, digest)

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
                    f"-ldflags=-X main.sourceDigest={digest}",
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
                raise ProxyBinaryError(
                    "The Go proxy cache (~/.cache/drove/proxy) does not allow executable files. "
                    "Set DROVE_PROXY_BIN to a built drove-proxy on another filesystem."
                )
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
        sys.exit(NO_PROXY_EXIT_CODE)
