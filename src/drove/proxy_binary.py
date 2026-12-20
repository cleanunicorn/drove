"""Resolve or build the opt-in Go streaming proxy binary (drove-proxy)."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROXY_IMPL_ENV = "DROVE_PROXY_IMPL"
PROXY_BIN_ENV = "DROVE_PROXY_BIN"


class ProxyBinaryUnavailable(Exception):
    """The Go proxy binary cannot be found or built."""


def selected_proxy_impl(cli_override: str | None = None) -> str:
    """Return 'python' (default) or 'go' from CLI override or DROVE_PROXY_IMPL."""
    raw = cli_override if cli_override is not None else os.environ.get(PROXY_IMPL_ENV, "python")
    value = raw.strip().lower()
    if value in ("", "python"):
        return "python"
    if value == "go":
        return "go"
    raise ValueError(f"Unsupported proxy implementation {raw!r}; expected 'python' or 'go'.")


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
    raise ProxyBinaryUnavailable(
        "Bundled Go proxy sources were not found; set DROVE_PROXY_BIN to a built drove-proxy."
    )


def _cache_path(go_root: Path) -> Path:
    home = Path.home()
    if not home.is_absolute():
        raise ProxyBinaryUnavailable("Go proxy needs an absolute home directory for its cache.")
    digest = hashlib.sha256()
    files = [
        go_root / "go.mod",
        go_root / "go.sum",
        *sorted((go_root / "cmd/drove-proxy").glob("*.go")),
        *sorted((go_root / "internal/proxy").glob("*.go")),
    ]
    for path in files:
        if path.is_file() and not path.name.endswith("_test.go"):
            rel = path.relative_to(go_root).as_posix()
            digest.update(rel.encode() + b"\0" + path.read_bytes() + b"\0")
    key = f"{sys.platform}-{platform.machine()}-{digest.hexdigest()[:24]}"
    return home / ".cache/drove/proxy" / key / "drove-proxy"


def resolve_proxy_binary() -> Path:
    """Locate an explicit, installed, or cached Go drove-proxy binary."""
    override = os.environ.get(PROXY_BIN_ENV)
    if override is not None:
        if not override.strip():
            raise ProxyBinaryUnavailable(f"{PROXY_BIN_ENV} is set but empty.")
        candidate = Path(override)
        if not candidate.is_absolute():
            raise ProxyBinaryUnavailable(f"{PROXY_BIN_ENV} must be an absolute path: {override!r}")
        if not (candidate.is_file() and os.access(candidate, os.X_OK)):
            raise ProxyBinaryUnavailable(f"{PROXY_BIN_ENV} is not an executable file: {override!r}")
        return candidate

    installed = Path.home() / ".local/bin/drove-proxy"
    if installed.is_file() and os.access(installed, os.X_OK):
        return installed

    go_root = _go_module_root()
    target = _cache_path(go_root)
    if target.is_file() and os.access(target, os.X_OK):
        return target

    go = shutil.which("go")
    if not go or not Path(go).is_absolute():
        raise ProxyBinaryUnavailable("Go 1.25 or newer is needed to build drove-proxy.")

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
                raise ProxyBinaryUnavailable("The Go proxy cache does not allow executable files.")
            output.replace(target)
        return target
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProxyBinaryUnavailable("Could not build drove-proxy.") from exc
