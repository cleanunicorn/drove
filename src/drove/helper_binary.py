"""Resolve or build the bundled Go helper binary (drove-helper)."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from drove.chat_binary import inspect_go_toolchain

HELPER_BIN_ENV = "DROVE_GO_HELPER"


class HelperBinaryError(Exception):
    """Configuration or build error for drove-helper."""


class HelperBinaryUnavailable(HelperBinaryError):
    """The bundled Go helper cannot be built on this machine."""


def _go_module_root() -> Path:
    # Resolve relative to the installed package, never the user's workspace.
    package = Path(__file__).resolve().parent
    bundled = package / "_go_proxy"
    if (bundled / "go.mod").is_file() and (bundled / "cmd/drove-helper").is_dir():
        return bundled
    if package.parent.name == "src":
        candidate = package.parent.parent / "go"
        if (candidate / "go.mod").is_file() and (candidate / "cmd/drove-helper").is_dir():
            return candidate
    raise HelperBinaryUnavailable(
        "Bundled Go helper sources were not found; set DROVE_GO_HELPER to a built drove-helper."
    )


def _cache_path(go_root: Path) -> Path:
    home = Path.home()
    if not home.is_absolute():
        raise HelperBinaryUnavailable("Go helper needs an absolute home directory for its cache.")
    digest = hashlib.sha256()
    files = [
        go_root / "go.mod",
        go_root / "go.sum",
        *sorted((go_root / "cmd/drove-helper").glob("*.go")),
        *sorted((go_root / "internal/inventory").glob("*.go")),
        *sorted((go_root / "internal/status").glob("*.go")),
    ]
    for path in files:
        if path.is_file() and not path.name.endswith("_test.go"):
            rel = path.relative_to(go_root).as_posix()
            digest.update(rel.encode() + b"\0" + path.read_bytes() + b"\0")
    key = f"{sys.platform}-{platform.machine()}-{digest.hexdigest()[:24]}"
    return home / ".cache/drove/helper" / key / "drove-helper"


def _select_go() -> str:
    working, outdated = inspect_go_toolchain()
    if working is not None:
        return working[0]
    if outdated is not None:
        raise HelperBinaryUnavailable(
            f"Go 1.25 or newer is needed to build drove-helper (found {outdated[1]})."
        )
    raise HelperBinaryUnavailable("Go 1.25 or newer is needed to build drove-helper.")


def resolve_helper_binary() -> Path:
    """Locate an explicit, installed, or cached Go drove-helper binary."""
    override = os.environ.get(HELPER_BIN_ENV)
    if override is not None:
        if not override.strip():
            raise HelperBinaryError(f"{HELPER_BIN_ENV} is set but empty.")
        candidate = Path(override)
        if not candidate.is_absolute():
            raise HelperBinaryError(f"{HELPER_BIN_ENV} must be an absolute path.")
        if not (candidate.is_file() and os.access(candidate, os.X_OK)):
            raise HelperBinaryError(f"{HELPER_BIN_ENV} is not an executable file.")
        return candidate

    installed = Path.home() / ".local/bin/drove-helper"
    if installed.is_file() and os.access(installed, os.X_OK):
        return installed

    go_root = _go_module_root()
    target = _cache_path(go_root)
    if target.is_file() and os.access(target, os.X_OK):
        return target

    go = _select_go()

    print("Building the Go helper for this version…", file=sys.stderr)
    try:
        target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            output = Path(tmp) / "drove-helper"
            env = dict(os.environ, GOWORK="off", CGO_ENABLED="0")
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
                    "./cmd/drove-helper",
                ],
                cwd=go_root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                check=True,
                timeout=300,
            )
            if not os.access(output, os.X_OK):
                raise HelperBinaryUnavailable(
                    "The Go helper cache does not allow executable files."
                )
            output.replace(target)
        return target
    except HelperBinaryUnavailable:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        raise HelperBinaryUnavailable("Could not build drove-helper.") from exc


if __name__ == "__main__":
    try:
        resolve_helper_binary()
    except HelperBinaryError as err:
        print(f"[drove] {err} Python fallback remains available.", file=sys.stderr)
