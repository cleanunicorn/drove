"""Build the bundled chat frontend once per source revision and platform."""

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


class BuildUnavailable(Exception):
    """The bundled frontend cannot be built on this machine."""


def _sources() -> Path:
    # Resolve relative to the installed package, never the user's workspace.
    package = Path(__file__).resolve().parent
    bundled = package / "_go_chat"
    if not bundled.is_dir() and package.parent.name == "src":
        return package.parent.parent / "go/chat"  # Editable checkout.
    return bundled


def _cache_path(source: Path) -> Path:
    home = Path.home()
    if not home.is_absolute():
        raise BuildUnavailable("Go chat needs an absolute home directory for its cache.")
    digest = hashlib.sha256()
    files = [source / "go.mod", source / "go.sum", *sorted(source.glob("*.go"))]
    for path in files:
        if not path.name.endswith("_test.go"):
            digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    key = f"{sys.platform}-{platform.machine()}-{digest.hexdigest()[:24]}"
    return home / ".cache/drove/chat" / key / "drove-chat"


def bundled_client() -> Path:
    source = _sources()
    try:
        target = _cache_path(source)
        if target.is_file() and os.access(target, os.X_OK):
            return target
        go = shutil.which("go")
        if not go or not Path(go).is_absolute():
            raise BuildUnavailable("Go 1.25 or newer is needed to build the chat interface.")
        print("Building the Go chat interface for this version…", file=sys.stderr)
        target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        # Concurrent first launches must only see a complete executable.
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            output = Path(tmp) / "drove-chat"
            env = dict(os.environ, GOWORK="off", CGO_ENABLED="0")
            for name in ("GOOS", "GOARCH"):
                env.pop(name, None)
            subprocess.run(
                [go, "build", "-mod=readonly", "-buildvcs=false", "-trimpath", "-o", output, "."],
                cwd=source,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                check=True,
                timeout=300,
            )
            if not os.access(output, os.X_OK):
                raise BuildUnavailable("The Go chat cache does not allow executable files.")
            output.replace(target)
        return target
    except (OSError, subprocess.SubprocessError) as exc:
        raise BuildUnavailable("Could not build the Go chat interface.") from exc


if __name__ == "__main__":
    try:
        bundled_client()
    except BuildUnavailable as error:
        print(f"[drove] {error} Python chat remains available.", file=sys.stderr)
