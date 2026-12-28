"""Stage the same source-keyed Blood binary for checkout use and release packaging."""

import argparse
import subprocess
import sys
from pathlib import Path

from drove.gguf_binary import BINARY, SOURCE, build_reader
from drove.go_release import current_go_platform, gguf_source_digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intel-mac", action="store_true", help="Cross-compile on Apple Silicon")
    args = parser.parse_args()
    host = ("darwin", "amd64") if args.intel_mac else current_go_platform()
    if host is None:
        parser.error("Unsupported platform")
    root = Path("build")
    output = root / "gguf" / gguf_source_digest(SOURCE) / f"{BINARY}-{host[0]}-{host[1]}"
    try:
        build_reader(output, intel_mac=args.intel_mac)
    except subprocess.CalledProcessError as exc:
        sys.stderr.buffer.write(exc.stdout + exc.stderr)
        raise SystemExit(exc.returncode) from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    if not args.intel_mac:
        # Keep a stable path for direct invocation, independent of the source digest.
        link = root / BINARY
        link.unlink(missing_ok=True)
        link.symlink_to(output.relative_to(root))
    print(output)


if __name__ == "__main__":
    main()
