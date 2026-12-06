"""macOS launchd user-agent plist builder for ``make service-install``."""

from __future__ import annotations

import argparse
import plistlib
from pathlib import Path
from typing import Any

from drove.atomic_write import write_text_atomic

LAUNCHD_LABEL = "dev.drove.server"


def default_plist_path(home: Path | None = None) -> Path:
    base = home if home is not None else Path.home()
    return base / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"


def default_log_path(home: Path | None = None) -> Path:
    base = home if home is not None else Path.home()
    return base / "Library" / "Logs" / "drove" / "server.log"


def build_launchd_plist(
    drove_bin: Path | str,
    *,
    env_path: str,
    log_path: Path | str | None = None,
    label: str = LAUNCHD_LABEL,
) -> bytes:
    """Return XML plist bytes for a macOS launchd user agent running ``drove server``."""
    resolved_log = str(log_path if log_path is not None else default_log_path())
    payload: dict[str, Any] = {
        "Label": label,
        "ProgramArguments": [str(drove_bin), "server"],
        "EnvironmentVariables": {"PATH": env_path},
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 5,
        "ProcessType": "Interactive",
        "StandardOutPath": resolved_log,
        "StandardErrorPath": resolved_log,
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True)


def write_launchd_plist(
    output: Path,
    *,
    drove_bin: Path | str,
    env_path: str,
    log_path: Path | str | None = None,
) -> Path:
    target_log = Path(log_path) if log_path is not None else default_log_path()
    target_log.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    xml_text = build_launchd_plist(
        drove_bin,
        env_path=env_path,
        log_path=target_log,
    ).decode("utf-8")
    write_text_atomic(output, xml_text, mode=0o644)
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m drove.launchd")
    parser.add_argument("--bin", required=True, help="Path to drove executable.")
    parser.add_argument("--path", required=True, help="PATH environment variable for the agent.")
    parser.add_argument("--output", type=Path, default=None, help="Destination .plist path.")
    parser.add_argument("--log", type=Path, default=None, help="Log file path.")
    args = parser.parse_args(argv)

    out = args.output if args.output is not None else default_plist_path()
    write_launchd_plist(out, drove_bin=args.bin, env_path=args.path, log_path=args.log)


if __name__ == "__main__":
    main()
