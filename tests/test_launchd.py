"""Tests for the macOS launchd user-agent plist (drove.launchd)."""

from __future__ import annotations

import plistlib
from pathlib import Path

from drove.launchd import LAUNCHD_LABEL, build_launchd_plist, write_launchd_plist


def test_launchd_plist_round_trips_valid_xml(tmp_path: Path) -> None:
    plist_file = tmp_path / "LaunchAgents" / "dev.drove.server.plist"
    log_file = tmp_path / "Logs" / "drove" / "server.log"
    write_launchd_plist(
        plist_file,
        drove_bin="/Users/daniel/.local/bin/drove",
        env_path="/opt/homebrew/bin:/usr/bin:/bin",
        log_path=log_file,
    )
    parsed = plistlib.loads(plist_file.read_bytes())
    assert parsed["Label"] == LAUNCHD_LABEL
    assert parsed["ProgramArguments"] == ["/Users/daniel/.local/bin/drove", "server"]
    assert parsed["EnvironmentVariables"] == {"PATH": "/opt/homebrew/bin:/usr/bin:/bin"}
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["StandardOutPath"] == str(log_file)
    assert build_launchd_plist("/bin/drove", env_path="/bin").startswith(b"<?xml")
