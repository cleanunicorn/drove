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


def test_default_paths_honor_home_override(tmp_path: Path) -> None:
    from drove.launchd import default_log_path, default_plist_path

    plist = default_plist_path(tmp_path)
    assert plist == tmp_path / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    log = default_log_path(tmp_path)
    assert log == tmp_path / "Library" / "Logs" / "drove" / "server.log"


def test_default_paths_use_real_home_when_no_override(monkeypatch, tmp_path: Path) -> None:
    from drove import launchd

    monkeypatch.setattr(launchd.Path, "home", classmethod(lambda cls: tmp_path))
    expected = tmp_path / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    assert launchd.default_plist_path() == expected
    assert launchd.default_log_path() == tmp_path / "Library" / "Logs" / "drove" / "server.log"


def test_build_launchd_plist_defaults_log_to_default_log_path(monkeypatch, tmp_path: Path) -> None:
    from drove import launchd

    monkeypatch.setattr(launchd, "default_log_path", lambda: tmp_path / "server.log")
    parsed = plistlib.loads(launchd.build_launchd_plist("/bin/drove", env_path="/bin"))
    assert parsed["StandardOutPath"] == str(tmp_path / "server.log")
    assert parsed["StandardErrorPath"] == str(tmp_path / "server.log")


def test_write_launchd_plist_defaults_log_and_creates_log_dir(tmp_path: Path) -> None:
    log_file = tmp_path / "Library" / "Logs" / "drove" / "server.log"
    out = tmp_path / "nested" / "dir" / "agent.plist"
    written = write_launchd_plist(out, drove_bin="/bin/drove", env_path="/bin", log_path=log_file)
    assert written == out
    assert out.exists() and out.stat().st_mode & 0o777 == 0o644
    assert log_file.parent.is_dir()


def test_write_launchd_plist_without_log_uses_default(tmp_path: Path, monkeypatch) -> None:
    from drove import launchd

    monkeypatch.setattr(launchd, "default_log_path", lambda: tmp_path / "default.log")
    out = tmp_path / "agent.plist"
    write_launchd_plist(out, drove_bin="/bin/drove", env_path="/bin")
    parsed = plistlib.loads(out.read_bytes())
    assert parsed["StandardOutPath"] == str(tmp_path / "default.log")


def test_main_writes_plist_to_explicit_output(tmp_path: Path) -> None:
    from drove.launchd import main

    out = tmp_path / "agent.plist"
    main(
        [
            "--bin",
            "/bin/drove",
            "--path",
            "/usr/bin",
            "--output",
            str(out),
            "--log",
            str(tmp_path / "l.log"),
        ]
    )
    parsed = plistlib.loads(out.read_bytes())
    assert parsed["ProgramArguments"] == ["/bin/drove", "server"]
    assert parsed["EnvironmentVariables"] == {"PATH": "/usr/bin"}


def test_main_defaults_output_to_default_plist_path(tmp_path: Path, monkeypatch) -> None:
    from drove import launchd

    plist = tmp_path / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    monkeypatch.setattr(launchd, "default_plist_path", lambda: plist)
    launchd.main(["--bin", "/bin/drove", "--path", "/usr/bin"])
    assert plist.exists()


def test_main_requires_bin_and_path(tmp_path: Path, capsys) -> None:
    import pytest

    from drove.launchd import main

    with pytest.raises(SystemExit) as excinfo:
        main(["--bin", "/bin/drove"])
    assert excinfo.value.code == 2
