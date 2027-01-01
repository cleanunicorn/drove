"""`drove upgrade`: receipt parsing, package specs, and the uv reinstall command."""

from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
import venv
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from click import unstyle
from rich.console import Console
from typer.testing import CliRunner

from drove import checkout
from drove.cli import upgrade as upgrade_mod
from drove.cli.main import app
from drove.proxy_binary import NO_PROXY_EXIT_CODE

UV = "/fake/bin/uv"
COMMIT = "745f0c1e0c4cceb1a2ee42a3edc659d9f563488a"

UV_SUCCESS_STDERR = """\
Resolved 43 packages in 800ms
Uninstalled 1 package in 1ms
Installed 1 package in 3ms
 - drove==0.27.0 (from git+https://github.com/cleanunicorn/drove.git@99c269a7ae5ff36ec4142bdaaf7e0309d14bbdfc)
 + drove==0.28.0 (from git+https://github.com/cleanunicorn/drove.git@745f0c1e0c4cceb1a2ee42a3edc659d9f563488a)
Installed 1 executable: drove
"""


def _output(result: Any) -> str:
    return " ".join(unstyle(result.output).split())


def _write_receipt(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "tools" / "drove" / "uv-receipt.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


class FakeRun:
    """Records subprocess calls and simulates uv, git, drove and the service manager."""

    def __init__(self, *, returncode: int = 0, stderr: str = UV_SUCCESS_STDERR) -> None:
        self.calls: list[list[str]] = []
        self.returncode = returncode
        self.stderr = stderr
        self.remote = f"{COMMIT}\tHEAD\n"
        self.broken_binary: str | None = None
        self.service_status = (0, "")
        self.restart_code = 0
        self.proxy_code = 0
        self.proxy_env: dict[str, str] = {}

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        if cmd[:2] == ["git", "ls-remote"]:
            return subprocess.CompletedProcess(cmd, self.returncode, self.remote, "")
        if cmd[1:] == ["--version"]:
            if cmd[0] == self.broken_binary:
                return subprocess.CompletedProcess(cmd, 1, "", "ImportError")
            return subprocess.CompletedProcess(cmd, 0, "drove 0.28.0\n", "")
        if cmd[1:] == ["-I", "-m", "drove.proxy_binary"]:
            self.proxy_env = kwargs["env"]
            return subprocess.CompletedProcess(cmd, self.proxy_code)
        if "is-active" in cmd or "print" in cmd:
            code, output = self.service_status
            return subprocess.CompletedProcess(cmd, code, output, "")
        if "try-restart" in cmd or "kickstart" in cmd:
            result = subprocess.CompletedProcess(cmd, self.restart_code, "", "restart failed")
            if kwargs.get("check"):
                result.check_returncode()
            return result
        return subprocess.CompletedProcess(cmd, self.returncode, "", self.stderr)

    def stream(self, cmd: list[str]) -> tuple[int, str]:
        self.calls.append(list(cmd))
        return self.returncode, self.stderr

    @property
    def installs(self) -> list[list[str]]:
        return [c for c in self.calls if c[:3] == [UV, "tool", "install"]]


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Hermetic upgrade environment: fake uv, git, receipt lookup, and subprocesses."""
    state: dict[str, Any] = {
        "receipt": None,
        "run": FakeRun(),
        "home": tmp_path / "home",
        "release": "v0.28.0",
    }
    state["home"].mkdir()
    binary = tmp_path / "drove"
    binary.touch()
    monkeypatch.setattr(upgrade_mod, "_find_uv", lambda: UV)
    monkeypatch.setattr(upgrade_mod, "_find_receipt_path", lambda _uv: state["receipt"])
    monkeypatch.setattr(upgrade_mod, "_current_version", lambda: "0.27.0")
    monkeypatch.setattr(upgrade_mod, "latest_release_tag", lambda _repo: state["release"])
    monkeypatch.setattr(
        upgrade_mod.shutil,
        "which",
        lambda name: str(binary) if name == "drove" else f"/usr/bin/{name}",
    )
    monkeypatch.setattr(upgrade_mod.subprocess, "run", lambda *a, **k: state["run"](*a, **k))
    monkeypatch.setattr(upgrade_mod, "_run_streaming", lambda cmd: state["run"].stream(cmd))
    monkeypatch.setattr(upgrade_mod.Path, "home", classmethod(lambda cls: state["home"]))
    return state


# ── receipt parsing ─────────────────────────────────────────────────────────────


def test_current_version_uses_installed_metadata_when_available() -> None:
    with patch("importlib.metadata.distribution") as distribution:
        distribution.return_value.version = "0.28.0rc1"
        assert upgrade_mod._current_version() == "0.28.0rc1"
        distribution.assert_called_once_with("drove")
        distribution.side_effect = PackageNotFoundError("drove")
        assert upgrade_mod._current_version() is None


def test_parse_receipt_reads_extras_python_with_packages_and_entrypoint(tmp_path: Path) -> None:
    receipt = _write_receipt(
        tmp_path,
        """
[tool]
requirements = [
    { name = "drove", extras = ["asr", "mlx"], git = "https://github.com/me/d.git?rev=v0.27.0" },
    { name = "rich", specifier = ">=13" },
    { name = "plugin", extras = ["x"], git = "https://example.test/plugin.git?tag=v1" },
    { name = "local", extras = ["y"], editable = "/src/local" },
    { name = "bare", editable = "/src/bare" },
]
python = "3.14"
entrypoints = [{ name = "drove", install-path = "/home/u/.local/bin/drove", from = "drove" }]
""",
    )
    parsed = upgrade_mod._parse_receipt(receipt)
    assert parsed is not None
    assert parsed.extras == ("asr", "mlx")
    assert parsed.python == "3.14"
    assert parsed.git_url == "https://github.com/me/d.git?rev=v0.27.0"
    assert parsed.with_requirements == (
        "rich>=13",
        "plugin[x] @ git+https://example.test/plugin.git@v1",
    )
    assert parsed.with_editables == ("/src/local[y]", "/src/bare")
    assert parsed.install_path == Path("/home/u/.local/bin/drove")


@pytest.mark.parametrize(
    "body",
    ["not = [valid toml", "[tool]\npython = '3.14'\n", "[tool]\nrequirements = [{ name = 'x' }]\n"],
)
def test_parse_receipt_returns_none_for_unusable_receipts(tmp_path: Path, body: str) -> None:
    assert upgrade_mod._parse_receipt(_write_receipt(tmp_path, body)) is None


# ── package specs ───────────────────────────────────────────────────────────────


def test_spec_without_a_ref_drops_a_pinned_receipt_rev(tmp_path: Path) -> None:
    receipt = upgrade_mod.ToolReceipt(
        receipt_path=tmp_path / "r.toml", git_url="https://github.com/me/drove.git?rev=v0.1.0"
    )
    spec, source, needs_git = upgrade_mod._build_package_spec(
        None, receipt=receipt, extras=("asr",), ref=None
    )
    assert spec == "drove[asr] @ git+https://github.com/me/drove.git"
    assert source == "https://github.com/me/drove.git"
    assert needs_git


def test_spec_ignores_a_receipt_file_url_whose_checkout_is_gone(tmp_path: Path) -> None:
    receipt = upgrade_mod.ToolReceipt(
        receipt_path=tmp_path / "r.toml", git_url=(tmp_path / "gone").as_uri()
    )
    spec, _, _ = upgrade_mod._build_package_spec(None, receipt=receipt, extras=(), ref="v0.28.0")
    assert spec == f"drove @ git+{upgrade_mod.DEFAULT_REPO_URL}@v0.28.0"


def test_spec_converts_scp_style_ssh_urls() -> None:
    spec, _, _ = upgrade_mod._build_package_spec(
        "git@github.com:me/drove.git", receipt=None, extras=(), ref="main"
    )
    assert spec == "drove @ git+ssh://git@github.com/me/drove.git@main"


def test_spec_installs_a_local_checkout_directly_without_a_ref(tmp_path: Path) -> None:
    spec, source, needs_git = upgrade_mod._build_package_spec(
        str(tmp_path), receipt=None, extras=("asr", "mlx"), ref=None
    )
    assert spec == f"{tmp_path.resolve()}[asr,mlx]"
    assert source == str(tmp_path.resolve())
    assert not needs_git


def test_spec_installs_a_local_checkout_ref_through_git(tmp_path: Path) -> None:
    spec, _, needs_git = upgrade_mod._build_package_spec(
        str(tmp_path), receipt=None, extras=(), ref="feature"
    )
    assert spec == f"drove @ git+{tmp_path.resolve().as_uri()}@feature"
    assert needs_git


@pytest.mark.parametrize(
    ("repo", "ref", "message"),
    [
        (None, "  ", "--ref cannot be empty"),
        ("  ", None, "--repo cannot be empty"),
        ("https://github.com/me/drove.git@v1", "v2", "already includes a '@ref'"),
        ("/definitely/not/a/dir", None, "Repository directory not found"),
        ("git@github.com", None, "Invalid SSH Git URL"),
    ],
)
def test_spec_rejects_bad_repo_and_ref(repo: str | None, ref: str | None, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        upgrade_mod._build_package_spec(repo, receipt=None, extras=(), ref=ref)


def test_installed_revision_comes_from_the_added_package_line() -> None:
    assert upgrade_mod._extract_installed_revision(UV_SUCCESS_STDERR) == "745f0c1"
    assert upgrade_mod._extract_installed_revision("Installed 1 executable: drove") is None


# ── the command ─────────────────────────────────────────────────────────────────


@pytest.fixture
def git_install(tmp_path: Path, env: dict[str, Any]) -> Path:
    receipt = _write_receipt(
        tmp_path,
        '[tool]\nrequirements = [{ name = "drove", git = "https://example.test/drove.git" }]\n',
    )
    env["receipt"] = receipt
    metadata = receipt.parent / "lib/python3.14/site-packages/drove-0.27.0.dist-info"
    metadata.mkdir(parents=True)
    origin = metadata / "direct_url.json"
    origin.write_text(json.dumps({"vcs_info": {"vcs": "git", "commit_id": COMMIT}}))
    return origin


def test_upgrade_skips_current_git_install(git_install: Path, env: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert "already up to date" in _output(result)
    assert "Restart" not in result.output
    assert env["run"].calls == [
        ["git", "ls-remote", "--", "https://example.test/drove.git", "HEAD"]
    ]


@pytest.fixture
def github_install(git_install: Path, env: dict[str, Any]) -> Path:
    env["receipt"].write_text(
        f'[tool]\nrequirements = [{{ name = "drove", git = "{upgrade_mod.DEFAULT_REPO_URL}" }}]\n'
    )
    return git_install


def test_upgrade_installs_the_latest_release(github_install: Path, env: dict[str, Any]) -> None:
    env["run"].remote = f"{'a' * 40}\trefs/tags/v0.28.0\n"
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    [install] = env["run"].installs
    assert install[-1] == f"drove @ git+{upgrade_mod.DEFAULT_REPO_URL}@v0.28.0"


def test_upgrade_compares_the_commit_an_annotated_release_tag_points_to(
    github_install: Path, env: dict[str, Any]
) -> None:
    env["run"].remote = f"{'a' * 40}\trefs/tags/v0.28.0\n{COMMIT}\trefs/tags/v0.28.0^{{}}\n"
    result = CliRunner().invoke(app, ["upgrade"])
    assert "already up to date" in _output(result)
    assert env["run"].installs == []


def test_upgrade_never_downgrades_a_newer_install(
    github_install: Path, env: dict[str, Any]
) -> None:
    env["release"] = "v0.26.0"
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert "0.27.0 is newer than the latest release (v0.26.0)" in _output(result)
    assert env["run"].calls == []


@pytest.mark.parametrize("args", [[], ["--dry-run"], ["--force"]])
def test_upgrade_does_not_install_main_when_the_release_lookup_fails(
    github_install: Path,
    env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
) -> None:
    def fail(_repo: str) -> str:
        raise OSError("Could not look up the latest release: offline")

    monkeypatch.setattr(upgrade_mod, "latest_release_tag", fail)
    result = CliRunner().invoke(app, ["upgrade", *args])
    assert result.exit_code == 1
    assert "offline" in _output(result)
    assert "--ref main" in _output(result)
    assert env["run"].calls == []
    # Naming a version needs no lookup.
    assert CliRunner().invoke(app, ["upgrade", "--ref", "main"]).exit_code == 0


@pytest.mark.parametrize(
    ("url", "repo"),
    [
        ("https://github.com/me/drove.git", "me/drove"),
        ("ssh://git@github.com/me/drove", "me/drove"),
        ("https://gitlab.com/me/drove.git", None),
        ("file:///src/drove", None),
    ],
)
def test_only_github_repositories_are_asked_for_releases(
    monkeypatch: pytest.MonkeyPatch, url: str, repo: str | None
) -> None:
    monkeypatch.setattr(upgrade_mod, "latest_release_tag", lambda asked: f"asked {asked}")
    assert upgrade_mod._latest_release(url) == (f"asked {repo}" if repo else None)


@pytest.mark.parametrize("remote", ["", "invalid\tHEAD\n", f"{COMMIT[:-1]}b\tHEAD\n"])
def test_upgrade_installs_when_head_differs_or_is_unknown(
    git_install: Path, env: dict[str, Any], remote: str
) -> None:
    env["run"].remote = remote
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert len(env["run"].installs) == 1


def test_upgrade_continues_after_remote_timeout(git_install: Path, env: dict[str, Any]) -> None:
    with patch.object(
        upgrade_mod.subprocess, "run", side_effect=subprocess.TimeoutExpired("git", 10)
    ) as run:
        result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert run.call_args_list[0].args[0][:2] == ["git", "ls-remote"]
    assert len(env["run"].installs) == 1


def test_upgrade_tolerates_invalid_install_metadata(git_install: Path, env: dict[str, Any]) -> None:
    git_install.write_text("invalid json")
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert len(env["run"].installs) == 1


@pytest.mark.parametrize(
    "args", [["--force"], ["--ref", "v0.27.0"], ["--extras", "asr"], ["--repo", "https://x/d"]]
)
def test_upgrade_honors_explicit_install_requests(
    git_install: Path, env: dict[str, Any], args: list[str]
) -> None:
    result = CliRunner().invoke(app, ["upgrade", *args])
    assert result.exit_code == 0, result.output
    assert len(env["run"].installs) == 1


def test_upgrade_dry_run_does_not_query_remote(git_install: Path, env: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["upgrade", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "tool install" in result.output
    assert env["run"].calls == []


@pytest.fixture
def installed_changelog(
    git_install: Path, env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Simulate uv replacing the installed tool while a checkout runs the upgrade."""
    monkeypatch.setattr(upgrade_mod, "_current_version", lambda: "0.28.0")
    env["run"].remote = f"{'a' * 40}\tHEAD\n"
    tool = env["receipt"].parent
    (tool / "bin").mkdir()
    (tool / "bin/drove").touch()
    packages = tool / "lib/python3.15/site-packages"
    changelog = packages / "drove/CHANGELOG.md"
    changelog.parent.mkdir(parents=True)

    def install(cmd: list[str]) -> tuple[int, str]:
        git_install.parent.rename(packages / "drove-0.28.0.dist-info")
        return env["run"].stream(cmd)

    monkeypatch.setattr(upgrade_mod, "_run_streaming", install)
    return changelog


def test_upgrade_shows_only_new_releases(
    installed_changelog: Path, systemd_service: FakeRun
) -> None:
    installed_changelog.write_text("""\
# CHANGELOG
## [Unreleased]
- Pending work
## v0.29.0 (2026-12-10)
- Future release
## v0.28.0 (2026-12-09)
### Added
- Added [`drove example`](docs/example.md)
  with more options.
## v0.27.10 (2026-12-08)
### Fixed
- Fixed [red] text.\x1b[2J
## v0.27.0 (2026-12-07)
- Previously installed
## v0.9.0 (2026-10-24)
- Older release
""")
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    output = _output(result)
    assert "Changelog v0.28.0 (2026-12-09) Added" in output
    assert "Added drove example with more options." in output
    assert "v0.27.10 (2026-12-08) Fixed" in output
    assert "Fixed [red] text." in output
    assert "\x1b[2J" not in result.stdout
    for excluded in ("Pending work", "Future release", "Previously installed", "Older release"):
        assert excluded not in output
    assert "Upgraded drove from 0.27.0 to 0.28.0" in output
    assert "Requested a restart" in output


def test_upgrade_does_not_emit_broken_terminal_links(installed_changelog: Path) -> None:
    installed_changelog.write_text(
        "## v0.28.0\n\n- See the [guide](docs/example.md) and [site](https://drove.dev).\n"
    )
    terminal = Console(force_terminal=True, color_system="standard", no_color=False)
    with patch.object(upgrade_mod, "console", return_value=terminal):
        result = CliRunner().invoke(app, ["upgrade"], color=True)
    assert result.exit_code == 0, result.output
    assert "guide" in result.stdout
    assert "docs/example.md" not in result.stdout
    assert "https://drove.dev" in result.stdout


def test_upgrade_restarts_if_changelog_pipe_closes(
    installed_changelog: Path, systemd_service: FakeRun
) -> None:
    installed_changelog.write_text("## v0.28.0\n\n- Changed a setting.\n")
    with patch.object(upgrade_mod, "console") as terminal:
        # Rich exits when the downstream reader closes stdout.
        terminal.return_value.print.side_effect = SystemExit(1)
        result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 1
    assert ["systemctl", "--user", "try-restart", "drove.service"] in systemd_service.calls


@pytest.mark.parametrize("version", ["0.27.0", "0.26.0", None])
def test_upgrade_skips_changelog_without_a_verified_newer_version(
    installed_changelog: Path, version: str | None
) -> None:
    installed_changelog.write_text("## v0.27.0 (2026-12-07)\n\n- Previously installed\n")
    with patch.object(upgrade_mod, "_probe_installed_version", return_value=version):
        result = CliRunner().invoke(app, ["upgrade", "--force"])
    assert result.exit_code == 0, result.output
    assert "Changelog" not in result.output


@pytest.mark.parametrize("contents", [None, b"\xff", b"## [Unreleased]\n\n- Pending work\n"])
def test_upgrade_restarts_even_without_release_notes(
    installed_changelog: Path, systemd_service: FakeRun, contents: bytes | None
) -> None:
    if contents is not None:
        installed_changelog.write_bytes(contents)
    result = CliRunner().invoke(app, ["upgrade", "--ref", "v0.28.0"])
    assert result.exit_code == 0, result.output
    assert "Changelog" not in result.output
    assert "Requested a restart" in result.output


@pytest.fixture
def checkout_install(tmp_path: Path, env: dict[str, Any]) -> Path:
    receipt = _write_receipt(
        tmp_path, '[tool]\nrequirements = [{ name = "drove", directory = "/src/drove" }]\n'
    )
    env["receipt"] = receipt
    metadata = receipt.parent / "lib/python3.14/site-packages/drove-0.27.0.dist-info"
    metadata.mkdir(parents=True)
    return metadata / checkout.REVISION_FILE


def test_checkout_upgrade_skips_matching_untagged_commit(
    checkout_install: Path, env: dict[str, Any]
) -> None:
    checkout_install.write_text(COMMIT + "\n")
    env["run"].remote = f"{COMMIT}\trefs/tags/v0.28.0\n"
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert "already up to date" in _output(result)
    assert "installing from GitHub" not in _output(result)
    refs = ["refs/tags/v0.28.0^{}", "refs/tags/v0.28.0"]
    assert env["run"].calls == [["git", "ls-remote", "--", upgrade_mod.DEFAULT_REPO_URL, *refs]]


@pytest.mark.parametrize("recorded", [None, "invalid", "a" * 40])
def test_checkout_upgrade_never_infers_installed_commit_from_release_tag(
    checkout_install: Path, env: dict[str, Any], recorded: str | None
) -> None:
    if recorded:
        checkout_install.write_text(recorded)
    env["release"] = "v0.27.0"
    env["run"].remote = f"{COMMIT}\trefs/tags/v0.27.0\n"
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert "installing from GitHub" in _output(result)
    assert len(env["run"].installs) == 1


def test_local_repo_install_records_commit_for_next_upgrade(
    checkout_install: Path, env: dict[str, Any], tmp_path: Path
) -> None:
    with patch("drove.checkout.clean_revision", return_value=COMMIT):
        result = CliRunner().invoke(app, ["upgrade", "--repo", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert checkout_install.read_text().strip() == COMMIT
    env["run"].remote = f"{COMMIT}\trefs/tags/v0.28.0\n"
    current = CliRunner().invoke(app, ["upgrade"])
    assert current.exit_code == 0, current.output
    assert "already up to date" in _output(current)
    assert len(env["run"].installs) == 1


def test_record_checkout_requires_a_stable_clean_revision(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    tool = tmp_path / "tool"
    metadata = tool / "lib/python3.14/site-packages/drove-0.27.0.dist-info"
    metadata.mkdir(parents=True)
    stamp = metadata / checkout.REVISION_FILE
    assert checkout.clean_revision(source) is None

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    git("init", "-q")
    tracked = source / "tracked"
    tracked.write_text("original")
    git("add", "tracked")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "fixture",
    )
    head = git("rev-parse", "HEAD")
    assert checkout.clean_revision(source) == head
    checkout.record_checkout(tool, source, "a" * 40)
    assert not stamp.exists()

    tracked.write_text("dirty")
    checkout.record_checkout(tool, source, head)
    assert not stamp.exists()
    tracked.write_text("original")
    checkout.record_checkout(tool, source, head)
    assert stamp.read_text().strip() == head

    (source / "untracked").touch()
    assert checkout.clean_revision(source) is None
    assert stamp.read_text().strip() == head


def test_upgrade_reinstalls_with_the_receipts_extras_python_and_with_packages(
    tmp_path: Path, env: dict[str, Any]
) -> None:
    binary = tmp_path / "bin" / "drove"
    binary.parent.mkdir()
    binary.touch()
    env["receipt"] = _write_receipt(
        tmp_path,
        f"""
[tool]
requirements = [
    {{ name = "drove", extras = ["asr"], git = "https://github.com/cleanunicorn/drove.git" }},
    {{ name = "rich", specifier = ">=13" }},
    {{ name = "local", editable = "/src/local" }},
]
python = "3.13"
entrypoints = [{{ name = "drove", install-path = "{binary}", from = "drove" }}]
""",
    )
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert env["run"].installs == [
        [
            UV,
            "tool",
            "install",
            "--force",
            "--upgrade",
            "--reinstall-package",
            "drove",
            "--python",
            "3.13",
            "--with",
            "rich>=13",
            "--with-editable",
            "/src/local",
            "drove[asr] @ git+https://github.com/cleanunicorn/drove.git@v0.28.0",
        ]
    ]
    output = _output(result)
    assert "Upgraded drove from 0.27.0 to 0.28.0 (745f0c1)." in output
    assert "Restart any running drove server" in output
    assert [str(binary), "--version"] in env["run"].calls


def test_upgrade_without_a_receipt_uses_default_extras_and_python(env: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["upgrade", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert env["run"].calls == []
    assert result.output.strip().endswith(
        f"--python 3.14 'drove[asr,mlx] @ git+{upgrade_mod.DEFAULT_REPO_URL}@v0.28.0'"
    )


def test_upgrade_extras_option_overrides_and_empty_means_none(env: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["upgrade", "--dry-run", "--extras", ""])
    assert result.exit_code == 0, result.output
    assert f"'drove @ git+{upgrade_mod.DEFAULT_REPO_URL}@v0.28.0'" in result.output


def test_upgrade_notes_that_a_checkout_install_switches_to_github(
    tmp_path: Path, env: dict[str, Any]
) -> None:
    env["receipt"] = _write_receipt(
        tmp_path,
        '[tool]\nrequirements = [{ name = "drove", directory = "/src/drove" }]\npython = "3.14"\n',
    )
    result = CliRunner().invoke(app, ["upgrade", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "installed from the local checkout /src/drove" in _output(result)
    assert f"'drove @ git+{upgrade_mod.DEFAULT_REPO_URL}@v0.28.0'" in result.output


def test_upgrade_refuses_an_editable_install_unless_forced(
    tmp_path: Path, env: dict[str, Any]
) -> None:
    env["receipt"] = _write_receipt(
        tmp_path,
        '[tool]\nrequirements = [{ name = "drove", editable = "/src/drove" }]\npython = "3.14"\n',
    )
    refused = CliRunner().invoke(app, ["upgrade"])
    assert refused.exit_code == 1
    assert "editable mode from /src/drove" in _output(refused)
    assert env["run"].calls == []

    forced = CliRunner().invoke(app, ["upgrade", "--force"])
    assert forced.exit_code == 0, forced.output
    assert len(env["run"].installs) == 1


def test_upgrade_reports_uv_failure_with_its_error_lines(env: dict[str, Any]) -> None:
    env["run"] = FakeRun(
        returncode=2,
        stderr="Updating https://github.com/x\nerror: Failed to fetch\nCaused by: no network\n",
    )
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 1
    output = _output(result)
    assert "uv exited with 2" in output
    assert "error: Failed to fetch Caused by: no network" in output


def test_upgrade_rejects_a_bad_ref_with_usage_exit_code(env: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["upgrade", "--ref", " "])
    assert result.exit_code == 2
    assert "--ref cannot be empty" in _output(result)


def test_upgrade_fails_cleanly_without_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upgrade_mod, "_find_uv", lambda: None)
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 1
    assert "uv was not found" in _output(result)


def test_upgrade_fails_cleanly_without_git(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(upgrade_mod.shutil, "which", lambda name: None)
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 1
    assert "git was not found" in _output(result)
    assert env["run"].calls == []


def test_upgrade_runs_even_when_the_config_file_is_broken(
    tmp_path: Path, env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = tmp_path / "config.toml"
    broken.write_text("listen_port = [not valid toml")
    monkeypatch.setenv("DROVE_CONFIG", str(broken))
    result = CliRunner().invoke(app, ["upgrade", "--dry-run"])
    assert result.exit_code == 0, result.output


@pytest.fixture
def systemd_service(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> FakeRun:
    monkeypatch.setattr(sys, "platform", "linux")
    unit = env["home"] / ".config/systemd/user/drove.service"
    unit.parent.mkdir(parents=True)
    unit.touch()
    return env["run"]


@pytest.fixture
def installed_tool(git_install: Path, env: dict[str, Any]) -> Path:
    env["run"].remote = f"{'a' * 40}\tHEAD\n"
    bin_dir = env["receipt"].parent / "bin"
    bin_dir.mkdir()
    (bin_dir / "drove").touch()
    return bin_dir


def test_upgrade_restarts_running_systemd_service_after_install(
    installed_tool: Path, systemd_service: FakeRun
) -> None:
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert systemd_service.calls[-5:] == [
        systemd_service.installs[0],
        [str(installed_tool / "drove"), "--version"],
        ["systemctl", "--user", "is-active", "--quiet", "drove.service"],
        [str(installed_tool / "python"), "-I", "-m", "drove.proxy_binary"],
        ["systemctl", "--user", "try-restart", "drove.service"],
    ]
    assert "Requested a restart" in result.output
    assert "Restart any running" not in result.output


@pytest.mark.parametrize("code", [1, NO_PROXY_EXIT_CODE, -signal.SIGKILL])
def test_upgrade_keeps_the_old_server_running_if_the_proxy_check_fails(
    installed_tool: Path,
    systemd_service: FakeRun,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
) -> None:
    monkeypatch.setenv("DROVE_PROXY_BIN", "/only/in/this/shell")
    # uv has already replaced the package used by the running command.
    monkeypatch.setitem(sys.modules, "drove.proxy_binary", None)
    systemd_service.proxy_code = code
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert [
        str(installed_tool / "python"),
        "-I",
        "-m",
        "drove.proxy_binary",
    ] in systemd_service.calls
    assert "DROVE_PROXY_BIN" not in systemd_service.proxy_env
    assert not any("try-restart" in cmd for cmd in systemd_service.calls)
    output = _output(result)
    assert "still runs the previous version" in output
    assert "systemctl --user restart drove.service" in output


def test_upgrade_does_not_restart_without_the_installed_interpreter(
    systemd_service: FakeRun,
) -> None:
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert not any("try-restart" in cmd for cmd in systemd_service.calls)
    assert "still runs the previous version" in _output(result)


@pytest.mark.parametrize("failure", [OSError(), subprocess.TimeoutExpired("python", 600)])
def test_proxy_check_requires_the_helper_to_finish(tmp_path: Path, failure: Exception) -> None:
    with patch.object(upgrade_mod.subprocess, "run", side_effect=failure):
        assert not upgrade_mod._proxy_ready(tmp_path / "bin/python")


def test_proxy_check_distinguishes_legacy_installs_from_broken_helpers(tmp_path: Path) -> None:
    venv.EnvBuilder(symlinks=True).create(tmp_path)
    python = tmp_path / "bin/python"
    packages = next(tmp_path.glob("lib/python*/site-packages"))
    package = packages / "drove"
    package.mkdir()
    (package / "__init__.py").touch()
    metadata = packages / "drove-0.49.0.dist-info"
    metadata.mkdir()
    record = metadata / "RECORD"
    assert not upgrade_mod._proxy_ready(python)  # cannot confirm this is an older install
    record.write_text("drove/__init__.py,,\n")
    assert upgrade_mod._proxy_ready(python)

    record.write_text("drove/__init__.py,,\ndrove/proxy_binary.py,,\n")
    assert not upgrade_mod._proxy_ready(python)  # missing file
    helper = package / "proxy_binary.py"
    helper.write_text("raise PermissionError('unreadable sources')\n")
    assert not upgrade_mod._proxy_ready(python)
    helper.write_text("if __name__ == '__main__': raise SystemExit(3)\n")
    assert not upgrade_mod._proxy_ready(python)
    helper.write_text("assert __name__ == '__main__'\n")
    assert upgrade_mod._proxy_ready(python)


def test_working_path_copy_cannot_mask_a_broken_service_binary(
    git_install: Path, systemd_service: FakeRun, env: dict[str, Any]
) -> None:
    binary = env["receipt"].parent / "bin" / "drove"
    binary.parent.mkdir()
    binary.touch()
    systemd_service.broken_binary = str(binary)
    result = CliRunner().invoke(app, ["upgrade", "--force"])
    assert result.exit_code == 0, result.output
    assert systemd_service.calls == [systemd_service.installs[0], [str(binary), "--version"]]
    assert "Skipped automatic restart" in _output(result)
    assert '"$(uv tool dir)/drove/bin/drove" --version' in _output(result)


def test_upgrade_leaves_stopped_systemd_service_alone(systemd_service: FakeRun) -> None:
    systemd_service.service_status = (3, "")
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert [cmd for cmd in systemd_service.calls if cmd[0] == "systemctl"] == [
        ["systemctl", "--user", "is-active", "--quiet", "drove.service"]
    ]
    assert "restart" not in result.output.lower()


@pytest.mark.parametrize(
    ("status", "running", "warn"),
    [
        ((0, "dev.drove.server = {\n\tstate = running\n}"), True, False),
        ((0, "\tstate = not running\n"), False, False),
        ((113, ""), False, False),  # booted out by make service-stop
        ((1, ""), False, True),
    ],
)
def test_upgrade_only_restarts_running_launchd_agent(
    installed_tool: Path,
    env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    status: tuple[int, str],
    running: bool,
    warn: bool,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(upgrade_mod.os, "getuid", lambda: 501)
    plist = env["home"] / "Library/LaunchAgents/dev.drove.server.plist"
    plist.parent.mkdir(parents=True)
    plist.touch()
    env["run"].service_status = status
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    target = "gui/501/dev.drove.server"
    expected = [["launchctl", "print", target]]
    if running:
        expected.append(["launchctl", "kickstart", "-k", target])
    assert [cmd for cmd in env["run"].calls if cmd[0] == "launchctl"] == expected
    assert ("Requested a restart" in result.output) == running
    assert ("Could not check" in _output(result)) == warn


def test_upgrade_warns_if_service_restart_fails(
    installed_tool: Path, systemd_service: FakeRun
) -> None:
    systemd_service.restart_code = 1
    result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert "Upgraded drove from 0.27.0 to 0.28.0" in _output(result)
    assert "Could not restart" in _output(result)
    assert "restart failed" in _output(result)
    assert "systemctl --user restart drove.service" in _output(result)
    assert "Requested a restart" not in result.output


@pytest.mark.parametrize(
    "failure", [FileNotFoundError(), subprocess.TimeoutExpired("systemctl", 10)]
)
def test_upgrade_survives_unavailable_service_manager(
    systemd_service: FakeRun, failure: Exception
) -> None:
    with (
        patch.object(upgrade_mod, "_probe_installed_version", return_value="0.28.0"),
        patch.object(upgrade_mod.subprocess, "run", side_effect=failure),
    ):
        result = CliRunner().invoke(app, ["upgrade"])
    assert result.exit_code == 0, result.output
    assert "Could not check" in _output(result)
    assert "systemctl --user restart drove.service" in _output(result)
    assert "Requested a restart" not in result.output


@pytest.mark.parametrize(("args", "uv_code"), [([], 0), (["--dry-run"], 0), (["--force"], 1)])
def test_upgrade_does_not_touch_service_on_noop_dry_run_or_failure(
    git_install: Path, systemd_service: FakeRun, args: list[str], uv_code: int
) -> None:
    systemd_service.returncode = uv_code
    result = CliRunner().invoke(app, ["upgrade", *args])
    assert result.exit_code == uv_code, result.output
    assert not any(cmd[0] == "systemctl" for cmd in systemd_service.calls)


def test_upgrade_warns_when_no_uv_tool_install_exists(env: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["upgrade", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "No uv tool install of drove was found" in _output(result)


def test_version_probe_survives_a_hanging_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "drove"
    binary.touch()

    def hang(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, 10)

    monkeypatch.setattr(upgrade_mod.shutil, "which", lambda name: str(binary))
    monkeypatch.setattr(upgrade_mod.subprocess, "run", hang)
    assert upgrade_mod._probe_installed_version(None, None) is None


def test_run_streaming_echoes_output_live_and_returns_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = "import sys; print('out line'); print('err line', file=sys.stderr); sys.exit(3)"
    returncode, output = upgrade_mod._run_streaming([sys.executable, "-c", script])
    assert returncode == 3
    assert "out line" in output and "err line" in output
    echoed = capsys.readouterr().err
    assert "out line" in echoed and "err line" in echoed


def test_defaults_match_the_makefile_install() -> None:
    makefile = (Path(__file__).resolve().parents[1] / "Makefile").read_text()
    python = re.search(r"^DROVE_PYTHON \?= (\S+)$", makefile, re.MULTILINE)
    extras = re.search(r"^DROVE_EXTRAS \?= (\S*)$", makefile, re.MULTILINE)
    assert python is not None and extras is not None
    assert upgrade_mod.DEFAULT_PYTHON == python.group(1)
    assert upgrade_mod.DEFAULT_EXTRAS == upgrade_mod._parse_extras_option(extras.group(1))


def test_upgrade_banner_skips_dry_run(env: dict[str, Any]) -> None:
    with patch("drove.cli.upgrade.banner") as show:
        assert CliRunner().invoke(app, ["upgrade", "--dry-run"]).exit_code == 0
        show.assert_not_called()
        assert CliRunner().invoke(app, ["upgrade"]).exit_code == 0
        show.assert_called_once_with()
