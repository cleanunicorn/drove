"""Release notes must come from reviewed bullets, never commit messages."""

import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

release = SimpleNamespace(**runpy.run_path(str(Path(__file__).parents[1] / "scripts/release.py")))
HISTORY = "## v0.1.0 (2026-01-01)\n\n- Older notes.\n"
BODY = "### Fixed\n\n- Kept **reviewed** wording.\n  With continuation and `code`.\n"
TEXT = "# Changelog\n\n## [Unreleased]\n\n" + BODY + "\n" + HISTORY


def test_promotion_and_notes_preserve_reviewed_body_and_history() -> None:
    promoted = release.prepare(TEXT, "0.1.1", "2026-11-04")
    assert promoted == (
        "# Changelog\n\n## [Unreleased]\n\n## v0.1.1 (2026-11-04)\n\n" + BODY + "\n" + HISTORY
    )
    assert release.notes(promoted, "0.1.1") == BODY
    # Preparing a second release preserves the first release verbatim.
    next_text = promoted.replace("## [Unreleased]", "## [Unreleased]\n\n- Next fix.")
    second = release.prepare(next_text, "0.1.2", "2026-11-05")
    assert second.endswith(promoted.split("## v0.1.1", 1)[1])
    assert release.notes(second, "0.1.2") == "- Next fix.\n"
    assert release.notes(second, "0.1.1") == BODY


@pytest.mark.parametrize(
    "text",
    [
        "# Changelog\n",
        "## [Unreleased]\n\n### Fixed\n",
        TEXT + "\n## [Unreleased]\n",
        TEXT.replace(BODY, "- x\nCo-Authored-By: x\n"),
    ],
)
def test_invalid_unreleased_aborts_without_a_replacement(text: str) -> None:
    with pytest.raises(ValueError):
        release.prepare(text, "0.1.1", "2026-11-04")


def test_duplicate_version_and_invalid_version_are_rejected() -> None:
    with pytest.raises(ValueError, match="already appears"):
        release.prepare(TEXT, "0.1.0", "2026-11-04")
    with pytest.raises(ValueError, match="stable"):
        release.prepare(TEXT, "../escape", "2026-11-04")
    with pytest.raises(ValueError, match="exactly one release"):
        release.notes(TEXT, "0.1.1")


def test_existing_release_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(subprocess, "run", run)
    release.publish("0.1.0")
    assert run.call_args.args[0] == ["gh", "release", "view", "v0.1.0"]
    assert run.call_count == 1


def test_publish_rejects_ignored_gguf_builds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="--gguf-dir requires --build-binaries"):
        release.publish("0.1.0", gguf_dir=tmp_path)
    run.assert_not_called()


def test_retry_publishes_exact_tagged_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    promoted = release.prepare(TEXT, "0.1.1", "2026-11-04")
    show = Mock(return_value=promoted)
    monkeypatch.setattr(subprocess, "check_output", show)
    calls = []

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[2] == "view":
            return subprocess.CompletedProcess(args, 1)
        assert "--verify-tag" in args
        assert Path(args[args.index("--notes-file") + 1]).read_text() == BODY
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", run)
    release.publish("0.1.1")
    show.assert_called_once_with(["git", "show", "v0.1.1:CHANGELOG.md"], text=True)
    assert calls[1][:4] == ["gh", "release", "create", "v0.1.1"]


def test_missing_tag_and_failed_publication_are_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], 1)))
    monkeypatch.setattr(
        subprocess, "check_output", Mock(side_effect=subprocess.CalledProcessError(1, "git"))
    )
    with pytest.raises(subprocess.CalledProcessError):
        release.publish("0.1.1")


def test_publish_cli_uses_psr_version_even_from_older_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A workflow rerun checks out the push before the release commit.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.1.0"\n')
    publish = Mock()
    monkeypatch.setitem(release.main.__globals__, "publish", publish)
    monkeypatch.setattr("sys.argv", ["release.py", "publish", "--version", "0.1.1"])
    release.main()
    publish.assert_called_once_with("0.1.1", assets_dir=None, build_assets=False, gguf_dir=None)


@pytest.mark.parametrize("with_gguf", [False, True])
def test_build_binaries_writes_archives_manifest_and_checksums(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_gguf: bool
) -> None:
    import hashlib
    import json
    import tarfile

    repo = tmp_path / "repo"
    (repo / "go/chat").mkdir(parents=True)
    (repo / "go/cmd/drove-proxy").mkdir(parents=True)
    (repo / "go/internal/proxy").mkdir(parents=True)
    (repo / "go/go.mod").write_text("module example.com/go\n\ngo 1.25.0\n")
    (repo / "go/chat/go.mod").write_text("module example.com/chat\n\ngo 1.25.0\n")
    (repo / "go/chat/go.sum").write_text("")
    (repo / "go/chat/main.go").write_text("package main\n")
    (repo / "go/cmd/drove-proxy/main.go").write_text("package main\n")

    def fake_go_build(args: list[str], *, cwd: Path, env: dict[str, str], check: bool) -> None:
        assert args[:2] == ["go", "build"]
        assert env["CGO_ENABLED"] == "0"
        out = Path(args[args.index("-o") + 1])
        out.write_bytes(f"{out.name}:{env['GOOS']}/{env['GOARCH']}".encode())
        out.chmod(0o755)

    monkeypatch.setattr(subprocess, "run", fake_go_build)
    out_dir = tmp_path / "dist"
    targets = ["linux/amd64", "darwin/arm64"]
    gguf_dir = None
    expected_sources = {"drove-chat", "drove-proxy"}
    if with_gguf:
        source = repo / "src/drove/_gguf"
        source.mkdir(parents=True)
        (source / "package.blood").write_text("package")
        (source / "main.blood").write_text("reader")
        gguf_dir = tmp_path / "staged"
        digest = release.gguf_source_digest(source)
        (gguf_dir / digest).mkdir(parents=True)
        # Check stages no macOS reader, and packaging must not require one.
        (gguf_dir / digest / "gguf-blood-linux-amd64").write_bytes(b"native")
        (source / "main.blood").write_text("changed")
        with pytest.raises(ValueError, match="Missing matching Blood"):
            release.build_binaries(
                "0.62.0", out_dir, targets=targets, repo_root=repo, gguf_dir=gguf_dir
            )
        (source / "main.blood").write_text("reader")
        expected_sources.add("gguf-blood")

    release.build_binaries("0.62.0", out_dir, targets=targets, repo_root=repo, gguf_dir=gguf_dir)

    manifest = json.loads((out_dir / "drove-binaries-manifest.json").read_text())
    assert manifest["version"] == "0.62.0"
    assert set(manifest["sources"]) == expected_sources
    expected_assets = {
        f"{name}-v0.62.0-{target.replace('/', '-')}.tar.gz"
        for name in expected_sources
        for target in targets
        if name != "gguf-blood" or target.startswith("linux/")
    }
    assert set(manifest["assets"]) == expected_assets

    for name, expected_sha in manifest["assets"].items():
        archive = out_dir / name
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected_sha
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            assert len(members) == 1
            assert members[0].name == name.split("-v")[0]
            assert members[0].mode == 0o755

    checksums = (out_dir / "SHA256SUMS.txt").read_text().splitlines()
    assert len(checksums) == len(expected_assets) + 1


def test_publish_attaches_assets_and_leaves_existing_release_immutable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    archive = assets_dir / "drove-chat-v0.1.1-linux-amd64.tar.gz"
    manifest = assets_dir / "drove-binaries-manifest.json"
    archive.write_bytes(b"tar")
    manifest.write_text("{}")

    # New release: assets passed to gh release create.
    promoted = release.prepare(TEXT, "0.1.1", "2026-11-04")
    monkeypatch.setattr(subprocess, "check_output", Mock(return_value=promoted))
    calls: list[list[str]] = []

    def run_create(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[2] == "view":
            return subprocess.CompletedProcess(args, 1)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", run_create)
    release.publish("0.1.1", assets_dir=assets_dir)
    assert str(archive) in calls[1] and str(manifest) in calls[1]

    # Existing release (e.g. no-bump push to main): never rebuilds or mutates assets.
    calls.clear()
    build_mock = Mock(side_effect=AssertionError("must not build for existing release"))
    monkeypatch.setitem(release.publish.__globals__, "build_binaries", build_mock)

    def run_existing(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", run_existing)
    release.publish("0.1.1", build_assets=True)
    assert calls == [["gh", "release", "view", "v0.1.1"]]
    build_mock.assert_not_called()

    # New release with build_assets=True builds from tag v0.1.1 and attaches assets.
    calls.clear()

    def fake_build(
        version: str, out_dir: Path, *, ref: str | None = None, gguf_dir: Path | None = None
    ) -> Path:
        assert version == "0.1.1" and ref == "v0.1.1"
        assert gguf_dir == tmp_path / "blood"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "drove-binaries-manifest.json").write_text("{}")
        return out_dir

    monkeypatch.setitem(release.publish.__globals__, "build_binaries", fake_build)
    monkeypatch.setattr(subprocess, "run", run_create)
    release.publish("0.1.1", build_assets=True, gguf_dir=tmp_path / "blood")
    assert calls[1][:4] == ["gh", "release", "create", "v0.1.1"]
    assert any(arg.endswith("drove-binaries-manifest.json") for arg in calls[1])
