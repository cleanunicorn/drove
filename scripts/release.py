"""Preserve reviewed changelog bullets and publish native binaries on release.

PSR invokes prepare after updating pyproject.toml and before its release commit.
Publication reads the tagged changelog, builds Go from the tag and checks
the staged Blood readers against the same tag's sources.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import tomllib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

UNRELEASED = "## [Unreleased]"
VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")


def _load_go_release() -> ModuleType:
    """Load stdlib-only ``src/drove/go_release.py`` directly (works under ``--no-project``)."""
    path = Path(__file__).resolve().parents[1] / "src/drove/go_release.py"
    spec = importlib.util.spec_from_file_location("_drove_go_release", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_GO_RELEASE = _load_go_release()
RELEASE_TARGETS: tuple[tuple[str, str], ...] = _GO_RELEASE.RELEASE_TARGETS
GGUF_RELEASE_TARGETS: tuple[tuple[str, str], ...] = _GO_RELEASE.GGUF_RELEASE_TARGETS
MANIFEST_FILENAME: str = _GO_RELEASE.MANIFEST_FILENAME
CHECKSUMS_FILENAME: str = _GO_RELEASE.CHECKSUMS_FILENAME
chat_source_digest = _GO_RELEASE.chat_source_digest
proxy_source_digest = _GO_RELEASE.proxy_source_digest
gguf_source_digest = _GO_RELEASE.gguf_source_digest


def section(text: str, heading: str) -> tuple[str, str, str]:
    """Split a unique level-two section into prefix, body, and suffix."""
    matches = list(re.finditer(r"(?m)^" + re.escape(heading) + r"$", text))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {heading} heading")
    match = matches[0]
    following = re.search(r"(?m)^## ", text[match.end() :])
    end = match.end() + following.start() if following else len(text)
    return text[: match.start()], text[match.end() : end], text[end:]


def prepare(text: str, version: str, date: str) -> str:
    if not VERSION.fullmatch(version):
        raise ValueError("Expected a stable semantic version")
    if re.search(r"(?m)^## v" + re.escape(version) + r"(?: |$)", text):
        raise ValueError(f"Version {version} already appears in changelog")
    prefix, body, history = section(text, UNRELEASED)
    if not re.search(r"(?m)^- \S", body):
        raise ValueError("Unreleased must contain at least one reviewed bullet")
    if "Co-Authored-By:" in body:
        raise ValueError("Unreleased must not contain commit trailers")
    return f"{prefix}{UNRELEASED}\n\n## v{version} ({date}){body.rstrip()}\n\n{history}"


def notes(text: str, version: str) -> str:
    if not VERSION.fullmatch(version):
        raise ValueError("Expected a stable semantic version")
    headings = re.findall(r"(?m)^## v" + re.escape(version) + r" \(\d{4}-\d{2}-\d{2}\)$", text)
    if len(headings) != 1:
        raise ValueError(f"Expected exactly one release section for {version}")
    _, body, _ = section(text, headings[0])
    if "Co-Authored-By:" in body:
        raise ValueError("Release notes must not contain commit trailers")
    return body.strip() + "\n"


def _parse_targets(raw: Sequence[str] | None) -> tuple[tuple[str, str], ...]:
    if not raw:
        return RELEASE_TARGETS
    parsed: list[tuple[str, str]] = []
    for item in raw:
        if "/" not in item:
            raise ValueError(f"Expected GOOS/GOARCH target, got {item!r}")
        goos, goarch = item.split("/", 1)
        pair = (goos.strip(), goarch.strip())
        if pair not in RELEASE_TARGETS:
            raise ValueError(f"Unsupported release target {item!r}")
        if pair not in parsed:
            parsed.append(pair)
    return tuple(parsed)


def _write_deterministic_tar_gz(binary_path: Path, binary_name: str, archive_path: Path) -> str:
    """Package one executable into a reproducible .tar.gz and return its SHA-256."""
    data = binary_path.read_bytes()
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            info = tarfile.TarInfo(name=binary_name)
            info.size = len(data)
            info.mode = 0o755
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    payload = buf.getvalue()
    archive_path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _extract_sources(ref: str, dest: Path, *, include_gguf: bool) -> Path:
    """Always use the tag for source digests, including on a release retry."""
    paths = ["go"]
    if include_gguf:
        paths.append("src/drove/_gguf")
    archive = subprocess.check_output(["git", "archive", ref, "--", *paths])
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        tar.extractall(dest, filter="data")
    return dest


def build_binaries(
    version: str,
    out_dir: Path,
    *,
    ref: str | None = None,
    targets: Sequence[str] | None = None,
    repo_root: Path | None = None,
    gguf_dir: Path | None = None,
) -> Path:
    """Package Go builds and any staged Blood readers with one verified manifest."""
    if not VERSION.fullmatch(version):
        raise ValueError("Expected a stable semantic version")
    selected_targets = _parse_targets(targets)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="drove-release-build-") as tmp:
        tmp_path = Path(tmp)
        if ref is not None:
            root = _extract_sources(ref, tmp_path / "src", include_gguf=gguf_dir is not None)
        else:
            root = repo_root if repo_root is not None else Path.cwd()
        go_root = root / "go"
        chat_dir = go_root / "chat"
        if not (chat_dir / "go.mod").is_file() or not (go_root / "go.mod").is_file():
            raise ValueError(f"Missing Go modules under {go_root}")

        sources = {
            "drove-chat": chat_source_digest(chat_dir),
            "drove-proxy": proxy_source_digest(go_root),
        }
        assets: dict[str, str] = {}

        if gguf_dir is not None:
            digest = gguf_source_digest(root / "src/drove/_gguf")
            sources["gguf-blood"] = digest
            for goos, goarch in selected_targets:
                if (goos, goarch) not in GGUF_RELEASE_TARGETS:
                    continue
                reader = gguf_dir / digest / f"gguf-blood-{goos}-{goarch}"
                if reader.is_symlink() or not reader.is_file() or not reader.stat().st_size:
                    raise ValueError(f"Missing matching Blood GGUF build: {reader}")
                archive = _GO_RELEASE.archive_name("gguf-blood", version, goos, goarch)
                assets[archive] = _write_deterministic_tar_gz(
                    reader, "gguf-blood", out_dir / archive
                )

        builds = (
            ("drove-chat", chat_dir, ".", False),
            ("drove-proxy", go_root, "./cmd/drove-proxy", True),
        )
        for binary_name, module_dir, pkg, offline in builds:
            for goos, goarch in selected_targets:
                built_path = tmp_path / f"{binary_name}-{goos}-{goarch}"
                env = dict(
                    os.environ,
                    CGO_ENABLED="0",
                    GOWORK="off",
                    GOOS=goos,
                    GOARCH=goarch,
                )
                if offline:
                    env["GOPROXY"] = "off"
                subprocess.run(
                    [
                        "go",
                        "build",
                        "-mod=readonly",
                        "-buildvcs=false",
                        "-trimpath",
                        "-ldflags=-s -w",
                        "-o",
                        str(built_path),
                        pkg,
                    ],
                    cwd=module_dir,
                    env=env,
                    check=True,
                )
                archive = f"{binary_name}-v{version}-{goos}-{goarch}.tar.gz"
                sha = _write_deterministic_tar_gz(built_path, binary_name, out_dir / archive)
                assets[archive] = sha

        manifest = {
            "version": version,
            "sources": sources,
            "assets": dict(sorted(assets.items())),
        }
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        (out_dir / MANIFEST_FILENAME).write_bytes(manifest_bytes)
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

        checksum_entries = sorted([*assets.items(), (MANIFEST_FILENAME, manifest_sha)])
        checksum_text = "".join(f"{sha}  {name}\n" for name, sha in checksum_entries)
        (out_dir / CHECKSUMS_FILENAME).write_text(checksum_text, encoding="utf-8")

    return out_dir


def _release_asset_paths(assets_dir: Path | None) -> list[str]:
    if assets_dir is None:
        return []
    files = sorted(
        p
        for p in assets_dir.iterdir()
        if p.is_file()
        and (p.name.endswith(".tar.gz") or p.name in {MANIFEST_FILENAME, CHECKSUMS_FILENAME})
    )
    if not files:
        raise ValueError(f"No release assets found in {assets_dir}")
    return [str(p) for p in files]


def publish(
    version: str,
    *,
    assets_dir: Path | None = None,
    build_assets: bool = False,
    gguf_dir: Path | None = None,
) -> None:
    if not VERSION.fullmatch(version):
        raise ValueError("Expected a stable semantic version")
    if assets_dir is not None and build_assets:
        raise ValueError("Specify either assets_dir or build_assets, not both")
    if gguf_dir is not None and not build_assets:
        raise ValueError("--gguf-dir requires --build-binaries when publishing")
    tag = f"v{version}"
    # No-bump pushes and retries leave an already-published release untouched so
    # published notes, binaries, and checksums remain immutable.
    existing = subprocess.run(["gh", "release", "view", tag], capture_output=True)
    if existing.returncode == 0:
        return
    # A missing tag is an error; --verify-tag also prevents gh creating one.
    text = subprocess.check_output(["git", "show", f"{tag}:CHANGELOG.md"], text=True)
    body = notes(text, version)
    with tempfile.TemporaryDirectory(prefix="drove-release-notes-") as directory:
        tmp_dir = Path(directory)
        path = tmp_dir / "notes.md"
        path.write_text(body)
        if build_assets:
            built_dir = build_binaries(version, tmp_dir / "assets", ref=tag, gguf_dir=gguf_dir)
            asset_paths = _release_asset_paths(built_dir)
        else:
            asset_paths = _release_asset_paths(assets_dir)
        subprocess.run(
            [
                "gh",
                "release",
                "create",
                tag,
                "--verify-tag",
                "--title",
                tag,
                "--notes-file",
                str(path),
                *asset_paths,
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "notes", "publish", "build-binaries"])
    parser.add_argument("--version", help="PSR computed version, required for publication")
    parser.add_argument("--out-dir", type=Path, help="Output directory for build-binaries")
    parser.add_argument("--ref", help="Optional git ref (e.g. v0.62.0) to read sources from")
    parser.add_argument(
        "--gguf-dir",
        type=Path,
        help="Linux Blood readers keyed by source digest (publish requires --build-binaries)",
    )
    parser.add_argument(
        "--target",
        action="append",
        help=(
            "Optional GOOS/GOARCH target filter (repeatable; defaults to all 4 Linux/macOS targets)"
        ),
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        help="Directory of native archives and checksums to attach to the release",
    )
    parser.add_argument(
        "--build-binaries",
        action="store_true",
        help="Package Go binaries from the tag and any staged Blood readers before publication",
    )
    args = parser.parse_args()
    if args.command == "publish":
        if not args.version:
            parser.error("publish requires --version from PSR, including on retries")
        publish(
            args.version,
            assets_dir=args.assets_dir,
            build_assets=args.build_binaries,
            gguf_dir=args.gguf_dir,
        )
        return
    if args.command == "build-binaries":
        version = (
            args.version or tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
        )
        out_dir = args.out_dir or Path("build/release-binaries")
        build_binaries(version, out_dir, ref=args.ref, targets=args.target, gguf_dir=args.gguf_dir)
        return
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    path = Path("CHANGELOG.md")
    if args.command == "prepare":
        path.write_text(prepare(path.read_text(), version, datetime.now(UTC).date().isoformat()))
    elif args.command == "notes":
        print(notes(path.read_text(), version), end="")


if __name__ == "__main__":
    main()
