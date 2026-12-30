"""``drove upgrade`` — update the installed drove uv tool."""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import parse_qs, urlsplit
from urllib.request import url2pathname

import typer
from rich.text import Text

from drove import checkout
from drove.cli.logo import banner
from drove.cli.output import console, error, info, section, success, warning
from drove.launchd import LAUNCHD_LABEL, default_plist_path
from drove.proxy_binary import PROXY_BIN_ENV
from drove.update_check import is_newer_version, latest_release_tag

logger = logging.getLogger(__name__)

DEFAULT_REPO_URL = "https://github.com/cleanunicorn/drove.git"
# Mirror the Makefile's DROVE_PYTHON and DROVE_EXTRAS so `drove upgrade` without a
# receipt installs what `make install` would; tests/test_cli_upgrade.py checks they match.
DEFAULT_PYTHON = "3.14"
DEFAULT_EXTRAS: tuple[str, ...] = ("asr", "mlx")

# Long enough for a slow download, then a local build.
_PROXY_PREPARE_TIMEOUT_SECONDS = 600

_URL_PREFIXES = ("git+", "https://", "http://", "ssh://", "file://", "git@")
# uv lists the removed (``- drove==…``) and installed (``+ drove==…``) packages;
# only the ``+`` line names the revision that is now installed.
_INSTALLED_REV_RE = re.compile(
    r"^\s*\+\s*drove==\S+\s+\(from git\+[^)]*@([0-9a-f]{7,40})\)", re.MULTILINE
)


@dataclass(frozen=True)
class ToolReceipt:
    """Parsed metadata from ``uv-receipt.toml`` for an installed ``drove`` tool."""

    receipt_path: Path
    python: str | None = None
    extras: tuple[str, ...] = ()
    git_url: str | None = None
    directory: str | None = None
    editable: str | None = None
    with_requirements: tuple[str, ...] = ()
    with_editables: tuple[str, ...] = ()
    install_path: Path | None = None


def _find_uv() -> str | None:
    """Locate the ``uv`` executable on PATH or alongside ``drove``."""
    found = shutil.which("uv")
    if found:
        return found

    candidates: list[Path] = []
    if sys.argv and sys.argv[0]:
        try:
            candidates.append(Path(sys.argv[0]).resolve().parent / "uv")
        except OSError:
            pass
    candidates.append(Path.home() / ".local" / "bin" / "uv")

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _find_receipt_path(uv_bin: str) -> Path | None:
    """Find ``uv-receipt.toml`` for the active or installed ``drove`` tool."""
    in_prefix = Path(sys.prefix) / "uv-receipt.toml"
    if in_prefix.is_file():
        return in_prefix

    try:
        proc = subprocess.run(
            [uv_bin, "tool", "dir"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        proc = None

    if proc is not None and proc.returncode == 0:
        tool_dir = proc.stdout.strip()
        if tool_dir:
            candidate = Path(tool_dir) / "drove" / "uv-receipt.toml"
            if candidate.is_file():
                return candidate

    fallback = Path.home() / ".local" / "share" / "uv" / "tools" / "drove" / "uv-receipt.toml"
    if fallback.is_file():
        return fallback
    return None


def _git_receipt_to_pep508_url(raw_git: str) -> str:
    """Convert a ``uv-receipt.toml`` ``git`` URL (with optional ``?rev=``) to PEP 508."""
    parts = urlsplit(raw_git)
    base = parts._replace(query="", fragment="").geturl()
    params = parse_qs(parts.query)
    for key in ("rev", "tag", "branch"):
        values = params.get(key)
        if values and values[0]:
            return f"{base}@{values[0]}"
    return base


def _receipt_extras(item: dict[str, Any]) -> list[str]:
    raw_extras = item.get("extras")
    if not isinstance(raw_extras, list):
        return []
    return [e.strip() for e in raw_extras if isinstance(e, str) and e.strip()]


def _format_with_editable(item: dict[str, Any]) -> str | None:
    """Rebuild a ``--with-editable`` path (with extras) from an editable receipt entry."""
    path = item.get("editable")
    if not isinstance(path, str) or not path.strip():
        return None
    extras = _receipt_extras(item)
    return f"{path.strip()}[{','.join(extras)}]" if extras else path.strip()


def _format_with_requirement(item: dict[str, Any]) -> str | None:
    """Rebuild a ``--with`` requirement string from a non-drove receipt entry."""
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    extras = _receipt_extras(item)
    base = f"{name}[{','.join(extras)}]" if extras else name

    git_val = item.get("git")
    if isinstance(git_val, str) and git_val:
        return f"{base} @ git+{_git_receipt_to_pep508_url(git_val)}"

    url_val = item.get("url")
    if isinstance(url_val, str) and url_val:
        return f"{base} @ {url_val}"

    dir_val = item.get("directory")
    if isinstance(dir_val, str) and dir_val:
        return f"{base} @ {Path(dir_val).expanduser().resolve().as_uri()}"

    specifier = item.get("specifier")
    if isinstance(specifier, str) and specifier:
        return f"{base}{specifier}"

    return base


def _parse_receipt(receipt_path: Path) -> ToolReceipt | None:
    """Parse ``uv-receipt.toml``, returning ``None`` if unreadable or malformed."""
    try:
        data = tomllib.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        logger.debug("Could not parse uv receipt at %s: %s", receipt_path, exc)
        return None

    tool = data.get("tool")
    if not isinstance(tool, dict):
        return None

    raw_python = tool.get("python")
    python = raw_python.strip() if isinstance(raw_python, str) and raw_python.strip() else None

    extras: tuple[str, ...] = ()
    git_url: str | None = None
    directory: str | None = None
    editable: str | None = None
    with_reqs: list[str] = []
    with_editables: list[str] = []
    found_drove = False

    raw_reqs = tool.get("requirements")
    if isinstance(raw_reqs, list):
        for item in raw_reqs:
            if not isinstance(item, dict):
                continue
            if item.get("name") == "drove" and not found_drove:
                found_drove = True
                raw_extras = item.get("extras")
                if isinstance(raw_extras, list):
                    extras = tuple(
                        e.strip() for e in raw_extras if isinstance(e, str) and e.strip()
                    )
                if isinstance(item.get("git"), str) and item["git"].strip():
                    git_url = item["git"].strip()
                if isinstance(item.get("directory"), str) and item["directory"].strip():
                    directory = item["directory"].strip()
                if isinstance(item.get("editable"), str) and item["editable"].strip():
                    editable = item["editable"].strip()
            elif (editable_path := _format_with_editable(item)) is not None:
                with_editables.append(editable_path)
            else:
                formatted = _format_with_requirement(item)
                if formatted:
                    with_reqs.append(formatted)

    if not found_drove:
        return None

    install_path: Path | None = None
    raw_entrypoints = tool.get("entrypoints")
    if isinstance(raw_entrypoints, list):
        for entry in raw_entrypoints:
            if isinstance(entry, dict) and entry.get("name") == "drove":
                raw_path = entry.get("install-path")
                if isinstance(raw_path, str) and raw_path.strip():
                    install_path = Path(raw_path.strip())
                    break

    return ToolReceipt(
        receipt_path=receipt_path,
        python=python,
        extras=extras,
        git_url=git_url,
        directory=directory,
        editable=editable,
        with_requirements=tuple(with_reqs),
        with_editables=tuple(with_editables),
        install_path=install_path,
    )


def _parse_extras_option(raw: str) -> tuple[str, ...]:
    """Normalize a comma-separated ``--extras`` option value."""
    seen: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return tuple(seen)


def _normalize_git_url(raw_url: str) -> str:
    """Normalize ``git+...`` and SCP-style ``git@host:path`` URLs for PEP 508."""
    url = raw_url[4:] if raw_url.startswith("git+") else raw_url
    if url.startswith("git@"):
        host_and_path = url[4:]
        if ":" not in host_and_path:
            raise ValueError(f"Invalid SSH Git URL: {raw_url}")
        host, path = host_and_path.split(":", 1)
        if not host or not path:
            raise ValueError(f"Invalid SSH Git URL: {raw_url}")
        url = f"ssh://git@{host}/{path.lstrip('/')}"
    return url


def _file_url_exists(url: str) -> bool:
    """Return True if a ``file://`` URL still points to an existing local path."""
    parsed = urlsplit(url)
    local_path = Path(url2pathname(parsed.path))
    return local_path.exists()


def _recorded_repo(receipt: ToolReceipt | None) -> str:
    """The Git repository drove was installed from, or the official one."""
    if receipt is not None and receipt.git_url:
        candidate = urlsplit(receipt.git_url)._replace(query="", fragment="").geturl()
        if not candidate.startswith("file://") or _file_url_exists(candidate):
            return candidate
    return DEFAULT_REPO_URL


def _latest_release(url: str) -> str | None:
    """The latest published release tag, or None if *url* has no GitHub releases.

    Asks for the release, not the newest tag: a tag exists for a few minutes
    before the prebuilt binaries that people without Go depend on.
    """
    parsed = urlsplit(url)
    repo = parsed.path.strip("/").removesuffix(".git")
    if parsed.hostname != "github.com" or repo.count("/") != 1:
        return None
    return latest_release_tag(repo)


def _build_package_spec(
    repo: str | None,
    *,
    receipt: ToolReceipt | None,
    extras: tuple[str, ...],
    ref: str | None,
) -> tuple[str, str, bool]:
    """Build ``(package_spec, display_source, needs_git)`` for ``uv tool install``."""
    cleaned_ref: str | None = None
    if ref is not None:
        cleaned_ref = ref.strip()
        if not cleaned_ref:
            raise ValueError("--ref cannot be empty.")

    pkg_name = f"drove[{','.join(extras)}]" if extras else "drove"

    if repo is not None:
        raw_repo = repo.strip()
        if not raw_repo:
            raise ValueError("--repo cannot be empty.")
        if raw_repo.startswith(_URL_PREFIXES):
            url = _normalize_git_url(raw_repo)
            parsed = urlsplit(url)
            url = parsed._replace(query="", fragment="").geturl()
            if cleaned_ref and "@" in parsed.path:
                raise ValueError(
                    "Repository URL already includes a '@ref'; omit --ref or pass a base URL."
                )
            target_url = f"{url}@{cleaned_ref}" if cleaned_ref else url
            return f"{pkg_name} @ git+{target_url}", target_url, True

        local_dir = Path(raw_repo).expanduser()
        if not local_dir.is_dir():
            raise ValueError(f"Repository directory not found: {local_dir}")
        resolved = local_dir.resolve()
        if cleaned_ref:
            target_url = f"{resolved.as_uri()}@{cleaned_ref}"
            return f"{pkg_name} @ git+{target_url}", f"{resolved}@{cleaned_ref}", True
        spec = f"{resolved}[{','.join(extras)}]" if extras else str(resolved)
        return spec, str(resolved), False

    base_url = _recorded_repo(receipt)
    target_url = f"{base_url}@{cleaned_ref}" if cleaned_ref else base_url
    return f"{pkg_name} @ git+{target_url}", target_url, True


def _current_version() -> str | None:
    try:
        return _package_version("drove")
    except PackageNotFoundError:
        return None


def _remote_commit(source: str, tag: str | None) -> str | None:
    """Best-effort lookup of *tag*, or of the default branch without one.

    Let uv handle any connection or authentication failures.
    """
    # An annotated tag lists its commit under the peeled name.
    refs = [f"refs/tags/{tag}^{{}}", f"refs/tags/{tag}"] if tag else ["HEAD"]
    try:
        result = subprocess.run(
            ["git", "ls-remote", "--", source, *refs],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except OSError, subprocess.TimeoutExpired, UnicodeError:
        return None
    if result.returncode:
        return None

    found = {}
    for line in result.stdout.splitlines():
        sha, _, name = line.partition("\t")
        if checkout.COMMIT_RE.fullmatch(sha):
            found[name] = sha
    return next((found[name] for name in refs if name in found), None)


def _is_up_to_date(receipt: ToolReceipt, metadata: Path, source: str, tag: str | None) -> bool:
    """Check whether the installed tool matches *tag*, or the default branch without one."""
    try:
        if receipt.git_url:
            origin = json.loads((metadata / "direct_url.json").read_text(encoding="utf-8"))
            vcs = origin.get("vcs_info") if isinstance(origin, dict) else None
            if not isinstance(vcs, dict) or vcs.get("vcs") != "git":
                return False
            commit = vcs.get("commit_id")
        elif receipt.directory:
            commit = (metadata / checkout.REVISION_FILE).read_text(encoding="ascii").strip()
        else:
            return False
    except OSError, ValueError:
        return False

    return (
        isinstance(commit, str)
        and checkout.COMMIT_RE.fullmatch(commit) is not None
        and commit == _remote_commit(source, tag)
    )


def _probe_installed_version(
    receipt_path: Path | None, previous_receipt: ToolReceipt | None
) -> str | None:
    """Run ``drove --version`` on the newly installed tool binary."""
    candidates: list[Path] = []
    if receipt_path:
        candidates.append(receipt_path.parent / "bin" / "drove")
        new_receipt = _parse_receipt(receipt_path)
        if new_receipt and new_receipt.install_path:
            candidates.append(new_receipt.install_path)
    else:
        if previous_receipt and previous_receipt.install_path:
            candidates.append(previous_receipt.install_path)
        if which_drove := shutil.which("drove"):
            candidates.append(Path(which_drove))

    # A working copy on PATH must not mask a broken service executable.
    binary = next((path for path in candidates if path.is_file()), None)
    if binary is None:
        return None
    try:
        proc = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired, UnicodeError:
        return None
    if proc.returncode or not proc.stdout.strip():
        return None
    first = proc.stdout.strip().splitlines()[0]
    return first.removeprefix("drove ").strip() or None


def _changelog_between(text: str, previous: str, current: str) -> str:
    """Keep the released sections in (previous, current], in changelog order."""
    entries = []
    for entry in re.split(r"(?m)^## ", text)[1:]:
        heading, _, body = entry.partition("\n")
        match = re.fullmatch(r"v(\d+\.\d+\.\d+)(?: \(\d{4}-\d{2}-\d{2}\))?", heading.strip())
        if not match or not body.strip():
            continue
        version = match[1]
        if is_newer_version(previous, version) and not is_newer_version(current, version):
            entries.append(f"## {entry.rstrip()}")
    return "\n\n".join(entries)


def _show_changelog(receipt_path: Path, previous: str, current: str) -> None:
    """Read the new uv tool's bundled notes, even when running from a checkout."""
    try:
        if not is_newer_version(previous, current):
            return
        metadata = checkout.tool_metadata(receipt_path.parent)
        if metadata is None:
            return
        path = metadata.parent / "drove" / "CHANGELOG.md"
        notes = _changelog_between(path.read_text(encoding="utf-8"), previous, current)
        if not notes:
            return

        from rich.markdown import Markdown

        # A custom repository can include terminal controls in its changelog.
        rendered = Markdown(re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", notes))
        # Terminals cannot resolve repository-relative links. Keep their labels.
        for block in rendered.parsed:
            for token in block.children or ():
                href = token.attrs.get("href")
                if isinstance(href, str) and not href.startswith(("https://", "http://")):
                    del token.attrs["href"]
        out = console()
        section(out, "Changelog")
        out.print(rendered)
        out.print()
    except Exception as exc:
        # Missing or malformed notes must never prevent the service restart.
        logger.debug("Could not display the upgrade changelog: %s", exc)


def _extract_installed_revision(stderr: str) -> str | None:
    """Extract the 7-char short commit hash from uv's install output when present."""
    match = _INSTALLED_REV_RE.search(stderr)
    if match:
        return match.group(1)[:7]
    return None


def _run_streaming(cmd: list[str]) -> tuple[int, str]:
    """Run ``cmd``, echoing each output line to stderr as it arrives; return code and output."""
    out = console(stderr=True)
    captured: list[str] = []
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        for line in proc.stdout or ():
            captured.append(line)
            if line.strip():
                out.print(Text("  " + line.rstrip(), style="dim"), soft_wrap=True)
    return proc.returncode, "".join(captured)


def _summarize_uv_failure(output: str) -> str:
    """Pick a concise, single-screen failure explanation from uv output."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return "no error output captured."
    error_lines = [line for line in lines if line.lower().startswith(("error:", "caused by:"))]
    chosen = error_lines[:3] if error_lines else lines[-3:]
    return " ".join(chosen)


def _predates_proxy(python: Path) -> bool:
    """Only skip the check if the installed wheel shipped without a proxy helper."""
    metadata = checkout.tool_metadata(python.parent.parent)
    helper = "drove/proxy_binary.py"
    if metadata is None or (metadata.parent / helper).is_file():
        return False
    # A missing file alone could mean a damaged install. Check the original
    # manifest directly because importlib.metadata.files filters out missing files.
    try:
        with (metadata / "RECORD").open(encoding="utf-8", newline="") as record:
            files = {row[0] for row in csv.reader(record) if row}
    except OSError, UnicodeError, csv.Error:
        return False
    return "drove/__init__.py" in files and helper not in files


def _proxy_ready(python: Path) -> bool:
    """Have the updated install fetch or build the proxy its server cannot start without."""
    if _predates_proxy(python):
        return True
    # Import PROXY_BIN_ENV at module load. uv has replaced our package by now.
    # The service does not inherit an override set in this shell.
    env = {name: value for name, value in os.environ.items() if name != PROXY_BIN_ENV}
    try:
        # Progress and the reason for a failure go straight to the terminal.
        proc = subprocess.run(
            [str(python), "-I", "-m", "drove.proxy_binary"],
            env=env,
            stdin=subprocess.DEVNULL,
            timeout=_PROXY_PREPARE_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Could not prepare the server proxy: %s", exc)
        return False
    return proc.returncode == 0


def _restart_running_service(python: Path | None) -> None:
    """Restart a running user service installed by ``make service-install``.

    *python* is the updated install's interpreter, if known.
    """
    if sys.platform == "linux" and (Path.home() / ".config/systemd/user/drove.service").is_file():
        probe = ["systemctl", "--user", "is-active", "--quiet", "drove.service"]
        stopped_codes = {3, 4}  # inactive or unknown unit
        # Respect a stop that happens between the status check and the restart.
        restart = ["systemctl", "--user", "try-restart", "drove.service"]
        manual = "systemctl --user restart drove.service"
    elif sys.platform == "darwin" and default_plist_path().is_file():
        target = f"gui/{os.getuid()}/{LAUNCHD_LABEL}"
        probe = ["launchctl", "print", target]
        stopped_codes = {113}  # agent unloaded by make service-stop
        restart = ["launchctl", "kickstart", "-k", target]
        manual = shlex.join(restart)
    else:
        info("Restart any running drove server to use the updated binary.")
        return

    action = "check"
    try:
        status = subprocess.run(probe, capture_output=True, text=True, timeout=10, check=False)
        if status.returncode in stopped_codes:
            return
        status.check_returncode()
        if sys.platform == "darwin":
            # A loaded agent can be idle. Check its state before kickstarting it.
            state = re.search(r"^\s*state = (.*)$", status.stdout, re.MULTILINE)
            if not state or state[1].strip() != "running":
                return

        if python is None or not _proxy_ready(python):
            warning(
                "Could not verify the updated server's proxy. The drove background service "
                "was not restarted. It still runs the previous version.",
                next_step=f"Check the server proxy with drove doctor, then run {manual}",
            )
            return

        action = "restart"
        subprocess.run(restart, capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        detail = (
            exc.stderr.strip()
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr
            else str(exc)
        )
        warning(
            f"Could not {action} the drove background service: {detail}",
            next_step=f"If the service was running, run {manual}",
        )
        return
    success("Requested a restart of the drove background service.")


def upgrade(
    ref: Annotated[
        str | None,
        typer.Option(
            "--ref",
            help="Git branch, tag, or commit to install (default: latest release).",
        ),
    ] = None,
    repo: Annotated[
        str | None,
        typer.Option(
            "--repo",
            help="Git repository URL or local checkout directory to install from.",
        ),
    ] = None,
    extras: Annotated[
        str | None,
        typer.Option(
            "--extras",
            help=(
                "Comma-separated package extras to install "
                "(default: preserve installed extras, or 'asr,mlx'; pass '' for none)."
            ),
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="Reinstall even if current, or replace an editable development install.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            "-n",
            help="Print the uv upgrade command without running it.",
        ),
    ] = False,
) -> None:
    """Upgrade the installed drove tool to the latest release on GitHub.

    If drove is up to date, the command exits without reinstalling.
    After installation, drove shows the changelog for new releases and
    checks the server proxy before restarting a running background service.
    Upgrades keep the extras, Python version, and extra --with packages
    recorded in uv's tool receipt. Use --repo to install from a checkout.

    Examples:

        drove upgrade

        drove upgrade --ref v0.28.0

        drove upgrade --ref main

        drove upgrade --dry-run
    """
    uv_bin = _find_uv()
    if uv_bin is None:
        error(
            "uv was not found on PATH.",
            next_step="Install uv from https://docs.astral.sh/uv/ and re-run drove upgrade.",
        )
        raise typer.Exit(1)

    receipt_path = _find_receipt_path(uv_bin)
    receipt = _parse_receipt(receipt_path) if receipt_path else None

    if receipt is not None and receipt.editable is not None and repo is None and not force:
        error(
            f"drove is installed in editable mode from {receipt.editable}.",
            next_step=(
                "Update that checkout with git pull, or run drove upgrade --force "
                "to replace it with a standalone install."
            ),
        )
        raise typer.Exit(1)

    if extras is not None:
        selected_extras = _parse_extras_option(extras)
    elif receipt is not None:
        selected_extras = receipt.extras
    else:
        selected_extras = DEFAULT_EXTRAS

    python_version = (receipt.python if receipt and receipt.python else None) or DEFAULT_PYTHON

    release = None
    if repo is None and ref is None:
        # httpx logs every request at INFO, which drove shows.
        httpx_logger = logging.getLogger("httpx")
        previous_level = httpx_logger.level
        if not logger.isEnabledFor(logging.DEBUG):
            httpx_logger.setLevel(logging.WARNING)
        try:
            release = _latest_release(_recorded_repo(receipt))
        except OSError as exc:
            error(
                str(exc),
                next_step="Retry later, or choose a version with --ref (for example: --ref main).",
            )
            raise typer.Exit(1) from exc
        finally:
            httpx_logger.setLevel(previous_level)

    try:
        package_spec, display_source, needs_git = _build_package_spec(
            repo,
            receipt=receipt,
            extras=selected_extras,
            ref=release or ref,
        )
    except ValueError as exc:
        error(
            str(exc),
            next_step="Check --repo and --ref (for example: drove upgrade --ref v0.28.0).",
        )
        raise typer.Exit(2) from None

    if needs_git and not dry_run and shutil.which("git") is None:
        error(
            "git was not found on PATH.",
            next_step="Install git and re-run drove upgrade.",
        )
        raise typer.Exit(1)

    previous_version = None
    if (
        receipt
        and not dry_run
        and (metadata := checkout.tool_metadata(receipt.receipt_path.parent))
    ):
        previous_version = metadata.name.removeprefix("drove-").removesuffix(".dist-info")
        if not (force or repo or ref) and extras is None:
            if release and is_newer_version(release, previous_version):
                success(f"drove {previous_version} is newer than the latest release ({release}).")
                return
            if _is_up_to_date(receipt, metadata, _recorded_repo(receipt), release):
                success(f"drove is already up to date ({previous_version}).")
                return

    if repo is None and receipt is not None and receipt.directory is not None:
        warning(
            f"drove was installed from the local checkout {receipt.directory}; "
            "installing from GitHub instead (pass --repo to keep using a checkout)."
        )
    elif receipt is None:
        warning(
            "No uv tool install of drove was found; installing drove as a new uv tool.",
            next_step="Remove any pip or pipx copy of drove so the uv tool is the one on PATH.",
        )

    cmd: list[str] = [
        uv_bin,
        "tool",
        "install",
        "--force",
        "--upgrade",
        "--reinstall-package",
        "drove",
        "--python",
        python_version,
    ]
    if receipt is not None:
        for extra_req in receipt.with_requirements:
            cmd.extend(["--with", extra_req])
        for editable_path in receipt.with_editables:
            cmd.extend(["--with-editable", editable_path])
    cmd.append(package_spec)

    if dry_run:
        typer.echo(shlex.join(cmd))
        return

    local_dir = None if needs_git else Path(display_source)
    revision = checkout.clean_revision(local_dir) if local_dir else None
    banner()
    previous_version = previous_version or _current_version()
    info(f"Upgrading drove from {display_source} ...")
    logger.debug("Running upgrade command: %s", shlex.join(cmd))

    try:
        returncode, output = _run_streaming(cmd)
    except OSError as exc:
        error(
            f"Could not run uv: {exc}",
            next_step="Verify your uv installation and permissions, then retry.",
        )
        raise typer.Exit(1) from exc

    if returncode != 0:
        summary = _summarize_uv_failure(output)
        error(
            f"Upgrade failed (uv exited with {returncode}): {summary}",
            next_step="Check your network connection and the repository or ref, then retry.",
        )
        raise typer.Exit(1)

    installed = _find_receipt_path(uv_bin)
    if local_dir and revision and installed:
        checkout.record_checkout(installed.parent, local_dir, revision)
    new_version = _probe_installed_version(installed, receipt)
    short_rev = _extract_installed_revision(output)
    rev_suffix = f" ({short_rev})" if short_rev else ""

    if not new_version:
        success(f"Updated drove from {display_source}{rev_suffix}.")
        warning(
            "Could not verify the updated drove executable. Skipped automatic restart.",
            next_step='Run "$(uv tool dir)/drove/bin/drove" --version before restarting.',
        )
        return

    try:
        if previous_version and previous_version != new_version:
            if installed:
                _show_changelog(installed, previous_version, new_version)
            success(f"Upgraded drove from {previous_version} to {new_version}{rev_suffix}.")
        else:
            success(f"Updated drove to {new_version}{rev_suffix}.")
    finally:
        # Rich exits if a downstream reader closes the pipe during the report.
        _restart_running_service(installed.parent / "bin" / "python" if installed else None)
