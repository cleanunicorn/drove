"""End-to-end tests for install.sh and its interactive setup wizard."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INSTALL_SH = ROOT / "install.sh"


def _setup_sandbox(
    tmp_path: Path,
    *,
    uname_s: str = "Linux",
    uname_m: str = "x86_64",
    with_llama_server: bool = False,
) -> tuple[Path, Path, dict[str, str]]:
    """Create a disposable repo + fake make/drove/uname binaries recording every call."""
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copyfile(INSTALL_SH, repo / "install.sh")
    (repo / "install.sh").chmod(0o755)
    (repo / "Makefile").write_text("install:\n\t@true\n")
    (repo / "pyproject.toml").write_text("[project]\nname = 'drove'\n")

    home = tmp_path / "home"
    (home / ".local" / "bin").mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    events = tmp_path / "events.log"

    fake_drove = home / ".local" / "bin" / "drove"
    fake_drove.write_text(
        f"""#!/usr/bin/env bash
set -eu
if [ "${{1:-}}" = "--version" ]; then
    echo "drove 0.24.0"
    exit 0
fi
if [ -n "${{FAKE_LOG_STYLE:-}}" ]; then echo "$DROVE_LOGO $*" >> '{events}'; fi
echo "drove $*" >> '{events}'
case "$*" in
    "${{FAKE_DROVE_FAIL:-<none>}}"*) echo "fake failure: $*" >&2; exit 1 ;;
    "config listen_host") echo "192.168.1.5"; exit 0 ;;
    "config listen_port") echo "9090"; exit 0 ;;
esac
if [ "${{1:-}}" = "init" ]; then
    mkdir -p "$HOME/.config/drove"
    echo "# config" > "${{DROVE_CONFIG:-$HOME/.config/drove/config.toml}}"
fi
"""
    )
    fake_drove.chmod(0o755)

    fake_make = bin_dir / "fake-make"
    fake_make.write_text(
        f"""#!/usr/bin/env bash
set -eu
echo "make $*" >> '{events}'
if [ -n "${{FAKE_MAKE_DRAIN_STDIN:-}}" ]; then cat > /dev/null; fi
if [ -n "${{FAKE_MAKE_LOG_UV:-}}" ]; then
    echo "make sees uv: $(command -v uv || echo none)" >> '{events}'
fi
"""
    )
    fake_make.chmod(0o755)

    fake_uname = bin_dir / "uname"
    fake_uname.write_text(
        f"""#!/usr/bin/env bash
case "${{1:-}}" in
    -s) echo "{uname_s}" ;;
    -m) echo "{uname_m}" ;;
    *)  echo "{uname_s}" ;;
esac
"""
    )
    fake_uname.chmod(0o755)

    if with_llama_server:
        llama = bin_dir / "llama-server"
        llama.write_text("#!/usr/bin/env bash\nexit 0\n")
        llama.chmod(0o755)

    # Build a clean PATH without any host llama-server/drove/uv leaking in.
    sys_dirs = ["/usr/bin", "/bin"]
    clean_path = os.pathsep.join([str(bin_dir), *sys_dirs])

    env = {
        "HOME": str(home),
        "PATH": clean_path,
        "MAKE_BIN": str(fake_make),
        "DROVE_HAS_SERVICE_MANAGER": "1",
        "NO_COLOR": "1",
    }
    return repo, events, env


def test_install_sh_full_wizard_flow(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=False)
    answers = tmp_path / "answers.txt"
    answers.write_text(
        "\n".join(
            [
                "Y",  # Step 1: install llama.cpp
                "Y",  # Step 2: drove init --auto-tune
                "~/my-models",  # Step 2: custom models_dir
                "Y",  # Step 3: drove doctor
                "2",  # Step 4: Qwen3-0.6B GGUF (qwen-tiny)
                "Y",  # Step 4: set default_model
                "Y",  # Step 5: start background service
                "1",  # Step 5: bind 127.0.0.1
                "Y",  # Step 6: completions install
                "Y",  # Step 6: coding agent integration
                "opencode",  # Step 6: agent name
                "",
            ]
        )
    )
    env["DROVE_TTY"] = str(answers)

    result = subprocess.run(
        [str(repo / "install.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)

    logged = events.read_text().splitlines()
    assert f"make -C {repo} install" in logged
    assert f"make -C {repo} install-llama LLAMA_FORCE=1" in logged
    assert "drove init --auto-tune" in logged
    assert f"drove config models_dir {tmp_path / 'home' / 'my-models'}" in logged
    assert "drove doctor" in logged
    assert "drove models download -y unsloth/Qwen3-0.6B-GGUF:Q4_K_M --name qwen-tiny" in logged
    assert "drove config default_model qwen-tiny" in logged
    assert "drove config listen_host 127.0.0.1" in logged
    assert any("service-install" in line for line in logged)
    assert "drove server status" in logged
    assert "drove completions install" in logged
    assert "drove integrate opencode" in logged
    assert "drove models list" in logged


def test_install_sh_no_wizard_runs_only_install(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path)
    env["DROVE_TTY"] = "none"

    result = subprocess.run(
        [str(repo / "install.sh"), "--no-wizard"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    logged = events.read_text().splitlines()
    assert logged == [f"make -C {repo} install"]


def test_install_sh_skips_wizard_when_no_tty(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path)
    env["DROVE_TTY"] = "none"

    result = subprocess.run(
        [str(repo / "install.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "No interactive terminal detected; skipping setup wizard." in result.stdout
    assert events.read_text().splitlines() == [f"make -C {repo} install"]


def test_install_sh_apple_silicon_mlx_option(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(
        tmp_path, uname_s="Darwin", uname_m="arm64", with_llama_server=False
    )
    answers = tmp_path / "answers.txt"
    answers.write_text(
        "\n".join(
            [
                "n",  # Step 1: skip llama.cpp (using MLX only)
                "Y",  # Step 2: init --auto-tune
                "",  # Step 2: default models_dir
                "n",  # Step 3: skip doctor
                "2",  # Step 4: Qwen3-8B Apple MLX (qwen-mlx)
                "Y",  # Step 4: set default_model
                "n",  # Step 5: skip background service
                "n",  # Step 6: skip completions
                "n",  # Step 6: skip integrate
                "",
            ]
        )
    )
    env["DROVE_TTY"] = str(answers)

    result = subprocess.run(
        [str(repo / "install.sh"), "--wizard-only"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    logged = events.read_text().splitlines()
    assert not any("install-llama" in line for line in logged)
    assert "drove models download -y mlx-community/Qwen3-8B-4bit --name qwen-mlx" in logged
    assert "drove config default_model qwen-mlx" in logged


def test_install_sh_skips_service_step_in_container_without_systemd(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=True)
    env["DROVE_HAS_SERVICE_MANAGER"] = "0"
    answers = tmp_path / "answers.txt"
    answers.write_text(
        "\n".join(
            [
                "Y",  # Step 2: init --auto-tune
                "",  # Step 2: default models_dir
                "n",  # Step 3: skip doctor
                "5",  # Step 4: skip model download
                "n",  # Step 6: skip completions (Step 5 auto-skipped!)
                "n",  # Step 6: skip integrate
                "",
            ]
        )
    )
    env["DROVE_TTY"] = str(answers)

    result = subprocess.run(
        [str(repo / "install.sh"), "--wizard-only"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "Skipping background service setup" in result.stdout
    logged = events.read_text().splitlines()
    assert not any("service-install" in line for line in logged)


def test_install_sh_piped_clones_repo_when_outside_checkout(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path)
    # Initialize `repo` as a local git origin so piped `bash` clones it.
    git_env = {
        **env,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "t@e.co",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "t@e.co",
    }
    subprocess.run(
        ["git", "init", "-b", "main"], cwd=repo, env=git_env, check=True, capture_output=True
    )
    subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=repo, env=git_env, check=True, capture_output=True
    )

    clone_target = tmp_path / "cloned-drove"
    env["DROVE_REPO_URL"] = str(repo)
    env["DROVE_TTY"] = "none"

    result = subprocess.run(
        ["bash", "-s", "--", "--no-wizard", "--repo-dir", str(clone_target)],
        input=INSTALL_SH.read_text(),
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert (clone_target / "Makefile").is_file()
    assert events.read_text().splitlines() == [f"make -C {clone_target} install"]


def _run_wizard(
    repo: Path,
    env: dict[str, str],
    answers: list[str],
    tmp_path: Path,
    *args: str,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run install.sh with *answers* fed to its prompts, one per line."""
    answers_file = tmp_path / "answers.txt"
    answers_file.write_text("\n".join([*answers, ""]))
    env["DROVE_TTY"] = str(answers_file)
    return subprocess.run(
        [str(repo / "install.sh"), *args],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def test_install_sh_failed_download_does_not_abort_the_wizard(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=True)
    env["FAKE_DROVE_FAIL"] = "models download"
    result = _run_wizard(
        repo,
        env,
        ["Y", "", "n", "2", "Y", "1", "Y", "n"],  # init, dir, doctor, qwen-tiny, service...
        tmp_path,
        "--wizard-only",
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "Download of unsloth/Qwen3-0.6B-GGUF:Q4_K_M did not finish" in result.stderr
    logged = events.read_text().splitlines()
    # A model that never arrived is not offered as the default...
    assert not any(line.startswith("drove config default_model") for line in logged)
    # ...and the later steps still run.
    assert any("service-install" in line for line in logged)
    assert "drove completions install" in logged
    assert "drove models list" in logged


def test_install_sh_custom_repo_lets_drove_ask_for_the_quantization(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=True)
    result = _run_wizard(
        repo,
        env,
        # init, dir, doctor, custom repo + alias, default model, no service/completions/agent
        ["Y", "", "n", "4", "unsloth/Qwen3-0.6B-GGUF", "tiny", "Y", "n", "n", "n"],
        tmp_path,
        "--wizard-only",
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    logged = events.read_text().splitlines()
    # Without -y drove confirms the size and opens its picker for a repo without :QUANT;
    # with -y it refuses such a repo outright, which used to kill the wizard.
    assert "drove models download unsloth/Qwen3-0.6B-GGUF --name tiny" in logged
    assert "drove config default_model tiny" in logged


def test_install_sh_failed_init_does_not_abort_the_wizard(tmp_path: Path) -> None:
    # e.g. drove migrated a legacy config into place, so `drove init` refuses to overwrite it.
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=True)
    env["FAKE_DROVE_FAIL"] = "init"
    result = _run_wizard(repo, env, ["Y", "", "n", "5", "n", "n", "n"], tmp_path, "--wizard-only")
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "'drove init' did not create a new config" in result.stderr
    assert "drove models list" in events.read_text().splitlines()


def test_install_sh_stores_relative_models_dir_as_absolute(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=True)
    work = tmp_path / "work"
    work.mkdir()
    result = _run_wizard(
        repo,
        env,
        ["Y", "models/here", "n", "5", "n", "n", "n"],
        tmp_path,
        "--wizard-only",
        cwd=work,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert (work / "models" / "here").is_dir()
    assert f"drove config models_dir {work / 'models' / 'here'}" in events.read_text().splitlines()


def test_install_sh_reprompts_on_an_invalid_model_selection(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=True)
    result = _run_wizard(
        repo, env, ["Y", "", "n", "9", "abc", "5", "n", "n", "n"], tmp_path, "--wizard-only"
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stderr.count("Please enter a number from 1 to 5.") == 2
    assert "Skipping model download." in result.stdout
    assert not any("models download" in line for line in events.read_text().splitlines())


def test_install_sh_keeps_an_existing_listen_host_by_default(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=True)
    config = tmp_path / "home" / ".config" / "drove" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text("# existing\n")
    result = _run_wizard(
        repo,
        env,
        # keep config, dir, doctor, skip model, service yes, bind default (keep), rest no
        ["n", "", "n", "5", "Y", "", "n", "n"],
        tmp_path,
        "--wizard-only",
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "3) keep the current setting (192.168.1.5)" in result.stdout
    logged = events.read_text().splitlines()
    assert not any(line.startswith("drove config listen_host ") for line in logged)
    assert any("service-install" in line for line in logged)
    # The summary reports the configured port, not a hardcoded 8080.
    assert "http://127.0.0.1:9090/v1" in result.stdout


def test_install_sh_rejects_no_wizard_with_wizard_only(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path)
    result = subprocess.run(
        [str(repo / "install.sh"), "--no-wizard", "--wizard-only"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 1
    assert "nothing to do" in result.stderr
    assert not events.exists()


def _git_repo(repo: Path, env: dict[str, str]) -> dict[str, str]:
    git_env = {
        **env,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "t@e.co",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "t@e.co",
    }
    for cmd in (["git", "init", "-b", "main"], ["git", "add", "."], ["git", "commit", "-m", "i"]):
        subprocess.run(cmd, cwd=repo, env=git_env, check=True, capture_output=True)
    return git_env


def _piped(
    env: dict[str, str], tmp_path: Path, script: str, *args: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-s", "--", *args],
        input=script,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def test_install_sh_piped_survives_a_child_reading_stdin(tmp_path: Path) -> None:
    # Under `curl | bash` stdin is the script itself: a child that reads stdin
    # must not swallow the rest of the installer.
    repo, events, env = _setup_sandbox(tmp_path)
    _git_repo(repo, env)
    env.update(DROVE_REPO_URL=str(repo), DROVE_TTY="none", FAKE_MAKE_DRAIN_STDIN="1")
    target = tmp_path / "clone"
    result = _piped(env, tmp_path, INSTALL_SH.read_text(), "--no-wizard", "--repo-dir", str(target))
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "Installation finished (--no-wizard)." in result.stdout


def test_install_sh_truncated_download_runs_nothing(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path)
    _git_repo(repo, env)
    env.update(DROVE_REPO_URL=str(repo), DROVE_TTY="none")
    target = tmp_path / "clone"
    text = INSTALL_SH.read_text()
    truncated = text[: text.index("main() {")]
    result = _piped(env, tmp_path, truncated, "--no-wizard", "--repo-dir", str(target))
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert not target.exists()
    assert not events.exists()


def test_install_sh_refuses_a_repo_dir_that_is_not_a_checkout(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path)
    env.update(DROVE_REPO_URL=str(repo), DROVE_TTY="none")
    target = tmp_path / "occupied"
    target.mkdir()
    (target / "notes.txt").write_text("keep me\n")
    result = _piped(env, tmp_path, INSTALL_SH.read_text(), "--no-wizard", "--repo-dir", str(target))
    assert result.returncode == 1
    assert "exists but is not a drove checkout" in result.stderr
    assert (target / "notes.txt").read_text() == "keep me\n"


@pytest.mark.parametrize("tagged", [False, True])
def test_install_sh_leaves_a_checkout_with_local_commits_alone(
    tmp_path: Path, tagged: bool
) -> None:
    repo, events, env = _setup_sandbox(tmp_path)
    git_env = _git_repo(repo, env)
    target = tmp_path / "clone"
    subprocess.run(["git", "clone", str(repo), str(target)], check=True, capture_output=True)
    # Diverge: a new commit upstream and a different local one.
    for where in (repo, target):
        (where / f"{where.name}.txt").write_text("x\n")
        subprocess.run(["git", "add", "."], cwd=where, env=git_env, check=True)
        subprocess.run(["git", "commit", "-qm", where.name], cwd=where, env=git_env, check=True)
    if tagged:
        subprocess.run(["git", "tag", "local"], cwd=target, env=git_env, check=True)
    before = _head(target)
    env.update(DROVE_REPO_URL=str(repo), DROVE_TTY="none")
    result = _piped(env, tmp_path, INSTALL_SH.read_text(), "--no-wizard", "--repo-dir", str(target))
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "could not be updated" in result.stderr
    assert _head(target) == before
    assert events.read_text().splitlines() == [f"make -C {target} install"]


GITHUB_URL = "https://github.com/me/drove.git"


def _released_repo(tmp_path: Path) -> tuple[Path, dict[str, str], dict[str, str]]:
    """A fake GitHub repository whose main is one commit ahead of release v1.0.0.

    Returns the upstream path, the installer environment, and the commits by ref.
    """
    repo, _events, env = _setup_sandbox(tmp_path)
    git_env = _git_repo(repo, env)
    commits = {}

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, env=git_env, text=True).strip()

    git("tag", "-a", "v1.0.0", "-m", "release")
    commits["v1.0.0"] = git("rev-parse", "HEAD")
    (repo / "Makefile").write_text((repo / "Makefile").read_text() + "# unreleased\n")
    git("commit", "-qam", "unreleased")
    commits["main"] = git("rev-parse", "HEAD")

    curl = tmp_path / "home/.local/bin/curl"
    curl.write_text(
        "#!/usr/bin/env bash\n"
        '[ -z "${FAKE_CURL_FAIL:-}" ] || exit 6\n'
        '[ "${@: -1}" = https://github.com/me/drove/releases/latest ] || exit 22\n'
        'printf "%s" "https://github.com/me/drove/releases${FAKE_RELEASE-/tag/v1.0.0}"\n'
    )
    curl.chmod(0o755)
    git_env.update(
        PATH=f"{curl.parent}:{env['PATH']}",
        DROVE_REPO_URL=GITHUB_URL,
        DROVE_TTY="none",
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0=f"url.{repo}.insteadOf",
        GIT_CONFIG_VALUE_0=GITHUB_URL,
    )
    return repo, git_env, commits


def _head(target: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=target, text=True).strip()


@pytest.mark.parametrize(
    ("extra_env", "args", "expected"),
    [
        ({}, [], "v1.0.0"),
        ({}, ["--ref", "main"], "main"),
        ({"FAKE_CURL_FAIL": "1"}, ["--ref", "main"], "main"),
        # A fork without releases redirects to its empty list.
        ({"FAKE_RELEASE": ""}, [], "main"),
    ],
)
@pytest.mark.parametrize("existing", [False, True])
def test_install_sh_installs_the_latest_release_unless_told_otherwise(
    tmp_path: Path, extra_env: dict[str, str], args: list[str], expected: str, existing: bool
) -> None:
    _repo, env, commits = _released_repo(tmp_path)
    target = tmp_path / "clone"
    if existing:
        # Earlier installers left the checkout on main, ahead of the release.
        subprocess.run(["git", "clone", "-q", GITHUB_URL, str(target)], env=env, check=True)
    env.update(extra_env)
    result = _piped(
        env, tmp_path, INSTALL_SH.read_text(), "--no-wizard", "--repo-dir", str(target), *args
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert _head(target) == commits[expected]
    # Still on main, so a plain `git pull` keeps working.
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=target, text=True)
    assert branch.strip() == "main"
    subprocess.run(["git", "pull", "-q", "--ff-only"], cwd=target, env=env, check=True)
    assert _head(target) == commits["main"]


def test_install_sh_fetches_an_explicit_tag_without_main(tmp_path: Path) -> None:
    repo, env, commits = _released_repo(tmp_path)
    target = tmp_path / "clone"
    env["DROVE_REPO_DIR"] = str(target)
    subprocess.run(["git", "clone", "-q", GITHUB_URL, str(target)], env=env, check=True)
    subprocess.run(["git", "branch", "-m", "trunk"], cwd=repo, env=env, check=True)

    result = _piped(env, tmp_path, INSTALL_SH.read_text(), "--no-wizard", "--ref", "v1.0.0")
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert _head(target) == commits["v1.0.0"]
    assert (tmp_path / "events.log").read_text().splitlines() == [f"make -C {target} install"]


@pytest.mark.parametrize(
    ("ref", "checkout"),
    [
        ("v1.0.0", "dirty"),
        ("v1.0.0", "local commit"),
        ("missing", "clean"),
        ("main:other", "clean"),
    ],
)
def test_install_sh_stops_before_make_if_it_cannot_install_the_named_ref(
    tmp_path: Path, ref: str, checkout: str
) -> None:
    _repo, env, _commits = _released_repo(tmp_path)
    target = tmp_path / "clone"
    env["DROVE_REPO_DIR"] = str(target)
    subprocess.run(["git", "clone", "-q", GITHUB_URL, str(target)], env=env, check=True)
    if checkout == "dirty":
        (target / "Makefile").write_text("# local changes\n")
    elif checkout == "local commit":
        subprocess.run(
            ["git", "commit", "-q", "--allow-empty", "-m", "local"], cwd=target, env=env, check=True
        )
    before = _head(target)
    makefile = (target / "Makefile").read_text()

    result = _piped(env, tmp_path, INSTALL_SH.read_text(), "--no-wizard", "--ref", ref)
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert ref in result.stderr
    assert not (tmp_path / "events.log").exists()
    assert _head(target) == before
    assert (target / "Makefile").read_text() == makefile


def test_install_sh_rejects_ref_when_running_the_script_in_a_checkout(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path)
    result = subprocess.run(
        [str(repo / "install.sh"), "--no-wizard", "--ref", "v1.0.0"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 1
    assert "--ref" in result.stderr
    assert not events.exists()


def test_install_sh_keeps_uncommitted_changes_in_an_existing_checkout(tmp_path: Path) -> None:
    _repo, env, commits = _released_repo(tmp_path)
    target = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", GITHUB_URL, str(target)], env=env, check=True)
    edited = (target / "Makefile").read_text() + "# mine\n"
    (target / "Makefile").write_text(edited)
    result = _piped(env, tmp_path, INSTALL_SH.read_text(), "--no-wizard", "--repo-dir", str(target))
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "could not be updated" in result.stderr
    assert (target / "Makefile").read_text() == edited
    assert _head(target) == commits["main"]


def test_install_sh_preserves_staged_edits_unrelated_to_the_release(tmp_path: Path) -> None:
    _repo, env, commits = _released_repo(tmp_path)
    target = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", GITHUB_URL, str(target)], env=env, check=True)
    # Only the Makefile differs between main and the release. The index has a
    # version of pyproject.toml that exists in neither HEAD nor the working tree.
    path = target / "pyproject.toml"
    staged = path.read_text() + "# staged\n"
    path.write_text(staged)
    subprocess.run(["git", "add", path.name], cwd=target, env=env, check=True)
    path.write_text("# draft\n")

    result = _piped(env, tmp_path, INSTALL_SH.read_text(), "--no-wizard", "--repo-dir", str(target))
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert path.read_text() == "# draft\n"
    assert (
        subprocess.check_output(["git", "show", f":{path.name}"], cwd=target, text=True) == staged
    )
    assert _head(target) == commits["main"]


@pytest.mark.parametrize("failure", [{"FAKE_CURL_FAIL": "1"}, {"FAKE_RELEASE": "/latest"}])
def test_install_sh_stops_when_the_release_lookup_fails(
    tmp_path: Path, failure: dict[str, str]
) -> None:
    _repo, env, _commits = _released_repo(tmp_path)
    env.update(failure)
    target = tmp_path / "clone"
    result = _piped(env, tmp_path, INSTALL_SH.read_text(), "--no-wizard", "--repo-dir", str(target))
    assert result.returncode == 1
    assert "--ref main" in result.stderr
    assert not target.exists()


def test_install_sh_reuses_uv_from_a_previous_run(tmp_path: Path) -> None:
    # The first run's uv lands in ~/.local/bin, which a new shell may not have on PATH:
    # make must still find it rather than download uv again.
    repo, events, env = _setup_sandbox(tmp_path)
    uv = tmp_path / "home" / ".local" / "bin" / "uv"
    uv.write_text("#!/usr/bin/env bash\nexit 1\n")
    uv.chmod(0o755)
    env.update(DROVE_TTY="none", FAKE_MAKE_LOG_UV="1")
    result = subprocess.run(
        [str(repo / "install.sh"), "--no-wizard"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert f"make sees uv: {uv}" in events.read_text().splitlines()
    # ...and the user is told how to put it on PATH themselves.
    assert f"{uv.parent} is not in your shell's default PATH yet" in result.stderr


def test_install_sh_does_not_offer_a_model_that_was_not_downloaded(tmp_path: Path) -> None:
    # Cancelling drove's quantization picker exits 0 without downloading anything.
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=True)
    env["FAKE_DROVE_FAIL"] = "models info"
    result = _run_wizard(
        repo,
        env,
        ["Y", "", "n", "4", "org/repo", "mine", "n", "n", "n"],
        tmp_path,
        "--wizard-only",
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "as your default_model" not in result.stderr
    assert not any(
        line.startswith("drove config default_model") for line in events.read_text().splitlines()
    )


def test_install_sh_defaults_to_loopback_when_listen_host_is_init_default(
    tmp_path: Path,
) -> None:
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=True)
    config = tmp_path / "home" / ".config" / "drove" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text("# existing\n")
    # The fake reports 192.168.1.5; make it report the `drove init` default instead.
    fake = tmp_path / "home" / ".local" / "bin" / "drove"
    fake.write_text(fake.read_text().replace('echo "192.168.1.5"', 'echo "0.0.0.0"'))
    result = _run_wizard(
        repo, env, ["n", "", "n", "5", "Y", "01", "n", "n"], tmp_path, "--wizard-only"
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "keep the current setting" not in result.stdout
    assert "drove config listen_host 127.0.0.1" in events.read_text().splitlines()


def test_wizard_shows_logo_once_on_terminal(tmp_path: Path) -> None:
    repo, events, env = _setup_sandbox(tmp_path, with_llama_server=True)
    answers = tmp_path / "answers"
    answers.write_text("Y\n\nY\n1\n1\nn\nn\nn\n")
    env.update(DROVE_TTY=str(answers), DROVE_LOGO="shade")
    env["FAKE_LOG_STYLE"] = "1"
    master, slave = os.openpty()
    try:
        subprocess.run(
            [str(repo / "install.sh"), "--wizard-only"],
            env=env,
            stdout=slave,
            stderr=subprocess.PIPE,
            timeout=15,
            check=True,
        )
    finally:
        os.close(slave)
        os.close(master)
    log = events.read_text().splitlines()
    assert log.count("shade logo --startup") == 1
    assert "off init --auto-tune" in log
    assert "off doctor" in log
