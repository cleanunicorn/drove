"""End-to-end tests for install.sh and its interactive setup wizard."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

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
echo "drove $*" >> '{events}'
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
