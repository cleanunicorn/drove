"""Regression checks for developer commands and isolated service installation."""

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = ROOT / "Makefile"


def test_service_restart_runs_despite_same_named_file(tmp_path: Path) -> None:
    (tmp_path / "service-restart").touch()
    result = subprocess.run(
        ["make", "-n", "-f", str(MAKEFILE), "service-restart"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "systemctl --user restart drove.service" in result.stdout


def test_install_go_runs_despite_same_named_file(tmp_path: Path) -> None:
    (tmp_path / "install-go").touch()
    result = subprocess.run(
        ["make", "-n", "-f", str(MAKEFILE), "install-go"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "scripts/install_go.py" in result.stdout


def test_install_go_uses_system_python_before_drove_is_installed(tmp_path: Path) -> None:
    # Only python3 is on PATH. Run the real installer with --help to stay offline.
    make = shutil.which("make")
    assert make
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\nexec "$TEST_PYTHON" -I "$@" --help\n')
    python.chmod(0o755)
    result = subprocess.run(
        [make, "install-go"],
        cwd=ROOT,
        env={"HOME": str(tmp_path), "PATH": str(tmp_path), "TEST_PYTHON": sys.executable},
        text=True,
        capture_output=True,
        check=True,
    )
    assert "install_go.py" in result.stdout
    assert "tarfile.data_filter" in result.stdout


def test_install_llama_runs_despite_same_named_file(tmp_path: Path) -> None:
    (tmp_path / "install-llama").touch()
    result = subprocess.run(
        ["make", "-n", "-f", str(MAKEFILE), "install-llama"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "scripts/install_llama.py" in result.stdout


def test_install_llama_uses_system_python_before_drove_is_installed(tmp_path: Path) -> None:
    # Provide only python3 on PATH. Request help to exercise the real script offline.
    make = shutil.which("make")
    assert make
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\nexec "$TEST_PYTHON" -I "$@" --help\n')
    python.chmod(0o755)
    result = subprocess.run(
        [make, "install-llama"],
        cwd=ROOT,
        env={"HOME": str(tmp_path), "PATH": str(tmp_path), "TEST_PYTHON": sys.executable},
        text=True,
        capture_output=True,
        check=True,
    )
    assert "install_llama.py" in result.stdout
    assert "--backend" in result.stdout


def test_setup_runs_despite_same_named_file(tmp_path: Path) -> None:
    (tmp_path / "setup").touch()
    result = subprocess.run(
        ["make", "-n", "-f", str(MAKEFILE), "setup"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "./install.sh" in result.stdout


def test_commit_types_agree() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    expected = set(project["tool"]["semantic_release"]["commit_parser_options"]["allowed_tags"])
    workflow = (ROOT / ".github/workflows/pr-title.yml").read_text()
    types = workflow.split("types: |", 1)[1].split("requireScope:", 1)[0]
    assert set(types.split()) == expected
    deploy = (ROOT / "docs/deploy.md").read_text()
    deploy_types = deploy.split("Allowed types", 1)[1].split("```", 2)[1]
    assert set(re.findall(r"[a-z]+", deploy_types)) == expected


@pytest.mark.skipif(sys.platform != "linux", reason="pkill session isolation uses Linux -s")
def test_service_install_stops_alias_before_start(tmp_path: Path) -> None:
    """Run the actual recipe; keep all process matching in a disposable session."""
    pkill = shutil.which("pkill")
    bash = shutil.which("bash")
    assert pkill and bash
    makefile = tmp_path / "Makefile"
    shutil.copyfile(MAKEFILE, makefile)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    events = tmp_path / "events"
    # Files, rather than inline shell text, keep the harness command lines from
    # containing server names that the real pkill could match.
    for name, body in {
        "systemctl": f"#!/bin/sh\necho systemctl \"$@\" >> '{events}'\n",
        "pkill": (
            f'#!/bin/sh\necho pkill >> \'{events}\'\nexec "{pkill}" -s "$TEST_SESSION" "$@"\n'
        ),
    }.items():
        path = bin_dir / name
        path.write_text(body)
        path.chmod(0o755)
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text("import sys\nprint('ready', flush=True)\nsys.stdin.read()\n")
    runner = tmp_path / "runner.py"
    runner.write_text("""import json, os, subprocess, sys
from pathlib import Path
base, makefile, bash, sleeper = sys.argv[1:]
base = Path(base)
os.environ['TEST_SESSION'] = str(os.getsid(0))
children = []
try:
    for name in ['drove serve', 'drove server', 'drove chat']:
        child = subprocess.Popen(
            [bash, '-c', 'exec -a "$1" "$2" "$3"', 'stub', name, sys.executable, sleeper],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        children.append(child)
        assert child.stdout.readline() == 'ready\\n'
    run = subprocess.run(
        ['make', '-f', makefile, '-o', 'install', 'service-install',
         'SERVICE_DIR='+str(base/'service'),
         'SERVICE_FILE='+str(base/'service/drove.service')],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
    assert run.returncode == 0, (run.stdout, run.stderr)
    for child in children[:2]:
        assert child.wait(timeout=5) == -15
    assert children[2].poll() is None
    events = (base/'events').read_text().splitlines()
    assert events.index('pkill') < events.index('systemctl --user start drove.service')
    print(json.dumps({'killed': 2, 'chat_alive': True}))
finally:
    for child in children:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)
""")
    env = dict(os.environ, HOME=str(tmp_path), PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
    result = subprocess.run(
        [sys.executable, str(runner), str(tmp_path), str(makefile), bash, str(sleeper)],
        env=env,
        start_new_session=True,
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"killed": 2, "chat_alive": True}
    # Losing a model to the OOM killer must not stop the whole service.
    unit = (tmp_path / "service" / "drove.service").read_text()
    assert "\nOOMPolicy=continue\n" in unit.split("[Service]")[1].split("[Install]")[0]


def _launchd_harness(
    tmp_path: Path, *, bootstrap_failures: int
) -> subprocess.CompletedProcess[str]:
    """Run the macOS service-install branch against stub uname/launchctl/pkill.

    The stub job stays visible to `launchctl print` for two polls after bootout,
    and bootstrap fails with error 5 the given number of times before succeeding.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    events = tmp_path / "events"
    state = tmp_path / "state"
    state.mkdir()
    stubs = {
        "uname": "#!/bin/sh\necho Darwin\n",
        "pkill": f"#!/bin/sh\necho pkill >> '{events}'\n",
        "tool-python": f"#!/bin/sh\necho plist >> '{events}'\n",
        "sleep": "#!/bin/sh\n",  # the recipe's retry delays need no real waiting
        "launchctl": f"""#!/bin/sh
echo "launchctl $1" >> '{events}'
count() {{ n=$(cat '{state}/'$1 2>/dev/null || echo 0); n=$((n + 1)); echo $n > '{state}/'$1; }}
case "$1" in
  print) count print; [ "$n" -le 2 ] ;;
  bootstrap) count bootstrap; if [ "$n" -le {bootstrap_failures} ]; then
      echo "Bootstrap failed: 5: Input/output error" >&2; exit 5; fi ;;
esac
""",
    }
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text(body)
        path.chmod(0o755)
    env = dict(os.environ, HOME=str(tmp_path), PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
    return subprocess.run(
        [
            "make",
            "-f",
            str(MAKEFILE),
            "-o",
            "install",
            "service-install",
            f"DROVE_TOOL_PYTHON={bin_dir / 'tool-python'}",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_launchd_service_install_waits_for_unload_and_retries_bootstrap(
    tmp_path: Path,
) -> None:
    result = _launchd_harness(tmp_path, bootstrap_failures=1)
    assert result.returncode == 0, (result.stdout, result.stderr)
    events = (tmp_path / "events").read_text().splitlines()
    assert events == [
        "plist",
        "launchctl bootout",
        "launchctl print",
        "launchctl print",
        "launchctl print",
        "pkill",
        "launchctl bootstrap",
        "launchctl bootstrap",
        "launchctl kickstart",
    ]


def test_launchd_service_install_gives_up_after_repeated_bootstrap_failures(
    tmp_path: Path,
) -> None:
    result = _launchd_harness(tmp_path, bootstrap_failures=99)
    assert result.returncode != 0
    events = (tmp_path / "events").read_text().splitlines()
    assert events.count("launchctl bootstrap") == 5
    assert "launchctl kickstart" not in events


def _install_go_prompt_harness(
    tmp_path: Path,
    *,
    answer: str,
    has_go: bool = False,
    has_prebuilt: bool = False,
    extra_env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run `make install` with stub uv/python tools to verify Go prompt & install steps."""
    home = tmp_path / "home"
    tool_dir = tmp_path / "uv-tools"
    bin_dir = tmp_path / "bin"
    scripts_dir = tmp_path / "scripts"
    for directory in (home, tool_dir / "drove" / "bin", bin_dir, scripts_dir):
        directory.mkdir(parents=True)
    events = tmp_path / "events"
    shutil.copyfile(MAKEFILE, tmp_path / "Makefile")

    (bin_dir / "uv").write_text(
        f"""#!/bin/sh
echo "uv $*" >> '{events}'
case "$1 $2" in
  "tool dir")
    if [ "${{3:-}}" = "--bin" ]; then echo "{bin_dir}"; else echo "{tool_dir}"; fi ;;
esac
"""
    )
    (bin_dir / "uv").chmod(0o755)

    (bin_dir / "drove").write_text("#!/bin/sh\necho drove 0.49.0\n")
    (bin_dir / "drove").chmod(0o755)
    (bin_dir / "llama-server").write_text("#!/bin/sh\nexit 0\n")
    (bin_dir / "llama-server").chmod(0o755)

    go_ready = "1" if has_go else "0"
    prebuilt_ready = "1" if has_prebuilt else "0"
    (tool_dir / "drove" / "bin" / "python").write_text(
        f"""#!/bin/sh
echo "python $*" >> '{events}'
for arg in "$@"; do
  if [ "$arg" = "--prebuilt-only" ]; then
    [ "{prebuilt_ready}" = "1" ] && exit 0 || exit 1
  fi
  if [ "$arg" = "--check" ]; then
    [ "{go_ready}" = "1" ] && exit 0 || exit 1
  fi
done
exit 0
"""
    )
    (tool_dir / "drove" / "bin" / "python").chmod(0o755)

    tty_file = tmp_path / "tty"
    tty_file.write_text(answer)

    env = {
        "HOME": str(home),
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "DROVE_TTY": str(tty_file),
    }
    if extra_env:
        env.update(extra_env)
    result = subprocess.run(
        ["make", "-f", str(tmp_path / "Makefile"), "install"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    recorded = events.read_text().splitlines() if events.exists() else []
    return result, recorded


def test_make_install_prompts_and_installs_go_when_accepted(tmp_path: Path) -> None:
    result, events = _install_go_prompt_harness(tmp_path, answer="y\n", has_go=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "Install Go now?" in result.stderr
    assert any("scripts/install_go.py --install-dir" in line for line in events)
    assert any(line.endswith("-m drove.chat_binary") for line in events)


def test_make_install_warns_when_go_prompt_declined_or_eof(tmp_path: Path) -> None:
    for answer in ("n\n", ""):
        sub = tmp_path / ("decline" if answer else "eof")
        sub.mkdir()
        result, events = _install_go_prompt_harness(sub, answer=answer, has_go=False)
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert "Install Go now?" in result.stderr
        assert "make install-go" in result.stderr
        assert not any("--install-dir" in line for line in events)
        assert not any(line.endswith("-m drove.chat_binary") for line in events)


def test_make_install_respects_drove_tty_none_and_env_override(tmp_path: Path) -> None:
    sub_none = tmp_path / "none"
    sub_none.mkdir()
    res_none, events_none = _install_go_prompt_harness(
        sub_none, answer="y\n", has_go=False, extra_env={"DROVE_TTY": "none"}
    )
    assert res_none.returncode == 0, (res_none.stdout, res_none.stderr)
    assert "Install Go now?" not in res_none.stderr
    assert not any("--install-dir" in line for line in events_none)

    sub_yes = tmp_path / "yes"
    sub_yes.mkdir()
    res_yes, events_yes = _install_go_prompt_harness(
        sub_yes,
        answer="n\n",
        has_go=False,
        extra_env={"DROVE_TTY": "none", "DROVE_INSTALL_GO": "1"},
    )
    assert res_yes.returncode == 0, (res_yes.stdout, res_yes.stderr)
    assert "Install Go now?" not in res_yes.stderr
    assert any("scripts/install_go.py --install-dir" in line for line in events_yes)
    assert any(line.endswith("-m drove.chat_binary") for line in events_yes)


def test_make_install_skips_prompt_when_go_already_ready(tmp_path: Path) -> None:
    result, events = _install_go_prompt_harness(tmp_path, answer="", has_go=True)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "Install Go now?" not in result.stderr
    assert not any("--install-dir" in line for line in events)
    assert any(line.endswith("-m drove.chat_binary") for line in events)


def test_make_install_skips_go_prompt_when_prebuilt_binary_available(tmp_path: Path) -> None:
    result, events = _install_go_prompt_harness(
        tmp_path, answer="", has_go=False, has_prebuilt=True
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "Install Go now?" not in result.stderr
    assert any("-m drove.chat_binary --prebuilt-only" in line for line in events)
    assert not any("install_go.py" in line for line in events)
    assert not any(line.endswith("-m drove.chat_binary") for line in events)
