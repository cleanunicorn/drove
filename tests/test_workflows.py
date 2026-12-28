"""Contract tests for the CI quality gate in .github/workflows/.

The workflows themselves only run on GitHub, so these tests pin the parts of
their shape that the quality gate depends on: which commands the Check job
runs, in what order, and that semantic-release cannot start without it.
"""

from pathlib import Path
from typing import Any

import yaml

from drove.go_release import GGUF_RELEASE_TARGETS

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"

# Order matters: `uv lock --check` must run before any `uv run` (behind every
# make target), which would otherwise silently rewrite a stale uv.lock.
CHECK_COMMANDS = ["uv lock --check", "make lint", "make typecheck", "make test"]


def load(name: str) -> dict[Any, Any]:
    data = yaml.safe_load((WORKFLOWS / name).read_text())
    assert isinstance(data, dict)
    return data


def triggers(workflow: dict[Any, Any]) -> dict[str, Any]:
    # PyYAML reads the bare `on:` key as the boolean True (YAML 1.1).
    on = workflow.get("on", workflow.get(True))
    assert isinstance(on, dict)
    return on


def test_check_runs_on_pull_requests_and_when_called() -> None:
    on = triggers(load("check.yml"))
    assert "pull_request" in on
    assert "workflow_call" in on


def test_check_job_runs_every_quality_command_in_order() -> None:
    job = load("check.yml")["jobs"]["check"]
    runs = [step["run"].strip() for step in job["steps"] if "run" in step]
    assert runs == CHECK_COMMANDS


def test_check_job_steps_are_blocking() -> None:
    jobs = load("check.yml")["jobs"]
    for job_name in ("check", "go-chat"):
        job = jobs[job_name]
        assert not job.get("continue-on-error", False), job_name
        # A job-level condition would skip the whole check, leaving no red status.
        assert "if" not in job, job_name
        for step in job["steps"]:
            assert not step.get("continue-on-error", False), f"{job_name}:{step.get('name')}"
            assert "if" not in step, f"{job_name}:{step.get('name')}"


def test_go_chat_job_builds_and_tests_go_frontend() -> None:
    job = load("check.yml")["jobs"]["go-chat"]
    runs = "\n".join(step["run"] for step in job["steps"] if "run" in step)
    assert "go vet ./..." in runs
    assert "go test -race ./..." in runs
    assert "make build-go-chat" in runs
    # Every test file that skips without DROVE_CHAT_BIN must run here: `make test` skips them.
    for name in ("test_go_chat_pty", "test_go_screens_pty", "test_go_observe_parity"):
        assert f"tests/{name}.py" in runs


def test_check_job_uses_project_python() -> None:
    steps = load("check.yml")["jobs"]["check"]["steps"]
    setup = next(s for s in steps if str(s.get("uses", "")).startswith("astral-sh/setup-uv@"))
    assert str(setup["with"]["python-version"]) == "3.14"


def test_check_workflow_is_read_only() -> None:
    assert load("check.yml")["permissions"] == {"contents": "read"}


def test_release_calls_the_check_workflow() -> None:
    jobs = load("release.yml")["jobs"]
    assert jobs["check"]["uses"] == "./.github/workflows/check.yml"


def test_every_release_job_waits_for_check() -> None:
    jobs = load("release.yml")["jobs"]
    assert "release" in jobs
    for name, job in jobs.items():
        if name == "check":
            continue
        needs = job.get("needs", [])
        assert "check" in ([needs] if isinstance(needs, str) else needs), name
        # An `if: always()` (or similar) would run the job despite a red check.
        assert "if" not in job, name


def test_release_prepares_notes_and_lock_before_publishing() -> None:
    import tomllib

    config = tomllib.loads((WORKFLOWS.parents[1] / "pyproject.toml").read_text())
    semantic = config["tool"]["semantic_release"]
    assert semantic["build_command"] == "python scripts/release.py prepare && uv lock"
    assert set(semantic["assets"]) == {"CHANGELOG.md", "uv.lock"}
    steps = load("release.yml")["jobs"]["release"]["steps"]
    setup = next(s for s in steps if str(s.get("uses", "")).startswith("astral-sh/setup-uv@"))
    assert setup["with"]["python-version"] == "3.14"
    setup_go = next(s for s in steps if str(s.get("uses", "")).startswith("actions/setup-go@"))
    assert setup_go["with"]["go-version-file"] == "go/chat/go.mod"
    runs = [" ".join(s["run"].split()) for s in steps if "run" in s]
    assert runs == [
        (
            "uvx --python 3.12 --from python-semantic-release==9.21.2 "
            "semantic-release version --no-changelog --no-vcs-release"
        ),
        (
            "uv run --no-project --python 3.14 python scripts/release.py publish "
            '--version "$RELEASE_VERSION" --build-binaries --gguf-dir build/gguf'
        ),
    ]
    # Publication must also reconcile a tag left by a partially successful run.
    publish = next(s for s in steps if "run" in s and " ".join(s["run"].split()) == runs[-1])
    assert "if" not in publish

    version = next(s for s in steps if s.get("id") == "version")
    assert "--no-vcs-release" in version["run"]
    assert publish["env"]["RELEASE_VERSION"] == "${{ steps.version.outputs.version }}"


def test_release_collects_readers_tested_by_check() -> None:
    job = load("check.yml")["jobs"]["blood-gguf"]
    hosts = job["strategy"]["matrix"]["include"]
    # Publication fails after tagging if a release target has no build from Check.
    built = {h["host"].replace("x86_64", "amd64") for h in hosts}
    assert built == {"-".join(target) for target in GGUF_RELEASE_TARGETS}
    assert all(len(h["sha256"]) == 64 for h in hosts)
    runs = [step["run"] for step in job["steps"] if "run" in step]
    assert "make test-blood-gguf" in runs
    upload = next(s for s in job["steps"] if "upload-artifact" in s.get("uses", ""))
    assert upload["with"]["path"] == "build/gguf/"
    steps = load("release.yml")["jobs"]["release"]["steps"]
    download = next(s for s in steps if "download-artifact" in s.get("uses", ""))
    assert download["with"]["path"] == "build/gguf"
    assert download["with"]["merge-multiple"] is True


def test_pr_title_check_runs_on_pull_request_and_rereads_edited_titles() -> None:
    # GitHub refuses to start `pull_request_target` workflows on public
    # repositories by default (every run ended in startup_failure).
    workflow = load("pr-title.yml")
    on = triggers(workflow)
    assert "pull_request_target" not in on
    assert "edited" in on["pull_request"]["types"]
    assert workflow["permissions"] == {"pull-requests": "read"}
