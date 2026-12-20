"""`drove sessions export` and `drove chat --continue`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from click import unstyle
from typer.testing import CliRunner

from drove.cli.main import app
from drove.sessions import Session, new_session, save_session

ENDPOINT = "https://example.test"


def _config(tmp_path: Path, extra: str = "") -> Path:
    config = tmp_path / "config.toml"
    config.write_text(f'sessions_dir = "{tmp_path / "sessions"}"\n{extra}')
    return config


def _save(tmp_path: Path, model: str, text: str, cwd: Path | None, **kwargs) -> Session:
    session = new_session(model, endpoint=kwargs.pop("endpoint", ENDPOINT), cwd=cwd)
    session.messages.append({"role": "user", "content": text})
    session.messages.append({"role": "assistant", "content": f"reply to {text}"})
    for key, value in kwargs.items():
        setattr(session, key, value)
    save_session(tmp_path / "sessions", session)
    return session


def _output(result) -> str:
    return " ".join(unstyle(result.output).split())


# ── export ──────────────────────────────────────────────────────────────────────


def test_export_writes_markdown_to_the_default_path(tmp_path: Path, monkeypatch) -> None:
    saved = _save(tmp_path, "m", "Plan the release", None, name="Release plan")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.chdir(out_dir)
    result = CliRunner().invoke(app, ["-c", str(_config(tmp_path)), "sessions", "export", saved.id])
    assert result.exit_code == 0, result.output
    path = out_dir / f"release-plan-{saved.id}.md"
    text = path.read_text()
    assert "# Release plan" in text
    assert "Plan the release" in text and "reply to Plan the release" in text


def test_export_html_by_prefix_and_refuses_to_overwrite(tmp_path: Path) -> None:
    saved = _save(tmp_path, "m", "<b>bold</b>", None)
    target = tmp_path / "chat.html"
    config = str(_config(tmp_path))
    args = ["-c", config, "sessions", "export", saved.id[:20], "-o", str(target)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    first = target.read_text()
    assert first.startswith("<!DOCTYPE html>") and "&lt;b&gt;bold&lt;/b&gt;" in first

    target.write_text("keep me")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "already exists" in _output(result) and "--force" in _output(result)
    assert target.read_text() == "keep me"

    result = CliRunner().invoke(app, [*args, "--force", "--format", "md"])
    assert result.exit_code == 0, result.output
    assert target.read_text().startswith("# <b>bold</b>")


@pytest.mark.parametrize("ref,message", [("nope", "No saved session"), ("2", "more than one")])
def test_export_reports_missing_or_ambiguous_ids(tmp_path: Path, ref: str, message: str) -> None:
    _save(tmp_path, "m1", "one", None)
    _save(tmp_path, "m2", "two", None)
    result = CliRunner().invoke(app, ["-c", str(_config(tmp_path)), "sessions", "export", ref])
    assert result.exit_code == 1
    assert message in _output(result)


def test_export_rejects_unknown_format(tmp_path: Path) -> None:
    saved = _save(tmp_path, "m", "x", None)
    result = CliRunner().invoke(
        app, ["-c", str(_config(tmp_path)), "sessions", "export", saved.id, "--format", "pdf"]
    )
    assert result.exit_code == 2
    assert "md or html" in _output(result)


# ── chat --continue ─────────────────────────────────────────────────────────────


def test_continue_picks_this_directory_even_when_another_is_newer(
    tmp_path: Path, monkeypatch
) -> None:
    project_a, project_b = tmp_path / "a", tmp_path / "b"
    project_a.mkdir()
    project_b.mkdir()
    mine = _save(tmp_path, "model-a", "in A", project_a.resolve())
    _save(tmp_path, "model-b", "in B, newer", project_b.resolve())
    _save(tmp_path, "model-c", "A elsewhere", project_a.resolve(), endpoint="https://other.test")
    monkeypatch.chdir(project_a)
    config = _config(tmp_path, 'default_model = "configured-default"\n')
    with (
        patch("drove.tui.go_transport.binary_path", return_value=Path("/fake/drove-chat")),
        patch("drove.tui.go_transport.run_client") as run_client,
    ):
        # The root -c (config) and chat's -c (continue) do not clash.
        result = CliRunner().invoke(app, ["-c", str(config), "chat", "-c", "-e", ENDPOINT])
    assert result.exit_code == 0, result.output
    chat = run_client.call_args.args[0]
    assert chat._session.id == mine.id
    assert chat._model == "model-a"


def test_continue_with_model_narrows_and_reports_when_nothing_matches(
    tmp_path: Path, monkeypatch
) -> None:
    _save(tmp_path, "model-a", "in A", tmp_path.resolve())
    monkeypatch.chdir(tmp_path)
    config = str(_config(tmp_path))
    with (
        patch("drove.tui.go_transport.binary_path", return_value=Path("/fake/drove-chat")),
        patch("drove.tui.go_transport.run_client") as run_client,
    ):
        result = CliRunner().invoke(
            app, ["-c", config, "chat", "model-b", "--continue", "-e", ENDPOINT]
        )
    assert result.exit_code == 1
    assert "model 'model-b'" in _output(result)
    run_client.assert_not_called()


@pytest.mark.parametrize(
    "flags,message",
    [(["--continue", "--resume"], "--resume"), (["-c", "--system", "x"], "system prompt")],
)
def test_continue_rejects_conflicting_flags_before_lookup(flags: list[str], message: str) -> None:
    with (
        patch("drove.sessions.latest_session_in_directory") as latest,
        patch("drove.tui.go_transport.run_client") as run_client,
    ):
        result = CliRunner().invoke(app, ["chat", *flags])
    assert result.exit_code == 2, result.output
    assert message in _output(result)
    latest.assert_not_called()
    run_client.assert_not_called()
