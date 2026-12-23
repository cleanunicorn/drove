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


def test_sessions_audit_json_and_table(tmp_path: Path) -> None:
    import json

    saved = _save(tmp_path, "m", "Audit me", None)
    saved.generation.record(120, 4000)
    saved.messages.append(
        {
            "role": "assistant",
            "content": "",
            "progress": {"cache_n": 3600, "prompt_n": 400, "duplicate_reads": 2},
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell_execute", "arguments": '{"command":"sleep 30"}'},
                }
            ],
            "tool_runs": [{"state": "done"}],
        }
    )
    saved.messages.append(
        {"role": "tool", "tool_call_id": "c1", "content": "STDOUT:\nReturn code: 0"}
    )
    # Cumulative duplicate_reads repeated on later assistant steps of the same turn
    # must not be double-counted, while a second user turn's count adds to the total.
    saved.messages.append(
        {"role": "assistant", "content": "step 2", "progress": {"duplicate_reads": 2}}
    )
    saved.messages.append({"role": "user", "content": "next turn"})
    saved.messages.append(
        {"role": "assistant", "content": "turn 2", "progress": {"duplicate_reads": 1}}
    )
    save_session(tmp_path / "sessions", saved)

    cfg = str(_config(tmp_path))
    json_res = CliRunner().invoke(app, ["-c", cfg, "sessions", "audit", "--json"])
    assert json_res.exit_code == 0, json_res.output
    rows = json.loads(json_res.output)
    assert len(rows) == 1
    assert rows[0]["id"] == saved.id
    assert rows[0]["cache_hit_pct"] == 90.0
    assert rows[0]["sleep_seconds"] == 30.0
    assert rows[0]["duplicate_reads"] == 3

    table_res = CliRunner().invoke(app, ["-c", cfg, "sessions", "audit"])
    assert table_res.exit_code == 0, table_res.output
    assert "90%" in table_res.output
    assert "30s" in table_res.output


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
    [
        (["--continue", "--resume"], "--resume"),
        (["--continue", "--resume", "20260101-a"], "--resume"),
        (["-c", "--system", "x"], "system prompt"),
        (["--resume", "20260101-a", "--system", "x"], "system prompt"),
        (["--resume", "20260101-a", "--json"], "--json needs -p"),
    ],
)
def test_continue_rejects_conflicting_flags_before_lookup(flags: list[str], message: str) -> None:
    with (
        patch("drove.sessions.latest_session_in_directory") as latest,
        patch("drove.sessions.find_session") as find,
        patch("drove.tui.go_transport.run_client") as run_client,
    ):
        result = CliRunner().invoke(app, ["chat", *flags])
    assert result.exit_code == 2, result.output
    assert message in _output(result)
    latest.assert_not_called()
    find.assert_not_called()
    run_client.assert_not_called()


# ── chat --resume ID ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "flag_builder",
    [
        lambda sid: ["--resume", sid],
        lambda sid: ["-r", sid],
        lambda sid: [f"--resume={sid}"],
        lambda sid: ["--resume", sid[:16]],
    ],
)
def test_resume_by_id_loads_exact_session_and_overrides_default_model(
    tmp_path: Path, flag_builder
) -> None:
    older = _save(tmp_path, "model-a", "first chat", None, id="20260101-120000-older")
    _save(tmp_path, "model-b", "newer chat", None, id="20260202-120000-newer")
    config = _config(tmp_path, 'default_model = "configured-default"\n')
    with (
        patch("drove.tui.go_transport.binary_path", return_value=Path("/fake/drove-chat")),
        patch("drove.cli.main._select_model_from_endpoint") as picker,
        patch("drove.tui.go_transport.run_client") as run_client,
    ):
        result = CliRunner().invoke(
            app, ["-c", str(config), "chat", *flag_builder(older.id), "-e", ENDPOINT]
        )
    assert result.exit_code == 0, result.output
    picker.assert_not_called()
    chat = run_client.call_args.args[0]
    assert chat._session.id == older.id
    assert chat._model == "model-a"


def test_resume_by_id_with_model_narrows_ambiguous_id(tmp_path: Path) -> None:
    first = Session("model-a", "20260101-120000-dup", [], endpoint=ENDPOINT)
    second = Session("model-b", "20260101-120000-dup", [], endpoint=ENDPOINT)
    for session in (first, second):
        save_session(tmp_path / "sessions", session)
    config = str(_config(tmp_path))

    with (
        patch("drove.tui.go_transport.binary_path", return_value=Path("/fake/drove-chat")),
        patch("drove.tui.go_transport.run_client") as run_client,
    ):
        ambiguous = CliRunner().invoke(
            app, ["-c", config, "chat", "--resume", "20260101-120000-dup", "-e", ENDPOINT]
        )
        assert ambiguous.exit_code == 1
        assert "more than one" in _output(ambiguous)
        run_client.assert_not_called()

        narrowed = CliRunner().invoke(
            app,
            ["-c", config, "chat", "model-b", "--resume", "20260101-120000-dup", "-e", ENDPOINT],
        )
        assert narrowed.exit_code == 0, narrowed.output
        assert run_client.call_args.args[0]._model == "model-b"


def test_resume_by_id_rejects_other_endpoint_and_legacy_sessions(tmp_path: Path) -> None:
    other = _save(tmp_path, "m", "elsewhere", None, endpoint="https://other.test")
    legacy = _save(tmp_path, "m", "legacy", None, endpoint=None)
    config = str(_config(tmp_path))

    for session in (other, legacy):
        with (
            patch("drove.tui.go_transport.binary_path", return_value=Path("/fake/drove-chat")),
            patch("drove.tui.go_transport.run_client") as run_client,
        ):
            result = CliRunner().invoke(
                app, ["-c", config, "chat", "--resume", session.id, "-e", ENDPOINT]
            )
        assert result.exit_code == 1
        assert "at this endpoint" in _output(result)
        assert "/sessions" in _output(result)
        run_client.assert_not_called()


def test_resume_empty_value_does_not_fall_back_to_latest(tmp_path: Path) -> None:
    _save(tmp_path, "m", "hello", None)
    config = str(_config(tmp_path, 'default_model = "m"\n'))
    for flag in (["--resume="], ["--resume", ""]):
        with (
            patch("drove.tui.go_transport.binary_path", return_value=Path("/fake/drove-chat")),
            patch("drove.tui.go_transport.run_client") as run_client,
        ):
            result = CliRunner().invoke(app, ["-c", config, "chat", *flag, "-e", ENDPOINT])
        assert result.exit_code == 1
        out = _output(result)
        assert "Pass a session id" in out
        assert "omit the value" in out
        run_client.assert_not_called()


def test_resume_flag_before_model_name_remains_compatible(tmp_path: Path) -> None:
    saved = _save(tmp_path, "org/model:Q4_K_M", "saved chat", None)
    config = str(_config(tmp_path))
    with (
        patch("drove.tui.go_transport.binary_path", return_value=Path("/fake/drove-chat")),
        patch("drove.tui.go_transport.run_client") as run_client,
    ):
        result = CliRunner().invoke(
            app, ["-c", config, "chat", "-r", "org/model:Q4_K_M", "-e", ENDPOINT]
        )
    assert result.exit_code == 0, result.output
    chat = run_client.call_args.args[0]
    assert chat._session.id == saved.id
    assert chat._model == "org/model:Q4_K_M"
