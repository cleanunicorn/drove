"""End-to-end `drove server unload` tests against a loopback server."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from drove.cli import app
from tests.cli_helpers import closed_port, serve_unload


def test_unload_all_models() -> None:
    runner = CliRunner()
    with serve_unload(payload={"unloaded": ["qwen", "llama"], "busy": [], "not_loaded": []}) as s:
        res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(s.port)])
    assert res.exit_code == 0
    assert "Unloaded: qwen, llama" in res.stdout
    assert s.received == [{"path": "/unload", "body": {}}]


def test_unload_single_model_and_serve_alias() -> None:
    runner = CliRunner()
    with serve_unload(payload={"unloaded": ["qwen"], "busy": [], "not_loaded": []}) as s:
        res = runner.invoke(
            app, ["serve", "unload", "qwen", "--host", "127.0.0.1", "--port", str(s.port)]
        )
    assert res.exit_code == 0
    assert "Unloaded: qwen" in res.stdout
    assert s.received == [{"path": "/unload", "body": {"model": "qwen"}}]


def test_unload_when_nothing_is_loaded() -> None:
    runner = CliRunner()
    with serve_unload(payload={"unloaded": [], "busy": [], "not_loaded": []}) as s:
        res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(s.port)])
    assert res.exit_code == 0
    assert "No models are loaded." in res.stdout


def test_unload_when_named_model_is_not_loaded() -> None:
    runner = CliRunner()
    with serve_unload(payload={"unloaded": [], "busy": [], "not_loaded": ["qwen"]}) as s:
        res = runner.invoke(
            app, ["server", "unload", "qwen", "--host", "127.0.0.1", "--port", str(s.port)]
        )
    assert res.exit_code == 0
    assert "Model 'qwen' is not loaded." in res.stdout


def test_unload_busy_model_returns_error_with_force_hint() -> None:
    runner = CliRunner()
    payload = {
        "unloaded": ["idle"],
        "busy": ["qwen"],
        "not_loaded": [],
        "detail": "Model 'qwen' is busy.",
    }
    with serve_unload(payload=payload, status_code=409) as s:
        res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(s.port)])
    assert res.exit_code == 1
    assert "Unloaded: idle" in res.stdout
    assert "Model 'qwen' is busy and was not unloaded." in res.stderr
    assert f"drove server unload --host 127.0.0.1 --port {s.port} --force" in res.stderr


def test_unload_force_flag_sends_force_true() -> None:
    runner = CliRunner()
    with serve_unload(payload={"unloaded": ["qwen"], "busy": [], "not_loaded": []}) as s:
        res = runner.invoke(
            app,
            ["server", "unload", "qwen", "--force", "--host", "127.0.0.1", "--port", str(s.port)],
        )
    assert res.exit_code == 0
    assert "Unloaded: qwen" in res.stdout
    assert s.received == [{"path": "/unload", "body": {"model": "qwen", "force": True}}]


def test_unload_rejects_invalid_model_name_before_request() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["server", "unload", "../escape"])
    assert res.exit_code == 1
    assert "model name" in res.stderr.lower()


def test_unload_when_server_is_not_running() -> None:
    runner = CliRunner()
    port = closed_port()
    res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(port)])
    assert res.exit_code == 1
    assert "Server is not running." in res.stderr


def test_unload_reports_unsupported_older_server() -> None:
    runner = CliRunner()
    with serve_unload(payload={"detail": "Not Found"}, status_code=404) as s:
        res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(s.port)])
    assert res.exit_code == 1
    assert "does not support unloading models" in res.stderr


def test_unload_rejects_unexpected_200_json_shape() -> None:
    runner = CliRunner()
    with serve_unload(payload={}, status_code=200) as s:
        res = runner.invoke(app, ["server", "unload", "--host", "127.0.0.1", "--port", str(s.port)])
    assert res.exit_code == 1
    assert "unexpected response" in res.stderr


def test_unload_busy_preserves_config_flag_in_force_hint(tmp_path: Path) -> None:
    cfg = tmp_path / "custom.toml"
    cfg.write_text('listen_host = "127.0.0.1"\n')
    runner = CliRunner()
    payload = {"unloaded": [], "busy": ["qwen"], "not_loaded": [], "detail": "busy"}
    with serve_unload(payload=payload, status_code=409) as s:
        res = runner.invoke(
            app,
            [
                "--config",
                str(cfg),
                "server",
                "unload",
                "qwen",
                "--host",
                "127.0.0.1",
                "--port",
                str(s.port),
            ],
        )
    assert res.exit_code == 1
    assert f"drove --config {cfg} server unload qwen" in res.stderr
    assert "--force" in res.stderr
