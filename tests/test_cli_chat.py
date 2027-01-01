"""CLI entry-point selection and scripted invocation behavior."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click import unstyle
from typer.testing import CliRunner

from drove.chat_models import CatalogError, ChatModel
from drove.cli.main import app
from drove.tool_policy import decide
from drove.tui.go_client import GoChat


@pytest.fixture
def go_chat(tmp_path: Path):
    """Run the chat command up to the handoff to the Go terminal binary."""
    binary = tmp_path / "drove-chat"

    def invoke(*args: str) -> GoChat:
        with (
            patch("drove.tui.go_transport.binary_path", return_value=binary),
            patch("drove.tui.go_transport.run_client") as run,
        ):
            result = CliRunner().invoke(app, list(args))
        assert result.exit_code == 0, result.output
        run.assert_called_once()
        chat, path = run.call_args.args
        assert path == binary
        return chat

    return invoke


@pytest.mark.parametrize("stdin_tty,stdout_tty", [(False, True), (True, False), (False, False)])
def test_missing_model_requires_terminal_before_network_or_binary_lookup(
    stdin_tty: bool, stdout_tty: bool
) -> None:
    with (
        patch("drove.cli.main.sys") as terminal,
        patch("drove.tui.go_transport.binary_path") as binary,
        patch("drove.chat_models.fetch_models") as fetch,
        patch("drove.tui.go_transport.run_client") as run,
    ):
        terminal.stdin.isatty.return_value = stdin_tty
        terminal.stdout.isatty.return_value = stdout_tty
        result = CliRunner().invoke(app, ["chat"])
    assert result.exit_code == 1
    assert "drove chat MODEL" in result.output
    binary.assert_not_called()
    fetch.assert_not_called()
    run.assert_not_called()


def test_explicit_model_keeps_endpoint_key_and_bypasses_picker(go_chat) -> None:
    with patch("drove.chat_models.fetch_models") as fetch:
        chat = go_chat("chat", "specific", "-e", "https://example.test/v1", "-k", "key")
    fetch.assert_not_called()
    assert chat._model == "specific"
    assert chat._base_url == "https://example.test"
    assert chat._api_key == "key"


@pytest.mark.parametrize("selected", [None, "chosen"])
def test_interactive_selection_and_clean_cancel(
    selected: str | None, tmp_path: Path, monkeypatch
) -> None:
    # CliRunner replaces streams; provide TTY streams at the selection guard
    # through the module's sys proxy without altering its terminal capture.
    monkeypatch.setattr("drove.cli.main.sys", MagicMock())
    binary = tmp_path / "drove-chat"
    with (
        patch("drove.tui.go_transport.binary_path", return_value=binary),
        patch("drove.chat_models.fetch_models", return_value=[ChatModel("chosen")]),
        patch("drove.tui.go_transport.pick_model", return_value=selected) as picker,
        patch("drove.tui.go_transport.run_client") as run,
    ):
        result = CliRunner().invoke(app, ["chat"])
    assert result.exit_code == 0, result.output
    picker.assert_called_once()
    if selected is None:
        run.assert_not_called()
    else:
        assert run.call_args.args[0]._model == selected


def test_picker_client_error_suggests_rebuilding_chat(tmp_path: Path) -> None:
    from drove.tui.go_transport import ClientError

    with (
        patch("drove.cli.main.sys", MagicMock()),
        patch("drove.tui.go_transport.binary_path", return_value=tmp_path / "drove-chat"),
        patch("drove.chat_models.fetch_models", return_value=[ChatModel("chosen")]),
        patch("drove.tui.go_transport.pick_model", side_effect=ClientError("picker failed")),
    ):
        result = CliRunner().invoke(app, ["chat"])
    assert result.exit_code == 1
    assert " ".join(result.stderr.split()) == (
        "Error: picker failed Next: Rebuild with `make install-go-chat`, clear DROVE_CHAT_BIN, "
        "or remove ~/.local/bin/drove-chat."
    )


def test_catalog_error_is_actionable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("drove.cli.main.sys", MagicMock())
    with (
        patch("drove.tui.go_transport.binary_path", return_value=tmp_path / "drove-chat"),
        patch(
            "drove.chat_models.fetch_models",
            side_effect=CatalogError("No chat models available."),
        ),
    ):
        result = CliRunner().invoke(app, ["chat"])
    assert result.exit_code == 1
    assert "No chat models" in result.output


@pytest.mark.parametrize(
    "default,argument,expected,picker_used",
    [
        ("preferred", None, "preferred", False),
        ("preferred", "explicit", "explicit", False),
        (None, None, "picked", True),
    ],
)
def test_chat_model_precedence(tmp_path: Path, default, argument, expected, picker_used) -> None:
    config = tmp_path / "config.toml"
    config.write_text(f'default_model = "{default}"\n' if default else "")
    args = ["-c", str(config), "chat"]
    if argument is not None:
        args.append(argument)
    binary = tmp_path / "drove-chat"
    with (
        patch("drove.cli.main.sys", MagicMock()),
        patch("drove.tui.go_transport.binary_path", return_value=binary),
        patch("drove.cli.main._select_model_from_endpoint", return_value="picked") as picker,
        patch("drove.tui.go_transport.run_client") as run,
    ):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output
        assert run.call_args.args[0]._model == expected
        assert picker.called == picker_used
        run.assert_called_once()


def test_chat_default_endpoint_and_resume(tmp_path: Path) -> None:
    from drove.sessions import new_session

    config = tmp_path / "config.toml"
    config.write_text(f'default_model = "remote-id"\nsessions_dir = "{tmp_path}"\n')
    session = new_session("remote-id", endpoint="https://example.test")
    binary = tmp_path / "drove-chat"
    with (
        patch("drove.tui.go_transport.binary_path", return_value=binary),
        patch("drove.cli.main._select_model_from_endpoint") as picker,
        patch("drove.sessions.latest_session", return_value=session) as latest,
        patch("drove.tui.go_transport.run_client") as run,
    ):
        result = CliRunner().invoke(
            app,
            [
                "-c",
                str(config),
                "chat",
                "--endpoint",
                "https://example.test/v1/",
                "--api-key",
                "test-key",
                "--resume",
            ],
        )
        assert result.exit_code == 0, result.output
        picker.assert_not_called()
        latest.assert_called_once_with(tmp_path, "remote-id", endpoint="https://example.test")
        chat = run.call_args.args[0]
        assert chat._base_url == "https://example.test"
        assert chat._api_key == "test-key"
        assert chat._session is session


def test_chat_picker_cancellation_without_default(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text("")
    with (
        patch("drove.cli.main.sys", MagicMock()),
        patch("drove.tui.go_transport.binary_path", return_value=tmp_path / "drove-chat"),
        patch("drove.cli.main._select_model_from_endpoint", return_value=None),
        patch("drove.tui.go_transport.run_client") as run,
    ):
        result = CliRunner().invoke(app, ["-c", str(config), "chat"])
        assert result.exit_code == 0
        run.assert_not_called()


def test_resume_skips_corrupt_newest_session(tmp_path: Path, go_chat) -> None:
    from drove.sessions import new_session, save_session

    config = tmp_path / "config.toml"
    sessions = tmp_path / "sessions"
    config.write_text(f'default_model = "remote-id"\nsessions_dir = "{sessions}"\n')
    saved = new_session("remote-id", endpoint="https://example.test")
    saved.messages.append({"role": "user", "content": "resume me"})
    save_session(sessions, saved)
    (sessions / "remote-id" / "20990101-000000.json").write_text("{")
    chat = go_chat("-c", str(config), "chat", "--endpoint", "https://example.test/v1/", "--resume")
    assert chat._session.id == saved.id


def test_resume_never_selects_another_endpoint_or_unassigned_history(tmp_path: Path) -> None:
    from drove.sessions import new_session, save_session

    config = tmp_path / "config.toml"
    config.write_text(f'sessions_dir = "{tmp_path / "sessions"}"\n')
    for endpoint in ["https://private.test", None]:
        saved = new_session("shared-model", endpoint=endpoint)
        saved.messages.append({"role": "user", "content": "private conversation"})
        save_session(tmp_path / "sessions", saved)

    with (
        patch("drove.tui.go_transport.binary_path", return_value=tmp_path / "drove-chat"),
        patch("drove.tui.go_transport.run_client") as run,
    ):
        result = CliRunner().invoke(
            app,
            [
                "-c",
                str(config),
                "chat",
                "shared-model",
                "-e",
                "https://other.test",
                "-r",
            ],
        )
    assert result.exit_code == 1, result.output
    assert "at this endpoint" in result.output
    assert "/sessions" in result.output
    run.assert_not_called()


def test_resume_rejects_system_override_before_selecting_or_loading() -> None:
    with (
        patch("drove.cli.main._select_model_from_endpoint") as picker,
        patch("drove.sessions.latest_session") as latest,
        patch("drove.tui.go_transport.run_client") as run,
    ):
        result = CliRunner().invoke(app, ["chat", "--resume", "--system", "override"])
    assert result.exit_code == 2, result.output
    assert "saved system prompt is preserved" in " ".join(result.output.split())
    picker.assert_not_called()
    latest.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize(
    "endpoint",
    [
        "not-a-url",
        "ftp://example.test",
        "http://host:bad",
        "https://example.test/a\nb",
        "https://example.test/?",
        "https://example.test/#",
        "https://example.test/?token=secret",
        "https://example.test/#section",
    ],
)
def test_invalid_endpoint_is_reported_before_model_lookup(endpoint: str) -> None:
    with patch("drove.cli.main._select_model_from_endpoint") as picker:
        result = CliRunner().invoke(app, ["chat", "-e", endpoint])
    assert result.exit_code == 2, result.output
    assert "Invalid chat endpoint" in result.output
    assert "secret" not in result.output
    picker.assert_not_called()


@pytest.mark.parametrize(
    "flags,expected", [([], False), (["--dangerously-skip-permissions"], True)]
)
def test_skip_permissions_flag_is_opt_in_per_run(go_chat, flags: list[str], expected: bool) -> None:
    chat = go_chat("chat", "specific", *flags)
    assert chat._skip_permissions is expected


@pytest.mark.parametrize("value,expected", [("ask", False), ("allow-all", True)])
def test_chat_permissions_setting_needs_no_flag(
    go_chat, monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv("DROVE_CHAT_PERMISSIONS", value)
    chat = go_chat("chat", "specific")
    assert chat._policy_context().allow_all is expected
    assert not chat._skip_permissions


def test_saved_tool_permissions_reach_the_chat(go_chat, tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        'chat_permissions = "allow-all"\n[chat_tool_permissions]\nwrite_file = "ask"\n'
    )
    policy = go_chat("--config", str(config), "chat", "specific")._policy_context()
    assert policy.allow_all and policy.access == {"write_file": "ask"}
    assert decide("write_file", '{"path": "a", "content": "x"}', policy).prompt


@pytest.mark.parametrize("force_terminal", [False, True])
def test_help_lists_skip_permissions_with_its_risk(monkeypatch, force_terminal: bool) -> None:
    # Typer detects CI at import time and Rich can style parts of a flag separately.
    # Fix its console width so truncation and terminal detection cannot hide the text.
    monkeypatch.setattr("typer.rich_utils.MAX_WIDTH", 200)
    monkeypatch.setattr("typer.rich_utils.FORCE_TERMINAL", force_terminal)
    result = CliRunner().invoke(app, ["chat", "--help"], env={"NO_COLOR": "1", "TERM": "xterm"})
    assert result.exit_code == 0
    output = unstyle(result.output)
    assert "--dangerously-skip-permissions" in output
    assert "DANGEROUS: run all tools without asking" in output
    assert "includes interactive shell access" in output
    assert "disposable sandbox" in output


def test_chat_passes_discovered_project_context(tmp_path: Path, monkeypatch, go_chat) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "AGENTS.md").write_text("rules")
    config = tmp_path / "config.toml"
    config.write_text(
        f'chat_environment_context = false\n[chat_project_context]\n"{repo}" = "always"\n'
    )
    (tmp_path / "AGENTS.md").write_text("mine")
    monkeypatch.chdir(repo)
    context = go_chat("--config", str(config), "chat", "m")._project
    assert context is not None
    assert context.root == repo.resolve()
    assert context.remembered == "always"
    assert context.environment is None
    assert context.user_file is not None and context.user_file.text == "mine"
    assert context.project_labels() == ["AGENTS.md"]


def test_chat_finds_commands_and_skills_beside_the_config(
    tmp_path: Path, monkeypatch, go_chat
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    config = tmp_path / "config.toml"
    config.write_text("chat_environment_context = false\n")
    (tmp_path / "commands").mkdir()
    (tmp_path / "commands" / "fix-issue.md").write_text("Fix $ARGUMENTS")
    skill = tmp_path / "skills" / "release" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: release\ndescription: Cut a release\n---\n")
    monkeypatch.chdir(work)
    monkeypatch.setattr("drove.project_context.find_git_root", lambda cwd: None)
    context = go_chat("--config", str(config), "chat", "m")._project
    assert context is not None
    assert [c.name for c in context.user_commands] == ["fix-issue"]
    assert [s.path for s in context.user_skills] == [skill.resolve()]


def test_chat_passes_notification_settings(monkeypatch, go_chat) -> None:
    monkeypatch.setenv("DROVE_CHAT_NOTIFY", "system")
    monkeypatch.setenv("DROVE_CHAT_NOTIFY_AFTER_SECONDS", "45")
    chat = go_chat("chat", "specific")
    assert chat._notify_mode == "system"
    assert chat._notify_after_seconds == 45


def test_chat_rejects_removed_ui_flag_and_ignores_env(monkeypatch, go_chat) -> None:
    from click import unstyle

    rejected = CliRunner().invoke(app, ["chat", "--ui", "python", "specific"])
    assert rejected.exit_code == 2
    assert "No such option: --ui" in unstyle(rejected.output)

    monkeypatch.setenv("DROVE_CHAT_UI", "python")
    chat = go_chat("chat", "specific")
    assert chat._model == "specific"


@pytest.fixture
def sessions_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    sessions_dir = tmp_path / "sessions"
    config = tmp_path / "config.toml"
    config.write_text(f'sessions_dir = "{sessions_dir}"\n')
    monkeypatch.setenv("DROVE_CONFIG", str(config))
    return sessions_dir


def test_chat_exit_prints_resume_command_only_when_session_is_saved(
    tmp_path: Path, sessions_dir: Path
) -> None:
    from drove.sessions import save_session

    binary = tmp_path / "drove-chat"

    # Unsaved empty session prints nothing on exit.
    with (
        patch("drove.tui.go_transport.binary_path", return_value=binary),
        patch("drove.tui.go_transport.run_client"),
    ):
        empty = CliRunner().invoke(app, ["chat", "specific"])
    assert empty.exit_code == 0
    assert empty.stdout == ""

    # Saved session prints a copy-pasteable resume command on exit.
    saved_id = ""

    def simulate_turn(chat: GoChat, _binary: Path) -> None:
        nonlocal saved_id
        chat.session.messages.append({"role": "user", "content": "hi"})
        save_session(sessions_dir, chat.session)
        saved_id = chat.session.id

    with (
        patch("drove.tui.go_transport.binary_path", return_value=binary),
        patch("drove.tui.go_transport.run_client", side_effect=simulate_turn),
    ):
        saved = CliRunner().invoke(app, ["chat", "specific"])
    assert saved.exit_code == 0
    assert saved.stdout.splitlines() == [
        "Resume this session with:",
        f"drove chat --resume {saved_id}",
    ]


def test_chat_exit_omits_resume_command_when_active_session_was_deleted(
    tmp_path: Path, sessions_dir: Path
) -> None:
    from drove.sessions import delete_session, new_session, save_session

    existing = new_session("specific", endpoint="http://127.0.0.1:8080")
    existing.messages.append({"role": "user", "content": "bye"})
    save_session(sessions_dir, existing)

    def delete_during_run(chat: GoChat, _binary: Path) -> None:
        assert delete_session(sessions_dir, chat.session) is True

    with (
        patch("drove.tui.go_transport.binary_path", return_value=tmp_path / "drove-chat"),
        patch("drove.tui.go_transport.run_client", side_effect=delete_during_run),
    ):
        result = CliRunner().invoke(app, ["chat", "--resume", existing.id])
    assert result.exit_code == 0
    assert result.stdout == ""


def test_chat_exit_follows_forked_or_relocated_session_id(
    tmp_path: Path, sessions_dir: Path
) -> None:
    from drove.sessions import fork_session, relocate_session, save_session

    final_id = ""

    def fork_and_relocate(chat: GoChat, _binary: Path) -> None:
        nonlocal final_id
        chat.session.messages.append({"role": "user", "content": "start"})
        save_session(sessions_dir, chat.session)
        fork = fork_session(chat.session, sessions_dir)
        save_session(sessions_dir, fork)
        relocate_session(sessions_dir, fork, "other-model")
        chat._session = fork
        final_id = fork.id

    with (
        patch("drove.tui.go_transport.binary_path", return_value=tmp_path / "drove-chat"),
        patch("drove.tui.go_transport.run_client", side_effect=fork_and_relocate),
    ):
        result = CliRunner().invoke(app, ["chat", "specific"])
    assert result.exit_code == 0
    assert result.stdout.splitlines() == [
        "Resume this session with:",
        f"drove chat --resume {final_id}",
    ]


def test_chat_exit_preserves_connection_and_config_flags_without_leaking_secrets(
    tmp_path: Path,
) -> None:
    from drove.sessions import save_session

    sessions_dir = tmp_path / "sessions"
    cfg_dir = tmp_path / "my config"
    cfg_dir.mkdir()
    config = cfg_dir / "config.toml"
    config.write_text(f'sessions_dir = "{sessions_dir}"\n')
    binary = tmp_path / "drove-chat"
    saved_ids: list[str] = []

    def save_on_run(chat: GoChat, _binary: Path) -> None:
        chat.session.messages.append({"role": "user", "content": "hi"})
        save_session(sessions_dir, chat.session)
        saved_ids.append(chat.session.id)

    with (
        patch("drove.tui.go_transport.binary_path", return_value=binary),
        patch("drove.tui.go_transport.run_client", side_effect=save_on_run),
    ):
        remote = CliRunner().invoke(
            app,
            [
                "--config",
                str(config),
                "chat",
                "specific",
                "--endpoint",
                "https://user:topsecret@example.test/v1/",
                "--api-key",
                "sk-live-secret",
                "--dangerously-skip-permissions",
                "--accept-edits",
                "--plan",
            ],
        )
        custom_host = CliRunner().invoke(
            app,
            [
                "-c",
                str(config),
                "chat",
                "specific",
                "--host",
                "10.0.0.5",
                "--port",
                "9090",
            ],
        )

    assert remote.exit_code == 0, remote.output
    assert remote.stdout.splitlines() == [
        "Resume this session with:",
        f"drove --config '{config}' chat --resume {saved_ids[0]} --endpoint https://example.test",
    ]
    assert "topsecret" not in remote.output
    assert "sk-live-secret" not in remote.output
    assert "dangerously-skip-permissions" not in remote.output
    assert "--accept-edits" not in remote.output
    assert "--plan" not in remote.output

    assert custom_host.exit_code == 0, custom_host.output
    assert custom_host.stdout.splitlines() == [
        "Resume this session with:",
        f"drove --config '{config}' chat --resume {saved_ids[1]} --host 10.0.0.5 --port 9090",
    ]


def test_chat_exit_still_prints_resume_command_after_upgrade_and_skips_on_client_error(
    tmp_path: Path, sessions_dir: Path
) -> None:
    from drove.sessions import new_session, save_session
    from drove.tui.go_transport import ClientError

    binary = tmp_path / "drove-chat"
    order: list[str] = []

    def request_upgrade(chat: GoChat, _binary: Path) -> None:
        chat.session.messages.append({"role": "user", "content": "hi"})
        save_session(sessions_dir, chat.session)
        chat.upgrade_requested = True

    def fake_upgrade() -> None:
        order.append("upgrade")

    with (
        patch("drove.tui.go_transport.binary_path", return_value=binary),
        patch("drove.tui.go_transport.run_client", side_effect=request_upgrade),
        patch("drove.cli.main.upgrade", side_effect=fake_upgrade),
    ):
        upgraded = CliRunner().invoke(app, ["chat", "specific"])
    assert upgraded.exit_code == 0
    assert order == ["upgrade"]
    assert "Resume this session with:" in upgraded.stdout
    assert "drove chat --resume " in upgraded.stdout

    # ClientError on a resumed session must report the error without a resume hint.
    saved = new_session("specific", endpoint="http://127.0.0.1:8080")
    save_session(sessions_dir, saved)
    with (
        patch("drove.tui.go_transport.binary_path", return_value=binary),
        patch("drove.tui.go_transport.run_client", side_effect=ClientError("boom")),
    ):
        failed = CliRunner().invoke(app, ["chat", "--resume", saved.id])
    assert failed.exit_code == 1
    assert "Resume this session with:" not in failed.output


def test_chat_exit_does_not_hard_wrap_long_resume_command(tmp_path: Path) -> None:
    from drove.sessions import save_session

    sessions_dir = tmp_path / "sessions"
    long_dir = tmp_path / ("nested-directory-" * 5)
    long_dir.mkdir(parents=True)
    config = long_dir / "config.toml"
    config.write_text(f'sessions_dir = "{sessions_dir}"\n')
    saved_id = ""

    def save_on_run(chat: GoChat, _binary: Path) -> None:
        nonlocal saved_id
        save_session(sessions_dir, chat.session)
        saved_id = chat.session.id

    with (
        patch("drove.tui.go_transport.binary_path", return_value=tmp_path / "drove-chat"),
        patch("drove.tui.go_transport.run_client", side_effect=save_on_run),
    ):
        result = CliRunner().invoke(
            app,
            ["--config", str(config), "chat", "specific", "-e", "https://api.example.test/v1"],
            env={"COLUMNS": "50"},
        )
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert len(lines) == 2
    assert lines[0] == "Resume this session with:"
    assert (
        lines[1]
        == f"drove --config {config} chat --resume {saved_id} --endpoint https://api.example.test"
    )
