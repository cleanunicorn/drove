"""Tests for the drove chat startup update prompt and CLI upgrade handoff."""

from __future__ import annotations

import tomllib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from drove.cli.main import app as cli_app
from drove.project_context import ProjectContext, discover_project_context
from drove.sessions import new_session
from drove.tui.go_client import GoChat
from drove.update_check import UpdateInfo
from tests.chat_helpers import answer, idle, shutdown_chat, submit, until

_UPDATE = UpdateInfo(current_version="0.33.1", latest_version="0.34.0")


@asynccontextmanager
async def _open_chat(
    tmp_path: Path,
    *,
    config_path: Path | None = None,
    check_updates: bool = True,
    **kwargs: Any,
) -> AsyncIterator[GoChat]:
    chat = GoChat(
        "http://localhost:8080",
        "m",
        tmp_path / "sessions",
        config_path,
        update_check_file=tmp_path / "update-check.json" if check_updates else None,
        **kwargs,
    )
    try:
        await chat.start()
        yield chat
    finally:
        await shutdown_chat(chat)


def _stub_update(monkeypatch: pytest.MonkeyPatch, info: UpdateInfo | None = _UPDATE) -> list[Path]:
    called: list[Path] = []

    async def fake_check(cache_path: Path) -> UpdateInfo | None:
        called.append(cache_path)
        return info

    monkeypatch.setattr("drove.tui.check_for_update", fake_check)
    return called


async def _wait_for_update_dialog(chat: GoChat) -> dict[str, Any]:
    await until(lambda: chat.dialogs)
    dialog = chat.frame()["Dialog"]
    assert dialog is not None and dialog["Kind"] == "update"
    return dialog


async def test_upgrade_choice_exits_chat_with_upgrade_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_update(monkeypatch)
    async with _open_chat(tmp_path) as chat:
        dialog = await _wait_for_update_dialog(chat)
        assert dialog["Inline"] is True
        assert "0.33.1 → 0.34.0" in dialog["Title"]
        assert "restart" in dialog["Body"]
        await answer(chat, dialog, "upgrade")
        assert chat.closed.is_set()
    assert chat.upgrade_requested is True


@pytest.mark.parametrize("choice", ["later", ""])
async def test_later_dismisses_prompt_and_restores_input_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    _stub_update(monkeypatch)
    async with _open_chat(tmp_path) as chat:
        dialog = await _wait_for_update_dialog(chat)
        frame = await answer(chat, dialog, choice)
        assert frame["Dialog"] is None
        assert not chat.dialogs
        assert {"Kind": "focus", "Value": ""} in frame["Events"]
        assert not chat.closed.is_set()
    assert chat.upgrade_requested is False


async def test_disable_choice_persists_check_updates_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_update(monkeypatch)
    config = tmp_path / "config.toml"
    config.write_text('tui_theme = "textual-dark"\n', encoding="utf-8")
    async with _open_chat(tmp_path, config_path=config) as chat:
        dialog = await _wait_for_update_dialog(chat)
        frame = await answer(chat, dialog, "disable")
        assert frame["Dialog"] is None
        assert not chat.dialogs
    saved = tomllib.loads(config.read_text(encoding="utf-8"))
    assert saved["check_updates"] is False
    assert chat.upgrade_requested is False


async def test_update_prompt_waits_for_project_context_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_update(monkeypatch)
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "AGENTS.md").write_text("Use make test.", encoding="utf-8")
    context: ProjectContext = discover_project_context(root, today=date(2026, 12, 11))

    async with _open_chat(tmp_path, project_context=context) as chat:
        await idle(chat)
        project_dialog = chat.frame()["Dialog"]
        assert project_dialog is not None and project_dialog["Kind"] == "project"
        assert chat._update_prompt is None
        frame = await answer(chat, project_dialog, "skip-once")
        update_dialog = frame["Dialog"]
        assert update_dialog is not None and update_dialog["Kind"] == "update"


async def test_update_check_skipped_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = _stub_update(monkeypatch)
    async with _open_chat(tmp_path, check_updates=False) as chat:
        await idle(chat)
        assert chat.frame()["Dialog"] is None
        assert not chat.dialogs
    assert called == []


async def test_update_prompt_shows_on_resumed_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_update(monkeypatch)
    session = new_session("m")
    session.messages = [
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": "reply"},
    ]
    async with _open_chat(tmp_path, resume_session=session) as chat:
        dialog = await _wait_for_update_dialog(chat)
        assert dialog["Inline"] is True


async def test_sending_message_dismisses_update_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_update(monkeypatch)
    requests: list[list[dict[str, Any]]] = []

    async def stream(messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, str]]:
        requests.append([dict(m) for m in messages])
        yield {"kind": "content", "chunk": "ok"}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await _wait_for_update_dialog(chat)
        frame = await submit(chat, "hello")
        assert frame["Dialog"] is None
        assert chat._update_prompt is None
    assert requests[0][-1] == {"role": "user", "content": "hello"}


@pytest.mark.parametrize("check_updates,expect_path", [(True, True), (False, False)])
def test_cli_chat_passes_update_check_file_from_config(
    tmp_path: Path, check_updates: bool, expect_path: bool
) -> None:
    config = tmp_path / "config.toml"
    cache = tmp_path / "update-check.json"
    config.write_text(
        f'check_updates = {"true" if check_updates else "false"}\nupdate_check_file = "{cache}"\n',
        encoding="utf-8",
    )
    with (
        patch("drove.tui.go_transport.binary_path", return_value=tmp_path / "drove-chat"),
        patch("drove.tui.go_transport.run_client") as run,
        patch("drove.cli.main.upgrade") as run_upgrade,
    ):
        result = CliRunner().invoke(cli_app, ["-c", str(config), "chat", "my-model"])
    assert result.exit_code == 0, result.output
    chat = run.call_args.args[0]
    expected = cache if expect_path else None
    assert chat._update_check_file == expected
    run_upgrade.assert_not_called()


def test_cli_chat_runs_upgrade_when_requested(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")

    def request_upgrade(chat: GoChat, _binary: Path) -> None:
        chat.upgrade_requested = True

    with (
        patch("drove.tui.go_transport.binary_path", return_value=tmp_path / "drove-chat"),
        patch("drove.tui.go_transport.run_client", side_effect=request_upgrade),
        patch("drove.cli.main.upgrade") as run_upgrade,
    ):
        result = CliRunner().invoke(cli_app, ["-c", str(config), "chat", "my-model"])
    assert result.exit_code == 0, result.output
    run_upgrade.assert_called_once_with()
