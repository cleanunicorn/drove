"""Tests for the drove chat startup update prompt and CLI upgrade handoff."""

from __future__ import annotations

import asyncio
import tomllib
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from drove.cli.main import app as cli_app
from drove.project_context import ProjectContext, discover_project_context
from drove.sessions import new_session
from drove.tui import ChatApp, ChatInput, UpdatePrompt
from drove.tui.approval import ProjectContextPrompt
from drove.update_check import UpdateInfo

_UPDATE = UpdateInfo(current_version="0.33.1", latest_version="0.34.0")


def _app(tmp_path: Path, *, config_path: Path | None = None, **kwargs) -> ChatApp:
    return ChatApp(
        "http://localhost:8080",
        "m",
        tmp_path / "sessions",
        config_path,
        update_check_file=tmp_path / "update-check.json",
        **kwargs,
    )


def _stub_update(monkeypatch: pytest.MonkeyPatch, info: UpdateInfo | None = _UPDATE) -> list[Path]:
    called: list[Path] = []

    async def fake_check(cache_path: Path) -> UpdateInfo | None:
        called.append(cache_path)
        return info

    monkeypatch.setattr("drove.tui.check_for_update", fake_check)
    return called


async def _wait_for_update_prompt(app: ChatApp, pilot) -> UpdatePrompt:
    async with asyncio.timeout(3):
        while not app.query(UpdatePrompt):
            await pilot.pause()
    return app.query_one(UpdatePrompt)


async def test_upgrade_choice_exits_chat_with_upgrade_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_update(monkeypatch)
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        prompt = await _wait_for_update_prompt(app, pilot)
        assert app.focused is prompt
        await pilot.press("y")
        await pilot.pause()
    assert app.upgrade_requested is True


@pytest.mark.parametrize("key", ["n", "escape"])
async def test_later_dismisses_prompt_and_restores_input_focus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    _stub_update(monkeypatch)
    app = _app(tmp_path)
    async with app.run_test() as pilot:
        prompt = await _wait_for_update_prompt(app, pilot)
        assert app.focused is prompt
        await pilot.press(key)
        await pilot.pause()
        assert not app.query(UpdatePrompt)
        assert isinstance(app.focused, ChatInput)
    assert app.upgrade_requested is False


async def test_disable_choice_persists_check_updates_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_update(monkeypatch)
    config = tmp_path / "config.toml"
    config.write_text('tui_theme = "textual-dark"\n', encoding="utf-8")
    app = _app(tmp_path, config_path=config)
    async with app.run_test() as pilot:
        await _wait_for_update_prompt(app, pilot)
        await pilot.press("x")
        await pilot.pause()
        assert not app.query(UpdatePrompt)
    saved = tomllib.loads(config.read_text(encoding="utf-8"))
    assert saved["check_updates"] is False
    assert app.upgrade_requested is False


async def test_update_prompt_waits_for_project_context_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_update(monkeypatch)
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "AGENTS.md").write_text("Use make test.", encoding="utf-8")
    context: ProjectContext = discover_project_context(root, today=date(2026, 12, 11))

    app = _app(tmp_path, project_context=context)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.query(ProjectContextPrompt)
        assert not app.query(UpdatePrompt)
        await pilot.press("n")
        prompt = await _wait_for_update_prompt(app, pilot)
        assert app.focused is prompt


async def test_update_check_skipped_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = _stub_update(monkeypatch)
    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app.query(UpdatePrompt)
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
    app = _app(tmp_path, resume_session=session)
    async with app.run_test() as pilot:
        prompt = await _wait_for_update_prompt(app, pilot)
        assert app.focused is prompt


async def test_sending_message_dismisses_update_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_update(monkeypatch)
    app = _app(tmp_path)
    requests: list[list[dict]] = []

    async def stream(messages):
        requests.append([dict(m) for m in messages])
        yield {"kind": "content", "chunk": "ok"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test() as pilot:
        await _wait_for_update_prompt(app, pilot)
        field = app.query_one(ChatInput)
        field.focus()
        field.load_text("hello")
        await pilot.press("enter")
        async with asyncio.timeout(3):
            while not requests or app.is_generating:
                await pilot.pause()
        assert not app.query(UpdatePrompt)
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
    with patch("drove.tui.ChatApp") as chat, patch("drove.cli.main.upgrade") as run_upgrade:
        chat.return_value.upgrade_requested = False
        result = CliRunner().invoke(
            cli_app, ["-c", str(config), "chat", "--ui", "python", "my-model"]
        )
    assert result.exit_code == 0, result.output
    expected = cache if expect_path else None
    assert chat.call_args.kwargs["update_check_file"] == expected
    run_upgrade.assert_not_called()


def test_cli_chat_runs_upgrade_when_requested(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")
    with patch("drove.tui.ChatApp") as chat, patch("drove.cli.main.upgrade") as run_upgrade:
        chat.return_value.upgrade_requested = True
        result = CliRunner().invoke(
            cli_app, ["-c", str(config), "chat", "--ui", "python", "my-model"]
        )
    assert result.exit_code == 0, result.output
    run_upgrade.assert_called_once_with()
