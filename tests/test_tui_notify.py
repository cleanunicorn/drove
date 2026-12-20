"""Long-turn attention signals: terminal bell and desktop notifications."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from drove.tui import notify as notify_module
from drove.tui.go_client import GoChat
from drove.tui.notify import NOTIFY_MESSAGES, run_system_notify, system_notify_argv
from tests.chat_helpers import answer, idle, messages, shutdown_chat, submit, until


class Clock:
    """Stand-in for ``drove.tui.time``: monotonic time the test advances by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr("drove.tui.time", fake)
    return fake


@asynccontextmanager
async def _open_chat(tmp_path: Path, **kwargs: Any) -> AsyncIterator[GoChat]:
    chat = GoChat("http://localhost:8080", "test-model", tmp_path, None, **kwargs)
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


def bells(frame: dict[str, Any]) -> int:
    return sum(1 for event in frame.get("Events", []) if event.get("Kind") == "bell")


def reply_after(clock: Clock, seconds: float, *, fail: bool = False):
    async def stream(messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, str]]:
        clock.now += seconds
        yield {"kind": "content", "chunk": "answer"}
        if fail:
            raise RuntimeError("backend went away")

    return stream


async def test_long_turn_rings_bell_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", reply_after(clock, 31))
        frame = await submit(chat, "go")
    assert bells(frame) == 1


async def test_short_turn_stays_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", reply_after(clock, 29))
        frame = await submit(chat, "go")
    assert bells(frame) == 0


async def test_threshold_is_configurable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    async with _open_chat(tmp_path, notify_after_seconds=5) as chat:
        monkeypatch.setattr(chat, "_stream_chat", reply_after(clock, 6))
        frame = await submit(chat, "go")
    assert bells(frame) == 1


async def test_off_disables_notifications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    async with _open_chat(tmp_path, notify="off") as chat:
        monkeypatch.setattr(chat, "_stream_chat", reply_after(clock, 600))
        frame = await submit(chat, "go")
    assert bells(frame) == 0


async def test_long_failed_turn_still_rings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", reply_after(clock, 31, fail=True))
        frame = await submit(chat, "go")
        assert messages(chat, "error")
    assert bells(frame) == 1


async def test_user_stop_does_not_ring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    streamed = asyncio.Event()

    async def stream(messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, str]]:
        clock.now += 120
        yield {"kind": "content", "chunk": "partial"}
        streamed.set()
        await asyncio.Event().wait()

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "go"})
        await asyncio.wait_for(streamed.wait(), 3)
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        frame = chat.frame()
        assert chat._history[-1].get("stopped") is True
    assert bells(frame) == 0


async def test_approval_wait_after_threshold_notifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    monkeypatch.chdir(tmp_path)
    requests: list[list[dict[str, Any]]] = []

    async def stream(messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append(messages)
        if len(requests) == 1:
            clock.now += 31
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "w1",
                "name": "write_file",
                "arguments": json.dumps({"path": "out.txt", "content": "x"}),
            }
        else:
            yield {"kind": "content", "chunk": "Skipped."}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "write it"})
        await until(lambda: chat.dialogs)
        approval_frame = chat.frame()
        dialog = approval_frame["Dialog"]
        assert dialog is not None and dialog["Kind"] == "approval"
        assert bells(approval_frame) == 1
        done_frame = await answer(chat, dialog, "deny-once")
    # One signal for the approval prompt, one when the long turn finished.
    assert bells(done_frame) == 1
    assert not (tmp_path / "out.txt").exists()


async def test_early_approval_wait_stays_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    monkeypatch.chdir(tmp_path)
    requests: list[list[dict[str, Any]]] = []

    async def stream(messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        requests.append(messages)
        if len(requests) == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "w1",
                "name": "write_file",
                "arguments": json.dumps({"path": "out.txt", "content": "x"}),
            }
        else:
            yield {"kind": "content", "chunk": "Skipped."}

    async with _open_chat(tmp_path) as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        await chat.handle({"Kind": "submit", "Value": "write it"})
        await until(lambda: chat.dialogs)
        approval_frame = chat.frame()
        dialog = approval_frame["Dialog"]
        assert dialog is not None and dialog["Kind"] == "approval"
        assert bells(approval_frame) == 0
        done_frame = await answer(chat, dialog, "deny-once")
    assert bells(done_frame) == 0


async def test_system_mode_sends_desktop_notification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    sent: list[list[str]] = []

    async def run(argv: list[str]) -> bool:
        sent.append(argv)
        return True

    monkeypatch.setattr("drove.tui.app.system_notify_argv", lambda message: ["notify", message])
    monkeypatch.setattr("drove.tui.app.run_system_notify", run)
    async with _open_chat(tmp_path, notify="system") as chat:
        monkeypatch.setattr(chat, "_stream_chat", reply_after(clock, 31))
        frame = await submit(chat, "go")
    assert sent == [["notify", NOTIFY_MESSAGES["done"]]]
    assert bells(frame) == 0


async def test_system_mode_without_tool_falls_back_to_bell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    run = AsyncMock()
    monkeypatch.setattr("drove.tui.app.system_notify_argv", lambda message: None)
    monkeypatch.setattr("drove.tui.app.run_system_notify", run)
    async with _open_chat(tmp_path, notify="system") as chat:
        monkeypatch.setattr(chat, "_stream_chat", reply_after(clock, 31))
        frame = await submit(chat, "go")
    run.assert_not_called()
    assert bells(frame) == 1


async def test_system_mode_failure_falls_back_to_bell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    async def run(argv: list[str]) -> bool:
        return False

    monkeypatch.setattr("drove.tui.app.system_notify_argv", lambda message: ["notify", message])
    monkeypatch.setattr("drove.tui.app.run_system_notify", run)
    async with _open_chat(tmp_path, notify="system") as chat:
        monkeypatch.setattr(chat, "_stream_chat", reply_after(clock, 31))
        frame = await submit(chat, "go")
    assert bells(frame) == 1


# ── Command construction ───────────────────────────────────────────────────────


def which_all(name: str) -> str:
    return f"/usr/bin/{name}"


def test_linux_argv_uses_notify_send_with_end_of_options() -> None:
    argv = system_notify_argv("Reply finished.", platform="linux", which=which_all)
    assert argv == [
        "/usr/bin/notify-send",
        "--app-name=drove",
        "--",
        "drove chat",
        "Reply finished.",
    ]


def test_macos_argv_uses_osascript_display_notification() -> None:
    argv = system_notify_argv("Reply finished.", platform="darwin", which=which_all)
    assert argv == [
        "/usr/bin/osascript",
        "-e",
        'display notification "Reply finished." with title "drove chat"',
    ]


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_missing_tool_yields_no_command(platform: str) -> None:
    assert system_notify_argv("x", platform=platform, which=lambda name: None) is None


def test_unsupported_platform_yields_no_command() -> None:
    assert system_notify_argv("x", platform="win32", which=which_all) is None


def test_messages_are_safe_inside_applescript_strings() -> None:
    for message in NOTIFY_MESSAGES.values():
        assert '"' not in message and "\\" not in message
        assert not message.startswith("-")


# ── Subprocess runner ──────────────────────────────────────────────────────────


def fake_process(returncode: int | None = 0, *, hang: bool = False) -> SimpleNamespace:
    """A process stub whose ``wait`` returns *returncode*, or blocks until killed."""
    killed = asyncio.Event()

    async def wait() -> int | None:
        if hang:
            await killed.wait()
        return process.returncode

    def kill() -> None:
        process.returncode = -9
        killed.set()

    process = SimpleNamespace(
        returncode=None if hang else returncode, wait=wait, kill=Mock(side_effect=kill)
    )
    return process


async def test_run_system_notify_passes_argument_list(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[str, ...], dict[str, Any]]] = []

    async def create(*argv: str, **kwargs: Any) -> SimpleNamespace:
        calls.append((argv, kwargs))
        return fake_process(0)

    monkeypatch.setattr(notify_module.asyncio, "create_subprocess_exec", create)
    assert await run_system_notify(["/usr/bin/notify-send", "--", "t", "m"]) is True
    [(argv, kwargs)] = calls
    assert argv == ("/usr/bin/notify-send", "--", "t", "m")
    assert "shell" not in kwargs
    assert kwargs["stdout"] == asyncio.subprocess.DEVNULL


async def test_run_system_notify_reports_failure_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    async def create(*argv: str, **kwargs: Any) -> SimpleNamespace:
        return fake_process(1)

    monkeypatch.setattr(notify_module.asyncio, "create_subprocess_exec", create)
    assert await run_system_notify(["notify"]) is False


async def test_run_system_notify_reports_launch_error(monkeypatch: pytest.MonkeyPatch) -> None:
    async def create(*argv: str, **kwargs: Any) -> SimpleNamespace:
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr(notify_module.asyncio, "create_subprocess_exec", create)
    assert await run_system_notify(["missing"]) is False


async def test_run_system_notify_kills_a_hung_command(monkeypatch: pytest.MonkeyPatch) -> None:
    process = fake_process(hang=True)

    async def create(*argv: str, **kwargs: Any) -> SimpleNamespace:
        return process

    monkeypatch.setattr(notify_module.asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(notify_module, "NOTIFY_TIMEOUT_SECONDS", 0.01)
    assert await run_system_notify(["notify"]) is False
    process.kill.assert_called_once_with()
