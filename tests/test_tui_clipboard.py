"""Native OS clipboard delivery for ``drove chat``."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from drove.tui import GoChat
from drove.tui import clipboard as clipboard_module
from drove.tui.clipboard import run_system_clipboard, system_clipboard_commands
from tests.chat_helpers import idle, shutdown_chat


def test_macos_uses_pbcopy_when_present() -> None:
    which = {"pbcopy": "/usr/bin/pbcopy"}.get
    assert system_clipboard_commands(platform="darwin", which=which) == [["/usr/bin/pbcopy"]]


def test_macos_without_pbcopy_returns_empty() -> None:
    assert system_clipboard_commands(platform="darwin", which=lambda _: None) == []


def test_linux_orders_wayland_then_x11_then_wsl_tools() -> None:
    bins = {
        "wl-copy": "/usr/bin/wl-copy",
        "xclip": "/usr/bin/xclip",
        "xsel": "/usr/bin/xsel",
        "clip.exe": "/mnt/c/Windows/System32/clip.exe",
    }
    assert system_clipboard_commands(platform="linux", which=bins.get) == [
        ["/usr/bin/wl-copy"],
        ["/usr/bin/xclip", "-selection", "clipboard"],
        ["/usr/bin/xsel", "--clipboard", "--input"],
        ["/mnt/c/Windows/System32/clip.exe"],
    ]


def test_linux_skips_missing_clipboard_binaries() -> None:
    assert system_clipboard_commands(
        platform="linux",
        which={"xclip": "/usr/bin/xclip"}.get,
    ) == [["/usr/bin/xclip", "-selection", "clipboard"]]


def test_unknown_platform_returns_empty() -> None:
    assert system_clipboard_commands(platform="win32", which=lambda name: f"/bin/{name}") == []


async def test_run_system_clipboard_stops_at_first_successful_command(monkeypatch) -> None:
    calls: list[tuple[tuple[str, ...], bytes | None]] = []

    async def fake_exec(*argv: str, **kwargs):
        assert kwargs["stdin"] == asyncio.subprocess.PIPE
        assert kwargs["stdout"] == asyncio.subprocess.DEVNULL
        assert kwargs["stderr"] == asyncio.subprocess.DEVNULL

        async def communicate(data: bytes | None = None):
            calls.append((argv, data))
            return b"", b""

        return SimpleNamespace(
            returncode=0,
            communicate=communicate,
            kill=Mock(),
            wait=AsyncMock(return_value=0),
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    ok = await run_system_clipboard(
        "copied snippet ✓",
        [["/usr/bin/wl-copy"], ["/usr/bin/xclip", "-selection", "clipboard"]],
    )
    assert ok is True
    assert calls == [(("/usr/bin/wl-copy",), "copied snippet ✓".encode())]


async def test_run_system_clipboard_falls_back_when_wayland_unavailable(monkeypatch) -> None:
    attempted: list[tuple[str, ...]] = []

    async def fake_exec(*argv: str, **kwargs):
        attempted.append(argv)
        code = 1 if argv[0].endswith("wl-copy") else 0
        return SimpleNamespace(
            returncode=code,
            communicate=AsyncMock(return_value=(b"", b"")),
            kill=Mock(),
            wait=AsyncMock(return_value=code),
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    ok = await run_system_clipboard(
        "hello",
        [["/usr/bin/wl-copy"], ["/usr/bin/xclip", "-selection", "clipboard"]],
    )
    assert ok is True
    assert attempted == [
        ("/usr/bin/wl-copy",),
        ("/usr/bin/xclip", "-selection", "clipboard"),
    ]


async def test_run_system_clipboard_kills_timed_out_command_and_falls_back(monkeypatch) -> None:
    killed = Mock()
    waited = AsyncMock(return_value=-9)

    async def slow_communicate(data: bytes | None = None):
        await asyncio.sleep(10)
        return b"", b""

    async def fake_exec(*argv: str, **kwargs):
        if argv[0].endswith("wl-copy"):
            return SimpleNamespace(
                returncode=None,
                communicate=slow_communicate,
                kill=killed,
                wait=waited,
            )
        return SimpleNamespace(
            returncode=0,
            communicate=AsyncMock(return_value=(b"", b"")),
            kill=Mock(),
            wait=AsyncMock(return_value=0),
        )

    monkeypatch.setattr(clipboard_module, "CLIPBOARD_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    ok = await run_system_clipboard(
        "hello",
        [["/usr/bin/wl-copy"], ["/usr/bin/xclip", "-selection", "clipboard"]],
    )
    assert ok is True
    killed.assert_called_once_with()
    waited.assert_awaited_once()


async def test_run_system_clipboard_handles_oserror_and_cancellation(monkeypatch) -> None:
    async def broken_exec(*argv: str, **kwargs):
        raise OSError("missing binary")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", broken_exec)
    assert await run_system_clipboard("hello", [["/nope"]]) is False

    killed = Mock()
    waited = AsyncMock(return_value=-9)
    started = asyncio.Event()

    async def blocking_communicate(data: bytes | None = None):
        started.set()
        await asyncio.Event().wait()

    async def hanging_exec(*argv: str, **kwargs):
        return SimpleNamespace(
            returncode=None,
            communicate=blocking_communicate,
            kill=killed,
            wait=waited,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", hanging_exec)
    task = asyncio.create_task(run_system_clipboard("hello", [["/usr/bin/xclip"]]))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    killed.assert_called_once_with()
    waited.assert_awaited_once()


async def test_go_chat_copy_action_writes_to_system_clipboard(tmp_path: Path, monkeypatch) -> None:
    spawned = AsyncMock(return_value=True)
    monkeypatch.setattr("drove.tui.go_client.run_system_clipboard", spawned)
    monkeypatch.setattr(
        "drove.tui.go_client.system_clipboard_commands",
        lambda: [["/usr/bin/xclip", "-selection", "clipboard"]],
    )
    chat = GoChat("http://localhost:8080", "test-model", tmp_path, None)
    try:
        await chat.handle({"Kind": "copy", "Value": "hello terminal"})
        await idle(chat)
    finally:
        await shutdown_chat(chat)
    spawned.assert_awaited_once_with(
        "hello terminal",
        [["/usr/bin/xclip", "-selection", "clipboard"]],
    )


async def test_go_chat_copy_action_replaces_inflight_copy(tmp_path: Path, monkeypatch) -> None:
    started = asyncio.Event()
    cancelled = False
    completed: list[str] = []

    async def fake_copy(text: str, commands: list[list[str]]) -> bool:
        nonlocal cancelled
        if text == "first":
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled = True
                raise
        completed.append(text)
        return True

    monkeypatch.setattr("drove.tui.go_client.run_system_clipboard", fake_copy)
    monkeypatch.setattr(
        "drove.tui.go_client.system_clipboard_commands",
        lambda: [["/usr/bin/xclip", "-selection", "clipboard"]],
    )
    chat = GoChat("http://localhost:8080", "test-model", tmp_path, None)
    try:
        await chat.handle({"Kind": "copy", "Value": "first"})
        await asyncio.wait_for(started.wait(), 1)
        await chat.handle({"Kind": "copy", "Value": "second"})
        await idle(chat)
    finally:
        await shutdown_chat(chat)
    assert cancelled is True
    assert completed == ["second"]
