"""Private, local transport between the Drove agent and the Go chat terminal."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import termios
from contextlib import suppress
from pathlib import Path
from typing import Any

from drove.chat_binary import BuildUnavailable, bundled_client
from drove.chat_models import ChatModel
from drove.model_picker import ModelPicker
from drove.tui.go_client import PROTOCOL_VERSION, GoChat


class ClientError(Exception):
    """Fixed diagnostics for client startup, transport and protocol failures."""

    def __init__(self, message: str, *, next_step: str | None = None) -> None:
        super().__init__(message)
        self.next_step = next_step


def binary_path() -> Path:
    override = os.environ.get("DROVE_CHAT_BIN")
    binary = Path(override) if override is not None else Path.home() / ".local/bin/drove-chat"
    if binary.is_absolute() and binary.is_file() and os.access(binary, os.X_OK):
        return binary
    if override is not None:
        raise ClientError(
            "Set DROVE_CHAT_BIN to an absolute path to a trusted executable.",
            next_step="Unset DROVE_CHAT_BIN or build the client with `make build-go-chat`.",
        )
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ClientError(
            "Go chat requires an interactive terminal.",
            next_step="Run `drove chat` in a terminal, or use `drove chat -p TASK`.",
        )
    try:
        return bundled_client()
    except BuildUnavailable as exc:
        raise ClientError(str(exc), next_step=exc.next_step) from exc


async def _read(reader: asyncio.StreamReader) -> dict[str, Any]:
    line = await reader.readline()
    if not line:
        raise ClientError("Go chat disconnected unexpectedly.")
    action = json.loads(line)
    if not isinstance(action, dict) or not isinstance(action.get("Kind"), str):
        raise ClientError("Invalid Go chat client message.")
    if not isinstance(action.get("Value", ""), str):
        raise ClientError("Invalid Go chat client payload.")
    return action


async def _sender(chat: GoChat, writer: asyncio.StreamWriter) -> None:
    while not chat.closed.is_set():
        await chat.changed.wait()
        if chat.closed.is_set():
            break
        frame = chat.frame()
        writer.write(json.dumps(frame, separators=(",", ":")).encode() + b"\n")
        await writer.drain()
        # Coalesce deltas while the terminal catches up. The next frame is a
        # complete replacement of the changed suffix, even under back pressure.
        await asyncio.sleep(1 / 60)
    writer.write(json.dumps({"Version": PROTOCOL_VERSION, "Bye": True}).encode() + b"\n")
    await writer.drain()


async def _receiver(chat: GoChat, reader: asyncio.StreamReader) -> None:
    # Keep normal actions in order. Even quit must let a preceding /undo
    # start first, so that shutdown can wait for its filesystem restore.
    pending: asyncio.Queue[tuple[int, dict[str, Any]]] = asyncio.Queue(maxsize=64)
    checking_images = False

    async def receive() -> None:
        while not chat.closed.is_set():
            action = await _read(reader)
            kind = action["Kind"]
            if kind == "resize" or (checking_images and kind in {"stop", "quit", "answer"}):
                await chat.handle(action)
                if kind == "quit":
                    return
            else:
                await pending.put((chat.stop_count, action))
            await asyncio.sleep(0)

    async def dispatch() -> None:
        nonlocal checking_images
        while not chat.closed.is_set():
            stop_count, action = await pending.get()
            # Only these actions can await an image or catalog lookup.
            # Let cancellation and prompt decisions through during that wait.
            checking_images = action["Kind"] in {"paste", "submit", "resume"}
            try:
                await chat.handle(action, stop_count=stop_count)
            finally:
                checking_images = False
            if action["Kind"] == "quit":
                return
            # Start scheduled commands before interpreting the next key.
            await asyncio.sleep(0)

    tasks = (asyncio.create_task(receive()), asyncio.create_task(dispatch()))
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _drive(
    chat: GoChat,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    picker: ModelPicker | None,
) -> str | None:
    async with asyncio.timeout(8):
        hello = await _read(reader)
        if hello.get("Kind") != "ready" or hello.get("Value") != str(PROTOCOL_VERSION):
            raise ClientError("Incompatible Go chat client. Rebuild with make install-go-chat.")

    result: str | None = None

    def choose(value: str | None) -> None:
        nonlocal result
        result = value
        chat.exit()

    if picker is None:
        await chat.start()
    else:
        chat._open_dialog(picker, choose)
        chat.changed.set()

    sender = asyncio.create_task(_sender(chat, writer))
    receiver = asyncio.create_task(_receiver(chat, reader))
    timer = asyncio.create_task(chat.tick())
    tasks = (sender, receiver, timer)
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        await sender
        return result
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _shutdown(chat: GoChat) -> None:
    if not chat.closed.is_set() and not chat._quit_requested:
        await chat.action_quit()
    if chat.is_generating:
        # Keep the existing turn cleanup, including partial saves and waiting
        # for running tools. A client disconnect never authorizes or replays work.
        await chat.closed.wait()
    jobs = list(chat.jobs)
    for task in jobs:
        task.cancel()
    await asyncio.gather(*jobs, return_exceptions=True)


async def _run(chat: GoChat, binary: Path, picker: ModelPicker | None) -> str | None:
    parent, child = socket.socketpair()
    with parent, child:
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            in {
                "TERM",
                "COLORTERM",
                "LANG",
                "LC_ALL",
                "LC_CTYPE",
                "NO_COLOR",
                "TERM_PROGRAM",
                "PATH",
                "DISPLAY",
                "WAYLAND_DISPLAY",
                "XDG_RUNTIME_DIR",
                "XAUTHORITY",
            }
        }
        fd = child.fileno()
        proc = await asyncio.create_subprocess_exec(
            str(binary), "--fd", str(fd), pass_fds=(fd,), env=env
        )
        child.close()
        writer = None
        try:
            reader, writer = await asyncio.open_connection(sock=parent, limit=8 << 20)
            result = await _drive(chat, reader, writer, picker)
            if await asyncio.wait_for(proc.wait(), 5):
                raise ClientError("Go chat exited unsuccessfully.")
            return result
        finally:
            # Stop the agent immediately on EOF or protocol failure, before
            # allowing the terminal renderer time to restore its screen.
            if not chat.closed.is_set():
                await chat.action_quit()
            if writer is not None:
                writer.close()
            try:
                await asyncio.wait_for(proc.wait(), 2)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
            if proc.returncode is not None and proc.returncode < 0:
                # A killed renderer could not restore mouse, paste, cursor
                # or alternate-screen modes. termios alone cannot reset these.
                with suppress(OSError):
                    os.write(
                        sys.stdout.fileno(),
                        b"\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l"
                        b"\x1b[?2004l\x1b[?25h\x1b[?1049l\x1b[0m",
                    )
            await _shutdown(chat)


def run_client(chat: GoChat, binary: Path, picker: ModelPicker | None = None) -> str | None:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ClientError("Go chat requires an interactive terminal.")
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        return asyncio.run(_run(chat, binary, picker))
    except (OSError, ValueError, TimeoutError) as exc:
        raise ClientError("Could not communicate with Go chat. Check the client build.") from exc
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, saved)


def pick_model(binary: Path, models: list[ChatModel], theme: str) -> str | None:
    return run_client(
        GoChat("http://127.0.0.1", "", Path.cwd(), None, theme=theme), binary, ModelPicker(models)
    )
