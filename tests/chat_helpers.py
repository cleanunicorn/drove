"""Shared headless controller test harness for GoChat / ChatApp tests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from drove.tui.go_client import GoChat
from drove.tui.widgets import Message, ShellCommandEntry, ToolCallEntry


async def idle(chat: GoChat, *, timeout: float = 5.0) -> None:
    """Wait until all scheduled background jobs and active generation finish."""
    async with asyncio.timeout(timeout):
        while chat.jobs or chat.is_generating:
            jobs = list(chat.jobs)
            if jobs:
                await asyncio.gather(*jobs, return_exceptions=True)
                for task in jobs:
                    if not task.cancelled():
                        task.result()
            await asyncio.sleep(0)
    assert not chat.is_generating
    assert not any("Chat action failed" in e.get("Value", "") for e in chat.events)


async def until(condition: Callable[[], object], *, timeout: float = 5.0) -> None:
    """Poll an in-process condition until truthy."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


async def submit(chat: GoChat, text: str) -> dict[str, Any]:
    """Submit *text* through GoChat's input path, wait for idle, and return the frame."""
    await chat.handle({"Kind": "submit", "Value": text})
    await idle(chat)
    return chat.frame()


async def open_dialog(chat: GoChat, text: str, kind: str) -> dict[str, Any]:
    """Submit *text*, wait for a dialog of *kind*, and return its serialized payload."""
    await chat.handle({"Kind": "submit", "Value": text})
    await until(lambda: chat.dialogs)
    dialog = chat.frame()["Dialog"]
    assert dialog is not None and dialog["Kind"] == kind
    return dialog


async def answer(chat: GoChat, dialog: dict[str, Any], value: str, *values: str) -> dict[str, Any]:
    """Answer *dialog* with *value* (and optional *values*), wait for idle, return frame."""
    await chat.handle(
        {"Kind": "answer", "ID": dialog["ID"], "Value": value, "Values": list(values)}
    )
    await idle(chat)
    return chat.frame()


async def shutdown_chat(chat: GoChat) -> None:
    """Cancel any remaining jobs and close a test controller cleanly."""
    if chat._shell_run is not None:
        chat._shell_run.stop.set()
    chat.exit()
    jobs = list(chat.jobs)
    for task in jobs:
        task.cancel()
    await asyncio.gather(*jobs, return_exceptions=True)


def messages(chat: GoChat, role: str | None = None) -> list[Message]:
    """Return transcript Message items, optionally filtered by role."""
    items = [item for item in chat.items if isinstance(item, Message)]
    return items if role is None else [m for m in items if m.role == role]


def notes(chat: GoChat) -> list[str]:
    """Return all system-note message bodies in order."""
    return [m.source_text for m in messages(chat, "system-note")]


def tools(chat: GoChat) -> list[ToolCallEntry]:
    """Return all ToolCallEntry and ShellCommandEntry items in transcript order."""
    result: list[ToolCallEntry] = []
    for item in chat.items:
        if isinstance(item, ShellCommandEntry):
            result.append(item)
        else:
            result.extend(item.tools)
    return result


def toasts(frame: dict[str, Any]) -> list[str]:
    """Return toast event texts from a rendered frame."""
    return [e["Value"] for e in frame.get("Events", []) if e.get("Kind") == "toast"]
