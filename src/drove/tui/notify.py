"""Attention signals for long chat turns: the terminal bell or a desktop notification.

Desktop notifications run ``notify-send`` (Linux) or ``osascript`` (macOS) as an argument
list, never through a shell. The title and body are fixed strings chosen by drove, so
neither model output nor endpoint data reaches the command line (``osascript`` would
otherwise interpret it as AppleScript).
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from collections.abc import Callable
from typing import Literal

NOTIFY_TITLE = "drove chat"
NOTIFY_TIMEOUT_SECONDS = 5.0

NotifyEvent = Literal["done", "failed", "approval", "shell", "paused"]

NOTIFY_MESSAGES: dict[NotifyEvent, str] = {
    "done": "Reply finished.",
    "failed": "Reply failed.",
    "paused": "Reply paused after repeated tool calls.",
    "approval": "A tool is waiting for approval.",
    "shell": "The model needs the interactive shell.",
}


def system_notify_argv(
    message: str,
    *,
    platform: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> list[str] | None:
    """Return the desktop-notification command for *platform*, or None when unavailable.

    *message* must be one of the fixed ``NOTIFY_MESSAGES``: it is embedded in an
    AppleScript string on macOS.
    """
    platform = sys.platform if platform is None else platform
    if platform == "darwin":
        if (osascript := which("osascript")) is None:
            return None
        script = f'display notification "{message}" with title "{NOTIFY_TITLE}"'
        return [osascript, "-e", script]
    if platform.startswith("linux"):
        if (notify_send := which("notify-send")) is None:
            return None
        return [notify_send, "--app-name=drove", "--", NOTIFY_TITLE, message]
    return None


async def run_system_notify(argv: list[str]) -> bool:
    """Run a notification command without blocking; True when it exited cleanly."""
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return False
    try:
        return await asyncio.wait_for(process.wait(), NOTIFY_TIMEOUT_SECONDS) == 0
    except TimeoutError:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        await process.wait()
        return False
