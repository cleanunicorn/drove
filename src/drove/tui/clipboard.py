"""Native OS clipboard helpers paired with Textual's OSC52 terminal clipboard.

Terminals without OSC52 write support (such as macOS Terminal, VTE-based Linux
terminals, or unconfigured ``tmux``/``screen`` sessions) drop Textual's escape
sequence. Writing to a local clipboard utility when available ensures local
copies land in the system clipboard, while OSC52 continues serving SSH and
browser terminals.

Commands run directly via ``create_subprocess_exec`` with text piped on stdin and
``stdout``/``stderr`` attached to ``DEVNULL`` so background selection owners
(``xclip``, ``wl-copy``, ``xsel``) never hold pipe descriptors open.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from collections.abc import Callable, Sequence

CLIPBOARD_TIMEOUT_SECONDS = 2.0

_LINUX_CLIPBOARD_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("wl-copy",),
    ("xclip", "-selection", "clipboard"),
    ("xsel", "--clipboard", "--input"),
    ("clip.exe",),
)


def system_clipboard_commands(
    *,
    platform: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> list[list[str]]:
    """Return available native clipboard commands for *platform* in priority order."""
    platform = sys.platform if platform is None else platform
    if platform == "darwin":
        pbcopy = which("pbcopy")
        return [[pbcopy]] if pbcopy is not None else []
    if platform.startswith("linux"):
        commands: list[list[str]] = []
        for candidate in _LINUX_CLIPBOARD_CANDIDATES:
            binary = which(candidate[0])
            if binary is not None:
                commands.append([binary, *candidate[1:]])
        return commands
    return []


async def _kill_process(process: asyncio.subprocess.Process) -> None:
    try:
        process.kill()
    except ProcessLookupError:
        pass
    await process.wait()


async def run_system_clipboard(text: str, commands: Sequence[Sequence[str]]) -> bool:
    """Pipe *text* to the first clipboard command in *commands* that exits cleanly."""
    payload = text.encode("utf-8")
    for argv in commands:
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError:
            continue
        try:
            await asyncio.wait_for(process.communicate(payload), CLIPBOARD_TIMEOUT_SECONDS)
        except TimeoutError:
            await _kill_process(process)
            continue
        except asyncio.CancelledError:
            await _kill_process(process)
            raise
        if process.returncode == 0:
            return True
    return False
