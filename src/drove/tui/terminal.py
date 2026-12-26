"""A conversation's opt-in Bash session. The PTY is exclusively for the human."""

from __future__ import annotations

import asyncio
import codecs
import json
import os
import re
import secrets
import select
import signal
import socket
import subprocess
import sys
import tempfile
import termios
import tty
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from drove.tool_policy import Access, normalize_command
from drove.tools import (
    TOOL_DEFINITIONS,
    ToolFailure,
    _AnsiStripper,
    _BoundedHeadTail,
    _clamp_timeout,
)
from drove.tui.approval import InlineToolApproval

# A separate interpreter can safely acquire a controlling tty even when chat
# has worker threads (no fork-with-preexec_fn in the controller).
_LAUNCH = """
import os, sys
os.login_tty(0)
fd = int(sys.argv[1])
if fd != 9:
    os.dup2(fd, 9)
    os.close(fd)
# Without history, the model cannot list what the user typed.
os.execv('/bin/bash', ['bash', '--noprofile', '--norc', '+o', 'history', '-i'])
"""

# Bash reads approved commands from a separate socket at the top-level prompt.
# Never type an agent command into a potentially unfinished password prompt.
# Only a reuse command has stdout/stderr routed back to the controller. Even
# late output from a private job stays on the PTY, never in the tool result.
#
# While the user has the shell, Bash reports each main prompt (> or <) with a number
# and waits for that number, which the controller sends once it has looked for text
# typed ahead. Ctrl+C can leave an answer unread, so Bash skips other numbers.
#
# To take the shell back, the controller types Ctrl+] there. Bash answers (?)
# whether the line is empty, and only then does the controller press Enter. A
# continuation prompt or a half-typed command is left as it is.
_PROMPT = r"""
__drove_last=$?
if [[ $__drove_mode == private && -n ${__drove_cmd-} ]]; then
    # Ctrl+C made Bash jump from the private eval below to this new prompt,
    # before it could report a status. Bash 3 sets 1 instead of 130.
    builtin printf '%s!%03d' "$__drove_id" "$((__drove_last ? __drove_last : 130))" >&9
    unset __drove_cmd
fi
if [[ -z $__drove_mode ]]; then
    export -n PROMPT_COMMAND PS1 INPUTRC HISTFILE
    set -o emacs
    bind 'set bell-style none'
    for __drove_mode in emacs vi-insert vi-command; do
        bind -m "$__drove_mode" -x '"\C-]": __drove_probe'
    done
    __drove_probe() {
        if [[ -n ${READLINE_LINE-} || -n $__drove_more ]]; then
            builtin printf '%s?001' "$__drove_id" >&9
        else
            __drove_mode=return
            builtin printf '%s?%03d' "$__drove_id" "$((BASH_VERSINFO < 4 ? 2 : 0))" >&9
        fi
    }
    PS2='${__drove_none[__drove_more=1]-}> '
    __drove_mode=ready
fi
while [[ $__drove_mode != private ]]; do
    if [[ $__drove_mode == return ]]; then
        builtin printf '%s:%03d' "$__drove_id" "$__drove_rc" >&9
    fi
    __drove_id=
    while ((${#__drove_id} < 32)); do  # Skip the answer to a prompt that Ctrl+C interrupted.
        IFS= builtin read -r -u 9 -d '' __drove_id || exit
    done
    IFS= builtin read -r -u 9 -d '' __drove_out || exit
    IFS= builtin read -r -u 9 -d '' __drove_cmd || exit
    __drove_rc=130
    if [[ -z $__drove_out ]]; then
        __drove_mode=private
        set -m
        builtin eval -- "$__drove_cmd" 9>&-
        __drove_rc=$?
        # Record the requested status before the user can run more commands
        # or exit Bash with a different status. This does not release the PTY.
        builtin printf '%s!%03d' "$__drove_id" "$__drove_rc" >&9
    else
        # A Bash job completion notice can include a private command line.
        set +m +b
        builtin eval -- "$__drove_cmd" </dev/null >| "$__drove_out" 2>&1 9>&-
        __drove_rc=$?
        __drove_mode=return
    fi
    unset __drove_cmd
done
unset __drove_cmd  # Ctrl+Z ends the loop early. A suspended command has no result yet.
__drove_more=
__drove_rc='>'
if ((BASH_VERSINFO < 4)) || [[ -o vi ]]; then
    __drove_rc='<'  # The controller cannot follow what is typed here (see _edit).
fi
__drove_n=$(((${__drove_n:-0} + 1) % 1000))
builtin printf '%s%s%03d' "$__drove_id" "$__drove_rc" "$__drove_n" >&9
__drove_out=
while [[ $__drove_out != "$__drove_n" ]]; do
    IFS= builtin read -r -u 9 -d '' __drove_out || break
done
"""

_BANNER = (
    b"\r\nDrove private terminal | Type only into trusted prompts.\r\n"
    b"Press Ctrl+] to return to chat at any time. Programs keep running.\r\n"
    b"Type exit to close. Run sudo -k first to clear cached access.\r\n"
)
_HUNG_UP = (EOFError, ConnectionResetError)
_RESUMED = b"\r\nBack in the private terminal | Ctrl+] returns to chat.\r\n"

# Ctrl+] from a plain terminal, the Kitty keyboard protocol or modifyOtherKeys.
# A program in the shell can turn on either of the last two for every key.
_RETURN_KEY = re.compile(
    rb"\x1d"
    rb"|\x1b\[(?:93(?::\d*){0,2}|\d+:\d*:93);(\d{1,3})(?::[12])?(?:;[\d:]*)?u"
    rb"|\x1b\[27;(\d{1,3});93~"
)
_CTRL, _LOCKS = 4, 64 | 128  # Caps Lock and Num Lock can be on.
_KEY_PREFIX = re.compile(rb"\x1b(?:\[[\d;:]*)?\Z")
# A lone Escape must reach a program such as Vim before the next key is typed.
# The cost: Ctrl+] is missed if a connection splits it here for longer than this.
_ESCAPE_WAIT = 0.02
_INPUT_PARTIAL_LIMIT = 128
# Keys that only edit the line at Bash's main prompt, by what they do to it.
_LINE_KEY = re.compile(
    rb"(?P<text>[ -~\xc0-\xff])|(?P<erase>[\x08\x7f])|(?P<word>\x17)|(?P<all>\x15)"
    # The rest of a character, Ctrl+E and Ctrl+L.
    rb"|(?P<rest>[\x80-\xbf])|(?P<same>[\x05\x0c])"
    rb"|(?P<paste>\x1b\[200~)|(?P<pasted>\x1b\[201~)"
    # Moving the cursor and Ctrl+K. These do nothing to an empty line, and there is no
    # history to recall. Ctrl+Left and Delete are missing, as Bash 4 inserts a part of them.
    rb"|(?P<other>[\x01\x02\x06\x0b]|\x1b[\[O][A-DFH])"
)

# Until typing stops, accept only Ctrl+] and terminal replies, never a whole
# read just because it starts with Escape. A read may contain several events.
_SETTLE = 0.6
_PASTE_START, _PASTE_END = b"\x1b[200~", b"\x1b[201~"
_GUARDED_INPUT = re.compile(
    # Cursor position, device attributes, mode and keyboard reports, status,
    # window size, and foreground/background/cursor colors.
    rb"(?P<reply>\x1b\[(?:\??\d+;\d+R|[?>][\d;]*c|\?\d+;\d+\$y|\?\d+u|0n|[468];\d+;\d+t)"
    rb"|\x1b\]1[012];rgb:[\da-fA-F/]+(?:\x07|\x1b\\))"
    rb"|\x1d|\x1b\[[0-?]*[ -/]*[@-~]"
    rb"|(?P<partial>\x1b(?:\[[0-?]*[ -/]*|\][\d;:rgb/a-fA-F]*\x1b?)?\Z)"
)

_MODE = re.compile(rb"\x1b(?:\[([?>=<!]?)([\d;]*)([a-zA-Z]| q)|([=>c]))")
_MODE_PARTIAL = re.compile(rb"\x1b(?:\[[?>=<!]?[\d;]* ?)?")
_MODE_PARTIAL_LIMIT = 64
_ALTERNATE = (47, 1047, 1049)
_ON_BY_DEFAULT = (7, 25)  # Line wrap and a visible cursor.
_SYNCHRONIZED = 2026
_TRACKED = {
    *(1, 5, 6, 9, 66, 69, 1000, 1002, 1003, 1004, 1005, 1006, 1015, 1016, 2004, 2031, 2048),
    *(7727, _SYNCHRONIZED, *_ALTERNATE, *_ON_BY_DEFAULT),
}

# Output that arrived while the user was in chat. Replaying a mode change would
# apply it twice, and a query's reply would be typed into the program.
_MISSED_LIMIT = 262144
# The limits keep the search linear on crafted output.
_SCREEN_SWITCH = re.compile(rb"\x1b\[\?(?:[\d;]{0,32};)?(?:47|1047|1049)(?:;[\d;]{0,32})?([hl])")
# A string such as a title or an image runs to its end mark. If a program died before
# writing that, it ends where the next sequence or line starts. tmux doubles each ESC.
_ESCAPE = re.compile(
    rb"\x1b(?:\[[0-?]*[ -/]*[@-~]"
    rb"|(?P<string>[\]PX^_k](?:[^\x07\x1b]|\x1b\x1b)*+)(?P<end>\x07|\x1b\\)?"
    rb"|[ -/]*[0-Z\\^-~])"
)
_STRING_LINE = re.compile(rb"\x1b[\]PX^_k](?:[^\x1b\n]|\x1b\x1b)*+")
_REPLAYABLE = re.compile(rb"\x1b(?:[78]|\[[\d;:]*[@-HJ-MPXdfmrsu])")
# What could still act as a command: an Escape that would join with later text, and the
# 8-bit controls, which are a sequence start in two bytes of UTF-8.
_STRAY_ESCAPE = re.compile(rb"\x1b(?!%s)" % _REPLAYABLE.pattern.removeprefix(rb"\x1b"))
_CONTROL_CHARACTER = re.compile(rb"(?<!\xc2)\xc2++[\x80-\x9f]+")
# A sequence or character at the end of a read that the next one completes.
_UNFINISHED = re.compile(rb"\x1b(?:[ -/]+|\[[0-?]*[ -/]*|[\]PX^_k][^\x07\x1b\n]*)?\Z")
_UNFINISHED_CHARACTER = re.compile(
    rb"(?:[\xc2-\xf4]|[\xe0-\xf4][\x80-\xbf]|[\xf0-\xf4][\x80-\xbf]{2})\Z"
)
_UNFINISHED_LIMIT = 256
_WHOLE_SCREEN = b"\x1b7\x1b[r\x1b8"  # Setting the scroll region also moves the cursor.


@contextmanager
def nonblocking(*fds: int) -> Iterator[None]:
    # stdin and stdout may share an open file description.
    blocking = [fd for fd in set(fds) if os.get_blocking(fd)]
    try:
        for fd in blocking:
            os.set_blocking(fd, False)
        yield
    finally:
        for fd in blocking:
            os.set_blocking(fd, True)


async def _read(fd: int) -> bytes:
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    loop.add_reader(fd, ready.set)
    try:
        while True:
            await ready.wait()
            ready.clear()
            try:
                data = os.read(fd, 16384)
            except BlockingIOError:
                continue
            if not data:
                raise EOFError
            return data
    finally:
        loop.remove_reader(fd)


async def _write(fd: int, pending: bytearray) -> None:
    """Wait for space without reading another chunk or losing a partial write."""
    loop = asyncio.get_running_loop()
    while pending:
        try:
            written = os.write(fd, pending)
            if not written:
                raise EOFError
            del pending[:written]
        except BlockingIOError:
            ready = asyncio.Event()
            loop.add_writer(fd, ready.set)
            try:
                await ready.wait()
            finally:
                loop.remove_writer(fd)


def _edit(line: bytes, typed: bytes) -> bytes | None:
    """The line at Bash's prompt after *typed*, or None once that cannot be told.

    Words are kept as x's, so nothing the user types in the shell is stored. A final [
    stands for an open paste.
    """
    shape = bytearray(line)
    end = 0
    while end < len(typed):
        key = _LINE_KEY.match(typed, end)
        if key is None:
            return None  # It can run the line or start something, such as completion.
        end = key.end()
        pasting = shape.endswith(b"[")
        if pasting and key.lastgroup not in ("text", "rest", "pasted"):
            return None  # Bash inserts even a control character from a paste.
        match key.lastgroup:
            case "other" if shape:
                return None  # The next key can edit the middle of the line.
            case "text":
                shape.insert(len(shape) - pasting, ord(" " if key[0] == b" " else "x"))
            case "paste":
                shape += b"["
            case "pasted" if not pasting:
                return None
            case "pasted":
                del shape[-1:]
            case "erase":
                del shape[-1:]
            case "word":
                del shape[shape.rstrip(b" ").rfind(b" ") + 1 :]
            case "all":
                shape.clear()
    return bytes(shape)


def _cut_off(data: bytes) -> tuple[bytes, bytes]:
    """Split *data* where its last sequence or character starts, if that is incomplete."""
    escape = data.rfind(b"\x1b")
    found = _UNFINISHED.match(data, escape) if escape >= 0 else None
    found = found or _UNFINISHED_CHARACTER.search(data, max(0, len(data) - 3))
    if found is None:
        return data, b""
    cut = found[0]
    if len(cut) > _UNFINISHED_LIMIT:
        cut = cut[:2]  # An image or a long link. Its start is enough to skip the rest.
    return data[: found.start()], cut


def _return_key(data: bytes) -> int | None:
    """Where Ctrl+] starts in *data*, if it was pressed."""
    for match in _RETURN_KEY.finditer(data):
        modifiers = int(match[1] or match[2] or _CTRL + 1) - 1
        if modifiers & ~_LOCKS == _CTRL:
            return match.start()
    return None


class _HandoffGuard:
    """Discard input meant for chat, including a paste spanning a long pause."""

    def __init__(self, now: float) -> None:
        self.until = now + _SETTLE
        self.pasting = False
        self.partial = b""

    def filter(self, data: bytes, now: float) -> bytes:
        held, self.partial = self.partial, b""
        if now >= self.until and not self.pasting:
            # An Escape from before the pause is not part of later text.
            if held in (b"", b"\x1b") or not _GUARDED_INPUT.match(held + data):
                return data
        data = held + data
        accepted = bytearray()
        for token in _GUARDED_INPUT.finditer(data):
            if token["partial"]:
                # Only a short escape sequence can be incomplete. Never store paste text.
                if len(token[0]) <= _INPUT_PARTIAL_LIMIT:
                    self.partial = token[0]
            elif token[0] == _PASTE_END:
                self.pasting = False
            elif token[0] == _PASTE_START:
                self.pasting = True
            elif not self.pasting and (token["reply"] or _return_key(token[0]) is not None):
                accepted.extend(token[0])
        if len(accepted) != len(data):
            self.until = now + _SETTLE
        return bytes(accepted)


async def _read_until_return(
    stdin: int, forward: Callable[[bytes], None] | None = None, *, settle: bool = False
) -> None:
    """Consume Ctrl+] even across reads. With no recipient, just wait for the key."""
    loop = asyncio.get_running_loop()
    guard = _HandoffGuard(loop.time()) if settle else None
    prefix = b""
    while True:
        if prefix and forward is not None:
            try:
                async with asyncio.timeout(_ESCAPE_WAIT if prefix == b"\x1b" else 1.0):
                    data = await _read(stdin)
            except TimeoutError:
                forward(prefix)
                prefix = b""
                continue
        else:
            data = await _read(stdin)
        if guard is not None:
            data = guard.filter(data, loop.time())
        data = prefix + data
        key = _return_key(data)
        prefix = b""
        if key is not None:
            data = data[:key]
        elif match := _KEY_PREFIX.search(data, max(0, len(data) - _INPUT_PARTIAL_LIMIT)):
            # Keep possible Kitty/modifyOtherKeys bytes out of the PTY until
            # the final byte identifies the key or the wait expires.
            prefix = match[0]
            data = data[: match.start()]
        if data and forward is not None:
            forward(data)
        if key is not None:
            return


def _main_screen(missed: bytes, alternate: bool) -> bytes:
    """Drop what full-screen programs drew. *alternate* tells whether one was open at the start."""
    kept = []
    start = 0
    for switch in _SCREEN_SWITCH.finditer(missed):
        if not alternate:
            kept.append(missed[start : switch.start()])
        alternate = switch[1] == b"h"
        start = switch.end()
    return b"".join([*kept, b"" if alternate else missed[start:]])


def _replay(missed: bytes) -> bytes:
    """Keep the text, colors and cursor movement of *missed*, and nothing else."""

    def keep(match: re.Match[bytes]) -> bytes:
        return match[0] if _REPLAYABLE.fullmatch(match[0]) else b""

    def resume(match: re.Match[bytes]) -> bytes:
        if match["string"] and not match["end"]:
            _, line_break, rest = match["string"].partition(b"\n")
            return line_break + _ESCAPE.sub(keep, _STRING_LINE.sub(b"", rest))
        return keep(match)

    text = _ESCAPE.sub(resume, missed).translate(None, b"\x05\x07\x0e\x0f")
    # Last, as removing anything can bring the parts of another sequence together.
    return _CONTROL_CHARACTER.sub(b"", _STRAY_ESCAPE.sub(b"", text))


class _TerminalModes:
    """Modes that programs in the shell have set on the user's terminal.

    Chat needs the terminal's defaults back when the user leaves a full-screen
    program, and the program needs its own modes again when the user returns.
    """

    def __init__(self) -> None:
        self._partial = b""
        self._clear()

    def _clear(self) -> None:
        self._changed: dict[int, bool] = {}
        # Kitty keyboard flags: the base value, then one per push. Each screen has its own.
        self._keyboard: dict[bool, list[int]] = {False: [0], True: [0]}
        self._other_keys = self._region = self._cursor = b""
        self._keypad = False

    @property
    def alternate(self) -> bool:
        return any(mode in self._changed for mode in _ALTERNATE)

    def region(self) -> bytes:
        return b"\x1b7\x1b[%sr\x1b8" % self._region if self._region else b""

    def resized(self) -> None:
        """Forget a scroll region measured in the old size. Programs set it again."""
        self._region = b""

    def feed(self, data: bytes) -> None:
        data = self._partial + data
        end = 0
        for match in _MODE.finditer(data):
            end = match.end()
            prefix, args, final, short = match.groups()
            self._apply(b"\x1b" + short if short else prefix + final, args or b"")
        start = data.rfind(b"\x1b", end)
        held = data[start:] if start >= 0 else b""
        fits = len(held) <= _MODE_PARTIAL_LIMIT and _MODE_PARTIAL.fullmatch(held)
        self._partial = held if fits else b""

    def _apply(self, kind: bytes, args: bytes) -> None:
        numbers = [int(arg[:9] or 0) for arg in args.split(b";")]
        flags = self._keyboard[self.alternate]
        match kind:
            case b"?h" | b"?l":
                for mode in numbers:
                    self._changed.pop(mode, None)
                    if mode in _TRACKED and (kind == b"?h") != (mode in _ON_BY_DEFAULT):
                        self._changed[mode] = kind == b"?h"
            case b">u":
                flags.append(numbers[0])
                del flags[1:-32]
            case b"<u":
                count = numbers[0] or 1
                flags[:] = flags[:-count] or [0]
            case b"=u":
                how = numbers[1] if len(numbers) > 1 else 1
                new = numbers[0]
                flags[-1] = {2: flags[-1] | new, 3: flags[-1] & ~new}.get(how, new)
            case b">m" | b">n" if numbers[0] in (0, 4):
                on = kind == b">m" and len(numbers) > 1 and numbers[1]
                self._other_keys = args if on else b""
            case b"r":
                self._region = args
            case b" q":
                self._cursor = args if numbers[0] else b""
            case b"\x1b=" | b"\x1b>":
                self._keypad = kind == b"\x1b="
            case b"!p":
                for mode in (1, 6, 25):
                    self._changed.pop(mode, None)
                self._region, self._keypad = b"", False
            case b"\x1bc":
                self._clear()

    def undo(self) -> bytes:
        """Return the terminal to its defaults, on the main screen."""

        def keyboard(flags: list[int]) -> bytes:
            pop = b"\x1b[<%du" % (len(flags) - 1) if len(flags) > 1 else b""
            return pop + (b"\x1b[=0;1u" if flags[0] else b"")

        def switch(modes: list[int]) -> bytes:
            return b"".join(
                b"\x1b[?%d%c" % (mode, b"l" if self._changed[mode] else b"h") for mode in modes
            )

        screen = [mode for mode in self._changed if mode in _ALTERNATE]
        return b"".join(
            [
                keyboard(self._keyboard[True]) if screen else b"",
                b"\x1b[>4;0m" if self._other_keys else b"",
                _WHOLE_SCREEN if self._region else b"",
                b"\x1b>" if self._keypad else b"",
                b"\x1b[0 q" if self._cursor else b"",
                switch([mode for mode in self._changed if mode not in _ALTERNATE]),
                b"\x1b[m\x1b(B\x0f",
                switch(screen),
                keyboard(self._keyboard[False]),
            ]
        )

    def redo(self) -> bytes:
        """Set the modes again on a terminal at its defaults."""

        def keyboard(flags: list[int]) -> bytes:
            base = b"\x1b[=%d;1u" % flags[0] if flags[0] else b""
            return base + b"".join(b"\x1b[>%du" % pushed for pushed in flags[1:])

        def switch(modes: list[int]) -> bytes:
            return b"".join(
                b"\x1b[?%d%c" % (mode, b"h" if self._changed[mode] else b"l") for mode in modes
            )

        screen = [mode for mode in self._changed if mode in _ALTERNATE]
        # A program caught inside a synchronized update repaints outside one.
        others = [m for m in self._changed if m not in (*_ALTERNATE, _SYNCHRONIZED)]
        return b"".join(
            [
                keyboard(self._keyboard[False]),
                switch(screen),
                keyboard(self._keyboard[True]) if screen else b"",
                switch(others),
                b"\x1b[>%sm" % self._other_keys if self._other_keys else b"",
                self.region(),
                b"\x1b=" if self._keypad else b"",
                b"\x1b[%s q" % self._cursor if self._cursor else b"",
            ]
        )


class TerminalSession:
    """One PTY per chat. No task reads the user's terminal outside handoff()."""

    def __init__(self, cwd: Path) -> None:
        self.trusted = False  # The user allowed every request until this shell closes.
        self._private_status: int | None = None
        # Done once Bash reads the control socket again. Until then the shell
        # belongs to the user, whether they are looking at it or not.
        self._returned: asyncio.Task[int] | None = None
        # What the user has typed since Bash showed its main prompt (see _edit), or None
        # if something else may be reading the terminal.
        self._line: bytes | None = None
        # In Bash 3 and vi mode, keys do other things. Then any key counts.
        self._follow = True
        # Input that the program has not read yet, also after the user has left.
        self._typed = bytearray()
        self._refused = asyncio.Event()
        self._modes = _TerminalModes()
        # Output for the user to see on their next visit.
        self._missed = bytearray()
        self._missed_all = True
        self._missed_alternate = False
        self._missed_region = b""
        self._collect = False
        self._cut = b""  # A sequence that the user has seen only the start of.
        self._size = (0, 0)
        self.control, child = socket.socketpair()
        self.control.setblocking(False)
        with child:
            self.master, self.slave = os.openpty()
            try:
                os.set_blocking(self.master, False)
                env = dict(os.environ)
                for key in list(env):
                    if key.startswith(("BASH_FUNC_", "__drove_")):
                        del env[key]
                env.update(
                    HISTFILE="/dev/null",
                    INPUTRC="/dev/null",
                    PS1="drove$ ",
                    PROMPT_COMMAND=_PROMPT,
                )
                self.proc = subprocess.Popen(
                    [sys.executable, "-IS", "-c", _LAUNCH, str(child.fileno())],
                    stdin=self.slave,
                    stdout=self.slave,
                    stderr=self.slave,
                    pass_fds=(child.fileno(),),
                    cwd=cwd,
                    env=env,
                )
            except BaseException:
                self.control.close()
                os.close(self.master)
                os.close(self.slave)
                raise

    @property
    def exited(self) -> bool:
        # Leave the leader's PID reserved until we finish looking up its session.
        return (
            self.proc.returncode is not None
            or os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        )

    def _stop_session(self) -> None:
        if self.proc.returncode is not None:
            return
        leader = self.proc.pid
        if not self.exited:
            # Include live descendants that have started a session of their own.
            with suppress(psutil.Error):
                for child in psutil.Process(leader).children(recursive=True):
                    with suppress(psutil.Error):
                        child.kill()
            with suppress(ProcessLookupError):
                os.kill(leader, signal.SIGKILL)
        # login_tty made Bash the session leader. Background jobs keep that
        # SID after reparenting, even when they ignore SIGHUP or use other groups.
        for pid in psutil.pids():
            if pid <= 1 or pid == leader:
                continue
            with suppress(OSError, psutil.Error):
                if os.getsid(pid) == leader:
                    job = psutil.Process(pid)
                    # Check again after psutil captures the process identity.
                    if os.getsid(pid) == leader:
                        job.kill()
        self.proc.wait()

    def close(self) -> None:
        if self.control.fileno() < 0:
            return
        asyncio.get_running_loop().remove_reader(self.master)
        self._forget_input()
        if self._returned is not None:
            self._returned.cancel()
        self._stop_session()
        self.control.close()
        os.close(self.slave)
        os.close(self.master)

    def _send_input(self) -> None:
        """Pass on what the user typed, without waiting for a program that reads slowly."""
        try:
            while self._typed:
                del self._typed[: os.write(self.master, self._typed)]
        except BlockingIOError:
            pass
        except OSError:  # Nobody is left to read it (see _drain).
            self._typed.clear()
        if self._typed:
            asyncio.get_running_loop().add_writer(self.master, self._send_input)
        else:
            asyncio.get_running_loop().remove_writer(self.master)

    def _forget_input(self) -> None:
        self._typed.clear()
        asyncio.get_running_loop().remove_writer(self.master)

    def _typed_ahead(self) -> bool:
        """Whether text waits for Bash, which must be about to read its main prompt."""
        try:
            saved = termios.tcgetattr(self.slave)
            modes = termios.tcgetattr(self.slave)
            # Then a line without its Enter counts too.
            modes[3] &= ~termios.ICANON
            modes[6][termios.VMIN], modes[6][termios.VTIME] = 1, 0
            termios.tcsetattr(self.slave, termios.TCSANOW, modes)
            try:
                # On Linux this also waits for keys that are still on their way.
                waiting, _, _ = select.select([self.slave], [], [], 0)
            finally:
                termios.tcsetattr(self.slave, termios.TCSANOW, saved)
        except OSError, ValueError, termios.error:
            return True
        return bool(waiting or self._typed)

    def _drain(self) -> None:
        # A program must not block because nobody is watching it.
        try:
            data = os.read(self.master, 65536)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            # Some systems hang up the PTY when Bash exits. Do not spin on it.
            asyncio.get_running_loop().remove_reader(self.master)
            self._forget_input()
            return
        self._modes.feed(data)
        if self._collect:
            self._missed += data
        if len(self._missed) > 2 * _MISSED_LIMIT:
            self._trim()

    def _trim(self) -> None:
        dropped = bytes(self._missed[:-_MISSED_LIMIT])
        del self._missed[:-_MISSED_LIMIT]
        for switch in _SCREEN_SWITCH.finditer(dropped):
            self._missed_alternate = switch[1] == b"h"
        self._missed_all = self._missed_all and not dropped
        self._missed[:0] = _cut_off(dropped)[1]

    def _watch(self, collect: bool) -> None:
        """Start or stop keeping output for the user's next visit."""
        self._drain()
        if collect and not self._missed:
            self._missed_alternate = self._modes.alternate
            self._missed_region = self._modes.region()
        self._collect = collect

    def _discard(self) -> None:
        # A prompt left by the model's last command must not appear above the
        # next private one.
        self._forget_input()
        termios.tcflush(self.slave, termios.TCIOFLUSH)
        self._drain()
        self._modes = _TerminalModes()

    def _greeting(self, *, resume: bool) -> bytes:
        """What to show when the user arrives, including output they missed."""
        self._trim()
        # The next output completes a sequence that is cut off here.
        missed = bytes(self._missed)
        missed, self._cut = _cut_off(missed) if resume else (missed, b"")
        text = _replay(_main_screen(missed, self._missed_alternate))
        if not self._missed_all:
            # Start after a line break. A progress line only has carriage returns.
            text = b"[Earlier output omitted]\r\n" + re.split(rb"[\r\n]+", text, maxsplit=1)[-1]
        self._missed.clear()
        self._missed_all = True
        if text:
            # Progress bars such as apt's rely on the scroll region of that moment.
            text = self._missed_region + text + b"\x1b[m" + _WHOLE_SCREEN
        if not resume:
            return (b"\r\n" + text if text else b"") + _BANNER
        if self._modes.alternate:
            # The program repaints its whole screen after the resize in handoff().
            before = _RESUMED + text if text else b""
            return before + self._modes.redo() + b"\x1b[2J\x1b[H" + self._cut
        return _RESUMED + text + self._modes.redo() + self._cut

    @property
    def held(self) -> bool:
        """Whether the user's visit to the shell is still open."""
        task = self._returned
        return task is not None and not (
            task.done() and not task.cancelled() and task.exception() is None
        )

    @property
    def _at_prompt(self) -> bool:
        """Whether Bash showed its main prompt and its line is empty again."""
        return self._line == b""

    @property
    def busy(self) -> bool:
        """Whether something other than an empty Bash prompt has the terminal."""
        if not self.held:
            return False
        if not self._at_prompt or self._typed or self._returned is None or self._returned.done():
            return True
        try:
            iflag, _, _, lflag, *_ = termios.tcgetattr(self.slave)
            foreground = os.tcgetpgrp(self.master)
        except OSError, termios.error:
            return True
        # A raw program in a command substitution can share Bash's process
        # group. Readline keeps signal processing on, raw mode turns it off.
        editing = bool(lflag & termios.ISIG) and not (
            lflag & (termios.ICANON | termios.ECHO) or iflag & termios.ICRNL
        )
        return foreground != self.proc.pid or not editing

    async def release(self) -> bool:
        """Take an empty prompt back from the user. Leave anything else alone."""
        try:
            async with asyncio.timeout(2):
                while self.busy:
                    if not self._at_prompt:
                        return False
                    await asyncio.sleep(0.02)  # Bash is about to read the line.
                if not self.held or self._returned is None:
                    return True
                self._watch(False)  # Bash echoes the Enter.
                self._refused.clear()
                os.write(self.master, b"\x1d")
                refused = asyncio.create_task(self._refused.wait())
                try:
                    await asyncio.wait(
                        {self._returned, refused}, return_when=asyncio.FIRST_COMPLETED
                    )
                finally:
                    refused.cancel()
                return not self.held
        except TimeoutError:
            return False
        finally:
            self._watch(True)

    async def _command(self, command: str, output: str = "") -> int:
        loop = asyncio.get_running_loop()
        token = secrets.token_hex(16).encode()
        message = b"\0".join((token, os.fsencode(output), command.encode(), b""))
        await loop.sock_sendall(self.control, message)
        # Only fixed-size status records cross this channel. A private command
        # can finish (!) and the user can run others (> or <) before control returns (:).
        while True:
            kind, status = await self._response(token)
            if kind == b":":
                return status
            if output:
                raise OSError("Invalid shell response")
            if kind == b"!":
                self._private_status = status
            elif kind in (b">", b"<"):
                self._line = None if self._typed_ahead() else b""
                self._follow = kind == b">"
                await loop.sock_sendall(self.control, b"%d\0" % status)
            elif kind == b"?" and status == 1:
                self._line = None  # Do not ask the user about the next request.
                self._refused.set()
            elif kind == b"?":
                # Bash has checked that this Enter meets an empty line. Bash 3
                # on macOS cannot do that, so clear the line there. It must never run.
                os.write(self.master, b"\x05\x15\r" if status else b"\r")
            else:
                raise OSError("Invalid shell response")

    async def _response(self, token: bytes) -> tuple[bytes, int]:
        loop = asyncio.get_running_loop()
        response = b""
        while len(response) < len(token) + 4:
            chunk = await loop.sock_recv(self.control, len(token) + 4 - len(response))
            if not chunk:
                raise EOFError
            response += chunk
        if not response.startswith(token) or not response[-3:].isdigit():
            raise OSError("Invalid shell response")
        return response[-4:-3], int(response[-3:])

    async def reuse(self, command: str, timeout: float) -> tuple[int, str]:
        # A fresh FIFO isolates the command's output even if a background
        # descendant writes after the next call begins. No data goes to disk.
        loop = asyncio.get_running_loop()
        output = _BoundedHeadTail()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        strip = _AnsiStripper()

        def drain(*, final: bool = False) -> None:
            data = b""
            with suppress(BlockingIOError):
                data = os.read(fd, 1048576 if final else 16384)
            text = strip.feed(decoder.decode(data, final=final), final=final)
            if text:
                output.append(text)

        self._watch(False)
        with tempfile.TemporaryDirectory(prefix="drove-shell-") as directory:
            fifo = os.path.join(directory, "output")
            os.mkfifo(fifo, 0o600)
            fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
            try:
                loop.add_reader(fd, drain)
                async with asyncio.timeout(timeout):
                    status = await self._command(command, fifo)
                drain(final=True)
                return status, output.text()
            finally:
                loop.remove_reader(fd)
                os.close(fd)
                # Background jobs that the user started can still print.
                self._watch(True)

    async def handoff(
        self, command: str, stdin: int, stdout: int, *, settle: bool = False
    ) -> int | None:
        """Relay private bytes locally until the user returns to chat.

        Ctrl+] returns at any time and leaves programs running. The next handoff
        then picks up where the user left. Only the original command's status
        returns, or None while that command is still running. With *settle*, keys
        do not reach the shell until the user stops typing what was meant for chat.
        """
        loop = asyncio.get_running_loop()
        loop.remove_reader(self.master)
        resume = self.held
        if not resume:
            self._discard()
            self._private_status = None
            self._line = None
            self._returned = asyncio.create_task(self._command(command))
            # The task can end while nobody awaits it.
            self._returned.add_done_callback(lambda task: task.cancelled() or task.exception())
        # TCSAFLUSH also waits for pending output, which can hang on a stalled
        # terminal. Discard typeahead explicitly and apply both mode changes now.
        saved = tty.setraw(stdin, termios.TCSANOW)
        try:
            termios.tcflush(stdin, termios.TCIFLUSH)
            rows, columns = termios.tcgetwinsize(stdin)
            if (rows, columns) != self._size:
                self._modes.resized()
                self._missed_region = b""
            self._size = (rows, columns)
            if resume:
                # Programs repaint only when the size changes. _relay() then sets the real one.
                rows = rows - 1 if rows > 1 else rows + 1
            termios.tcsetwinsize(self.master, (rows, columns))
            with nonblocking(stdin, stdout):
                try:
                    await _write(stdout, bytearray(self._greeting(resume=resume)))
                    return await self._relay(stdin, stdout, settle)
                except BaseException:
                    with suppress(OSError):
                        os.write(stdout, self._modes.undo())
                    raise
        finally:
            termios.tcsetattr(stdin, termios.TCSANOW, saved)
            termios.tcflush(stdin, termios.TCIFLUSH)
            # Keep everything that the relay did not show, starting from this screen.
            if not self._missed:
                self._missed_alternate = self._modes.alternate
                self._missed_region = self._modes.region()
                self._missed += self._cut
            self._collect = True
            loop.add_reader(self.master, self._drain)

    async def _relay(self, stdin: int, stdout: int, settle: bool) -> int | None:
        assert self._returned is not None
        returned = self._returned
        pending = bytearray()

        def send_input(data: bytes) -> None:
            if self._line is not None:
                self._line = _edit(self._line, data) if self._follow else None
            self._typed += data
            self._send_input()

        async def display_output() -> None:
            while True:
                data = await _read(self.master)
                self._modes.feed(data)
                self._cut = _cut_off(self._cut + data)[1]
                pending.extend(data)
                await _write(stdout, pending)

        input_relay = asyncio.create_task(_read_until_return(stdin, send_input, settle=settle))
        output_relay = asyncio.create_task(display_output())
        relays = (input_relay, output_relay)
        watching: set[asyncio.Task[Any]] = {returned, *relays}
        if returned.done() and isinstance(returned.exception(), _HUNG_UP):
            # Already handled below on an earlier visit. A finished task would
            # also undo the resize in handoff() before the program sees it.
            watching.remove(returned)
        try:
            while True:
                done, _ = await asyncio.wait(
                    watching, timeout=0.1, return_when=asyncio.FIRST_COMPLETED
                )
                for relay in relays:
                    if relay in done:
                        relay.result()  # Propagate terminal disconnects.
                if self.exited:
                    self._forget_input()
                    self._stop_session()
                    break
                if input_relay in done:
                    break
                if returned in done:
                    if not isinstance(returned.exception(), _HUNG_UP):
                        break
                    # exec can close the control socket while its replacement
                    # is still interactive. Keep relaying until the PID exits.
                    watching.remove(returned)
                size = termios.tcgetwinsize(stdin)
                if size != self._size:
                    self._modes.resized()
                    self._size = size
                if size != termios.tcgetwinsize(self.master):
                    termios.tcsetwinsize(self.master, size)
        finally:
            for relay in relays:
                relay.cancel()
            await asyncio.gather(*relays, return_exceptions=True)

        # The exit notification can beat the program's last PTY write. Finish
        # the in-flight chunk and drain any remaining output before the notice.
        await _write(stdout, pending)
        exit_status = self.proc.returncode
        if exit_status is not None:
            with suppress(BlockingIOError):
                while data := os.read(self.master, 16384):
                    self._modes.feed(data)
                    await _write(stdout, bytearray(data))
        await _write(stdout, bytearray(self._modes.undo()))
        if input_relay.cancelled():
            # The shell ended by itself. The user may still be typing into it,
            # so wait for Ctrl+] before chat starts reading keys.
            termios.tcflush(stdin, termios.TCIFLUSH)
            await _write(
                stdout, bytearray(b"\r\nHandoff ended. Press Ctrl+] to return to chat.\r\n")
            )
            await _read_until_return(stdin)
            if exit_status is None:
                returned.result()
        # exec replaces Bash before it can report the requested status.
        return self._private_status if self._private_status is not None else exit_status


# Advertise the extra argument only on a capable interactive connection.
TERMINAL_TOOLS = deepcopy(TOOL_DEFINITIONS)
for _tool in TERMINAL_TOOLS:
    if _tool["function"]["name"] == "shell_execute":
        _tool["function"]["parameters"]["properties"]["terminal"] = {
            "type": "string",
            "enum": ["handoff", "reuse"],
            "description": (
                "Omit for normal commands. Use handoff for a trusted interactive command "
                "requiring human input, such as sudo. Never ask for secrets in chat. "
                "The user takes control and you receive only the exit status, or a notice that "
                "the command is still running. Use reuse only for a noninteractive command "
                "that needs the directory, variables or sudo access of that Bash session. It "
                "shares output. Both can interrupt the user for approval, so prefer "
                "normal commands. Omit workdir and background. Timeout applies only to reuse."
            ),
        }


@dataclass(frozen=True)
class TerminalRequest:
    command: str
    private: bool
    timeout: float = 30
    # The user has not been asked about this call, so may be typing in chat.
    unasked: bool = False
    # The user's approval also covers later requests until this shell closes.
    trust_shell: bool = False
    # A visit can change the directory or credentials while a snapshot is pending.
    approved_revision: int | None = None

    def approval(
        self, *, remote: bool, existing_directory: str | None, access: Access = "default"
    ) -> InlineToolApproval:
        where = [f"In {existing_directory}"] if existing_directory is not None else []
        if self.private:
            reason = (
                "You take over the terminal. Ctrl+] returns to chat. The model gets just the "
                "exit status.\nOnly enter passwords into trusted programs."
            )
        else:
            where += [
                f"timeout {self.timeout:g}s",
                f"output to {'remote' if remote else 'local'} model",
            ]
            reason = "It can use this shell's variables and cached sudo access."
        # The parsed command, so that duplicate JSON keys cannot show another one.
        return InlineToolApproval(
            "shell_execute",
            json.dumps(
                {"command": self.command, "terminal": "handoff" if self.private else "reuse"}
            ),
            reason=reason,
            destination=" · ".join(where),
            per_call=True,
            allow_all=access == "default",
            shell="call" if access == "ask" else "shell" if access == "once" else "either",
        )


_BUSY = (
    "Error: the user's shell is busy with a program or unfinished input. "
    "Ask the user to finish it there first, or run a normal command instead."
)


class ChatShell:
    """Coordinate exclusive ownership of the local terminal with the Go client."""

    def __init__(self, event: Callable[..., None]) -> None:
        self.supported = False
        self._revision = 0
        self._event = event
        self._session: TerminalSession | None = None
        self._id = ""
        self._ready = asyncio.Event()
        self._using = asyncio.Lock()
        self._attached = False

    async def wait_until_free(self) -> None:
        """Wait for the user to leave the shell, so its state cannot change unseen."""
        async with self._using:
            pass

    def ready(self, token: object) -> None:
        if self._id and token == self._id:
            self._ready.set()

    @property
    def active(self) -> bool:
        return self._session is not None

    @property
    def in_use(self) -> bool:
        """Whether the user or a command from the model has the shell right now."""
        return self._using.locked()

    @property
    def busy(self) -> bool:
        """Whether a program is still running in the shell the user left."""
        return self._session is not None and not self._session.exited and self._session.busy

    @property
    def trusted(self) -> bool:
        """Whether the user allowed every request until this shell closes."""
        return self._session is not None and not self._session.exited and self._session.trusted

    @property
    def revision(self) -> int:
        """Identify the live shell since the last visit, or -1 for a fresh start."""
        if self._session is None or self._session.exited:
            return -1
        return self._revision

    @property
    def existing_directory(self) -> str | None:
        """Report the live directory locally, even after a private cd."""
        if self._session is None or self._session.exited:
            return None
        try:
            return psutil.Process(self._session.proc.pid).cwd() or "(unavailable)"
        except psutil.Error, OSError:
            return "(unavailable)"

    def close(self) -> None:
        if self._session:
            self._revision += 1
            self._session.close()
            self._session = None

    def parse(self, arguments: str) -> TerminalRequest | ToolFailure | None:
        try:
            args = json.loads(arguments)
        except ValueError:
            return None
        if not isinstance(args, dict) or "terminal" not in args:
            return None
        if not self.supported:
            return ToolFailure("Error: update the Go chat client to use terminal commands.")
        if args["terminal"] not in ("handoff", "reuse"):
            return ToolFailure("Error: terminal must be handoff or reuse.")
        command = args.get("command")
        if not isinstance(command, str) or not normalize_command(command) or "\0" in command:
            return ToolFailure("Error: invalid terminal command.")
        if args.get("background") or "workdir" in args:
            return ToolFailure("Error: terminal commands cannot use background or workdir.")
        if args["terminal"] == "reuse" and (self._session is None or self._session.exited):
            return ToolFailure("Error: no open shell. Request a handoff first.")
        if self.busy:
            return ToolFailure(_BUSY)
        return TerminalRequest(
            normalize_command(command),
            args["terminal"] == "handoff",
            _clamp_timeout(args.get("timeout")),
        )

    def ring(self) -> None:
        """Tell a user in the shell that chat needs them. The Go client is not drawing."""
        if self._attached:
            with suppress(OSError):
                os.write(sys.stdout.fileno(), b"\a")

    async def _handoff(self, request: TerminalRequest, cwd: Path) -> int | None:
        self._revision += 1
        self._id = secrets.token_hex(12)
        self._ready.clear()
        self._event("terminal-start", ID=self._id)
        try:
            # Go must first stop its renderer and join the keyboard reader.
            async with asyncio.timeout(5):
                await self._ready.wait()
            if self._session is None:
                self._session = TerminalSession(cwd)
            self._session.trusted |= request.trust_shell
            self._attached = True
            return await self._session.handoff(
                request.command,
                sys.stdin.fileno(),
                sys.stdout.fileno(),
                settle=request.unasked,
            )
        finally:
            self._attached = False
            self._event("terminal-end", ID=self._id)
            self._id = ""

    async def run(
        self,
        request: TerminalRequest,
        cwd: Path,
        *,
        on_handoff: Callable[[], None] | None = None,
    ) -> str:
        async with self._using:
            return await self._run(request, cwd, on_handoff)

    async def _run(
        self, request: TerminalRequest, cwd: Path, on_handoff: Callable[[], None] | None
    ) -> str:
        if self._session and self._session.exited:
            # Bash can exit while the user is in chat. Start again, unless
            # /shell still has its last output to show.
            if request.command or not self._session.held:
                self.close()
        if request.approved_revision is not None and request.approved_revision != self.revision:
            return ToolFailure(
                "Error: the shell changed after approval. Request the command again."
            )
        # Stopping the reply here must not close the shell. Nothing has run in it yet.
        if request.command and self._session and not await self._session.release():
            return ToolFailure(_BUSY)
        try:
            if request.private:
                status = await self._handoff(request, cwd)
                # Exiting Bash is a completed handoff even if it closed the shell.
                if on_handoff is not None:
                    on_handoff()
                if self._session and self._session.proc.returncode is not None:
                    self.close()
                    if not request.command:
                        return ToolFailure("Shell closed.")
                    result = "Private terminal returned. Shell closed."
                elif not request.command:
                    # Any status belongs to an earlier request from the model.
                    return "Private terminal returned."
                elif status is None:
                    return (
                        "Private terminal returned. The command is still running in the user's "
                        "shell and its result is unknown. Ask the user to say when it is done."
                    )
                else:
                    result = (
                        "Private terminal returned. Omit terminal for further commands. Use "
                        "terminal=reuse only for a command that needs this shell's directory, "
                        "variables or sudo access."
                    )
            elif self._session:
                self._session.trusted |= request.trust_shell
                status, result = await self._session.reuse(request.command, request.timeout)
            else:
                return ToolFailure("Error: shell closed before reuse.")
            result += f"\nReturn code: {status}"
            return ToolFailure(result) if status else result
        except asyncio.CancelledError:
            self.close()
            raise
        except TimeoutError:
            if request.private:
                # Chat could not let go of the screen. Whatever runs in the shell is fine.
                return ToolFailure("Error: terminal handoff failed. Try again.")
            self.close()
            return ToolFailure(
                f"Error: command timed out after {request.timeout:g}s. Shell closed."
            )
        except OSError, EOFError, termios.error, ValueError:
            self.close()
            return ToolFailure("Shell closed.")
