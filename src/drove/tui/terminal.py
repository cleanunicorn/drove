"""A conversation's opt-in Bash session. The PTY is exclusively for the human."""

from __future__ import annotations

import asyncio
import codecs
import json
import os
import secrets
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

import psutil

from drove.tool_policy import normalize_command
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
os.execv('/bin/bash', ['bash', '--noprofile', '--norc', '-i'])
"""

# Bash reads approved commands from a separate socket at the top-level prompt.
# Never type an agent command into a potentially unfinished password prompt.
# Only a reuse command has stdout/stderr routed back to the controller. Even
# late output from a private job stays on the PTY, never in the tool result.
_PROMPT = r"""
if [[ -z $__drove_mode ]]; then
    export -n PROMPT_COMMAND PS1 INPUTRC HISTFILE
    set +o history
    set -o emacs
    bind 'set bell-style none'
    bind '"\C-]": "\C-e\C-udrove-return\C-m"'
    drove-return() { __drove_mode=return; }
    __drove_mode=ready
fi
while [[ $__drove_mode != private ]]; do
    if [[ $__drove_mode == return ]]; then
        builtin printf '%s:%03d' "$__drove_id" "$__drove_rc" >&9
    fi
    IFS= builtin read -r -u 9 -d '' __drove_id || exit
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
"""

_BANNER = (
    b"\r\nDrove private terminal | Type only into trusted prompts.\r\n"
    b"At the Bash prompt press Ctrl+] to return or type exit to close. "
    b"Run sudo -k first to clear cached access.\r\n"
)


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


class TerminalSession:
    """One PTY per chat. No task reads the user's terminal outside handoff()."""

    def __init__(self, cwd: Path) -> None:
        self._private_status: int | None = None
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

    def _exited(self) -> bool:
        # Leave the leader's PID reserved until we finish looking up its session.
        return (
            self.proc.returncode is not None
            or os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        )

    def _stop_session(self) -> None:
        if self.proc.returncode is not None:
            return
        leader = self.proc.pid
        if not self._exited():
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
        self._stop_session()
        self.control.close()
        os.close(self.slave)
        os.close(self.master)

    def _discard(self) -> None:
        # Keep a job writing to /dev/tty from blocking or leaving a stale
        # prompt on screen for the next private command.
        with suppress(BlockingIOError):
            os.read(self.master, 65536)

    async def _command(self, command: str, output: str = "") -> int:
        loop = asyncio.get_running_loop()
        token = secrets.token_hex(16).encode()
        message = b"\0".join((token, os.fsencode(output), command.encode(), b""))
        await loop.sock_sendall(self.control, message)
        # Only fixed-size status records cross this channel. A private command
        # can finish (!) before the user returns control (:).
        kind, status = await self._response(token)
        if not output and kind == b"!":
            self._private_status = status
            kind, status = await self._response(token)
        if kind != b":":
            raise OSError("Invalid shell response")
        return status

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

    async def handoff(self, command: str, stdin: int, stdout: int) -> int:
        """Relay private bytes locally. Only the original command's status returns."""
        loop = asyncio.get_running_loop()
        loop.remove_reader(self.master)
        termios.tcflush(self.slave, termios.TCIOFLUSH)
        self._discard()
        # TCSAFLUSH also waits for pending output, which can hang on a stalled
        # terminal. Discard typeahead explicitly and apply both mode changes now.
        saved = tty.setraw(stdin, termios.TCSANOW)
        try:
            termios.tcflush(stdin, termios.TCIFLUSH)
            termios.tcsetwinsize(self.master, termios.tcgetwinsize(stdin))
            with nonblocking(stdin, stdout):
                await _write(stdout, bytearray(_BANNER))
                return await self._relay(command, stdin, stdout)
        finally:
            termios.tcsetattr(stdin, termios.TCSANOW, saved)
            termios.tcflush(stdin, termios.TCIFLUSH)
            termios.tcflush(self.slave, termios.TCIFLUSH)
            loop.add_reader(self.master, self._discard)

    async def _relay(self, command: str, stdin: int, stdout: int) -> int:
        returned = False
        pending = bytearray()

        async def send_input() -> None:
            nonlocal returned
            while True:
                data = await _read(stdin)
                if b"\x1d" in data:
                    returned = True
                await _write(self.master, bytearray(data))

        async def display_output() -> None:
            while True:
                pending.extend(await _read(self.master))
                await _write(stdout, pending)

        self._private_status = None
        ack = asyncio.create_task(self._command(command))
        relays = (asyncio.create_task(send_input()), asyncio.create_task(display_output()))
        tasks = (ack, *relays)
        watching = set(tasks)
        try:
            while True:
                done, _ = await asyncio.wait(
                    watching, timeout=0.1, return_when=asyncio.FIRST_COMPLETED
                )
                for relay in relays:
                    if relay in done:
                        relay.result()  # Propagate terminal disconnects.
                if ack in done:
                    if not isinstance(ack.exception(), (EOFError, ConnectionResetError)):
                        break
                    # exec can close the control socket while its replacement
                    # is still interactive. Keep relaying until the PID exits.
                    watching.remove(ack)
                if self._exited():
                    self._stop_session()
                    break
                size = termios.tcgetwinsize(stdin)
                if size != termios.tcgetwinsize(self.master):
                    termios.tcsetwinsize(self.master, size)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        # The exit notification can beat the program's last PTY write. Finish
        # the in-flight chunk and drain any remaining output before the notice.
        await _write(stdout, pending)
        exit_status = self.proc.returncode
        if exit_status is not None:
            with suppress(BlockingIOError):
                while data := os.read(self.master, 16384):
                    await _write(stdout, bytearray(data))
        # A foreground program can consume Ctrl+] itself. Only a detach
        # acknowledged by Bash can use a keypress from before the shell exited.
        if exit_status is not None or ack.exception() is not None or not returned:
            termios.tcflush(stdin, termios.TCIFLUSH)
            await _write(
                stdout, bytearray(b"\r\nHandoff ended. Press Ctrl+] to return to chat.\r\n")
            )
            while b"\x1d" not in await _read(stdin):
                pass
        if exit_status is not None:
            # exec replaces Bash before it can report the requested status.
            return self._private_status if self._private_status is not None else exit_status
        return ack.result()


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
                "The user takes control and you receive only the exit status. Use reuse "
                "for noninteractive follow-ups in the same Bash session, sharing output. "
                "Both require fresh approval. Omit workdir and background. Timeout applies "
                "only to reuse."
            ),
        }


@dataclass(frozen=True)
class TerminalRequest:
    command: str
    private: bool
    timeout: float = 30

    def approval(self, *, remote: bool, existing_directory: str | None) -> InlineToolApproval:
        if self.private:
            reason = "Private handoff · Only enter passwords into trusted programs."
            destination = "Ctrl+] at the Bash prompt returns just the exit status."
        else:
            reason = "Reuse Bash · This can access saved shell state and cached privileges."
            destination = (
                f"Output goes to the {'remote' if remote else 'local'} model · {self.timeout:g}s"
            )
        if existing_directory is not None:
            reason += f"\nExisting Bash directory · {json.dumps(existing_directory)}"
        # Render the exact parsed command, including escaped controls, even for
        # JSON with duplicate keys or confusing control/bidi characters.
        return InlineToolApproval(
            "shell_execute",
            json.dumps({"command": self.command}),
            reason=reason,
            destination=destination,
            per_call=True,
            terminal=True,
        )


class ChatShell:
    """Coordinate exclusive ownership of the local terminal with the Go client."""

    def __init__(self, event: Callable[..., None]) -> None:
        self.supported = False
        self._event = event
        self._session: TerminalSession | None = None
        self._id = ""
        self._ready = asyncio.Event()

    def ready(self, token: object) -> None:
        if self._id and token == self._id:
            self._ready.set()

    @property
    def active(self) -> bool:
        return self._session is not None

    @property
    def existing_directory(self) -> str | None:
        """Report the live directory locally, even after a private cd."""
        if self._session is None:
            return None
        try:
            return psutil.Process(self._session.proc.pid).cwd() or "(unavailable)"
        except psutil.Error, OSError:
            return "(unavailable)"

    def close(self) -> None:
        if self._session:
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
        if args["terminal"] == "reuse" and self._session is None:
            return ToolFailure("Error: no open shell. Request a handoff first.")
        return TerminalRequest(
            normalize_command(command),
            args["terminal"] == "handoff",
            _clamp_timeout(args.get("timeout")),
        )

    async def _handoff(self, command: str, cwd: Path) -> int:
        self._id = secrets.token_hex(12)
        self._ready.clear()
        self._event("terminal-start", ID=self._id)
        try:
            # Go must first stop its renderer and join the keyboard reader.
            async with asyncio.timeout(5):
                await self._ready.wait()
            if self._session is None:
                self._session = TerminalSession(cwd)
            return await self._session.handoff(command, sys.stdin.fileno(), sys.stdout.fileno())
        finally:
            self._event("terminal-end", ID=self._id)
            self._id = ""

    async def run(
        self,
        request: TerminalRequest,
        cwd: Path,
        *,
        on_handoff: Callable[[], None] | None = None,
    ) -> str:
        try:
            if request.private:
                status = await self._handoff(request.command, cwd)
                # Exiting Bash is a completed handoff even if it closed the shell.
                if on_handoff is not None:
                    on_handoff()
                if self._session and self._session.proc.returncode is not None:
                    self.close()
                    if not request.command:
                        return ToolFailure("Shell closed.")
                    result = "Private terminal returned. Shell closed."
                else:
                    result = "Private terminal returned. Use terminal=reuse for this Bash session."
            elif self._session:
                status, result = await self._session.reuse(request.command, request.timeout)
            else:
                return ToolFailure("Error: shell closed before reuse.")
            result += f"\nReturn code: {status}"
            return ToolFailure(result) if status else result
        except asyncio.CancelledError:
            self.close()
            raise
        except TimeoutError:
            self.close()
            if request.private:
                return ToolFailure("Error: terminal handoff failed. Shell closed.")
            return ToolFailure(
                f"Error: command timed out after {request.timeout:g}s. Shell closed."
            )
        except OSError, EOFError, termios.error, ValueError:
            self.close()
            return ToolFailure("Shell closed.")
