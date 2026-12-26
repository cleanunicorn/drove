"""Private Bash session boundaries, independent of the Go build."""

import asyncio
import contextlib
import json
import os
import sys
import termios
import threading

import psutil
import pytest

from drove.tools import TOOL_DEFINITIONS, ToolFailure, execute_tool
from drove.tui.terminal import (
    ChatShell,
    TerminalRequest,
    TerminalSession,
    _HandoffGuard,
    _main_screen,
    _read_until_return,
    _replay,
    _return_key,
    _TerminalModes,
)


@pytest.mark.parametrize(
    "extra",
    [
        {"terminal": "unknown"},
        {"background": True},
        {"workdir": "."},
        {"command": "echo x\x00echo y"},
        {"terminal": "reuse"},  # No session yet.
    ],
)
def test_invalid_terminal_calls_never_fall_back_to_ordinary_shell(extra, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shell = ChatShell(lambda *args: None)
    shell.supported = True
    args = json.dumps({"command": "touch unexpected", "terminal": "handoff", **extra})
    assert isinstance(shell.parse(args), ToolFailure)
    assert isinstance(execute_tool("shell_execute", args), ToolFailure)
    assert not (tmp_path / "unexpected").exists()
    assert "terminal" not in next(
        t["function"]["parameters"]["properties"]
        for t in TOOL_DEFINITIONS
        if t["function"]["name"] == "shell_execute"
    )


@pytest.mark.parametrize(
    ("data", "at"),
    [
        (b"\x1d", 0),
        (b"abc\x1dxyz", 3),
        (b"\x1b[93;5u", 0),  # Kitty keyboard protocol.
        (b"\x1b[93;5:1u", 0),
        (b"\x1b[93;197u", 0),  # With Caps Lock and Num Lock on.
        (b"x\x1b[1098::93;5u", 1),  # The same key on a Russian layout.
        (b"\x1b[27;5;93~", 0),  # modifyOtherKeys.
        (b"\x1b[93;5:3u", None),  # Key release.
        (b"\x1b[93;7u", None),  # Ctrl+Alt+].
        (b"\x1b[91;5u", None),  # Ctrl+[.
        (b"\x1b[27;2;93~", None),
        (b"\x1b]", None),
    ],
)
def test_return_key_in_every_keyboard_mode(data, at):
    assert _return_key(data) == at


@pytest.mark.parametrize("key", [b"\x1b[93;5u", b"\x1b[1098::93;5u", b"\x1b[27;5;93~"])
async def test_split_shortcut_never_forwards_a_prefix(monkeypatch, key):
    chunks = iter([b"a", *[bytes([byte]) for byte in key], b"after"])

    async def read(fd):
        return next(chunks)

    monkeypatch.setattr("drove.tui.terminal._read", read)
    sent = bytearray()
    await _read_until_return(0, sent.extend)
    assert sent == b"a" and next(chunks) == b"after"


async def test_unrelated_sequences_and_standalone_escape_are_forwarded(monkeypatch):
    sent = bytearray()
    escape = asyncio.Event()
    chunks = iter([b"\x1b[93;", b"7u\x1b[A", b"\x1b"])

    async def read(fd):
        if chunk := next(chunks, None):
            return chunk
        await escape.wait()
        return b"\x1d"

    def forward(data):
        sent.extend(data)
        if sent.endswith(b"\x1b"):
            escape.set()

    monkeypatch.setattr("drove.tui.terminal._read", read)
    async with asyncio.timeout(2):
        await _read_until_return(0, forward)
    assert sent == b"\x1b[93;7u\x1b[A\x1b"


def test_unasked_switch_filters_individual_replies_and_whole_pastes():
    guard = _HandoffGuard(0)
    assert guard.filter(b"\x1b[Atext\x1b[93;7u\x1b[1;", 0.1) == b""
    assert guard.filter(b"1Rchat\r\x1b[20", 0.2) == b"\x1b[1;1R"
    # Even a pause longer than the guard interval must not expose paste contents.
    assert guard.filter(b"0~first\x1b[1;1R", 1.0) == b""
    assert guard.filter(b"last\x1b[20", 2.0) == b""
    assert guard.filter(b"1~\r", 3.0) == b""
    assert guard.filter(b"\x1b[?1;2c\r", 3.1) == b"\x1b[?1;2c"
    assert guard.filter(b"\x1b[200~intended\x1b[201~", 4.0) == b"\x1b[200~intended\x1b[201~"


def test_terminal_modes_are_undone_for_chat_and_restored():
    modes = _TerminalModes()
    program = (
        b"\x1b[>1u\x1b[?1049h\x1b[>5u\x1b[?1000;1006h\x1b[?25l\x1b[?2026h\x1b[>4;2m"
        b"\x1b[2;9r\x1b[4 q\x1b=text\x1b[31m\x1b[c\x1b[>c\x1b[?u"
    )
    for byte in program:  # Output can split a sequence anywhere.
        modes.feed(bytes([byte]))
    undo = modes.undo()
    assert modes.alternate
    for sequence in (b"\x1b[?1000l", b"\x1b[?1006l", b"\x1b[?25h", b"\x1b[?2026l", b"\x1b>"):
        assert sequence in undo
    # Each screen has its own keyboard modes, so the order matters.
    assert undo.startswith(b"\x1b[<1u") and undo.endswith(b"\x1b[?1049l\x1b[<1u")

    redo = modes.redo()
    assert redo.startswith(b"\x1b[>1u\x1b[?1049h\x1b[>5u")
    assert b"2026" not in redo and b"\x1b[2;9r" in redo and b"\x1b[4 q" in redo
    copy = _TerminalModes()
    copy.feed(redo)
    copy.feed(b"\x1b[?2026h")
    assert copy.redo() == redo and sorted(copy.undo()) == sorted(undo)

    modes.feed(undo)
    assert modes.redo() == b"" and not modes.alternate


def test_missed_output_replays_text_without_modes_or_queries():
    missed = (
        b"\x1b7\x1b[32mgreen\x1b[m\x1b[2K\rnext\x1b[6n\x1b[c\x1b[?2004h"
        b"\x1b]11;?\x07\x1b]0;title\x1b\\\x05\x07 end\n"
    )
    assert _replay(missed) == b"\x1b7\x1b[32mgreen\x1b[m\x1b[2K\rnext end\n"


def test_missed_output_leaves_out_full_screen_programs():
    missed = b"one\x1b[?1049hvim\x1b[?1049ltwo\x1b[?25;1049hless"
    assert _main_screen(missed, False) == b"onetwo"
    assert _main_screen(b"rest of vim\x1b[?1049l" + missed, True) == b"onetwo"


class Visitor:
    """A person at the outer terminal of a ChatShell, without the Go client."""

    def __init__(self, shell, cwd, monkeypatch):
        self.shell, self.cwd = shell, cwd
        self.master, self.slave = os.openpty()
        os.set_blocking(self.master, False)
        termios.tcsetwinsize(self.slave, (24, 80))
        monkeypatch.setattr("drove.tui.terminal.sys", self)
        self.stdin = self.stdout = self
        self.executable = sys.executable
        self.seen = b""

    def fileno(self):
        return self.slave

    async def visit(self, keys, until, after=b"", leave=b"\x1d"):
        """Open the shell, type *keys*, wait for *until* on the screen and press Ctrl+]."""
        request = TerminalRequest("", private=True)
        task = asyncio.create_task(self.shell.run(request, self.cwd))
        self.seen = b""
        async with asyncio.timeout(10):
            await self.expect(b"rivate terminal |")
            if after:
                await self.expect(after)
            os.write(self.master, keys)
            await self.expect(until)
            os.write(self.master, leave)
            while not task.done():
                self.pump()
                await asyncio.sleep(0.005)
        self.pump()
        return await task

    def pump(self):
        with contextlib.suppress(BlockingIOError):
            while data := os.read(self.master, 65536):
                self.seen += data

    async def expect(self, marker):
        while marker not in self.seen:
            self.pump()
            await asyncio.sleep(0.005)

    async def reuse(self, command):
        return await self.shell.run(TerminalRequest(command, private=False, timeout=5), self.cwd)

    async def wait_for(self, name):
        async with asyncio.timeout(10):
            while not (self.cwd / name).exists():
                await asyncio.sleep(0.005)


@pytest.fixture
async def visitor(tmp_path, monkeypatch):
    shell = ChatShell(lambda kind, **event: kind == "terminal-start" and shell.ready(event["ID"]))
    shell.supported = True
    visitor = Visitor(shell, tmp_path, monkeypatch)
    yield visitor
    shell.close()
    os.close(visitor.master)
    os.close(visitor.slave)


@pytest.mark.parametrize(
    ("typed", "screen", "finish", "expected"),
    [
        (b"touch ran && \\\r", b"\r\n> ", b"touch ran2\r", ""),
        (b"cat > text <<EOF\rline 1\rline", b"> line", b" 2\rEOF\r", "line 1\nline 2\n"),
        (b"echo 'one\r", b"> ", b"two' > text\r", "one\ntwo\n"),
        (b"echo half", b"echo half", b"-typed > text\r", "half-typed\n"),
        (b"read -ep 'Na''me: ' n; echo $n > text\r", b"Name: ", b"Ada\r", "Ada\n"),
        # A raw program in Bash's own process group looks like Bash's line editor.
        (b"x=$(./raw); echo $x > text\r", b"RAW", b"secret!", "b'secret!'\n"),
        (b"exec ./raw > text\r", b"RAW", b"secret!", "b'secret!'\n"),
    ],
    ids=["continuation", "heredoc", "quote", "half-typed", "read-e", "substitution", "exec"],
)
@pytest.mark.parametrize("after", [b"drove$ ", b""], ids=["at-prompt", "typed-ahead"])
async def test_model_request_leaves_unfinished_input_alone(
    visitor, typed, screen, finish, expected, after
):
    raw = visitor.cwd / "raw"
    raw.write_text(
        f"#!{sys.executable}\n"
        "import os, tty\n"
        "tty.setraw(0)\n"
        "os.write(2, b'RAW')\n"
        "data = b''\n"
        "while not data.endswith(b'!'): data += os.read(0, 99)\n"
        "print(data)\n"
    )
    raw.chmod(0o755)
    assert await visitor.visit(typed, screen, after) == "Private terminal returned."
    if after and screen == b"RAW" and typed.startswith(b"x=$("):
        # A main-prompt notification may arrive just after the typeahead that
        # started this program. Even then, never send a probe to its raw tty.
        session = visitor.shell._session
        session._at_prompt = True
        assert session.busy
        session._at_prompt = False
    if after:
        # The user is not even asked to approve it.
        args = {"command": "touch model-ran", "terminal": "reuse"}
        assert "shell is busy" in str(visitor.shell.parse(json.dumps(args)))
    for private in (False, True):
        request = TerminalRequest("touch model-ran", private=private)
        assert "shell is busy" in await visitor.shell.run(request, visitor.cwd)
    assert not (visitor.cwd / "ran").exists()

    await visitor.visit(finish + (b"" if screen == b"RAW" else b"echo do''ne\r"), b"")
    if screen != b"RAW":
        await visitor.visit(b"", b"done")
    if expected:
        await visitor.wait_for("text")
        async with asyncio.timeout(10):
            while (visitor.cwd / "text").read_text() != expected:
                await asyncio.sleep(0.005)
    assert (visitor.cwd / "ran").exists() == (not expected)
    assert not (visitor.cwd / "model-ran").exists()


@pytest.mark.parametrize("mode", ["emacs", "vi"])
async def test_model_uses_an_empty_prompt_and_background_output_survives(visitor, mode):
    await visitor.visit(
        f"set -o {mode}; TAG=kept; (until [ -f go ]; do sleep 0.01; done; "
        "echo late-out''put; touch gone) & touch started\r".encode(),
        b"",
    )
    await visitor.wait_for("started")
    async with asyncio.timeout(5):
        while visitor.shell.busy:
            await asyncio.sleep(0.005)
    result = await visitor.reuse("echo tag-$TAG; echo model-only >/dev/tty")
    assert result == "tag-kept\n\nReturn code: 0"
    (visitor.cwd / "go").touch()
    await visitor.wait_for("gone")
    await visitor.visit(b"", b"drove$ ")
    assert b"late-output" in visitor.seen and b"model-only" not in visitor.seen
    assert b"omitted" not in visitor.seen


async def test_program_with_much_output_keeps_running_while_the_user_is_away(visitor):
    await visitor.visit(b"until [ -f go ]; do sleep 0.01; done; seq 200000; touch done\r", b"")
    (visitor.cwd / "go").touch()
    await visitor.wait_for("done")
    await visitor.visit(b"", b"200000\r\n")
    assert b"[Earlier output omitted]" in visitor.seen and b"\n1000\r" not in visitor.seen
    assert len(visitor.seen) < 300000


async def test_missed_output_under_a_pinned_status_line(visitor):
    # What apt's progress bar does: a scroll region, and jumps to the row below it.
    (visitor.cwd / "apt.py").write_text(
        "import pathlib, time\n"
        "out = lambda s: print(s, end='', flush=True)\n"
        "out('\\0337\\033[1;23r\\0338started\\r\\n')\n"
        "while not pathlib.Path('go').exists(): time.sleep(0.01)\n"
        "for i in range(40):\n"
        "    out(f'Setting up package-{i}\\r\\n\\0337\\033[24;0fProgress {i}\\0338')\n"
        "pathlib.Path('gone').touch(); input()\n"
    )
    await visitor.visit(f"{sys.executable} apt.py\r".encode(), b"started")
    assert b"\x1b7\x1b[r\x1b8" in visitor.seen.partition(b"started")[2]
    (visitor.cwd / "go").touch()
    await visitor.wait_for("gone")
    await visitor.visit(b"", b"package-39")
    region, _, text = visitor.seen.partition(b"Setting up package-0")
    assert region.endswith(b"\x1b7\x1b[1;23r\x1b8")
    assert b"\x1b7\x1b[24;0fProgress 5\x1b8" in text

    # A region measured in another size would freeze part of the screen.
    termios.tcsetwinsize(visitor.slave, (34, 80))
    await visitor.visit(b"", b"rivate terminal |")
    assert b"\x1b[1;23r" not in visitor.seen


async def test_progress_without_line_breaks_keeps_the_final_question(visitor):
    await visitor.visit(
        b"until [ -f go ]; do sleep 0.01; done; for i in {1..30000}; do "
        b"printf '\\r\\033[KDownloading package %s' $i; done; "
        b"printf '\\r\\033[KOverwrite? [y/N] '; touch asked; read\r",
        b"",
    )
    (visitor.cwd / "go").touch()
    await visitor.wait_for("asked")
    await visitor.visit(b"", b"Overwrite? [y/N] ")
    assert b"[Earlier output omitted]" in visitor.seen


async def test_output_before_a_pager_is_not_lost(visitor):
    await visitor.visit(
        b"until [ -f go ]; do sleep 0.01; done; echo RESULT-$((40+2)); "
        b"printf '\\033[?1049hPAGER'; touch paging; read; printf '\\033[?1049l'\r",
        b"",
    )
    (visitor.cwd / "go").touch()
    await visitor.wait_for("paging")
    await visitor.visit(b"", b"\x1b[?1049h")
    assert b"RESULT-42" in visitor.seen.partition(b"\x1b[?1049h")[0]


async def test_shell_that_exits_while_the_user_is_away(visitor):
    fresh = visitor.shell.revision
    await visitor.visit(b"until [ -f go ]; do sleep 0.01; done; echo by''e; exit 3\r", b"")
    assert visitor.shell.revision != fresh
    session = visitor.shell._session
    (visitor.cwd / "go").touch()
    async with asyncio.timeout(10):
        while not session.exited:
            await asyncio.sleep(0.005)
    assert "no open shell" in visitor.shell.parse('{"command": "true", "terminal": "reuse"}')
    assert visitor.shell.revision == fresh and visitor.shell.existing_directory is None
    assert await visitor.visit(b"", b"Handoff ended.") == "Shell closed."
    assert b"bye" in visitor.seen
    assert not visitor.shell.active


async def test_failed_switch_or_stopped_request_keeps_the_shell(visitor, monkeypatch):
    await visitor.visit(b"echo 'unfinished\r", b"> ")
    pid = visitor.shell._session.proc.pid
    with monkeypatch.context() as patch:
        patch.setattr(visitor.shell, "_event", lambda *args, **kwargs: None)
        patch.setattr(asyncio, "timeout", lambda _, real=asyncio.timeout: real(0.05))
        result = await visitor.shell.run(TerminalRequest("", private=True), visitor.cwd)
    assert "handoff failed" in result
    visitor.shell._session._at_prompt = True  # Only Bash's answer now protects the quote.
    stopped = asyncio.create_task(visitor.reuse("true"))
    await asyncio.sleep(0)
    stopped.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopped
    assert psutil.pid_exists(pid) and visitor.shell.active
    await visitor.visit(b"end' > text\r", b"drove$ ")
    assert (visitor.cwd / "text").read_text() == "unfinished\nend\n"


@pytest.mark.parametrize("after_exit", [False, True])
async def test_split_return_key_at_prompt_and_after_exit(visitor, after_exit):
    request = TerminalRequest("exit" if after_exit else "", private=True)
    task = asyncio.create_task(visitor.shell.run(request, visitor.cwd))
    async with asyncio.timeout(5):
        await visitor.expect(b"Handoff ended." if after_exit else b"drove$ ")
        os.write(visitor.master, b"\x1b[93;")
        await asyncio.sleep(0.05)
        os.write(visitor.master, b"5u")
        await task
        if not after_exit:
            assert "Return code: 0" in await visitor.reuse("true")


async def test_unasked_handoff_drops_keys_until_the_user_stops_typing(visitor):
    request = TerminalRequest("read -p 'Na''me: ' n; echo hello-$n", private=True, unasked=True)
    task = asyncio.create_task(visitor.shell.run(request, visitor.cwd))
    async with asyncio.timeout(15):
        await visitor.expect(b"Name: ")
        os.write(visitor.master, b"\x1b[200~CHAT-PASTE\x1b[201~\r")
        for _ in range(8):  # The rest of a chat message.
            os.write(visitor.master, b"no\r")
            await asyncio.sleep(0.05)
        assert b"hello" not in visitor.seen
        await asyncio.sleep(0.8)
        os.write(visitor.master, b"ada\r")
        await visitor.expect(b"hello-ada")
        assert b"CHAT-PASTE" not in visitor.seen
        os.write(visitor.master, b"\x1d")
        assert "Return code: 0" in await task


async def test_unasked_handoff_passes_terminal_answers_and_the_return_key(visitor):
    command = r"""IFS= read -rsn 6 a </dev/tty; printf 'got-%q\n' "$a"; sleep 30"""
    request = TerminalRequest(command, private=True, unasked=True)
    task = asyncio.create_task(visitor.shell.run(request, visitor.cwd))
    async with asyncio.timeout(10):
        await visitor.expect(b"rivate terminal |")
        os.write(visitor.master, b"\x1b[1;1R")  # Programs wait for this cursor report.
        await visitor.expect(b"got-$'\\E[1;1R'")
        os.write(visitor.master, b"\x1d")
        assert "still running" in await task


async def test_shell_approval_ends_with_that_shell(visitor):
    shell = visitor.shell
    assert not shell.trusted
    await visitor.visit(b"", b"drove$ ")
    assert not shell.trusted  # Opening it yourself approves nothing.
    trusted = TerminalRequest("true", private=False, trust_shell=True)
    assert "Return code: 0" in await shell.run(trusted, visitor.cwd)
    assert "Return code: 0" in await visitor.reuse("true")
    assert shell.trusted
    await visitor.visit(b"exit\r", b"Handoff ended")
    assert not shell.trusted
    await visitor.visit(b"", b"drove$ ")
    assert not shell.trusted


async def test_private_shell_reuse_isolates_late_output_and_closes_jobs(tmp_path):
    session = TerminalSession(tmp_path)
    try:
        # Synchronize delayed output with the second command, even on slow CI.
        code, result = await session.reuse(
            "(while [ ! -f go ]; do sleep 0.01; done; echo delayed) & echo first", 5
        )
        assert (code, result) == (0, "first\n")
        code, result = await session.reuse(
            "touch go; wait; printf '\\033[31msecond\\033[0m\\n' >&2; false", 5
        )
        assert (code, result) == (1, "second\n")
        code, result = await session.reuse("sleep 30 & echo $!", 5)
        child = psutil.Process(int(result))
    finally:
        session.close()
    await asyncio.to_thread(child.wait, timeout=5)


async def test_reuse_large_output_preserves_start_and_end(tmp_path):
    session = TerminalSession(tmp_path)
    try:
        code, result = await session.reuse("printf 'first%0500000dlast' 2", 5)
        assert code == 0 and result.startswith("first") and result.endswith("last")
        assert len(result) < 100000
    finally:
        session.close()


@pytest.mark.parametrize("cancel", [True, False], ids=["cancel", "resume"])
async def test_handoff_with_stalled_outer_terminal(tmp_path, monkeypatch, cancel):
    session = TerminalSession(tmp_path)
    master, slave = os.openpty()
    blocked = asyncio.Event()
    write = os.write

    def observe_write(fd, data):
        try:
            return write(fd, data)
        except BlockingIOError:
            if fd == slave:
                blocked.set()
            raise

    with os.fdopen(master, "rb", buffering=0) as reader:
        monkeypatch.setattr(os, "write", observe_write)
        original = termios.tcgetattr(slave)
        os.set_blocking(master, False)
        # A blocking terminal used to freeze cancellation. A nonblocking one
        # lost output on partial writes. Exercise both initial settings.
        os.set_blocking(slave, cancel)
        task = asyncio.create_task(session.handoff("printf 'BEGIN%0262144dEND' 1", slave, slave))
        # A synchronous write can also freeze asyncio's timeout. Hanging up
        # the outer terminal from a separate thread frees that write on failure.
        watchdog = threading.Timer(5, reader.close)
        watchdog.start()
        try:
            async with asyncio.timeout(4):
                # Leave the outer PTY unread until its output queue fills.
                await blocked.wait()
                if cancel:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    output = bytearray()
                    while b"drove$ " not in output:
                        if chunk := reader.read(65536):
                            output.extend(chunk)
                        else:
                            await asyncio.sleep(0.005)
                    assert b"BEGIN" + b"0" * 262143 + b"1END" in output
                    os.write(master, b"\x1d")
                    assert await task == 0
                assert not reader.closed
                assert os.get_blocking(slave) is cancel
                assert termios.tcgetattr(slave) == original
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            watchdog.cancel()
            watchdog.join()
            session.close()
            os.close(slave)
