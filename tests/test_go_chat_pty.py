"""End-to-end interactive Go chat checks. Set DROVE_CHAT_BIN to the built executable."""

import base64
import codecs
import json
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import termios
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil
import pytest

from drove.input_history import load_history
from drove.sessions import latest_session, new_session, save_session
from drove.snapshots import SnapshotStore
from drove.tui.tips import TIPS, Tips

pytestmark = pytest.mark.skipif(not os.environ.get("DROVE_CHAT_BIN"), reason="no Go chat binary")
CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="


class Endpoint(BaseHTTPRequestHandler):
    """Loopback SSE only. A test event makes the streaming window deterministic."""

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.server.catalog_waiting is not None:
            self.server.catalog_waiting.set()
            self.server.catalog_release.wait(timeout=20)
            return
        meta = {
            "chat": True,
            "loaded": True,
            "capabilities": ["vision", "tools"],
            "context_length": 32768,
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "bench", "drove": meta}]}).encode())

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(request)
        msg = request["messages"][-1]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def event(**delta):
            payload = {"choices": [{"index": 0, "delta": delta}]}
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())

        def tool(call_id, name, **args):
            function = {"name": name, "arguments": json.dumps(args)}
            event(
                tool_calls=[{"index": 0, "id": call_id, "type": "function", "function": function}]
            )

        try:
            if msg["role"] == "user" and msg["content"] in ("ask", "interrupt"):
                if msg["content"] == "interrupt":
                    event(content="waiting for approval test")
                    if not self.server.release.wait(timeout=20):
                        return
                tool("write", "write_file", path="approval.txt", content="allowed")
            elif msg["role"] == "user" and msg["content"] == "inspect log":
                tool("read-log", "read_file", path="build.log")
            elif msg.get("tool_call_id") == "read-log":
                match = re.search(r"output_id=([a-f0-9]+)", msg["content"])
                tool(
                    "inspect", "read_tool_output", output_id=match[1] if match else "", query="FAIL"
                )
            elif msg["role"] == "user" and msg["content"] in ("handoff", "reuse"):
                mode = msg["content"]
                if self.server.delayed:
                    event(content="waiting for approval test")
                    if not self.server.release.wait(timeout=20):
                        return
                tool(mode, "shell_execute", terminal=mode, **self.server.shell_args)
            elif msg["content"] in ("hold", "stop"):
                event(content="**BeforePause**" if msg["content"] == "hold" else "StopPoint")
                if not self.server.release.wait(timeout=20):
                    return
                event(content=" AfterPause")
            elif msg["content"] == "long":
                event(content="\n".join(f"ScrollLine{i:02d}" for i in range(60)))
            else:
                event(content=f"ReplyNumber{len(self.server.requests)}")
            self.wfile.write(b"data: [DONE]\n\n")
        except BrokenPipeError, ConnectionResetError:
            # Stopping the response closes the client first.
            pass


class Terminal:
    def __init__(self, process, master, server, cwd):
        self.process, self.master, self.server, self.cwd = process, master, server, cwd
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.output = ""
        self.raw_history = ""
        self.requests = server.requests

    def send(self, keys):
        self.output = ""
        os.write(self.master, keys.encode())

    def expect(self, marker, *, raw=False, timeout=10):
        deadline = time.monotonic() + timeout
        while marker not in (self.output if raw else CSI.sub("", self.output)):
            if time.monotonic() >= deadline or self.process.poll() is not None:
                pytest.fail(
                    f"Expected {marker!r}, last output: {CSI.sub('', self.output)[-1000:]!r}"
                )
            if select.select([self.master], [], [], 0.1)[0]:
                chunk = self.decoder.decode(os.read(self.master, 65536))
                self.output += chunk
                self.raw_history += chunk
        self.output = (self.output if raw else CSI.sub("", self.output)).partition(marker)[2]

    def quit(self):
        if self.process.poll() is None:
            self.send("\x11")  # Ctrl+Q
        assert self.process.wait(timeout=10) == 0


@pytest.fixture
def chat(tmp_path, request):
    binary = Path(os.environ["DROVE_CHAT_BIN"])
    assert binary.is_absolute() and binary.is_file()
    cwd = tmp_path / "project"
    cwd.mkdir()
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "LANG": "C.UTF-8",
        "TERM": "xterm-256color",
        "DROVE_CONFIG": str(tmp_path / "config.toml"),
        "DROVE_CHAT_BIN": str(binary),
        "DROVE_CHAT_HISTORY_FILE": str(tmp_path / "history.json"),
        "DROVE_SESSIONS_DIR": str(tmp_path / "sessions"),
        "DROVE_SNAPSHOTS": "false",
        "DROVE_CHECK_UPDATES": "false",
        "DROVE_CHAT_NOTIFY": "off",
    }
    if getattr(request, "param", None) == "snapshots":
        env["DROVE_SNAPSHOTS"] = "true"
        env["DROVE_SNAPSHOTS_DIR"] = str(tmp_path / "snapshots")
    if getattr(request, "param", None) == "bell":
        env.update(DROVE_CHAT_NOTIFY="bell", DROVE_CHAT_NOTIFY_AFTER_SECONDS="1")
    if getattr(request, "param", None) == "tips":
        Tips(uses={k: 3 for k in TIPS if k != "palette"}).save(tmp_path / "config.toml.tips.json")
    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        server.requests = []
        server.shell_args = {}
        server.delayed = False
        server.release = threading.Event()
        server.catalog_waiting = None
        server.catalog_release = threading.Event()
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        master, slave = os.openpty()
        try:
            termios.tcsetwinsize(slave, (36, 110))
            original = termios.tcgetattr(slave)
            endpoint = f"http://127.0.0.1:{server.server_port}"
            cli = Path(sys.executable).with_name("drove")
            picker = getattr(request, "param", None) == "picker"
            argv = [cli, "chat", "--endpoint", endpoint]
            if not picker:
                argv.append("bench")
            if getattr(request, "param", None) == "skip-permissions":
                argv.append("--dangerously-skip-permissions")
            if getattr(request, "param", None) in {"start-project", "resume-project"}:
                (cwd / ".git").mkdir()
                (cwd / "AGENTS.md").write_text("Use make test.")
            if getattr(request, "param", None) == "resume-project":
                session = new_session("bench", endpoint=endpoint, cwd=cwd)
                session.messages = [
                    {"role": "user", "content": "Earlier question"},
                    {"role": "assistant", "content": "Earlier reply"},
                ]
                save_session(tmp_path / "sessions", session)
                argv.extend(["--resume", session.id])
            with subprocess.Popen(
                argv,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                cwd=cwd,
                env=env,
                start_new_session=True,
            ) as process:
                term = Terminal(process, master, server, cwd)
                term.slave = slave
                try:
                    if picker:
                        term.expect("Choose a model")
                        term.send("ben\r")
                        term.expect("\x1b[?1049l", raw=True)  # picker releases the alternate screen
                    term.expect("Message…")
                    assert not termios.tcgetattr(slave)[3] & termios.ECHO
                    yield term
                    if getattr(request, "param", None) == "crash":
                        assert process.wait(timeout=10) == 1
                    else:
                        term.quit()
                    assert termios.tcgetattr(slave) == original
                finally:
                    server.release.set()
                    server.catalog_release.set()
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
        finally:
            os.close(master)
            os.close(slave)
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("chat", ["tips"], indirect=True)
def test_go_tip_retires_after_three_palette_opens(chat, tmp_path):
    hint = TIPS["palette"]
    assert hint in CSI.sub("", chat.raw_history)
    for use in range(1, 4):
        chat.send("\x10")  # Ctrl+P
        chat.expect("Command palette")
        chat.send("\x10")
        chat.expect("Ask a question, edit files")
        if use < 3:
            chat.expect(hint)
    # A full redraw on the first turn must leave the bottom row free.
    before_turn = len(chat.raw_history)
    chat.send("hello\r")
    chat.expect("Finished")
    chat.quit()
    assert Tips.load(tmp_path / "config.toml.tips.json").uses["palette"] == 3
    assert hint not in CSI.sub("", chat.raw_history[before_turn:])


@pytest.mark.parametrize("chat", ["picker"], indirect=True)
def test_go_chat_startup_picker_and_narrow_stats(chat):
    chat.send("\x1bOQ")  # F2 below 120 columns shows stats in a dialog.
    chat.expect("Session stats")
    chat.send("\x1bOQ")
    chat.expect("Ask a question, edit files")
    chat.send("picked\r")
    chat.expect("ReplyNumber1")
    assert chat.requests[0]["model"] == "bench"


def test_go_chat_legacy_session_needs_confirmation(chat, tmp_path):
    sessions = tmp_path / "sessions"
    session = new_session("bench", cwd=chat.cwd)
    session.messages = [
        {"role": "user", "content": "LegacyQuestion"},
        {"role": "assistant", "content": "LegacyResponse"},
    ]
    save_session(sessions, session)
    for choice in ("n", "y"):
        chat.send("/sessions\r")
        chat.expect("[legacy]")
        chat.send("\r")
        chat.expect("Assign saved conversation")
        chat.send(choice)
        if choice == "n":
            chat.expect("Message…")
            assert latest_session(sessions, "bench").endpoint is None
        else:
            chat.expect("LegacyResponse")
            endpoint = f"http://127.0.0.1:{chat.server.server_port}"
            assert latest_session(sessions, "bench").endpoint == endpoint
    assert chat.requests == []


def test_go_chat_commands_find_and_history(chat, tmp_path):
    chat.send("/plan\r")
    chat.expect("No active plan yet.")
    chat.send("\x1b")
    chat.expect("Message…")
    chat.send("/plan on\r")
    chat.expect("Plan mode is on")
    chat.send("/plan off\r")
    chat.expect("Plan mode is off")
    chat.send("\x1bOP")  # F1
    chat.expect("F1 this help")
    chat.send("\x06Ctrl+End")  # Ctrl+F
    chat.expect("1/1")
    chat.send("\x1b")
    chat.expect("Message…")
    chat.send("alpha\x1b[13;2ubeta\r")  # Shift+Enter via CSI-u
    chat.expect("ReplyNumber1")
    assert chat.requests[0]["messages"][-1]["content"] == "alpha\nbeta"
    chat.send("replace this draft\x12")  # Ctrl+R
    chat.expect("Search sent messages")
    chat.send("alp\r")
    chat.expect("❯ alpha")
    chat.send("!\r")
    chat.expect("ReplyNumber2")
    assert chat.requests[1]["messages"][-1]["content"] == "alpha\nbeta!"
    assert load_history(tmp_path / "history.json") == ["alpha\nbeta", "alpha\nbeta!"]
    chat.send("/rename\r")
    chat.expect("Use /rename NAME")
    chat.send(" Fixture\r")  # The rejected command should still be the draft.
    chat.expect("Conversation renamed")
    chat.send("/save\r")
    chat.expect("Session saved")
    chat.send("/resume\r")
    chat.expect("Saved conversations")
    chat.send("\x1b")
    chat.expect("Message…")


def test_go_palette_while_streaming_and_checkpoint_preview(chat):
    chat.send("hold\r")
    chat.expect("BeforePause")
    chat.send("draft\x10dashboard\r")
    chat.expect("Live inference")
    chat.server.release.set()
    chat.expect("Last stream")
    chat.send("\x1b")
    chat.expect("❯ draft")
    chat.send("\x10timer\r30s\r")
    chat.expect("Timer ")
    chat.send("\x10stopwatch\r")
    chat.expect("Stopwatch ")
    chat.send("\x10checkpoints\r")
    chat.expect("Chat only · hold")
    chat.send("hold\r")
    chat.expect("Finish your current draft")
    chat.send("\r")
    chat.expect("ReplyNumber2")
    assert chat.requests[1]["messages"][-1]["content"] == "draft"


@pytest.mark.parametrize("chat", ["snapshots"], indirect=True)
def test_go_checkpoint_cannot_restore_another_session_workspace(chat, tmp_path):
    endpoint = f"http://127.0.0.1:{chat.server.server_port}"
    other = new_session("bench", cwd=chat.cwd, endpoint=endpoint)
    other.name = "OtherSession"
    marker = chat.cwd / "marker.txt"
    marker.write_text("OtherSession workspace")
    snapshot = SnapshotStore(tmp_path / "snapshots", chat.cwd).snapshot()
    other.messages = [
        {"role": "user", "content": "OtherQuestion", "snapshot": snapshot},
        {"role": "assistant", "content": "OtherReply"},
    ]
    save_session(tmp_path / "sessions", other)
    marker.write_text("Current workspace")
    chat.send("ThisQuestion\r")
    chat.expect("Finished")
    chat.send("\x10checkpoints\r")
    chat.expect("Files + chat · ThisQuestion")
    chat.send("ThisQuestion\r")
    chat.expect("❯ /undo 1")
    chat.send("\x10/sessions\r")
    chat.expect("Saved conversations")
    chat.send("OtherSession\r")
    chat.expect("OtherReply")
    chat.expect("Message…")
    chat.send("\r\x10checkpoints\r")
    chat.expect("Files + chat · OtherQuestion")
    assert marker.read_text() == "Current workspace"
    # A fresh selection and explicit confirmation can still restore this snapshot.
    chat.send("OtherQuestion\r")
    chat.expect("❯ /undo 1")
    chat.send("\r")
    chat.expect("Rewound")
    assert marker.read_text() == "OtherSession workspace"


def test_go_palette_workspace_path(chat):
    (chat.cwd / "notes.md").write_text("only insert the path")
    chat.send("review\x10workspace\r")
    chat.expect("notes.md")
    chat.send("ntsm\r\r")
    chat.expect("ReplyNumber1")
    assert chat.requests[0]["messages"][-1]["content"] == "review notes.md"


def test_go_palette_sampling_reaches_chat_and_can_be_reset(chat):
    chat.send("\x10parameters\rtemperature\r0.35\r")
    chat.send("\x10parameters\rtop p\r0.94\rfirst\r")
    chat.expect("Finished")
    assert chat.requests[0]["temperature"] == 0.35
    assert chat.requests[0]["top_p"] == 0.94
    chat.send("\x10parameters\rtemp\r\rsecond\r")
    chat.expect("ReplyNumber2")
    assert "temperature" not in chat.requests[1]
    assert chat.requests[1]["top_p"] == 0.94


def test_go_chat_queue_takeback_and_cancel(chat):
    chat.send("hold\r")
    chat.expect("BeforePause")
    chat.send("queued\r")
    chat.expect("cancel queued")
    chat.send("\x1b[A")
    chat.expect("❯ queued")
    chat.send("Again\r")
    chat.expect("cancel queued")
    assert len(chat.requests) == 1
    chat.server.release.set()
    chat.expect("ReplyNumber2")
    assert chat.requests[1]["messages"][-1]["content"] == "queuedAgain"
    assert chat.requests[1]["messages"][-2]["content"] == "**BeforePause** AfterPause"
    chat.server.release.clear()
    chat.send("stop\r")
    chat.expect("StopPoint")
    chat.send("\x1b")
    chat.expect("Stopped")


def test_go_chat_files_and_image_paste(chat):
    (chat.cwd / "cat image.png").write_bytes(base64.b64decode(PNG))
    (chat.cwd / "notes.md").write_text("only insert the path")
    chat.send("\x1b[200~'cat image.png'\x1b[201~")
    chat.expect("cat image.png")
    chat.send("inspect @not")
    chat.expect("notes.md")
    chat.send("\t\r")
    chat.expect("ReplyNumber1")
    text, attachment = chat.requests[0]["messages"][-1]["content"]
    assert text == {"type": "text", "text": "inspect notes.md"}
    assert attachment["image_url"]["url"] == "data:image/png;base64," + PNG


def test_go_chat_paste_before_enter_in_queued_message(chat):
    chat.send("hold\r")
    chat.expect("BeforePause")
    # One terminal write. Enter must not overtake the file check in Python.
    chat.send("review \x1b[200~the missing file foo.png\x1b[201~\r")
    chat.expect("cancel queued")
    chat.server.release.set()
    chat.expect("ReplyNumber2")
    chat.send("next\r")
    chat.expect("ReplyNumber3")
    assert [r["messages"][-1]["content"] for r in chat.requests] == [
        "hold",
        "review the missing file foo.png",
        "next",
    ]


@pytest.mark.parametrize("caption", ["", "inspect"], ids=["image-only", "with-caption"])
def test_go_chat_image_drop_and_immediate_enter(chat, caption):
    (chat.cwd / "photo.png").write_bytes(base64.b64decode(PNG))
    chat.send(caption + "\x1b[200~photo.png\x1b[201~\r")
    chat.expect("ReplyNumber1")
    *text, image = chat.requests[0]["messages"][-1]["content"]
    assert text == ([{"type": "text", "text": caption}] if caption else [])
    assert image["image_url"]["url"] == "data:image/png;base64," + PNG


def test_image_command_precedes_immediate_caption(chat):
    (chat.cwd / "photo.png").write_bytes(base64.b64decode(PNG))
    chat.send("/image photo.png\rdescribe it\r")
    chat.expect("ReplyNumber1")
    text, image = chat.requests[0]["messages"][-1]["content"]
    assert text == {"type": "text", "text": "describe it"}
    assert image["image_url"]["url"] == "data:image/png;base64," + PNG


def test_can_deny_tool_during_image_lookup(chat):
    (chat.cwd / "photo.png").write_bytes(base64.b64decode(PNG))
    chat.send("interrupt\r")
    chat.expect("waiting for approval test")
    chat.server.catalog_waiting = threading.Event()
    chat.send("\x1b[200~photo.png\x1b[201~")
    assert chat.server.catalog_waiting.wait(timeout=3)
    chat.server.release.set()
    chat.expect("Write approval.txt")
    chat.send("\x1b")
    chat.expect("ReplyNumber2", timeout=3)
    assert "denied by user" in chat.requests[1]["messages"][-1]["content"]
    assert not (chat.cwd / "approval.txt").exists()


@pytest.mark.parametrize("key", ["\x1b", "\x11"], ids=["esc", "ctrl-q"])
def test_go_chat_interrupt_during_vision_lookup(chat, key):
    (chat.cwd / "photo.png").write_bytes(base64.b64decode(PNG))
    chat.send("hold\r")
    chat.expect("BeforePause")
    chat.server.catalog_waiting = threading.Event()
    chat.send("\x1b[200~photo.png\x1b[201~")
    assert chat.server.catalog_waiting.wait(timeout=3)
    # The catalog request times out after five seconds. Stop and quit must
    # work while both it and the streaming response are still blocked.
    chat.send(key)
    if key == "\x1b":
        chat.expect("Stopped", timeout=3)
    else:
        assert chat.process.wait(timeout=3) == 0
    assert len(chat.requests) == 1


def test_go_chat_shell_output_scope(chat):
    chat.send("!!printf 'private_%s' output\r")
    chat.expect("private_output")
    chat.send("!printf 'shared_%s' output\r")
    chat.expect("shared_output")
    chat.send("explain\r")
    chat.expect("ReplyNumber1")
    content = chat.requests[0]["messages"][-1]["content"]
    assert "private_output" not in content
    assert "shared_output" in content and content.endswith("explain")
    chat.send("\\!literal\r")
    chat.expect("ReplyNumber2")
    assert chat.requests[1]["messages"][-1]["content"] == "!literal"


def _open_private_shell(chat):
    chat.send("/shell\r")
    chat.expect("drove$ ")
    chat.send("echo $$ > shell.pid\r")
    chat.expect("drove$ ")
    return psutil.Process(int((chat.cwd / "shell.pid").read_text()))


def _wait_for_prompt(chat):
    """Wait until Bash edits a command line, without looking at the shell's output."""
    tty = os.open((chat.cwd / "shell.tty").read_text().strip(), os.O_RDWR | os.O_NOCTTY)
    try:
        deadline = time.monotonic() + 5
        while termios.tcgetattr(tty)[3] & termios.ICANON:
            assert time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        os.close(tty)


@pytest.mark.parametrize("end", ["/shell close", "/new"])
def test_go_chat_private_shell_lifetime(chat, end):
    shell = _open_private_shell(chat)
    chat.send("export TAG=local; cd ..\r")
    chat.expect("drove$ ")
    chat.send("\x1d")  # Ctrl+] returns control without terminating Bash.
    chat.expect("Message…")

    chat.send("\x1d")  # The same key goes back.
    chat.expect("drove$ ")
    chat.send('printf "resumed-%s-%s-%s\\n" "$$" "$TAG" "$PWD"\r')
    chat.expect(f"resumed-{shell.pid}-local-{chat.cwd.parent}")
    chat.expect("drove$ ")
    chat.send("\x1d")
    chat.expect("Message…")
    chat.send(end + "\r")
    if end == "/shell close":
        chat.expect("Shell closed.")
    shell.wait(timeout=5)
    assert chat.requests == []


@pytest.mark.parametrize("unexpected", [False, True])
def test_go_chat_private_shell_exit_returns_to_chat(chat, unexpected):
    shell = _open_private_shell(chat)
    if unexpected:
        chat.send("read -rsp 'Type''Dummy>' k\r")
        chat.expect("TypeDummy>")
        shell.kill()
    else:
        chat.send("exit\r")
    chat.expect("Handoff ended. Press Ctrl+] to return")
    chat.send("dummy-late-input\r\x1d")
    chat.expect("Message…")
    shell.wait(timeout=5)
    chat.send("back from Bash\r")
    chat.expect("ReplyNumber1")
    assert chat.requests[0]["messages"][-1]["content"] == "back from Bash"


def test_go_chat_private_shell_exit_stops_background_job(chat):
    shell = _open_private_shell(chat)
    # Make the job survive terminal hangup so cleanup must find it after Bash exits.
    chat.send(
        """sh -c 'trap "" HUP; echo $$ > job.pid; printf "Job%s" "-ready"; exec sleep 30' &\r"""
    )
    chat.expect("Job-ready")
    job = psutil.Process(int((chat.cwd / "job.pid").read_text()))
    try:
        assert job.ppid() == shell.pid
        chat.send("exit\r")
        chat.expect("Handoff ended. Press Ctrl+] to return")
        chat.send("\x1d")
        chat.expect("Message…")
        shell.wait(timeout=5)
        job.wait(timeout=5)
        assert chat.requests == []
    finally:
        if job.is_running():
            job.kill()


def test_go_chat_handoff_to_replacement_process(chat, tmp_path):
    # exec closes Bash's control socket before the interactive program reads input.
    chat.server.shell_args["command"] = (
        """exec /bin/sh -c 'stty -echo; printf "Exec%s " ">"; read -r value; stty echo; """
        """printf "\\nprivate-length-%s\\n" "${#value}"; exit 7'"""
    )
    chat.send("handoff\r")
    chat.expect("Open the interactive shell for this")
    chat.send("y")
    chat.expect("Exec> ")
    secret = "dummy-private-input"
    chat.send(secret + "\r")
    private_output = f"private-length-{len(secret)}"
    chat.expect(private_output)
    chat.expect("Handoff ended. Press Ctrl+] to return")
    assert len(chat.requests) == 1
    chat.send("dummy-late-input\r\x1d")
    chat.expect("ReplyNumber2")
    assert "Return code: 7" in chat.requests[1]["messages"][-1]["content"]

    chat.server.shell_args["command"] = "touch rejected"
    chat.send("reuse\r")
    chat.expect("ReplyNumber4")
    assert "no open shell" in chat.requests[3]["messages"][-1]["content"]
    assert not (chat.cwd / "rejected").exists()
    chat.quit()
    assert load_history(tmp_path / "history.json") == ["handoff", "reuse"]
    saved = latest_session(tmp_path / "sessions", "bench")
    assert saved is not None
    for private in ("dummy-private-input", private_output, "dummy-late-input"):
        assert private not in json.dumps(chat.requests)
        assert private not in json.dumps(saved.messages)


def test_shell_exit_preserves_original_handoff_status(chat):
    chat.server.shell_args["command"] = "false"
    chat.send("handoff\r")
    chat.expect("Open the interactive shell for this")
    chat.send("y")
    chat.expect("drove$ ")
    chat.send("exit 0\r")
    chat.expect("Handoff ended. Press Ctrl+] to return")
    chat.send("\x1d")
    chat.expect("ReplyNumber2")
    assert "Return code: 1" in chat.requests[1]["messages"][-1]["content"]


def test_unexpected_handoff_exit_waits_for_explicit_return(chat, tmp_path):
    chat.server.shell_args["command"] = "exit 1"
    chat.send("handoff\r")
    chat.expect("Open the interactive shell for this")
    chat.send("y")
    chat.expect("Handoff ended. Press Ctrl+] to return")
    assert len(chat.requests) == 1
    chat.send("dummy-late-input\r\x1d")
    chat.expect("ReplyNumber2")
    chat.send("continue\r")
    chat.expect("ReplyNumber3")
    assert chat.requests[-1]["messages"][-1]["content"] == "continue"
    assert "dummy-late-input" not in chat.raw_history
    assert load_history(tmp_path / "history.json") == ["handoff", "continue"]


def test_go_chat_leaves_a_running_program_and_returns_to_it(chat):
    shell = _open_private_shell(chat)
    # The program reads one line before the user leaves and another after.
    chat.send(
        """sh -c 'echo $$ > job.pid; printf "Ready%s" ">"; read -r a; while [ ! -f go ]; do """
        """sleep 0.02; done; echo "missed-$a"; touch gone; read -r b; echo "got-$b"'\r"""
    )
    chat.expect("Ready>")
    job = psutil.Process(int((chat.cwd / "job.pid").read_text()))
    chat.send("first\r\x1d")
    chat.expect("Still running")
    chat.send("draft")
    chat.expect("draft")
    assert job.is_running() and shell.is_running()

    (chat.cwd / "go").touch()
    deadline = time.monotonic() + 5
    while not (chat.cwd / "gone").exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    chat.send("\x1d")
    chat.expect("Back in the private terminal")
    chat.expect("missed-first")
    chat.send("second\r")
    chat.expect("got-second")
    chat.expect("drove$ ")
    chat.send("half typed\x1b\x1d")  # An unfinished key sequence cannot swallow Ctrl+].
    chat.expect("draft")  # Opening the shell keeps the message being written.
    chat.send("\x1d")
    chat.expect("drove$ half typed")
    chat.send("\x1d")
    chat.expect("draft")
    chat.send("\x15")
    assert chat.requests == []


def test_go_chat_leaves_a_full_screen_program(chat):
    _open_private_shell(chat)
    # Raw mode, keys reported in the Kitty protocol, and input it never reads.
    (chat.cwd / "full.py").write_text(
        "import os, signal, time, tty\n"
        "tty.setraw(0)\n"
        "size = lambda *_: print('Size%dx%d' % os.get_terminal_size(), flush=True)\n"
        "signal.signal(signal.SIGWINCH, size)\n"
        "print('\\033[?1049h\\033[>1u\\033[?1000hFull-screen', flush=True)\n"
        "while True: time.sleep(1)\n"
    )
    chat.send(f"{shlex.quote(sys.executable)} full.py\r")
    chat.expect("Full-screen")
    chat.send("x" * 100000 + "\x1b[93;5u")
    chat.expect("\x1b[<1u", raw=True)
    chat.expect("\x1b[?1049l", raw=True)
    chat.expect("Still running")
    chat.send("\x1d")
    chat.expect("\x1b[?1049h\x1b[>1u", raw=True)
    chat.expect("\x1b[?1000h", raw=True)
    chat.expect("Size110x36")  # The program is told to repaint, at the real size.
    chat.send("\x1b[93;")
    time.sleep(0.05)
    chat.send("5u")  # A slow connection can split the key.
    chat.expect("Still running")
    chat.send("/shell close\r")
    chat.expect("Shell closed.")


def test_go_chat_returns_from_a_running_handoff(chat):
    chat.server.shell_args["command"] = (
        "tty > shell.tty; until [ -f go ]; do sleep 0.02; done; echo late-output; false"
    )
    chat.send("handoff\r")
    chat.expect("Open the interactive shell for this")
    chat.send("y")
    chat.expect("private terminal")
    chat.send("\x1d")
    chat.expect("ReplyNumber2")
    result = chat.requests[1]["messages"][-1]["content"]
    assert "still running" in result and "Return code" not in result

    # The model cannot type into the user's program, and does not ask to.
    chat.server.shell_args["command"] = "echo shared; printf 'tty-%s' only >/dev/tty"
    for number, mode in ((4, "reuse"), (6, "handoff")):
        chat.send(mode + "\r")
        chat.expect(f"ReplyNumber{number}")
        assert "shell is busy" in chat.requests[number - 1]["messages"][-1]["content"]

    # The user can go back while the model replies.
    chat.send("hold\r")
    chat.expect("BeforePause")
    chat.send("/shell\r")
    chat.expect("Back in the private terminal")
    chat.send("\x1d")
    chat.expect("Still running")
    chat.server.release.set()
    chat.expect("AfterPause")
    (chat.cwd / "go").touch()

    _wait_for_prompt(chat)
    chat.send("reuse\r")
    chat.expect("Run this command in the interactive")
    chat.send("y")
    chat.expect("ReplyNumber9")
    result = chat.requests[8]["messages"][-1]["content"]
    assert "shared" in result and "late-output" not in result
    chat.send("\x1d")
    chat.expect("late-output")  # The user still sees what finished in the meantime.
    chat.expect("Drove private terminal")
    assert "tty-only" not in chat.raw_history
    chat.send("\x1d")
    chat.expect("Message…")


def _request_during_visit(chat, message, wait=0):
    """Open the shell while the model prepares *message*'s tool call."""
    chat.server.release.clear()
    chat.send(message + "\r")
    chat.expect("waiting for approval test")
    chat.send("\x1d")
    chat.expect("drove$ ")
    time.sleep(wait)  # Chat only rings for a turn that ran this long.
    chat.server.release.set()


@pytest.mark.parametrize("chat", ["bell"], indirect=True)
def test_approval_that_arrives_during_a_visit_waits_for_the_user(chat):
    _request_during_visit(chat, "interrupt", wait=1.1)
    chat.expect("\x07", raw=True)  # Chat rings while it cannot draw.
    chat.send("\x1d")
    chat.expect("Write approval.txt")
    chat.send("yes, it is done")  # Typed before reading the prompt.
    chat.expect("yes, it is done")
    assert not (chat.cwd / "approval.txt").exists() and len(chat.requests) == 1
    chat.send("\x1d")
    chat.expect("Answer or close the prompt")
    chat.send("\t")
    chat.send("y")
    chat.expect("ReplyNumber2")
    assert (chat.cwd / "approval.txt").exists()
    chat.send("\x15")


@pytest.mark.parametrize("chat", ["bell"], indirect=True)
@pytest.mark.parametrize("mode", ["reuse", "handoff"])
def test_shell_request_during_a_visit_rings_once(chat, mode):
    _open_private_shell(chat)
    chat.send("\x1d")
    chat.expect("Message…")
    chat.server.shell_args["command"] = "true"
    chat.server.delayed = True
    _request_during_visit(chat, mode, wait=1.1)
    chat.expect("\x07", raw=True)
    rung = chat.raw_history.count("\x07")
    chat.send("\x1d")
    chat.expect("deny")
    # A bell is written before the prompt that came with it is drawn.
    assert chat.raw_history.count("\x07") == rung
    chat.send("\t")
    chat.send("n")
    chat.expect("ReplyNumber2")


def test_shell_approval_names_the_directory_the_user_left(chat):
    (chat.cwd / "dir2").mkdir()
    _open_private_shell(chat)
    chat.send("\x1d")
    chat.expect("Message…")
    chat.server.shell_args["command"] = "touch ran-it"
    chat.server.delayed = True
    _request_during_visit(chat, "reuse")
    time.sleep(0.3)  # The model's request arrives now.
    chat.send("cd dir2; echo mov''ed\r")
    chat.expect("moved")
    chat.expect("drove$ ")
    chat.send("\x1d")
    chat.expect("Run this command in the interactive")
    chat.expect("dir2")  # The command must not contain this name.
    chat.send("\t")
    chat.send("y")
    chat.expect("ReplyNumber2")
    assert (chat.cwd / "dir2" / "ran-it").exists()


def test_go_chat_reuse_timeout_closes_shell(chat):
    shell = _open_private_shell(chat)
    chat.send("\x1d")
    chat.expect("Message…")
    chat.server.shell_args = {"command": "sleep 30", "timeout": 1}
    chat.send("reuse\r")
    chat.expect("Run this command in the interactive")
    chat.send("y")
    chat.expect("ReplyNumber2")
    assert "timed out after 1s" in chat.requests[1]["messages"][-1]["content"]
    shell.wait(timeout=5)

    chat.server.shell_args = {"command": "touch rejected"}
    chat.send("reuse\r")
    chat.expect("ReplyNumber4")
    assert "no open shell" in chat.requests[3]["messages"][-1]["content"]
    assert not (chat.cwd / "rejected").exists()


def test_go_chat_private_handoff_and_approved_reuse(chat, tmp_path):
    # Split the prompt so neither the approval preview nor command echo can match it.
    chat.server.shell_args["command"] = (
        "[[ -t 0 && -t 1 && -t 2 ]] && read -rsp 'Secret''> ' data </dev/tty && "
        """printf '\\nprivate-length-%s\\n' "${#data}" && unset data"""
    )
    chat.send("handoff\r")
    chat.expect("Open the interactive shell for this")
    chat.send("y")
    chat.expect("Secret> ")
    secret = "dummy-private-input"
    chat.send(secret + "\r")
    private_output = f"private-length-{len(secret)}"
    chat.expect(private_output)
    chat.expect("drove$ ")
    assert secret not in chat.raw_history
    # The user's final status must not replace the requested command's exit code.
    chat.send("original_pid=$$; export RESUME_TAG=ready; echo user-terminal-only; false\r")
    chat.expect("drove$ ")
    assert len(chat.requests) == 1
    chat.send("\x1d")
    chat.expect("ReplyNumber2")
    result = chat.requests[1]["messages"][-1]
    assert result["role"] == "tool" and result["tool_call_id"] == "handoff"
    assert "Return code: 0" in result["content"]
    # Without this, models send every later command to the user's shell.
    assert "Omit terminal for further commands" in result["content"]

    chat.server.shell_args["command"] = 'test "$$" = "$original_pid" && echo "shared-$RESUME_TAG"'
    chat.send("reuse\r")
    chat.expect("Run this command in the interactive")
    chat.send("y")
    chat.expect("ReplyNumber4")
    result = chat.requests[3]["messages"][-1]
    assert result["role"] == "tool" and result["tool_call_id"] == "reuse"
    assert "shared-ready" in result["content"]
    chat.quit()

    assert load_history(tmp_path / "history.json") == ["handoff", "reuse"]
    saved = latest_session(tmp_path / "sessions", "bench")
    assert saved is not None
    bash_history = tmp_path / ".bash_history"
    for private in (secret, private_output, "user-terminal-only"):
        assert private not in json.dumps(chat.requests)
        assert private not in json.dumps(saved.messages)
        assert not bash_history.exists() or private not in bash_history.read_text()


def test_go_chat_denied_handoff_never_starts_command(chat):
    chat.server.shell_args["command"] = "touch rejected"
    chat.send("handoff\r")
    chat.expect("Open the interactive shell for this")
    chat.send("n")
    chat.expect("ReplyNumber2")
    assert "denied by user" in chat.requests[1]["messages"][-1]["content"]
    assert not (chat.cwd / "rejected").exists()


@pytest.mark.parametrize("chat", ["skip-permissions"], indirect=True)
def test_shell_requests_run_without_asking_when_permissions_are_off(chat):
    chat.server.shell_args["command"] = "TAG=kept"
    chat.send("handoff\r")
    chat.expect("drove$ ")
    chat.send("\x1d")
    chat.expect("ReplyNumber2")
    chat.server.shell_args["command"] = 'echo "tag-$TAG"'
    chat.send("reuse\r")
    chat.expect("ReplyNumber4")
    assert "tag-kept" in chat.requests[3]["messages"][-1]["content"]


def test_shell_approval_can_last_until_that_shell_closes(chat):
    chat.server.shell_args["command"] = "TAG=kept"
    chat.send("handoff\r")
    chat.expect("Open the interactive shell for this")
    chat.send("s")
    chat.expect("drove$ ")
    chat.send("\x1d")
    chat.expect("ReplyNumber2")
    chat.server.shell_args["command"] = 'echo "tag-$TAG"'
    chat.send("reuse\r")
    chat.expect("ReplyNumber4")
    assert "tag-kept" in chat.requests[3]["messages"][-1]["content"]
    chat.send("/shell close\r")
    chat.expect("Shell closed.")
    chat.send("handoff\r")
    chat.expect("Open the interactive shell for this")
    chat.send("n")
    chat.expect("ReplyNumber6")


def test_permissions_window_sets_a_tool_and_saves_the_default(chat, tmp_path):
    chat.send("/permissions\r")
    chat.expect("Permissions · this conversation")
    chat.send("a")
    chat.expect("nothing asks")
    chat.send("\x1b[B\x1b[B")  # Down to Edit files, open it and choose for Write file.
    chat.expect("Enter tools")
    chat.send("\r")
    chat.expect("Write file")
    chat.send("\x1b[B\x1b[D")
    chat.expect("always asks")
    chat.send("\x04")
    chat.expect("Allow all tools except Write file")
    config = tomllib.loads((tmp_path / "config.toml").read_text())
    assert config["chat_permissions"] == "allow-all"
    assert config["chat_tool_permissions"] == {"write_file": "ask"}
    chat.send("ask\r")
    chat.expect("Write approval.txt")
    chat.send("n")
    chat.expect("ReplyNumber2")
    assert not (chat.cwd / "approval.txt").exists()


def test_go_chat_inspects_only_requested_lines_of_a_large_result(chat):
    passing = "all checks for this package passed\n" * 80
    (chat.cwd / "build.log").write_text(passing + "red herring\nFAIL at upload\n" + passing)
    chat.send("inspect log\r")
    chat.expect("ReplyNumber3")
    preview = chat.requests[1]["messages"][-1]["content"]
    assert "read_tool_output" in preview and "FAIL" not in preview
    assert "FAIL at upload" in chat.requests[2]["messages"][-1]["content"]
    assert "red herring" not in json.dumps(chat.requests)
    assert "[?]" in CSI.sub("", chat.raw_history)
    chat.send("\x0f")  # Ctrl+O
    chat.expect("Finds text or lines in a saved result")
    chat.expect("Output ID")
    chat.expect("Query")
    chat.expect("FAIL at upload")
    assert 'Arguments: {"output_id"' not in CSI.sub("", chat.raw_history)


@pytest.mark.parametrize("decision", ["n", "\x1b", "y"], ids=["deny", "escape", "allow-once"])
def test_go_chat_tool_approval(chat, decision):
    chat.send("ask\r")
    chat.expect("Write approval.txt")
    target = chat.cwd / "approval.txt"
    assert not target.exists()
    # A pasted grant must never approve a pending write. The explicit key decides.
    chat.send("\x1b[200~y\x1b[201~" + decision)
    chat.expect("ReplyNumber2")
    result = chat.requests[1]["messages"][-1]
    assert result["role"] == "tool" and result["tool_call_id"] == "write"
    if decision == "y":
        assert target.read_text() == "allowed"
        assert "Successfully wrote" in result["content"]
    else:
        assert not target.exists()
        assert "denied by user" in result["content"]


@pytest.mark.parametrize("quit_key", ["\x11", "\x03"], ids=["ctrl-q", "ctrl-c"])
def test_go_chat_quitting_during_approval_never_runs_the_tool(chat, quit_key):
    chat.send("ask\r")
    chat.expect("Write approval.txt")
    chat.send(quit_key)
    assert chat.process.wait(timeout=5) == 0
    assert not (chat.cwd / "approval.txt").exists()
    assert len(chat.requests) == 1


def test_palette_search_immediately_after_approval_cannot_grant_tools(chat):
    chat.send("ask\r")
    chat.expect("Write approval.txt")
    chat.send("\x10")
    chat.expect("Tab to review")
    for i, letter in enumerate("toggle", start=1):
        chat.send(letter)
        chat.expect("❯ " + "toggle"[:i])
    chat.send("\r\tn")
    chat.expect("ReplyNumber2")
    assert not (chat.cwd / "approval.txt").exists()
    assert "denied by user" in chat.requests[1]["messages"][-1]["content"]


def test_approval_during_follow_up_typing(chat):
    chat.send("interrupt\r")
    chat.expect("waiting for approval test")
    chat.send("try a")
    chat.expect("❯ try a")
    chat.server.release.set()
    chat.expect("Tab to review")
    for letter in "gain":
        chat.send(letter)
    chat.expect("❯ try again")
    chat.send("\tn")
    chat.expect("ReplyNumber2")
    assert not (chat.cwd / "approval.txt").exists()
    chat.send("\r")
    chat.expect("ReplyNumber3")
    assert chat.requests[-1]["messages"][-1]["content"] == "try again"


@pytest.mark.parametrize("chat", ["start-project"], indirect=True)
def test_project_prompt_at_start_keeps_typing_in_draft(chat, tmp_path):
    if "Load project instructions?" not in CSI.sub("", chat.raw_history):
        chat.expect("Load project instructions?")
    draft = ""
    for key in "please":
        chat.send(key)
        draft += key
        chat.expect("❯ " + draft)
    assert chat.requests == []
    chat.send("\ty")  # Deliberately load for this run only.
    chat.expect("Loaded project instructions: AGENTS.md")
    chat.send("\r")
    chat.expect("ReplyNumber1")
    messages = chat.requests[0]["messages"]
    assert messages[-1]["content"] == "please"
    assert "Use make test." in messages[0]["content"]
    config = tmp_path / "config.toml"
    assert not config.exists() or "chat_project_context" not in tomllib.loads(config.read_text())


@pytest.mark.parametrize("chat", ["resume-project"], indirect=True)
@pytest.mark.parametrize(
    ("command", "prefix"), [("/new", "ple"), ("/new", ""), ("/clear", "ple"), ("/model", "")]
)
def test_project_prompt_after_new_keeps_typing_in_draft(chat, tmp_path, command, prefix):
    config = tmp_path / "config.toml"
    chat.send(command + "\r" + prefix)
    if command == "/model":
        chat.expect("Ctrl+N new chat")
        chat.send("\x0e")
    chat.expect("Load project instructions?")
    chat.send("a")
    chat.expect("❯ " + prefix + "a")
    assert not config.exists() or "chat_project_context" not in tomllib.loads(config.read_text())
    chat.send("\ta")
    chat.expect("Loaded project instructions: AGENTS.md")
    assert tomllib.loads(config.read_text())["chat_project_context"] == {
        str(chat.cwd.resolve()): "always"
    }
    assert chat.requests == []


def _kill_renderer(chat):
    binary = Path(os.environ["DROVE_CHAT_BIN"]).resolve()
    (child,) = [
        p for p in psutil.Process(chat.process.pid).children() if Path(p.exe()).resolve() == binary
    ]
    child.kill()


@pytest.mark.parametrize("chat", ["crash"], indirect=True)
@pytest.mark.parametrize("stalled", [False, True])
def test_renderer_crash_during_handoff_reaps_shell_and_foreground_job(chat, stalled):
    flood = 'printf "%0262144d" 1; ' if stalled else ""
    chat.server.shell_args["command"] = (
        "echo $$ > shell.pid; "
        f"""sh -c 'echo $$ > job.pid; printf "Waiting%s " ">"; {flood}read line'"""
    )
    chat.send("handoff\r")
    chat.expect("Open the interactive shell for this")
    chat.send("y")
    chat.expect("Waiting> ")
    shell = psutil.Process(int((chat.cwd / "shell.pid").read_text()))
    job = psutil.Process(int((chat.cwd / "job.pid").read_text()))
    assert job.ppid() == shell.pid
    if stalled:
        # Stop reading. Even a final diagnostic must not block shutdown here.
        deadline = time.monotonic() + 5
        while select.select([], [chat.slave], [], 0.05)[1]:
            assert time.monotonic() < deadline
            time.sleep(0.01)
    _kill_renderer(chat)
    assert chat.process.wait(timeout=10) == 1
    shell.wait(timeout=5)
    job.wait(timeout=5)
    assert len(chat.requests) == 1


@pytest.mark.parametrize("chat", ["crash"], indirect=True)
def test_renderer_crash_restores_terminal_and_denies_pending_write(chat):
    chat.send("ask\r")
    chat.expect("Write approval.txt")
    _kill_renderer(chat)
    chat.expect("\x1b[>4m\x1b[<1u", raw=True)  # Shift+Enter reporting, still on the chat screen.
    chat.expect("\x1b[?1049l", raw=True)
    assert chat.process.wait(timeout=10) == 1
    assert not (chat.cwd / "approval.txt").exists()
    assert len(chat.requests) == 1


def test_go_chat_side_pane_resize_drag_does_not_leak_mouse_sequences(chat):
    # Widen the PTY to 140 columns so the side pane opens (border at 1-based X=107).
    termios.tcsetwinsize(chat.master, (36, 140))
    os.killpg(chat.process.pid, signal.SIGWINCH)
    chat.send("/pane on\r")
    chat.expect("CONTEXT")

    # Burst >400 bytes of SGR left-drag sequences (crossing Bubble Tea's 256-byte
    # input buffer) followed by release and a normal prompt.
    burst = "\x1b[<0;107;10M"
    for x in range(106, 66, -1):
        burst += f"\x1b[<32;{x};10M"
    burst += "\x1b[<0;67;10m"
    chat.send(burst)
    chat.send("clean prompt\r")
    chat.expect("ReplyNumber1")
    assert chat.requests[-1]["messages"][-1]["content"] == "clean prompt"


def test_go_chat_exit_displays_working_resume_command(tmp_path):
    binary = Path(os.environ["DROVE_CHAT_BIN"])
    assert binary.is_absolute() and binary.is_file()
    cwd = tmp_path / "project"
    cwd.mkdir()
    sessions_dir = tmp_path / "sessions"
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "LANG": "C.UTF-8",
        "TERM": "xterm-256color",
        "DROVE_CONFIG": str(tmp_path / "config.toml"),
        "DROVE_CHAT_BIN": str(binary),
        "DROVE_CHAT_HISTORY_FILE": str(tmp_path / "history.json"),
        "DROVE_SESSIONS_DIR": str(sessions_dir),
        "DROVE_SNAPSHOTS": "false",
        "DROVE_CHECK_UPDATES": "false",
        "DROVE_CHAT_NOTIFY": "off",
    }
    cli = Path(sys.executable).with_name("drove")

    def run_session(argv, prompt: str | None, expect_before_prompt: str | None = None) -> str:
        master, slave = os.openpty()
        try:
            termios.tcsetwinsize(slave, (36, 120))
            with subprocess.Popen(
                argv,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                cwd=cwd,
                env=env,
                start_new_session=True,
            ) as process:
                os.close(slave)
                slave = -1
                term = Terminal(process, master, server, cwd)
                try:
                    if expect_before_prompt:
                        term.expect(expect_before_prompt)
                    term.expect("Message…")
                    if prompt is not None:
                        expected_reply = f"ReplyNumber{len(server.requests) + 1}"
                        term.send(f"{prompt}\r")
                        term.expect(expected_reply)
                    term.send("\x11")  # Ctrl+Q
                    deadline = time.monotonic() + 10
                    tail = ""
                    while True:
                        if select.select([master], [], [], 0.1)[0]:
                            try:
                                chunk = os.read(master, 65536)
                            except OSError:
                                break
                            if not chunk:
                                break
                            tail += term.decoder.decode(chunk)
                        elif process.poll() is not None or time.monotonic() >= deadline:
                            break
                    assert process.wait(timeout=10) == 0
                    return tail
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
        finally:
            os.close(master)
            if slave >= 0:
                os.close(slave)

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        server.requests = []
        server.release = threading.Event()
        server.catalog_waiting = None
        server.catalog_release = threading.Event()
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}"

            # Quitting before sending a message leaves no resume command behind.
            empty_tail = run_session([cli, "chat", "bench", "--endpoint", endpoint], prompt=None)
            assert "Resume this session with:" not in CSI.sub("", empty_tail)

            # Sending a message saves the session and prints a copy-pasteable resume command.
            first_tail = run_session(
                [cli, "chat", "bench", "--endpoint", endpoint], prompt="remember me"
            )
            saved = latest_session(sessions_dir, "bench", endpoint=endpoint)
            assert saved is not None
            after_alt = CSI.sub("", first_tail.partition("\x1b[?1049l")[2])
            lines = [line.strip() for line in after_alt.splitlines() if line.strip()]
            expected_cmd = f"drove chat --resume {saved.id} --endpoint {endpoint}"
            assert "Resume this session with:" in lines
            assert expected_cmd in lines

            # Running that exact displayed command reopens the session with its history intact.
            resume_argv = [str(cli), *shlex.split(expected_cmd)[1:]]
            run_session(resume_argv, prompt="follow up", expect_before_prompt="remember me")
            user_turns = [
                m["content"] for m in server.requests[-1]["messages"] if m["role"] == "user"
            ]
            assert user_turns == ["remember me", "follow up"]
        finally:
            server.shutdown()
            thread.join()


def test_go_chat_mouse_mode_setup_and_cleanup(chat):
    setup = "\x1b[?1005l\x1b[?1015l\x1b[?1016l\x1b[?1000h\x1b[?1002h\x1b[?1003h"
    assert setup in chat.raw_history
    assert "\x1b[?1049h" in chat.raw_history
    assert "\x1b[?1006h" in chat.raw_history
    assert chat.raw_history.index("\x1b[?1049h") < chat.raw_history.index(setup)
    assert chat.raw_history.index(setup) < chat.raw_history.index("\x1b[?1006h")
    for unsupported in ("\x1b[?9l", "\x1b[?1001l", "\x1b[?1007l"):
        assert unsupported not in chat.raw_history

    chat.send("\x11")
    chat.expect("\x1b[?1049l", raw=True)
    teardown = chat.raw_history.rsplit("\x1b[?1049l", 1)[0]
    for reset in ("\x1b[?1002l", "\x1b[?1000l", "\x1b[?1003l", "\x1b[?1006l"):
        assert reset in teardown
    assert chat.process.wait(timeout=10) == 0


def test_go_chat_extended_keys(chat):
    setup, reset = "\x1b[>5u\x1b[>4;1m", "\x1b[>4m\x1b[<1u"
    history = chat.raw_history
    assert history.index("\x1b[?1049h") < history.index(setup)

    # Shift+Enter in the Kitty and modifyOtherKeys forms, then a line feed.
    chat.send("one\x1b[13;2utwo\x1b[27;2;13~three\nfour\r")
    chat.expect("ReplyNumber1")
    assert chat.requests[0]["messages"][-1]["content"] == "one\ntwo\nthree\nfour"

    # Bash must not inherit the modes, and chat needs them again afterwards.
    chat.raw_history = ""
    chat.send("/shell\r")
    chat.expect("drove$ ")
    assert chat.raw_history.index(reset) < chat.raw_history.index("\x1b[?1049l")
    assert setup not in chat.raw_history
    chat.send("\x1b[93;5u")  # Ctrl+]
    chat.expect("Message…")
    assert setup in chat.raw_history

    chat.raw_history = ""
    chat.send("\x1b[113;5u")  # Ctrl+Q
    chat.expect("\x1b[?1049l", raw=True)
    assert reset in chat.raw_history
    assert chat.process.wait(timeout=10) == 0


def test_go_chat_mouse_wheel_scrolls_messages(chat):
    chat.send("long\r")
    chat.expect("ScrollLine59")
    # A summary arriving after we scroll changes “↓ Bottom” to “↓ new output”.
    chat.expect("Finished")

    # SGR wheel up at header/fallback (1,1), as sent by multiplexers without
    # pointer coordinates (e.g. Herdr attach scroll), must scroll the transcript.
    chat.send("\x1b[<64;1;1M" * 4)
    chat.expect("↓ Bottom")

    # Signed negative SGR and URXVT (?1015h) wheel up over the composer row
    # scroll further up into earlier lines without leaking runes.
    chat.send("\x1b[<64;-2;36M" * 4 + "\x1b[96;10;36M" * 6)
    chat.expect("ScrollLine10")

    # X10 wheel down and SGR wheel down over the composer scroll back down.
    chat.send("\x1b[M\x61**" * 4 + "\x1b[<65;10;36M" * 12)
    chat.expect("ScrollLine59")

    chat.send("after scroll\r")
    chat.expect("ReplyNumber2")
    assert chat.requests[-1]["messages"][-1]["content"] == "after scroll"
