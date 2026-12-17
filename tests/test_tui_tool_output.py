"""Full tool output on demand: Ctrl+O for every entry, Enter for one, live and replayed."""

import asyncio
import threading
from pathlib import Path

from textual.widgets import Collapsible, Label

from drove.sessions import Session, new_session
from drove.tool_policy import TOOL_OUTPUT_LIMIT, TRUNCATION_NOTICE
from drove.tui import ChatApp, ChatInput, ToolCallEntry, ToolOutputTail

LINES = "\n".join(f"line {i}" for i in range(200))


async def until(pilot, condition) -> None:
    async with asyncio.timeout(3):
        while not condition():
            await pilot.pause()


def body(entry: ToolCallEntry) -> Label:
    return entry.query_one(Collapsible).query_one(Label)


def tail(entry: ToolCallEntry) -> Label:
    return entry.query_one(".tool-output", Label)


def tool_session(count: int, output: str = LINES) -> Session:
    session = new_session("test-model")
    for i in range(count):
        session.messages += [
            {"role": "user", "content": f"run {i}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "shell_execute", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"c{i}", "content": output},
            {"role": "assistant", "content": "done"},
        ]
    return session


def resumed(tmp_path: Path, session: Session) -> ChatApp:
    return ChatApp("http://localhost:8080", "test-model", tmp_path, None, resume_session=session)


def shell_then_reply(requests: list):
    async def stream(messages):
        requests.append([dict(m) for m in messages])
        if len(requests) == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "c1",
                "name": "shell_execute",
                "arguments": '{"command": "make test"}',
            }
        else:
            yield {"kind": "content", "chunk": "Done"}

    return stream


async def test_ctrl_o_shows_all_200_lines_of_every_entry_then_folds_them(tmp_path):
    app = resumed(tmp_path, tool_session(2))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, lambda: len(app.query(ToolCallEntry)) == 2)
        composer = app.query_one(ChatInput)
        composer.insert("half-written draft")
        entries = list(app.query(ToolCallEntry))
        # Folded entries don't build their 64 KiB bodies until first opened.
        assert all(body(entry).render().plain == "" for entry in entries)

        await pilot.press("ctrl+o")
        await pilot.pause()
        for entry in entries:
            assert entry.expanded and entry.has_class("-open")
            assert not entry.query_one(Collapsible).collapsed
            text = body(entry).render().plain
            assert text == f"Arguments: {{}}\n\nResult:\n{LINES}"
            # Flowing in the transcript: every line is laid out, none clipped.
            assert body(entry).region.height >= 200 + 3
            assert entry.query_one(Collapsible.Contents).display
        assert app.focused is composer
        assert composer.text == "half-written draft"
        messages = app.query_one("#messages")
        assert messages.scroll_y == messages.max_scroll_y

        await pilot.press("ctrl+o")
        await pilot.pause()
        for entry in entries:
            assert not entry.expanded and not entry.has_class("-open")
            assert entry.query_one(Collapsible).collapsed
        assert app.focused is composer
        assert composer.text == "half-written draft"


async def test_ctrl_o_keeps_a_scrolled_up_reader_in_place(tmp_path):
    app = resumed(tmp_path, tool_session(3))
    async with app.run_test(size=(100, 20)) as pilot:
        await until(pilot, lambda: len(app.query(ToolCallEntry)) == 3)
        messages = app.query_one("#messages")
        messages.scroll_home(animate=False)
        await pilot.pause()
        messages.release_anchor()
        assert messages.scroll_y == 0

        await pilot.press("ctrl+o")
        await pilot.pause()
        await pilot.pause()
        assert all(entry.expanded for entry in app.query(ToolCallEntry))
        assert messages.max_scroll_y > 600
        assert messages.scroll_y == 0

        # Presses faster than the screen refreshes don't scroll either.
        app.action_toggle_tool_output()
        app.action_toggle_tool_output()
        app.action_toggle_tool_output()
        await pilot.pause()
        await pilot.pause()
        assert not any(entry.expanded for entry in app.query(ToolCallEntry))
        assert messages.scroll_y == 0
        # Enter on one entry still brings it into view.
        title = app.query(ToolCallEntry).last().query_one(Collapsible)._title
        title.focus()
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        assert app.query(ToolCallEntry).last().expanded
        assert messages.scroll_y > 0


async def test_enter_on_a_focused_entry_toggles_only_that_one(tmp_path):
    app = resumed(tmp_path, tool_session(2))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, lambda: len(app.query(ToolCallEntry)) == 2)
        composer = app.query_one(ChatInput)
        composer.insert("draft")
        first, second = app.query(ToolCallEntry)
        first.query_one(Collapsible)._title.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert first.expanded and f"Result:\n{LINES}" in body(first).render().plain
        assert not second.expanded
        assert app._tool_output_expanded is False

        await pilot.press("enter")
        await pilot.pause()
        assert not first.expanded
        assert composer.text == "draft"

        # From a mixed state, Ctrl+O puts every entry in the same state.
        await pilot.press("enter", "ctrl+o")
        await pilot.pause()
        assert first.expanded and second.expanded
        await pilot.press("ctrl+o")
        await pilot.pause()
        assert not first.expanded and not second.expanded
        assert composer.text == "draft"


async def test_expanded_state_applies_to_replayed_and_new_sessions(tmp_path):
    app = resumed(tmp_path, tool_session(1))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, lambda: len(app.query(ToolCallEntry)) == 1)
        await pilot.press("ctrl+o")
        await pilot.pause()

        other = tool_session(2, "other output")
        await app._load_session(other)
        await pilot.pause()
        entries = list(app.query(ToolCallEntry))
        assert len(entries) == 2
        for entry in entries:
            assert entry.expanded and entry.has_class("-open")
            assert body(entry).render().plain.endswith("Result:\nother output")

        # /new keeps the choice for the rest of the run.
        await app._dispatch_command("/new")
        assert app._tool_output_expanded is True


async def test_plain_shell_display_keeps_command_literal_and_preserves_extra_options(tmp_path):
    app = ChatApp("http://localhost:8080", "test-model", tmp_path, None)
    async with app.run_test() as pilot:
        plain = ToolCallEntry("shell_execute", '{"command":"echo [red]"}', expanded=True)
        options = '{"command":"echo [red]", "timeout":12}'
        custom = ToolCallEntry("shell_execute", options, expanded=True)
        await app.query_one("#messages").mount(plain, custom)
        await pilot.pause()
        assert body(plain).render().plain == 'Arguments: {"command":"echo [red]"}'
        plain.start()
        custom.start()
        assert body(plain).render().plain == "$ echo [red]"
        assert body(custom).render().plain == f"Arguments: {options}"


async def test_a_running_shell_streams_fully_while_expanded(tmp_path, monkeypatch):
    app = ChatApp("http://localhost:8080", "test-model", tmp_path, None)
    streamed, flood, release = threading.Event(), threading.Event(), threading.Event()
    requests: list = []
    early = "".join(f"early {i}\n" for i in range(50))
    final = "STDOUT:\nall of it\nReturn code: 0"

    def execute(name, arguments, on_output=None, **kwargs):
        assert on_output is not None
        on_output(early)
        streamed.set()
        assert flood.wait(3)
        on_output("z" * (TOOL_OUTPUT_LIMIT + 10) + "\nlatest progress")
        assert release.wait(3)
        return final

    monkeypatch.setattr(app, "_stream_chat", shell_then_reply(requests))
    monkeypatch.setattr(app, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
    monkeypatch.setattr("drove.tui.execute_tool", execute)
    try:
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.press("ctrl+o")
            app._start_turn("go")
            await until(pilot, streamed.is_set)
            [entry] = app.query(ToolCallEntry)
            assert entry.expanded
            await until(pilot, lambda: "early 49" in body(entry).render().plain)
            text = body(entry).render().plain
            assert text == f"$ make test\n{early}"
            # Expanded, the full output replaces the six-line tail.
            assert entry.has_class("-streaming") and not tail(entry).display

            flood.set()
            await until(pilot, lambda: entry.has_class("-cut"))
            # The expanded body redraws at most every LIVE_OUTPUT_INTERVAL seconds.
            await until(pilot, lambda: body(entry).render().plain.endswith(TRUNCATION_NOTICE))
            text = body(entry).render().plain
            assert text.endswith(TRUNCATION_NOTICE)
            assert "latest progress" not in text
            # Past the cap, the tail returns to show progress beyond what is kept.
            assert tail(entry).display
            assert "latest progress" in tail(entry).render().plain

            release.set()
            await until(pilot, lambda: not app.is_generating)
            assert entry.state == "done"
            assert not entry.has_class("-streaming") and not entry.has_class("-cut")
            assert body(entry).render().plain == f"$ make test\n{final}"
            assert "Output so far" not in body(entry).render().plain
    finally:
        flood.set()
        release.set()


async def test_expanded_result_is_what_the_model_received_with_the_truncation_notice(
    tmp_path, monkeypatch
):
    app = ChatApp("http://localhost:8080", "test-model", tmp_path, None)
    requests: list = []
    huge = "y" * (TOOL_OUTPUT_LIMIT * 2)

    monkeypatch.setattr(app, "_stream_chat", shell_then_reply(requests))
    monkeypatch.setattr(app, "_tool_allowed", lambda *args: asyncio.sleep(0, True))
    monkeypatch.setattr("drove.tui.execute_tool", lambda *args, **kwargs: huge)
    async with app.run_test(size=(100, 40)) as pilot:
        app._start_turn("go")
        await until(pilot, lambda: len(requests) == 2 and not app.is_generating)
        [entry] = app.query(ToolCallEntry)
        await pilot.press("ctrl+o")
        await pilot.pause()
        sent = requests[1][-1]["content"]
        assert sent.endswith(TRUNCATION_NOTICE)
        assert len(sent.encode()) <= TOOL_OUTPUT_LIMIT
        assert entry.result == sent
        assert body(entry).render().plain == f"$ make test\n{sent}"


def test_full_output_is_kept_from_the_start_up_to_the_cap():
    record = ToolOutputTail(limit=10, full_limit=40)
    record.append("ab")
    assert record.full() == ("ab", False)
    # Multi-byte characters count in UTF-8 bytes and are never split.
    record.append("é" * 20)
    text, cut = record.full()
    assert cut and text.endswith(TRUNCATION_NOTICE)
    assert len(text.encode()) <= 40
    assert text.startswith("ab") and "�" not in text
    record.append("later")
    assert record.full() == (text, True)
    # The folded tail still follows the latest output.
    assert record.take() is not None and record.take() is None


async def test_focus_reveals_offscreen_tool_in_long_transcript(tmp_path):
    app = resumed(tmp_path, tool_session(10))
    async with app.run_test(size=(80, 20)) as pilot:
        await until(pilot, lambda: len(app.query(ToolCallEntry)) == 10)
        await pilot.pause()
        messages = app.query_one("#messages")
        entry = app.query(ToolCallEntry).first()
        title = entry.query_one(Collapsible)._title
        assert not messages.can_view_partial(title)
        title.focus()
        await until(pilot, lambda: messages.can_view_partial(title))
        assert app.focused is title
        await pilot.press("enter")
        await pilot.pause()
        assert entry.expanded
        assert body(entry).region.height >= 200
