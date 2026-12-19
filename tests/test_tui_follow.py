"""Explicit follow mode: scrolling back stops auto-follow and new output is announced."""

import asyncio
from pathlib import Path

from textual.events import MouseScrollUp
from textual.widgets import Button

from drove.sessions import new_session
from drove.tui import ChatApp, Transcript
from drove.tui.widgets import Message

MODEL = "m"


def long_session():
    session = new_session(MODEL)
    session.messages = [
        message
        for i in range(12)
        for message in (
            {"role": "user", "content": f"Question {i}"},
            {"role": "assistant", "model": MODEL, "content": f"Answer {i}\n\n" + "line\n\n" * 3},
        )
    ]
    return session


async def until(pilot, condition) -> None:
    for _ in range(200):
        if condition():
            return
        await pilot.pause(0.01)
    raise AssertionError("condition not met")


async def finish(app: ChatApp, pilot, hold: asyncio.Event) -> None:
    """Let the reply end before the app exits, so no turn outlives the test."""
    hold.set()
    await until(pilot, lambda: not app.is_generating)


async def scroll_back(app: ChatApp, pilot) -> Transcript:
    """Once the reply is on screen, wheel the transcript up as a reader would."""
    transcript = app.query_one(Transcript)
    await until(
        pilot,
        lambda: (
            app._turn is not None
            and app._turn.bubble is not None
            and app._turn.bubble.is_mounted
            and transcript.max_scroll_y > 0
        ),
    )
    await pilot.pause()
    x, y = transcript.region.offset + (4, 2)
    for _ in range(50):
        app.post_message(MouseScrollUp(None, x, y, 0, -1, 0, False, False, False, x, y))
        await pilot.pause()
        if not transcript.following and transcript.scroll_y < transcript.max_scroll_y - 3:
            break
    assert not transcript.following
    return transcript


def streaming_app(tmp_path: Path, chunks: int = 8) -> tuple[ChatApp, asyncio.Event, asyncio.Event]:
    app = ChatApp("http://localhost:8080", MODEL, tmp_path, None, resume_session=long_session())
    more = asyncio.Event()
    hold = asyncio.Event()

    async def stream(messages):
        yield {"kind": "content", "chunk": "First part of the reply.\n\n"}
        await more.wait()
        for _ in range(chunks):
            yield {"kind": "content", "chunk": "More output arrives.\n\n"}
        await hold.wait()

    app._stream_chat = stream  # type: ignore[method-assign]
    return app, more, hold


async def test_scroll_to_bottom_button_works_in_an_idle_chat(tmp_path):
    app = ChatApp("http://localhost:8080", MODEL, tmp_path, None, resume_session=long_session())
    async with app.run_test(size=(40, 20)) as pilot:
        transcript = app.query_one(Transcript)
        follow = app.query_one("#follow-output", Button)
        await until(pilot, lambda: transcript.is_anchored and transcript.max_scroll_y > 0)
        await pilot.pause()
        assert not follow.region

        transcript.scroll_home(animate=False)
        await pilot.pause()
        assert not transcript.new_below
        assert str(follow.label) == "↓ Bottom"
        assert follow.region and app.screen.region.contains_region(follow.region)

        assert await pilot.click("#follow-output")
        await pilot.pause()
        assert transcript.scroll_y == transcript.max_scroll_y
        assert transcript.following
        assert not follow.region
        assert not app.query_one("#status-bar").has_class("visible")
        assert app.focused is app.query_one("#user-input")


async def test_resizing_to_the_last_line_resumes_following(tmp_path):
    app = ChatApp("http://localhost:8080", MODEL, tmp_path, None, resume_session=long_session())
    async with app.run_test(size=(80, 25)) as pilot:
        transcript = app.query_one(Transcript)
        await until(pilot, lambda: transcript.is_anchored and transcript.max_scroll_y > 3)
        await pilot.pause()
        transcript.scroll_relative(y=-3, animate=False, immediate=True)
        await pilot.pause()
        assert app.query_one("#follow-output").region

        # Reveal exactly the remaining lines, without changing the scroll offset.
        remaining = transcript.max_scroll_y - int(transcript.scroll_y)
        await pilot.resize_terminal(80, 25 + remaining)
        await pilot.pause()
        assert transcript.following
        assert transcript.scroll_y == transcript.max_scroll_y
        assert not app.query_one("#follow-output").region


async def test_output_below_a_scrolled_back_view_is_announced_not_followed(tmp_path):
    app, more, hold = streaming_app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one(Transcript)
        follow = app.query_one("#follow-output", Button)
        app._start_turn("Next question")
        await until(pilot, lambda: app.is_generating)
        await pilot.pause(0.1)
        assert transcript.following
        assert not follow.has_class("visible")

        await scroll_back(app, pilot)
        top = transcript.scroll_y
        assert follow.has_class("visible")
        assert str(follow.label) == "↓ Bottom"
        more.set()
        await until(pilot, lambda: transcript.new_below)
        await pilot.pause()
        # The reader keeps their place; the status bar says there is more below.
        assert transcript.scroll_y == top
        assert follow.has_class("visible")
        assert str(follow.label) == "↓ new output"
        assert follow.content_region.width >= len(follow.label.plain) + 2
        assert app.query_one("#status-bar").has_class("visible")

        await pilot.press("ctrl+end")
        await pilot.pause()
        assert transcript.following
        assert transcript.scroll_y == transcript.max_scroll_y
        assert not transcript.new_below
        assert not follow.has_class("visible")
        await finish(app, pilot, hold)


async def test_scrolling_back_to_the_end_resumes_following(tmp_path):
    app, more, hold = streaming_app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one(Transcript)
        app._start_turn("Next question")
        await until(pilot, lambda: app.is_generating)
        await scroll_back(app, pilot)
        more.set()
        await until(pilot, lambda: transcript.new_below)

        transcript.scroll_end(animate=False, immediate=True)
        await pilot.pause()
        assert transcript.following
        assert not transcript.new_below
        assert not app.query_one("#follow-output").has_class("visible")
        await finish(app, pilot, hold)


async def test_follow_button_jumps_to_the_newest_output(tmp_path):
    app, more, hold = streaming_app(tmp_path)
    async with app.run_test(size=(40, 20)) as pilot:
        transcript = app.query_one(Transcript)
        app._start_turn("Next question")
        await until(pilot, lambda: app.is_generating)
        await scroll_back(app, pilot)
        # Elapsed time and a stalled-stream notice compete for space on this row.
        turn = app._turn
        assert turn is not None and turn.last_event_at is not None
        turn.created_at -= 26
        turn.last_event_at -= 17
        app._update_activity_meta()
        await pilot.pause()
        follow = app.query_one("#follow-output", Button)
        assert follow.region and app.screen.region.contains_region(follow.region)
        assert app.query_one("#activity-elapsed").region.right <= follow.region.x
        more.set()
        await until(pilot, lambda: transcript.new_below)
        await until(pilot, lambda: follow.region.area > 0)

        assert await pilot.click("#follow-output")
        await pilot.pause()
        assert transcript.following
        assert not transcript.new_below
        await finish(app, pilot, hold)


async def test_output_and_ctrl_end_with_a_modal_open_do_not_crash(tmp_path):
    from drove.tui import ChatDetails

    app, more, hold = streaming_app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one(Transcript)
        app._start_turn("Next question")
        await until(pilot, lambda: app.is_generating)
        await scroll_back(app, pilot)
        app.action_show_details()
        await until(pilot, lambda: isinstance(app.screen, ChatDetails))
        more.set()
        await until(pilot, lambda: transcript.new_below)
        await pilot.press("ctrl+end")
        await pilot.pause()
        assert isinstance(app.screen, ChatDetails)
        assert transcript.new_below
        assert not transcript.following
        await pilot.press("escape")
        await pilot.pause()
        assert app.query_one("#follow-output").has_class("visible") is transcript.new_below
        await finish(app, pilot, hold)


async def test_unfolding_or_resizing_while_idle_is_not_new_output(tmp_path):
    from textual.widgets import Collapsible

    app = ChatApp("http://localhost:8080", MODEL, tmp_path, None, resume_session=long_session())
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one(Transcript)
        await until(pilot, lambda: transcript.max_scroll_y > 0)
        await pilot.pause()
        x, y = transcript.region.offset + (4, 2)
        for _ in range(10):
            app.post_message(MouseScrollUp(None, x, y, 0, -1, 0, False, False, False, x, y))
            await pilot.pause()
        assert not transcript.following
        await pilot.press("ctrl+o")
        for section in app.query(Collapsible):
            section.collapsed = False
        await pilot.resize_terminal(50, 20)
        await pilot.pause(0.2)
        assert not transcript.new_below


async def test_new_conversation_clears_the_indicator(tmp_path):
    app, more, hold = streaming_app(tmp_path)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one(Transcript)
        app._start_turn("Next question")
        await until(pilot, lambda: app.is_generating)
        await scroll_back(app, pilot)
        more.set()
        await until(pilot, lambda: transcript.new_below)
        await finish(app, pilot, hold)
        await app._dispatch_command("/new")
        await pilot.pause(0.2)
        assert not transcript.new_below
        assert not app.query_one("#follow-output").has_class("visible")


async def test_alt_down_past_last_prompt_resumes_following(tmp_path):
    # A long reply, so the view can rest below the last prompt without being at the end:
    # Alt+Down then has no prompt to jump to and must resume following.
    app, more, hold = streaming_app(tmp_path, chunks=30)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one(Transcript)
        # The resumed conversation first, so the new prompt is the last one on screen.
        await until(pilot, lambda: len(transcript.query(Message)) >= 24)
        app._start_turn("Next question")
        await until(pilot, lambda: app.is_generating)
        await scroll_back(app, pilot)
        more.set()
        await until(pilot, lambda: transcript.new_below)
        prompts = [
            child
            for child in transcript.children
            if isinstance(child, Message) and child.role == "user"
        ]
        below_it = max(prompt.virtual_region.y for prompt in prompts) + 1
        await until(pilot, lambda: transcript.max_scroll_y > below_it + 3)  # all output laid out
        transcript.scroll_to(y=below_it, animate=False, immediate=True)
        await pilot.pause()
        assert not transcript.following

        await pilot.press("alt+down")
        await pilot.pause()

        assert transcript.following
        assert transcript.scroll_y == transcript.max_scroll_y
        assert not transcript.new_below
        assert not app.query_one("#follow-output").has_class("visible")
        await finish(app, pilot, hold)


async def test_long_transcript_limits_layout_but_keeps_all_messages(tmp_path):
    session = long_session()
    app = ChatApp("http://localhost:8080", MODEL, tmp_path, None, resume_session=session)
    async with app.run_test(size=(80, 20)) as pilot:
        transcript = app.query_one(Transcript)
        await until(pilot, lambda: len(transcript.children) == len(session.messages))
        await pilot.pause()
        messages = list(transcript.query(Message))
        first, last = messages[0], messages[-1]
        height = transcript.virtual_size.height
        assert height > 5 * transcript.size.height

        # A layout refresh (as when typing or streaming) must not send the whole
        # history back through the compositor. Check work, not wall-clock timing.
        layout = transcript.arrange(transcript.scrollable_content_region.size)
        assert layout.total_region.height == height
        assert len(layout.placements) < len(messages) // 2
        assert last in [p.widget for p in layout.placements]
        assert first.virtual_region.height > 0
        assert not first.region

        transcript.scroll_home(animate=False)
        await pilot.pause()
        assert transcript.can_view_partial(first)
        assert not transcript.can_view_partial(last)
        await pilot.resize_terminal(48, 18)
        await pilot.pause()
        assert transcript.can_view_partial(first)
        assert transcript.scroll_y == 0
        await pilot.press("ctrl+end")
        await pilot.pause()
        assert transcript.can_view_partial(last)
        assert transcript.scroll_y == transcript.max_scroll_y
