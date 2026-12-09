"""Find in conversation (Ctrl+F) and Alt+↑/↓ prompt navigation in drove chat."""

import asyncio
import json
from pathlib import Path
from typing import Any

from textual.widget import Widget
from textual.widgets import Collapsible, Label

from drove.sessions import new_session
from drove.tui import (
    ChatApp,
    ChatDetails,
    ChatInput,
    FindBar,
    FindInput,
    Message,
    ToolCallEntry,
    Transcript,
    find_matches,
)

FILLER = "\n\n".join(
    f"Paragraph {n} of filler that pushes earlier turns out of view." for n in range(6)
)


def long_transcript() -> list[dict[str, Any]]:
    """Ten turns, taller than the viewport, with "needle" in four different kinds of part."""
    messages: list[dict[str, Any]] = []
    for turn in range(10):
        user = f"Question {turn}" + (" about the NEEDLE" if turn == 9 else "")
        messages.append({"role": "user", "content": user})
        reply: dict[str, Any] = {"role": "assistant", "content": f"Reply {turn}\n\n{FILLER}"}
        if turn == 1:
            reply["content"] = f"Reply {turn} mentions a needle in markdown.\n\n{FILLER}"
        if turn == 4:
            reply["thinking"] = "Reasoning that hides a Needle somewhere."
        if turn == 7:
            reply["tool_calls"] = [
                {
                    "id": "call-7",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "a.txt"})},
                }
            ]
        messages.append(reply)
        if turn == 7:
            messages.append(
                {"role": "tool", "tool_call_id": "call-7", "content": "file text with needle"}
            )
    return messages


def resumed(tmp_path: Path, messages: list[dict[str, Any]] | None = None) -> ChatApp:
    session = new_session("a")
    session.messages = long_transcript() if messages is None else messages
    return ChatApp("http://localhost:8080", "a", tmp_path, None, resume_session=session)


async def replayed(pilot, app: ChatApp, count: int = 20) -> list[Message]:
    for _ in range(50):
        await pilot.pause()
        bubbles = list(app.query(Message))
        if len(bubbles) == count:
            await pilot.pause()
            return bubbles
    raise AssertionError("transcript was not replayed")


def count_text(app: ChatApp) -> str:
    return app.query_one("#find-count", Label).render().plain


def in_view(app: ChatApp, widget: Widget) -> bool:
    view = app.query_one(Transcript).region
    return view.y <= widget.region.y < view.bottom


async def type_query(pilot, text: str) -> None:
    await pilot.press(*text)
    await pilot.pause()
    await pilot.pause()


async def test_ctrl_f_opens_the_bar_and_esc_returns_to_the_draft(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await replayed(pilot, app)
        bar = app.query_one(FindBar)
        assert not bar.is_open and bar.region.height == 0
        composer = app.query_one(ChatInput)
        composer.insert("half written draft")
        # Ctrl+F must not reach the TextArea's delete-word-right binding.
        composer.move_cursor((0, 0))
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert bar.is_open and bar.region.height == 1
        assert isinstance(app.focused, FindInput)
        assert composer.text == "half written draft"
        await type_query(pilot, "needle")
        await pilot.press("escape")
        await pilot.pause()
        assert not bar.is_open
        assert app.focused is composer
        assert composer.text == "half written draft"
        assert not app.query(".find-current")


async def test_matches_span_replies_thinking_tools_and_prompts(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        bubbles = await replayed(pilot, app)
        matches = find_matches(app.query_one(Transcript), "needle")
        assert [(m.message, m.part) for m in matches] == [
            (bubbles[3], "text"),  # reply 1
            (bubbles[9], "thinking"),  # reply 4
            (bubbles[15], "tool"),  # reply 7's tool result
            (bubbles[18], "text"),  # the last prompt, in capitals
        ]
        assert find_matches(app.query_one(Transcript), "   ") == []
        # Tool scaffolding is not searchable text.
        assert not find_matches(app.query_one(Transcript), "Result:")


async def test_enter_walks_older_and_shift_enter_newer_with_wraparound(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        bubbles = await replayed(pilot, app)
        transcript = app.query_one(Transcript)
        await pilot.press("ctrl+f")
        await type_query(pilot, "needle")
        bar = app.query_one(FindBar)
        # Typing jumps to the newest match.
        assert count_text(app) == "4/4"
        assert bar.current is not None and bar.current.message is bubbles[18]
        assert bubbles[18].has_class("find-current")

        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        assert count_text(app) == "3/4"
        entry = bubbles[15].query_one(ToolCallEntry)
        assert not entry.query_one(Collapsible).collapsed, "tool output unfolds"
        assert in_view(app, entry)
        assert bubbles[15].has_class("find-current")
        assert not bubbles[18].has_class("find-current")

        await pilot.press("f3")
        await pilot.pause()
        await pilot.pause()
        assert count_text(app) == "2/4"
        thinking = bubbles[9].query_one(".thinking-section", Collapsible)
        assert not thinking.collapsed, "reasoning unfolds"
        assert in_view(app, thinking)

        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        assert count_text(app) == "1/4"
        assert in_view(app, bubbles[3])
        assert transcript.scroll_y > 0
        assert not in_view(app, bubbles[18])

        await pilot.press("enter")  # wraps to the newest
        await pilot.pause()
        assert count_text(app) == "4/4"
        await pilot.press("shift+enter")  # and back past the end to the oldest
        await pilot.pause()
        assert count_text(app) == "1/4"
        await pilot.press("shift+f3")
        await pilot.pause()
        assert count_text(app) == "2/4"


async def test_finds_an_earlier_reply_and_scrolls_it_into_view(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        bubbles = await replayed(pilot, app)
        assert not in_view(app, bubbles[3])
        await pilot.press("ctrl+f")
        await type_query(pilot, "in markdown")
        assert count_text(app) == "1/1"
        assert in_view(app, bubbles[3])
        assert app.query_one(".find-current") is bubbles[3]


async def test_no_match_state_and_cleared_query(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await replayed(pilot, app)
        transcript = app.query_one(Transcript)
        await pilot.press("ctrl+f")
        await type_query(pilot, "zzz")
        before = transcript.scroll_y
        count = app.query_one("#find-count", Label)
        assert count_text(app) == "no matches"
        assert count.has_class("-empty")
        await pilot.press("enter")
        await pilot.pause()
        assert count_text(app) == "no matches"
        assert transcript.scroll_y == before
        assert not app.query(".find-current")
        for _ in range(3):
            await pilot.press("backspace")
        await pilot.pause()
        assert count_text(app) == ""
        assert not count.has_class("-empty")


async def test_reopening_keeps_and_selects_the_last_query(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await replayed(pilot, app)
        await pilot.press("ctrl+f")
        await type_query(pilot, "needle")
        await pilot.press("escape")
        await pilot.pause()
        assert count_text(app) == "4/4"
        await pilot.press("ctrl+f")
        await pilot.pause()
        field = app.query_one(FindInput)
        assert app.focused is field
        assert field.value == "needle"
        assert field.selected_text == "needle"
        assert count_text(app) == "4/4"
        # Typing replaces the selected query.
        await type_query(pilot, "markdown")
        assert field.value == "markdown"
        assert count_text(app) == "1/1"


async def test_ctrl_f_closes_slash_suggestions_so_esc_reaches_the_bar(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await replayed(pilot, app)
        await pilot.press("/")
        await pilot.pause()
        assert app.query_one("#autocomplete").has_class("visible")
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert not app.query_one("#autocomplete").has_class("visible")
        await pilot.press("escape")
        await pilot.pause()
        assert not app.query_one(FindBar).is_open
        assert app.query_one(ChatInput).text == "/"


async def test_ctrl_f_is_ignored_while_a_dialog_is_open(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await replayed(pilot, app)
        app.action_show_details()
        await pilot.pause()
        assert isinstance(app.screen, ChatDetails)
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert not app.query_one(FindBar).is_open


async def test_esc_in_the_bar_closes_it_before_stopping_a_reply(tmp_path, monkeypatch):
    app = resumed(tmp_path, [])
    ready = asyncio.Event()

    async def stream(messages):
        yield {"kind": "content", "chunk": "A partial needle reply"}
        ready.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one(ChatInput).insert("Hello")
        await pilot.press("enter")
        await asyncio.wait_for(ready.wait(), 2)
        await pilot.pause()
        await pilot.press("ctrl+f")
        await type_query(pilot, "needle")
        assert count_text(app) == "1/1"
        await pilot.press("escape")
        await pilot.pause()
        assert not app.query_one(FindBar).is_open
        assert app.is_generating, "the first Esc only closes find"
        assert isinstance(app.focused, ChatInput)
        await pilot.press("escape")
        for _ in range(20):
            await pilot.pause()
            if not app.is_generating:
                break
        assert not app.is_generating


async def test_alt_arrows_jump_between_prompts(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        bubbles = await replayed(pilot, app)
        transcript = app.query_one(Transcript)
        prompts = [b for b in bubbles if b.role == "user"]
        assert transcript.scroll_y == transcript.max_scroll_y
        composer = app.query_one(ChatInput)
        assert app.focused is composer

        await pilot.press("alt+up")
        await pilot.pause()
        top = round(transcript.scroll_y)
        current = next(p for p in prompts if p.virtual_region.y == top)
        assert in_view(app, current)
        index = prompts.index(current)

        await pilot.press("alt+up")
        await pilot.pause()
        assert prompts[index - 1].virtual_region.y == round(transcript.scroll_y)
        await pilot.press("alt+down")
        await pilot.pause()
        assert prompts[index].virtual_region.y == round(transcript.scroll_y)

        for _ in range(12):
            await pilot.press("alt+up")
        await pilot.pause()
        assert transcript.scroll_y == 0
        assert in_view(app, prompts[0])

        for _ in range(12):
            await pilot.press("alt+down")
        await pilot.pause()
        assert transcript.scroll_y == transcript.max_scroll_y
        assert app.focused is composer


async def test_plain_arrows_still_move_the_composer_cursor(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await replayed(pilot, app)
        composer = app.query_one(ChatInput)
        composer.insert("first line\nsecond line")
        transcript = app.query_one(Transcript)
        assert composer.cursor_location == (1, 11)
        await pilot.press("up")
        assert composer.cursor_location[0] == 0
        await pilot.press("down")
        assert composer.cursor_location[0] == 1
        await pilot.pause()
        # No prompt jump: the transcript stays at the newest message.
        assert transcript.scroll_y == transcript.max_scroll_y


async def test_find_bar_fits_a_small_terminal(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(44, 20)) as pilot:
        await replayed(pilot, app)
        await pilot.press("ctrl+f")
        await type_query(pilot, "needle")
        for selector in ("#find-input", "#find-count", "#user-input"):
            control = app.query_one(selector)
            assert control.region.area > 0, selector
            assert app.screen.region.contains_region(control.region), selector
        assert app.query_one(FindBar).region.height == 1


async def test_esc_closes_the_bar_after_focus_moved_back_to_the_composer(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await replayed(pilot, app)
        await pilot.press("ctrl+f")
        await type_query(pilot, "needle")
        current = app.query_one(".find-current")
        x, y = current.region.offset + (2, 1)
        await pilot.click(offset=(x, y))  # clicking the transcript refocuses the composer
        await pilot.pause()
        assert isinstance(app.focused, ChatInput)
        assert app.query_one(FindBar).is_open
        await pilot.press("escape")
        await pilot.pause()
        assert not app.query_one(FindBar).is_open
        assert not app.query(".find-current")


async def test_current_match_tint_shows_through_a_markdown_reply(tmp_path):
    app = resumed(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        bubbles = await replayed(pilot, app)
        await pilot.press("ctrl+f")
        await type_query(pilot, "in markdown")
        await pilot.pause()
        tinted = bubbles[3].query_one(".message-body").children[0]
        plain = bubbles[5].query_one(".message-body").children[0]
        assert tinted.background_colors[1] != plain.background_colors[1]
