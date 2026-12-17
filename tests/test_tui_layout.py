"""Chat navigation, composer controls, and layout at common terminal sizes."""

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pytest
from textual.events import MouseDown, MouseMove, MouseScrollDown, MouseUp
from textual.widgets import Button, Collapsible, DataTable, Label, OptionList

from drove.chat_models import ChatModel
from drove.model_picker import ModelPicker
from drove.sessions import new_session, save_session
from drove.tui import (
    ChatApp,
    ChatInput,
    CodePicker,
    FindInput,
    InlineToolApproval,
    Message,
    SessionPicker,
    Transcript,
)
from drove.tui.modals import DiffViewer


def chat(tmp_path: Path, theme: str = "textual-dark") -> ChatApp:
    return ChatApp(
        "http://localhost:8080", "org/a-long-model-name:Q4_K_M", tmp_path, None, theme=theme
    )


@pytest.mark.parametrize("size", [(44, 20), (60, 24), (80, 24), (120, 40)])
@pytest.mark.parametrize("theme", ["textual-dark", "textual-light", "drove"])
async def test_controls_fit_and_welcome_yields_to_conversation(tmp_path, size, theme):
    app = chat(tmp_path, theme)
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        assert isinstance(app.focused, ChatInput)
        assert app.query_one("#conversation").has_class("empty")
        for selector in (
            "#brand",
            "#chat-details",
            "#new-chat",
            "#welcome-help",
            "#user-input",
            "#send-message",
            "#guidance-label",
        ):
            control = app.query_one(selector)
            assert control.region.area > 0
            assert app.screen.region.contains_region(control.region), selector
        field = app.query_one(ChatInput)
        send = app.query_one("#send-message", Button)
        assert field.region.right <= send.region.x
        assert send.content_region.width >= len(send.label.plain) + 2
        assert app.query_one("#welcome-help").region.bottom <= field.region.y
        assert await pilot.click("#welcome-help")
        await pilot.pause()
        assert not app.query_one("#conversation").has_class("empty")
        assert "Available commands" in app.query_one(Message)._content
        assert await pilot.click("#new-chat")
        await pilot.pause()
        assert app.query_one("#conversation").has_class("empty")
        assert not app.query(Message)
        assert isinstance(app.focused, ChatInput)


async def test_send_and_stop_buttons_preserve_partial_reply(tmp_path, monkeypatch):
    app = chat(tmp_path)
    ready = asyncio.Event()

    async def stream(messages):
        yield {"kind": "content", "chunk": "A partial reply"}
        ready.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test() as pilot:
        app.query_one(ChatInput).insert("Hello")
        assert await pilot.click("#send-message")
        await asyncio.wait_for(ready.wait(), 2)
        await pilot.pause()
        assert app.query_one("#composer").has_class("generating")
        assert app.query_one("#activity-label", Label).render().plain == "Replying…"
        assert "Queue" in app.query_one(ChatInput).placeholder
        worker = app._generation_worker
        assert worker is not None
        assert await pilot.click("#stop-reply")
        await worker.wait()
        await pilot.pause()
        assert not app.is_generating
        assert not app.query_one("#composer").has_class("generating")
        assert app._history[-1]["stopped"] is True
        assert app._history[-1]["content"] == "A partial reply"
        assert not app.query_one("#status-bar").has_class("visible")
        assert isinstance(app.focused, ChatInput)


async def test_header_actions_open_model_and_session_pickers(tmp_path):
    app = chat(tmp_path)
    session = new_session(app._model, endpoint=app._endpoint)
    session.messages = [{"role": "user", "content": "Saved conversation"}]
    save_session(tmp_path, session)
    with patch("drove.tui.fetch_models_async", return_value=[ChatModel(app._model)]):
        async with app.run_test() as pilot:
            assert await pilot.click("#change-model")
            await pilot.pause()
            assert isinstance(app.screen, ModelPicker)
            await pilot.press("escape")
            await pilot.pause()
            assert await pilot.click("#open-sessions")
            await pilot.pause()
            assert isinstance(app.screen, SessionPicker)
            await pilot.press("enter")
            await pilot.pause()
            assert not app.query_one("#conversation").has_class("empty")
            assert app.query_one(Message)._content == "Saved conversation"


async def test_learned_tips_reclaim_rows_and_survive_restart(tmp_path, monkeypatch):
    config_path = tmp_path / "config.toml"
    app = ChatApp("http://localhost:8080", "model", tmp_path, config_path)

    async def stream(messages):
        yield {"kind": "content", "chunk": "Done"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert "Enter sends" in app.query_one("#guidance-label", Label).render().plain
        field = app.query_one(ChatInput)
        field.insert("hello")
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "send" in app._completed_hints
        assert "Shift+Enter" in app.query_one("#guidance-label", Label).render().plain
        await pilot.press("shift+enter")
        await pilot.pause()
        assert field.text == "\n"
        assert "newline" in app._completed_hints
        assert "Type /" in app.query_one("#guidance-label", Label).render().plain
        field.clear()
        field.insert("/help")
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "Info" in app.query_one("#guidance-label", Label).render().plain
        assert await pilot.click("#chat-details")
        await pilot.press("escape")
        await pilot.pause()
        assert not app.query_one("#guidance").display
        assert not app.query_one("#status-bar").has_class("visible")
        # Toolbar and session title (2 rows), separator (1) and input (1).
        assert app.query_one("#session-title", Label).render().plain == "hello"
        assert app.query_one("#conversation").size.height == 20
        assert app.query_one("#messages").content_size.width >= 77
    restarted = ChatApp("http://localhost:8080", "other-model", tmp_path, config_path)
    async with restarted.run_test() as pilot:
        await pilot.pause()
        assert not restarted.query_one("#guidance").display
        await restarted._dispatch_command("/tips")
        assert restarted.query_one("#guidance").display
        assert not restarted._completed_hints
        await restarted._dispatch_command("/tips off")
        assert not restarted.query_one("#guidance").display


async def test_dismiss_advances_single_tip_without_sending_or_clearing_draft(tmp_path):
    app = chat(tmp_path)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.insert("keep my draft")
        assert await pilot.click("#dismiss-tip")
        await pilot.pause()
        assert app._completed_hints == {"send"}
        assert "Shift+Enter" in app.query_one("#guidance-label", Label).render().plain
        assert field.text == "keep my draft"
        assert not app._history
        assert isinstance(app.focused, ChatInput)


@pytest.mark.parametrize("size", [(44, 16), (80, 24)])
async def test_info_scrolls_without_leaking_diagnostics_into_conversation(tmp_path, size):
    app = chat(tmp_path)
    app._base_url = "https://example.test/" + "long-path/" * 70
    app._last_speed = 12.5
    app._last_ttft = 0.2
    app._record_usage({"prompt_tokens": 123, "completion_tokens": 45})
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        assert not app.query_one("#status-bar").has_class("visible")
        assert "chunks/s" not in app.query_one("#status-label", Label).render().plain
        assert await pilot.click("#chat-details")
        await pilot.pause()
        modal = app.screen
        details = modal.query_one("#details-content", Label).render().plain
        assert app._model in details and app._base_url in details
        assert "12.5 chunks/s (received)" in details
        assert "0.20s" in details
        assert "Last prompt tokens: 123" in details
        assert "Last completion tokens: 45" in details
        assert modal.region.contains_region(modal.query_one("#close-details").region)
        viewport = modal.query_one("#details-scroll")
        assert viewport.max_scroll_y > 0
        viewport.scroll_end(animate=False)
        await pilot.pause()
        assert viewport.scroll_y == viewport.max_scroll_y
        assert await pilot.click("#close-details")
        await pilot.pause()
        assert not app.query(Message)


async def test_stream_usage_feeds_info_and_the_context_meter(tmp_path, monkeypatch):
    app = chat(tmp_path)
    events = [
        {"choices": [{"delta": {"content": "Hello"}}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 123,
                "completion_tokens": 45,
                "total_tokens": 168,
                "invalid": "secret",
            },
        },
    ]
    response = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    response += "data: [DONE]\n\n"
    real_client = httpx.AsyncClient
    payloads = []

    def respond(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, text=response)

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient", lambda **kwargs: real_client(transport=transport, **kwargs)
    )
    async with app.run_test() as pilot:
        app._start_turn("hi")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert payloads[0]["stream_options"] == {"include_usage": True}
        assert app._last_usage == {
            "prompt_tokens": 123,
            "completion_tokens": 45,
            "total_tokens": 168,
        }
        assert app.query("Message.assistant").first()._content == "Hello"
        assert not app.query_one("#status-bar").has_class("visible")
        # No context size is known here, so the meter shows the raw count.
        assert app.query_one("#ctx-meter", Label).render().plain == "ctx 168"
        await app._dispatch_command("/info")
        await pilot.pause()
        assert (
            "Last prompt tokens: 123"
            in app.screen.query_one("#details-content", Label).render().plain
        )
        await pilot.press("escape")
        assert isinstance(app.focused, ChatInput)
        await app._dispatch_command("/new")
        assert app._last_usage == {}
        assert "Last prompt tokens: Not reported" in app._details_text()
        assert not app.query_one("#ctx-meter").has_class("visible")


# ── Mouse focus (#140): clicks outside controls keep the composer focused ──────

TRANSCRIPT = [
    {"role": "user", "content": "First question"},
    {"role": "assistant", "content": "Answer\n\n```python\nprint('copied')\n```\n"},
]


def resumed_chat(tmp_path: Path, messages: list[dict[str, str]] = TRANSCRIPT) -> ChatApp:
    session = new_session("a")
    session.messages = list(messages)
    save_session(tmp_path, session)  # so the session picker has a row to click
    return ChatApp("http://localhost:8080", "a", tmp_path, None, resume_session=session)


async def wait_for_messages(pilot, app: ChatApp, count: int) -> list[Message]:
    for _ in range(50):
        await pilot.pause()
        bubbles = list(app.query(Message))
        if len(bubbles) == count:
            return bubbles
    raise AssertionError("transcript was not replayed")


async def click_inside(pilot, message: Message) -> None:
    """Click the message body; the hit lands on a child, so pilot.click reports False."""
    x, y = message.region.offset + (2, 1)
    hit, _ = pilot.app.screen.get_widget_at(x, y)
    assert message in hit.ancestors_with_self
    await pilot.click(offset=(x, y))


async def test_clicking_messages_empty_transcript_and_header_keeps_input_focused(tmp_path):
    app = resumed_chat(tmp_path)
    async with app.run_test(size=(100, 40)) as pilot:
        user, assistant = await wait_for_messages(pilot, app, 2)
        await click_inside(pilot, user)
        assert isinstance(app.focused, ChatInput)
        await click_inside(pilot, assistant)
        assert isinstance(app.focused, ChatInput)

        transcript = app.query_one("#messages", Transcript)
        empty = (2, 0)  # messages are bottom-aligned, so the top row is empty
        x, y = transcript.region.offset + empty
        assert app.screen.get_widget_at(x, y)[0] is transcript  # really empty space
        assert await pilot.click(transcript, offset=empty)
        assert isinstance(app.focused, ChatInput)


async def test_click_returns_focus_from_a_keyboard_focused_message(tmp_path, monkeypatch):
    copied = Mock()
    app = resumed_chat(tmp_path)
    async with app.run_test(size=(100, 40)) as pilot:
        user, assistant = await wait_for_messages(pilot, app, 2)
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        for _ in range(10):  # Shift+Tab still walks back into the transcript
            await pilot.press("shift+tab")
            if isinstance(app.focused, Message):
                break
        assert app.focused is assistant
        await pilot.press("ctrl+y")
        copied.assert_called_once_with(TRANSCRIPT[1]["content"])

        assert await pilot.click("#brand")
        assert isinstance(app.focused, ChatInput)
        app.set_focus(user)
        await click_inside(pilot, assistant)
        assert isinstance(app.focused, ChatInput)


async def test_tab_reaches_messages_and_code_copy_still_works(tmp_path, monkeypatch):
    copied = Mock()
    app = resumed_chat(tmp_path)
    async with app.run_test(size=(100, 40)) as pilot:
        _, assistant = await wait_for_messages(pilot, app, 2)
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        for _ in range(20):
            await pilot.press("tab")
            if app.focused is assistant:
                break
        assert app.focused is assistant
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert isinstance(app.screen, CodePicker)
        await pilot.press("enter")
        await pilot.pause()
        copied.assert_called_once_with("print('copied')\n")
        assert app.focused is assistant


async def test_clicks_on_controls_keep_their_focus(tmp_path):
    app = resumed_chat(tmp_path)
    async with app.run_test(size=(100, 40)) as pilot:
        await wait_for_messages(pilot, app, 2)
        await pilot.press("/", "n")
        await pilot.pause()
        autocomplete = app.query_one("#autocomplete", OptionList)
        assert autocomplete.display and autocomplete.option_count
        assert await pilot.click(autocomplete, offset=(2, 1))  # row 0 is the border
        await pilot.pause()
        assert app.query_one(ChatInput).text.startswith("/n")
        assert isinstance(app.focused, ChatInput)

        app.query_one(ChatInput).clear()
        assert await pilot.click("#open-sessions")
        await pilot.pause()
        assert isinstance(app.screen, SessionPicker)
        table = app.screen.query_one("#session-table", DataTable)
        assert await pilot.click(table)
        assert app.focused is table  # modal tables keep their own focus


async def test_wheel_scrolls_the_transcript_without_moving_focus(tmp_path):
    long = [{"role": "user", "content": f"line {i}\n\nmore text"} for i in range(30)]
    app = resumed_chat(tmp_path, long)
    async with app.run_test(size=(80, 24)) as pilot:
        await wait_for_messages(pilot, app, 30)
        transcript = app.query_one("#messages", Transcript)
        transcript.scroll_home(animate=False)
        await pilot.pause()
        x, y = transcript.region.offset + (4, 2)
        for _ in range(3):
            app.post_message(MouseScrollDown(None, x, y, 0, 1, 0, False, False, False, x, y))
            await pilot.pause()
        assert transcript.scroll_y > 0
        assert isinstance(app.focused, ChatInput)


async def test_transcript_drag_selection_is_copied_with_input_focused(tmp_path, monkeypatch):
    copied = Mock()
    app = resumed_chat(tmp_path)
    async with app.run_test(size=(100, 40)) as pilot:
        _, assistant = await wait_for_messages(pilot, app, 2)
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        composer = app.query_one(ChatInput)
        composer.insert("my draft")
        composer.select_all()

        x, y = assistant.region.offset
        await drag(pilot, (x + 2, y + 1), (x + 6, y + 1))
        selected = app.screen.get_selected_text()
        assert selected
        copied.assert_called_once_with(selected)  # mouse release copies before any shortcut
        assert composer.text == "my draft"
        assert isinstance(app.focused, ChatInput)
        copied.reset_mock()
        # Starting the drag dropped the draft selection, so the composer's copy binding
        # skips and the screen copies the transcript selection.
        assert not composer.selected_text
        await pilot.press("super+c")
        copied.assert_called_once_with(selected)

        composer.select_all()  # a newer draft selection wins over the transcript one
        await pilot.press("super+c")
        copied.assert_called_with("my draft")


async def drag(pilot, start, end):
    """Drag between screen cells through App.on_event, as a terminal driver does.

    Pilot's own mouse methods bypass App.on_event, where auto-copy is armed.
    """
    for event_type, (x, y) in [(MouseDown, start), (MouseMove, end), (MouseUp, end)]:
        pilot.app.post_message(event_type(None, x, y, 0, 0, 1, False, False, False, x, y))
        await pilot.pause()


async def drag_content(pilot, widget, start, end):
    """Drag between content cells (end cell included), independent of padding/border."""
    x, y = widget.content_region.offset
    await drag(pilot, (x + start[0], y + start[1]), (x + end[0], y + end[1]))


@pytest.mark.parametrize(
    ("role", "content", "selector", "start", "end", "expected"),
    [
        ("user", "First question", ".message-body", (0, 0), (4, 0), "First"),
        ("assistant", "A **bold** answer", "MarkdownParagraph", (2, 0), (5, 0), "bold"),
        (
            "assistant",
            "```python\nalpha = 1\nbeta = 2\n```",
            "MarkdownFence Label",
            (2, 0),
            (3, 1),
            "pha = 1\nbeta",
        ),
        (
            "user",
            "First question\nSecond line",
            ".message-body",
            (6, 0),
            (5, 1),
            "question\nSecond",
        ),
        (  # dragged backwards
            "user",
            "First question\nSecond line",
            ".message-body",
            (5, 1),
            (6, 0),
            "question\nSecond",
        ),
    ],
)
async def test_mouse_selection_copies_exact_rendered_text(
    tmp_path, monkeypatch, role, content, selector, start, end, expected
):
    messages = [{"role": role, "content": content}]
    if role == "assistant":
        messages.insert(0, {"role": "user", "content": "Question"})
    app = resumed_chat(tmp_path, messages)
    copied = Mock()
    async with app.run_test(size=(100, 40)) as pilot:
        message = (await wait_for_messages(pilot, app, len(messages)))[-1]
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        await drag_content(pilot, message.query_one(selector), start, end)
        assert app.screen.get_selected_text() == expected
        copied.assert_called_once_with(expected)
        assert isinstance(app.focused, ChatInput)


async def test_click_and_empty_selection_do_not_copy(tmp_path, monkeypatch):
    app = resumed_chat(tmp_path)
    copied = Mock()
    async with app.run_test(size=(100, 40)) as pilot:
        user, _ = await wait_for_messages(pilot, app, 2)
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        body = user.query_one(".message-body")
        await drag_content(pilot, body, (0, 0), (4, 0))
        copied.assert_called_once_with("First")
        copied.reset_mock()
        await pilot.click(body)
        await pilot.pause()
        copied.assert_not_called()
        await drag_content(pilot, body, (30, 0), (35, 0))
        assert not app.screen.get_selected_text()
        copied.assert_not_called()


async def test_editable_input_drags_do_not_copy_or_recopy_old_selection(tmp_path, monkeypatch):
    app = resumed_chat(tmp_path)
    copied = Mock()
    async with app.run_test(size=(100, 40)) as pilot:
        user, _ = await wait_for_messages(pilot, app, 2)
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        await drag_content(pilot, user.query_one(".message-body"), (0, 0), (4, 0))
        copied.assert_called_once_with("First")
        copied.reset_mock()
        composer = app.query_one(ChatInput)
        composer.insert("draft stays here")
        await drag_content(pilot, composer, (0, 0), (5, 0))
        assert composer.text == "draft stays here"
        copied.assert_not_called()
        await pilot.click(composer, times=2)
        await pilot.pause()
        copied.assert_not_called()
        await pilot.press("ctrl+f")
        await pilot.pause()
        find_input = app.query_one(FindInput)
        find_input.value = "search term"
        await pilot.pause()
        await drag_content(pilot, find_input, (0, 0), (6, 0))
        copied.assert_not_called()
        await pilot.click(find_input, times=2)
        await pilot.pause()
        copied.assert_not_called()


async def test_modal_and_inline_readonly_views_auto_copy(tmp_path, monkeypatch):
    app = chat(tmp_path)
    copied = Mock()
    notifications = Mock()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        monkeypatch.setattr(app, "notify", notifications)

        # Welcome screen read-only text copies silently and keeps composer focused.
        welcome_title = app.query_one("#welcome-title", Label)
        await drag_content(pilot, welcome_title, (0, 0), (4, 0))
        copied.assert_called_once_with("drove")
        notifications.assert_not_called()
        assert isinstance(app.focused, ChatInput)
        copied.reset_mock()

        # Inline tool approval arguments/diffs outside Transcript copy and keep approval focused.
        approval = InlineToolApproval(
            "shell_execute",
            '{"command": "pytest -q"}',
            diff=("+1 -0", "+added line"),
        )
        app._active_approval = approval
        slot = app.query_one("#approval-slot")
        await slot.mount(approval)
        slot.add_class("visible")
        await pilot.pause()
        diff_label = approval.query_one("#tool-diff", Label)
        await drag_content(pilot, diff_label, (0, 0), (5, 0))
        copied.assert_called_once_with("+added")
        assert app.focused is not None and approval in app.focused.ancestors_with_self
        copied.reset_mock()

        # ChatDetails modal drag and double-click copy without stealing focus to background input.
        await pilot.click("#chat-details")
        await pilot.pause()
        details_title = app.screen.query_one("#details-title", Label)
        await drag_content(pilot, details_title, (0, 0), (3, 0))
        copied.assert_called_once_with("Chat")
        assert app.screen is not app.screen_stack[0]
        assert app.screen.focused is not None
        copied.reset_mock()

        await pilot.click(details_title, times=2)
        await pilot.pause()
        copied.assert_called_once_with("Chat info")
        await pilot.press("escape")
        await pilot.pause()
        copied.reset_mock()

        # DiffViewer (/diff) modal copies selected diff lines silently.
        app.push_screen(DiffViewer("Changes · +1 -1", "@@ -1 +1 @@\n-old\n+new"))
        await pilot.pause()
        diff_content = app.screen.query_one("#diff-content", Label)
        await drag_content(pilot, diff_content, (0, 1), (3, 1))
        copied.assert_called_once_with("-old")
        notifications.assert_not_called()


@pytest.mark.parametrize("times", [2, 3])
async def test_repeated_click_selection_copies(tmp_path, monkeypatch, times):
    app = resumed_chat(
        tmp_path,
        [
            {"role": "user", "content": "First question"},
            {"role": "user", "content": "Second question"},
        ],
    )
    copied = Mock()
    async with app.run_test(size=(100, 40)) as pilot:
        user, _ = await wait_for_messages(pilot, app, 2)
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        await pilot.click(user.query_one(".message-body"), times=times)
        await pilot.pause()
        selected = app.screen.get_selected_text()
        expected = "First question" if times == 2 else "\n› You\nFirst question"
        assert selected == expected
        copied.assert_called_with(expected)


async def test_scrollbar_drag_does_not_copy_old_selection(tmp_path, monkeypatch):
    messages = [{"role": "user", "content": f"Message {i}"} for i in range(30)]
    app = resumed_chat(tmp_path, messages)
    copied = Mock()
    async with app.run_test(size=(80, 24)) as pilot:
        bubbles = await wait_for_messages(pilot, app, 30)
        transcript = app.query_one(Transcript)
        transcript.scroll_home(animate=False)
        await pilot.pause()
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        await drag_content(pilot, bubbles[0].query_one(".message-body"), (0, 0), (6, 0))
        copied.assert_called_once_with("Message")
        copied.reset_mock()
        scrollbar = transcript.vertical_scrollbar
        assert scrollbar.region.area
        await drag_content(pilot, scrollbar, (0, 0), (0, 2))
        copied.assert_not_called()


async def test_selection_extending_outside_transcript_copies_readonly_text_only(
    tmp_path, monkeypatch
):
    app = resumed_chat(tmp_path)
    copied = Mock()
    async with app.run_test(size=(100, 40)) as pilot:
        user, _ = await wait_for_messages(pilot, app, 2)
        composer = app.query_one(ChatInput)
        composer.insert("unsent composer draft")
        await pilot.press("ctrl+f")
        await pilot.pause()
        find_input = app.query_one(FindInput)
        find_input.value = "secret-find-query"
        status = app.query_one("#guidance-label", Label)
        status.update("Outside transcript")
        await pilot.pause()
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        x, y = user.query_one(".message-body").content_region.offset
        end_x, end_y = status.content_region.offset
        await drag(pilot, (x, y), (end_x + 7, end_y))
        assert status in app.screen.selections
        copied.assert_called_once()
        copied_text = copied.call_args.args[0]
        assert "First question" in copied_text
        assert "Outside" in copied_text
        assert "unsent composer draft" not in copied_text
        assert "secret-find-query" not in copied_text


@pytest.mark.parametrize("button", [1, 2, 3])
async def test_fast_drag_copies_before_mouse_down_bubbles(tmp_path, monkeypatch, button):
    app = resumed_chat(tmp_path)
    copied = Mock()
    async with app.run_test(size=(100, 40)) as pilot:
        user, _ = await wait_for_messages(pilot, app, 2)
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        x, y = user.query_one(".message-body").content_region.offset
        # A real terminal may queue the whole gesture before the widget's MouseDown
        # has bubbled back to the app. Do not pause between incoming input events.
        for event_type, position in [(MouseDown, x), (MouseMove, x + 4), (MouseUp, x + 4)]:
            app.post_message(
                event_type(None, position, y, 0, 0, button, False, False, False, position, y)
            )
        await pilot.pause()
        assert app.screen.get_selected_text() == "First"
        copied.assert_called_once_with("First")
        assert app._selection_screen is None  # the bubbled press must not re-arm the copy


async def test_mouse_selection_across_messages_copies_exact_text(tmp_path, monkeypatch):
    app = resumed_chat(
        tmp_path,
        [
            {"role": "user", "content": "First question"},
            {"role": "user", "content": "Second question"},
        ],
    )
    copied = Mock()
    async with app.run_test(size=(100, 40)) as pilot:
        first, second = await wait_for_messages(pilot, app, 2)
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        x, y = first.query_one(".message-body").content_region.offset
        end_x, end_y = second.query_one(".message-body").content_region.offset
        await drag(pilot, (x + 6, y), (end_x + 6, end_y))
        selected = app.screen.get_selected_text()
        assert selected is not None
        # Textual includes blank container separators; their position may vary for
        # widgets sharing a row. Keep every separator exactly as explicitly copied.
        assert [line for line in selected.splitlines() if line] == ["question", "› You", "Second"]
        copied.assert_called_once_with(selected)


async def test_expanded_reasoning_selection_copies(tmp_path, monkeypatch):
    app = resumed_chat(tmp_path)
    copied = Mock()
    async with app.run_test(size=(100, 40)) as pilot:
        _, assistant = await wait_for_messages(pilot, app, 2)
        await assistant.append_thinking("Reasoning detail")
        assistant.query_one(Collapsible).collapsed = False
        await pilot.pause()
        monkeypatch.setattr(app, "copy_to_clipboard", copied)
        await drag_content(pilot, assistant.query_one(f"#thinking-{id(assistant)}"), (0, 0), (8, 0))
        assert app.screen.get_selected_text() == "Reasoning"
        copied.assert_called_once_with("Reasoning")


# ── TUI design rules: priority, contextual guidance, monochrome, contrast ──────


LONG_MODEL = "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M"


@pytest.mark.parametrize(("width", "compact"), [(44, True), (80, True), (140, False)])
async def test_header_keeps_the_model_name_before_the_brand_prefix(tmp_path, width, compact):
    app = ChatApp("http://localhost:8080", LONG_MODEL, tmp_path, None)
    async with app.run_test(size=(width, 24)) as pilot:
        await pilot.pause()
        brand = app.query_one("#brand", Label).render().plain
        if compact:
            # Not enough room: the "drove" prefix and provider path go first.
            assert app.has_class("compact")
            assert not brand.startswith("drove")
            assert brand.startswith("Qwen3-Coder")
        else:
            assert brand == f"drove · {LONG_MODEL}"
        for selector in ("#new-chat", "#chat-details"):
            assert app.screen.region.contains_region(app.query_one(selector).region)


async def test_header_widens_back_to_the_full_brand_on_resize(tmp_path):
    app = ChatApp("http://localhost:8080", LONG_MODEL, tmp_path, None)
    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        assert app.has_class("compact")
        await pilot.resize_terminal(140, 24)
        await pilot.pause()
        await pilot.pause()
        assert not app.has_class("compact")
        assert app.query_one("#brand", Label).render().plain == f"drove · {LONG_MODEL}"


async def test_small_header_reserves_space_for_the_model_beside_context(tmp_path):
    app = ChatApp("http://localhost:8080", LONG_MODEL, tmp_path, None)
    async with app.run_test(size=(50, 20)) as pilot:
        app._set_context_length(32768)
        app._record_usage({"prompt_tokens": 24832, "completion_tokens": 128})
        app._update_status()
        await pilot.pause()
        assert app.query_one("#ctx-meter").display
        assert app.query_one("#brand").content_size.width >= len("Qwen3-Coder")
        for selector in ("#chat-details", "#new-chat", "#ctx-meter"):
            assert app.screen.region.contains_region(app.query_one(selector).region)


async def test_tips_wait_while_an_approval_owns_enter_and_escape(tmp_path):
    app = chat(tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app._next_hint() == "send"
        app._active_approval = InlineToolApproval("shell_execute", '{"command": "ls"}')
        assert app._next_hint() is None
        app._active_approval = None
        app._completed_hints.update({"send", "newline", "commands", "details"})
        app.is_generating = True
        app._update_guidance()
        assert app._next_hint() == "stop"
        # Esc denies the pending call, so teaching "Esc stops the reply" would mislead.
        app._active_approval = InlineToolApproval("shell_execute", '{"command": "ls"}')
        app._update_guidance()
        assert app._next_hint() is None
        assert not app.query_one("#guidance").display
        app._active_approval = None
        app.is_generating = False


async def test_f1_opens_help(tmp_path):
    app = chat(tmp_path)
    async with app.run_test() as pilot:
        await pilot.press("f1")
        await wait_for_messages(pilot, app, 1)
        help_text = app.query_one(Message)._content
        assert "Available commands" in help_text
        assert "Ctrl+End" in help_text and "F1" in help_text


async def test_focused_message_is_marked_without_relying_on_colour(tmp_path):
    app = resumed_chat(tmp_path)
    async with app.run_test() as pilot:
        bubbles = await wait_for_messages(pilot, app, len(TRANSCRIPT))
        bubbles[0].focus()
        await pilot.pause()
        header = bubbles[0].query_one(".message-header", Label)
        # Reverse video survives NO_COLOR's monochrome filter; a tinted background may not.
        assert header.styles.text_style.reverse
        other = bubbles[1].query_one(".message-header", Label)
        assert not other.styles.text_style.reverse


def _contrast(a, b) -> float:
    def channel(value: int) -> float:
        v = value / 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    def luminance(color) -> float:
        return 0.2126 * channel(color.r) + 0.7152 * channel(color.g) + 0.0722 * channel(color.b)

    high, low = sorted([luminance(a), luminance(b)], reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme", ["textual-dark", "textual-light", "drove"])
async def test_role_headings_stay_readable_across_themes(tmp_path, theme):
    session = new_session("a")
    session.messages = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "model": "a", "content": "Answer"},
    ]
    app = ChatApp("http://localhost:8080", "a", tmp_path, None, theme=theme, resume_session=session)
    async with app.run_test() as pilot:
        await wait_for_messages(pilot, app, 2)
        background = app.screen.styles.background
        labels = {
            "user heading": app.query_one("Message.user .message-header"),
            "assistant heading": app.query_one("Message.assistant .message-header"),
            "brand": app.query_one("#brand"),
            "prompt glyph": app.query_one("#prompt-glyph"),
        }
        for name, label in labels.items():
            # Raw $accent on textual-light measured 1.5:1; the text-* variants clear 3:1.
            assert _contrast(label.styles.color, background) >= 3, (theme, name)


async def test_stopped_state_survives_a_truncated_heading(tmp_path):
    long_model = "org/" + "very-long-model-name-" * 4 + ":Q4_K_M"
    bubble = Message("assistant", "partial", stopped=True, model=long_model)
    # The state leads, so cutting a long model id at the end never hides it.
    assert bubble._heading_text().startswith("● Stopped · org/")


async def test_slash_menu_shows_usage_once_and_names_its_keys(tmp_path):
    app = chat(tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        tip = app.query_one("#guidance-label", Label).render().plain
        app.query_one(ChatInput).insert("/th")
        await pilot.pause()
        options = app.query_one("#autocomplete", OptionList)
        prompt = options.get_option_at_index(0).prompt
        assert options.get_option_at_index(0).id == "/thinking"
        # The name appears once, its arguments beside it, then what it does.
        assert prompt.plain.startswith("/thinking [on|off|show|fold|hide]")
        assert prompt.plain.count("/thinking") == 1
        assert prompt.plain.rstrip().endswith("model thinking and how it shows")
        styles = {str(span.style) for span in prompt.spans}
        assert "bold underline" in styles  # the typed "/th"
        assert "dim" in styles
        # Enter and Tab act on the menu now: the guidance row says so.
        legend = app.query_one("#guidance-label", Label).render().plain
        assert legend == "↑↓ choose · Enter run · Tab fill in · Esc close"
        assert not app.query_one("#dismiss-tip").display
        await pilot.press("escape")
        await pilot.pause()
        assert app.query_one("#guidance-label", Label).render().plain == tip


async def test_info_groups_details_and_fits_its_content(tmp_path):
    app = chat(tmp_path)
    async with app.run_test(size=(100, 50)) as pilot:
        await pilot.click("#chat-details")
        await pilot.pause()
        text = app.screen.query_one("#details-content", Label).render().plain
        headings = [line for line in text.splitlines() if line.startswith("── ")]
        assert headings == [
            "── Model ──",
            "── Conversation ──",
            "── Context ──",
            "── Last reply ──",
        ]
        # Tall enough to show everything without scrolling on a 50-row terminal.
        scroll = app.screen.query_one("#details-scroll")
        assert scroll.max_scroll_y == 0
        assert app.screen.region.contains_region(app.screen.query_one("#close-details").region)


@pytest.mark.parametrize("width", [40, 80])
async def test_a_long_activity_never_pushes_the_follow_button_off_screen(tmp_path, width):
    app = chat(tmp_path)
    async with app.run_test(size=(width, 24)) as pilot:
        await pilot.pause()
        app.query_one("#status-bar").add_class("visible")
        app.query_one("#activity-label", Label).update(
            "Running pytest tests/test_proxy.py -k 'restart and health' -x --tb=short… 12s"
        )
        app.query_one("#follow-output").add_class("visible")
        await pilot.pause()
        await pilot.pause()
        follow = app.query_one("#follow-output")
        assert follow.region.width > 0
        assert app.screen.region.contains_region(follow.region)


def test_slash_menu_descriptions_share_one_column():
    from drove.tui.app import (
        COMMAND_COLUMN_MAX,
        _command_prompt,
        _command_row,
        _command_usage_cells,
    )

    commands = {
        "/autocompact": "/autocompact [on|off|N%] — summarise older turns",
        "/new": "Start a new conversation",
        "/diff": "/diff [all] — file changes",
    }
    rows = [_command_row(cmd, desc) for cmd, desc in commands.items()]
    longest = max(_command_usage_cells(cmd, args) for cmd, args, _ in rows)
    width = max(12, min(COMMAND_COLUMN_MAX, longest))
    prompts = [_command_prompt(cmd, args, desc, "", width) for cmd, args, desc in rows]
    starts = {
        len(prompt.plain) - len(desc) for prompt, (_, _, desc) in zip(prompts, rows, strict=True)
    }
    assert len(starts) == 1  # the longest row with arguments lines up with the rest
    assert all(prompt.no_wrap and prompt.overflow == "ellipsis" for prompt in prompts)


def test_a_wrapped_slash_menu_description_stays_in_its_column():
    from drove.tui.app import _command_description_start, _command_prompt

    desc = "Summarise the older turns of this conversation into one short note"
    prompt = _command_prompt("/compact", "[tools]", desc, "", 16, wrap=24)
    first, *rest = prompt.plain.split("\n")
    start = _command_description_start("/compact", "[tools]", 16)
    assert first.startswith("/compact [tools]") and len(first) - start <= 24
    assert rest and all(line[:start].isspace() and len(line) - start <= 24 for line in rest)
    words = " ".join(line[start:] for line in [first, *rest]).split()
    assert words == desc.split()  # nothing lost, nothing cut


async def test_the_highlighted_slash_command_shows_its_whole_description(tmp_path):
    long = "Do something useful with a description far too long for one line of the menu"
    app = chat(tmp_path)
    async with app.run_test(size=(70, 30)) as pilot:
        await pilot.pause()
        app._show_autocomplete([("/one", long), ("/two", long)], "/")
        await pilot.pause()
        await pilot.pause()
        options = app.query_one("#autocomplete", OptionList)

        def lines(index: int) -> list[str]:
            return options.get_option_at_index(index).prompt.plain.split("\n")

        assert len(lines(0)) > 1  # highlighted: the whole description, wrapped
        assert " ".join(" ".join(lines(0)).split()[1:]) == long
        assert len(lines(1)) == 1  # the rest stay one line, cut with an ellipsis
        await pilot.press("down")
        await pilot.pause()
        assert options.highlighted == 1
        assert len(lines(0)) == 1
        assert len(lines(1)) > 1


async def test_chat_logo_fits_welcome(tmp_path, monkeypatch):
    monkeypatch.delenv("DROVE_LOGO", raising=False)
    app = chat(tmp_path)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        logo = app.query_one("#welcome-logo", Label)
        assert logo.region.height == 8
        assert "▄█▀████" in logo.render().plain
        assert logo.region.bottom <= app.query_one("#welcome-title").region.y
        await pilot.resize_terminal(44, 20)
        await pilot.pause()
        assert not logo.display
        assert isinstance(app.focused, ChatInput)
