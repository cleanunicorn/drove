"""drove chat input history: Up/Down recall, Ctrl+R search, persistence, queued take-back."""

import json
from unittest.mock import Mock

from textual.widgets import OptionList

from drove.input_history import load_history
from drove.tui import ChatApp, ChatInput, HistorySearch


def make_app(tmp_path, monkeypatch, entries=None, *, history_file=None):
    path = history_file or tmp_path / "chat-history.json"
    if entries is not None:
        path.write_text(json.dumps({"version": 1, "entries": entries}))
    app = ChatApp("http://localhost:8080", "m", tmp_path, None, history_file=path)
    start = Mock()
    monkeypatch.setattr(app, "_start_turn", start)
    return app, start


def set_draft(field: ChatInput, text: str) -> None:
    field.load_text(text)
    field.move_cursor(field.document.end)


async def test_up_recalls_older_down_goes_forward_and_restores_draft(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, ["one", "two"])
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        set_draft(field, "draft")
        await pilot.press("up")
        assert field.text == "two"
        assert field.cursor_location == (0, 3)
        await pilot.press("up")
        assert field.text == "one"
        await pilot.press("up")  # already at the oldest entry
        assert field.text == "one"
        await pilot.press("down")
        assert field.text == "two"
        await pilot.press("down")
        assert field.text == "draft"
        await pilot.press("down")  # not browsing: Down is an ordinary cursor key
        assert field.text == "draft"


async def test_up_in_empty_composer_shows_the_last_sent_message(tmp_path, monkeypatch):
    app, start = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        await pilot.press("up")  # nothing to recall yet
        assert field.text == ""
        set_draft(field, "hello there")
        await pilot.press("enter")
        await pilot.pause()
        start.assert_called_once_with("hello there", ())  # no images attached
        assert field.text == ""
        await pilot.press("up")
        assert field.text == "hello there"
        await pilot.press("down")
        assert field.text == ""


async def test_multiline_text_moves_the_cursor_before_switching_entries(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, ["single", "l1\nl2\nl3"])
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        set_draft(field, "x\ny")
        await pilot.press("up")  # on the second line of the draft: cursor moves
        assert field.text == "x\ny"
        assert field.cursor_location[0] == 0
        await pilot.press("up")
        assert field.text == "l1\nl2\nl3"
        assert field.cursor_location == (0, 2)
        await pilot.press("down")  # inside the recalled entry: cursor moves
        assert field.text == "l1\nl2\nl3"
        assert field.cursor_location[0] == 1
        await pilot.press("down")
        assert field.cursor_location[0] == 2
        await pilot.press("up", "up")
        assert field.text == "l1\nl2\nl3"
        await pilot.press("up")  # first line: switch to the older entry
        assert field.text == "single"
        await pilot.press("down")
        assert field.text == "l1\nl2\nl3"
        assert field.cursor_location == (2, 2)  # Down lands on the last line
        await pilot.press("down")
        assert field.text == "x\ny"


async def test_edited_recall_becomes_the_draft(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, ["one", "two"])
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        await pilot.press("up", "up")
        assert field.text == "one"
        await pilot.press("end", "!")
        assert field.text == "one!"
        await pilot.press("up")
        assert field.text == "two"
        await pilot.press("down")
        assert field.text == "one!"


async def test_slash_command_autocomplete_keeps_up_and_down(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, ["hello"])
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        set_draft(field, "/")
        await pilot.pause()
        ac = app.query_one("#autocomplete", OptionList)
        assert ac.has_class("visible")
        await pilot.press("down")
        assert ac.highlighted == 1
        await pilot.press("up")
        assert ac.highlighted == 0
        await pilot.press("up")
        assert field.text == "/"


async def test_slash_commands_are_not_stored_but_escapes_are_stored_as_typed(tmp_path, monkeypatch):
    app, start = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        for text in ["/help", "//tmp/example", "plain"]:
            set_draft(field, text)
            await pilot.press("enter")
            await pilot.pause()
        assert [call.args[0] for call in start.call_args_list] == ["/tmp/example", "plain"]
    assert load_history(tmp_path / "chat-history.json") == ["//tmp/example", "plain"]


async def test_history_survives_a_restart_and_dedups_repeats(tmp_path, monkeypatch):
    first, _ = make_app(tmp_path, monkeypatch)
    async with first.run_test() as pilot:
        field = first.query_one(ChatInput)
        for text in ["older", "newer", "newer"]:
            set_draft(field, text)
            await pilot.press("enter")
            await pilot.pause()

    second, _ = make_app(tmp_path, monkeypatch)
    async with second.run_test() as pilot:
        field = second.query_one(ChatInput)
        await pilot.press("up")
        assert field.text == "newer"
        await pilot.press("up")
        assert field.text == "older"
    assert load_history(tmp_path / "chat-history.json") == ["older", "newer"]


async def test_corrupt_history_file_is_tolerated_and_rewritten(tmp_path, monkeypatch):
    path = tmp_path / "chat-history.json"
    path.write_text("{broken")
    app, _ = make_app(tmp_path, monkeypatch, history_file=path)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        await pilot.press("up")
        assert field.text == ""
        set_draft(field, "fresh")
        await pilot.press("enter")
        await pilot.pause()
    assert load_history(path) == ["fresh"]


async def test_unwritable_history_warns_once_and_keeps_working(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    app, start = make_app(tmp_path, monkeypatch, history_file=blocker / "history.json")
    notify = Mock()
    monkeypatch.setattr(app, "notify", notify)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        for text in ["a", "b"]:
            set_draft(field, text)
            await pilot.press("enter")
            await pilot.pause()
        assert start.call_count == 2
        notify.assert_called_once()
        await pilot.press("up")
        assert field.text == "b"


async def test_ctrl_r_picks_a_sent_message(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, ["alpha", "beta\nsecond line", "gamma"])
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        set_draft(field, "draft")
        await pilot.press("ctrl+r")
        await pilot.pause()
        assert isinstance(app.screen, HistorySearch)
        options = app.screen.query_one("#history-list", OptionList)
        prompts = [str(options.get_option_at_index(i).prompt) for i in range(options.option_count)]
        assert prompts == ["gamma", "beta ⏎ second line", "alpha"]  # newest first
        await pilot.press(*"bet")
        await pilot.pause()
        assert options.option_count == 1
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, HistorySearch)
        assert field.text == "beta\nsecond line"
        assert app.focused is field


async def test_ctrl_r_navigates_and_escape_cancels(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, ["alpha", "beta"])
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        set_draft(field, "keep me")
        await pilot.press("ctrl+r")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, HistorySearch)
        assert field.text == "keep me"

        await pilot.press("ctrl+r")
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()
        assert field.text == "alpha"


async def test_ctrl_r_with_no_history_does_not_open(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+r")
        await pilot.pause()
        assert not isinstance(app.screen, HistorySearch)


async def test_up_in_empty_composer_takes_back_the_last_queued_message(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, ["old"])
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        app.is_generating = True
        for text in ["first", "//second"]:
            set_draft(field, text)
            await pilot.press("enter")
            await pilot.pause()
        assert [prompt.text for prompt in app._queue] == ["first", "/second"]
        taken = app._queue[-1].bubble
        await pilot.press("up")
        await pilot.pause()
        assert field.text == "//second"  # the escape is kept, so resending is not a command
        assert [prompt.text for prompt in app._queue] == ["first"]
        assert not taken.is_attached
        # A non-empty composer recalls history instead of taking back.
        await pilot.press("up", "up")
        assert field.text == "first"
        assert len(app._queue) == 1
        app.is_generating = False


async def test_soft_wrapped_line_moves_the_cursor_before_switching_entries(tmp_path, monkeypatch):
    long_entry = "older " * 30
    app, _ = make_app(tmp_path, monkeypatch, [long_entry.strip(), "newest"])
    async with app.run_test(size=(40, 20)) as pilot:
        field = app.query_one(ChatInput)
        draft = "word " * 40
        set_draft(field, draft)
        wrapped = field.wrapped_document
        assert wrapped.height > 2
        await pilot.press("up")  # last visual row of one long line: cursor moves
        assert field.text == draft
        assert wrapped.location_to_offset(field.cursor_location).y == wrapped.height - 2
        for _ in range(wrapped.height - 2):
            await pilot.press("up")
        assert field.text == draft
        assert wrapped.location_to_offset(field.cursor_location).y == 0
        await pilot.press("up")
        assert field.text == "newest"
        await pilot.press("up")
        assert field.text == long_entry.strip()
        # Recall lands on the first visual row, so Up keeps stepping through entries.
        wrapped = field.wrapped_document
        assert wrapped.location_to_offset(field.cursor_location).y == 0
        await pilot.press("down")  # first visual row of a wrapped entry: cursor moves
        assert field.text == long_entry.strip()
        for _ in range(wrapped.height - 2):
            await pilot.press("down")
        assert field.text == long_entry.strip()
        await pilot.press("down")
        assert field.text == "newest"
        await pilot.press("down")
        assert field.text == draft
