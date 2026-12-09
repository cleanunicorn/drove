"""Image attachments in drove chat: /image, chips, paste, payload, sessions, warnings."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

import httpx
import pytest
from textual import events

from drove.chat_images import ImageAttachment, user_content
from drove.chat_models import CatalogError, ChatModel
from drove.sessions import load_session, new_session, save_session
from drove.tui import AttachmentChip, ChatApp, ChatInput, Message

PNG = b"\x89PNG\r\n\x1a\n" + b"\x02" * 32
URL = "data:image/png;base64," + base64.b64encode(PNG).decode()


def catalog(monkeypatch, capabilities: tuple[str, ...] | None, model: str = "m") -> list[str]:
    """Serve one catalog entry for *model*; return the list of lookups made."""
    calls: list[str] = []

    async def fetch(base_url, api_key):
        calls.append(base_url)
        return [ChatModel(model, capabilities=capabilities)]

    monkeypatch.setattr("drove.tui.fetch_models_async", fetch)
    return calls


def offline_catalog(monkeypatch) -> None:
    async def fetch(base_url, api_key):
        raise CatalogError("offline")

    monkeypatch.setattr("drove.tui.fetch_models_async", fetch)


def image_file(tmp_path: Path, name: str = "cat.png") -> Path:
    path = tmp_path / name
    path.write_bytes(PNG)
    return path


def notes(app: ChatApp) -> list[str]:
    return [m._content for m in app.query(Message) if m._role == "system-note"]


def chips(app: ChatApp) -> list[str]:
    return [str(chip.label) for chip in app.query(AttachmentChip)]


async def command(app: ChatApp, pilot, text: str) -> None:
    field = app.query_one(ChatInput)
    field.load_text(text)
    await pilot.press("enter")
    await app.workers.wait_for_complete()
    await pilot.pause()


async def wait_idle(app: ChatApp, pilot) -> None:
    async with asyncio.timeout(3):
        while app.is_generating or app._queue:
            await pilot.pause()
    await app.workers.wait_for_complete()
    await pilot.pause()


@pytest.mark.parametrize(
    ("setup", "expected"),
    [
        ("missing", "No such file"),
        ("text", "not a PNG, JPEG, GIF or WebP image"),
        ("large", "the limit is 10.0 MB"),
        ("dir", "not a regular file"),
    ],
)
async def test_image_command_explains_rejected_files(tmp_path, monkeypatch, setup, expected):
    catalog(monkeypatch, ("text", "vision"))
    target = tmp_path / "input.png"
    if setup == "text":
        target.write_text("hello")
    elif setup == "large":
        with target.open("wb") as file:
            file.write(PNG)
            file.truncate(11 * 1024 * 1024)
    elif setup == "dir":
        target.mkdir()
    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    async with app.run_test() as pilot:
        await command(app, pilot, f"/image {target}")
        assert any(
            note.startswith("Image not attached:") and expected in note for note in notes(app)
        )
        assert chips(app) == []
        assert not app.query_one("#attachments").has_class("visible")


async def test_attached_image_shows_a_chip_and_is_sent_as_a_data_url(tmp_path, monkeypatch):
    path = image_file(tmp_path, "my cat.png")
    requests: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            row = {"id": "m", "drove": {"chat": True, "capabilities": ["text", "vision"]}}
            return httpx.Response(200, json={"data": [row]})
        requests.append(json.loads(request.content))
        body = 'data: {"choices":[{"delta":{"content":"A cat."}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=body)

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient", lambda **kwargs: real_client(transport=transport, **kwargs)
    )
    monkeypatch.setattr("drove.tui.fetch_context_length", _no_context)
    sessions = tmp_path / "sessions"
    app = ChatApp("http://localhost:8080", "m", sessions, None)
    async with app.run_test() as pilot:
        await command(app, pilot, f"/image {path}")  # unquoted path with a space
        assert chips(app) == ["▣ my cat.png ×"]
        assert app.query_one("#attachments").has_class("visible")
        assert app.query_one("#attachments").region.height == 1
        assert notes(app) == []  # vision model: no warning
        await command(app, pilot, "What is this?")
        await wait_idle(app, pilot)
        assert chips(app) == []
        assert not app.query_one("#attachments").has_class("visible")
        user = [m._content for m in app.query(Message) if m._role == "user"]
        assert user == ["What is this?\n[image: my cat.png]"]
    assert requests[0]["messages"][-1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": URL}},
        ],
    }
    saved = next((sessions / "m").glob("*.json"))
    assert "base64" not in saved.read_text()
    loaded = load_session(saved)
    assert loaded.messages[0]["content"][1]["name"] == "my cat.png"
    asset = loaded.messages[0]["content"][1]["asset"]
    assert (saved.with_name(f"{loaded.id}.assets") / asset).read_bytes() == PNG


async def _no_context(base_url, api_key, model):
    return None


async def test_chip_removal_by_click_delete_and_clear(tmp_path, monkeypatch):
    catalog(monkeypatch, None)
    a, b, c = (image_file(tmp_path, name) for name in ("a.png", "b.png", "c.png"))
    sent: list[list[dict]] = []

    async def stream(messages):
        sent.append([dict(message) for message in messages])
        yield {"kind": "content", "chunk": "ok"}

    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test() as pilot:
        await command(app, pilot, f"/image '{a}' '{b}' '{c}'")
        assert chips(app) == ["▣ a.png ×", "▣ b.png ×", "▣ c.png ×"]
        await pilot.click(AttachmentChip)  # the first chip
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert chips(app) == ["▣ b.png ×", "▣ c.png ×"]
        app.query(AttachmentChip).last().focus()
        await pilot.press("delete")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert chips(app) == ["▣ b.png ×"]
        assert app.focused is app.query_one(ChatInput)
        await command(app, pilot, "/image clear")
        assert chips(app) == []
        assert notes(app)[-1] == "Removed 1 image."
        await command(app, pilot, "plain text")
        await wait_idle(app, pilot)
    assert sent[0][-1] == {"role": "user", "content": "plain text"}


async def test_bare_image_command_lists_attachments_and_usage(tmp_path, monkeypatch):
    catalog(monkeypatch, None)
    path = image_file(tmp_path)
    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    async with app.run_test() as pilot:
        await command(app, pilot, "/image")
        assert "Use /image PATH" in notes(app)[-1] and "Attached" not in notes(app)[-1]
        await command(app, pilot, f"/image {path}")
        await command(app, pilot, "/image")
        assert notes(app)[-1].startswith("Attached: cat.png\n")
        await command(app, pilot, "/help")
        assert "/image" in notes(app)[-1]


async def test_pasted_image_path_attaches_instead_of_inserting_text(tmp_path, monkeypatch):
    catalog(monkeypatch, None)
    path = image_file(tmp_path, "drop me.png")
    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    async with app.run_test() as pilot:
        field = app.query_one(ChatInput)
        field.focus()
        app.post_message(events.Paste(f"'{path}'"))
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert chips(app) == ["▣ drop me.png ×"]
        assert field.text == ""
        app.post_message(events.Paste("just some words"))
        await pilot.pause()
        assert field.text == "just some words"
        assert chips(app) == ["▣ drop me.png ×"]


def recorder(app: ChatApp, monkeypatch) -> list[list[dict]]:
    sent: list[list[dict]] = []

    async def stream(messages):
        sent.append([dict(message) for message in messages])
        yield {"kind": "content", "chunk": "ok"}

    monkeypatch.setattr(app, "_stream_chat", stream)
    return sent


BLOCKED = (
    "m does not list the vision capability, so images are not sent to it. "
    "Switch to a vision model with /model, or remove the images with /image clear."
)


async def test_non_vision_model_blocks_the_send_and_keeps_draft_and_chips(tmp_path, monkeypatch):
    catalog(monkeypatch, ("text", "tools"))
    path = image_file(tmp_path)
    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    sent = recorder(app, monkeypatch)
    async with app.run_test() as pilot:
        await command(app, pilot, f"/image {path}")
        assert notes(app) == [BLOCKED]  # told up front, at attach time
        await command(app, pilot, "describe")
        assert notes(app) == [BLOCKED, BLOCKED]
        assert app.query_one(ChatInput).text == "describe"
        assert chips(app) == ["▣ cat.png ×"]
        assert not app.is_generating and sent == []
        assert [m for m in app.query(Message) if m._role == "user"] == []
        await command(app, pilot, "/image clear")
        await command(app, pilot, "describe")
        await wait_idle(app, pilot)
    assert sent[0][-1] == {"role": "user", "content": "describe"}


@pytest.mark.parametrize(("capabilities", "sends"), [(("text",), False), (("vision",), True)])
async def test_send_looks_up_capabilities_it_has_not_cached(
    tmp_path, monkeypatch, capabilities, sends
):
    calls = catalog(monkeypatch, capabilities)
    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    sent = recorder(app, monkeypatch)
    async with app.run_test() as pilot:
        app._attachments.append((1, ImageAttachment("cat.png", "png", PNG)))
        await command(app, pilot, "describe")
        await wait_idle(app, pilot)
        assert len(calls) == 1
        assert (notes(app) == [BLOCKED]) is not sends
        assert (app.query_one(ChatInput).text == "") is sends
    assert len(sent) == int(sends)
    if sends:
        assert sent[0][-1]["content"][1]["type"] == "image"


async def test_queued_images_pause_the_queue_when_the_model_lacks_vision(tmp_path, monkeypatch):
    catalog(monkeypatch, ("text", "vision"))
    release = asyncio.Event()
    sent: list[list[dict]] = []

    async def stream(messages):
        sent.append([dict(message) for message in messages])
        if len(sent) == 1:
            await release.wait()
        yield {"kind": "content", "chunk": "ok"}

    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test() as pilot:
        app._start_turn("first")
        await pilot.pause()
        app._attachments.append((1, ImageAttachment("cat.png", "png", PNG)))
        app.query_one(ChatInput).load_text("second")
        await pilot.press("enter")  # not command(): the first reply's worker is still waiting
        async with asyncio.timeout(3):
            while not app._queue:
                await pilot.pause()
        # The active model became text-only while the message waited.
        app._capabilities = ("text",)
        release.set()
        async with asyncio.timeout(3):
            while app.is_generating or not app._queue_paused:
                await pilot.pause()
        await pilot.pause()
        assert len(app._queue) == 1 and app._queue[0].text == "second"
        assert notes(app)[-1].startswith("Queue paused: m does not list the vision capability")
        assert app.query_one("#resume-queue").has_class("visible")
    assert len(sent) == 1


@pytest.mark.parametrize("source", ["unknown-capabilities", "offline", "not-listed"])
async def test_unknown_capability_sends_without_a_note(tmp_path, monkeypatch, source):
    if source == "offline":
        offline_catalog(monkeypatch)
    elif source == "not-listed":
        catalog(monkeypatch, ("text",), model="other")
    else:
        catalog(monkeypatch, None)
    path = image_file(tmp_path)
    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    async with app.run_test() as pilot:
        sent = recorder(app, monkeypatch)
        await command(app, pilot, f"/image {path}")
        assert chips(app) == ["▣ cat.png ×"]
        await command(app, pilot, "describe")
        await wait_idle(app, pilot)
        assert not any("vision" in note for note in notes(app))
    assert sent[0][-1]["content"][1]["type"] == "image"


async def test_images_queued_during_a_reply_go_with_their_message(tmp_path, monkeypatch):
    catalog(monkeypatch, None)
    release = asyncio.Event()
    sent: list[list[dict]] = []

    async def stream(messages):
        sent.append([dict(message) for message in messages])
        if len(sent) == 1:
            await release.wait()
        yield {"kind": "content", "chunk": "ok"}

    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test() as pilot:
        app._start_turn("first")
        await pilot.pause()
        app._attachments.append((1, ImageAttachment("cat.png", "png", PNG)))
        field = app.query_one(ChatInput)
        field.load_text("second")
        await pilot.press("enter")
        await pilot.pause()
        assert len(app._queue) == 1 and app._queue[0].images
        queued = app._queue[0].bubble
        assert queued.text == "second\n[image: cat.png]"
        release.set()
        await wait_idle(app, pilot)
    assert sent[0][-1] == {"role": "user", "content": "first"}
    assert sent[1][-1]["content"][0] == {"type": "text", "text": "second"}
    assert sent[1][-1]["content"][1]["type"] == "image"


async def test_resumed_image_session_replays_a_placeholder_and_resends_the_image(
    tmp_path, monkeypatch
):
    sessions = tmp_path / "sessions"
    image = ImageAttachment("cat.png", "png", PNG)
    session = new_session("m", endpoint="http://localhost:8080")
    session.messages += [
        {"role": "user", "content": user_content("What is this?", [image])},
        {"role": "assistant", "content": "A cat."},
    ]
    session.assets[image.asset] = PNG
    save_session(sessions, session)
    resumed = load_session(next((sessions / "m").glob("*.json")))
    assert resumed.assets == {}

    requests: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient", lambda **kwargs: real_client(transport=transport, **kwargs)
    )
    monkeypatch.setattr("drove.tui.fetch_context_length", _no_context)
    app = ChatApp("http://localhost:8080", "m", sessions, None, resume_session=resumed)
    async with app.run_test() as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        await pilot.pause()
        user = [m._content for m in app.query(Message) if m._role == "user"]
        assert user == ["What is this?\n[image: cat.png]"]
        await command(app, pilot, "and the colour?")
        await wait_idle(app, pilot)
    assert requests[0]["messages"][0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": URL},
    }
    assert requests[0]["messages"][-1] == {"role": "user", "content": "and the colour?"}


async def test_unresolvable_image_path_is_a_note_not_a_crash(tmp_path, monkeypatch):
    catalog(monkeypatch, None)
    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    async with app.run_test() as pilot:
        await command(app, pilot, "/image ~nosuchuser-drove/a.png")
        assert notes(app)[-1].startswith("Image not attached:")
        app.post_message(events.Paste("about ~5 minutes"))
        await pilot.pause()
        assert app.query_one(ChatInput).text == "about ~5 minutes"
        assert app.is_running


async def test_taking_back_a_queued_message_restores_its_images(tmp_path, monkeypatch):
    catalog(monkeypatch, None)
    release = asyncio.Event()

    async def stream(messages):
        await release.wait()
        yield {"kind": "content", "chunk": "ok"}

    app = ChatApp("http://localhost:8080", "m", tmp_path / "sessions", None)
    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test() as pilot:
        app._start_turn("first")
        await pilot.pause()
        app._attachments.append((1, ImageAttachment("cat.png", "png", PNG)))
        app.query_one(ChatInput).load_text("second")
        await pilot.press("enter")
        await pilot.pause()
        assert len(app._queue) == 1 and chips(app) == []
        app.query_one(ChatInput).focus()
        await pilot.press("up")
        await pilot.pause()
        await pilot.pause()
        assert not app._queue
        assert app.query_one(ChatInput).text == "second"
        assert chips(app) == ["▣ cat.png ×"]
        release.set()
        await wait_idle(app, pilot)


async def test_undo_puts_the_message_text_and_its_images_back(tmp_path, monkeypatch):
    catalog(monkeypatch, None)

    async def stream(messages):
        yield {"kind": "content", "chunk": "A cat."}

    sessions = tmp_path / "sessions"
    app = ChatApp("http://localhost:8080", "m", sessions, None)
    monkeypatch.setattr(app, "_stream_chat", stream)
    async with app.run_test() as pilot:
        app._attachments.append((1, ImageAttachment("cat.png", "png", PNG)))
        await command(app, pilot, "What is this?")
        await wait_idle(app, pilot)
        assert chips(app) == []
        await command(app, pilot, "/undo")
        assert app._history == []
        assert app.query_one(ChatInput).text == "What is this?"
        assert chips(app) == ["▣ cat.png ×"]
        assert app._attachments[0][1].data == PNG
