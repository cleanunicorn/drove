"""Image attachments in drove chat: /image, paste, removal, payload, sessions, warnings."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from drove.chat_images import ImageAttachment, user_content
from drove.chat_models import CatalogError, ChatModel
from drove.sessions import load_session, new_session, save_session
from drove.tui.go_client import GoChat
from tests.chat_helpers import idle, messages, notes, shutdown_chat, submit, until

PNG = b"\x89PNG\r\n\x1a\n" + b"\x02" * 32
URL = "data:image/png;base64," + base64.b64encode(PNG).decode()


def catalog(
    monkeypatch: pytest.MonkeyPatch, capabilities: tuple[str, ...] | None, model: str = "m"
) -> list[str]:
    """Serve one catalog entry for *model*; return the list of lookups made."""
    calls: list[str] = []

    async def fetch(base_url: str, api_key: str | None) -> list[ChatModel]:
        calls.append(base_url)
        return [ChatModel(model, capabilities=capabilities)]

    monkeypatch.setattr("drove.tui.fetch_models_async", fetch)
    return calls


def offline_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fetch(base_url: str, api_key: str | None) -> list[ChatModel]:
        raise CatalogError("offline")

    monkeypatch.setattr("drove.tui.fetch_models_async", fetch)


def image_file(tmp_path: Path, name: str = "cat.png") -> Path:
    path = tmp_path / name
    path.write_bytes(PNG)
    return path


def labels(frame: dict[str, Any]) -> list[str]:
    return [item["Label"] for item in frame["Images"]]


def drafts(frame: dict[str, Any]) -> list[str]:
    return [e["Value"] for e in frame.get("Events", []) if e.get("Kind") == "draft"]


@asynccontextmanager
async def running_chat(sessions: Path, *, resume_session: Any = None) -> AsyncIterator[GoChat]:
    chat = GoChat("http://localhost:8080", "m", sessions, None, resume_session=resume_session)
    await chat.start()
    await idle(chat)
    chat.frame()
    try:
        yield chat
    finally:
        await shutdown_chat(chat)


async def _no_context(base_url: str, api_key: str | None, model: str) -> None:
    return None


@pytest.mark.parametrize(
    ("setup", "expected"),
    [
        ("missing", "No such file"),
        ("text", "not a PNG, JPEG, GIF or WebP image"),
        ("large", "the limit is 10.0 MB"),
        ("dir", "not a regular file"),
    ],
)
async def test_image_command_explains_rejected_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup: str, expected: str
) -> None:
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
    async with running_chat(tmp_path / "sessions") as chat:
        frame = await submit(chat, f"/image {target}")
        assert any(
            note.startswith("Image not attached:") and expected in note for note in notes(chat)
        )
        assert labels(frame) == []


async def test_attached_image_shows_a_chip_and_is_sent_as_a_data_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = image_file(tmp_path, "my cat.png")
    requests: list[dict[str, Any]] = []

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
    async with running_chat(sessions) as chat:
        frame = await submit(chat, f"/image {path}")  # unquoted path with a space
        assert labels(frame) == ["my cat.png"]
        assert notes(chat) == []  # vision model: no warning
        frame = await submit(chat, "What is this?")
        assert labels(frame) == []
        user = [m.source_text for m in messages(chat, "user")]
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


async def test_chip_removal_by_action_and_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog(monkeypatch, None)
    a, b, c = (image_file(tmp_path, name) for name in ("a.png", "b.png", "c.png"))
    sent: list[list[dict[str, Any]]] = []

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        sent.append([dict(message) for message in msgs])
        yield {"kind": "content", "chunk": "ok"}

    async with running_chat(tmp_path / "sessions") as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        frame = await submit(chat, f"/image '{a}' '{b}' '{c}'")
        assert labels(frame) == ["a.png", "b.png", "c.png"]

        await chat.handle({"Kind": "remove-image", "ID": frame["Images"][0]["ID"]})
        frame = chat.frame()
        assert labels(frame) == ["b.png", "c.png"]

        await chat.handle({"Kind": "remove-image", "ID": frame["Images"][-1]["ID"]})
        frame = chat.frame()
        assert labels(frame) == ["b.png"]
        assert {"Kind": "focus", "Value": ""} in frame["Events"]

        frame = await submit(chat, "/image clear")
        assert labels(frame) == []
        assert notes(chat)[-1] == "Removed 1 image."

        await submit(chat, "plain text")
    assert sent[0][-1] == {"role": "user", "content": "plain text"}


async def test_bare_image_command_lists_attachments_and_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog(monkeypatch, None)
    path = image_file(tmp_path)
    async with running_chat(tmp_path / "sessions") as chat:
        await submit(chat, "/image")
        assert "Use /image PATH" in notes(chat)[-1] and "Attached" not in notes(chat)[-1]
        await submit(chat, f"/image {path}")
        await submit(chat, "/image")
        assert notes(chat)[-1].startswith("Attached: cat.png\n")
        await submit(chat, "/help")
        assert "/image" in notes(chat)[-1]


async def test_pasted_image_path_attaches_instead_of_inserting_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog(monkeypatch, None)
    path = image_file(tmp_path, "drop me.png")
    async with running_chat(tmp_path / "sessions") as chat:
        await chat.handle({"Kind": "paste", "Value": f"'{path}'", "ID": "p1"})
        frame = chat.frame()
        assert labels(frame) == ["drop me.png"]
        assert {"Kind": "paste-result", "Value": "", "ID": "p1"} in frame["Events"]

        await chat.handle({"Kind": "paste", "Value": "just some words", "ID": "p2"})
        frame = chat.frame()
        assert {"Kind": "paste-result", "Value": "just some words", "ID": "p2"} in frame["Events"]
        assert labels(frame) == ["drop me.png"]


def recorder(chat: GoChat, monkeypatch: pytest.MonkeyPatch) -> list[list[dict[str, Any]]]:
    sent: list[list[dict[str, Any]]] = []

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        sent.append([dict(message) for message in msgs])
        yield {"kind": "content", "chunk": "ok"}

    monkeypatch.setattr(chat, "_stream_chat", stream)
    return sent


BLOCKED = (
    "m does not list the vision capability, so images are not sent to it. "
    "Switch to a vision model with /model, or remove the images with /image clear."
)


async def test_non_vision_model_blocks_the_send_and_keeps_draft_and_chips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog(monkeypatch, ("text", "tools"))
    path = image_file(tmp_path)
    async with running_chat(tmp_path / "sessions") as chat:
        sent = recorder(chat, monkeypatch)
        await submit(chat, f"/image {path}")
        assert notes(chat) == [BLOCKED]  # told up front, at attach time
        frame = await submit(chat, "describe")
        assert notes(chat) == [BLOCKED, BLOCKED]
        assert drafts(frame) == ["describe"]
        assert labels(frame) == ["cat.png"]
        assert not chat.is_generating and sent == []
        assert messages(chat, "user") == []
        await submit(chat, "/image clear")
        await submit(chat, "describe")
    assert sent[0][-1] == {"role": "user", "content": "describe"}


@pytest.mark.parametrize(("capabilities", "sends"), [(("text",), False), (("vision",), True)])
async def test_send_looks_up_capabilities_it_has_not_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capabilities: tuple[str, ...],
    sends: bool,
) -> None:
    calls = catalog(monkeypatch, capabilities)
    async with running_chat(tmp_path / "sessions") as chat:
        sent = recorder(chat, monkeypatch)
        chat._attachments.append((1, ImageAttachment("cat.png", "png", PNG)))
        frame = await submit(chat, "describe")
        assert len(calls) == 1
        assert (notes(chat) == [BLOCKED]) is not sends
        assert (drafts(frame) == []) is sends
    assert len(sent) == int(sends)
    if sends:
        assert sent[0][-1]["content"][1]["type"] == "image"


async def test_queued_images_pause_the_queue_when_the_model_lacks_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog(monkeypatch, ("text", "vision"))
    release = asyncio.Event()
    sent: list[list[dict[str, Any]]] = []

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        sent.append([dict(message) for message in msgs])
        if len(sent) == 1:
            await release.wait()
        yield {"kind": "content", "chunk": "ok"}

    async with running_chat(tmp_path / "sessions") as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        chat._start_turn("first")
        await until(lambda: len(sent) == 1)
        chat._attachments.append((1, ImageAttachment("cat.png", "png", PNG)))
        await chat.handle({"Kind": "submit", "Value": "second"})
        await until(lambda: bool(chat._queue))
        # The active model became text-only while the message waited.
        chat._capabilities = ("text",)
        release.set()
        await idle(chat)
        frame = chat.frame()
        assert len(chat._queue) == 1 and chat._queue[0].text == "second"
        assert chat._queue_paused
        assert frame["Activity"] == "Queue paused"
        assert "1 queued (paused)" in frame["Status"]
        assert notes(chat)[-1].startswith("Queue paused: m does not list the vision capability")
        for _ in range(3):
            await chat.handle({"Kind": "resume"})
            assert chat._queue_paused
        assert "resume" not in chat._tips.uses
    assert len(sent) == 1


@pytest.mark.parametrize("source", ["unknown-capabilities", "offline", "not-listed"])
async def test_unknown_capability_sends_without_a_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    if source == "offline":
        offline_catalog(monkeypatch)
    elif source == "not-listed":
        catalog(monkeypatch, ("text",), model="other")
    else:
        catalog(monkeypatch, None)
    path = image_file(tmp_path)
    async with running_chat(tmp_path / "sessions") as chat:
        sent = recorder(chat, monkeypatch)
        frame = await submit(chat, f"/image {path}")
        assert labels(frame) == ["cat.png"]
        await submit(chat, "describe")
        assert not any("vision" in note for note in notes(chat))
    assert sent[0][-1]["content"][1]["type"] == "image"


async def test_images_queued_during_a_reply_go_with_their_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog(monkeypatch, None)
    release = asyncio.Event()
    sent: list[list[dict[str, Any]]] = []

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        sent.append([dict(message) for message in msgs])
        if len(sent) == 1:
            await release.wait()
        yield {"kind": "content", "chunk": "ok"}

    async with running_chat(tmp_path / "sessions") as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        chat._start_turn("first")
        await until(lambda: len(sent) == 1)
        chat._attachments.append((1, ImageAttachment("cat.png", "png", PNG)))
        await chat.handle({"Kind": "submit", "Value": "second"})
        assert len(chat._queue) == 1 and chat._queue[0].images
        [queued] = [e for e in chat.frame()["Entries"] if e["Role"] == "queue"]
        assert queued["Body"] == "second\n[image: cat.png]"
        release.set()
        await idle(chat)
    assert sent[0][-1] == {"role": "user", "content": "first"}
    assert sent[1][-1]["content"][0] == {"type": "text", "text": "second"}
    assert sent[1][-1]["content"][1]["type"] == "image"


async def test_resumed_image_session_replays_a_placeholder_and_resends_the_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        "drove.tui.httpx.AsyncClient", lambda **kwargs: real_client(transport=transport, **kwargs)
    )
    monkeypatch.setattr("drove.tui.fetch_context_length", _no_context)
    async with running_chat(sessions, resume_session=resumed) as chat:
        user = [m.source_text for m in messages(chat, "user")]
        assert user == ["What is this?\n[image: cat.png]"]
        await submit(chat, "and the colour?")
    assert requests[0]["messages"][0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": URL},
    }
    assert requests[0]["messages"][-1] == {"role": "user", "content": "and the colour?"}


async def test_unresolvable_image_path_is_a_note_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog(monkeypatch, None)
    async with running_chat(tmp_path / "sessions") as chat:
        await submit(chat, "/image ~nosuchuser-drove/a.png")
        assert notes(chat)[-1].startswith("Image not attached:")
        await chat.handle({"Kind": "paste", "Value": "about ~5 minutes", "ID": "p1"})
        frame = chat.frame()
        assert {"Kind": "paste-result", "Value": "about ~5 minutes", "ID": "p1"} in frame["Events"]
        assert chat.is_running


async def test_taking_back_a_queued_message_restores_its_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog(monkeypatch, None)
    release = asyncio.Event()

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        await release.wait()
        yield {"kind": "content", "chunk": "ok"}

    async with running_chat(tmp_path / "sessions") as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        chat._start_turn("first")
        await until(lambda: chat.is_generating)
        chat._attachments.append((1, ImageAttachment("cat.png", "png", PNG)))
        await chat.handle({"Kind": "submit", "Value": "second"})
        frame = chat.frame()
        assert len(chat._queue) == 1 and labels(frame) == []
        await chat.handle({"Kind": "takeback"})
        frame = chat.frame()
        assert not chat._queue
        assert drafts(frame) == ["second"]
        assert labels(frame) == ["cat.png"]
        release.set()
        await idle(chat)


async def test_undo_puts_the_message_text_and_its_images_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog(monkeypatch, None)

    async def stream(msgs: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        yield {"kind": "content", "chunk": "A cat."}

    async with running_chat(tmp_path / "sessions") as chat:
        monkeypatch.setattr(chat, "_stream_chat", stream)
        chat._attachments.append((1, ImageAttachment("cat.png", "png", PNG)))
        frame = await submit(chat, "What is this?")
        assert labels(frame) == []
        frame = await submit(chat, "/undo")
        assert chat._history == []
        assert drafts(frame) == ["What is this?"]
        assert labels(frame) == ["cat.png"]
        assert chat._attachments[0][1].data == PNG
