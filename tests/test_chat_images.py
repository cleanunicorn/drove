"""Image attachment validation, content parts, and payload data URLs for drove chat."""

from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path

import pytest

from drove.chat_images import (
    MAX_IMAGE_BYTES,
    ImageAttachment,
    ImageError,
    content_images,
    content_text,
    dropped_image_paths,
    load_image,
    payload_messages,
    referenced_assets,
    sniff_image,
    user_content,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16
GIF = b"GIF89a" + b"\x00" * 16
WEBP = b"RIFF\x10\x00\x00\x00WEBPVP8 " + b"\x00" * 8


@pytest.mark.parametrize(
    ("data", "ext"),
    [(PNG, "png"), (JPEG, "jpg"), (GIF, "gif"), (b"GIF87a", "gif"), (WEBP, "webp")],
)
def test_sniff_recognizes_supported_formats_by_magic_bytes(data: bytes, ext: str) -> None:
    assert sniff_image(data) == ext


@pytest.mark.parametrize("data", [b"", b"hello", b"RIFF\x00\x00\x00\x00WAVE", b"<svg/>"])
def test_sniff_rejects_other_data(data: bytes) -> None:
    assert sniff_image(data) is None


def test_load_image_uses_content_not_the_file_name(tmp_path: Path) -> None:
    path = tmp_path / "photo.gif"  # misleading suffix: the bytes are a PNG
    path.write_bytes(PNG)
    image = load_image(path)
    assert (image.name, image.ext, image.data) == ("photo.gif", "png", PNG)
    assert image.asset == f"{hashlib.sha256(PNG).hexdigest()}.png"
    assert image.part() == {"type": "image", "asset": image.asset, "name": "photo.gif"}


def test_load_image_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ImageError, match="No such file"):
        load_image(tmp_path / "missing.png")


def test_load_image_rejects_a_directory(tmp_path: Path) -> None:
    with pytest.raises(ImageError, match="not a regular file"):
        load_image(tmp_path)


def test_load_image_rejects_files_that_are_not_images(tmp_path: Path) -> None:
    path = tmp_path / "notes.png"
    path.write_text("just text")
    with pytest.raises(ImageError, match="not a PNG, JPEG, GIF or WebP image"):
        load_image(path)


def test_load_image_rejects_oversized_files_without_reading_them(tmp_path: Path) -> None:
    path = tmp_path / "huge.png"
    with path.open("wb") as file:
        file.write(PNG)
        file.truncate(MAX_IMAGE_BYTES + 1)
    with pytest.raises(ImageError, match=r"huge\.png is 10\.0 MB; the limit is 10\.0 MB"):
        load_image(path)


def test_load_image_accepts_exactly_the_limit(tmp_path: Path) -> None:
    path = tmp_path / "edge.png"
    with path.open("wb") as file:
        file.write(PNG)
        file.truncate(MAX_IMAGE_BYTES)
    assert len(load_image(path).data) == MAX_IMAGE_BYTES


def test_dropped_paths_accept_quoted_escaped_and_file_urls(tmp_path: Path) -> None:
    spaced = tmp_path / "my photo.png"
    plain = tmp_path / "b.JPG"
    spaced.write_bytes(PNG)
    plain.write_bytes(JPEG)
    assert dropped_image_paths(f"'{spaced}'", tmp_path) == [spaced]
    assert dropped_image_paths(str(spaced).replace(" ", "\\ "), tmp_path) == [spaced]
    url = "file://" + str(spaced).replace(" ", "%20")
    assert dropped_image_paths(url, tmp_path) == [spaced]
    assert dropped_image_paths(f"'{spaced}' b.JPG\n", tmp_path) == [spaced, plain]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "describe a.png please",
        "missing.png",
        "notes.txt",
        "'unbalanced",
        "a.png missing.png",
        "about ~5 minutes",
        "~nosuchuser-drove/a.png",
        "file://[/a.png",
        "a.png " * 2000,
    ],
)
def test_dropped_paths_leave_ordinary_text_alone(tmp_path: Path, text: str) -> None:
    (tmp_path / "a.png").write_bytes(PNG)
    (tmp_path / "notes.txt").write_text("x")
    assert dropped_image_paths(text, tmp_path) is None


def test_dropped_paths_ignore_directories_named_like_images(tmp_path: Path) -> None:
    (tmp_path / "folder.png").mkdir()
    assert dropped_image_paths("folder.png", tmp_path) is None


def test_text_only_content_stays_a_string() -> None:
    assert user_content("hi", ()) == "hi"


def test_content_parts_and_display_text() -> None:
    image = ImageAttachment("cat.png", "png", PNG)
    content = user_content("What is this?", [image])
    assert content == [{"type": "text", "text": "What is this?"}, image.part()]
    assert content_text(content) == "What is this?\n[image: cat.png]"
    assert content_text(content, images=False) == "What is this?"
    assert user_content("", [image]) == [image.part()]
    assert content_text([image.part()]) == "[image: cat.png]"


def test_payload_rebuilds_data_urls_and_leaves_history_untouched() -> None:
    image = ImageAttachment("cat.png", "png", PNG)
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": user_content("What is this?", [image])},
    ]
    original = [dict(message) for message in history]
    sent = payload_messages(history, {image.asset: PNG}.__getitem__)
    assert sent[0] is history[0]
    assert sent[1]["content"] == [
        {"type": "text", "text": "What is this?"},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()},
        },
    ]
    assert history == original
    assert referenced_assets(history) == [image.asset]


def test_payload_replaces_an_unreadable_image_with_a_note() -> None:
    image = ImageAttachment("gone.webp", "webp", WEBP)

    def missing(asset: str) -> bytes:
        raise FileNotFoundError(os.strerror(2))

    sent = payload_messages([{"role": "user", "content": [image.part()]}], missing)
    assert sent[0]["content"] == [{"type": "text", "text": "[image unavailable: gone.webp]"}]


def test_content_images_rebuilds_attachments_and_names_unreadable_ones() -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"\x04" * 8
    image = ImageAttachment("cat.png", "png", png)
    gone = {"type": "image", "asset": "b" * 64 + ".png", "name": "gone.png"}
    content = [{"type": "text", "text": "hi"}, image.part(), gone, {"type": "image"}]
    store = {image.asset: png}
    images, missing = content_images(content, lambda asset: store[asset])
    assert images == [image]
    assert missing == ["gone.png", "image"]
    assert content_images("plain text", store.__getitem__) == ([], [])
