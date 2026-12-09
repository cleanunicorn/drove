"""Image attachments for drove chat: validation, message content parts, payload data URLs.

A user message with images keeps reference parts in history and saved sessions
(``{"type": "image", "asset": "<sha256>.<ext>", "name": ...}``); the bytes live
in files beside the session. Only the outgoing request carries base64, as an
OpenAI ``image_url`` part with a ``data:`` URL rebuilt for every request.
"""

from __future__ import annotations

import base64
import hashlib
import re
import shlex
import stat
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

MAX_IMAGE_BYTES = 10 * 1024 * 1024

#: Saved extension → MIME type, for every format the magic-byte sniff accepts.
IMAGE_TYPES = {"png": "image/png", "jpg": "image/jpeg", "gif": "image/gif", "webp": "image/webp"}
#: Content-addressed asset file names; anything else could name a path outside the assets dir.
ASSET_NAME_RE = re.compile(r"[0-9a-f]{64}\.(?:png|jpg|gif|webp)")
#: Pasted text is only taken as dropped files when every path has one of these suffixes.
_DROP_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
#: Longer pastes are ordinary text; skipping them keeps a pasted log from stalling the composer.
_DROP_MAX_CHARS = 8192


class ImageError(ValueError):
    """A file that cannot be attached; the message is shown to the user."""


def sniff_image(data: bytes) -> str | None:
    """Return the saved extension for PNG, JPEG, GIF or WebP *data*, else None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


@dataclass(frozen=True)
class ImageAttachment:
    name: str
    ext: str
    data: bytes

    @property
    def asset(self) -> str:
        return f"{hashlib.sha256(self.data).hexdigest()}.{self.ext}"

    def part(self) -> dict[str, str]:
        return {"type": "image", "asset": self.asset, "name": self.name}


def _megabytes(size: int) -> str:
    return f"{size / (1024 * 1024):.1f} MB"


def load_image(path: Path) -> ImageAttachment:
    """Read and validate one image file; raise ``ImageError`` with a user-facing reason."""
    try:
        info = path.stat()
    except FileNotFoundError:
        raise ImageError(f"No such file: {path}") from None
    except OSError as exc:
        raise ImageError(f"Cannot read {path}: {exc.strerror or exc}") from None
    if not stat.S_ISREG(info.st_mode):
        raise ImageError(f"{path} is not a regular file.")
    limit = f"the limit is {_megabytes(MAX_IMAGE_BYTES)}"
    if info.st_size > MAX_IMAGE_BYTES:
        raise ImageError(f"{path.name} is {_megabytes(info.st_size)}; {limit}.")
    try:
        with path.open("rb") as file:
            # One byte past the limit catches a file that grew after stat().
            data = file.read(MAX_IMAGE_BYTES + 1)
    except OSError as exc:
        raise ImageError(f"Cannot read {path}: {exc.strerror or exc}") from None
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageError(f"{path.name} is larger than {_megabytes(MAX_IMAGE_BYTES)}; {limit}.")
    ext = sniff_image(data)
    if ext is None:
        raise ImageError(f"{path.name} is not a PNG, JPEG, GIF or WebP image.")
    return ImageAttachment(path.name, ext, data)


def resolve_path(raw: str, cwd: Path) -> Path:
    """Turn a typed, quoted, or ``file://`` path into an absolute path under *cwd*.

    Raise ``ImageError`` for a path that cannot be resolved, such as ``~nosuchuser``.
    """
    try:
        if raw.startswith("file://"):
            raw = unquote(urlparse(raw).path)
        path = Path(raw).expanduser()
    except (RuntimeError, ValueError) as exc:
        raise ImageError(f"Cannot resolve the path {raw}: {exc}") from None
    return path if path.is_absolute() else cwd / path


def split_paths(text: str) -> list[str] | None:
    """Split shell-quoted paths as terminals paste dropped files; None if unbalanced."""
    try:
        return shlex.split(text)
    except ValueError:
        return None


def dropped_image_paths(text: str, cwd: Path) -> list[Path] | None:
    """Return the image files a paste names, or None when it is ordinary text.

    Terminals paste dropped files as (quoted or escaped) paths. The paste only
    counts as files when every token is an existing regular file with an image
    suffix, so prose that mentions a path is never swallowed.
    """
    if len(text) > _DROP_MAX_CHARS:
        return None
    tokens = split_paths(text.strip())
    if not tokens or any(Path(token).suffix.lower() not in _DROP_SUFFIXES for token in tokens):
        return None
    paths: list[Path] = []
    for token in tokens:
        try:
            path = resolve_path(token, cwd)
            if not path.is_file():
                return None
        except ImageError, OSError:
            return None
        paths.append(path)
    return paths


def user_content(text: str, images: Sequence[ImageAttachment]) -> str | list[dict[str, str]]:
    """Plain text stays a string; with images, text and image reference parts."""
    if not images:
        return text
    parts: list[dict[str, str]] = [{"type": "text", "text": text}] if text else []
    parts.extend(image.part() for image in images)
    return parts


def placeholder(name: str) -> str:
    return f"[image: {name}]"


def content_text(content: Any, *, images: bool = True) -> str:
    """Display text for message *content*; image parts become ``[image: name]`` lines."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    lines: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            lines.append(part["text"])
        elif images and part.get("type") == "image":
            lines.append(placeholder(str(part.get("name") or part.get("asset") or "image")))
    return "\n".join(line for line in lines if line)


def referenced_assets(messages: Iterable[dict[str, Any]]) -> list[str]:
    """Asset names referenced by user image parts, in order, without duplicates."""
    seen: dict[str, None] = {}
    for message in messages:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                asset = part.get("asset")
                if isinstance(asset, str) and ASSET_NAME_RE.fullmatch(asset):
                    seen.setdefault(asset)
    return list(seen)


def content_images(
    content: Any, read_asset: Callable[[str], bytes]
) -> tuple[list[ImageAttachment], list[str]]:
    """The images in message *content* as attachments, and the names of unreadable ones."""
    images: list[ImageAttachment] = []
    missing: list[str] = []
    if not isinstance(content, list):
        return images, missing
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "image":
            continue
        asset = part.get("asset")
        name = str(part.get("name") or asset or "image")
        if not isinstance(asset, str) or not ASSET_NAME_RE.fullmatch(asset):
            missing.append(name)
            continue
        try:
            data = read_asset(asset)
        except OSError, ValueError, KeyError:
            missing.append(name)
            continue
        images.append(ImageAttachment(name, asset.rsplit(".", 1)[1], data))
    return images, missing


def data_url(asset: str, data: bytes) -> str:
    mime = IMAGE_TYPES[asset.rsplit(".", 1)[1]]
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def payload_messages(
    messages: Iterable[dict[str, Any]], read_asset: Callable[[str], bytes]
) -> list[dict[str, Any]]:
    """Copy *messages* with image references replaced by OpenAI ``image_url`` parts.

    An image whose file is gone or unreadable is sent as an ``[image unavailable]``
    text part, so one missing file never makes a whole conversation unusable.
    """
    resolved: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, list):
            resolved.append(message)
            continue
        parts: list[dict[str, Any]] = []
        for part in content:
            if part.get("type") != "image":
                parts.append(part)
                continue
            asset = part.get("asset", "")
            try:
                url = data_url(asset, read_asset(asset))
            except OSError, ValueError, KeyError, IndexError:
                name = part.get("name") or asset
                parts.append({"type": "text", "text": f"[image unavailable: {name}]"})
            else:
                parts.append({"type": "image_url", "image_url": {"url": url}})
        resolved.append({**message, "content": parts})
    return resolved
