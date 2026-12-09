"""Chat session persistence."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from drove.atomic_write import write_bytes_atomic, write_text_atomic
from drove.chat_images import (
    ASSET_NAME_RE,
    MAX_IMAGE_BYTES,
    content_text,
    referenced_assets,
    sniff_image,
)
from drove.model_store import is_within, validate_model_name
from drove.tool_policy import cap_tool_messages

logger = logging.getLogger(__name__)

_SLUG_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
# Generated ids are timestamps with optional suffixes; anything else could
# name a path outside the model's session directory.
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

# Every role drove has ever saved; chat replay renders user/assistant and
# turns the role into a CSS class, so any other string would crash it.
_MESSAGE_ROLES = frozenset({"system", "user", "assistant", "tool"})

Warn = Callable[[str], None]


def session_endpoint(base_url: str) -> str:
    """Use the client's URL rules, preserving deployment paths and omitting credentials."""
    try:
        url = httpx.URL(base_url)
    except httpx.InvalidURL as exc:
        raise ValueError("Chat endpoint must be a valid HTTP or HTTPS URL.") from exc
    if url.scheme not in {"http", "https"} or not url.host:
        raise ValueError("Chat endpoint must be an HTTP or HTTPS URL with a host.")
    # Routes are appended to the base URL. Even an empty ? or # would place
    # those routes in a query/fragment rather than in the request path.
    if "?" in base_url or "#" in base_url:
        raise ValueError("Chat endpoint must not contain a query string or fragment.")
    # Keep the raw path: decoding it would conflate /a%2Fb with /a/b.
    return str(url.copy_with(username=None, password=None, raw_path=url.raw_path.rstrip(b"/")))


class Session:
    def __init__(
        self,
        model: str,
        session_id: str,
        messages: list[dict[str, Any]],
        system_prompt: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        endpoint: str | None = None,
    ) -> None:
        self.model = model
        self.id = session_id
        self.messages = messages
        self.system_prompt = system_prompt
        self.endpoint = session_endpoint(endpoint) if endpoint is not None else None
        #: Image bytes by asset name: attached this run, or already read from disk.
        self.assets: dict[str, bytes] = {}
        now = datetime.now().isoformat(timespec="seconds")
        self.created_at = created_at or now
        self.updated_at = updated_at or now

    @property
    def title(self) -> str:
        """First user message, truncated, as a human-readable title.

        Image-only messages fall back to their ``[image: name]`` placeholders.
        """
        for m in self.messages:
            if m["role"] == "user":
                content = m["content"]
                raw = content_text(content, images=False) or content_text(content)
                text = raw.replace("\n", " ").strip()
                return text[:60] + ("…" if len(text) > 60 else "")
        return "(empty)"

    @property
    def message_count(self) -> int:
        return sum(1 for m in self.messages if m["role"] == "user")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "system_prompt": self.system_prompt,
            "endpoint": self.endpoint,
            # Tool results are capped here too, so a saved session never holds a larger one.
            "messages": cap_tool_messages(self.messages),
        }


def new_session(
    model: str, system_prompt: str | None = None, *, endpoint: str | None = None
) -> Session:
    # Microseconds keep ids in chronological order; the random suffix keeps two
    # chats started at the same instant (e.g. in two windows) in separate files.
    session_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{uuid4().hex[:8]}"
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    return Session(
        model=model,
        session_id=session_id,
        messages=messages,
        system_prompt=system_prompt,
        endpoint=endpoint,
    )


def _session_dir(sessions_dir: Path, model: str) -> Path:
    """Return the directory holding *model*'s sessions, always inside *sessions_dir*.

    Valid model names keep their readable ``org/name`` layout.  Any other label
    (remote endpoints may name models anything) maps to one flat ``_``-prefixed
    directory with a digest suffix, which no valid name can collide with.
    """
    try:
        directory = sessions_dir / validate_model_name(model)
    except ValueError:
        directory = None
    if directory is None or not is_within(sessions_dir, directory):
        safe = _SLUG_UNSAFE_RE.sub("_", model).strip("._")[:64] or "model"
        digest = hashlib.sha256(model.encode()).hexdigest()[:12]
        directory = sessions_dir / f"_{safe}-{digest}"
        if not is_within(sessions_dir, directory):
            raise ValueError(f"Session directory for '{model}' is outside {sessions_dir}.")
    return directory


def _validate_session_id(session_id: str) -> str:
    if not _SESSION_ID_RE.fullmatch(session_id) or ".." in session_id:
        raise ValueError(f"Invalid session id {session_id!r}.")
    return session_id


def _session_path(sessions_dir: Path, model: str, session_id: str) -> Path:
    directory = _session_dir(sessions_dir, model)
    path = directory / f"{_validate_session_id(session_id)}.json"
    if not is_within(directory, path):
        raise ValueError(f"Session file {path} is outside {directory}.")
    return path


def _assets_dir(sessions_dir: Path, model: str, session_id: str) -> Path:
    """``<session-id>.assets`` beside the session file: its image attachments."""
    path = _session_path(sessions_dir, model, session_id)
    return path.with_name(f"{session_id}.assets")


def _asset_path(sessions_dir: Path, session: Session, asset: str) -> Path:
    if not ASSET_NAME_RE.fullmatch(asset):
        raise ValueError(f"Invalid image asset name {asset!r}.")
    directory = _assets_dir(sessions_dir, session.model, session.id)
    path = directory / asset
    if directory.is_symlink() or path.is_symlink() or not is_within(sessions_dir, path):
        raise ValueError(f"Image asset {path} is outside {sessions_dir}.")
    return path


def read_asset(sessions_dir: Path, session: Session, asset: str) -> bytes:
    """Return one saved image's bytes, verified against its content-addressed name."""
    if (cached := session.assets.get(asset)) is not None:
        return cached
    path = _asset_path(sessions_dir, session, asset)
    with path.open("rb") as file:
        data = file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image asset {asset} is larger than the image limit.")
    if hashlib.sha256(data).hexdigest() != asset.split(".", 1)[0] or (
        sniff_image(data) != asset.rsplit(".", 1)[1]
    ):
        raise ValueError(f"Image asset {asset} does not match its name.")
    session.assets[asset] = data
    return data


def _save_assets(sessions_dir: Path, session: Session) -> None:
    """Write every referenced image this run holds that is not on disk yet."""
    for asset in referenced_assets(session.messages):
        path = _asset_path(sessions_dir, session, asset)
        if path.exists() or (data := session.assets.get(asset)) is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(path, data)


def _remove_assets(sessions_dir: Path, model: str, session_id: str) -> None:
    directory = _assets_dir(sessions_dir, model, session_id)
    if directory.is_symlink() or not is_within(sessions_dir, directory):
        return
    shutil.rmtree(directory, ignore_errors=True)


def save_session(sessions_dir: Path, session: Session) -> None:
    """Write *session* atomically: readers see the old file or the new one, never a mix.

    Image attachments are written first, beside the session, so a saved session
    never references an image that was held in memory but not yet stored.
    """
    path = _session_path(sessions_dir, session.model, session.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    _save_assets(sessions_dir, session)
    session.updated_at = datetime.now().isoformat(timespec="seconds")
    text = json.dumps(session.to_dict(), indent=2, ensure_ascii=False)
    write_text_atomic(path, text)


def _optional_str(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"'{key}' must be a string")
    return value


def _check_message(message: Any) -> None:
    """Reject a message the chat TUI could not replay (see ``ChatApp._replay_history``)."""
    role = message.get("role") if isinstance(message, dict) else None
    if not isinstance(role, str) or role not in _MESSAGE_ROLES:
        raise ValueError(f"each message needs a 'role' from {sorted(_MESSAGE_ROLES)}")
    content = message.get("content")
    if role == "user" and isinstance(content, list):
        _check_parts(content)
    elif role == "user" and not isinstance(content, str):
        raise ValueError("user messages need text or content-part 'content'")
    else:
        _optional_str(message, "content")
    if role == "tool" and not isinstance(message.get("tool_call_id"), str):
        raise ValueError("tool messages need a string 'tool_call_id'")
    _optional_str(message, "thinking")
    _optional_str(message, "model")
    tool_calls = message.get("tool_calls", [])
    if not isinstance(tool_calls, list):
        raise ValueError("'tool_calls' must be a list")
    for call in tool_calls:
        function = call.get("function", {}) if isinstance(call, dict) else None
        if not isinstance(function, dict):
            raise ValueError("each tool call must be an object with an object 'function'")
        _optional_str(call, "id")
        # Replay defaults a missing name/arguments to "" but renders a present one
        # as text, so an explicit null is as unusable as a number here.
        for key in ("name", "arguments"):
            if key in function and not isinstance(function[key], str):
                raise ValueError(f"tool call '{key}' must be a string")


def _check_parts(parts: list[Any]) -> None:
    """Accept only text parts and content-addressed image references (never inline data)."""
    if not parts:
        raise ValueError("user content parts must not be empty")
    for part in parts:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text" and isinstance(part.get("text"), str):
            continue
        if (
            kind == "image"
            and isinstance(part.get("asset"), str)
            and ASSET_NAME_RE.fullmatch(part["asset"])
            and isinstance(part.get("name"), str)
        ):
            continue
        raise ValueError("user content parts must be text or saved image references")


def load_session(path: Path) -> Session:
    """Load one session file; raise ``ValueError`` or ``OSError`` if it is unusable."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    model, session_id, messages = data.get("model"), data.get("id"), data.get("messages")
    if not isinstance(model, str) or not isinstance(session_id, str):
        raise ValueError("'model' and 'id' must be strings")
    _validate_session_id(session_id)
    if not isinstance(messages, list):
        raise ValueError("'messages' must be a list")
    for message in messages:
        _check_message(message)
    return Session(
        model=model,
        session_id=session_id,
        messages=messages,
        system_prompt=_optional_str(data, "system_prompt"),
        created_at=_optional_str(data, "created_at"),
        updated_at=_optional_str(data, "updated_at"),
        endpoint=_optional_str(data, "endpoint"),
    )


def _iter_sessions(
    sessions_dir: Path,
    model: str,
    warn: Warn | None,
    endpoint: str | None = None,
    include_legacy: bool = False,
) -> Iterator[Session]:
    """Yield a model's readable sessions newest first, skipping unusable files."""
    d = _session_dir(sessions_dir, model)
    if not d.exists():
        return
    endpoint = session_endpoint(endpoint) if endpoint is not None else None
    for path in sorted(d.glob("*.json"), reverse=True):
        try:
            session = load_session(path)
            if session.model != model:
                raise ValueError("session model does not match its directory")
            if endpoint is None or session.endpoint == endpoint:
                yield session
            elif include_legacy and session.endpoint is None:
                yield session
        except (OSError, ValueError) as e:
            (warn or logger.warning)(f"Skipping unreadable session file {path}: {e}")


def list_sessions(
    sessions_dir: Path,
    model: str,
    *,
    endpoint: str | None = None,
    include_legacy: bool = False,
    warn: Warn | None = None,
) -> list[Session]:
    """Return a model's sessions, optionally scoped to an endpoint, newest first.

    Unassigned legacy sessions are opt-in when filtering by endpoint. Omitting
    endpoint retains unfiltered access for storage inspection and migration.
    """
    return list(_iter_sessions(sessions_dir, model, warn, endpoint, include_legacy))


def latest_session(
    sessions_dir: Path, model: str, *, endpoint: str | None = None, warn: Warn | None = None
) -> Session | None:
    """Return the newest readable session for *model*, or None; *warn* as in list_sessions."""
    return next(_iter_sessions(sessions_dir, model, warn, endpoint), None)


def list_all_sessions(
    sessions_dir: Path,
    *,
    endpoint: str | None = None,
    include_legacy: bool = False,
    warn: Warn | None = None,
) -> list[Session]:
    """Return readable sessions across all models inside *sessions_dir*, newest first.

    Verifies that every file stays within *sessions_dir* (skipping symlinks) and
    resides at the exact canonical path for its declared ``model`` and ``id``.
    """
    if not sessions_dir.exists():
        return []
    normalized_endpoint = session_endpoint(endpoint) if endpoint is not None else None
    found: list[Session] = []
    for path in sessions_dir.rglob("*.json"):
        if path.is_symlink() or not is_within(sessions_dir, path):
            continue
        try:
            # Skip any symlinked ancestor directory inside sessions_dir as well.
            rel = path.relative_to(sessions_dir)
            cur = sessions_dir
            if any((cur := cur / part).is_symlink() for part in rel.parts[:-1]):
                continue
            session = load_session(path)
            expected = _session_path(sessions_dir, session.model, session.id)
            if path.resolve() != expected.resolve():
                raise ValueError("session model or id does not match its file path")
            if normalized_endpoint is None or session.endpoint == normalized_endpoint:
                found.append(session)
            elif include_legacy and session.endpoint is None:
                found.append(session)
        except (OSError, ValueError) as exc:
            (warn or logger.warning)(f"Skipping unreadable session file {path}: {exc}")
    found.sort(key=lambda s: (s.updated_at, s.id), reverse=True)
    return found


def relocate_session(
    sessions_dir: Path,
    session: Session,
    new_model: str,
    *,
    save_fn: Callable[[Path, Session], None] | None = None,
) -> None:
    """Move *session* to *new_model* atomically when switching models mid-conversation.

    If *session* already exists on disk or carries non-system messages, writes the
    session under *new_model* first and removes any old file under the prior model
    only after the write succeeds. Rolls back ``session.model`` on failure.
    """
    old_model = session.model
    if old_model == new_model:
        return
    old_path = _session_path(sessions_dir, old_model, session.id)
    had_old_file = old_path.exists()
    has_turns = any(m.get("role") != "system" for m in session.messages)
    writer = save_fn or save_session
    if had_old_file:
        # Hold the images in memory so the save under the new model writes them there.
        for asset in referenced_assets(session.messages):
            try:
                read_asset(sessions_dir, session, asset)
            except OSError, ValueError:
                pass
    stamped: list[dict[str, Any]] = []
    for msg in session.messages:
        if msg.get("role") == "assistant" and "model" not in msg:
            msg["model"] = old_model
            stamped.append(msg)
    session.model = new_model
    if not had_old_file and not has_turns:
        return
    had_new_assets = _assets_dir(sessions_dir, new_model, session.id).exists()
    try:
        writer(sessions_dir, session)
    except BaseException:
        if not had_new_assets:
            _remove_assets(sessions_dir, new_model, session.id)
        session.model = old_model
        for msg in stamped:
            msg.pop("model", None)
        raise
    new_path = _session_path(sessions_dir, new_model, session.id)
    if had_old_file and old_path != new_path:
        try:
            old_path.unlink(missing_ok=True)
        except OSError:
            pass
        else:
            _remove_assets(sessions_dir, old_model, session.id)


def delete_session(sessions_dir: Path, session: Session) -> bool:
    """Remove *session*'s file and images inside *sessions_dir*; return True if deleted."""
    path = _session_path(sessions_dir, session.model, session.id)
    if path.is_symlink() or not is_within(sessions_dir, path) or not path.is_file():
        return False
    path.unlink()
    _remove_assets(sessions_dir, session.model, session.id)
    return True
