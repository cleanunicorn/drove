"""drove chat input history: the messages you sent, kept across launches.

One JSON file (``chat_history_file`` in the config) holds the newest
:data:`MAX_ENTRIES` sent messages, oldest first, shared by every model and
endpoint. Consecutive repeats are stored once. Reads tolerate a missing,
unreadable, or malformed file (it reads as empty); writes are atomic and
private, and merge with the file's current entries so two chats running at
once do not drop each other's messages.
"""

from __future__ import annotations

import json
from pathlib import Path

from drove.atomic_write import write_text_atomic

MAX_ENTRIES = 500
_VERSION = 1


def load_history(path: Path) -> list[str]:
    """Return the stored entries, oldest first; anything unreadable reads as empty."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError, UnicodeDecodeError, ValueError:
        return []
    entries = data.get("entries") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return []
    return _normalize([entry for entry in entries if isinstance(entry, str) and entry.strip()])


def add_entry(entries: list[str], text: str) -> list[str]:
    """Return *entries* with *text* appended, unless it repeats the newest; capped."""
    if not text.strip() or (entries and entries[-1] == text):
        return entries[-MAX_ENTRIES:]
    return [*entries, text][-MAX_ENTRIES:]


def append_history(path: Path, text: str) -> None:
    """Append *text* to the file at *path*, merging with what is stored there now.

    Raises ``OSError`` when the file cannot be written.
    """
    entries = add_entry(load_history(path), text)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": _VERSION, "entries": entries}
    write_text_atomic(path, json.dumps(payload, ensure_ascii=False) + "\n")


def _normalize(entries: list[str]) -> list[str]:
    result: list[str] = []
    for entry in entries:
        result = add_entry(result, entry)
    return result
