"""Sent-message history storage: cap, dedup, merge, and tolerant reads."""

import json
import stat

import pytest

from drove.input_history import MAX_ENTRIES, add_entry, append_history, load_history


def test_missing_file_reads_as_empty(tmp_path):
    assert load_history(tmp_path / "nope.json") == []


@pytest.mark.parametrize(
    "content",
    [
        b"{not json",
        b"\xff\xfe\x00garbage",
        b'"a string"',
        b'{"entries": "x"}',
        b"42",
    ],
)
def test_corrupt_file_reads_as_empty(tmp_path, content):
    path = tmp_path / "history.json"
    path.write_bytes(content)
    assert load_history(path) == []


def test_malformed_entries_are_skipped_and_repeats_collapsed(tmp_path):
    path = tmp_path / "history.json"
    path.write_text(json.dumps({"entries": ["a", 3, None, "a", "", "  ", "b", "a"]}))
    assert load_history(path) == ["a", "b", "a"]


def test_add_entry_dedups_consecutive_repeats_only():
    entries = add_entry(add_entry([], "a"), "a")
    assert entries == ["a"]
    assert add_entry(add_entry(entries, "b"), "a") == ["a", "b", "a"]
    assert add_entry(["a"], "   ") == ["a"]


def test_add_entry_keeps_the_newest_entries():
    entries: list[str] = []
    for i in range(MAX_ENTRIES + 7):
        entries = add_entry(entries, f"m{i}")
    assert len(entries) == MAX_ENTRIES
    assert entries[0] == "m7" and entries[-1] == f"m{MAX_ENTRIES + 6}"


def test_append_creates_a_private_file_and_merges(tmp_path):
    path = tmp_path / "nested" / "history.json"
    append_history(path, "first")
    append_history(path, "first")
    # Another chat appended meanwhile: its entry is kept.
    data = json.loads(path.read_text())
    data["entries"].append("from another chat")
    path.write_text(json.dumps(data))
    append_history(path, "second\nline")
    assert load_history(path) == ["first", "from another chat", "second\nline"]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")]


def test_append_replaces_a_corrupt_file(tmp_path):
    path = tmp_path / "history.json"
    path.write_text("{broken")
    append_history(path, "hello")
    assert load_history(path) == ["hello"]


def test_append_is_capped(tmp_path):
    path = tmp_path / "history.json"
    path.write_text(json.dumps({"entries": [f"m{i}" for i in range(MAX_ENTRIES)]}))
    append_history(path, "new")
    entries = load_history(path)
    assert len(entries) == MAX_ENTRIES
    assert entries[0] == "m1" and entries[-1] == "new"
