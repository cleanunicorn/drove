"""Tests for chat session persistence."""

from __future__ import annotations

import json
import logging
import os
import stat
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from drove.chat_images import ImageAttachment, user_content
from drove.sessions import (
    MAX_SESSION_NAME,
    Session,
    SessionLookupError,
    delete_session,
    find_session,
    fork_session,
    latest_session,
    latest_session_in_directory,
    list_all_sessions,
    list_sessions,
    load_session,
    new_session,
    read_asset,
    relocate_session,
    save_session,
    session_endpoint,
    session_exists,
)


class _Clock:
    """Stand-in for ``datetime`` in drove.sessions returning scripted instants."""

    times: list[datetime] = []

    @classmethod
    def now(cls) -> datetime:
        return cls.times.pop(0) if len(cls.times) > 1 else cls.times[0]


def frozen(*times: datetime):
    _Clock.times = list(times)
    return patch("drove.sessions.datetime", _Clock)


def test_valid_model_keeps_its_session_layout(tmp_path: Path) -> None:
    session = new_session("org/repo:Q4_K_M")
    save_session(tmp_path, session)
    assert (tmp_path / "org" / "repo:Q4_K_M" / f"{session.id}.json").is_file()
    assert latest_session(tmp_path, "org/repo:Q4_K_M").id == session.id


@pytest.mark.parametrize(
    "model", ["../outside", "../../x", "/abs/dir", "a/b/c", "remote model", "", "..", "a//b"]
)
def test_unsafe_model_labels_stay_inside_sessions_dir(tmp_path: Path, model: str) -> None:
    """Remote endpoints may name models anything; sessions must not leave sessions_dir."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    session = new_session(model)
    save_session(sessions, session)
    written = [p for p in tmp_path.rglob("*.json")]
    assert len(written) == 1 and written[0].is_relative_to(sessions)
    assert [s.id for s in list_sessions(sessions, model)] == [session.id]
    assert latest_session(sessions, model).model == model


@pytest.mark.parametrize("model", ["/tmp/x", "../x", "..\\x", "org/repo:Q4"])
def test_issue_119_model_labels_stay_inside_sessions_dir(tmp_path: Path, model: str) -> None:
    """Containment comes from 48b8aee (PR #142); these are the inputs issue #119 names."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    save_session(sessions, new_session(model))
    written = list(tmp_path.rglob("*.json"))
    assert len(written) == 1 and written[0].resolve().is_relative_to(sessions.resolve())
    assert latest_session(sessions, model).model == model


def test_distinct_unsafe_labels_do_not_share_a_directory(tmp_path: Path) -> None:
    save_session(tmp_path, new_session("a/b/c"))
    assert list_sessions(tmp_path, "a/b c") == []


@pytest.mark.parametrize(
    "url,expected",
    [
        ("HTTPS://EXAMPLE.test:443/v1/", "https://example.test/v1"),
        ("http://example.test:80/", "http://example.test"),
        ("https://example.test:8443/api/v1", "https://example.test:8443/api/v1"),
        ("http://[::1]:8080/v1", "http://[::1]:8080/v1"),
        ("https://example.test/api/v1/v1", "https://example.test/api/v1/v1"),
        ("https://user:secret@example.test/v1", "https://example.test/v1"),
        ("https://täst.test/café/", "https://xn--tst-qla.test/caf%C3%A9"),
        ("https://example.test/a%2Fb", "https://example.test/a%2Fb"),
    ],
)
def test_endpoint_identity_normalizes_without_credentials(url: str, expected: str) -> None:
    assert session_endpoint(url) == expected
    assert session_endpoint(session_endpoint(url)) == expected


def test_endpoint_history_is_filtered_and_legacy_requires_opt_in(tmp_path: Path) -> None:
    own = new_session("m", endpoint="https://example.test:443/")
    other = new_session("m", endpoint="https://other.test")
    legacy = new_session("m")
    for session in [own, other, legacy]:
        save_session(tmp_path, session)

    assert latest_session(tmp_path, "m", endpoint="https://example.test").id == own.id
    assert [s.id for s in list_sessions(tmp_path, "m", endpoint="https://example.test")] == [own.id]
    assert {
        s.id
        for s in list_sessions(tmp_path, "m", endpoint="https://example.test", include_legacy=True)
    } == {own.id, legacy.id}
    assert latest_session(tmp_path, "m", endpoint="https://absent.test") is None
    assert {s.id for s in list_sessions(tmp_path, "m")} == {own.id, other.id, legacy.id}


def test_endpoint_survives_round_trip_without_url_secrets(tmp_path: Path) -> None:
    session = new_session("m", endpoint="https://user:secret@example.test/v1")
    save_session(tmp_path, session)
    path = tmp_path / "m" / f"{session.id}.json"
    assert "secret" not in path.read_text()
    assert load_session(path).endpoint == "https://example.test/v1"


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://example.test/a\nb",
        "https://example.test/?token=secret",
        "https://example.test/#section",
        "https://example.test/?",
        "https://example.test/#",
    ],
)
def test_endpoint_rejects_urls_that_cannot_be_used_as_a_route_prefix(endpoint: str) -> None:
    with pytest.raises(ValueError, match="Chat endpoint"):
        session_endpoint(endpoint)


def test_endpoint_lookup_uses_the_same_international_url_as_the_client(tmp_path: Path) -> None:
    saved = new_session("m", endpoint="https://täst.test/café")
    save_session(tmp_path, saved)
    assert (
        latest_session(tmp_path, "m", endpoint="https://xn--tst-qla.test/caf%C3%A9").id == saved.id
    )
    assert session_endpoint("https://example.test/a%2Fb") != session_endpoint(
        "https://example.test/a/b"
    )


def test_legacy_json_remains_readable_but_is_not_auto_resumed(tmp_path: Path) -> None:
    path = tmp_path / "m" / "legacy.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"id": "legacy", "model": "m", "messages": []}))
    assert load_session(path).endpoint is None
    assert latest_session(tmp_path, "m", endpoint="http://localhost:8080") is None


def test_model_mismatch_is_skipped_without_resuming_wrong_history(tmp_path: Path) -> None:
    path = tmp_path / "m" / "wrong.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"id": "wrong", "model": "other", "messages": []}))
    warnings: list[str] = []
    assert latest_session(tmp_path, "m", warn=warnings.append) is None
    assert "session model" in warnings[0]


def test_outward_symlink_is_not_followed(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (sessions / "linked").symlink_to(outside, target_is_directory=True)
    save_session(sessions, new_session("linked"))
    assert list(outside.iterdir()) == []
    assert len(list_sessions(sessions, "linked")) == 1


def test_round_trip_preserves_every_field(tmp_path: Path) -> None:
    session = new_session("m", "be brief ✓")
    session.messages += [
        {"role": "user", "content": "héllo\nwörld"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "ok"},
    ]
    save_session(tmp_path, session)
    loaded = load_session(tmp_path / "m" / f"{session.id}.json")
    assert loaded.to_dict() == session.to_dict()
    assert loaded.title == "héllo wörld" and loaded.message_count == 1
    session.messages.append({"role": "user", "content": "again"})
    save_session(tmp_path, session)
    assert latest_session(tmp_path, "m").messages == session.messages


# --- atomic saves -----------------------------------------------------------


def _saved(tmp_path: Path) -> tuple[Session, Path, bytes]:
    session = new_session("m")
    session.messages.append({"role": "user", "content": "keep me"})
    save_session(tmp_path, session)
    path = tmp_path / "m" / f"{session.id}.json"
    return session, path, path.read_bytes()


def _torn_fdopen(real=os.fdopen):
    """``os.fdopen`` whose file writes a prefix, then fails like a full disk."""

    class Torn:
        def __init__(self, *args, **kwargs) -> None:
            self.file = real(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> bool:
            self.file.close()
            return False

        def write(self, text: str) -> int:
            self.file.write(text[:10])
            self.file.flush()
            raise OSError("disk full")

    return Torn


def test_failed_write_keeps_previous_file_intact(tmp_path: Path) -> None:
    session, path, before = _saved(tmp_path)
    session.messages.append({"role": "user", "content": "lost"})
    with patch("os.fdopen", _torn_fdopen()), pytest.raises(OSError):
        save_session(tmp_path, session)
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


def test_failed_replace_keeps_previous_file_intact(tmp_path: Path) -> None:
    session, path, before = _saved(tmp_path)
    session.messages.append({"role": "user", "content": "lost"})
    with patch("os.replace", side_effect=OSError("boom")), pytest.raises(OSError):
        save_session(tmp_path, session)
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


def test_failed_first_save_leaves_no_file(tmp_path: Path) -> None:
    with patch("os.fdopen", _torn_fdopen()), pytest.raises(OSError):
        save_session(tmp_path, new_session("m"))
    assert list((tmp_path / "m").iterdir()) == []


# --- unreadable files are skipped --------------------------------------------

BAD_FILES: dict[str, bytes] = {
    "invalid-json": b'{"id": "x", "model": "m", "messages": [',
    "empty": b"",
    "not-utf8": b"\xff\xfe\x00",
    "not-object": b"[]",
    "missing-messages": json.dumps({"id": "x", "model": "m"}).encode(),
    "missing-id": json.dumps({"model": "m", "messages": []}).encode(),
    "messages-not-list": json.dumps({"id": "x", "model": "m", "messages": "hi"}).encode(),
    "message-not-object": json.dumps({"id": "x", "model": "m", "messages": ["hi"]}).encode(),
    "message-no-role": json.dumps(
        {"id": "x", "model": "m", "messages": [{"content": "hi"}]}
    ).encode(),
    "user-content-not-text": json.dumps(
        {"id": "x", "model": "m", "messages": [{"role": "user", "content": 5}]}
    ).encode(),
    "updated-at-not-text": json.dumps(
        {"id": "x", "model": "m", "messages": [], "updated_at": 5}
    ).encode(),
    "traversal-id": json.dumps({"id": "../../evil", "model": "m", "messages": []}).encode(),
}
# Message shapes chat replay reads (drove.tui.ChatApp._replay_history).
BAD_MESSAGES: dict[str, dict[str, object]] = {
    "role-empty": {"role": "", "content": "x"},
    "role-with-space": {"role": "bad role", "content": "x"},
    "role-unknown": {"role": "narrator", "content": "x"},
    "role-not-hashable": {"role": ["user"], "content": "x"},
    "tool-without-call-id": {"role": "tool", "content": "result"},
    "tool-content-not-text": {"role": "tool", "tool_call_id": "1", "content": 5},
    "assistant-content-not-text": {"role": "assistant", "content": ["x"]},
    "thinking-not-text": {"role": "assistant", "content": "", "thinking": 5},
    "tool-calls-not-list": {"role": "assistant", "content": "", "tool_calls": {"id": "1"}},
    "tool-call-not-object": {"role": "assistant", "content": "", "tool_calls": ["x"]},
    "tool-call-id-not-text": {"role": "assistant", "content": "", "tool_calls": [{"id": 1}]},
    "tool-call-function-not-object": {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "function": "f"}],
    },
    "tool-call-arguments-null": {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": None}}],
    },
    "tool-call-name-null": {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "function": {"name": None, "arguments": "{}"}}],
    },
    "tool-call-name-not-text": {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "function": {"name": 1, "arguments": "{}"}}],
    },
    "user-parts-empty": {"role": "user", "content": []},
    "user-part-text-not-text": {"role": "user", "content": [{"type": "text", "text": 5}]},
    "user-part-inline-data-url": {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}],
    },
    "user-part-asset-traversal": {
        "role": "user",
        "content": [{"type": "image", "asset": "../../etc/passwd", "name": "x.png"}],
    },
    "user-part-asset-no-name": {
        "role": "user",
        "content": [{"type": "image", "asset": "a" * 64 + ".png"}],
    },
}
for _kind, _message in BAD_MESSAGES.items():
    BAD_FILES[_kind] = json.dumps(
        {"id": "x", "model": "m", "messages": [{"role": "user", "content": "hi"}, _message]}
    ).encode()


def _write_bad(directory: Path, name: str, content: bytes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(content)
    return path


@pytest.mark.parametrize("kind", sorted(BAD_FILES))
@pytest.mark.parametrize("position", ["newest", "middle", "oldest"])
def test_bad_session_file_is_skipped(tmp_path: Path, kind: str, position: str) -> None:
    with frozen(datetime(2026, 1, 1, 10)):
        older = new_session("m")
    with frozen(datetime(2026, 1, 2, 10)):
        newer = new_session("m")
    save_session(tmp_path, older)
    save_session(tmp_path, newer)
    name = {"newest": "20990101-000000", "middle": "20260101-120000", "oldest": "19990101"}
    bad = _write_bad(tmp_path / "m", f"{name[position]}.json", BAD_FILES[kind])

    warnings: list[str] = []
    assert [s.id for s in list_sessions(tmp_path, "m", warn=warnings.append)] == [
        newer.id,
        older.id,
    ]
    assert len(warnings) == 1 and str(bad) in warnings[0]
    assert latest_session(tmp_path, "m", warn=warnings.append).id == newer.id


def test_unreadable_entry_is_skipped(tmp_path: Path) -> None:
    session = new_session("m")
    save_session(tmp_path, session)
    (tmp_path / "m" / "20990101-000000.json").mkdir()  # reading it raises OSError
    warnings: list[str] = []
    assert latest_session(tmp_path, "m", warn=warnings.append).id == session.id
    assert len(warnings) == 1


def test_latest_session_stops_at_first_readable_file(tmp_path: Path) -> None:
    session = new_session("m")
    save_session(tmp_path, session)
    _write_bad(tmp_path / "m", "19990101.json", b"{")
    warnings: list[str] = []
    assert latest_session(tmp_path, "m", warn=warnings.append).id == session.id
    assert warnings == []


def test_all_bad_or_missing_directory_yields_nothing(tmp_path: Path) -> None:
    assert list_sessions(tmp_path, "m") == [] and latest_session(tmp_path, "m") is None
    _write_bad(tmp_path / "m", "a.json", b"{")
    _write_bad(tmp_path / "m", "b.json", b"[]")
    warnings: list[str] = []
    assert list_sessions(tmp_path, "m", warn=warnings.append) == []
    assert latest_session(tmp_path, "m", warn=warnings.append) is None
    assert len(warnings) == 4


def test_skipped_file_warns_through_module_logger_by_default(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bad = _write_bad(tmp_path / "m", "a.json", b"{")
    with caplog.at_level(logging.WARNING, logger="drove.sessions"):
        assert list_sessions(tmp_path, "m") == []
    assert [r.name for r in caplog.records] == ["drove.sessions"]
    assert str(bad) in caplog.records[0].getMessage()


def test_direct_load_of_bad_file_raises(tmp_path: Path) -> None:
    bad = _write_bad(tmp_path, "a.json", BAD_FILES["missing-messages"])
    with pytest.raises(ValueError):
        load_session(bad)


def test_replayable_message_shapes_still_load(tmp_path: Path) -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "thinking": "hm", "stopped": True},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "2"},
            ],
        },
        {"role": "tool", "tool_call_id": "1", "content": "ok"},
        {"role": "tool", "tool_call_id": "2"},
    ]
    path = _write_bad(
        tmp_path, "a.json", json.dumps({"id": "a", "model": "m", "messages": messages}).encode()
    )
    assert load_session(path).messages == messages
    # Every role drove has ever written to a session file (git log -p -- src/).
    assert {m["role"] for m in messages} == {"system", "user", "assistant", "tool"}


def test_legacy_session_ids_still_load(tmp_path: Path) -> None:
    for session_id in ("20260101-120000", "20260101-120001-1767265201000000000-" + "a" * 32):
        _write_bad(
            tmp_path / "m",
            f"{session_id}.json",
            json.dumps({"id": session_id, "model": "m", "messages": []}).encode(),
        )
    assert len(list_sessions(tmp_path, "m", warn=pytest.fail)) == 2


# --- session ids --------------------------------------------------------------


def test_new_sessions_in_the_same_instant_get_distinct_files(tmp_path: Path) -> None:
    """Two windows starting a chat at once must not share a file."""
    with frozen(datetime(2026, 1, 1, 12, 0, 0, 5)):
        first, second = new_session("m"), new_session("m")
    assert first.id != second.id
    save_session(tmp_path, first)
    save_session(tmp_path, second)
    assert {s.id for s in list_sessions(tmp_path, "m")} == {first.id, second.id}


def test_session_ids_sort_chronologically_within_a_second(tmp_path: Path) -> None:
    with frozen(datetime(2026, 1, 1, 12, 0, 0, 999), datetime(2026, 1, 1, 12, 0, 0, 1000)):
        first = new_session("m")
        second = new_session("m")
    save_session(tmp_path, second)
    save_session(tmp_path, first)
    assert first.id < second.id
    assert latest_session(tmp_path, "m").id == second.id


@pytest.mark.parametrize("session_id", ["../../evil", "a/b", "..\\evil", "..", "", ".hidden"])
def test_unsafe_session_id_is_never_written(tmp_path: Path, session_id: str) -> None:
    sessions = tmp_path / "sessions"
    with pytest.raises(ValueError):
        save_session(sessions, Session("m", session_id, []))
    assert list(tmp_path.rglob("*.json")) == []


def test_outward_session_file_symlink_is_not_written_through(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    session = new_session("m")
    (sessions / "m").mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text("untouched")
    (sessions / "m" / f"{session.id}.json").symlink_to(outside)
    with pytest.raises(ValueError):
        save_session(sessions, session)
    assert outside.read_text() == "untouched"


def test_saved_session_bytes_are_unchanged(tmp_path: Path) -> None:
    session = Session(
        "m",
        "20260101-000000-000000-abcdef12",
        [{"role": "user", "content": "héllo"}],
        created_at="2026-01-01T00:00:00",
    )
    with frozen(datetime(2026, 1, 2, 3, 4, 5)):
        save_session(tmp_path, session)
    path = tmp_path / "m" / "20260101-000000-000000-abcdef12.json"
    assert (
        path.read_bytes()
        == (
            '{\n  "id": "20260101-000000-000000-abcdef12",\n  "model": "m",\n'
            '  "created_at": "2026-01-01T00:00:00",\n  "updated_at": "2026-01-02T03:04:05",\n'
            '  "system_prompt": null,\n  "endpoint": null,\n  "messages": [\n'
            '    {\n      "role": "user",\n'
            '      "content": "héllo"\n    }\n  ]\n}'
        ).encode()
    )


def test_saved_session_is_private(tmp_path: Path) -> None:
    previous = os.umask(0o022)
    try:
        session, path, _ = _saved(tmp_path)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_planted_link_at_a_temp_name_is_not_written_through(tmp_path: Path) -> None:
    session, path, _ = _saved(tmp_path)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    planted = path.with_name(f".{path.name}.aaaaaaaaaaaa.tmp")
    planted.symlink_to(victim)
    tokens = iter(["aaaaaaaaaaaa", "bbbbbbbbbbbb"])
    session.messages.append({"role": "user", "content": "more"})
    with patch("drove.atomic_write.secrets.token_hex", lambda _n: next(tokens)):
        save_session(tmp_path, session)
    assert next(tokens, None) is None  # the shared writer tried the planted name first
    assert victim.read_text() == "keep me"
    assert load_session(path).messages[-1] == {"role": "user", "content": "more"}
    assert sorted(p.name for p in path.parent.iterdir()) == sorted([path.name, planted.name])


def test_saved_tool_results_are_capped_and_other_messages_kept(tmp_path: Path) -> None:
    import json

    from drove.tool_policy import TOOL_OUTPUT_LIMIT, TRUNCATION_NOTICE

    huge = "€" * TOOL_OUTPUT_LIMIT
    session = new_session("test-model")
    session.messages = [
        {"role": "user", "content": huge},
        {"role": "tool", "tool_call_id": "c1", "content": huge},
    ]

    save_session(tmp_path, session)

    [path] = (tmp_path / "test-model").glob("*.json")
    user, tool = json.loads(path.read_text())["messages"]
    assert user["content"] == huge
    assert len(tool["content"].encode("utf-8")) <= TOOL_OUTPUT_LIMIT
    assert TRUNCATION_NOTICE in tool["content"]
    assert session.messages[1]["content"] == huge  # the live history is not rewritten


def test_list_all_sessions_spans_models_isolates_endpoints_and_skips_symlinks(
    tmp_path: Path,
) -> None:
    sessions = tmp_path / "sessions"
    outside = tmp_path / "outside"
    sessions.mkdir()
    outside.mkdir()

    s1 = new_session("org/a:Q4_K_M", endpoint="https://example.test")
    s1.messages.append({"role": "user", "content": "alpha"})
    save_session(sessions, s1)
    s1.updated_at = "2026-01-01T10:00:00"
    (sessions / "org" / "a:Q4_K_M" / f"{s1.id}.json").write_text(json.dumps(s1.to_dict()))

    s2 = new_session("remote model name", endpoint="https://example.test")
    s2.messages.append({"role": "user", "content": "beta"})
    save_session(sessions, s2)
    s2.updated_at = "2026-01-02T10:00:00"
    next((sessions).glob("_remote_model_name-*/*.json")).write_text(json.dumps(s2.to_dict()))

    foreign = new_session("org/a:Q4_K_M", endpoint="https://other.test")
    save_session(sessions, foreign)

    outside_session = new_session("leaked", endpoint="https://example.test")
    save_session(outside, outside_session)
    (sessions / "leaked").symlink_to(outside / "leaked", target_is_directory=True)

    # Misplaced file claiming a different model than its directory is skipped.
    tampered = sessions / "org" / "a:Q4_K_M" / "20260103-000000-000000-00000000.json"
    tampered.write_text(
        json.dumps(
            {
                "id": "20260103-000000-000000-00000000",
                "model": "org/other",
                "endpoint": "https://example.test",
                "messages": [],
            }
        )
    )

    warnings: list[str] = []
    listed = list_all_sessions(
        sessions, endpoint="https://example.test", include_legacy=False, warn=warnings.append
    )
    assert [s.id for s in listed] == [s2.id, s1.id]
    assert len(warnings) == 1


def test_relocate_and_delete_session_preserve_attribution_and_rollback(tmp_path: Path) -> None:
    s = new_session("m1", endpoint="http://localhost:8080")
    s.messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "reply from m1"},
    ]
    s.context_tokens = 123
    save_session(tmp_path, s)
    assert (tmp_path / "m1" / f"{s.id}.json").is_file()

    def fail_save(_dir: Path, _session: Session) -> None:
        raise OSError("disk full")

    with pytest.raises(OSError):
        relocate_session(tmp_path, s, "m2", save_fn=fail_save)
    assert s.model == "m1"
    assert s.context_tokens == 123
    assert "model" not in s.messages[1]
    assert (tmp_path / "m1" / f"{s.id}.json").is_file()

    relocate_session(tmp_path, s, "m2")
    assert s.model == "m2"
    assert s.context_tokens is None
    assert load_session(tmp_path / "m2" / f"{s.id}.json").context_tokens is None
    assert s.messages[1]["model"] == "m1"
    assert not (tmp_path / "m1" / f"{s.id}.json").exists()
    assert (tmp_path / "m2" / f"{s.id}.json").is_file()
    assert delete_session(tmp_path, s) is True
    assert delete_session(tmp_path, s) is False


# ── Directory, name, fork ──────────────────────────────────────────────────────


def _saved_in(
    sessions: Path, model: str, text: str, *, cwd: str | None, endpoint: str = "https://e.test"
) -> Session:
    session = new_session(model, endpoint=endpoint, cwd=cwd)
    session.messages.append({"role": "user", "content": text})
    save_session(sessions, session)
    return session


def test_new_session_records_cwd_and_name_round_trips(tmp_path: Path) -> None:
    session = _saved_in(tmp_path, "m", "hello", cwd="/work/project")
    session.name = "Release plan"
    save_session(tmp_path, session)
    loaded = latest_session(tmp_path, "m")
    assert loaded is not None
    assert loaded.cwd == "/work/project"
    assert loaded.name == "Release plan"
    assert loaded.title == "Release plan"
    assert loaded.derived_title == "hello"


def test_old_session_files_without_cwd_or_name_still_load(tmp_path: Path) -> None:
    path = tmp_path / "old.json"
    path.write_text(
        json.dumps(
            {
                "id": "20250101-000000",
                "model": "m",
                "endpoint": "https://e.test",
                "messages": [{"role": "user", "content": "from before"}],
            }
        )
    )
    loaded = load_session(path)
    assert loaded.cwd is None and loaded.name is None
    assert loaded.title == "from before"


@pytest.mark.parametrize(
    "extra",
    [
        {"cwd": 5},
        {"cwd": "relative/dir"},
        {"cwd": ""},
        {"cwd": "/tmp/a\nb"},
        {"cwd": "/tmp/\udcff"},
        {"name": ["list"]},
        {"name": "two\nlines"},
        {"name": "\x1b[31mred"},
        {"name": "x" * (MAX_SESSION_NAME + 1)},
    ],
)
def test_invalid_cwd_or_name_is_rejected_on_load(tmp_path: Path, extra: dict) -> None:
    path = tmp_path / "bad.json"
    data = {"id": "20250101-000000", "model": "m", "messages": [], **extra}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_session(path)


def test_blank_name_falls_back_to_the_derived_title(tmp_path: Path) -> None:
    session = Session("m", "20250101-000000", [{"role": "user", "content": "q"}], name="  ")
    assert session.name is None and session.title == "q"


def test_latest_in_directory_ignores_newer_sessions_elsewhere_and_spans_models(
    tmp_path: Path,
) -> None:
    with frozen(datetime(2026, 1, 1, 9), datetime(2026, 1, 1, 10), datetime(2026, 1, 1, 11)):
        project_a = _saved_in(tmp_path, "model-a", "in A", cwd="/work/a")
        project_a_other_model = _saved_in(tmp_path, "model-b", "in A again", cwd="/work/a")
        _saved_in(tmp_path, "model-a", "in B", cwd="/work/b")  # newest overall
    found = latest_session_in_directory(tmp_path, "/work/a", endpoint="https://e.test")
    assert found is not None and found.id == project_a_other_model.id
    narrowed = latest_session_in_directory(
        tmp_path, "/work/a", endpoint="https://e.test", model="model-a"
    )
    assert narrowed is not None and narrowed.id == project_a.id


def test_latest_in_directory_skips_other_endpoints_legacy_and_unknown_dirs(
    tmp_path: Path,
) -> None:
    _saved_in(tmp_path, "m", "other endpoint", cwd="/work/a", endpoint="https://other.test")
    _saved_in(tmp_path, "m", "no directory", cwd=None)
    legacy = new_session("m", cwd="/work/a")
    legacy.messages.append({"role": "user", "content": "no endpoint"})
    save_session(tmp_path, legacy)
    assert latest_session_in_directory(tmp_path, "/work/a", endpoint="https://e.test") is None


def test_fork_is_an_independent_copy(tmp_path: Path) -> None:
    original = _saved_in(tmp_path, "m", "branch here", cwd="/work/a")
    original.messages.append(
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {}}]}
    )
    save_session(tmp_path, original)
    fork = fork_session(original)
    assert fork.id != original.id
    assert (fork.model, fork.endpoint, fork.cwd) == (original.model, original.endpoint, "/work/a")
    assert fork.name == "branch here (fork)"
    assert fork.messages == original.messages
    fork.messages[-1]["tool_calls"][0]["id"] = "changed"
    fork.messages.append({"role": "user", "content": "only in the fork"})
    save_session(tmp_path, fork)
    reloaded = {s.id: s for s in list_sessions(tmp_path, "m")}
    assert len(reloaded[original.id].messages) == 2
    assert reloaded[original.id].messages[-1]["tool_calls"][0]["id"] == "1"
    assert reloaded[fork.id].messages[-1]["content"] == "only in the fork"


def test_fork_keeps_an_independent_compaction_archive(tmp_path: Path) -> None:
    original = _saved_in(tmp_path, "m", "kept live", cwd="/work/a")
    archived = {"role": "user", "content": "compacted away"}
    original.compactions.append({"kind": "summary", "at": "t", "messages": [archived]})
    fork = fork_session(original)
    assert fork.compactions == original.compactions
    assert fork.message_count == original.message_count == 2
    fork.compactions[0]["messages"][0]["content"] = "changed"
    assert original.compactions[0]["messages"][0]["content"] == "compacted away"


def test_fork_stores_the_images_its_messages_reference(tmp_path: Path) -> None:
    image = ImageAttachment("cat.png", "png", b"\x89PNG\r\n\x1a\n" + b"\x01" * 16)
    original = new_session("m", endpoint="https://e.test")
    original.messages.append({"role": "user", "content": user_content("look", [image])})
    original.assets[image.asset] = image.data
    save_session(tmp_path, original)
    reloaded = load_session(next((tmp_path / "m").glob(f"{original.id}.json")))
    fork = fork_session(reloaded, tmp_path)
    save_session(tmp_path, fork)
    assert (tmp_path / "m" / f"{fork.id}.assets" / image.asset).read_bytes() == image.data
    delete_session(tmp_path, reloaded)
    assert read_asset(tmp_path, load_session(tmp_path / "m" / f"{fork.id}.json"), image.asset)


def test_fork_of_a_maximum_length_name_stays_loadable(tmp_path: Path) -> None:
    original = _saved_in(tmp_path, "m", "q", cwd=None)
    original.name = "n" * MAX_SESSION_NAME
    fork = fork_session(original)
    assert fork.name is not None and fork.name.endswith(" (fork)")
    assert len(fork.name) <= MAX_SESSION_NAME
    save_session(tmp_path, fork)
    assert any(s.id == fork.id for s in list_sessions(tmp_path, "m"))


def test_find_session_by_id_prefix_and_model(tmp_path: Path) -> None:
    first = Session("m1", "20260101-120000-a", [], endpoint="https://e.test")
    twin = Session("m2", "20260101-120000-a", [], endpoint="https://e.test")
    other = Session("m1", "20260202-120000-b", [], endpoint="https://e.test")
    for session in (first, twin, other):
        save_session(tmp_path, session)
    assert find_session(tmp_path, "20260202").id == other.id
    with pytest.raises(SessionLookupError, match="more than one") as ambiguous:
        find_session(tmp_path, "20260101-120000-a")
    assert ambiguous.value.ambiguous is True
    assert find_session(tmp_path, "20260101-120000-a", model="m2").model == "m2"
    with pytest.raises(SessionLookupError, match="No saved session") as missing:
        find_session(tmp_path, "2030")
    assert missing.value.ambiguous is False
    with pytest.raises(SessionLookupError):
        find_session(tmp_path, "../etc")


def test_find_session_filters_by_endpoint_and_excludes_legacy(tmp_path: Path) -> None:
    local = Session("m", "20260101-120000-local", [], endpoint="http://127.0.0.1:8080")
    remote = Session("m", "20260101-120000-remote", [], endpoint="https://remote.test")
    legacy = Session("m", "20260101-120000-legacy", [], endpoint=None)
    for session in (local, remote, legacy):
        save_session(tmp_path, session)

    assert find_session(tmp_path, local.id, endpoint="http://127.0.0.1:8080").id == local.id
    assert find_session(tmp_path, "20260101-120000", endpoint="https://remote.test").id == remote.id

    with pytest.raises(SessionLookupError, match="at this endpoint") as exc:
        find_session(tmp_path, remote.id, endpoint="http://127.0.0.1:8080")
    assert exc.value.ambiguous is False

    with pytest.raises(SessionLookupError, match="at this endpoint"):
        find_session(tmp_path, legacy.id, endpoint="http://127.0.0.1:8080")

    with pytest.raises(SessionLookupError, match="Pass a session id"):
        find_session(tmp_path, "   ", endpoint="http://127.0.0.1:8080")


def test_session_exists_tracks_disk_state_and_rejects_symlinks(tmp_path: Path) -> None:
    session = new_session("m", endpoint="http://127.0.0.1:8080")
    assert session_exists(tmp_path, session) is False

    save_session(tmp_path, session)
    assert session_exists(tmp_path, session) is True

    assert delete_session(tmp_path, session) is True
    assert session_exists(tmp_path, session) is False

    # Symlinked session file or ancestor directory must not report as saved.
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    model_dir = tmp_path / "sessions" / "m"
    model_dir.mkdir(parents=True)
    link_file = model_dir / f"{session.id}.json"
    link_file.symlink_to(outside)
    assert session_exists(tmp_path / "sessions", session) is False

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    (real_dir / f"{session.id}.json").write_text("{}")
    linked_sessions = tmp_path / "linked"
    linked_sessions.mkdir()
    (linked_sessions / "m").symlink_to(real_dir)
    assert session_exists(linked_sessions, session) is False

    bad = Session("m", "../escape", [])
    assert session_exists(tmp_path, bad) is False

    # Unreadable directories or filesystem errors return False instead of raising.
    with patch.object(Path, "is_file", side_effect=PermissionError("denied")):
        assert session_exists(tmp_path, session) is False


def test_save_without_touch_keeps_updated_at(tmp_path: Path) -> None:
    session = Session("m", "20250101-000000", [], updated_at="2025-01-01T00:00:00")
    save_session(tmp_path, session, touch=False)
    assert session.updated_at == "2025-01-01T00:00:00"
    assert load_session(tmp_path / "m" / "20250101-000000.json").updated_at == session.updated_at


PNG = b"\x89PNG\r\n\x1a\n" + b"\x01" * 32


def _session_with_image(model: str = "m", text: str = "What is this?") -> tuple[Session, str]:
    image = ImageAttachment("cat.png", "png", PNG)
    session = new_session(model)
    session.messages.append({"role": "user", "content": user_content(text, [image])})
    session.messages.append({"role": "assistant", "content": "A cat."})
    session.assets[image.asset] = image.data
    return session, image.asset


def test_image_session_round_trips_with_assets_and_no_base64(tmp_path: Path) -> None:
    session, asset = _session_with_image()
    save_session(tmp_path, session)
    path = tmp_path / "m" / f"{session.id}.json"
    raw = path.read_text()
    assert "base64" not in raw and "data:" not in raw
    assert (tmp_path / "m" / f"{session.id}.assets" / asset).read_bytes() == PNG
    loaded = load_session(path)
    assert loaded.messages == session.messages
    assert loaded.assets == {}
    assert read_asset(tmp_path, loaded, asset) == PNG
    assert [s.id for s in list_all_sessions(tmp_path)] == [session.id]


def test_title_and_count_use_the_text_part(tmp_path: Path) -> None:
    session, _ = _session_with_image(text="Describe\nthe picture")
    assert session.title == "Describe the picture"
    assert session.message_count == 1
    only_image, _ = _session_with_image(text="")
    assert only_image.title == "[image: cat.png]"


def test_text_only_sessions_still_load(tmp_path: Path) -> None:
    directory = tmp_path / "m"
    directory.mkdir()
    path = directory / "20260101-000000.json"
    path.write_text(
        json.dumps(
            {"id": "20260101-000000", "model": "m", "messages": [{"role": "user", "content": "hi"}]}
        )
    )
    loaded = load_session(path)
    assert loaded.title == "hi" and loaded.message_count == 1


def test_a_tampered_or_missing_asset_is_not_read(tmp_path: Path) -> None:
    session, asset = _session_with_image()
    save_session(tmp_path, session)
    loaded = load_session(tmp_path / "m" / f"{session.id}.json")
    asset_path = tmp_path / "m" / f"{session.id}.assets" / asset
    asset_path.write_bytes(PNG + b"tampered")
    with pytest.raises(ValueError, match="does not match"):
        read_asset(tmp_path, loaded, asset)
    asset_path.unlink()
    with pytest.raises(OSError):
        read_asset(tmp_path, loaded, asset)
    with pytest.raises(ValueError, match="Invalid image asset"):
        read_asset(tmp_path, loaded, "../m.json")


def test_symlinked_asset_is_refused(tmp_path: Path) -> None:
    session, asset = _session_with_image()
    save_session(tmp_path, session)
    loaded = load_session(tmp_path / "m" / f"{session.id}.json")
    secret = tmp_path / "secret.png"
    secret.write_bytes(PNG)
    asset_path = tmp_path / "m" / f"{session.id}.assets" / asset
    asset_path.unlink()
    asset_path.symlink_to(secret)
    with pytest.raises(ValueError, match="outside"):
        read_asset(tmp_path, loaded, asset)


def test_relocating_an_image_session_moves_its_assets(tmp_path: Path) -> None:
    session, asset = _session_with_image("m1")
    save_session(tmp_path, session)
    reloaded = load_session(tmp_path / "m1" / f"{session.id}.json")
    relocate_session(tmp_path, reloaded, "m2")
    assert not (tmp_path / "m1" / f"{session.id}.json").exists()
    assert not (tmp_path / "m1" / f"{session.id}.assets").exists()
    assert (tmp_path / "m2" / f"{session.id}.assets" / asset).read_bytes() == PNG
    moved = load_session(tmp_path / "m2" / f"{session.id}.json")
    assert read_asset(tmp_path, moved, asset) == PNG


def test_failed_relocation_keeps_the_old_assets_and_leaves_no_new_ones(tmp_path: Path) -> None:
    session, asset = _session_with_image("m1")
    save_session(tmp_path, session)
    reloaded = load_session(tmp_path / "m1" / f"{session.id}.json")

    def fail_after_assets(directory: Path, target: Session) -> None:
        save_session(directory, target)
        raise OSError("disk full")

    with pytest.raises(OSError):
        relocate_session(tmp_path, reloaded, "m2", save_fn=fail_after_assets)
    assert reloaded.model == "m1"
    assert (tmp_path / "m1" / f"{session.id}.assets" / asset).read_bytes() == PNG
    assert not (tmp_path / "m2" / f"{session.id}.assets").exists()


def test_deleting_an_image_session_removes_its_assets(tmp_path: Path) -> None:
    session, _ = _session_with_image()
    save_session(tmp_path, session)
    assert delete_session(tmp_path, session) is True
    assert list((tmp_path / "m").iterdir()) == []


def test_context_tokens_round_trip_and_bad_values_are_dropped(tmp_path: Path) -> None:
    session = new_session("m", None)
    assert "context_tokens" not in session.to_dict()
    session.context_tokens = 1234
    path = tmp_path / "s.json"
    path.write_text(json.dumps(session.to_dict()), encoding="utf-8")
    assert load_session(path).context_tokens == 1234
    for bad in (-1, "12", 1.5, True):
        path.write_text(json.dumps({**session.to_dict(), "context_tokens": bad}), encoding="utf-8")
        assert load_session(path).context_tokens is None


def test_generation_coverage_for_older_sessions_and_model_switches(tmp_path):
    session = new_session("original")
    session.messages.extend(
        [
            {"role": "user", "content": "shared shell output\n\nfix it", "typed": "fix it"},
            {"role": "assistant", "content": "ok"},
        ]
    )
    save_session(tmp_path, session)
    saved = latest_session(tmp_path, "original")
    assert saved.title == "fix it"
    assert saved.generation.display == "Not reported"
    saved.generation.record(1200)
    relocate_session(tmp_path, saved, "another")
    moved = latest_session(tmp_path, "another")
    assert moved.generation.display == "≥ 1,200 tok"
    assert moved.generation.legacy
    assert fork_session(moved).generation.display == "0 tok"


def test_generation_stats_tracks_input_output_total_and_cost_and_loads_legacy(tmp_path):
    from drove.sessions import GenerationStats, compute_usage_cost, format_cost

    assert format_cost(0.0) == "$0.00"
    assert format_cost(0.00005) == "<$0.0001"
    assert format_cost(0.0042) == "$0.0042"
    assert format_cost(0.042) == "$0.042"
    assert format_cost(1.234) == "$1.23"

    assert (
        compute_usage_cost(
            {"cost": 0.015, "prompt_tokens": 100, "completion_tokens": 50},
            {"input": 1.0, "output": 2.0},
        )
        == 0.015
    )
    assert (
        compute_usage_cost(
            {"prompt_tokens": 500_000, "completion_tokens": 250_000}, {"input": 2.0, "output": 8.0}
        )
        == 3.0
    )
    assert compute_usage_cost({"prompt_tokens": 100, "completion_tokens": 50}, None) is None

    session = new_session("m")
    session.generation.record(100, 1000, cost=0.005)
    session.generation.record(200, 1500, cost=0.01)
    assert session.generation.tokens == 300
    assert session.generation.prompt_tokens == 2500
    assert session.generation.total_tokens == 2800
    assert session.generation.display == "300 tok"
    assert session.generation.prompt_display == "2,500 tok"
    assert session.generation.total_display == "2,800 tok"
    assert session.generation.cost_display == "$0.015"

    # A request missing prompt/cost turns totals into lower bounds.
    session.generation.record(50)
    assert session.generation.display == "350 tok"
    assert session.generation.prompt_display == "≥ 2,500 tok"
    assert session.generation.total_display == "≥ 2,850 tok"
    assert session.generation.cost_display == "≥ $0.015"

    path = tmp_path / "s.json"
    path.write_text(json.dumps(session.to_dict()), encoding="utf-8")
    loaded = load_session(path)
    assert loaded.generation == session.generation

    # Legacy generation dict (without prompt/cost fields) loads cleanly.
    legacy = GenerationStats.load({"tokens": 50, "reported": 1, "requests": 1}, history=True)
    assert legacy.tokens == 50 and legacy.prompt_tokens == 0 and legacy.cost_display is None


def test_session_tool_stats_and_plan_survive_compaction():
    from drove.sessions import PlanItem, session_plan, session_tool_stats

    session = new_session("m")
    archived = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "todo_write",
                        "arguments": json.dumps(
                            {
                                "todos": [
                                    {"content": "Inspect code", "status": "completed"},
                                    {"content": "Add metrics", "status": "in_progress"},
                                ]
                            }
                        ),
                    },
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                },
            ],
            "tool_runs": [
                {
                    "start": "2026-01-01T00:00:00",
                    "end": "2026-01-01T00:00:01",
                    "duration_ms": 120,
                    "state": "done",
                },
                {
                    "start": "2026-01-01T00:00:01",
                    "end": "2026-01-01T00:00:02",
                    "duration_ms": 480,
                    "state": "failed",
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "Todo list updated (1/2 completed):"},
        {"role": "tool", "tool_call_id": "c2", "content": "Error: not found"},
    ]
    session.record_compaction("summary", archived, "Summary")
    session.messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c3",
                    "type": "function",
                    "function": {"name": "list_files", "arguments": "{}"},
                }
            ],
            "tool_runs": [
                {
                    "start": "2026-01-01T00:01:00",
                    "end": "2026-01-01T00:01:01",
                    "duration_ms": 300,
                    "state": "done",
                },
                None,
            ],
        }
    )

    stats = session_tool_stats(session)
    assert stats.calls == 3
    assert stats.failed == 1
    assert stats.timed == 3
    assert stats.total_ms == 900
    assert stats.avg_ms == 300.0
    assert stats.last_ms == 300

    assert session_plan(session) == [
        PlanItem("Inspect code", "completed"),
        PlanItem("Add metrics", "in_progress"),
    ]

    # A failed todo_write does not clobber the active plan; clearing empties it.
    session.messages.extend(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c4",
                        "type": "function",
                        "function": {"name": "todo_write", "arguments": '{"todos": []}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c4", "content": "Error: denied"},
        ]
    )
    assert len(session_plan(session)) == 2
    session.messages.extend(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c5",
                        "type": "function",
                        "function": {"name": "todo_write", "arguments": '{"todos": []}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c5", "content": "Todo list cleared (0 items)."},
        ]
    )
    assert session_plan(session) == []


def test_session_plan_distinguishes_invalid_writes_from_empty_plans():
    from drove.sessions import PlanItem, session_plan

    session = new_session("m")

    def write(arguments):
        fn = {"name": "todo_write", "arguments": arguments}
        session.messages.extend(
            [
                {"role": "assistant", "tool_calls": [{"id": "a", "function": fn}]},
                {"role": "tool", "tool_call_id": "a", "content": "Todo list updated"},
            ]
        )

    valid = {"content": "  Verify  ", "status": "pending"}
    invalid = [None, {"content": " ", "status": "pending"}, {"content": "x", "status": []}]
    write(json.dumps({"todos": [valid, *invalid]}))
    for malformed in ("{", "null", '{"todos": 0}'):
        write(malformed)
        assert session_plan(session) == [PlanItem("Verify", "pending")]

    write(json.dumps({"todos": invalid}))
    assert session_plan(session) == []


def test_session_plan_survives_tools_compaction():
    from drove.compaction import TOOL_OUTPUT_DROPPED, drop_tool_outputs
    from drove.sessions import PlanItem, session_plan

    todos = [
        {"content": f"Step {i}: complete milestone {i} with verification", "status": "completed"}
        for i in range(1, 5)
    ] + [{"content": "Ship it", "status": "in_progress"}]
    session = new_session("m")
    session.messages.extend(
        [
            {"role": "user", "content": "start"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "todo_1",
                        "type": "function",
                        "function": {
                            "name": "todo_write",
                            "arguments": json.dumps({"todos": todos}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "todo_1",
                "content": "Todo list updated (4/5 completed):\n"
                + "\n".join(f"- [x] {i}. {t['content']}" for i, t in enumerate(todos, start=1)),
            },
        ]
    )
    # Requests already shorten the result, so there is nothing to drop.
    assert not drop_tool_outputs(session.messages, keep_results=0).archived
    # Sessions saved by older versions can still hold the stub.
    original = session.messages[-1]
    session.messages[-1] = {**original, "content": TOOL_OUTPUT_DROPPED}
    session.record_compaction("tools", [original], None)
    assert session_plan(session)[-1] == PlanItem("Ship it", "in_progress")
    assert len(session_plan(session)) == 5
