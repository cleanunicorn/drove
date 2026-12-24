"""``drove sessions audit``: where a saved session's time went, without its content."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click import unstyle
from typer.testing import CliRunner

from drove.cli.main import app
from drove.compaction import apply_summary, drop_tool_outputs
from drove.session_audit import audit_session
from drove.sessions import Session, new_session, save_session, session_tool_stats
from drove.sleeps import literal_sleep_seconds

SECRET = "the-secret-content"


def _user(**progress: Any) -> dict[str, Any]:
    return {"role": "user", "content": SECRET, **({"progress": progress} if progress else {})}


def _reply(*tools: tuple[str, dict[str, Any], dict[str, Any] | None, str], **progress: Any):
    """An assistant message and its results from (tool, arguments, run, result) tuples."""
    message: dict[str, Any] = {"role": "assistant", "content": SECRET}
    if progress:
        message["progress"] = progress
    if tools:
        message["tool_calls"] = [
            {
                "id": f"c{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            for index, (name, arguments, _, _) in enumerate(tools)
        ]
        message["tool_runs"] = [run for _, _, run, _ in tools]
    results = [
        {"role": "tool", "tool_call_id": f"c{index}", "content": result}
        for index, (_, _, result) in enumerate((n, a, r) for n, a, _, r in tools)
    ]
    return [message, *results]


def _run(ms: int, state: str = "done", **extra: Any) -> dict[str, Any]:
    start = "2026-01-01T00:00:00"
    return {"start": start, "end": start, "duration_ms": ms, "state": state, **extra}


def _model(prompt: int = 100, generation: int = 200, wait: int = 0) -> dict[str, int]:
    return {
        "prompt_n": 10,
        "cache_n": 90,
        "prompt_ms": prompt,
        "predicted_n": 5,
        "predicted_ms": generation,
        "wait_ms": wait,
        "request_ms": prompt + generation + wait,
    }


def _session(*messages: Any) -> Session:
    session = new_session("org/model")
    for item in messages:
        session.messages.extend(item if isinstance(item, list) else [item])
    return session


def _shell(command: str, **arguments: Any) -> dict[str, Any]:
    return {"command": command, **arguments}


def test_every_part_of_a_recorded_session_adds_up_to_its_active_time():
    killed = "Error: command timed out after 30 seconds\nOutput so far:\nx"
    task = {"id": "abcd1234", "status": "timed out"}
    session = _session(
        _user(outcome="answered", turn_ms=100_000),
        _reply(
            ("shell_execute", _shell("sleep 5; ls"), _run(6_000, approval_ms=7_000), "ok"),
            **_model(wait=9_000),
        ),
        _reply(
            ("read_file", {}, _run(300, batch=1), "a"),
            ("read_file", {}, _run(500, batch=1), "b"),
            ("shell_execute", _shell("sleep 10; pytest"), _run(30_000, "failed"), killed),
            **_model(),
        ),
        _reply(
            # A background command runs beside the chat, whatever it did or however it ended.
            (
                "shell_execute",
                _shell("sleep 600", background=True),
                _run(600_000, "failed", background=task),
                "Started background task with ID: abcd1234",
            ),
            (
                "check_background_task",
                {"wait": 60},
                _run(2_000),
                "Task abcd1234 status: timed out after 600.0s",
            ),
            ("shell_execute", _shell("rm x"), {"state": "denied", "approval_ms": 1_000}, "denied"),
            **_model(),
        ),
        _reply(**_model()),
    )
    audit = audit_session(session)
    assert audit.time_ms == {
        "generation": 800,
        "prompt": 400,
        "waiting": 9_000,
        "model_unsplit": 0,
        "approvals": 8_000,
        "tools": 1_000 + 500 + 2_000,
        "sleeps": 5_000 + 10_000,
        "timeouts": 20_000,
        "other": 100_000 - 56_700,
    }
    assert sum(ms or 0 for ms in audit.time_ms.values()) == audit.active_ms == 100_000
    assert (audit.requests, audit.timed_requests) == (4, 4)
    assert (audit.prompt_processed, audit.prompt_reused) == (40, 360)
    assert (audit.tool_calls, audit.timed_tool_calls) == (6, 6)  # not the denied one
    assert (audit.timed_out, audit.background_timed_out) == (1, 1)


@pytest.mark.parametrize("settled", [True, False])
def test_a_handed_over_command_counts_until_it_moved_to_the_background(settled):
    """The chat waited a minute for it, whatever the command did afterwards."""
    task = {"id": "abcd1234", **({"status": "finished", "returncode": 0} if settled else {})}
    run = {"start": "2026-12-24T10:00:00", "background": task, "launch_ms": 60_000}
    if settled:
        run |= {"end": "2026-12-24T10:05:00", "duration_ms": 300_000}
    launched = "Started background task with ID: abcd1234\nThe command is STILL RUNNING."
    session = _session(
        _user(outcome="answered", turn_ms=70_000),
        _reply(("shell_execute", _shell("sleep 20; make"), run, launched), **_model()),
        _reply(**_model()),
    )
    audit = audit_session(session)
    assert (audit.time_ms["sleeps"], audit.time_ms["tools"]) == (20_000, 40_000)
    assert audit.active_ms == 70_000


def test_an_old_session_is_not_recorded_rather_than_zero():
    clocks = _run(4_000)
    old = _session(
        _user(),
        _reply(("shell_execute", _shell("sleep 3"), {"state": "done"}, "ok"), request_ms=2_000),
        _reply(),
    )
    audit = audit_session(old)
    assert audit.time_ms == {
        **dict.fromkeys(audit.time_ms, None),
        "model_unsplit": 2_000,
    }
    assert audit.prompt_processed is None and audit.prompt_reused is None
    assert dict(audit.outcomes) == {"not_recorded": 1}
    assert (audit.active_ms, audit.timed_turns) == (2_000, 0)

    # The terminal chat has saved tool clocks for longer than anything else.
    audit = audit_session(
        _session(_user(), _reply(("shell_execute", _shell("sleep 3"), clocks, "ok")))
    )
    assert (audit.time_ms["sleeps"], audit.time_ms["tools"]) == (3_000, 1_000)
    assert audit.time_ms["approvals"] is None and audit.time_ms["generation"] is None


def test_turns_are_counted_by_outcome():
    session = _session(
        _user(outcome="answered", turn_ms=1),
        _reply(),
        _user(outcome="error", error="backend_died", turn_ms=1),
        _user(outcome="error", error=SECRET + " at /home", turn_ms=1),
        _user(outcome=SECRET, turn_ms=1),
        _user(),
        _reply(**_model()),
        {"role": "user", "content": "[Verification] …", "automated_check": True},
        _reply(),
    )
    audit = audit_session(session)
    assert audit.turns == 5
    assert dict(audit.outcomes) == {
        "answered": 1,
        "error": 2,
        "not_recorded": 1,
        "unfinished": 1,  # it has this version's clocks, but no end
    }
    assert dict(audit.errors) == {"backend_died": 1, "other": 1}


def test_compacted_turns_and_masked_results_are_included():
    killed = "Error: command timed out after 30 seconds\n" + "x" * 5_000
    tool = ("shell_execute", _shell("pytest"), _run(30_000, "failed"), killed)
    session = _session(
        {"role": "system", "content": "s"},
        _user(outcome="answered", turn_ms=40_000),
        _reply(tool, **_model()),
        _reply(*[("list_files", {}, _run(10), "a")] * 5, **_model()),
        _user(outcome="answered", turn_ms=1_000),
        _reply(("list_files", {}, _run(20), "b"), **_model()),
        _reply(**_model()),
    )
    whole = audit_session(session)
    masked = drop_tool_outputs(session.messages)
    assert masked.archived
    session.messages = masked.history
    session.record_compaction("tools", masked.archived, None)
    assert audit_session(session) == whole
    # A summary in the middle of the second turn carries a copy of its message.
    summary = apply_summary(session.messages, slice(1, 13), "gist", carried=10)
    assert summary.history[1]["role"] == "user" and len(summary.history) == 3
    session.messages = summary.history
    session.record_compaction("summary", summary.archived, "gist")
    assert audit_session(session) == whole
    assert whole.timed_out == 1 and whole.turns == 2


@pytest.mark.parametrize(
    ("command", "seconds"),
    [
        ("sleep 5", 5),
        ("make && sleep 1.5; sleep 2m", 121.5),
        ("for i in 1 2; do sleep 10; done", 10),
        ("sleep 1 2s", 3),
        ("sleep .5; sleep 30 2>/dev/null", 30.5),
        ("sleep $N; ./sleep 9; sleep 10x; echo sleepy 5", 0),
        ("python -c 'import time; time.sleep(5)'", 0),
    ],
)
def test_literal_sleeps(command: str, seconds: float):
    assert literal_sleep_seconds(command) == seconds


@pytest.mark.parametrize("junk", [None, 5, "x", [], {"prompt_ms": -1}, {"prompt_ms": "1"}])
def test_malformed_metadata_is_ignored(junk: Any):
    session = _session({**_user(), "progress": junk}, _reply(("read_file", {}, None, "a")))
    session.messages[1]["progress"] = junk
    session.messages[1]["tool_runs"] = junk
    assert audit_session(session).time_ms["generation"] is None


@pytest.mark.parametrize("state", [None, 5, [], {}])
def test_a_malformed_call_state_is_ignored(state: Any):
    session = _session(_user(), _reply(("read_file", {}, {**_run(20), "state": state}, "a")))
    assert audit_session(session).time_ms["tools"] == 20
    assert session_tool_stats(session).total_ms == 20


def test_a_call_that_was_stopped_while_it_ran_counts_its_time():
    not_run = "Error: Tool not executed because the reply was stopped."
    ran = ("explore_codebase", {}, _run(5_000, "interrupted"), not_run)
    session = _session(_user(outcome="stopped", turn_ms=6_000), _reply(ran, **_model()))
    # Older sessions without clocks only say so in the result.
    old = _reply(("shell_execute", _shell("ls"), None, not_run))
    del old[0]["tool_runs"]
    session.messages += [_user(), *old]
    audit = audit_session(session)
    assert (audit.tool_calls, audit.time_ms["tools"]) == (1, 5_000)


# ── The command ─────────────────────────────────────────────────────────────────


def _invoke(tmp_path: Path, *args: str) -> Any:
    config = tmp_path / "config.toml"
    config.write_text(f'sessions_dir = "{tmp_path / "sessions"}"\n')
    return CliRunner().invoke(app, ["-c", str(config), "sessions", "audit", *args])


def _save(tmp_path: Path, session: Session) -> Path:
    save_session(tmp_path / "sessions", session)
    return next((tmp_path / "sessions").rglob(f"{session.id}.json"))


def test_report_for_one_session_reads_only_and_shows_no_content(tmp_path: Path):
    session = _session(
        _user(outcome="error", error="overflow", turn_ms=100_000),
        _reply(("shell_execute", _shell("sleep 60"), _run(61_000), SECRET), **_model()),
        _user(),
        _reply(),
    )
    path = _save(tmp_path, session)
    before = path.read_bytes()
    result = _invoke(tmp_path, session.id[:20])
    assert result.exit_code == 0, result.output
    text = " ".join(unstyle(result.output).split())
    assert "2: 1 error (overflow), 1 not recorded" in text
    assert "Sleeps in shell commands 1m 00s 60%" in text
    assert "1 of 2 requests" in text and "1 of 2 turns" in text
    assert "≥ 1m 40s" in text and "90 (90%)" in text
    assert SECRET not in text
    assert path.read_bytes() == before


def test_report_says_not_recorded_for_an_old_session(tmp_path: Path):
    session = _session(_user(), _reply())
    _save(tmp_path, session)
    text = " ".join(_invoke(tmp_path, session.id).output.split())
    for label in ("Generation", "Prompt processing", "Approvals", "Prompt tokens reused"):
        assert f"{label} not recorded" in text
    assert "not recorded: generation, prompt processing" in " ".join(
        _invoke(tmp_path).output.split()
    )


def test_list_and_json_cover_the_latest_sessions(tmp_path: Path):
    ids = []
    for day in (1, 2, 3):
        session = _session(_user(outcome="answered", turn_ms=1_000 * day), _reply(**_model()))
        session.updated_at = f"2026-01-0{day}T00:00:00"
        save_session(tmp_path / "sessions", session, touch=False)
        ids.append(session.id)
    result = _invoke(tmp_path, "--last", "2", "--json")
    rows = json.loads(result.output)
    assert [row["id"] for row in rows] == ids[:0:-1]
    assert rows[0]["active_ms"] == 3_000
    assert rows[0]["prompt_tokens"] == {"processed": 10, "reused": 90}
    assert rows[0]["turns"]["outcomes"] == {"answered": 1}
    assert SECRET not in result.output
    text = _invoke(tmp_path).output
    assert "3 latest sessions" in text and SECRET not in text
    assert json.loads(_invoke(tmp_path, ids[0], "--json").output)[0]["id"] == ids[0]


def test_unknown_and_missing_sessions(tmp_path: Path):
    result = _invoke(tmp_path, "nope")
    assert result.exit_code == 1 and "No saved session matches" in result.output
    result = _invoke(tmp_path)
    assert result.exit_code == 0 and "No saved sessions yet" in result.output
    assert json.loads(_invoke(tmp_path, "--json").output) == []


def test_list_tells_sessions_from_the_same_second_apart(tmp_path: Path):
    ids = ["20260101-000000-000001-aaaaaaaa", "20260101-000000-000002-bbbbbbbb"]
    for session_id in [*ids, "20260102-000000-000001-cccccccc"]:
        session = _session(_user(), _reply())
        session.id = session_id
        _save(tmp_path, session)
    text = _invoke(tmp_path).output
    assert all(session_id in text for session_id in ids)
    assert "20260102-000000 " in text
