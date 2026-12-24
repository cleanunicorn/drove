"""Wire-level dialog tests. Rendering and keyboard behavior live in go/chat."""

import json

import pytest

from drove.chat_models import ChatModel
from drove.model_picker import ModelPicker
from drove.permissions import PermissionsModal, make_rule
from drove.sessions import list_sessions, new_session, save_session
from drove.tui.approval import InlineToolApproval, ProjectContextPrompt, UpdatePrompt
from drove.tui.go_dialogs import DialogAdapter
from drove.tui.modals import (
    ChatDetails,
    DiffViewer,
    HistorySearch,
    LegacySessionConfirmation,
    RenameSession,
    SessionPicker,
    ThemePicker,
)
from drove.update_check import UpdateInfo


def action(key="", *values, kind="answer"):
    return {"ID": "active", "Kind": kind, "Value": key, "Values": list(values)}


async def test_only_live_approval_can_authorize_an_offered_choice():
    prompt = InlineToolApproval(
        "shell_execute",
        '{"command":"ls","timeout":22}',
        reason="Needs review",
        destination="Output goes to the model",
        per_call=True,
    )
    adapter = DialogAdapter(prompt, "active")
    data = adapter.data
    assert data["Inline"] and "shell_execute" in data["Title"] and "ls" in data["Title"]
    assert "Needs review" in data["Body"] and "timeout 22s" in data["Body"]
    assert {row["Key"] for row in data["Rows"]} == {"g", "y", "n"}
    assert await adapter.handle({**action("allow-once"), "ID": "expired"}) == (False, None)
    assert await adapter.handle(action("allow-always")) == (False, None)
    assert await adapter.handle(action("allow-session")) == (False, None)
    assert await adapter.handle(action()) == (True, "deny-once")
    assert await adapter.handle(action("allow-once")) == (False, None)


async def test_approving_a_long_command_says_that_it_can_outlast_the_call():
    prompt = InlineToolApproval(
        "shell_execute", '{"command":"make","timeout":300}', destination="here"
    )
    body = DialogAdapter(prompt, "active").data["Body"]
    assert "timeout 300s · moves to the background after 60s" in body


async def test_scoped_approval_includes_diff_and_scope():
    prompt = InlineToolApproval(
        "write_file", '{"path":"f"}', scope="directory", diff=("+1", "+[literal]")
    )
    adapter = DialogAdapter(prompt, "active")
    assert "+[literal]" in adapter.data["Body"] and "directory" in adapter.data["Body"]
    assert await adapter.handle(action("allow-session")) == (True, "allow-session")


@pytest.mark.parametrize(
    ("screen", "kind", "result"),
    [
        (LegacySessionConfirmation("https://example.com"), "legacy", False),
        (ProjectContextPrompt(["AGENTS.md"], 1500), "project", "skip-once"),
        (UpdatePrompt(UpdateInfo("0.1", "0.2")), "update", "later"),
        (DiffViewer("Changes", "+word"), "diff", None),
        (RenameSession("previous"), "rename", None),
        (ThemePicker(["a", "b"], "a"), "theme", None),
    ],
)
async def test_escape_rejects_all_prompts(screen, kind, result):
    adapter = DialogAdapter(screen, "active")
    assert json.loads(json.dumps(adapter.data))["Kind"] == kind
    assert await adapter.handle(action()) == (True, result)


async def test_dynamic_details_and_history_preserve_literal_multiline_text():
    value = "[red]foo"
    details = DialogAdapter(ChatDetails(lambda: value), "active")
    assert details.data["Body"] == value
    value = "new\ninfo"
    assert details.data["Body"] == value
    plan_mode = False
    plan_dialog = DialogAdapter(
        ChatDetails(lambda: "Plan body", title="Plan", plan_view=True, plan_mode=lambda: plan_mode),
        "plan-id",
    )
    assert plan_dialog.data["Kind"] == "details"
    assert plan_dialog.data["PlanView"] is True
    assert plan_dialog.data["Value"] == "off"
    plan_mode = True
    assert plan_dialog.data["Value"] == "on"
    history = DialogAdapter(HistorySearch(["first", value]), "active")
    assert history.data["Rows"][0]["Label"] == value
    assert await history.handle(action("0")) == (True, value)


async def test_model_picker_distinguishes_startup_and_switching():
    models = [ChatModel("cold"), ChatModel("warm", loaded=True)]
    startup = ModelPicker(models)
    adapter = DialogAdapter(startup, "active")
    assert adapter.data["Rows"][1]["Selected"]
    assert await adapter.handle(action("invented")) == (False, None)
    assert await adapter.handle(action("warm", "new")) == (True, "warm")
    assert not startup.start_new
    switch = ModelPicker(models, "cold")
    adapter = DialogAdapter(switch, "active")
    assert adapter.data["Rows"][0]["Selected"]
    assert await adapter.handle(action("warm", "new")) == (True, "warm")
    assert switch.start_new


async def test_permission_draft_is_all_or_nothing(tmp_path):
    rule = make_rule("read_file", ".", tmp_path)
    modal = PermissionsModal(frozenset({rule}), False, tmp_path, remote=True)
    adapter = DialogAdapter(modal, "active")
    assert "remote reads always ask" in adapter.data["Rows"][0]["Label"]
    keep = json.dumps({"id": "0"})
    invalid = json.dumps({"tool": "fetch_url", "scope": "bad", "internal": True})
    missing_home = json.dumps(
        {"tool": "read_file", "scope": "~drove-nonexistent-user/notes", "internal": False}
    )
    for value in ["{", '{"id":"42"}', invalid, missing_home]:
        assert await adapter.handle(action("apply", "all", keep, value)) == (False, None)
        assert adapter.data["Hint"]
        assert modal.rules == [rule] and not modal._allow_all
    new = json.dumps({"tool": "shell_execute", "scope": "echo hi", "internal": False})
    expected = frozenset({rule, make_rule("shell_execute", "echo hi", tmp_path)})
    assert await adapter.handle(action("apply", "all", keep, new)) == (True, (expected, True))


async def test_session_picker_guards_active_and_stale_rows_and_preserves_rename(tmp_path):
    active = new_session("provider/test", cwd=tmp_path)
    previous = new_session("provider/test", cwd=tmp_path / "subdir")
    for session in (active, previous):
        save_session(tmp_path, session)
    picker = SessionPicker(
        [previous, active],
        current_model=active.model,
        sessions_dir=tmp_path,
        active_session_id=active.id,
        cwd=str(tmp_path),
    )
    adapter = DialogAdapter(picker, "active")
    old, opened = adapter.data["Rows"]
    assert old["Disabled"] is False and not old["Selected"]
    assert opened["Disabled"] and opened["Selected"]
    assert await adapter.handle(action("1", kind="session-delete")) == (False, None)
    assert adapter.data["Hint"]
    assert len(list_sessions(tmp_path, active.model)) == 2
    assert await adapter.handle(action("1", "bad\nname", kind="session-rename")) == (False, None)
    assert adapter.data["Hint"] and not picker.renamed
    before = active.updated_at
    assert await adapter.handle(action("1", "Name", kind="session-rename")) == (False, None)
    assert picker.renamed == {(active.model, active.id): "Name"}
    assert await adapter.handle(action("0", kind="session-delete")) == (False, None)
    assert await adapter.handle(action("0")) == (False, None)
    assert adapter.data["Rows"][0]["ID"] == "1"
    assert await adapter.handle(action("1")) == (True, active)
    (saved,) = list_sessions(tmp_path, active.model)
    assert saved.name == "Name" and saved.updated_at == before
