"""Conversation permissions: policy, editor transactions, wiring and lifecycle."""

import asyncio
import json
import tomllib
from unittest.mock import AsyncMock

import httpx
import pytest

from drove import tools
from drove.agent_loop import run_explore_subagent
from drove.chat_models import ChatModel
from drove.permissions import (
    CATEGORY_LABELS,
    TOOL_LABELS,
    Permissions,
    PermissionsModal,
    access_summary,
    make_rule,
)
from drove.sessions import new_session
from drove.tool_policy import (
    READ_TOOLS,
    Grant,
    PolicyContext,
    decide,
    parse_grants,
    read_roots,
    tool_access,
)
from drove.tools import ToolContext, ToolFailure, execute_tool
from drove.tui import ChatTurn, GoChat
from tests.chat_helpers import answer, idle, notes, open_dialog, shutdown_chat, submit


def app_for(tmp_path, remote=False, config=None) -> GoChat:
    return GoChat(
        "https://remote.test" if remote else "http://localhost:8080", "m", tmp_path, config
    )


def test_editor_scopes(tmp_path):
    assert make_rule("read_file", "sub", tmp_path).directory == str(tmp_path / "sub")
    assert make_rule("write_file", "sub", tmp_path).directory == str(tmp_path / "sub")
    shell = make_rule("shell_execute", "  git status  ", tmp_path)
    assert shell == Grant("shell_execute", directory=str(tmp_path), command="git status")
    assert make_rule("fetch_url", "https://EXAMPLE.com", tmp_path, True) == Grant(
        "fetch_url", origin="https://example.com:443", internal=True
    )
    for tool, scope in [("bad", "x"), ("read_file", " "), ("fetch_url", "ftp://x")]:
        with pytest.raises(ValueError):
            make_rule(tool, scope, tmp_path)


@pytest.mark.parametrize("suffix", ["", " ", "; echo danger", " $(echo danger)", "\necho danger"])
def test_shell_exact_command_and_cwd(tmp_path, suffix):
    rule = make_rule("shell_execute", "git status", tmp_path)
    ctx = PolicyContext(tmp_path, False, frozenset({rule}), managed=True)
    for background in [True, False]:
        args = json.dumps(
            {"command": "git status" + suffix, "background": background, "timeout": 99}
        )
        assert decide("shell_execute", args, ctx).prompt == bool(suffix.strip())
        assert decide(
            "shell_execute",
            args,
            PolicyContext(tmp_path / "other", False, ctx.grants, managed=True),
        ).prompt
        # Config grants remain the old contract for write_file (editor-only), but shell_execute
        # grants from PR #172 are persistent and can be saved.
        parsed = parse_grants([rule.token(), make_rule("write_file", "sub", tmp_path).token()])
        assert len(parsed) == 1  # shell grant parsed, write_file rejected
        assert list(parsed)[0].tool == "shell_execute"


def test_write_directory_and_symlink_scope(tmp_path):
    allowed = tmp_path / "out"
    allowed.mkdir()
    rule = make_rule("write_file", "out", tmp_path)
    ctx = PolicyContext(tmp_path, False, frozenset({rule}), managed=True)
    assert not decide("write_file", '{"path":"out/a"}', ctx).prompt
    assert decide("write_file", '{"path":"out-other/a"}', ctx).prompt
    assert decide("write_file", '{"path":"out/../a"}', ctx).prompt
    link = allowed / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    assert decide("write_file", '{"path":"out/link/a"}', ctx).prompt
    # Execution checks again, even if a symlink changed since authorization.
    result = execute_tool(
        "write_file",
        '{"path":"out/link/nested/a","content":"x"}',
        context=ToolContext(cwd=tmp_path, write_roots=(allowed,)),
    )
    assert isinstance(result, ToolFailure)
    assert not (tmp_path / "nested").exists()
    assert "Successfully" in execute_tool(
        "write_file",
        '{"path":"out/nested/a","content":"x"}',
        context=ToolContext(cwd=tmp_path, write_roots=(allowed,)),
    )


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize(
    "tool,args",
    [
        ("read_file", '{"path":"/outside/a"}'),
        ("list_files", '{"path":"/outside"}'),
        ("search_files", '{"path":"/outside"}'),
        ("write_file", '{"path":"a","content":"x"}'),
        ("shell_execute", '{"command":"anything"}'),
        ("fetch_url", '{"url":"http://127.0.0.1"}'),
    ],
)
def test_allow_all_and_disable_restores_policy(tmp_path, remote, tool, args):
    chat = app_for(tmp_path, remote)
    before = chat._policy_context()
    chat._allow_all = True
    assert not decide(tool, args, chat._policy_context()).prompt
    chat._allow_all = False
    assert chat._policy_context() == before
    assert decide(tool, args, before).prompt


async def test_command_discovery_dispatch_help_cancel(tmp_path, monkeypatch):
    chat = app_for(tmp_path)
    send = AsyncMock()
    monkeypatch.setattr(chat, "_start_turn", send)
    try:
        await chat.start()
        await idle(chat)
        first = chat.frame()
        assert "/permissions" in chat._COMMANDS
        assert "/permissions" in {cmd["Name"] for cmd in first["Commands"]}
        await submit(chat, "/help")
        assert "/permissions" in notes(chat)[-1]
        before = chat._policy_context()
        dialog = await open_dialog(chat, "/permissions", "permissions")
        assert isinstance(chat.dialogs[-1].dialog.screen, PermissionsModal)
        await answer(chat, dialog, "")
        assert not chat.dialogs
        assert chat._policy_context() == before
        send.assert_not_called()
    finally:
        await shutdown_chat(chat)


async def test_modal_rule_crud_and_apply(tmp_path):
    chat = app_for(tmp_path)
    try:
        await chat.start()
        await idle(chat)
        dialog = await open_dialog(chat, "/permissions", "permissions")
        assert dialog["Value"] == "rules"
        assert dialog["Rows"] == []
        assert chat._conversation_rules is None

        shell_status = json.dumps(
            {"tool": "shell_execute", "scope": "git status", "internal": False}
        )
        await answer(chat, dialog, "apply", "rules", shell_status)
        assert not chat.dialogs
        assert chat._policy_context().grants == frozenset(
            {make_rule("shell_execute", "git status", chat._cwd)}
        )

        dialog = await open_dialog(chat, "/permissions", "permissions")
        assert len(dialog["Rows"]) == 1
        assert dialog["Rows"][0]["Key"] == "shell_execute"
        assert dialog["Rows"][0]["Group"] == "git status"
        shell_diff = json.dumps({"tool": "shell_execute", "scope": "git diff", "internal": False})
        await answer(chat, dialog, "apply", "rules", shell_diff)
        assert chat._policy_context().grants == frozenset(
            {make_rule("shell_execute", "git diff", chat._cwd)}
        )

        dialog = await open_dialog(chat, "/permissions", "permissions")
        await answer(chat, dialog, "apply", "rules")
        assert chat._policy_context().grants == frozenset()

        dialog = await open_dialog(chat, "/permissions", "permissions")
        write_rule = json.dumps({"tool": "write_file", "scope": str(tmp_path), "internal": False})
        frame = await answer(chat, dialog, "apply", "all", write_rule)
        assert chat._allow_all
        assert len(chat._policy_context().grants) == 1
        assert "Allow all" in frame["Status"]
        assert frame["Pane"]["allow_all"] is True
    finally:
        await shutdown_chat(chat)


async def test_permissions_edited_during_a_reply_apply_to_the_waiting_call(tmp_path, monkeypatch):
    chat = app_for(tmp_path)
    ask = AsyncMock(return_value="deny-once")
    monkeypatch.setattr(chat, "_ask_approval", ask)
    try:
        await chat.start()
        await idle(chat)
        chat.is_generating = True
        chat._enqueue("later")
        dialog = await open_dialog(chat, "/permissions", "permissions")
        # Both would prompt over the editor; they wait for its answer instead.
        shell = asyncio.create_task(
            chat._tool_allowed("shell_execute", json.dumps({"command": "make test"}))
        )
        fetch = asyncio.create_task(
            chat._approve_origin(ChatTurn(chat._session, [], ""), "https://example.com:443", False)
        )
        await asyncio.sleep(0.05)
        assert not shell.done() and not fetch.done()
        assert "waiting" in chat.frame()["Dialog"]["Hint"]
        new = [
            json.dumps({"tool": "shell_execute", "scope": "make test", "internal": False}),
            json.dumps({"tool": "fetch_url", "scope": "https://example.com", "internal": False}),
        ]
        await chat.handle(
            {"Kind": "answer", "ID": dialog["ID"], "Value": "apply", "Values": ["rules", *new]}
        )
        assert await asyncio.wait_for(shell, 2) and await asyncio.wait_for(fetch, 2)
        ask.assert_not_awaited()

        # Cancelling the editor leaves the rules alone, so the call asks as usual.
        dialog = await open_dialog(chat, "/permissions", "permissions")
        other = asyncio.create_task(
            chat._tool_allowed("shell_execute", json.dumps({"command": "rm x"}))
        )
        await asyncio.sleep(0.05)
        await chat.handle({"Kind": "answer", "ID": dialog["ID"], "Value": ""})
        assert not await asyncio.wait_for(other, 2)
        ask.assert_awaited_once()
    finally:
        chat.is_generating = False
        await shutdown_chat(chat)


async def test_model_switch_keeps_queued_messages_for_the_new_model(tmp_path, monkeypatch):
    chat = app_for(tmp_path)
    monkeypatch.setattr(
        "drove.tui.fetch_models_async",
        AsyncMock(return_value=[ChatModel("m"), ChatModel("other")]),
    )
    try:
        await chat.start()
        await idle(chat)
        chat._enqueue("later")
        chat._queue_paused = True
        dialog = await open_dialog(chat, "/model", "model")
        await answer(chat, dialog, "other")
        assert chat._model == "other"
        assert [p.text for p in chat._queue] == ["later"]
        dialog = await open_dialog(chat, "/model", "model")
        frame = await answer(chat, dialog, "m", "new")
        assert not chat._queue
        assert [e["Value"] for e in frame["Events"] if e["Kind"] == "draft"] == ["later"]
    finally:
        await shutdown_chat(chat)


async def test_allow_all_default_can_be_turned_off_for_one_conversation(tmp_path):
    chat = GoChat("http://localhost:8080", "m", tmp_path, None, allow_all=True)
    try:
        await chat.start()
        await idle(chat)
        assert chat.frame()["Pane"]["allow_all"]
        assert await chat._tool_allowed("shell_execute", json.dumps({"command": "ls"}))
        dialog = await open_dialog(chat, "/permissions", "permissions")
        assert dialog["Value"] == "all"
        await answer(chat, dialog, "apply", "rules")
        assert not chat._policy_context().allow_all
        await submit(chat, "/new")
        assert chat._policy_context().allow_all
    finally:
        await shutdown_chat(chat)


@pytest.mark.parametrize("command", ["/new", "/clear", "load"])
async def test_permissions_reset_on_session_change(tmp_path, command):
    chat = app_for(tmp_path)
    try:
        await chat.start()
        await idle(chat)
        chat._allow_all = True
        chat._conversation_rules = frozenset({make_rule("shell_execute", "git status", chat._cwd)})
        chat._call_grant = make_rule("write_file", "out", chat._cwd)
        if command == "load":
            await chat._load_session(new_session("m", endpoint=chat._endpoint))
        else:
            await submit(chat, command)
        assert not chat._allow_all and chat._conversation_rules is None and chat._call_grant is None
    finally:
        await shutdown_chat(chat)


async def test_rules_removal_cancel_and_later_dialog_grants(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    saved = Grant("fetch_url", origin="https://example.com:443")
    config.write_text("allowed_tools = " + json.dumps([saved.token()]))
    before = config.read_bytes()
    chat = app_for(tmp_path, config=config)
    try:
        await chat.start()
        await idle(chat)
        await chat._dispatch_command("/permissions")
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "permissions"
        assert "saved default" in dialog["Rows"][0]["Label"]
        await answer(chat, dialog, "")
        assert saved in chat._policy_context().grants

        await chat._dispatch_command("/permissions")
        dialog = chat.frame()["Dialog"]
        assert dialog is not None and dialog["Kind"] == "permissions"
        await answer(chat, dialog, "apply", "rules")
        assert saved not in chat._policy_context().grants

        monkeypatch.setattr(chat, "_ask_approval", AsyncMock(return_value="allow-session"))
        assert await chat._tool_allowed("fetch_url", '{"url":"https://other.test"}')
        assert Grant("fetch_url", origin="https://other.test:443") in chat._policy_context().grants
        assert config.read_bytes() == before
        await chat._dispatch_command("/new")
        assert saved in chat._policy_context().grants
    finally:
        await shutdown_chat(chat)


async def test_origin_bypass_and_disabled_restores_prompt(tmp_path, monkeypatch):
    chat = app_for(tmp_path)
    try:
        confirm = AsyncMock(return_value=False)
        monkeypatch.setattr(chat, "_confirm", confirm)
        turn = ChatTurn(chat._session, [], "x")
        chat._allow_all = True
        assert await chat._approve_origin(turn, "http://127.0.0.1:80", True)
        confirm.assert_not_called()
        chat._allow_all = False
        assert not await chat._approve_origin(turn, "http://127.0.0.1:80", True)
        confirm.assert_awaited_once()
    finally:
        await shutdown_chat(chat)


@pytest.mark.parametrize(("allow_all", "access"), [(True, "ask"), (False, "allow")])
async def test_redirect_follows_the_web_pages_setting(tmp_path, monkeypatch, allow_all, access):
    chat = app_for(tmp_path)
    try:
        chat._allow_all, chat._access = allow_all, {"fetch_url": access}
        confirm = AsyncMock(return_value="deny-once")
        monkeypatch.setattr(chat, "_ask_approval", confirm)
        turn = ChatTurn(chat._session, [], "")
        allowed = await chat._approve_origin(turn, "http://127.0.0.1:80", True)
        assert allowed == (access == "allow")
        assert confirm.await_count == (access == "ask")
    finally:
        await shutdown_chat(chat)


async def test_approved_read_runs_when_only_reads_ask(tmp_path, monkeypatch):
    chat = app_for(tmp_path)
    try:
        (tmp_path / "outside.txt").write_text("content")
        (tmp_path / "work").mkdir()
        chat._cwd = tmp_path / "work"
        chat._allow_all, chat._access = True, {"read_files": "ask"}
        monkeypatch.setattr(chat, "_ask_approval", AsyncMock(return_value="allow-once"))
        turn = ChatTurn(chat._session, [], "")
        read = json.dumps({"path": str(tmp_path / "outside.txt")})
        assert isinstance(await chat._run_tool(turn, "read_file", read), ToolFailure)
        assert await chat._tool_allowed("read_file", read)
        assert "content" in await chat._run_tool(turn, "read_file", read, grant=chat._call_grant)
    finally:
        await shutdown_chat(chat)


async def test_allow_all_execution_redirect_private_and_read_limits(tmp_path, monkeypatch):
    chat = app_for(tmp_path, remote=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("line\n" * 300)
    requested = []

    def handle(request):
        requested.append(request)
        if request.headers["host"] == "example.com":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/private"})
        return httpx.Response(200, text="private response")

    monkeypatch.setattr(tools, "_resolve", lambda host, port: ["93.184.216.34"])
    monkeypatch.setattr(tools, "_fetch_transport", httpx.MockTransport(handle))
    confirm = AsyncMock(return_value=False)
    monkeypatch.setattr(chat, "_confirm", confirm)
    try:
        turn = ChatTurn(chat._session, [], "x")
        chat._allow_all = True
        assert await chat._tool_allowed("read_file", json.dumps({"path": str(outside)}))
        result = await chat._run_tool(turn, "read_file", json.dumps({"path": str(outside)}))
        assert result.count("line\n") == 200 and "start_line=201" in result
        assert await chat._tool_allowed("fetch_url", '{"url":"https://example.com"}')
        assert (
            await chat._run_tool(turn, "fetch_url", '{"url":"https://example.com"}')
            == "private response"
        )
        assert len(requested) == 2 and requested[-1].url.host == "127.0.0.1"
        # Bypass is only approval: URL credentials are still invalid.
        assert isinstance(
            await chat._run_tool(turn, "fetch_url", '{"url":"http://u:p@example.com"}'),
            ToolFailure,
        )
        confirm.assert_not_called()
        chat._allow_all = False
        chat._conversation_rules = frozenset({Grant("fetch_url", origin="https://example.com:443")})
        requested.clear()
        assert isinstance(
            await chat._run_tool(turn, "fetch_url", '{"url":"https://example.com"}'),
            ToolFailure,
        )
        assert len(requested) == 1
        confirm.assert_awaited_once()
    finally:
        await shutdown_chat(chat)


async def test_remote_rules_are_labelled_inactive_and_editor_opens_during_generation(tmp_path):
    chat = app_for(tmp_path, remote=True)
    rule = make_rule("read_file", str(tmp_path), chat._cwd)
    try:
        await chat.start()
        await idle(chat)
        chat._apply_permissions(Permissions(frozenset({rule}), False))
        assert decide(
            "read_file", json.dumps({"path": str(tmp_path / "a")}), chat._policy_context()
        ).prompt
        dialog = await open_dialog(chat, "/permissions", "permissions")
        assert "inactive: remote reads always ask" in dialog["Rows"][0]["Label"]
        assert {row["ID"] for row in dialog["Settings"] if row["NoRules"]} == {
            *("read_files", *READ_TOOLS, "terminal")
        }
        await answer(chat, dialog, "")
        chat.is_generating = True
        await chat._dispatch_command("/permissions")
        assert [type(p.dialog.screen) for p in chat.dialogs] == [PermissionsModal]
        chat.is_generating = False
    finally:
        chat.is_generating = False
        await shutdown_chat(chat)


async def test_model_switch_resets_and_session_save_does_not_persist_permissions(
    tmp_path, monkeypatch
):
    from drove.sessions import load_session

    chat = app_for(tmp_path)
    try:
        await chat.start()
        await idle(chat)
        chat._apply_permissions(
            Permissions(frozenset({make_rule("shell_execute", "git status", chat._cwd)}), True)
        )
        await submit(chat, "/save")
        # A conversation file contains history, not permission state.
        session = load_session(next(tmp_path.rglob("*.json")))
        assert not hasattr(session, "allow_all")
        monkeypatch.setattr(
            "drove.tui.fetch_models_async",
            AsyncMock(return_value=[ChatModel("m"), ChatModel("other")]),
        )
        dialog = await open_dialog(chat, "/model", "model")
        await answer(chat, dialog, "other")
        assert chat._model == "other"
        assert not chat._allow_all and chat._conversation_rules is None
    finally:
        await shutdown_chat(chat)


async def test_allow_always_still_joins_editor_override(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text("")
    chat = app_for(tmp_path, config=config)
    try:
        chat._apply_permissions(Permissions(frozenset(), False))
        monkeypatch.setattr(chat, "_ask_approval", AsyncMock(return_value="allow-always"))
        assert await chat._tool_allowed("fetch_url", '{"url":"https://example.com"}')
        grant = Grant("fetch_url", origin="https://example.com:443")
        assert grant in chat._policy_context().grants
        assert grant in chat._configured_grants()
    finally:
        await shutdown_chat(chat)


async def test_permissions_dialog_keeps_existing_rule_and_rejects_invalid_apply(tmp_path):
    chat = app_for(tmp_path)
    rule = make_rule("shell_execute", "git status", chat._cwd)
    a_file = tmp_path / "not-a-dir.txt"
    a_file.write_text("x")
    try:
        await chat.start()
        await idle(chat)
        chat._apply_permissions(Permissions(frozenset({rule}), False))
        dialog = await open_dialog(chat, "/permissions", "permissions")
        keep = json.dumps({"id": dialog["Rows"][0]["ID"]})
        frame = await answer(chat, dialog, "apply", "all", keep)
        assert frame["Dialog"] is None
        assert chat._allow_all and chat._policy_context().grants == frozenset({rule})

        dialog = await open_dialog(chat, "/permissions", "permissions")
        for bad in [
            "{",
            json.dumps({"id": "99"}),
            json.dumps({"tool": "fetch_url", "scope": "ftp://bad", "internal": False}),
            json.dumps({"tool": "write_file", "scope": str(a_file), "internal": False}),
        ]:
            still_open = await answer(chat, dialog, "apply", "rules", keep, bad)
            assert still_open["Dialog"] is not None
            assert still_open["Dialog"]["Kind"] == "permissions"
            assert still_open["Dialog"]["Hint"]
            assert chat._allow_all and chat._policy_context().grants == frozenset({rule})
        await answer(chat, dialog, "")
        assert not chat.dialogs
        assert chat._allow_all and chat._policy_context().grants == frozenset({rule})
    finally:
        await shutdown_chat(chat)


@pytest.mark.parametrize(
    ("allow_all", "access", "asks"),
    [
        (False, {}, True),
        (True, {}, False),
        (True, {"edit_files": "ask"}, True),
        (True, {"edit_files": "ask", "write_file": "allow"}, False),
        (False, {"edit_files": "allow"}, False),
        (False, {"edit_files": "allow", "write_file": "ask"}, True),
        (False, {"edit_files": "allow", "write_file": "default"}, False),
        (False, {"read_files": "allow", "shell_execute": "allow"}, True),
    ],
)
def test_the_closest_setting_wins(tmp_path, allow_all, access, asks):
    ctx = PolicyContext(tmp_path, False, allow_all=allow_all, access=access)
    assert decide("write_file", '{"path":"a","content":"x"}', ctx).prompt == asks


@pytest.mark.parametrize(
    ("tool", "access", "expected"),
    [
        ("terminal", {"shell_execute": "ask"}, "ask"),
        ("terminal", {"shell_execute": "ask", "terminal": "once"}, "once"),
        ("terminal", {"shell_execute": "allow"}, "default"),
        ("explore_codebase", {"read_file": "ask"}, "ask"),
        ("search_files", {"read_file": "ask", "read_files": "allow"}, "ask"),
        ("search_files", {"read_file": "ask", "search_files": "allow"}, "allow"),
        ("list_files", {"read_file": "ask"}, "default"),
        ("read_file", {"search_files": "ask"}, "default"),
        ("explore_codebase", {"search_files": "ask", "read_files": "allow"}, "ask"),
        ("explore_codebase", {"list_files": "ask", "explore_codebase": "allow"}, "allow"),
        ("read_file", {"explore_codebase": "ask"}, "default"),
    ],
)
def test_ask_covers_other_tools_that_do_the_same(tmp_path, tool, access, expected):
    for allow_all in (False, True):
        ctx = PolicyContext(tmp_path, False, allow_all=allow_all, access=access)
        inherited = "allow" if allow_all else "default"
        assert tool_access(tool, ctx) == (inherited if expected == "default" else expected)
    named = access_summary(True, access)
    assert (TOOL_LABELS | CATEGORY_LABELS)[tool] in named or expected in ("allow", "default")


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("key", ["read_file", "read_files", "explore_codebase"])
async def test_approved_exploration_stays_in_the_approved_directory(tmp_path, key, skip):
    (tmp_path / "docs").mkdir()
    chat = GoChat(
        "http://localhost:8080",
        "m",
        tmp_path,
        None,
        tool_permissions={key: "ask"},
        skip_permissions=skip,
    )
    chat._cwd = tmp_path
    try:
        arguments = json.dumps({"question": "Where?", "path": "docs"})
        approved = decide(
            "explore_codebase", arguments, PolicyContext(tmp_path, False, access={key: "ask"})
        )
        assert approved.prompt
        roots = read_roots("explore_codebase", chat._policy_context(), approved.grant)
        # Without approvals there is nothing to limit.
        assert tmp_path / "docs" in roots and (tmp_path in roots) == skip
        assert read_roots("explore_codebase", PolicyContext(tmp_path, False), None) == (tmp_path,)

        (tmp_path / "secret.txt").write_text("private-token")
        requests = []

        async def stream(**request):
            requests.append(json.dumps(request["messages"]))
            if len(requests) == 1:
                read = {"name": "read_file", "arguments": '{"path": "secret.txt"}'}
                yield {"kind": "tool_call", "index": 0, "id": "c1", **read}
            else:
                yield {"kind": "content", "chunk": "done"}

        context = ToolContext(cwd=tmp_path, read_roots=roots)
        await run_explore_subagent(
            arguments, context, base_url="http://localhost:8080", model="m", stream=stream
        )
        assert ("always pass a path inside it" in requests[0]) != skip
        assert ("private-token" in requests[1]) == skip
    finally:
        await shutdown_chat(chat)


def test_ask_covers_calls_that_never_ask_but_not_rules(tmp_path):
    notes = tmp_path / "notes"
    ask = dict.fromkeys(["read_files", "edit_files", "shell_execute", "fetch_url"], "ask")
    grants = frozenset(
        {
            make_rule("read_file", "notes", tmp_path),
            make_rule("write_file", "notes", tmp_path),
            make_rule("shell_execute", "git status", tmp_path),
            make_rule("fetch_url", "https://example.com", tmp_path),
        }
    )
    ctx = PolicyContext(
        tmp_path, False, grants, True, True, accept_edits=True, skill_roots=(notes,), access=ask
    )
    for tool, asking, covered in [
        ("read_file", {"path": "a"}, {"path": "notes/a"}),
        ("write_file", {"path": "a", "content": ""}, {"path": "notes/a", "content": ""}),
        ("shell_execute", {"command": "git diff"}, {"command": "git status"}),
        ("fetch_url", {"url": "https://other.test"}, {"url": "https://example.com/a"}),
    ]:
        assert decide(tool, json.dumps(asking), ctx).prompt, tool
        assert not decide(tool, json.dumps(covered), ctx).prompt, tool
    # The approval offers to remember the directory.
    decision = decide("list_files", "{}", ctx)
    assert decision.grant == Grant("list_files", directory=str(tmp_path))
    assert decision.scoped_choices


async def test_allowed_category_reads_anywhere_and_others_keep_their_limits(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    chat = app_for(tmp_path, remote=True)
    chat._cwd = tmp_path / "work"
    chat._access = {"read_files": "allow", "list_files": "ask"}
    turn = ChatTurn(chat._session, [], "x")
    read = json.dumps({"path": str(outside)})
    try:
        assert await chat._tool_allowed("read_file", read)
        assert "secret" in await chat._run_tool(turn, "read_file", read)
        listing = json.dumps({"path": str(tmp_path)})
        assert decide("list_files", listing, chat._policy_context()).prompt
        assert isinstance(await chat._run_tool(turn, "list_files", listing), ToolFailure)
    finally:
        await shutdown_chat(chat)


async def test_window_sets_categories_and_tools_until_the_next_conversation(tmp_path):
    chat = app_for(tmp_path)
    try:
        await chat.start()
        await idle(chat)
        dialog = await open_dialog(chat, "/permissions", "permissions")
        settings = {row["ID"]: row for row in dialog["Settings"]}
        assert settings["write_file"]["Parent"] == "edit_files"
        assert settings["terminal"]["AsksWith"] == ["shell_execute"]
        assert "read_file" in settings["explore_codebase"]["AsksWith"]
        assert settings["read_file"]["AsksWith"] == []
        assert settings["search_files"]["AsksWith"] == ["read_file"]
        assert [key for key, row in settings.items() if row["NoRules"]] == ["terminal"]
        assert [c["ID"] for c in settings["terminal"]["Choices"]] == [
            "default",
            "allow",
            "once",
            "ask",
        ]
        assert {row["Value"] for row in settings.values()} == {"default"}
        for bad in ['{"write_file":"once"}', '{"todo_write":"ask"}', '{"write_file":1}', "[]"]:
            frame = await answer(chat, dialog, "apply", "all", f'{{"access":{bad}}}')
            assert frame["Dialog"]["Hint"] and not chat._allow_all
        chosen = {"write_file": "ask", "terminal": "once", "read_files": "default"}
        frame = await answer(chat, dialog, "apply", "all", json.dumps({"access": chosen}))
        assert chat._access == {"write_file": "ask", "terminal": "once"}
        assert "Allow all tools except Write file, Interactive shell · this" in frame["Status"]
        assert frame["Pane"]["allow_all"] and frame["Pane"]["allow_limits"]

        # A client that does not send these settings must not turn them off.
        dialog = await open_dialog(chat, "/permissions", "permissions")
        frame = await answer(chat, dialog, "apply", "rules")
        assert chat._access == {"write_file": "ask", "terminal": "once"}
        assert "Allow" not in frame["Status"]

        dialog = await open_dialog(chat, "/permissions", "permissions")
        allow = json.dumps({"access": {"fetch_url": "allow", "edit_files": "allow"}})
        frame = await answer(chat, dialog, "apply", "rules", allow)
        assert "Allow Edit files, Web pages · this conversation" in frame["Status"]
        await submit(chat, "/new")
        assert chat._access == {}
    finally:
        await shutdown_chat(chat)


async def test_window_saves_defaults_for_new_conversations(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text("listen_port = 7000\n")
    chat = app_for(tmp_path, config=config)
    try:
        await chat.start()
        await idle(chat)
        dialog = await open_dialog(chat, "/permissions", "permissions")
        values = ["all", json.dumps({"access": {"terminal": "ask"}})]
        await answer(chat, dialog, "save", *values)
        saved = tomllib.loads(config.read_text())
        assert saved == {
            "listen_port": 7000,
            "chat_permissions": "allow-all",
            "chat_tool_permissions": {"terminal": "ask"},
        }
        await submit(chat, "/new")
        assert chat._allow_all and chat._access == {"terminal": "ask"}

        def fail(*args):
            raise OSError("read-only")

        monkeypatch.setattr("drove.tui.app.save_chat_permissions", fail)
        dialog = await open_dialog(chat, "/permissions", "permissions")
        await answer(chat, dialog, "save", "rules", '{"access":{}}')
        assert not chat._allow_all and "could not be saved" in chat._warnings[-1]
        assert tomllib.loads(config.read_text()) == saved
    finally:
        await shutdown_chat(chat)


@pytest.mark.parametrize("removed", [False, True])
async def test_saving_defaults_says_that_rule_changes_are_not_saved(tmp_path, monkeypatch, removed):
    config = tmp_path / "config.toml"
    rule = make_rule("read_file", ".", tmp_path)
    config.write_text(f"allowed_tools = [{json.dumps(rule.token())}]\n")
    chat = app_for(tmp_path, config=config)
    toasts = []
    monkeypatch.setattr(chat, "notify", toasts.append)
    try:
        dialog = await open_dialog(chat, "/permissions", "permissions")
        kept = [] if removed else [json.dumps({"id": dialog["Rows"][0]["ID"]})]
        await answer(chat, dialog, "save", "rules", *kept)
        assert toasts[-1].startswith("Saved as the default for new conversations")
        assert ("Rule changes" in toasts[-1]) == removed
    finally:
        await shutdown_chat(chat)


@pytest.mark.parametrize(
    ("options", "access", "shown", "hidden", "edits"),
    [
        ({"accept_edits": True}, {}, "Accept edits", "Allow", "on (workspace)"),
        ({"accept_edits": True}, {"edit_files": "ask"}, "", "Accept edits", "off"),
        (
            {"accept_edits": True},
            {"edit_files": "allow"},
            "Allow Edit files",
            "Accept edits",
            "on (everywhere)",
        ),
        ({"accept_edits": True}, {"write_file": "ask"}, "Accept edits", "Allow", "on (workspace)"),
        ({"skip_permissions": True}, {"terminal": "allow"}, "", "Allow", "on (everywhere)"),
    ],
)
async def test_status_line_names_only_settings_in_force(
    tmp_path, options, access, shown, hidden, edits
):
    chat = GoChat("http://localhost:8080", "m", tmp_path, None, tool_permissions=access, **options)
    try:
        status = chat.frame()["Status"]
        assert shown in status and hidden not in status
        assert f"Accept edits: {edits}\n" in chat._details_text()
    finally:
        await shutdown_chat(chat)


async def test_allow_all_is_offered_only_where_it_would_help(tmp_path, monkeypatch):
    chat = app_for(tmp_path)
    ask = AsyncMock(return_value="allow-once")
    monkeypatch.setattr(chat, "_ask_approval", ask)
    try:
        for access, offered in [({}, True), ({"shell_execute": "ask"}, False)]:
            chat._access = access
            assert await chat._tool_allowed("shell_execute", '{"command":"ls"}')
            assert ask.await_args.args[0]._allow_all is offered
    finally:
        await shutdown_chat(chat)
