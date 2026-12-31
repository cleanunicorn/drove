"""Drive the installed CLI through its pipes, including real tool worker threads."""

import asyncio
import json
import os
import re
import sys
import threading
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from drove.cli.main import app
from drove.sessions import find_session


def call(name, **args):
    return {
        "tool_calls": [
            {
                "id": "c1",
                "index": 0,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ]
    }


@pytest.fixture
def endpoint(tmp_path):
    replies = []
    requests = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/v1/models"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "data": [
                            {"id": m, "drove": {"chat": True, "context_length": 4096}}
                            for m in ("alpha", "beta")
                        ]
                    }
                ).encode()
            )

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if "tools" not in requests[-1]:  # Model restarted before the summary.
                self.send_header("X-Drove-Context-Length", "8192")
            self.end_headers()
            reply = replies.pop(0)
            # A list supplies explicit SSE events, including errors after a delta.
            if not isinstance(reply, list):
                reply = [
                    {
                        "choices": [{"delta": reply}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
                    }
                ]
            for chunk in reply:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        (tmp_path / "config.toml").write_text(
            f"listen_port = {server.server_port}\n"
            f'sessions_dir = "{tmp_path}/sessions"\ndefault_model = "beta"\n'
        )
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield replies, requests
        finally:
            server.shutdown()
            thread.join()


class Client:
    def __init__(self, proc):
        self.proc = proc
        self.updates = []
        self.permissions = []

    async def send(self, **msg):
        self.proc.stdin.write((json.dumps({"jsonrpc": "2.0", **msg}) + "\n").encode())
        await self.proc.stdin.drain()

    async def request(self, method, choice=None, **params):
        self.updates = []
        await self.send(id=42, method=method, params=params)
        while True:
            line = await asyncio.wait_for(self.proc.stdout.readline(), 20)
            assert line
            msg = json.loads(line)
            assert msg["jsonrpc"] == "2.0"
            if msg.get("method") == "session/update":
                self.updates.append(msg["params"]["update"])
            elif msg.get("method") == "session/request_permission":
                self.permissions.append(msg["params"])
                assert choice is not None
                outcome = (
                    {"outcome": "selected", "optionId": choice}
                    if choice != "cancel"
                    else {"outcome": "cancelled"}
                )
                await self.send(id=msg["id"], result={"outcome": outcome})
            else:
                assert msg["id"] == 42 and "result" in msg, msg
                return msg["result"]

    async def prompt(self, sid, choice=None):
        return await self.request(
            "session/prompt", choice, sessionId=sid, prompt=[{"type": "text", "text": "hello"}]
        )


@asynccontextmanager
async def agent(tmp_path, *flags):
    proc = await asyncio.create_subprocess_exec(
        str(Path(sys.executable).with_name("drove")),
        "-c",
        str(tmp_path / "config.toml"),
        "acp",
        *flags,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    client = Client(proc)
    try:
        init = await client.request("initialize", protocolVersion=1)
        assert init["protocolVersion"] == 1
        assert init["agentCapabilities"]["sessionCapabilities"]["resume"] == {}
        yield client
    finally:
        proc.stdin.close()
        try:
            assert await asyncio.wait_for(proc.wait(), 10) == 0
        except TimeoutError:
            proc.kill()
            await proc.wait()
            raise


async def test_stream_write_switch_restart_and_load(tmp_path, endpoint):
    replies, requests = endpoint
    replies.extend(
        [
            call("write_file", path="file", content="hello"),
            {"content": "draft"},
            {"reasoning_content": "think", "content": "done"},
            {"content": "again"},
        ]
    )
    async with agent(tmp_path) as c:
        new = await c.request("session/new", cwd=str(tmp_path), mcpServers=[])
        sid = new["sessionId"]
        assert new["models"]["currentModelId"] == "beta"
        await c.request("session/set_model", sessionId=sid, modelId="alpha")
        assert await c.prompt(sid, "once") == {"stopReason": "end_turn"}
        assert requests[0]["model"] == "alpha"
        assert requests[2]["messages"][-1]["content"].startswith("[Verification]")
        assert (tmp_path / "file").read_text() == "hello"
        assert [o["optionId"] for o in c.permissions[0]["options"]] == ["once", "deny"]
        assert c.permissions[0]["toolCall"]["content"][0]["newText"] == "hello"
        assert [u["status"] for u in c.updates if "status" in u] == [
            "pending",
            "in_progress",
            "completed",
        ]
        assert [u["sessionUpdate"] for u in c.updates[-3:]] == [
            "agent_thought_chunk",
            "agent_message_chunk",
            "usage_update",
        ]
        assert c.updates[-1] == {"sessionUpdate": "usage_update", "used": 15, "size": 4096}

    async with agent(tmp_path) as c:
        params = dict(cwd=str(tmp_path), sessionId=sid, mcpServers=[])
        resumed = await c.request("session/resume", **params)
        assert resumed["models"]["currentModelId"] == "alpha"
        assert [u["sessionUpdate"] for u in c.updates] == ["available_commands_update"]
        await c.prompt(sid)
        assert requests[-1]["messages"][-2]["content"] == "done"
        await c.request("session/close", sessionId=sid)
        await c.request("session/load", **params)
        assert c.updates[0]["sessionUpdate"] == "user_message_chunk"
        assert sum(u["sessionUpdate"] == "user_message_chunk" for u in c.updates) == 2
        assert any(u["sessionUpdate"] == "tool_call" for u in c.updates)


@pytest.mark.parametrize("choice", ["deny", "session", "always", "cancel", "once"])
async def test_permissions(tmp_path, endpoint, choice):
    replies, requests = endpoint
    for _ in range(2):
        replies.extend([call("shell_execute", command="echo permitted"), {"content": "ok"}])
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        response = await c.prompt(sid, choice)
        if choice == "cancel":
            assert response == {"stopReason": "cancelled"}
            assert len(requests) == 1
            return
        assert ("denied" in requests[-1]["messages"][-1]["content"]) == (choice == "deny")
        await c.prompt(sid, choice)
        assert len(c.permissions) == (1 if choice in ("session", "always") else 2)
        assert ("allowed_tools" in (tmp_path / "config.toml").read_text()) == (choice == "always")


async def test_paths_the_system_rejects(tmp_path, endpoint):
    replies, requests = endpoint
    paths = ["~\0", "~\ud83d", "~no-such-user/x"]
    for path in paths:
        replies.extend([call("read_file", path=path), {"content": "ok"}])
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        for path in paths:
            assert await c.prompt(sid, "once") == {"stopReason": "end_turn"}
            assert requests[-1]["messages"][-1]["content"].startswith("Error: ")


async def test_cancel_shell(tmp_path, endpoint):
    replies, _ = endpoint
    replies.append(call("shell_execute", command="echo started; touch marker; sleep 60"))
    async with agent(tmp_path, "--dangerously-skip-permissions") as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        task = asyncio.create_task(c.prompt(sid))
        async with asyncio.timeout(10):
            while not (tmp_path / "marker").exists():
                await asyncio.sleep(0.02)
        await c.send(method="session/cancel", params={"sessionId": sid})
        assert await task == {"stopReason": "cancelled"}
        messages = find_session(tmp_path / "sessions", sid).messages
        assert messages[-2]["stopped"]
        assert "started" in messages[-1]["content"] and "stopped" in messages[-1]["content"]


@pytest.mark.parametrize("cancel", [True, False])
async def test_background_commands_end_on_idle_cancel_or_exit(tmp_path, endpoint, cancel):
    replies, _ = endpoint
    replies += [
        call("shell_execute", command="echo $$ > pid; exec sleep 30", background=True),
        {"content": "started"},
    ]
    async with agent(tmp_path, "--dangerously-skip-permissions") as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        await c.prompt(sid)
        async with asyncio.timeout(10):
            path = tmp_path / "pid"
            while not path.exists() or not path.read_text().strip():
                await asyncio.sleep(0.02)
            pid = int(path.read_text())
            os.kill(pid, 0)
            if cancel:
                await c.send(method="session/cancel", params={"sessionId": sid})
                while True:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        break
                    await asyncio.sleep(0.02)
                replies.append({"content": "still here"})
                assert await c.prompt(sid) == {"stopReason": "end_turn"}
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def test_tool_preview_survives_resume_and_keeps_captured_output_in_acp(tmp_path, endpoint):
    replies, requests = endpoint
    log = tmp_path / "build.log"
    passing = "passed all checks for this build step\n" * 80
    log.write_text(passing + "unrelated detail\nFAILED build step\n" + passing)
    replies.extend([call("read_file", path=log.name), {"content": "checking"}])
    async with agent(tmp_path, "--plan") as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        await c.prompt(sid)
        assert any(t["function"]["name"] == "read_tool_output" for t in requests[0]["tools"])
        captured = next(u["rawOutput"] for u in c.updates if "rawOutput" in u)
        assert "FAILED build step" in captured and "unrelated detail" in captured
        preview = requests[-1]["messages"][-1]["content"]
        assert "FAILED" not in preview and "unrelated detail" not in preview
        handle = re.search(r"output_id=([a-f0-9]+)", preview)[1]
        await c.request("session/close", sessionId=sid)

        # A query operates on the original capture, even if the underlying file changed.
        log.write_text("new version")
        await c.request("session/resume", sessionId=sid, cwd=str(tmp_path))
        replies.extend(
            [call("read_tool_output", output_id=handle, query="FAILED"), {"content": "done"}]
        )
        await c.prompt(sid)
        assert not c.permissions
        assert next(u["kind"] for u in c.updates if "kind" in u) == "read"
        assert "FAILED build step" in requests[-1]["messages"][-1]["content"]
        assert "unrelated detail" not in json.dumps(requests)


async def test_mcp(tmp_path, endpoint):
    replies, requests = endpoint
    script = tmp_path / "server.py"
    script.write_text("""from mcp.server.fastmcp import FastMCP
server=FastMCP("test")
@server.tool()
def echo(word:str)->str:
    return word.upper()
server.run()
""")
    servers = [
        dict(name=name, command=sys.executable, args=[str(script)], env=[])
        for name in ("bb-bridge", "other")
    ]
    replies.extend(
        [
            call("mcp__bb-bridge__echo", word="first"),
            call("mcp__other__echo", word="next"),
            {"content": "done"},
        ]
    )
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path), mcpServers=servers))["sessionId"]
        await c.prompt(sid, "session")
        assert len(c.permissions) == 1
        assert "other" in c.permissions[0]["toolCall"]["title"]
        assert "always" not in [o["optionId"] for o in c.permissions[0]["options"]]
        assert requests[0]["tools"][-1]["function"]["name"] == "mcp__other__echo"
        assert requests[1]["messages"][-1]["content"] == "FIRST"
        assert requests[2]["messages"][-1]["content"] == "NEXT"
        replies.extend([call("mcp__bb-bridge__echo", word="blocked"), {"content": "done"}])
        await slash(c, sid, "/plan on")
        await c.prompt(sid)
        assert not any(t["function"]["name"].startswith("mcp__") for t in requests[3]["tools"])
        assert "Plan mode is active" in requests[4]["messages"][-1]["content"]
        blocked = {"shell_execute", "edit_file", "write_file"}
        assert not blocked & {t["function"]["name"] for t in requests[3]["tools"]}
        await slash(c, sid, "/plan off")
        replies.append({"content": "ready"})
        await c.prompt(sid)
        assert blocked | {"mcp__other__echo"} <= {
            t["function"]["name"] for t in requests[5]["tools"]
        }
        await c.request("session/close", sessionId=sid)


def test_bb_merge_remove(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("")
    other = {"id": "other", "command": "example"}
    agents = [other]
    with patch("drove.cli.integrate.subprocess.run") as run:
        for flags in ([], ["--remove"]):
            run.return_value.stdout = json.dumps({"values": {"customAgents": json.dumps(agents)}})
            result = CliRunner().invoke(app, ["-c", str(cfg), "integrate", "bb", *flags])
            assert result.exit_code == 0, result.output
            command = run.call_args.args[0]
            assert command[:-1] == ["bb", "plugin", "config", "provider-acp", "set", "customAgents"]
            agents = json.loads(command[-1])
            assert agents[0] == other
            if not flags:
                assert agents[1]["supportsManualCompaction"] is True
                assert agents[1]["permissionCli"]["workspaceWrite"] == ["--accept-edits"]
                assert agents[1]["permissionCli"]["insertAfterArgs"] == 1
        assert agents == [other]


async def test_resource_image_and_refusal(tmp_path, endpoint):
    replies, requests = endpoint
    replies.extend([{"refusal": "No."}, {"content": "next"}])
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        result = await c.request(
            "session/prompt",
            sessionId=sid,
            prompt=[
                {"type": "resource", "resource": {"uri": "file:///note", "text": "context"}},
                {"type": "image", "mimeType": "image/png", "data": "iVBORw0KGgo="},
            ],
        )
        assert result == {"stopReason": "refusal"}
        content = requests[0]["messages"][-1]["content"]
        assert "context" in content[0]["text"]
        assert content[1]["image_url"]["url"] == "data:image/png;base64,iVBORw0KGgo="
        await c.request("session/close", sessionId=sid)
        await c.request("session/resume", cwd=str(tmp_path), sessionId=sid)
        assert await c.prompt(sid) == {"stopReason": "end_turn"}
        assert requests[1]["messages"][1]["content"] == content


def test_bb_rejects_malformed_config(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("")
    with patch("drove.cli.integrate.subprocess.run") as run:
        run.return_value.stdout = json.dumps({"values": {"customAgents": "invalid"}})
        result = CliRunner().invoke(app, ["-c", str(cfg), "integrate", "bb"])
        assert result.exit_code == 1
        run.assert_called_once()


async def slash(c, sid, text):
    response = await c.request(
        "session/prompt", sessionId=sid, prompt=[{"type": "text", "text": text}]
    )
    assert response == {"stopReason": "end_turn"}
    return "".join(
        u["content"]["text"] for u in c.updates if u["sessionUpdate"] == "agent_message_chunk"
    )


def advertised(c):
    update = next(u for u in c.updates if u["sessionUpdate"] == "available_commands_update")
    return {entry["name"] for entry in update["availableCommands"]}


async def test_local_commands_first_prompt_and_resume(tmp_path, endpoint):
    replies, requests = endpoint
    replies.extend([{"content": "answer"}] * 2)
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        names = advertised(c)
        assert {"help", "info", "compact", "autocompact", "thinking", "effort", "skills"} <= names
        header = "<system_instructions>\nbb instructions\n</system_instructions>"
        await c.request(
            "session/prompt",
            sessionId=sid,
            prompt=[{"type": "text", "text": header}, {"type": "text", "text": "/info"}],
        )
        assert "beta" in c.updates[-1]["content"]["text"]
        assert "/compact" in await slash(c, sid, "/help")
        assert "85%" in await slash(c, sid, "/autocompact")
        assert "Use /autocompact" in await slash(c, sid, "/autocompact 110%")
        assert "75%" in await slash(c, sid, "/autocompact 75%")
        assert "off" in await slash(c, sid, "/autocompact off")
        assert "beta" in await slash(c, sid, "/status")
        assert "/compact" in await slash(c, sid, "/h")
        assert "demo" in await slash(c, sid, "/rename demo")
        assert "approvals enabled" in await slash(c, sid, "/permissions")
        assert "Unknown command" in await slash(c, sid, "/not-a-command")
        assert not requests
        await slash(c, sid, "//info")
        system, user = requests[0]["messages"]
        assert system["role"] == "system" and "# Coding guidelines" in system["content"]
        assert user == {"role": "user", "content": header + "\n/info"}
        await slash(c, sid, "/?")  # not a command name, so it reaches the model
        assert requests[1]["messages"][-1] == {"role": "user", "content": "/?"}
        assert "15 of 4096" in await slash(c, sid, "/info")
        assert find_session(tmp_path / "sessions", sid).name == "demo"
        await c.request("session/close", sessionId=sid)
        await c.request("session/load", sessionId=sid, cwd=str(tmp_path))
        assert advertised(c) == names
        assert "off (threshold 75%)" in await slash(c, sid, "/autocompact")


async def test_reasoning_is_per_model_and_persisted(tmp_path, endpoint):
    replies, requests = endpoint
    replies.extend([{"reasoning_content": "think", "content": "ok"}] * 4)
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        assert "Use /effort" in await slash(c, sid, "/effort impossible")
        await slash(c, sid, "/effort high")
        await slash(c, sid, "/thinking hide")
        await c.prompt(sid)
        assert requests[-1]["reasoning_effort"] == "high"
        assert not any(u["sessionUpdate"] == "agent_thought_chunk" for u in c.updates)
        await slash(c, sid, "/thinking off")
        await c.prompt(sid)
        assert requests[-1]["chat_template_kwargs"] == {"enable_thinking": False}
        assert "reasoning_effort" not in requests[-1]
        await c.request("session/set_model", sessionId=sid, modelId="alpha")
        await c.prompt(sid)
        assert "chat_template_kwargs" not in requests[-1]
        assert "reasoning_effort" not in requests[-1]
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        assert "off" in await slash(c, sid, "/thinking")
        await slash(c, sid, "/thinking on")
        await c.prompt(sid)
        assert requests[-1]["reasoning_effort"] == "high"


async def test_compact_success_failure_and_auto(tmp_path, endpoint):
    replies, requests = endpoint
    replies.extend(
        [
            {"content": "original"},
            {"content": ""},
            {"content": "summary one"},
            {"content": "next"},
            {"content": "summary two"},
        ]
    )
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        assert "Nothing" in await slash(c, sid, "/compact")
        await c.prompt(sid)
        assert "empty summary" in await slash(c, sid, "/compact")
        assert c.updates[1]["status"] == "failed"
        assert not find_session(tmp_path / "sessions", sid).compactions
        assert "Compacted 2" in await slash(c, sid, "/compact")
        start, end = c.updates[:2]
        assert start["status"] == "in_progress" and end["status"] == "completed"
        assert start["compactionId"] == end["compactionId"]
        assert "tools" not in requests[-1]
        assert "original" in requests[-1]["messages"][-1]["content"]
        assert "unknown of 8192" in await slash(c, sid, "/info")
        saved = find_session(tmp_path / "sessions", sid)
        assert saved.messages[0]["summary"] == "summary one"
        assert saved.compactions[0]["messages"][-1]["content"] == "original"
        await slash(c, sid, "/autocompact 0.1%")
        await c.prompt(sid)
        assert "summary one" in requests[-2]["messages"][0]["content"]
        assert find_session(tmp_path / "sessions", sid).messages[0]["summary"] == "summary two"


async def test_compact_tools_locally(tmp_path, endpoint):
    replies, requests = endpoint
    (tmp_path / "file").write_text("data" * 150)
    replies.extend([call("read_file", path="file")] * 3 + [{"content": "done"}])
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        await c.prompt(sid)
        assert "Dropped 1" in await slash(c, sid, "/compact tools")
        assert len(requests) == 4
        saved = find_session(tmp_path / "sessions", sid)
        assert saved.compactions[0]["kind"] == "tools"
        assert "data" * 100 in saved.compactions[0]["messages"][0]["content"]


@pytest.mark.parametrize(
    ("summary", "new_turn"),
    [
        pytest.param({"content": ""}, False, id="empty"),
        pytest.param(
            [{"choices": [{"delta": {"content": "fragment"}}]}, {"type": "error"}],
            True,
            id="interrupted-on-new-turn",
        ),
    ],
)
async def test_acp_overflow_falls_back_without_saving_partial_reply(
    tmp_path, endpoint, summary, new_turn
):
    from drove.compaction import TOOL_OUTPUT_DROPPED

    replies, requests = endpoint
    for i in range(3):
        (tmp_path / f"note-{i}").write_text(f"note {i} " * 100)
        replies.append(call("read_file", path=f"note-{i}"))
    if new_turn:
        replies.append({"content": "Read the notes."})
    replies.extend(
        [
            [
                {"choices": [{"delta": {"content": "partial", "reasoning_content": "old"}}]},
                {"error": {"type": "server_error", "message": "Context size has been exceeded."}},
            ],
            summary,
            {"content": "done"},
        ]
    )
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        if new_turn:
            assert await c.prompt(sid) == {"stopReason": "end_turn"}
        assert await c.prompt(sid) == {"stopReason": "end_turn"}
        assert len(requests) == (7 if new_turn else 6) and "tools" not in requests[-2]
        results = [m["content"] for m in requests[-1]["messages"] if m["role"] == "tool"]
        assert results[0] == TOOL_OUTPUT_DROPPED
        assert "note 1" in results[1] and "note 2" in results[2]
        saved = find_session(tmp_path / "sessions", sid)
        [record] = saved.compactions
        assert record["kind"] == "tools" and "note 0" in record["messages"][0]["content"]
        assert record["history_length"] == len(saved.messages) - 1
        assert saved.messages[-1]["content"] == "done"
        assert "thinking" not in saved.messages[-1]


async def test_custom_commands_and_project_trust(tmp_path, endpoint):
    (tmp_path / ".git").mkdir()
    replies, requests = endpoint
    replies.extend([{"content": "ok"}] * 3)
    commands = tmp_path / "commands"
    commands.mkdir()
    (commands / "review.md").write_text("Review $ARGUMENTS")
    (commands / "title.md").write_text("Suggest a title")
    (commands / "info.md").write_text("shadow")
    project = tmp_path / ".drove" / "commands"
    project.mkdir(parents=True)
    (project / "project.md").write_text("/thinking off")
    (project / "review.md").write_text("shadow")
    skill = tmp_path / ".agents" / "skills" / "checks"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: checks\ndescription: Check code\n---\nRun tests.")
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        assert {"review", "title"} <= advertised(c)
        assert not {"checks", "project"} & advertised(c)
        assert "/skills project" in await slash(c, sid, "/skills")
        assert "beta" in await slash(c, sid, "/info")
        assert "Check code" in await slash(c, sid, "/skills project")
        assert {"checks", "project", "title"} <= advertised(c)
        assert not requests
        await slash(c, sid, "/review this")
        assert requests[-1]["messages"][-1]["content"] == "Review this"
        await slash(c, sid, "/checks now")
        assert str(skill / "SKILL.md") in requests[-1]["messages"][-1]["content"]
        await slash(c, sid, "/project")
        assert requests[-1]["messages"][-1]["content"] == "/thinking off"
        assert "chat_template_kwargs" not in requests[-1]
        assert requests[0]["messages"][0]["role"] == "system"
        assert "checks: Check code" in requests[0]["messages"][0]["content"]


async def test_acp_plan_slash_command_blocks_writes_until_disabled(tmp_path, endpoint):
    replies, requests = endpoint
    replies.extend(
        [
            call(
                "todo_write",
                todos=[
                    {"content": "Inspect workspace", "status": "completed"},
                    {"content": "Draft complete implementation steps", "status": "in_progress"},
                ],
            ),
            call("write_file", path="out.txt", content="hello"),
            {"content": "Planned without writing."},
            call("write_file", path="out.txt", content="hello"),
            {"content": "Wrote file."},
        ]
    )
    async with agent(tmp_path, "--accept-edits") as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        assert "plan" in advertised(c)
        assert "No active plan yet." in await slash(c, sid, "/plan")
        assert "Plan mode is on" in await slash(c, sid, "/plan on")
        await c.prompt(sid)
        assert not (tmp_path / "out.txt").exists()
        assert "Plan mode is active" in requests[2]["messages"][-1]["content"]
        plan_view = await slash(c, sid, "/plan")
        assert "1/2 completed" in plan_view
        assert "Draft complete implementation steps" in plan_view
        assert "Plan mode: on (read-only)" in plan_view
        assert "Plan mode is off" in await slash(c, sid, "/plan off")
        await c.prompt(sid)
        assert (tmp_path / "out.txt").read_text() == "hello"


async def test_acp_stops_a_repeat_loop_and_resets_the_guard_on_next_prompt(tmp_path, endpoint):
    replies, requests = endpoint
    replies.extend(call("list_files") for _ in range(7))
    replies.append({"content": "Recovered"})
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(tmp_path)))["sessionId"]
        assert await c.prompt(sid) == {"stopReason": "end_turn"}
        assert len(requests) == 6
        assert any(
            "blocked repeat" in update["content"]["text"]
            for update in c.updates
            if update["sessionUpdate"] == "agent_message_chunk"
        )
        await c.prompt(sid)
        assert "Loop detected" not in requests[-1]["messages"][-1]["content"]
        assert not replies


async def test_acp_shell_edit_requests_verification(tmp_path, endpoint):
    replies, requests = endpoint
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    replies.extend(
        [
            call("shell_execute", command="echo edited > note.txt"),
            {"content": "Finished"},
            {"content": "Unchecked"},
        ]
    )
    async with agent(tmp_path) as c:
        sid = (await c.request("session/new", cwd=str(workspace)))["sessionId"]
        assert await c.prompt(sid, "once") == {"stopReason": "end_turn"}
        assert (workspace / "note.txt").read_text() == "edited\n"
        assert len(requests) == 3
        assert requests[-1]["messages"][-1]["content"].startswith("[Verification]")


async def test_acp_reports_an_unresolved_check_once_after_the_reply(
    tmp_path, endpoint, monkeypatch
):
    path = os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"]))
    monkeypatch.setenv("PATH", path)  # Some systems have no bare `python`.
    replies, requests = endpoint
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "test_bad.py").write_text("raise SystemExit(1)\n")
    (workspace / "test_good.py").write_text("")
    replies.extend(
        [
            call("write_file", path="app.py", content="x = 1\n"),
            call("shell_execute", command="python test_bad.py"),
            call("shell_execute", command="python test_good.py"),
            {"content": "Finished"},
            {"content": "Still failing"},
        ]
    )
    async with agent(tmp_path, "--dangerously-skip-permissions") as c:
        sid = (await c.request("session/new", cwd=str(workspace)))["sessionId"]
        assert await c.prompt(sid) == {"stopReason": "end_turn"}
        assert not replies
        reminder = requests[-1]["messages"][-1]["content"]
        assert "- failed: python test_bad.py" in reminder and "test_good" not in reminder
        text = "".join(
            update["content"]["text"]
            for update in c.updates
            if update["sessionUpdate"] == "agent_message_chunk"
        )
        assert text.count("Unresolved checks:") == 1
        assert text.endswith("Still failing\n\nUnresolved checks: 1 failed, 0 inconclusive.")


def test_acp_tool_emits_diffs_for_multi_edit(tmp_path: Path) -> None:
    from drove.acp import _tool

    args = json.dumps(
        {
            "path": "a.py",
            "edits": [
                {"old_string": "x = 1", "new_string": "x = 2"},
                {"old_string": "y = 3", "new_string": "y = 4"},
            ],
        }
    )
    info = _tool(tmp_path, "c1", "edit_file", args)
    assert info["content"] == [
        {"type": "diff", "path": str(tmp_path / "a.py"), "oldText": "x = 1", "newText": "x = 2"},
        {"type": "diff", "path": str(tmp_path / "a.py"), "oldText": "y = 3", "newText": "y = 4"},
    ]


def test_acp_shell_title_names_its_directory(tmp_path: Path) -> None:
    from drove.acp import _tool

    args = json.dumps({"command": "rm -rf build", "workdir": "/etc"})
    title = _tool(tmp_path, "c1", "shell_execute", args)["title"]
    assert title == "shell_execute rm -rf build (in /etc)"


async def test_overlapping_calls_are_tracked_until_each_ends(tmp_path):
    from types import SimpleNamespace

    from drove import acp

    [cls] = [c for c in vars(acp).values() if isinstance(c, type) and "replay" in vars(c)]
    session = object.__new__(cls)
    updates = []

    async def update(kind, /, **fields):
        updates.append((kind, fields))

    session.pending = {}
    session.update = update
    session.agent = SimpleNamespace(run=SimpleNamespace(cwd=tmp_path))
    for id in ("a", "b", "c"):
        await session.event("tool_start", id=id, name="read_file", arguments='{"path":"f"}')
    await session.event("tool_end", id="b", name="read_file", status="done", output="ok")
    # A cancelled prompt closes exactly these.
    assert list(session.pending) == ["a", "c"]
    assert updates[-1][1]["toolCallId"] == "b"
