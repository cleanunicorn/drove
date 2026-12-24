"""ACP v1 over stdio. bb also uses the legacy session/set_model method."""

import asyncio
import base64
import json
import logging
from importlib.metadata import version
from pathlib import Path
from typing import Any

from acp import schema
from acp.connection import Connection
from acp.exceptions import RequestError
from acp.stdio import stdio_streams

from drove.acp_commands import SlashCommands
from drove.acp_mcp import McpTools
from drove.agent_loop import AgentLoop, AgentRun, Approval, Call
from drove.chat_images import (
    MAX_IMAGE_BYTES,
    ImageAttachment,
    content_text,
    sniff_image,
    user_content,
)
from drove.chat_models import fetch_models_async
from drove.compaction import past_threshold
from drove.config import Config, add_allowed_tool, load_config
from drove.sessions import find_session, relocate_session
from drove.tool_policy import Decision, join_tool_path, parse_grants
from drove.tools import (
    _Refused,
    parse_edit_specs,
    stop_background_tasks,
)
from drove.tui.previews import _context_used
from drove.tui.stream import ContextOverflowError, _chat_error

type Json = dict[str, Any]
_KINDS = {
    "read_file": "read",
    "list_files": "search",
    "search_files": "search",
    "explore_codebase": "search",
    "write_file": "edit",
    "edit_file": "edit",
    "shell_execute": "execute",
    "fetch_url": "fetch",
    "todo_write": "other",
}


def _text(text: str) -> Json:
    return {"type": "text", "text": text}


def _tool(cwd: Path, id: str, name: str, arguments: str) -> Json:
    try:
        args = json.loads(arguments)
    except ValueError:
        args = arguments
    info: Json = {
        "toolCallId": id,
        "title": name,
        "kind": _KINDS.get(name, "other"),
        "rawInput": args,
        "status": "pending",
    }
    if isinstance(args, dict):
        path = args.get("path")
        if isinstance(path, str) and path:
            try:
                path = str(join_tool_path(path, cwd))
            except RuntimeError:
                return info
            info["locations"] = [{"path": path}]
            if name == "write_file" and isinstance(args.get("content"), str):
                info["content"] = [{"type": "diff", "path": path, "newText": args["content"]}]
            elif name == "edit_file":
                try:
                    specs = parse_edit_specs(args)
                except _Refused:
                    specs = []
                if specs:
                    info["content"] = [
                        {"type": "diff", "path": path, "oldText": old, "newText": new}
                        for old, new, _ in specs
                    ]
        detail = args.get("command") or args.get("question") or path or args.get("url")
        if isinstance(detail, str):
            info["title"] = f"{name} {detail}"
            workdir = args.get("workdir")
            if name == "shell_execute" and isinstance(workdir, str) and workdir.strip():
                info["title"] += f" (in {workdir})"
    return info


class Conversation:
    def __init__(
        self,
        conn: Connection,
        run: AgentRun,
        path: Path,
        models: dict[str, int | None],
        config: Config,
    ) -> None:
        self.conn = conn
        self.path = path
        self.models = models
        self.tools = McpTools()
        self.agent = AgentLoop(run, self, approve=self.approve, external=self.tools)
        self.agent.context_length = models[run.model]
        self.pending_instructions = ""
        self.id = self.agent.session.id
        self.commands = SlashCommands(self, config)
        self.active: asyncio.Task[Any] | None = None
        # Tool calls without a result yet, by ID. Read-only calls can overlap.
        self.pending: dict[str, Json] = {}
        self.conn_closed = False

    def progress(self, message: str) -> None:
        logging.debug("%s", message)

    def note(self, message: str) -> None:
        logging.warning("%s", message)

    async def update(self, kind: str, /, **fields: Any) -> None:
        if self.conn_closed:
            return
        await self.conn.send_notification(
            "session/update", {"sessionId": self.id, "update": {"sessionUpdate": kind, **fields}}
        )

    async def event(self, kind: str, **data: Any) -> None:
        if kind == "thinking" and not self.commands.show_thinking:
            return
        if kind in ("text", "thinking", "user"):
            chunk = {
                "text": "agent_message_chunk",
                "thinking": "agent_thought_chunk",
                "user": "user_message_chunk",
            }[kind]
            await self.update(chunk, content=_text(data["delta"]))
        elif kind == "compaction":
            await self.update(
                "agent_thought_chunk", content=_text(f"Compacted {data['messages']} messages.")
            )
        elif kind == "resend":
            # A client cannot take back text it was sent, so say in the text that it is void.
            await self.update(
                "agent_message_chunk" if data["discard"] else "agent_thought_chunk",
                content=_text(
                    f"\n\n[{data['reason']} The reply starts over.]\n\n"
                    if data["discard"]
                    else data["reason"]
                ),
            )
        elif kind == "usage":
            used = _context_used(data)
            if used is not None and self.agent.context_length:
                await self.update("usage_update", used=used, size=self.agent.context_length)
        elif kind == "tool_start":
            tool = self.pending[data["id"]] = _tool(self.agent.run.cwd, **data)
            await self.update("tool_call", **tool)
        elif kind == "tool_running":
            await self.update("tool_call_update", toolCallId=data["id"], status="in_progress")
        elif kind == "tool_end":
            output = data.get("output", data["status"])
            self.pending.pop(data["id"], None)
            await self.update(
                "tool_call_update",
                toolCallId=data["id"],
                status="completed" if data["status"] == "done" else "failed",
                rawOutput=output,
                content=[{"type": "content", "content": _text(output)}],
            )

    async def approve(self, call: Call, decision: Decision) -> Approval:
        options = [{"optionId": "once", "kind": "allow_once", "name": "Allow once"}]
        grant = decision.grant
        if decision.scoped_choices and grant:
            scope = grant.directory or grant.origin or grant.tool
            options.append(
                {
                    "optionId": "session",
                    "kind": "allow_always",
                    "name": f"Allow for this session ({scope})",
                }
            )
            if self.tools.server(call["name"]) is None:
                options.append(
                    {
                        "optionId": "always",
                        "kind": "allow_always",
                        "name": f"Always allow ({scope})",
                    }
                )
        options.append({"optionId": "deny", "kind": "reject_once", "name": "Deny once"})
        tool = dict(self.pending[call["id"]])
        if decision.reason:
            tool["title"] += f" — {decision.reason}"
        response = await self.conn.send_request(
            "session/request_permission",
            {"sessionId": self.id, "toolCall": tool, "options": options},
        )
        outcome = schema.RequestPermissionResponse.model_validate(response).outcome
        if isinstance(outcome, schema.DeniedOutcome):
            raise asyncio.CancelledError
        choice = outcome.option_id
        if choice not in {o["optionId"] for o in options}:
            return "deny"
        if choice == "always" and grant:
            add_allowed_tool(grant.token(), self.path)
            return "always"
        if choice == "session":
            return "session"
        return "once" if choice == "once" else "deny"

    def content(self, request: schema.PromptRequest) -> str | list[dict[str, str]]:
        texts = [self.pending_instructions] if self.pending_instructions else []
        images = []
        for block in request.prompt:
            if isinstance(block, schema.TextContentBlock):
                texts.append(block.text)
            elif isinstance(block, schema.ImageContentBlock):
                data = base64.b64decode(block.data, validate=True)
                ext = sniff_image(data)
                if not ext or len(data) > MAX_IMAGE_BYTES:
                    raise ValueError("Invalid or oversized image")
                images.append(ImageAttachment(f"image.{ext}", ext, data))
            elif isinstance(block, schema.EmbeddedResourceContentBlock) and isinstance(
                block.resource, schema.TextResourceContents
            ):
                texts.append(f"{block.resource.uri}\n{block.resource.text}")
            elif isinstance(block, schema.ResourceContentBlock):
                texts.append(block.uri)
            else:
                raise ValueError("Unsupported prompt block")
        self.agent.session.assets.update({image.asset: image.data for image in images})
        return user_content("\n".join(texts), images)

    async def prompt(self, request: schema.PromptRequest) -> Json:
        self.active = asyncio.current_task()
        try:
            blocks = request.prompt
            # bb sends instructions once, before the first prompt. A local
            # command must leave them available for the first model turn.
            if (
                len(blocks) > 1
                and isinstance(blocks[0], schema.TextContentBlock)
                and blocks[0].text.startswith("<system_instructions>\n")
                and blocks[0].text.endswith("\n</system_instructions>")
            ):
                self.pending_instructions = blocks[0].text
                blocks = blocks[1:]
            # Embedded resources and expanded commands cannot invoke local commands.
            if len(blocks) == 1 and isinstance(blocks[0], schema.TextContentBlock):
                dispatched = await self.commands.dispatch(blocks[0].text)
                if dispatched is None:
                    return {"stopReason": "end_turn"}
                blocks = [schema.TextContentBlock(text=dispatched)]
            content = self.content(request.model_copy(update={"prompt": blocks}))
            self.pending_instructions = ""
            await self.agent.prompt(content)
            run = self.agent.run
            if (
                self.agent.stop_reason == "end_turn"
                and run.auto_compact
                and not self.agent.compact_failed
                and not await self.agent.try_mask()
                and past_threshold(
                    _context_used(self.agent.last_usage),
                    0,
                    self.agent.context_length,
                    run.auto_compact_threshold,
                )
            ):
                await self.commands.compact()
            return {"stopReason": self.agent.stop_reason}
        except asyncio.CancelledError:
            stop_background_tasks(self.id)
            for call_id in list(self.pending):
                await self.event("tool_end", id=call_id, status="cancelled")
            return {"stopReason": "cancelled"}
        except ContextOverflowError:
            return {"stopReason": "max_tokens"}
        except Exception as exc:
            raise RequestError(-32603, _chat_error(exc, self.agent.run.base_url)) from exc
        finally:
            self.active = None
            self.pending.clear()
            self.agent.save()

    async def replay(self) -> None:
        for msg in self.agent.history:
            if msg.get("automated_check"):
                continue
            role = msg["role"]
            if role == "tool":
                output = msg.get("content") or ""
                await self.event(
                    "tool_end",
                    id=msg["tool_call_id"],
                    output=output,
                    status="failed" if output.startswith("Error:") else "done",
                )
            elif role in ("assistant", "user"):
                if msg.get("thinking"):
                    await self.event("thinking", delta=msg["thinking"])
                if msg.get("content"):
                    await self.event(
                        "user" if role == "user" else "text", delta=content_text(msg["content"])
                    )
                for call in msg.get("tool_calls", []):
                    function = call.get("function", {})
                    await self.event(
                        "tool_start",
                        id=call.get("id", ""),
                        name=function.get("name", ""),
                        arguments=function.get("arguments", ""),
                    )


class Server:
    def __init__(
        self, path: Path, skip: bool, *, accept_edits: bool = False, plan_mode: bool = False
    ) -> None:
        self.path = path
        self.skip = skip
        self.accept_edits = accept_edits
        self.plan_mode = plan_mode
        self.sessions: dict[str, Conversation] = {}
        self.opening: set[str] = set()
        self.conn: Connection

    async def open(self, method: str, params: Json) -> Json:
        config = load_config(self.path)
        cwd = Path(params["cwd"])
        if not cwd.is_absolute() or not cwd.is_dir():
            raise ValueError("Expected an absolute working directory")
        cwd = cwd.resolve()
        servers = [schema.McpServerStdio.model_validate(s) for s in params.get("mcpServers", [])]
        host = "127.0.0.1" if config.listen_host == "0.0.0.0" else config.listen_host
        url = f"http://{host}:{config.listen_port}"
        models = {m.id: m.context_length for m in await fetch_models_async(url, None)}
        if not models:
            raise ValueError("No chat models available")
        saved = None
        model = config.default_model if config.default_model in models else next(iter(models))
        if method != "session/new":
            sid = params["sessionId"]
            saved = find_session(config.sessions_dir, sid)
            if saved.id != sid or (saved.cwd and Path(saved.cwd).resolve() != cwd):
                raise ValueError("Session id or working directory mismatch")
            if sid in self.sessions or sid in self.opening:
                raise ValueError("Session is already open")
            model = saved.model
            if model not in models:
                raise ValueError(f"Model unavailable: {model}")
        run = AgentRun(
            url,
            model,
            "",
            config.sessions_dir,
            cwd=cwd,
            resume_session=saved,
            grants=parse_grants(config.allowed_tools),
            skip_permissions=self.skip,
            accept_edits=self.accept_edits,
            plan_mode=self.plan_mode,
            ruff_check=config.chat_ruff_check,
            command_groups=tuple(config.chat_command_groups.get(str(cwd), ())),
            snapshots_dir=config.snapshots_dir if config.snapshots else None,
            auto_compact=config.tui_auto_compact,
            auto_compact_threshold=config.tui_auto_compact_threshold,
        )
        chat = Conversation(self.conn, run, self.path, models, config)
        result: Json = {
            "models": {
                "currentModelId": model,
                "availableModels": [{"modelId": m, "name": m} for m in models],
            }
        }
        self.opening.add(chat.id)
        try:
            await chat.tools.start(servers, cwd)
            if method == "session/new":
                result["sessionId"] = chat.id
                chat.commands.apply_reasoning()
                await chat.commands.advertise(save=False)
                chat.agent.save()
            elif method == "session/load":
                await chat.replay()
                chat.commands.apply_reasoning()
                await chat.commands.advertise()
            else:
                chat.commands.apply_reasoning()
                await chat.commands.advertise()
        except BaseException:
            await chat.tools.close()
            raise
        finally:
            self.opening.remove(chat.id)
        self.sessions[chat.id] = chat
        return result

    async def handle(self, method: str, params: Any, notification: bool) -> Json | None:
        if notification and method != "session/cancel":
            return None
        if method == "initialize":
            return {
                "protocolVersion": 1,
                "agentInfo": {"name": "drove", "version": version("drove")},
                "agentCapabilities": {
                    "loadSession": True,
                    "sessionCapabilities": {"resume": {}, "close": {}},
                    "promptCapabilities": {"image": True, "embeddedContext": True},
                },
            }
        if not isinstance(params, dict):
            raise RequestError.invalid_params()
        try:
            if method in ("session/new", "session/load", "session/resume"):
                return await self.open(method, params)
            if method not in (
                "session/prompt",
                "session/cancel",
                "session/set_model",
                "session/close",
            ):
                raise RequestError.method_not_found(method)
            sid = params["sessionId"]
            chat = self.sessions[sid]
            if method == "session/cancel":
                if chat.active:
                    chat.active.cancel()
                else:
                    stop_background_tasks(sid)  # all that can still run after a reply
                return None
            if chat.active:
                raise ValueError("Session is busy")
            if method == "session/prompt":
                return await chat.prompt(schema.PromptRequest.model_validate(params))
            if method == "session/close":
                del self.sessions[sid]
                stop_background_tasks(sid)
                await chat.tools.close()
                return {}
            model = params["modelId"]
            if model not in chat.models:
                raise ValueError("Unknown model")
            relocate_session(chat.agent.run.sessions_dir, chat.agent.session, model)
            chat.agent.run.model = model
            chat.agent.context_length = chat.models[model]
            chat.agent.last_usage = {}
            chat.commands.apply_reasoning()
            return {}
        except (ValueError, TypeError, LookupError) as exc:
            raise RequestError(-32602, str(exc)) from exc


async def serve(
    path: Path, skip: bool, *, accept_edits: bool = False, plan_mode: bool = False
) -> None:
    server = Server(path, skip, accept_edits=accept_edits, plan_mode=plan_mode)
    reader, writer = await stdio_streams(limit=32 * 1024 * 1024)
    async with Connection(server.handle, writer, reader, listening=False) as conn:
        server.conn = conn
        try:
            await conn.main_loop()
        finally:
            active = []
            for chat in server.sessions.values():
                chat.conn_closed = True
                if chat.active:
                    chat.active.cancel()
                    active.append(chat.active)
            await asyncio.gather(*active, return_exceptions=True)
            await asyncio.gather(
                *(chat.tools.close() for chat in server.sessions.values()), return_exceptions=True
            )
            await asyncio.to_thread(stop_background_tasks, wait=True)
