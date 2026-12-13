"""Session-owned stdio MCP servers and their OpenAI function definitions."""

import asyncio
import json
import re
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from acp.schema import McpServerStdio

from drove.tools import ToolFailure


class McpTools:
    def __init__(self) -> None:
        self.definitions: list[dict[str, Any]] = []
        self._tools: dict[str, tuple[str, Any, str]] = {}
        self._owner: asyncio.Task[None] | None = None
        self._shutdown = asyncio.Event()

    async def start(self, servers: list[McpServerStdio], cwd: Path) -> None:
        if not servers:
            return
        ready = asyncio.Event()
        # AnyIO requires entering and exiting each cancel scope in the same task.
        self._owner = asyncio.create_task(self._serve(servers, cwd, ready))
        self._owner.add_done_callback(lambda _: ready.set())
        try:
            async with asyncio.timeout(30):
                await ready.wait()
            if self._owner.done():
                await self._owner
        except BaseException:
            self._owner.cancel()
            await asyncio.gather(self._owner, return_exceptions=True)
            self._owner = None
            raise

    async def _serve(self, servers: list[McpServerStdio], cwd: Path, ready: asyncio.Event) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async with AsyncExitStack() as stack:
            for server in servers:
                params = StdioServerParameters(
                    command=server.command,
                    args=server.args,
                    env={v.name: v.value for v in server.env},
                    cwd=cwd,
                )
                streams = await stack.enter_async_context(stdio_client(params))
                client = await stack.enter_async_context(ClientSession(*streams))
                await client.initialize()
                cursor = None
                while True:
                    page = await client.list_tools(cursor=cursor)
                    for tool in page.tools:
                        name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"mcp__{server.name}__{tool.name}")[
                            :64
                        ]
                        if name in self._tools:
                            raise ValueError(f"Duplicate MCP function {name}")
                        self._tools[name] = (server.name, client, tool.name)
                        self.definitions.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "description": tool.description or tool.name,
                                    "parameters": tool.inputSchema,
                                },
                            }
                        )
                    cursor = page.nextCursor
                    if not cursor:
                        break
            ready.set()
            await self._shutdown.wait()

    def server(self, name: str) -> str | None:
        return self._tools[name][0] if name in self._tools else None

    async def call(self, name: str, arguments: str) -> str:
        _, client, tool = self._tools[name]
        try:
            args = json.loads(arguments)
            if not isinstance(args, dict):
                return ToolFailure("Error: MCP arguments must be an object")
            result = await client.call_tool(tool, args)
            text = "\n".join(
                part.text if part.type == "text" else part.model_dump_json()
                for part in result.content
            )
            if not text and result.structuredContent is not None:
                text = json.dumps(result.structuredContent)
            return ToolFailure(text) if result.isError else text
        except Exception as exc:
            return ToolFailure(f"Error calling {name}: {exc}")

    async def close(self) -> None:
        self._shutdown.set()
        if self._owner:
            await self._owner
