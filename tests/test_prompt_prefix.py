"""A local server reuses the unchanged start of a prompt, so requests must only add to it."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest

from drove.agent_loop import AgentLoop, AgentRun, _SilentOutput
from drove.compaction import (
    MIN_SUMMARY_REASONING_TOKENS,
    SUMMARY_MARGIN_TOKENS,
    SUMMARY_PROMPT,
    SUMMARY_REASONING_TOKENS,
    SUMMARY_TEXT_TOKENS,
    cached_summary_options,
    is_tool_call_text,
)
from drove.tui import GoChat
from drove.tui.stream import stream_chat_events
from tests.chat_helpers import idle, shutdown_chat, submit

LOCAL = "http://127.0.0.1:8080"
REMOTE = "https://api.example.com"
WINDOW = 98_000
# Fields that only a summary at the end of the conversation adds. None changes the prompt.
SUMMARY_FIELDS = {"tool_choice", "max_tokens", "reasoning_budget_tokens"}

Reply = dict[str, Any]
_RealClient = httpx.AsyncClient  # the tests patch the name


def answer(text: str, *, used: int = 1000, finish: str = "stop") -> Reply:
    return {"text": text, "used": used, "finish": finish}


def read(path: str, *, used: int = 1000) -> Reply:
    return {"call": ("read_file", {"path": path}), "used": used, "finish": "tool_calls"}


class Server:
    """An OpenAI-compatible endpoint that records requests and plays back replies."""

    def __init__(self, *replies: Reply | httpx.Response) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def client(self, **kwargs: Any) -> httpx.AsyncClient:
        return _RealClient(transport=httpx.MockTransport(self._respond), **kwargs)

    def _respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        number = len(self.requests)
        deltas: list[dict[str, Any]] = [{"reasoning_content": f"thought {number}"}]
        if "text" in reply:
            deltas.append({"content": reply["text"]})
        if "call" in reply:
            name, arguments = reply["call"]
            function = {"name": name, "arguments": json.dumps(arguments)}
            deltas.append({"tool_calls": [{"index": 0, "id": f"c{number}", "function": function}]})
        chunks: list[dict[str, Any]] = [{"choices": [{"delta": delta}]} for delta in deltas]
        chunks.append({"choices": [{"delta": {}, "finish_reason": reply["finish"]}]})
        chunks.append(
            {"choices": [], "usage": {"prompt_tokens": reply["used"] - 10, "completion_tokens": 10}}
        )
        lines = [f"data: {json.dumps(chunk)}" for chunk in chunks]
        return httpx.Response(
            200,
            headers={"X-Drove-Context-Length": str(WINDOW)},
            text="\n\n".join([*lines, "data: [DONE]", ""]),
        )


def assert_extends(later: dict[str, Any], earlier: dict[str, Any]) -> None:
    """*later* adds messages to *earlier* and changes nothing else in the prompt."""
    count = len(earlier["messages"])
    assert later["messages"][:count] == earlier["messages"]
    assert len(later["messages"]) > count
    assert later["tools"] == earlier["tools"]
    assert {k: v for k, v in later.items() if k not in {"messages", *SUMMARY_FIELDS}} == {
        k: v for k, v in earlier.items() if k != "messages"
    }


class AgentClient:
    """Headless and ACP chat."""

    def __init__(self, server: Server, tmp_path: Path, base_url: str) -> None:
        async def window(base_url: str, api_key: str | None, model: str) -> int:
            return WINDOW

        self.loop = AgentLoop(
            AgentRun(
                base_url=base_url,
                model="m",
                task="",
                sessions_dir=tmp_path / "sessions",
                cwd=tmp_path,
                skip_permissions=True,
                auto_compact=True,
                request_options={"reasoning_effort": "low"},
            ),
            _SilentOutput(),
            stream=partial(stream_chat_events, client_factory=server.client),
            context_size=window,
        )

    @property
    def history(self) -> list[dict[str, Any]]:
        return self.loop.history

    async def send(self, text: str) -> None:
        await self.loop.prompt(text)

    async def compact(self) -> None:
        await self.loop.compact()

    async def close(self) -> None:
        pass


class TuiClient:
    """The terminal chat, which has its own streaming and summary code."""

    def __init__(self, server: Server, tmp_path: Path, base_url: str) -> None:
        self.chat = GoChat(base_url, "m", tmp_path / "sessions", None, skip_permissions=True)
        self.chat._auto_compact = True
        self.chat._reasoning["m"] = {"effort": "low"}

    @property
    def history(self) -> list[dict[str, Any]]:
        return self.chat._history

    async def send(self, text: str) -> None:
        await submit(self.chat, text)

    async def compact(self) -> None:
        await submit(self.chat, "/compact")

    async def close(self) -> None:
        await idle(self.chat)
        await shutdown_chat(self.chat)


Connect = Callable[..., AgentClient | TuiClient]


@pytest.fixture(params=[AgentClient, TuiClient], ids=["agent", "tui"])
async def connect(request, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("alpha\n")
    (tmp_path / "b.txt").write_text("beta\n")
    clients: list[AgentClient | TuiClient] = []

    def start(server: Server, base_url: str = LOCAL) -> AgentClient | TuiClient:
        monkeypatch.setattr("drove.tui.httpx.AsyncClient", server.client)
        clients.append(request.param(server, tmp_path, base_url))
        return clients[-1]

    yield start
    for client in clients:
        await client.close()


async def test_a_tool_step_and_a_summary_only_add_to_the_prompt(connect: Connect):
    server = Server(read("a.txt"), read("b.txt"), answer("Both read."), answer("## Goal\nRead."))
    client = connect(server)
    await client.send("Read both files")
    await client.compact()

    first, second, third, summary = server.requests
    assert_extends(second, first)
    assert_extends(third, second)
    assert_extends(summary, third)
    assert third["messages"][-4]["reasoning_content"] == "thought 1"
    assert [m["role"] for m in summary["messages"][-2:]] == ["assistant", "user"]
    assert summary["messages"][-1] == {"role": "user", "content": SUMMARY_PROMPT}
    assert summary["tool_choice"] == "none"
    assert summary["reasoning_effort"] == "low"
    assert summary["max_tokens"] == SUMMARY_TEXT_TOKENS + SUMMARY_REASONING_TOKENS
    assert summary["reasoning_budget_tokens"] == SUMMARY_REASONING_TOKENS
    assert client.history[0]["summary"] == "## Goal\nRead."
    assert len(client.history) == 1


async def test_a_summary_between_tool_calls_only_adds_to_the_prompt(connect: Connect):
    limit = int(WINDOW * 0.86)
    server = Server(
        read("a.txt"), read("b.txt", used=limit), answer("gist"), answer("Both read."), answer("x")
    )
    client = connect(server)
    await client.send("Read both files")

    _, second, summary, resumed = server.requests
    assert_extends(summary, second)
    # The results of the latest call are in the summary request too, and stay after it.
    assert "beta" in summary["messages"][-2]["content"]
    assert summary["messages"][-1]["content"] == SUMMARY_PROMPT
    assert [m["role"] for m in resumed["messages"]] == ["system", "user", "assistant", "tool"]
    assert resumed["messages"][0]["content"].endswith("gist")
    assert "tool_choice" not in resumed and "max_tokens" not in resumed


async def test_plan_mode_keeps_its_note_in_the_summary_request(connect: Connect):
    server = Server(answer("Planned."), answer("gist"))
    client = connect(server)
    if isinstance(client, AgentClient):
        client.loop.plan_mode = True
    else:
        client.chat._plan_mode = True
    await client.send("Plan it")
    await client.compact()
    assert_extends(server.requests[1], server.requests[0])


@pytest.mark.parametrize(
    "rejected",
    [
        answer("Half a summ", finish="length"),
        answer("Let me look.\n<tool_call>\n<function=read_file>\n</function>\n</tool_call>"),
        read("a.txt"),
        answer(""),
        httpx.Response(
            400, json={"error": {"type": "exceed_context_size_error", "message": "too long"}}
        ),
        httpx.Response(500, json={"error": {"message": "template error"}}),
    ],
    ids=["cut-off", "call-as-text", "call", "empty", "too-long", "error"],
)
async def test_an_unusable_summary_is_asked_for_separately(connect: Connect, rejected):
    server = Server(answer("Hello."), rejected, answer("gist"))
    client = connect(server)
    await client.send("Hi")
    await client.compact()

    ordinary, continued, separate = server.requests
    assert_extends(continued, ordinary)
    assert "tools" not in separate and not SUMMARY_FIELDS & separate.keys()
    assert "Summarise this conversation" in separate["messages"][-1]["content"]
    # The call was not run: nothing but the summary is left of the conversation.
    assert client.history[0]["summary"] == "gist"
    assert len(client.history) == 1


@pytest.mark.parametrize(
    ("base_url", "used"), [(REMOTE, 1000), (LOCAL, WINDOW - 4000)], ids=["remote", "no-room"]
)
async def test_a_remote_or_nearly_full_context_uses_the_separate_request(
    connect: Connect, base_url, used
):
    # Auto-compaction sends it by itself when the context is nearly full.
    server = Server(answer("Hello.", used=used), answer("gist"))
    client = connect(server, base_url)
    await client.send("Hi")
    if not client.history[0].get("summary"):
        await client.compact()
    _, separate = server.requests
    assert "tools" not in separate and not SUMMARY_FIELDS & separate.keys()
    assert client.history[0]["summary"] == "gist"


async def test_an_overflowing_request_goes_straight_to_the_separate_one(connect: Connect):
    too_long = {"error": {"type": "exceed_context_size_error", "message": "too long"}}
    server = Server(
        answer("Hello."), httpx.Response(400, json=too_long), answer("gist"), answer("Done.")
    )
    client = connect(server)
    await client.send("Hi")
    await client.send("A very long message")
    _, _, separate, resent = server.requests
    assert "tools" not in separate
    assert resent["messages"][0]["content"].endswith("gist")


def test_the_reply_cap_shrinks_with_the_room_until_there_is_too_little():
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    full = SUMMARY_TEXT_TOKENS + SUMMARY_REASONING_TOKENS + SUMMARY_MARGIN_TOKENS
    least = SUMMARY_TEXT_TOKENS + MIN_SUMMARY_REASONING_TOKENS + SUMMARY_MARGIN_TOKENS

    def cap(room: int, extra: list[dict[str, Any]] | None = None) -> int | None:
        options = cached_summary_options([*history, *(extra or [])], WINDOW - room, WINDOW, "m")
        return options["max_tokens"] if options is not None else None

    assert cap(WINDOW) == cap(full) == SUMMARY_TEXT_TOKENS + SUMMARY_REASONING_TOKENS
    assert cap(full - 100) == SUMMARY_TEXT_TOKENS + SUMMARY_REASONING_TOKENS - 100
    assert cap(least) == SUMMARY_TEXT_TOKENS + MIN_SUMMARY_REASONING_TOKENS
    assert cap(least - 1) is None
    # Tool output the server has not counted yet takes room too.
    output = [{"role": "tool", "tool_call_id": "c", "content": "x" * 4000}]
    assert cap(least + 1000, output) is None
    assert cap(least + 1250, output) == SUMMARY_TEXT_TOKENS + MIN_SUMMARY_REASONING_TOKENS

    assert cached_summary_options(history, None, WINDOW, "m") is None
    assert cached_summary_options(history, 100, None, "m") is None
    assert cached_summary_options(history[:1], 100, WINDOW, "m") is None
    # After a model change the new model has nothing cached.
    switched = [history[0], {**history[1], "model": "m"}]
    assert cached_summary_options(switched, 100, WINDOW, "m") is not None
    assert cached_summary_options(switched, 100, WINDOW, "other") is None


@pytest.mark.parametrize(
    ("reply", "is_call"),
    [
        ("<tool_call>\n<function=x>", True),
        ("I will check.\n\n  <function=shell_execute>", True),
        ('{"name": "read_file", "arguments": {}}', True),
        ("## Goal\nFix the parser of `<tool_call>` blocks.", False),
        ('## Goal\nReturn\n{"name": "x"}', False),
    ],
)
def test_tool_calls_written_as_text_are_recognised(reply, is_call):
    assert is_tool_call_text(reply) is is_call
