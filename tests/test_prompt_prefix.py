"""A local server reuses the unchanged start of a prompt, so requests must only add to it."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx
import pytest

from drove.agent_loop import AgentLoop, AgentRun, _SilentOutput
from drove.compaction import (
    MASK_THRESHOLD,
    MIN_SUMMARY_REASONING_TOKENS,
    SUMMARY_MARGIN_TOKENS,
    SUMMARY_PROMPT,
    SUMMARY_REASONING_TOKENS,
    SUMMARY_TEXT_TOKENS,
    TOOL_OUTPUT_DROPPED,
    automatic_mask,
    cached_summary_options,
    drop_tool_outputs,
    is_tool_call_text,
    outgoing_messages,
    revert_compaction,
    worth_summarising,
)
from drove.sessions import Session, load_session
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

    def __init__(self, *replies: Reply | httpx.Response | httpx.HTTPError) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def client(self, **kwargs: Any) -> httpx.AsyncClient:
        return _RealClient(transport=httpx.MockTransport(self._respond), **kwargs)

    def _respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        if isinstance(reply, httpx.HTTPError):
            raise reply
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

    def __init__(
        self, server: Server, tmp_path: Path, base_url: str, resume: Session | None = None
    ) -> None:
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
                resume_session=resume,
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
        self.loop.save()

    async def compact(self) -> None:
        await self.loop.compact()

    async def close(self) -> None:
        pass


class TuiClient:
    """The terminal chat, which has its own streaming and summary code."""

    def __init__(
        self, server: Server, tmp_path: Path, base_url: str, resume: Session | None = None
    ) -> None:
        self.chat = GoChat(
            base_url,
            "m",
            tmp_path / "sessions",
            None,
            skip_permissions=True,
            resume_session=resume,
        )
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

    def start(
        server: Server, base_url: str = LOCAL, resume: Session | None = None
    ) -> AgentClient | TuiClient:
        monkeypatch.setattr("drove.tui.httpx.AsyncClient", server.client)
        clients.append(request.param(server, tmp_path, base_url, resume))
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


async def test_a_new_message_only_adds_to_the_prompt(connect: Connect):
    server = Server(
        read("a.txt"), answer("Alpha."), read("b.txt"), answer("Beta."), answer("Bye."), answer("x")
    )
    client = connect(server)
    for text in ("Read a", "Read b", "Thanks"):
        await client.send(text)
    await client.compact()
    for earlier, later in pairwise(server.requests):
        assert_extends(later, earlier)
    sent = server.requests[-1]["messages"]
    assert [m["reasoning_content"] for m in sent if m["role"] == "assistant"] == [
        f"thought {n}" for n in range(1, 6)
    ]


async def test_a_resumed_conversation_only_adds_to_the_prompt(connect: Connect, tmp_path):
    before, after = Server(read("a.txt"), answer("Alpha.")), Server(answer("Beta."))
    await connect(before).send("Read a")
    saved = load_session(next((tmp_path / "sessions").rglob("*.json")))
    await connect(after, resume=saved).send("And b?")
    assert_extends(after.requests[0], before.requests[-1])


async def test_a_remote_endpoint_gets_the_reasoning_of_the_current_turn_only(connect: Connect):
    server = Server(read("a.txt"), answer("Alpha."), read("b.txt"), answer("Beta."))
    client = connect(server, REMOTE)
    await client.send("Read a")
    await client.send("Read b")
    sent = server.requests[-1]["messages"]
    assert [m.get("reasoning_content") for m in sent if m["role"] == "assistant"] == [
        None,
        None,
        "thought 3",
    ]


async def test_an_undone_message_leaves_the_earlier_prompt_as_it_was(tmp_path, monkeypatch):
    server = Server(read("a.txt"), answer("Alpha."), answer("Wrong."), answer("Right."))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("drove.tui.httpx.AsyncClient", server.client)
    client = TuiClient(server, tmp_path, LOCAL)
    try:
        for text in ("Read a", "Read b", "/undo", "Read c"):
            await client.send(text)
    finally:
        await client.close()
    _, second, undone, edited = server.requests
    assert_extends(undone, second)
    assert_extends(edited, second)
    assert edited["messages"][:-1] == undone["messages"][:-1]
    assert edited["messages"][-1]["content"] == "Read c"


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
        httpx.ReadTimeout("no reply yet"),
        httpx.RemoteProtocolError("the server was killed"),
    ],
    ids=["cut-off", "call-as-text", "call", "empty", "too-long", "error", "timeout", "lost"],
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


async def test_dropped_tool_output_makes_the_next_summary_a_separate_request(
    connect: Connect, tmp_path
):
    # The server has cached the prompt from before /compact tools, which no longer matches.
    (tmp_path / "a.txt").write_text("alpha\n" * 100)
    server = Server(*[read("a.txt") for _ in range(3)], answer("Read."), answer("gist"))
    client = connect(server)
    await client.send("Read a")
    if isinstance(client, AgentClient):
        await client.loop.compact(tools_only=True)
    else:
        await submit(client.chat, "/compact tools")
    assert any(m.get("content") == TOOL_OUTPUT_DROPPED for m in client.history)
    await client.compact()
    assert "tools" not in server.requests[-1]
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


def tool_step(n: int, output: str, thinking: str = "plan") -> list[dict[str, Any]]:
    function = {"name": "read_file", "arguments": json.dumps({"path": f"{n}.txt"})}
    call = {"id": f"c{n}", "type": "function", "function": function}
    return [
        {"role": "assistant", "content": "", "thinking": thinking, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": f"c{n}", "content": output},
    ]


def turns(count: int, steps: int, *, thinking: str = "plan") -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = [{"role": "system", "content": "be brief"}]
    for turn in range(count):
        history.append({"role": "user", "content": f"question {turn}"})
        for step in range(steps):
            history += tool_step(turn * steps + step, "x" * 2000, thinking)
        history.append({"role": "assistant", "content": f"answer {turn}", "thinking": thinking})
    return history


def with_reasoning(history: list[dict[str, Any]]) -> list[int]:
    sent = outgoing_messages(history, keep_reasoning=True)
    return [i for i, message in enumerate(sent) if "reasoning_content" in message]


def test_a_mask_drops_older_reasoning_and_later_messages_do_not():
    history = turns(3, 3)
    replies = [i for i, message in enumerate(history) if message["role"] == "assistant"]
    assert with_reasoning(history) == replies

    masked = automatic_mask(history, 8500, 10_000, 0.9, keep_reasoning=True)
    assert masked is None  # three outputs free less than 15% of the window
    masked = automatic_mask(history, 4300, 5000, 0.9, keep_reasoning=True)
    assert masked is not None
    newest = max(i for i, (a, b) in enumerate(zip(history, masked.history, strict=True)) if a != b)
    assert with_reasoning(masked.history) == [i for i in replies if i > newest]

    sent = outgoing_messages(masked.history, keep_reasoning=True)
    longer = [*masked.history, {"role": "user", "content": "next"}, *tool_step(99, "y" * 2000)]
    assert outgoing_messages(longer, keep_reasoning=True)[: len(sent)] == sent

    record = {"kind": "tools", "messages": masked.archived}
    assert with_reasoning(revert_compaction(masked.history, record, None)) == replies


def test_a_turn_without_tool_calls_keeps_its_reasoning_only_until_it_ends():
    # It has no output to mask, so only a summary would ever free the context it takes.
    chat = turns(3, 0)
    assert with_reasoning(chat) == [6]
    # The next question changes nothing before the last answer, and later ones not even that.
    longer = [*chat, {"role": "user", "content": "next"}]
    assert with_reasoning(longer) == []
    before, after = (outgoing_messages(h, keep_reasoning=True) for h in (chat, longer))
    assert after[:6] == before[:6]

    # The reasoning of turns with calls stays, whatever comes between them.
    mixed = [*turns(1, 1), *turns(1, 0)[1:], *turns(1, 1)[1:], *turns(1, 0)[1:]]
    roles = [message["role"][0] for message in mixed]
    assert "".join(roles) == "suatauauataua"
    assert with_reasoning(mixed) == [2, 4, 8, 10, 12]
    assert with_reasoning([*mixed, {"role": "user", "content": "next"}]) == [2, 4, 8, 10]


def test_dropping_tool_output_by_hand_drops_the_reasoning_before_it():
    history = turns(2, 2)
    dropped = drop_tool_outputs(history)
    outputs = [i for i, m in enumerate(dropped.history) if m.get("content") == TOOL_OUTPUT_DROPPED]
    assert len(outputs) == 2
    assert min(with_reasoning(dropped.history)) > max(outputs)
    record = {"kind": "tools", "messages": dropped.archived}
    assert with_reasoning(revert_compaction(dropped.history, record, None))[0] == 2


def test_estimates_count_the_reasoning_that_is_sent():
    # Reasoning of 1,000 tokens per step, and outputs that alone free too little.
    history = turns(4, 3, thinking="t" * 4000)
    used = int(20_000 * MASK_THRESHOLD)
    assert automatic_mask(history, used, 20_000, 0.9) is None
    masked = automatic_mask(history, used, 20_000, 0.9, keep_reasoning=True)
    assert masked is not None

    span = slice(1, 4)
    chat = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old question"},
        *tool_step(0, "short", "t" * 5000),
        {"role": "user", "content": "new question"},
        {"role": "assistant", "content": "c" * 2000},
    ]
    assert worth_summarising(chat, span, keep_reasoning=True)
    assert not worth_summarising(chat, span)


@pytest.mark.parametrize("base_url", [LOCAL, REMOTE])
async def test_both_clients_count_that_reasoning_when_they_mask(connect: Connect, base_url):
    client = connect(Server(), base_url)
    client.history[:] = turns(4, 3, thinking="t" * 4000)
    usage = {"prompt_tokens": int(20_000 * MASK_THRESHOLD), "completion_tokens": 0}
    if isinstance(client, AgentClient):
        client.loop.last_usage, client.loop.context_length = usage, 20_000
        masked = await client.loop.try_mask()
    else:
        client.chat._last_usage, client.chat._context_length = usage, 20_000
        masked = await client.chat._try_mask()
    # A remote endpoint did not get most of it, so masking would free too little there.
    assert masked is (base_url == LOCAL)


@pytest.mark.parametrize("base_url", [LOCAL, REMOTE])
async def test_the_context_meter_scales_with_the_reasoning_that_is_sent(tmp_path, base_url):
    client = TuiClient(Server(), tmp_path, base_url)
    try:
        chat = client.chat
        chat._history[:] = turns(2, 1, thinking="t" * 4000)
        chat._last_usage = {"prompt_tokens": 9_900, "completion_tokens": 100}
        # Without its first turn, half of a local request is left. A remote one had only
        # the reasoning of the last turn to begin with, so it keeps more.
        estimate = chat._estimate_compaction([chat._history[0], *chat._history[5:]])
        assert estimate is not None and estimate[0] == 10_000
        assert (estimate[1] < 5_500) is (base_url == LOCAL)
        assert (estimate[1] > 7_000) is (base_url == REMOTE)
    finally:
        await client.close()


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
        ('Let me check. <tool_call>{"name": "read_file", "arguments": {}}</tool_call>', True),
        ('Let me check.\n{"name": "read_file", "parameters": {}}', True),
        ('Let me check.\n```json\n{\n  "name": "read_file",\n  "arguments": {}\n}\n```', True),
        ('{"type": "function", "name": "read_file", "parameters": {}}', True),
        ('{"type": "function", "function": {"name": "read_file", "arguments": "{}"}}', True),
        ('[{"name": "read_file", "arguments": {}}]', True),
        ('Calls:\n[\n  {\n    "name": "read_file",\n    "arguments": {}\n  }\n]', True),
        ('## Goal\nThe schema is\n{"type": "object", "properties": {}}', False),
        ('## Goal\nKeep these users:\n[{"name": "x", "id": 1}]', False),
        ("## Goal\nFix the parser of `<tool_call>` blocks.", False),
        ('## Goal\nReturn\n{"name": "x"}', False),
    ],
)
def test_tool_calls_written_as_text_are_recognised(reply, is_call):
    assert is_tool_call_text(reply) is is_call
