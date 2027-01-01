"""Drive the Go terminal protocol against the real conversation controller, offline."""

import asyncio
import json
import threading
import tomllib
from contextlib import asynccontextmanager

import httpx
import pytest

from drove.chat_images import ImageAttachment
from drove.chat_models import ChatModel
from drove.permissions import make_rule
from drove.sessions import load_session, new_session
from drove.tools import UserCommandResult
from drove.tui import TOOL_DENIED
from drove.tui.go_client import GoChat
from drove.tui.terminal import TerminalSession

ENDPOINT = "http://localhost:8000"


async def idle(chat):
    """Include work scheduled as the preceding command or turn finishes."""
    async with asyncio.timeout(5):
        while chat.jobs:
            jobs = list(chat.jobs)
            await asyncio.gather(*jobs, return_exceptions=True)
            for task in jobs:
                if not task.cancelled():
                    task.result()
            await asyncio.sleep(0)
    assert not chat.is_generating
    assert not any("Chat action failed" in e["Value"] for e in chat.events)


async def until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.005)


async def submit(chat, text):
    await chat.handle({"Kind": "submit", "Value": text})
    await idle(chat)
    return chat.frame()


async def open_dialog(chat, text, kind):
    await chat.handle({"Kind": "submit", "Value": text})
    await until(lambda: chat.dialogs)
    dialog = chat.frame()["Dialog"]
    assert dialog["Kind"] == kind
    return dialog


async def answer(chat, dialog, value, *values):
    await chat.handle(
        {"Kind": "answer", "ID": dialog["ID"], "Value": value, "Values": list(values)}
    )
    await idle(chat)
    return chat.frame()


@pytest.fixture
def running(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    @asynccontextmanager
    async def create(*, session=None, stream=None, endpoint=ENDPOINT, **options):
        async def reply(messages):
            yield {"kind": "thinking", "chunk": "reason"}
            yield {"kind": "content", "chunk": "reply **source**"}

        chat = GoChat(
            endpoint,
            "demo",
            tmp_path / "sessions",
            tmp_path / "config.toml",
            api_key="private-api-key",
            system_prompt="private system prompt",
            resume_session=session,
            **options,
        )
        monkeypatch.setattr(chat, "_stream_chat", stream or reply)
        await chat.start()
        await idle(chat)
        try:
            yield chat
        finally:
            chat.exit()
            for job in chat.jobs:
                job.cancel()
            await asyncio.gather(*chat.jobs, return_exceptions=True)

    return create


async def test_frames_send_only_changed_suffix_and_keep_agent_data_private(running):
    async with running() as chat:
        first = chat.frame()
        assert first["Entries"] == [] and first["Start"] == 0
        assert first["Theme"] in first["Palettes"]
        assert "/sessions" in {cmd["Name"] for cmd in first["Commands"]}
        sent = await submit(chat, "//help")
        assert sent["History"] == ["//help"]
        user, assistant, status = sent["Entries"]
        assert user["Body"] == "/help"
        assert assistant["Body"] == "reply **source**" and assistant["Thinking"] == "reason"
        assert status["Role"] == "summary" and "Finished" in status["Title"]
        assert "Entries" not in chat.frame()
        next_frame = await submit(chat, "/help")
        assert next_frame["Start"] == 3 and "Available commands" in next_frame["Entries"][0]["Body"]
        data = json.dumps([first, sent, next_frame])
        assert "private-api-key" not in data and "private system prompt" not in data
        await chat.handle({"Kind": "history"})
        dialog = chat.frame()["Dialog"]
        recalled = await answer(chat, dialog, dialog["Rows"][0]["ID"])
        assert {"Kind": "history", "Value": "//help"} in recalled["Events"]


async def test_first_frame_resolves_theme_defaults_and_text_colors(running):
    async with running(theme="textual-light") as chat:
        first = chat.frame()
        palettes = first["Palettes"]
        light = palettes[first["Theme"]]
        light_theme = chat.available_themes["textual-light"]
        assert light["Dark"] is False
        assert light["Text"] == "#1F1F1F" and light["Background"] == "#E0E0E0"
        assert light["Primary"] == light_theme.primary
        assert light["Accent"] == light_theme.accent
        dark = palettes["textual-dark"]
        assert dark["Dark"] is True
        assert dark["Background"] == "#121212" and dark["Surface"] == "#1E1E1E"
        assert palettes["drove"]["Accent"] == "#ff916a"
        assert palettes["drove"]["Muted"] == "#a0abbd"
        assert "Palettes" not in chat.frame()


async def test_ansi_themes_preserve_terminal_defaults_and_color_indices(running):
    async with running() as chat:
        palettes = chat.frame()["Palettes"]
        for name, dark, accent, warning in (
            ("ansi-dark", True, "2", "3"),
            ("ansi-light", False, "5", "9"),
        ):
            palette = palettes[name]
            assert palette["Dark"] is dark
            assert palette["Text"] == palette["Background"] == palette["Surface"] == "ansi_default"
            assert palette["Primary"] == "4"
            assert palette["Accent"] == accent and palette["Warn"] == warning
            assert palette["Muted"] == "8"


async def test_details_identify_only_the_live_context_bar(running):
    async with running() as chat:
        chat._set_context_length(1000)
        await chat.handle({"Kind": "pane"})
        assert "ContextBarRow" not in chat.frame()["Dialog"]

        chat._set_context_estimate(200)
        bar = chat._pane_state().bar()
        chat._session.name = bar  # A title can be identical to the meter.
        chat._update_status()
        stats = chat.frame()["Dialog"]
        rows = stats["Body"].split("\n")
        row = stats["ContextBarRow"]
        assert rows[0] == rows[row] == bar and row > 0
        assert stats["ContextBarPercent"] is False

        chat._record_usage({"prompt_tokens": 0, "completion_tokens": 0})
        chat._update_status()
        stats = chat.frame()["Dialog"]
        assert stats["ContextBarRow"] == row - 1  # Estimate note disappeared.
        assert stats["Body"].split("\n")[row - 1] == chat._pane_state().bar()
        await answer(chat, stats, "")

        context = await open_dialog(chat, "/context", "details")
        assert context["ContextBarRow"] == 0 and context["ContextBarPercent"] is True
        assert context["Body"].split("\n")[0] == chat._pane_state().gauge()
        chat._set_context_length(None)
        chat._update_status()
        assert "ContextBarRow" not in chat.frame()["Dialog"]


async def test_display_frames_omit_endpoint_credentials(running):
    def offline(messages):
        raise httpx.ConnectError("offline")

    url = "http://example:private-password@localhost:8000/deployment"
    async with running(endpoint=url, stream=offline) as chat:
        info = await open_dialog(chat, "/info", "details")
        await answer(chat, info, "")
        reply = await submit(chat, "hello")
        for data in (info["Body"], json.dumps(reply["Entries"])):
            assert "http://localhost:8000/deployment" in data
            assert "private-password" not in data


async def test_session_fork_new_load_and_restore_original(running, tmp_path):
    async with running() as chat:
        await submit(chat, "original prompt")
        await submit(chat, "/rename Original")
        original = chat._session.id
        await submit(chat, "/fork")
        assert chat._session.id != original
        await submit(chat, "follow up")
        reset = await submit(chat, "/new")
        assert reset["Entries"] == [] and reset["Follow"]
        assert {"Kind": "reset", "Value": ""} in reset["Events"]
        dialog = await open_dialog(chat, "/sessions", "sessions")
        [row] = [r for r in dialog["Rows"] if r["Label"] == "Original"]
        restored = await answer(chat, dialog, row["ID"])
        assert chat._session.id == original
        assert [e["Body"] for e in restored["Entries"]] == ["original prompt", "reply **source**"]
        assert restored["Entries"][1]["Thinking"] == "reason"
        assert len(list((tmp_path / "sessions").rglob("*.json"))) == 2


async def test_switch_model_can_continue_or_start_fresh(running, monkeypatch):
    async def models(*args):
        return [ChatModel("demo"), ChatModel("second", context_length=1234)]

    monkeypatch.setattr("drove.tui.fetch_models_async", models)
    async with running() as chat:
        await submit(chat, "original prompt")
        original = chat._session.id
        dialog = await open_dialog(chat, "/model", "model")
        resumed = await answer(chat, dialog, "second")
        assert resumed["Model"] == "second" and resumed["Pane"]["context_total"] == 1234
        assert chat._session.id == original
        assert chat._history[-1]["content"] == "reply **source**"
        dialog = await open_dialog(chat, "/model", "model")
        fresh = await answer(chat, dialog, "demo", "new")
        assert fresh["Model"] == "demo" and fresh["Entries"] == []
        assert chat._session.id != original


async def test_diff_export_and_undo_restore_workspace_and_escaped_prompt(
    running, tmp_path, monkeypatch
):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    target = work / "a.txt"
    target.write_text("before\n")
    async with running(snapshots_dir=tmp_path / "snapshots") as chat:
        await submit(chat, "//literal")
        target.write_text("after\n")
        dialog = await open_dialog(chat, "/diff", "diff")
        assert "-before" in dialog["Body"] and "+after" in dialog["Body"]
        await answer(chat, dialog, "")
        export = tmp_path / "export.md"
        await submit(chat, f"/export {export}")
        assert "reply **source**" in export.read_text()
        rewound = await submit(chat, "/undo")
        assert {"Kind": "draft", "Value": "//literal"} in rewound["Events"]
        assert target.read_text() == "before\n"
        assert "Rewound" in rewound["Entries"][-1]["Body"]


@pytest.mark.parametrize("snapshots", [True, False])
async def test_checkpoints_list_undo_targets_on_demand_without_rewinding(
    running, tmp_path, snapshots
):
    session = new_session("demo", "system", endpoint=ENDPOINT)
    original = {
        "role": "user",
        "content": "private shell output",
        "typed": "add\n tests",
        "snapshot": "a" * 40,
    }
    session.record_compaction("summary", [original], "summary")
    image = {"type": "image", "asset": "private.png", "data": "private image bytes"}
    session.messages.extend(
        [
            {**original, "restated": True},
            {"role": "user", "content": "check", "automated_check": True},
            {"role": "user", "content": [image]},
            {
                "role": "user",
                "content": [{"type": "text", "text": "explain private-api-key"}, image],
                "snapshot": "invalid",
            },
        ]
    )
    root = tmp_path / "snapshots" if snapshots else None
    async with running(session=session, snapshots_dir=root) as chat:
        before = json.dumps(session.to_dict())
        assert not any(e["Kind"] == "checkpoints" for e in chat.frame()["Events"])
        await chat.handle({"Kind": "checkpoints", "Value": "bound"})
        scope = "Files + chat" if snapshots else "Chat only"
        expected = ["Chat only · explain [redacted]", "Chat only · [image]", f"{scope} · add tests"]
        [listing] = chat.frame()["Events"]
        assert listing["Kind"] == "checkpoints" and listing["ID"]
        assert listing["Values"] == expected
        assert json.dumps(session.to_dict()) == before


@pytest.mark.parametrize("change", ["/fork", "same question", "snapshot"])
async def test_prepared_rewind_rechecks_the_target_at_dispatch(running, change):
    async with running() as chat:
        await submit(chat, "same question")
        await chat.handle({"Kind": "checkpoints", "Value": "bound"})
        [listing] = chat.frame()["Events"]
        rewind = {"Kind": "rewind", "ID": listing["ID"], "Value": "/undo 1"}
        # The command is queued. Change the target before its job starts.
        await chat.handle(rewind)
        if change == "snapshot":
            next(chat._session.user_messages())["snapshot"] = "b" * 40
        elif change == "/fork":
            await chat._dispatch_command("/fork")
        else:
            await chat.handle({"Kind": "submit", "Value": change})
        await idle(chat)
        frame = chat.frame()
        assert any("Reopen Checkpoints" in e["Value"] for e in frame["Events"])
        assert not any(e["Kind"] == "draft" for e in frame["Events"])
        count = chat._session.message_count
        assert count == (2 if change == "same question" else 1)
        await chat.handle({"Kind": "checkpoints", "Value": "bound"})
        [updated] = chat.frame()["Events"]
        assert updated["ID"] != listing["ID"]
        await chat.handle(rewind)
        await idle(chat)
        assert chat._session.message_count == count
        await chat.handle({**rewind, "ID": updated["ID"]})
        await idle(chat)
        assert chat._session.message_count == count - 1


async def test_unbound_checkpoint_actions_cannot_rewind(running):
    async with running() as chat:
        await submit(chat, "original prompt")
        await chat.handle({"Kind": "checkpoints"})
        assert not any(e["Kind"] == "checkpoints" for e in chat.frame()["Events"])
        await chat.handle({"Kind": "rewind", "Value": "/undo 1"})
        await idle(chat)
        assert chat._session.message_count == 1


async def test_compaction_keeps_displayed_history_and_saves_summary(running, monkeypatch, tmp_path):
    session = new_session("demo", "system", endpoint=ENDPOINT)
    for n in range(6):
        session.messages.extend(
            [
                {"role": "user", "content": f"question {n}"},
                {"role": "assistant", "content": f"answer {n}" + "x" * 512},
            ]
        )

    async def summary(messages, model=None):
        assert "question 0" in json.dumps(messages)
        yield {"kind": "content", "chunk": "short summary"}
        yield {"kind": "done"}

    async with running(session=session) as chat:
        monkeypatch.setattr(chat, "_stream_summary", summary)
        before = chat.frame()["Entries"]
        result = await submit(chat, "/compact")
        assert result["Start"] == len(before)
        assert "Compacted" in result["Entries"][-1]["Body"]
        assert chat._history[0]["summary"] == "short summary"
        saved = load_session(next((tmp_path / "sessions").rglob("*.json")))
        assert saved.messages[0]["summary"] == "short summary"
        assert saved.compactions[0]["kind"] == "summary"


async def test_pause_resume_takeback_and_cancel_queued_prompts(running):
    blocked = asyncio.Event()
    started = asyncio.Event()
    prompts = []

    async def stream(messages):
        prompts.append(messages[-1]["content"])
        yield {"kind": "content", "chunk": "partial"}
        if len(prompts) == 1:
            started.set()
            await blocked.wait()

    async with running(stream=stream) as chat:
        await chat.handle({"Kind": "submit", "Value": "go"})
        await asyncio.wait_for(started.wait(), 5)
        for text in ("resume this", "cancel this", "//raw"):
            await chat.handle({"Kind": "submit", "Value": text})
        frame = chat.frame()
        queued = [e for e in frame["Entries"] if e["Role"] == "queue"]
        assert [q["Body"] for q in queued] == ["resume this", "cancel this", "/raw"]
        await chat.handle({"Kind": "takeback"})
        assert {"Kind": "draft", "Value": "//raw"} in chat.frame()["Events"]
        await chat.handle({"Kind": "cancel-queue", "ID": queued[1]["ID"]})
        await chat.handle({"Kind": "stop"})
        await idle(chat)
        stopped = chat.frame()
        assert any(e.get("Stopped") for e in stopped["Entries"])
        assert prompts == ["go"] and chat._queue_paused
        assert stopped["Pane"]["queued"] == 1
        await chat.handle({"Kind": "resume"})
        await idle(chat)
        assert prompts == ["go", "resume this"]
        assert chat.frame()["Pane"]["queued"] == 0


async def test_stall_pauses_queued_prompts(running, tmp_path, monkeypatch):
    (tmp_path / "a").write_text("unchanged")
    started, release = asyncio.Event(), asyncio.Event()
    notifications = []
    requests = 0

    async def stream(messages):
        nonlocal requests
        requests += 1
        if requests == 1:
            started.set()
            await release.wait()
        if requests <= 3:
            for i in range(13):
                yield dict(
                    kind="tool_call", index=i, id=str(i), name="read_file", arguments='{"path":"a"}'
                )
        else:
            yield {"kind": "content", "chunk": "Follow-up"}

    async with running(stream=stream) as chat:
        monkeypatch.setattr(chat, "_notify", notifications.append)
        monkeypatch.setattr(chat, "_turn_ran_long", lambda *args: True)
        await chat.handle({"Kind": "submit", "Value": "go"})
        await asyncio.wait_for(started.wait(), 5)
        await chat.handle({"Kind": "submit", "Value": "follow-up"})
        release.set()
        await idle(chat)
        assert requests == 3 and chat._queue_paused
        assert notifications == ["paused"]
        assert chat._last_reply_outcome == "Paused"
        await chat.handle({"Kind": "resume"})
        await idle(chat)
        assert requests == 4 and not chat._queue


async def test_permission_dialog_stale_answers_and_new_conversation_reset(running):
    async with running() as chat:
        first = await open_dialog(chat, "/permissions", "permissions")
        await answer(chat, first, "")
        second = await open_dialog(chat, "/permissions", "permissions")
        await chat.handle(
            {"Kind": "answer", "ID": first["ID"], "Value": "apply", "Values": ["all"]}
        )
        assert chat.frame()["Dialog"]["ID"] == second["ID"] and not chat._allow_all
        await chat.handle({"Kind": "submit", "Value": "draft while modal"})
        assert {"Kind": "draft", "Value": "draft while modal"} in chat.frame()["Events"]
        updated = await answer(chat, second, "apply", "all")
        assert updated["Pane"]["allow_all"]
        assert not (await submit(chat, "/new"))["Pane"]["allow_all"]


async def test_pane_expands_tools_without_toggling(running):
    async with running() as chat:
        assert not chat.frame()["Tools"]
        for _ in range(2):
            await chat.handle({"Kind": "tools", "Value": "expand"})
            assert chat.frame()["Tools"]
        await chat.handle({"Kind": "tools"})
        assert not chat.frame()["Tools"]


async def test_theme_reasoning_and_pane_settings_survive_relaunch(running, tmp_path):
    async with running() as chat:
        dialog = await open_dialog(chat, "/theme", "theme")
        theme = next(row["ID"] for row in dialog["Rows"] if not row["Selected"])
        assert (await answer(chat, dialog, theme))["Theme"] == theme
        await submit(chat, "/effort high")
        await submit(chat, "/thinking show")
        await submit(chat, "/autocompact 76%")
        await submit(chat, "/pane on")
        invalid = await submit(chat, "/thinking invalid")
        assert {"Kind": "draft", "Value": "/thinking invalid"} in invalid["Events"]
        assert invalid["Thinking"] == "show"
        await chat.handle({"Kind": "tools"})
        assert chat.frame()["Tools"]
        await chat.handle({"Kind": "resize", "Value": "140x40"})
        await chat.handle({"Kind": "pane"})
        assert not chat.frame()["ShowPane"]
    settings = tomllib.loads((tmp_path / "config.toml").read_text())
    assert settings["tui_theme"] == theme
    assert settings["tui_reasoning"]["demo"]["effort"] == "high"
    assert settings["tui_thinking_display"] == "show"
    assert settings["tui_auto_compact_threshold"] == 0.76
    assert not settings["tui_side_pane"]
    async with running() as fresh:
        assert fresh.frame()["Thinking"] == "show"
        assert not fresh.frame()["Tools"]


async def sampling(chat, name, value, model="demo"):
    await chat.handle({"Kind": "sampling", "ID": name, "Value": value, "Values": [model]})
    frame = chat.frame()
    assert any(event["Kind"] == "toast" for event in frame["Events"])
    return frame["Sampling"]


async def test_sampling_overrides_only_chat_and_reverts_to_defaults(running, monkeypatch, tmp_path):
    requests = []

    async def record(**kwargs):
        requests.append(kwargs["request_options"])
        yield {"kind": "content", "chunk": "response"}

    monkeypatch.setattr("drove.tui.app.stream_chat_events", record)
    async with running() as chat:
        monkeypatch.delattr(chat, "_stream_chat")  # Exercise the real chat request builder.
        assert chat.frame()["Sampling"] == {}
        await submit(chat, "default")
        assert requests == [{}]
        await submit(chat, "/effort high")
        config = tmp_path / "config.toml"
        before = config.read_bytes()
        assert await sampling(chat, "temperature", "0") == {"temperature": 0}
        overrides = {"temperature": 0, "top_p": 0.75}
        assert await sampling(chat, "top_p", "0.75") == overrides
        assert config.read_bytes() == before
        await submit(chat, "with overrides")
        reasoning = {"reasoning_effort": "high"}
        assert requests[-1] == reasoning | overrides
        assert [event async for event in chat._stream_summary(chat._history)]
        assert requests[-1] == reasoning | {"cache_prompt": False}
        assert await sampling(chat, "temperature", "") == {"top_p": 0.75}
        assert await sampling(chat, "top_p", "") == {}
        await submit(chat, "reset")
        assert requests[-1] == reasoning


async def test_sampling_rejects_invalid_and_stale_changes_but_not_busy_ones(running, monkeypatch):
    async def models(*args):
        return [ChatModel("demo"), ChatModel("second")]

    monkeypatch.setattr("drove.tui.fetch_models_async", models)
    async with running() as chat:
        assert await sampling(chat, "temperature", "2") == {"temperature": 2}
        expected = {"temperature": 2, "top_p": 1}
        assert await sampling(chat, "top_p", "1") == expected
        for name, value in [
            ("model", "1"),
            ("temperature", "-0.1"),
            ("temperature", "2.01"),
            ("temperature", "nan"),
            ("temperature", "bad"),
            ("temperature", "0.5_1"),
            ("top_p", "inf"),
            ("top_p", "0"),
            ("top_p", "1.1"),
        ]:
            assert await sampling(chat, name, value) == expected
        await chat.handle({"Kind": "submit", "Value": "busy"})
        assert chat.is_generating
        await chat.handle({"Kind": "sampling", "ID": "top_p", "Value": "0.9", "Values": ["demo"]})
        assert chat.is_generating
        assert chat._chat_request_options("demo")["top_p"] == 0.9
        assert await sampling(chat, "top_p", "1") == expected
        await idle(chat)
        dialog = await open_dialog(chat, "/model", "model")
        assert (await answer(chat, dialog, "second"))["Sampling"] == {}
        assert await sampling(chat, "top_p", "0.5") == {}
        assert await sampling(chat, "top_p", "0.5", "second") == {"top_p": 0.5}
        dialog = await open_dialog(chat, "/model", "model")
        assert (await answer(chat, dialog, "demo"))["Sampling"] == expected
    async with running() as fresh:
        assert fresh.frame()["Sampling"] == {}


def tool_then_reply(requests, name, arguments):
    async def stream(messages):
        requests.append([dict(m) for m in messages])
        if len(requests) == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "c1",
                "name": name,
                "arguments": arguments,
            }
        else:
            yield {"kind": "content", "chunk": "final answer"}

    return stream


async def test_denying_inline_tool_does_not_execute_and_preserves_agent_loop(running, tmp_path):
    requests = []
    args = json.dumps({"path": "change.txt", "content": "new text"})
    async with running(stream=tool_then_reply(requests, "write_file", args)) as chat:
        dialog = await open_dialog(chat, "please edit", "approval")
        assert dialog["Inline"] and dialog["Title"] == "⚡ Write change.txt (+1 new)?"
        assert "+new text" in dialog["Body"] and "{" not in dialog["Body"]
        result = await answer(chat, dialog, "deny-once")
        assert not (tmp_path / "change.txt").exists()
        [tool] = [e for e in result["Entries"] if e["Role"] == "tool"]
        assert tool["State"] == "denied" and TOOL_DENIED in tool["Body"]
        assert requests[1][-1]["content"] == TOOL_DENIED
        assert result["Dialog"] is None


async def test_in_progress_tool_output_and_final_result(running, monkeypatch):
    release = threading.Event()
    requests = []

    def execute(name, arguments, on_output=None, **kwargs):
        on_output("line one\nline two\n")
        assert release.wait(5)
        return "tool output"

    monkeypatch.setattr("drove.tui.execute_tool", execute)
    stream = tool_then_reply(requests, "read_file", '{"path":"file.py"}')
    async with running(stream=stream) as chat:
        timer = asyncio.create_task(chat.tick())
        try:
            await chat.handle({"Kind": "submit", "Value": "read"})
            await until(lambda: chat._live_tail)
            [row] = [e for e in chat.frame()["Entries"] if e["Role"] == "tool"]
            assert row["State"] == "running"
            assert "line two" in row["Tail"] and "line one" in row["Body"]
        finally:
            release.set()
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)
        await idle(chat)
        finished = chat.frame()
        [tool] = [e for e in finished["Entries"] if e["Role"] == "tool"]
        assert tool["ID"] == row["ID"] and tool["State"] == "done"
        assert "tool output" in tool["Body"] and not tool["Tail"]
        assert requests[1][-1]["content"] == "tool output"


async def test_paste_attach_remove_and_keep_image_data_out_of_frames(
    running, monkeypatch, tmp_path
):
    async def catalog(*args):
        return [ChatModel("demo", capabilities=("vision",))]

    monkeypatch.setattr("drove.tui.fetch_models_async", catalog)
    path = tmp_path / "photo.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x02" * 32)
    async with running() as chat:
        await chat.handle({"Kind": "paste", "Value": str(path)})
        [chip] = chat.frame()["Images"]
        assert chip["Label"] == path.name
        await chat.handle({"Kind": "remove-image", "ID": chip["ID"]})
        assert not chat.frame()["Images"]
        await submit(chat, "/image photo.png")
        result = await submit(chat, "describe")
        image = chat._history[1]["content"][1]
        assert image["type"] == "image" and image["name"] == path.name
        assert image["asset"] not in json.dumps(result)
        assert "data:image/png;base64" not in json.dumps(result)
        assert not result["Images"]


@pytest.mark.parametrize("kind", ["submit", "resume"])
async def test_quit_during_submission_check_never_starts_an_image_request(
    running, monkeypatch, kind
):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def lookup(*args):
        entered.set()
        await finish.wait()
        return [ChatModel("demo", capabilities=("vision",))]

    async with running() as chat:
        images = (ImageAttachment("photo.png", "png", b"private bytes"),)
        if kind == "resume":
            chat._enqueue("describe", images=images)
            chat._queue_paused = True
        else:
            chat._reattach(images)
        monkeypatch.setattr("drove.tui.fetch_models_async", lookup)
        pending = asyncio.create_task(chat.handle({"Kind": kind, "Value": "describe"}))
        await asyncio.wait_for(entered.wait(), 2)
        await chat.handle({"Kind": "quit"})
        finish.set()
        await pending
        assert chat.closed.is_set() and not chat._has_turns()


async def test_shared_and_private_shell_results(running, monkeypatch):
    def shell(command, cwd, **kwargs):
        return UserCommandResult(command, f"output from {command}", 0, "exited")

    monkeypatch.setattr("drove.tui.run_user_command", shell)
    async with running() as chat:
        for text in ("!shared", "!!private"):
            result = await submit(chat, text)
            [entry] = result["Entries"]
            assert entry["Role"] == "shell" and entry["State"] == "done"
            assert "output from" in entry["Body"]
        await submit(chat, "explain")
        history = json.dumps(chat._history)
        assert "output from shared" in history and "output from private" not in history


async def test_restore_cannot_switch_session_or_race_shutdown(running, monkeypatch):
    from drove.tui.app import ChatApp

    entered, finish = asyncio.Event(), asyncio.Event()

    async def restore(self, count):
        entered.set()
        await finish.wait()

    monkeypatch.setattr(ChatApp, "_undo", restore)
    async with running() as chat:
        original = chat._session
        await chat.handle({"Kind": "submit", "Value": "/undo"})
        await asyncio.wait_for(entered.wait(), 2)
        await chat.handle({"Kind": "command", "Value": "/new"})
        await chat.handle({"Kind": "submit", "Value": "second"})
        assert chat._session is original and not chat.is_generating
        assert {"Kind": "draft", "Value": "second"} in chat.frame()["Events"]
        quit_task = asyncio.create_task(chat.action_quit())
        await asyncio.sleep(0)
        assert not chat.closed.is_set()
        finish.set()
        await asyncio.wait_for(quit_task, 2)
        assert chat.closed.is_set()


async def test_dashboard_counts_tool_arguments_and_freezes_at_approval(running):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def stream(messages):
        if messages[-1]["role"] == "tool":
            yield {"kind": "content", "chunk": "done"}
            return
        yield {
            "kind": "tool_call",
            "index": 0,
            "id": "c1",
            "name": "write_file",
            "arguments": '{"path":"test.txt",',
        }
        yield {"kind": "tool_call", "index": 0, "arguments": '"content":'}
        entered.set()
        await finish.wait()
        yield {"kind": "tool_call", "index": 0, "arguments": '"text"}'}

    async with running(stream=stream) as chat:
        await chat.handle({"Kind": "submit", "Value": "edit"})
        await asyncio.wait_for(entered.wait(), 2)
        frame = chat.frame()
        assert frame["Activity"].startswith("Preparing write_file") and not frame["Phase"]
        live = frame["Stream"]
        assert live["Active"] and live["Events"] == 2

        finish.set()
        await until(lambda: chat.dialogs)
        frame = chat.frame()
        finished = frame["Stream"]
        assert not finished["Active"] and finished["ID"] == live["ID"]
        assert finished["Events"] == 3 and finished["Span"] >= live["Span"]
        assert chat.frame()["Stream"] == finished
        follow_up = (await answer(chat, frame["Dialog"], "deny-once"))["Stream"]
        assert follow_up["ID"] != finished["ID"]
        assert not follow_up["Active"] and follow_up["Events"] == 1


async def test_dashboard_keeps_coalesced_final_burst_and_resets(running):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def stream(messages):
        yield {"kind": "thinking", "chunk": "first"}
        entered.set()
        await finish.wait()
        for i in range(10):
            yield {"kind": "content", "chunk": str(i)}

    async with running(stream=stream) as chat:
        await chat.handle({"Kind": "submit", "Value": "burst"})
        await asyncio.wait_for(entered.wait(), 2)
        live = chat.frame()["Stream"]
        assert live["Active"] and live["Events"] == 1
        finish.set()
        await idle(chat)
        # No delivery between the last ten deltas and the idle frame.
        done = chat.frame()["Stream"]
        assert done["ID"] == live["ID"] and done["Events"] == 11 and not done["Active"]
        assert (await submit(chat, "/new"))["Stream"] == {}


async def test_plan_command_opens_live_plan_dialog_and_preserves_on_off(running):
    step = "Review every section in the side panel and make sure long plans read cleanly"
    calls = 0

    async def stream(messages):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "todo_1",
                "name": "todo_write",
                "arguments": json.dumps(
                    {
                        "todos": [
                            {"content": step, "status": "in_progress"},
                            {"content": "Verify tests", "status": "pending"},
                        ]
                    }
                ),
            }
        else:
            yield {"kind": "content", "chunk": "Planned."}

    async with running(stream=stream) as chat:
        dialog = await open_dialog(chat, "/plan", "details")
        assert dialog["Title"] == "Plan"
        assert dialog["PlanView"] is True
        assert dialog["Value"] == "off"
        assert "No active plan yet." in dialog["Body"]
        assert not chat._plan_mode
        await answer(chat, dialog, "")

        await submit(chat, "/plan on")
        assert chat._plan_mode
        await submit(chat, "build a plan")

        dialog = await open_dialog(chat, "/plan", "details")
        assert dialog["PlanView"] is True
        assert dialog["Value"] == "on"
        assert step in dialog["Body"]
        assert chat.frame()["Pane"]["plan"][0]["content"] == step
        await answer(chat, dialog, "")

        await submit(chat, "/plan off")
        assert not chat._plan_mode


async def test_terminal_approval_ignores_saved_rules(running, tmp_path):
    requests = []
    args = json.dumps({"command": "cd .. && echo hello", "terminal": "handoff"})
    stream = tool_then_reply(requests, "shell_execute", args)
    rule = make_rule("shell_execute", "cd .. && echo hello", tmp_path).token()
    (tmp_path / "config.toml").write_text(f"allowed_tools = [{json.dumps(rule)}]")
    async with running(stream=stream) as chat:
        assert "tools" not in chat._chat_request_options("demo")
        chat.shell.supported = True
        tools = chat._chat_request_options("demo")["tools"]
        shell = next(t["function"] for t in tools if t["function"]["name"] == "shell_execute")
        prop = shell["parameters"]["properties"]["terminal"]
        assert prop["enum"] == ["handoff", "reuse"]
        dialog = await open_dialog(chat, "please run", "approval")
        assert dialog["Title"] == "⚡ Open the interactive shell for this command?"
        assert dialog["Body"].endswith("\n\n$ cd .. && echo hello")
        await answer(chat, dialog, "deny-once")
        assert requests[1][-1]["content"] == TOOL_DENIED


@pytest.fixture
def reusing(running, tmp_path):
    """A chat with an open shell where every message makes the model reuse it."""

    @asynccontextmanager
    async def create(*, release=None, **options):
        async def stream(messages):
            if release is not None:
                await release.wait()
            if messages[-1]["role"] == "tool":
                yield {"kind": "content", "chunk": "done"}
                return
            arguments = json.dumps({"command": "echo ran", "terminal": "reuse"})
            yield {
                "kind": "tool_call",
                "index": 0,
                "id": "c1",
                "name": "shell_execute",
                "arguments": arguments,
            }

        async with running(stream=stream, **options) as chat:
            chat.shell.supported = True
            chat.shell._session = TerminalSession(tmp_path)
            try:
                yield chat
            finally:
                chat.shell.close()

    return create


def ran(chat):
    return "ran" in chat._history[-2]["content"]


@pytest.mark.parametrize(
    "options",
    [
        {"allow_all": True},
        {"skip_permissions": True},
        {"tool_permissions": {"terminal": "allow"}},
        {"skip_permissions": True, "tool_permissions": {"terminal": "ask"}},
    ],
)
async def test_shell_requests_run_without_asking(reusing, options):
    async with reusing(**options) as chat:
        frame = await submit(chat, "go")
        assert ran(chat) and frame["Dialog"] is None


@pytest.mark.parametrize(
    ("options", "offered"),
    [
        ({}, ["allow-once", "deny-once", "allow-session", "allow-all"]),
        ({"tool_permissions": {"terminal": "once"}}, ["allow-session", "deny-once"]),
        ({"tool_permissions": {"terminal": "ask"}}, ["allow-once", "deny-once"]),
        (
            {"allow_all": True, "tool_permissions": {"terminal": "ask"}},
            ["allow-once", "deny-once"],
        ),
        # Or the model could get around a denied command by asking for this shell.
        (
            {"allow_all": True, "tool_permissions": {"shell_execute": "ask"}},
            ["allow-once", "deny-once"],
        ),
    ],
)
async def test_shell_requests_offer_only_choices_that_last(reusing, options, offered):
    async with reusing(**options) as chat:
        for _ in range(2):
            dialog = await open_dialog(chat, "go", "approval")
            assert [row["ID"] for row in dialog["Rows"]] == offered
            await answer(chat, dialog, "deny-once")
            assert not ran(chat)


@pytest.mark.parametrize("access", ["default", "once"])
async def test_shell_approval_lasts_until_the_shell_closes_or_permissions_say_ask(reusing, access):
    async with reusing(tool_permissions={"terminal": access}) as chat:
        dialog = await open_dialog(chat, "go", "approval")
        await answer(chat, dialog, "allow-session")
        assert ran(chat)
        assert (await submit(chat, "again"))["Dialog"] is None and ran(chat)

        editor = await open_dialog(chat, "/permissions", "permissions")
        terminal = next(row for row in editor["Settings"] if row["ID"] == "terminal")
        assert terminal["Standard"] == "allowed until this shell closes" and terminal["Approved"]
        ask = json.dumps({"access": {"terminal": "ask"}})
        await answer(chat, editor, "apply", "rules", ask)
        await answer(chat, await open_dialog(chat, "go", "approval"), "deny-once")
        assert not ran(chat)

        editor = await open_dialog(chat, "/permissions", "permissions")
        await answer(chat, editor, "apply", "rules", json.dumps({"access": {"terminal": access}}))
        chat.shell.close()
        chat.shell._session = TerminalSession(chat._cwd)
        await answer(chat, await open_dialog(chat, "go", "approval"), "deny-once")


async def test_pending_approval_cannot_run_in_a_replacement_shell(reusing, monkeypatch):
    async with reusing(tool_permissions={"terminal": "once"}) as chat:
        chat.shell._session.trusted = True
        pending, release = asyncio.Event(), asyncio.Event()

        async def hold_snapshot(turn):
            pending.set()
            await release.wait()

        monkeypatch.setattr(chat, "_await_snapshot", hold_snapshot)
        await chat.handle({"Kind": "submit", "Value": "go"})
        await until(pending.is_set)
        await chat.handle({"Kind": "command", "Value": "/shell close"})
        await until(lambda: not chat.shell.active)
        chat.shell._session = TerminalSession(chat._cwd)
        release.set()
        await idle(chat)
        assert "shell changed after approval" in chat._history[-2]["content"]
        assert not chat.shell.trusted


@pytest.mark.parametrize(
    ("options", "long", "during", "after"),
    [
        ({}, True, ["shell"], []),
        ({}, False, [], ["approval"]),
        ({"allow_all": True}, True, ["shell"], []),
    ],
    ids=["long-reply", "becomes-long", "allowed"],
)
async def test_shell_request_during_a_visit_signals_once(
    reusing, monkeypatch, options, long, during, after
):
    async with reusing(**options) as chat:
        sent = []
        monkeypatch.setattr(chat, "_notify", sent.append)
        monkeypatch.setattr(chat, "_turn_ran_long", lambda turn, now: long)
        async with chat.shell._using:  # The user is in the shell.
            await chat.handle({"Kind": "submit", "Value": "go"})
            await until(lambda: chat.shell._using._waiters)
            assert sent == during
            sent.clear()
            long = True
        if not options:
            await until(lambda: chat.dialogs)
            assert sent == after
            await answer(chat, chat.frame()["Dialog"], "deny-once")
        await idle(chat)
        assert sent == [*after, "done"]


async def test_allow_all_from_a_shell_request_covers_the_next_one(reusing):
    async with reusing() as chat:
        frame = await answer(chat, await open_dialog(chat, "go", "approval"), "allow-all")
        assert ran(chat) and "Allow all tools · this conversation" in frame["Status"]
        assert (await submit(chat, "again"))["Dialog"] is None and ran(chat)


async def test_terminal_request_waits_for_permission_edits_even_when_skipping(reusing):
    release = asyncio.Event()
    async with reusing(release=release, skip_permissions=True) as chat:
        await chat.handle({"Kind": "submit", "Value": "go"})
        editor = await open_dialog(chat, "/permissions", "permissions")
        assert "no tool asks" in editor["Body"]
        release.set()
        await until(lambda: chat.dialogs[-1].dialog.hint)
        assert chat.frame()["Dialog"]["ID"] == editor["ID"]  # The screen is still the editor's.
        await answer(chat, editor, "")
        assert ran(chat)


@pytest.mark.parametrize("mode", ["handoff", "reuse"])
async def test_existing_shell_approval_shows_only_user_the_live_directory(running, tmp_path, mode):
    requests = []
    args = json.dumps({"command": "pwd", "terminal": mode})
    stream = tool_then_reply(requests, "shell_execute", args)
    directory = tmp_path / "private-directory"
    directory.mkdir()
    async with running(stream=stream) as chat:
        chat.shell.supported = True
        chat.shell._session = TerminalSession(tmp_path)
        try:
            assert await chat.shell._session.reuse("cd private-directory", 5) == (0, "")
            dialog = await open_dialog(chat, "please run", "approval")
            assert f"In {directory.resolve()}" in dialog["Body"]
            await answer(chat, dialog, "deny-once")
            assert "private-directory" not in json.dumps(requests)
        finally:
            chat.shell.close()


@pytest.mark.parametrize("plan", [True, False])
async def test_terminal_requires_capable_client_and_writable_mode(running, plan, tmp_path):
    requests = []
    args = json.dumps({"command": "touch unexpected", "terminal": "handoff"})
    stream = tool_then_reply(requests, "shell_execute", args)
    async with running(stream=stream, plan_mode=plan, skip_permissions=True) as chat:
        chat.shell.supported = plan
        options = chat._chat_request_options("demo")
        if plan:
            names = {t["function"]["name"] for t in options["tools"]}
            assert "read_file" in names
            assert not names & {"shell_execute", "write_file", "edit_file"}
        else:
            assert "tools" not in options
        for text in ("/shell", "please run"):
            frame = await submit(chat, text)
            assert all(e["Kind"] != "terminal-start" for e in frame["Events"])
            assert frame["Dialog"] is None
        assert not (tmp_path / "unexpected").exists()
        assert ("plan mode" if plan else "update the go chat client") in requests[1][-1][
            "content"
        ].lower()
