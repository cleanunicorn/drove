"""Frame preparation must leave completed output and queued image data alone."""

import pytest

from drove.chat_images import ImageAttachment
from drove.tui.go_client import ClientMessage, GoChat
from drove.tui.widgets import ShellCommandEntry


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = GoChat("http://localhost:9000", "demo", tmp_path, None)
    with app._context():
        yield app


async def test_completed_tools_are_reused_while_new_output_streams(chat, monkeypatch):
    bubble = ClientMessage("assistant", "")
    await chat._display_item(bubble)
    tool = await bubble.append_tool_call("shell_execute", '{"command":"ls"}', "first")
    shell = ShellCommandEntry("echo second", shared=False)
    shell.start()
    shell.finish_command("exit 0", "second\n", "second", "done")
    await chat._display_item(shell)
    reply = ClientMessage("assistant", "new")
    await chat._display_item(reply)
    frame = chat.frame()
    assert "first" in frame["Entries"][1]["SearchText"]
    assert "second" in frame["Entries"][2]["Tail"]

    def no_rebuild():
        pytest.fail("Reformatted an unchanged tool")

    for entry in (tool, shell):
        monkeypatch.setattr(entry, "_body_text", no_rebuild)
        monkeypatch.setattr(entry, "_title_text", no_rebuild)
        monkeypatch.setattr(entry, "search_text", no_rebuild)

    assert "Entries" not in chat.frame()
    await chat.handle({"Kind": "resize", "Value": "104x32"})
    await reply.append_text(" content")
    changed = chat.frame()
    assert changed["Start"] == 3
    assert [row["Body"] for row in changed["Entries"]] == ["new content"]


async def test_tool_cache_tracks_running_output_final_result_and_width(chat):
    bubble = ClientMessage("assistant", "")
    await chat._display_item(bubble)
    tool = await bubble.append_tool_call("read_file", "", preparing=True)
    assert chat.frame()["Entries"][-1]["State"] == "preparing"
    tool.arguments = '{"path":"README.md"}'
    tool.ready()
    assert "README.md" in chat.frame()["Entries"][0]["Body"]
    tool.start()
    tool._live_output = "partial"
    chat._live_tail = "part"
    assert chat.frame()["Entries"][0]["Tail"] == "part"
    tool._live_output = "more output"
    chat._live_tail = "more"
    assert "more output" in chat.frame()["Entries"][0]["Body"]
    tool.finish("complete", "done")
    final = chat.frame()["Entries"][0]
    assert not final["Active"] and final["State"] == "done"
    assert "complete" in final["Body"] and not final["Tail"]
    assert "Entries" not in chat.frame()
    await chat.handle({"Kind": "resize", "Value": "79x24"})
    narrow = chat.frame()["Entries"][0]
    assert final["Title"] == f"{tool.started_at:%H:%M:%S}  {narrow['Title']}"
    await chat.handle({"Kind": "resize", "Value": "80x24"})
    assert chat.frame()["Entries"] == [final]


async def test_cached_tools_do_not_outlive_discarded_replies_or_session_reset(chat):
    bubble = ClientMessage("assistant", "")
    tool = await bubble.append_tool_call("read_file", "{}", "discard me")
    shell = ShellCommandEntry("true", shared=True)
    shell.finish_command("exit 0", "previous session", None, "done")
    await chat._display_item(bubble)
    await chat._display_item(shell)
    chat.frame()
    await chat._discard(bubble)
    assert tool not in chat._finished_tools
    assert [row["Role"] for row in chat.frame()["Entries"]] == ["shell"]
    await chat._reset_transcript()
    assert not chat._finished_tools
    assert chat.frame()["Entries"] == []


async def test_queue_reuses_enqueue_text_until_taken_back_or_cancelled(chat, monkeypatch):
    image = ImageAttachment("photo.png", "png", b"private bytes")
    chat._enqueue("describe", images=(image,))
    chat._enqueue("next")

    def no_access(self):
        pytest.fail("Recomputed an image asset for display")

    monkeypatch.setattr(ImageAttachment, "part", no_access)
    first, second = chat.frame()["Entries"]
    assert first["Body"] == "describe\n[image: photo.png]"
    assert "Entries" not in chat.frame()
    await chat.handle({"Kind": "takeback"})
    chat._enqueue("replacement")
    update = chat.frame()
    assert update["Start"] == 1
    assert [row["Body"] for row in update["Entries"]] == ["replacement"]
    assert update["Entries"][0]["ID"] != second["ID"]
    await chat.handle({"Kind": "cancel-queue", "ID": first["ID"]})
    assert chat.frame()["Entries"] == update["Entries"]
    chat._clear_queue()
    assert chat.frame()["Entries"] == []
    assert not chat._queued_rows
