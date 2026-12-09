"""Session export: Markdown and HTML transcripts, default paths and no-overwrite writes."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pytest

from drove.compaction import TOOL_OUTPUT_DROPPED
from drove.session_export import (
    default_export_path,
    export_format_for,
    export_html,
    export_markdown,
    title_slug,
    write_export,
)
from drove.sessions import Session


def conversation() -> Session:
    return Session(
        "org/model:Q4",
        "20261209-101500-000000-abcdef12",
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "List files with ``` fences"},
            {
                "role": "assistant",
                "content": "",
                "thinking": "I should look.</details><script>alert(1)</script>",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "a.txt\nb.txt"},
            {"role": "assistant", "content": "Two files: a.txt and b.txt.", "model": "other"},
            {"role": "user", "content": "Thanks <b>"},
            {"role": "assistant", "content": None, "stopped": True},
        ],
        system_prompt="Be brief.",
        endpoint="https://example.test",
        cwd="/work/project",
        name="File listing",
    )


def test_markdown_contains_every_part_in_order() -> None:
    text = export_markdown(conversation())
    expected = [
        "# File listing",
        "/work/project",
        "## System prompt",
        "Be brief.",
        "## User",
        "List files with ``` fences",
        "<details><summary>Thinking</summary>",
        "I should look.</details>",
        "**Tool call:** `list_dir`",
        '{"path": "."}',
        "**Tool result:** `list_dir`",
        "a.txt\nb.txt",
        "## Assistant · `other`",
        "Two files: a.txt and b.txt.",
        "Thanks <b>",
        "(stopped)",
    ]
    positions = [text.index(part) for part in expected]
    assert positions == sorted(positions)


def test_markdown_fences_outgrow_backticks_inside_the_content() -> None:
    session = Session("m", "1", [{"role": "tool", "tool_call_id": "x", "content": "a ```` b"}])
    text = export_markdown(session)
    assert "`````\na ```` b\n`````" in text


def test_markdown_thinking_cannot_close_its_details_block() -> None:
    text = export_markdown(conversation())
    block = text[text.index("<details>") :]
    fence_open = block.index("```")
    assert block.index("</details>") > fence_open  # the planted tag is inside the fence
    assert block.count("\n</details>") == 1


def test_html_is_self_contained_and_escapes_everything() -> None:
    session = conversation()
    session.name = "<img src=x onerror=alert(1)>"
    page = export_html(session)
    assert "<script" not in page
    assert "<img" not in page
    assert "<b>" not in page
    assert html.escape("<script>alert(1)</script>") in page
    assert html.escape(session.name) in page
    assert not re.search(r"""(src|href)=["']?https?:""", page)
    assert "default-src 'none'" in page
    for part in ["Be brief.", "list_dir", "a.txt\nb.txt", "Two files", "Thinking", "(stopped)"]:
        assert html.escape(part) in page


def test_default_path_uses_title_slug_and_id(tmp_path: Path) -> None:
    session = conversation()
    assert default_export_path(session, "md", tmp_path) == (
        tmp_path / "file-listing-20261209-101500-000000-abcdef12.md"
    )
    assert title_slug("  ¿Qué? ../../etc  ") == "qu-etc"
    assert title_slug("日本語") == "session"


@pytest.mark.parametrize(
    "path,fmt,expected",
    [
        (None, None, "md"),
        (Path("chat.html"), None, "html"),
        (Path("chat.HTM"), None, "html"),
        (Path("chat.txt"), None, "md"),
        (Path("chat.html"), "md", "md"),
        (None, "HTML", "html"),
        (None, "markdown", "md"),
    ],
)
def test_export_format_resolution(path: Path | None, fmt: str | None, expected: str) -> None:
    assert export_format_for(path, fmt) == expected


def test_unknown_export_format_is_rejected() -> None:
    with pytest.raises(ValueError, match="md or html"):
        export_format_for(None, "pdf")


def test_write_export_refuses_to_overwrite_unless_forced(tmp_path: Path) -> None:
    target = tmp_path / "chat.md"
    write_export(target, "first")
    with pytest.raises(FileExistsError):
        write_export(target, "second")
    assert target.read_text() == "first"
    write_export(target, "second", force=True)
    assert target.read_text() == "second"


def test_image_messages_export_their_text_and_image_placeholders() -> None:
    session = Session("m", "20261209-101500-000000-abcdef12", [])
    session.messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image", "asset": "a" * 64 + ".png", "name": "cat.png"},
            ],
        }
    )
    assert "What is this?\n[image: cat.png]" in export_markdown(session)
    page = export_html(session)
    assert "What is this?\n[image: cat.png]" in page and "'type'" not in page


def test_export_includes_compacted_turns_and_original_tool_output() -> None:
    session = Session("m", "20261209-101500-000000-abcdef12", [])
    call = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    session.messages = [
        {"role": "system", "content": "Be brief.", "summary": "They asked about X."},
        {"role": "user", "content": "kept question"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": TOOL_OUTPUT_DROPPED},
    ]
    session.compactions = [
        {
            "kind": "summary",
            "at": "t",
            "messages": [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
            ],
        },
        {
            "kind": "tools",
            "at": "t",
            "messages": [{"role": "tool", "tool_call_id": "c1", "content": "full output"}],
        },
    ]
    session.name = "Compacted chat"  # keep the first question out of the title
    text = export_markdown(session)
    order = ["Be brief.", "first question", "first answer", "kept question", "full output"]
    positions = [text.index(item) for item in order]
    assert positions == sorted(positions)
    assert TOOL_OUTPUT_DROPPED not in text
    assert "full output" in export_html(session)
