"""Reversible harness experiments. Never mutate the shared tool schemas."""

import json
import os
import re
from itertools import chain
from typing import Any
from uuid import uuid4

from drove.tool_policy import cap_middle_output, cap_prefix

PREVIEW_BYTES = 2048
_DIAGNOSTIC = re.compile(r"\b(?:warn(?:ing)?|error|fatal)\b", re.I)

_OUTPUT_TOOL = {
    "type": "function",
    "function": {
        "name": "read_tool_output",
        "description": (
            "Read a section of a saved shell result without rerunning the command. "
            "Use 1-based inclusive lines or 0-based character offset and limit."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "output_id": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1},
            },
            "required": ["output_id"],
        },
    },
}


def enabled(experiment: str) -> bool:
    return experiment in map(str.strip, os.getenv("DROVE_HARNESS_EXPERIMENTS", "").split(","))


def tool_definitions() -> list[dict[str, Any]]:
    from drove.tools import background_definitions

    tools = background_definitions()
    return [*tools, _OUTPUT_TOOL] if enabled("preview") else tools


def terminal_task(content: str) -> str | None:
    """A completed job can be recognized in legacy tool results too."""
    match = re.match(r"Task (\w+) status: (finished|timed out|failed|stopped)\b", content)
    return match[1] if match else None


def mark_output(message: dict[str, Any], call: dict[str, str], status: str) -> None:
    """Assign per-result handles. The model may reuse call IDs even within a session."""
    if status != "done":
        return
    content = message["content"]
    if call["name"] == "shell_execute" and enabled("preview"):
        if len(content.encode("utf-8", "surrogatepass")) > PREVIEW_BYTES:
            message["progress"] = {"output_id": uuid4().hex[:12]}
    elif call["name"] == "check_background_task" and enabled("wait"):
        if task_id := terminal_task(content):
            message["progress"] = {"terminal_task": task_id}


def shell_preview(content: str, output_id: str, limit: int | None = None) -> str:
    """Keep the saved result and exit status. Only the outgoing copy is shortened."""
    lines = content.splitlines()
    marker = (
        f"\n[… {len(lines)} lines, {len(content)} chars. "
        f"Use read_tool_output output_id={output_id} to inspect omitted text.]\n"
    )
    if _DIAGNOSTIC.search(content):
        diagnostics = ""
        for i, line in enumerate(lines, 1):
            if _DIAGNOSTIC.search(line):
                diagnostics += f"Line {i}: {line}\n"
                if len(diagnostics) >= 384:
                    break
        marker += cap_prefix(diagnostics.rstrip("\n"), 384) + "\n"
    budget = PREVIEW_BYTES if limit is None else min(limit, PREVIEW_BYTES)
    return cap_middle_output(content, budget, marker=marker)


def read_tool_output(
    arguments: str,
    history: list[dict[str, Any]],
    archives: list[dict[str, Any]],
) -> str:
    """Resolve a saved result in this conversation only. No path or command is accepted."""
    from drove.compaction import restore_tool_outputs
    from drove.tools import ToolFailure

    try:
        args = json.loads(arguments)
    except ValueError:
        args = None
    if not isinstance(args, dict) or not isinstance(output_id := args.pop("output_id", None), str):
        return ToolFailure("Error: provide the output_id from a shell preview.")
    lines = bool(args.keys() & {"start_line", "end_line"})
    valid = {"start_line", "end_line"} if lines else {"offset", "limit"}
    if not args.keys() <= valid or any(
        type(v) is not int or v < (0 if k == "offset" else 1) for k, v in args.items()
    ):
        return ToolFailure("Error: specify inclusive lines or an offset and limit.")

    # /undo can leave original tool outputs in storage. Only the retained
    # conversation and its summaries can authorize a lookup of a masked result.
    archived = (m for record in archives if record["kind"] == "summary" for m in record["messages"])
    matches = [
        m
        for m in chain(history, archived)
        if m["role"] == "tool" and m.get("progress", {}).get("output_id") == output_id
    ]
    if len(matches) == 1 and "output_key" in matches[0]["progress"]:
        # A repeated call ID can even have identical output. Select by handle
        # before the standard restoration check compares the output fingerprint.
        originals = [
            m
            for record in archives
            if record["kind"] == "tools"
            for m in record["messages"]
            if m.get("progress", {}).get("output_id") == output_id
        ]
        matches = restore_tool_outputs(matches, [{"kind": "tools", "messages": originals}])
    if len(matches) != 1 or "output_key" in matches[0]["progress"]:
        return ToolFailure("Error: no unique saved result for this output_id in this session.")
    text = matches[0]["content"]
    if lines:
        parts = text.splitlines(keepends=True)
        start = args.get("start_line", 1) - 1
        offset = sum(map(len, parts[:start]))
        section = "".join(parts[start : args.get("end_line")])
    else:
        offset = args.get("offset", 0)
        section = text[offset : offset + args.get("limit", len(text))]
    if not section:
        return ToolFailure("Error: requested range is empty or outside the saved result.")
    data = section.encode("utf-8", "surrogatepass")
    if len(data) <= PREVIEW_BYTES:
        return section
    page = data[: PREVIEW_BYTES - 64].decode("utf-8", errors="ignore")
    return f"{page}\n[More available from offset={offset + len(page)}.]"
