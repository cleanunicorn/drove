"""Keep full captured tool results in the conversation and send excerpts on demand."""

import hashlib
import json
import re
from collections.abc import Iterator
from typing import Any

from drove.tool_policy import TRUNCATION_NOTICE, cap_output
from drove.tools import OUTPUT_QUERY_LIMIT, ToolFailure

# Excerpts fit under the same threshold, so they never need a second handle.
INLINE_CHARS = 4096
_PREVIEW_END = 512


def output_key(content: str) -> str:
    """Key the actual captured text. Call IDs may repeat across model requests."""
    return hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()


def output_id(content: str) -> str:
    return output_key(content)[:16]


def preview_output(content: str, *, focus_line: int | None = None) -> str:
    """Keep both ends for diagnostics, or whole numbered lines around a search hit."""
    if len(content) <= INLINE_CHARS:
        return content
    if type(focus_line) is int and 1 <= focus_line <= len(content):
        # Only default numbered reads have a focus. Give the hit and its
        # following lines most of the budget, with up to two lines of context.
        rows = content.split("\n")
        hit = focus_line - 1
        if hit < len(rows) and rows[hit].startswith(f"{focus_line}| "):
            start = max(0, hit - 2)
            if len("\n".join(rows[start:hit])) > 200:
                start = hit
            end = start
            remaining = 2 * _PREVIEW_END
            while end < len(rows) and len(rows[end]) <= remaining:
                remaining -= len(rows[end]) + 1
                end += 1
            if end > hit:
                prefix = "…\n" if start else ""
                excerpt = "\n".join(rows[start:end])
                # Lines past the capture are not searchable in the saved output.
                if end < len(rows) and rows[-1].startswith("[more lines: "):
                    excerpt += f"\n…\n{rows[-1]}"
                return (
                    f"{prefix}{excerpt}\n[File preview. Use read_tool_output with "
                    f"output_id={output_id(content)} and query or start_line/end_line for more.]"
                )
    lines = content.count("\n") + int(not content.endswith("\n"))
    line_count = "1 line" if lines == 1 else f"{lines} lines"
    truncated = ", capture truncated" if TRUNCATION_NOTICE in content else ""
    return (
        f"[Preview of {line_count}, {len(content)} characters{truncated}. "
        f"Use read_tool_output with output_id={output_id(content)} and query or "
        "start_line/end_line for specific details.]\n"
        f"{content[:_PREVIEW_END]}\n…\n{content[-_PREVIEW_END:]}"
    )


def _lookup(
    handle: str, history: list[dict[str, Any]], compactions: list[dict[str, Any]]
) -> str | None:
    """Only search tool messages in this conversation, including its own archives."""
    # /undo can leave a tools archive shared by kept and discarded turns.
    # Its placeholder must survive in live history or a later summary archive.
    referenced = False
    for record in ({"messages": history}, *reversed(compactions)):
        if record.get("kind") == "tools" and not referenced:
            continue
        for message in reversed(record["messages"]):
            if message.get("role") != "tool":
                continue
            key = message.get("progress", {}).get("output_key")
            if isinstance(key, str) and key.startswith(handle):
                referenced = True
            content = message.get("content")
            if isinstance(content, str) and len(content) > INLINE_CHARS:
                # Older archives can predate today's capture limits.
                content = cap_output(content)
                if output_id(content) == handle:
                    return content
    return None


def _rows(
    lines: list[str], start: int, end: int, column: int, query: str | None
) -> Iterator[tuple[int, int, str]]:
    """Yield one-based line and column coordinates, and just the requested text."""
    for number in range(start, min(end, len(lines)) + 1):
        line = lines[number - 1]
        offset = column - 1 if number == start else 0
        if query is None:
            yield number, offset + 1, line[offset:]
            continue
        # A match deep in a minified document must appear on the first page.
        while (hit := line.find(query, offset)) >= 0:
            left = max(offset, hit - 120)
            right = hit + len(query) + 120
            yield number, left + 1, line[left:right] + ("…" if right < len(line) else "")
            # Include matches crossing the right edge, but skip hits already shown.
            offset = right - len(query) + 1


def _page(rows: Iterator[tuple[int, int, str]]) -> str:
    remaining = INLINE_CHARS - 96  # Leave room for the continuation hint.
    page: list[str] = []
    for number, column, text in rows:
        label = f"{number}| " if column == 1 else f"{number}:{column}| "
        # A numbered read_file starting at line 1 already carries the same
        # coordinates. Keep distinct file numbers when the read began later.
        if column == 1 and text.startswith(label):
            label = ""
        if len(label) + len(text) > remaining:
            # Keep lines whole where possible. A single huge line advances by column.
            if not page:
                used = remaining - len(label)
                page.append(label + text[:used])
                column += used
            page.append(
                f"[Continue with the same filters and start_line={number}, start_column={column}.]"
            )
            break
        page.append(label + text)
        remaining -= len(label) + len(text) + 1
    return "\n".join(page) or "[No matching lines in the selected output.]"


def read_tool_output(
    arguments: str, history: list[dict[str, Any]], compactions: list[dict[str, Any]]
) -> str:
    """Select a bounded page by literal substring or inclusive captured line numbers."""
    try:
        args = json.loads(arguments)
    except ValueError:
        return ToolFailure("Error: invalid JSON arguments for read_tool_output")
    if not isinstance(args, dict):
        return ToolFailure("Error: arguments must be a JSON object")
    if args.keys() - {"output_id", "query", "start_line", "end_line", "start_column"}:
        return ToolFailure("Error: unexpected argument for read_tool_output")
    handle = args.get("output_id")
    if not isinstance(handle, str) or not re.fullmatch(r"[a-f0-9]{16}", handle):
        return ToolFailure("Error: use the output_id from a tool result preview")
    query = args.get("query")
    if "query" in args and (
        not isinstance(query, str) or not 1 <= len(query) <= OUTPUT_QUERY_LIMIT or "\n" in query
    ):
        return ToolFailure(f"Error: query must be one line of 1 to {OUTPUT_QUERY_LIMIT} characters")
    for key in ("start_line", "end_line", "start_column"):
        if key in args and (type(args[key]) is not int or args[key] < 1):
            return ToolFailure(f"Error: {key} must be a positive integer")
    content = _lookup(handle, history, compactions)
    if content is None:
        return ToolFailure("Error: output_id not found in this conversation")
    lines = content.removesuffix("\n").split("\n")
    start = args.get("start_line", 1)
    end = args.get("end_line", len(lines))
    column = args.get("start_column", 1)
    if start > len(lines):
        return ToolFailure(f"Error: start_line exceeds the {len(lines)} captured lines")
    if end < start:
        return ToolFailure("Error: end_line must be >= start_line")
    if column > max(1, len(lines[start - 1])):
        return ToolFailure("Error: start_column is past the end of the selected line")
    return _page(_rows(lines, start, end, column, query))
