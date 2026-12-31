"""Per-user-turn observations retained across context compaction."""

import hashlib
import json
import os
import re
from collections import deque
from pathlib import Path
from typing import Any

from drove.tool_output import INLINE_CHARS
from drove.tool_policy import PER_CALL_TOOLS, TRUNCATION_NOTICE, join_tool_path
from drove.tools import NO_SEARCH_MATCHES, ToolLoopBlocked, read_range


def focused_reads(model: str) -> bool:
    """Allow explicit endpoint aliases, including an empty list to disable."""
    aliases = os.getenv("DROVE_FOCUSED_READ_MODELS")
    if aliases is not None:
        return bool(model) and model in (alias.strip() for alias in aliases.split(","))
    name = model.lower()
    # A dot before a digit is a different release, such as Qwen4.5.
    family = re.search(r"(?:^|[/_.:-])qwen4(?=[/_:-]|\.(?!\d)|$)", name)
    return family is not None and "q4" in re.split(r"[/_.:-]", name)


def _path_key(value: str, cwd: Path) -> Path:
    """Match relative, absolute and ``~`` spellings of a path without reading the disk."""
    return Path(os.path.normpath(join_tool_path(value, cwd)))


def _search_hits(args: dict[str, Any], result: str, cwd: Path) -> dict[Path, tuple[int, str]]:
    """Keep only the first matching line per file, excluding search context."""
    hits: dict[Path, tuple[int, str]] = {}
    if not args.get("content_query"):
        return hits
    base = _path_key(args.get("path") or ".", cwd)
    for line in result.split("\n"):
        if match := re.fullmatch(r"(.+?):([1-9][0-9]{0,8}): (.+)", line):
            rel, number, text = match.groups()
            text = re.sub(r" \[read_file start_line=\d+ end_line=\d+\]$", "", text)
            hit = (int(number), f"{number}| {text}")
            hits.setdefault(base / rel, hit)
            if base.name == rel:
                # The search named this file, or a directory holding one of the
                # same name. The read must match the line text in either case.
                hits.setdefault(base, hit)
    return hits


def adaptive_options(
    model: str, history: list[dict[str, Any]], options: dict[str, Any]
) -> dict[str, Any]:
    """Only opt in known effort-capable models. Explicit preferences win."""
    if model not in os.getenv("DROVE_ADAPTIVE_REASONING", "").split(",") or not history:
        return options
    if "reasoning_effort" in options or "chat_template_kwargs" in options:
        return options
    for message in reversed(history):
        if message.get("role") != "tool":
            progress = message.get("progress", {})
            effort = progress.get("next_effort")
            if effort in ("low", "high") and message.get("role") == "assistant":
                return {**options, "reasoning_effort": effort}
            break
    return options


class TurnProgress:
    def __init__(self, model: str = "", cwd: Path | None = None) -> None:
        self.focused = focused_reads(model)
        self.cwd = cwd or Path()
        self.hits: dict[Path, tuple[int, str]] = {}
        self.seen: dict[tuple[str, int, int, bool], str] = {}
        self.window: deque[bool] = deque(maxlen=20)
        self.calls = self.duplicates = self.recoveries = 0
        self.blocked_calls = 0
        self.empty_searches = 0
        self.stalls = 0
        self.warned = False
        self.begin_batch()
        self.recent: deque[str] = deque(maxlen=5)

    def begin_batch(self) -> None:
        """Limit each kind of guidance to once per model response."""
        self.checkpoint_sent = False
        self.search_hint_sent = False

    def _focus_line(self, args: dict[str, Any], result: str) -> int | None:
        if not self.hits or not args.get("numbered", True) or len(result) <= INLINE_CHARS:
            return None
        if any(args.get(k) is not None for k in ("offset", "limit", "start_line", "end_line")):
            return None
        hit = self.hits.get(_path_key(args["path"], self.cwd))
        if not hit or TRUNCATION_NOTICE in result:
            return None
        # A default numbered read starts at line one. Never copy search text
        # into the prompt, even if the file changed between calls.
        number, expected = hit
        lines = result.split("\n")
        return number if number <= len(lines) and lines[number - 1] == expected else None

    def observe(
        self,
        call: dict[str, str],
        result: str,
        status: str,
        metrics: dict[str, Any],
    ) -> dict[str, Any]:
        """Keep the original output for replay and decide on shortening at request time."""
        message: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": call.get("id", ""),
            "content": result,
        }
        self.calls += 1
        duplicate = False
        name = call["name"]
        # A blocked search did not run. Its earlier hits are still the latest ones.
        if self.focused and not isinstance(result, ToolLoopBlocked):
            if name == "search_files":
                self.hits.clear()
                if status == "done":
                    search = json.loads(call.get("arguments", "{}"))
                    self.hits = _search_hits(search, result, self.cwd)
            elif name in PER_CALL_TOOLS:
                self.hits.clear()
        if isinstance(result, ToolLoopBlocked):
            self.blocked_calls += 1
        if (
            name == "search_files"
            and status == "done"
            and result.partition("\n")[0] == NO_SEARCH_MATCHES
        ):
            self.empty_searches += 1
            if self.empty_searches == 2 and not self.search_hint_sent:
                message["progress"] = {
                    "notice": (
                        "\n[Search] Two searches found nothing. Use the exact identifier from "
                        "the user's request as content_query, without surrounding words. "
                        "Or use list_files, then read_file with a small range such as "
                        "start_line=1 and end_line=24. Never rewrite a file from a preview."
                    )
                }
                self.search_hint_sent = True
        else:
            self.empty_searches = 0
        if status != "done":
            metrics["next_effort"] = "high"
        elif name == "read_file":
            args = json.loads(call["arguments"])
            offset, limit, numbered = read_range(args)
            key = (args.get("path", ""), offset, limit, numbered)
            # The same text can occur at different paths or ranges. Keep the
            # fingerprint on both the archived result and its masked copy.
            digest = hashlib.sha256(json.dumps(key).encode())
            # A different search can reveal new evidence in the same capture.
            focus = self._focus_line(args, result)
            if focus is not None:
                digest.update(f":focus={focus}".encode())
            digest.update(result.encode("utf-8", "surrogatepass"))
            fingerprint = digest.hexdigest()
            duplicate = self.seen.get(key) == fingerprint
            self.seen[key] = fingerprint
            message["progress"] = {"read_key": fingerprint}
            if focus is not None:
                message["progress"]["focus_line"] = focus
            if duplicate:
                self.duplicates += 1
                message["progress"]["repeat_read"] = True
            else:
                self.recent.append(f"{key[0][-80:]}:{offset + 1}-{offset + limit}")
        if status == "done" and name in {"write_file", "edit_file"}:
            self.window.clear()
            self.stalls = 0
        if isinstance(result, ToolLoopBlocked):
            # Nothing ran, so this is no sign of progress between repeated reads.
            return message
        if self.checkpoint_sent and duplicate:
            # Extra repeats in this response break a clean streak but cannot
            # contribute to another checkpoint before the model can react.
            self.window.clear()
            return message
        self.window.append(duplicate)
        if len(self.window) == 20 and not any(self.window):
            self.stalls = 0
        repeats = sum(self.window)
        if repeats < 4:
            self.warned = False
        if duplicate and repeats >= 12:
            self.checkpoint_sent = True
            self.recoveries += 1
            self.stalls += 1
            self.window.clear()
            metrics["next_effort"] = "high"
            message["progress"]["notice"] = (
                "\n[Recovery checkpoint] Repeated unchanged reads. Identify the missing fact, "
                "then try a different approach or report the blocker. Recent file ranges: "
                + json.dumps(list(self.recent))
            )
        elif duplicate and repeats >= 8 and not self.warned:
            self.warned = True
            message["progress"]["notice"] = (
                "\n[Progress] Repeated unchanged reads. Use existing evidence and advance the task."
            )
        return message

    def totals(self) -> dict[str, int]:
        return dict(
            calls=self.calls,
            duplicate_reads=self.duplicates,
            recoveries=self.recoveries,
            blocked_calls=self.blocked_calls,
        )
