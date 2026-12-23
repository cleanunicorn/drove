"""Per-user-turn observations retained across context compaction."""

import hashlib
import json
import os
from collections import deque
from pathlib import Path
from typing import Any

from drove.tool_policy import join_tool_path
from drove.tools import read_range

PROGRESS_WINDOW_SIZE = 12
PROGRESS_WARN_REPEATS = 3
PROGRESS_CHECKPOINT_REPEATS = 5
PROGRESS_MAX_STALLS = 2


def adaptive_options(
    model: str,
    history: list[dict[str, Any]],
    options: dict[str, Any],
    *,
    enabled: bool = False,
    reasoning_budget: int = 0,
    local_endpoint: bool = False,
) -> dict[str, Any]:
    """Adjust reasoning controls per step when enabled. Explicit preferences win."""
    result = dict(options)
    if (
        reasoning_budget > 0
        and local_endpoint
        and "reasoning_budget" not in result
        and "chat_template_kwargs" not in result
    ):
        result["reasoning_budget"] = reasoning_budget
    opt_in = enabled or model in os.getenv("DROVE_ADAPTIVE_REASONING", "").split(",")
    if not opt_in or not history:
        return result
    if "reasoning_effort" in result or "chat_template_kwargs" in result:
        return result
    for message in reversed(history):
        if message.get("role") != "tool":
            progress = message.get("progress", {})
            effort = progress.get("next_effort")
            if effort in ("low", "high") and message.get("role") == "assistant":
                return {**result, "reasoning_effort": effort}
            break
    return result


class TurnProgress:
    def __init__(self, *, cwd: Path | None = None) -> None:
        self._cwd = cwd
        self.seen: dict[tuple[str, int, int, bool], str] = {}
        self.window: deque[bool] = deque(maxlen=PROGRESS_WINDOW_SIZE)
        self.calls = self.duplicates = self.recoveries = 0
        self.stalls = 0
        self.warned = False
        self.begin_batch()
        self.recent: deque[str] = deque(maxlen=5)

    def _canonical_path(self, raw_path: str) -> str:
        if not raw_path:
            return ""
        if self._cwd is not None:
            try:
                return str(join_tool_path(raw_path, self._cwd).resolve())
            except OSError, RuntimeError:
                pass
        return os.path.normpath(os.path.expanduser(raw_path))

    def begin_batch(self) -> None:
        """One model response can trigger at most one recovery attempt."""
        self.checkpoint_sent = False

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
        if status != "done":
            metrics["next_effort"] = "high"
        elif name == "read_file":
            args = json.loads(call["arguments"])
            offset, limit, numbered = read_range(args)
            canon_path = self._canonical_path(str(args.get("path", "")))
            # When a read reached EOF (no "[more lines:" continuation), normalize the
            # effective span to the actual line count so default-limit reads and explicit
            # full-file ranges produce the same identity.
            if "[more lines:" not in result:
                lines = result.splitlines()
                if lines and lines[-1].startswith("[total lines:"):
                    lines = lines[:-1]
                effective_limit = len(lines)
            else:
                effective_limit = limit
            key = (canon_path, offset, effective_limit, numbered)
            # The same text can occur at different paths or ranges. Keep the
            # fingerprint on both the archived result and its masked copy.
            digest = hashlib.sha256(json.dumps(key).encode())
            digest.update(result.encode("utf-8", "surrogatepass"))
            fingerprint = digest.hexdigest()
            duplicate = self.seen.get(key) == fingerprint
            self.seen[key] = fingerprint
            message["progress"] = {"read_key": fingerprint}
            if duplicate:
                self.duplicates += 1
                message["progress"]["repeat_read"] = True
            else:
                self.recent.append(f"{canon_path[-80:]}:{offset + 1}-{offset + effective_limit}")
        if status == "done" and name in {"write_file", "edit_file"}:
            self.window.clear()
            self.stalls = 0
        if self.checkpoint_sent and duplicate:
            # Extra repeats in this response break a clean streak but cannot
            # contribute to another checkpoint before the model can react.
            self.window.clear()
            return message
        self.window.append(duplicate)
        if len(self.window) == PROGRESS_WINDOW_SIZE and not any(self.window):
            self.stalls = 0
        repeats = sum(self.window)
        if repeats < 2:
            self.warned = False
        if duplicate and repeats >= PROGRESS_CHECKPOINT_REPEATS:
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
        elif duplicate and repeats >= PROGRESS_WARN_REPEATS and not self.warned:
            self.warned = True
            message["progress"]["notice"] = (
                "\n[Progress] Repeated unchanged reads. Use existing evidence and advance the task."
            )
        return message

    def totals(self) -> dict[str, int]:
        return dict(calls=self.calls, duplicate_reads=self.duplicates, recoveries=self.recoveries)
