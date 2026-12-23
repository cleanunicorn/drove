"""Per-user-turn observations retained across context compaction."""

import hashlib
import json
import os
from collections import deque
from typing import Any

from drove.tools import read_range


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


TURN_OUTCOMES = ("answered", "stopped", "error", "paused", "empty")


def turn_outcome(
    record: dict[str, Any],
    seconds: float,
    *,
    stopped: bool = False,
    error: str | None = None,
    stop_reason: str = "end_turn",
) -> dict[str, Any]:
    """How a user turn that ended with *record* went, saved as its user message's ``progress``.

    The user message is the one message every turn has: a failed one may have no reply.
    ``progress`` never reaches a model, in older versions of drove too.
    """
    if stop_reason != "end_turn":
        error = error or stop_reason  # the reply is incomplete: max_tokens or refusal
    if stopped:
        outcome = "stopped"
    elif error is not None:
        outcome = "error"
    elif record.get("progress", {}).get("paused"):
        outcome = "paused"
    else:
        outcome = "answered" if str(record.get("content") or "").strip() else "empty"
    return {
        "outcome": outcome,
        **({"error": error} if outcome == "error" else {}),
        "turn_ms": round(seconds * 1000),
    }


class TurnProgress:
    def __init__(self) -> None:
        self.seen: dict[tuple[str, int, int, bool], str] = {}
        self.window: deque[bool] = deque(maxlen=20)
        self.calls = self.duplicates = self.recoveries = 0
        self.stalls = 0
        self.warned = False
        self.begin_batch()
        self.recent: deque[str] = deque(maxlen=5)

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
            key = (args.get("path", ""), offset, limit, numbered)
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
                self.recent.append(f"{key[0][-80:]}:{offset + 1}-{offset + limit}")
        if status == "done" and name in {"write_file", "edit_file"}:
            self.window.clear()
            self.stalls = 0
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
        return dict(calls=self.calls, duplicate_reads=self.duplicates, recoveries=self.recoveries)
