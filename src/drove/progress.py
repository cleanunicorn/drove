"""Per-user-turn observations retained across context compaction."""

import hashlib
import json
import os
from collections import deque
from typing import Any, NamedTuple

from drove.efficiency import enabled, mark_output, terminal_task
from drove.tool_policy import READ_TOOLS
from drove.tools import ToolLoopGuard, read_range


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


class _Observation(NamedTuple):
    signature: bytes
    result: bytes
    kind: str


type _Batch = tuple[_Observation, ...]


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()


class _Recovery:
    """Keep only signatures of the last eight replies, never commands or tool output."""

    def __init__(self) -> None:
        self.replies = 0
        self.history: deque[_Batch] = deque(maxlen=8)
        self.retry: deque[_Batch] = deque()
        self.warned: set[_Observation] = set()
        self.current: list[_Observation] | None = []

    def observe(self, call: dict[str, str], result: str, status: str) -> None:
        if self.current is None:
            return
        name = call["name"]
        if status not in {"done", "failed", "denied"} or (
            status == "done" and name in {"write_file", "edit_file"}
        ):
            self.current = None
            return
        kind = status
        if name == "check_background_task" and status == "done":
            task = terminal_task(result)
            if not task:  # Running jobs can legitimately report unchanged output.
                self.current = None
                return
            signature = _digest(f"{name}:{task}")
            kind = "terminal"
        else:
            key = ToolLoopGuard.signature(name, call.get("arguments", ""))
            signature = _digest(json.dumps(key))
            # A local rejection of the same retry isn't a new observation.
            if status == "failed" and result.startswith("Error: Loop detected"):
                for batch in reversed(self.history):
                    for observation in batch:
                        if observation.signature == signature and observation.kind in {
                            "denied",
                            "failed",
                            "unchanged",
                        }:
                            self.current.append(observation)
                            return
            if status == "done":
                kind = "read" if name == "read_file" else "unchanged"
                if name not in READ_TOOLS and name != "read_tool_output":
                    kind = "action"
                if name == "shell_execute" and result.removeprefix("STDOUT:").strip() in {
                    "",
                    "Return code: 0",
                }:
                    kind = "silent"
        self.current.append(_Observation(signature, _digest(result), kind))

    def finish(self, metrics: dict[str, Any]) -> bool:
        """A hint gives the model one full cycle to change course before pausing."""
        self.replies += 1
        batch = tuple(self.current or ())
        if self.replies == 32:
            unresolved = metrics.get("verification") in {
                "failed",
                "unverified",
                "inconclusive",
                "unavailable",
            } or any(item.kind in {"failed", "denied"} for item in batch)
            metrics["recovery_review"] = (
                "new_evidence"
                if not batch or batch not in self.history
                else "unmet"
                if unresolved
                else "unknown"
            )
        if not batch:
            self.history.clear()
            self.retry.clear()
            self.warned.clear()
            return False
        self.history.append(batch)
        if self.retry:
            if batch == self.retry.popleft():
                return not self.retry
            self.retry.clear()

        # A, B, A, B, A has two recurrences of A with the same intervening B.
        # A different result anywhere in that sequence breaks the pattern.
        recent = list(self.history)
        self.warned.intersection_update(item for reply in recent for item in reply)
        for width in range(1, (len(recent) - 1) // 2 + 1):
            if recent[-2 * width - 1 : -width] != recent[-width - 1 :]:
                continue
            cycle = recent[-width:]
            observations = {item for reply in cycle for item in reply}
            if len({item.signature for item in observations}) < len(observations):
                break  # The same command is returning changing output.
            kinds = {item.kind for item in observations}
            # Silent commands may have side effects. Exact file reads already
            # have a separate, content-aware policy.
            if "silent" in kinds or kinds == {"read"}:
                break
            if "action" in kinds:
                # Shell commands and extension tools may have side effects
                # even if they return the same output each time.
                if observations <= self.warned:
                    return False
            else:
                self.retry.extend(cycle)
            self.warned.update(observations)
            metrics["recovery_checkpoint"] = next(
                (kind for kind in ("denied", "terminal", "failed") if kind in kinds), "unchanged"
            )
            return False
        # A terminal job or denial can recur between productive steps. Give
        # one hint in the window, without arming a pause for intervening work.
        for item in batch:
            if item.kind in {"terminal", "denied"} and item not in self.warned:
                if sum(item in reply for reply in recent) >= 3:
                    self.warned.add(item)
                    metrics["recovery_checkpoint"] = item.kind
                    return False
        if metrics.get("recovery_review") == "unmet":
            metrics["recovery_checkpoint"] = "review"
        return False


class TurnProgress:
    def __init__(self, *, recovery: bool | None = None) -> None:
        if recovery is None:
            recovery = enabled("recovery")
        self.recovery = _Recovery() if recovery else None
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
        if self.recovery:
            self.recovery.current = []

    def finish_batch(self, message: dict[str, Any], metrics: dict[str, Any]) -> bool:
        """Attach at most one recovery notice, after all results are known."""
        if not self.recovery:
            return False
        paused = self.recovery.finish(metrics)
        if self.checkpoint_sent:
            self.recovery.retry.clear()
            metrics.pop("recovery_checkpoint", None)
            return False
        if kind := metrics.get("recovery_checkpoint"):
            self.recoveries += 1
            metrics["next_effort"] = "high"
            reason = {
                "denied": "The same action was denied repeatedly.",
                "terminal": "This job is terminal. Waiting cannot change its result.",
                "failed": "The same actions keep failing.",
                "unchanged": "The same actions keep returning unchanged results.",
                "review": "The last check is unresolved and this result adds no evidence.",
            }[kind]
            message.setdefault("progress", {})["recovery_notice"] = (
                f"\n[Recovery checkpoint] {reason} Identify the missing fact, "
                "try a different action or report the precise blocker."
            )
        return paused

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
        mark_output(message, call, status)
        if self.recovery:
            self.recovery.observe(call, result, status)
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
