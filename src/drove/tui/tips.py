"""One rotating tip per interactive chat feature. Only actual uses retire a tip."""

import fcntl
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

from drove.atomic_write import write_text_atomic

USES_TO_RETIRE = 3
ROTATION_SECONDS = 30

# These actions happen entirely in the Go client. Accept only these identifiers
# from tip-use events, never arbitrary keys or text supplied by the editor.
CLIENT_TIPS = {
    "palette": "Ctrl+P opens the command palette. Type to filter actions.",
    "find": "Ctrl+F searches this conversation. Enter finds older matches.",
    "mention": "Type @ to pick a file and insert its path into your message.",
    "recall": "Press ↑ on the first line to recall your last message.",
    "follow": "Ctrl+End jumps to the latest output and follows new replies.",
    "jump": "Alt+↑ and Alt+↓ jump between your messages.",
    "failure": "Alt+← and Alt+→ jump between failed commands.",
    "tool-detail": "Click a tool row to see its output. Click again to fold it.",
    "layout": "Ctrl+P → Compact layout hides tips and separators.",
    "timer": "Ctrl+P → Start countdown timer accepts durations like 5m.",
    "stopwatch": "Ctrl+P → Start stopwatch tracks elapsed time.",
    "dashboard": "Search for dashboard in Ctrl+P to see live streaming speed.",
    "outline": "Ctrl+P → Conversation outline jumps to a message or tool.",
    "messages": "Ctrl+P → Message actions lets you edit, copy or bookmark a message.",
    "files": "Ctrl+P → Workspace explorer lets you browse project files.",
    "parameters": "Ctrl+P → Model parameters adjusts sampling and reasoning.",
    "sections": "Ctrl+P → Side pane sections lets you fold headings you rarely use.",
    "code": "Ctrl+P → Code blocks lets you copy or expand a code snippet.",
    "checkpoints": "Ctrl+P → Checkpoints lets you review changes before rewinding.",
}

TIPS = {
    "send": "Enter sends your message.",
    "newline": "Shift+Enter adds a new line without sending.",
    "commands": "Type / to explore commands. Tab fills in the selected command.",
    "details": "/info shows the connection, model and last reply statistics.",
    "stop": "Esc stops a streaming reply and keeps the text so far.",
    "queue": "Send a message during a reply to queue it for the next turn.",
    "takeback": "Press ↑ in an empty input to edit your last queued message.",
    "cancel-queue": "Click × on a queued message to remove it before it sends.",
    "resume": "After stopping a reply, choose Resume queued to send waiting messages.",
    "history": "Ctrl+R searches messages you sent, even in earlier chats.",
    "copy": "Use Tab to focus a message, then Ctrl+Y to copy its text.",
    "tools": "Ctrl+O expands or folds all tool output.",
    "blocks": "/blocks expands or collapses all tool and thinking blocks, existing and new.",
    "continue": "/continue resumes the model after Esc, a failed request, or loading a session.",
    "pane": "F2 shows session stats or toggles the side pane on wide screens.",
    "run": "!cmd runs a command and shares its output with your next message.",
    "private": "!!cmd runs a command without sharing its output with the model.",
    "literal": "Start with // to send a message beginning with a literal slash.",
    "help": "F1 or /help lists commands and keyboard shortcuts.",
    "model": "/model switches models while keeping your conversation.",
    "sessions": "/sessions lets you search and resume saved chats.",
    "permissions": "/permissions shows which tools can run without asking.",
    "context": "/context shows remaining space and the active summary.",
    "new": "/new or /clear starts a fresh conversation with the current model.",
    "save": "/save saves this chat now. Replies are also saved automatically.",
    "compact": "/compact summarizes older messages to free up context.",
    "compact-tools": "/compact tools frees space by dropping older tool output.",
    "autocompact": "/autocompact 80% sets when chat starts freeing context.",
    "effort": "/effort high asks this model for more reasoning effort.",
    "thinking": "/thinking off disables reasoning. /thinking fold hides the details.",
    "rename": "/rename NAME gives this chat a name you can find in /sessions.",
    "fork": "/fork continues in a copy and keeps the original chat intact.",
    "export": "/export html saves a copy of this conversation as a web page.",
    "image": "Drop an image or use /image PATH to attach it to your next message.",
    "remove-image": "Click × on an image to detach it, or /image clear to remove them all.",
    "theme": "/theme previews colors. Enter saves your choice.",
    "title": "/title asks the model to name this conversation.",
    "skills": "/skills lists the skills available to the model.",
    "undo": "/undo rewinds a turn and can restore files from its snapshot.",
    "diff": "/diff shows file changes since your last message.",
    "plan": "/plan opens the full task list and shows progress.",
    "plan-mode": "/plan on blocks edits and shell commands. /plan off ends planning.",
    "shell": "Ctrl+] switches between chat and Bash. Programs keep running.",
    **CLIENT_TIPS,
}


@dataclass
class Tips:
    enabled: bool = True
    uses: dict[str, int] = field(default_factory=dict)
    seen: list[str] = field(default_factory=list)
    current: str | None = None
    offer_id: str = ""
    deadline: float = 0
    _exhausted: bool = False
    _previous_round: list[str] | None = None

    @property
    def track_client_actions(self) -> bool:
        return self.enabled and any(self.uses.get(k, 0) < USES_TO_RETIRE for k in CLIENT_TIPS)

    @classmethod
    def load(cls, path: Path, *, enabled: bool = True) -> Tips:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError, ValueError, RecursionError:
            return cls(enabled=enabled)
        if not isinstance(data, dict):
            return cls(enabled=enabled)
        tips = cls(enabled=data.get("enabled", enabled) is not False)
        uses, seen = data.get("uses"), data.get("seen")
        if isinstance(uses, dict):
            tips.uses = {
                k: min(n, USES_TO_RETIRE)
                for k, n in uses.items()
                if k in TIPS and type(n) is int and n > 0
            }
        if isinstance(seen, list):
            tips.seen = [k for k in seen if isinstance(k, str) and k in TIPS]
        return tips

    def save(self, path: Path, *, used: tuple[str, ...] = (), shown: str | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Lock a stable sibling because the progress file is replaced on each write.
        lock = path.with_suffix(".lock")
        fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self._save_locked(path, used, shown)
        finally:
            os.close(fd)

    def _save_locked(self, path: Path, used: tuple[str, ...], shown: str | None) -> None:
        # Merge just this event. Closing an older chat must never overwrite
        # another chat's round, counts or explicit /tips reset.
        if (used or shown) and path.exists():
            saved = self.load(path)
            saved.record(*used)
            if shown and saved.enabled:
                saved.seen = self._with_display(saved.seen, shown)
            self.enabled, self.uses, self.seen = saved.enabled, saved.uses, saved.seen
            if not self.enabled or self.uses.get(self.current or "", 0) >= USES_TO_RETIRE:
                self.advance()
            if not self.enabled:
                return
        data = {"enabled": self.enabled, "uses": self.uses, "seen": self.seen}
        write_text_atomic(path, json.dumps(data) + "\n")

    def record(self, *features: str) -> bool:
        """Count each feature in a single action at most once."""
        changed = False
        for key in dict.fromkeys(features):
            if self.enabled and key in TIPS and self.uses.get(key, 0) < USES_TO_RETIRE:
                self.uses[key] = self.uses.get(key, 0) + 1
                changed = True
                if key == self.current and self.uses[key] == USES_TO_RETIRE:
                    self.advance()
        return changed

    def advance(self) -> None:
        # Draw lazily so coalesced updates never consume unseen tips.
        self.current = None
        self.offer_id = ""
        self.deadline = 0
        self._exhausted = False
        self._previous_round = None

    def _with_display(self, seen: list[str], key: str) -> list[str]:
        # Clear only the round we drew from. A late acknowledgement must
        # not restart a round that another terminal has already advanced.
        if seen == self._previous_round:
            return [key]
        return seen if key in seen else [*seen, key]

    def shown(self, offer_id: str, now: float) -> str | None:
        """Only a visible tip consumes its turn. Ignore stale or duplicate replies."""
        if not self.current or self.offer_id != offer_id or self.deadline:
            return None
        self.seen = self._with_display(self.seen, self.current)
        self.deadline = now + ROTATION_SECONDS
        return self.current

    def choose(
        self,
        now: float,
        *,
        snapshots: bool,
        shell: bool,
        client_tips: bool,
        skip: bool = False,
        progress: Path | None = None,
    ) -> str | None:
        if not self.enabled or self._exhausted or (skip and not self.current):
            return None
        if not skip and (now < self.deadline or (self.current and not self.deadline)):
            return self.current
        # A chat can stay open across many uses in another terminal. Refresh
        # only when drawing a new tip, never on streaming frame updates.
        if progress is not None and progress.is_file():
            try:
                saved = self.load(progress)
            except OSError:
                pass  # Keep in-memory progress. A failed save warns the user.
            else:
                self.enabled, self.uses, self.seen = saved.enabled, saved.uses, saved.seen
                if not self.enabled:
                    self.advance()
                    return None
        eligible = [
            key
            for key in TIPS
            if self.uses.get(key, 0) < USES_TO_RETIRE
            and (client_tips or key not in CLIENT_TIPS)
            and (key != "diff" or snapshots)
            and (key != "shell" or shell)
        ]
        if not eligible:
            self.advance()
            self._exhausted = True
            return None
        # Sampling without replacement gives each feature one turn per round.
        remaining = [key for key in eligible if key not in self.seen]
        self._previous_round = None if remaining else self.seen
        if not remaining:
            last = self.seen[-1]
            remaining = [key for key in eligible if key != last] or eligible
        if skip and remaining == [self.current]:
            # Only one eligible tip. Hide it until the next turn or timeout.
            self.advance()
            self.deadline = now + ROTATION_SECONDS
        else:
            self.current = random.choice(remaining)
            self.offer_id = str(now)
            self.deadline = 0
        return self.current
