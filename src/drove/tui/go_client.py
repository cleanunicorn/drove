"""Event adapter for the native terminal. No Textual screen or driver runs here.

The interactive clients share ChatApp's command and turn controller. Keep the
Python session, tools and their approval policy in the parent. Only display data
crosses the socket, never the API key, system messages or image bytes.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from textual.color import Color
from textual.content import Content
from textual.geometry import Size
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import Label

from drove import logo
from drove.chat_commands import aliases_for
from drove.chat_extensions import AUTOCOMPLETE_DESCRIPTION_LIMIT, Skill, one_line
from drove.chat_images import content_text, dropped_image_paths
from drove.snapshots import is_snapshot_id
from drove.tui.app import ChatApp, _output_tail
from drove.tui.approval import InlineToolApproval, ProjectContextPrompt, UpdatePrompt
from drove.tui.clipboard import run_system_clipboard, system_clipboard_commands
from drove.tui.go_dialogs import DialogAdapter
from drove.tui.modals import HistorySearch
from drove.tui.pane import format_duration
from drove.tui.widgets import Message, QueuedMessage, ShellCommandEntry, ToolCallEntry
from drove.update_check import UpdateInfo

PROTOCOL_VERSION = 2

CheckpointKey = tuple[str, tuple[tuple[int, str | None], ...]]


@dataclass
class Submission:
    text: str

    def clear(self) -> None:
        self.text = ""


class ClientMessage(Message):
    """Retain the source for Go, which handles Markdown and folding itself."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tools: list[ToolCallEntry] = []
        self.summary: Label | None = None

    async def append_text(self, chunk: str) -> None:
        self._content += chunk

    async def append_thinking(self, chunk: str) -> None:
        self._thinking += chunk

    def mark_stopped(self) -> None:
        self._stopped = True

    async def append_tool_call(
        self, name: str, arguments: str, result: str | None = None, **kwargs: Any
    ) -> ToolCallEntry:
        entry = ToolCallEntry(name, arguments, result, **kwargs)
        self.tools.append(entry)
        return entry


@dataclass
class Pending:
    dialog: DialogAdapter
    callback: Callable[[Any], Any] | None = None


def _logo() -> dict[str, Any] | None:
    name = logo.choose_style()
    if name is None:
        return None
    art, color = logo.STYLES[name]
    pixel = name == "block" or name in logo._BLOCK_VARIANTS
    poses = []
    for pose in logo.animation(name):
        data = asdict(pose)
        data["Effects"] = [
            {"X": x, "Y": y, "Glyphs": glyphs} for x, y, glyphs in data.pop("effect")
        ]
        poses.append(data)
    return {
        "Art": art.strip("\n").splitlines(),
        "Color": color,
        "Wordmark": logo._BLOCK_WORDMARK if pixel else logo._WORDMARK,
        "Pixel": pixel,
        "Block": name == "block",
        "Poses": poses,
    }


def _palette(theme: Theme) -> dict[str, str | bool]:
    # Match Textual's defaults and explicit overrides even when no screen is
    # mounted. Some built-in themes omit the foreground or the background.
    colors = theme.to_color_system().generate() | theme.variables

    def text_color(name: str) -> str:
        value = colors[f"text-{name}"]
        if theme.ansi:
            index = Color.parse(value).ansi
            if index is not None and index >= 0:
                return str(index)  # Lip Gloss uses numeric ANSI color indices.
        return value

    # Textual's default "auto 60%" needs a concrete substitute in a terminal.
    muted = theme.variables.get("text-muted", "#a0abbd" if theme.dark else "#616970")
    return {
        "Dark": theme.dark,
        "Primary": text_color("primary"),
        "Accent": text_color("accent"),
        "Good": text_color("success"),
        "Warn": text_color("warning"),
        "Bad": text_color("error"),
        "Text": theme.foreground or colors["foreground"],
        "Muted": "8" if theme.ansi else muted,
        "Surface": theme.surface or colors["surface"],
        "Background": theme.background or colors["background"],
    }


class GoChat(ChatApp):
    _message_type = ClientMessage

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.changed = asyncio.Event()
        self.closed = asyncio.Event()
        self.terminal = Size(80, 24)
        self.jobs: dict[asyncio.Task[None], str] = {}
        self.items: list[ClientMessage | ShellCommandEntry] = []
        self.dialogs: list[Pending] = []
        self.events: list[dict[str, Any]] = []
        self._dialog_number = 0
        self.stop_count = 0
        self._session_command = ""
        self._checkpoint_key: CheckpointKey | None = None
        self._checkpoint_generation = 0
        self._sampling: dict[str, dict[str, float]] = {}
        self._restore_task: asyncio.Task[Any] | None = None
        self._ticking = False
        self._live_tail = ""
        self._want_follow = True
        self._last_entries: list[dict[str, Any]] = []
        self._finished_tools: dict[ToolCallEntry, tuple[bool, dict[str, Any]]] = {}
        self._queued_rows: dict[int, dict[str, str]] = {}
        self._last_history: list[str] | None = None
        self._last_project: object = object()
        self._last_pane: dict[str, Any] | None = None
        self._pane_dirty = True
        self._initial = True
        super().__init__(*args, **kwargs)

    @property
    def size(self) -> Size:
        return self.terminal

    @property
    def is_running(self) -> bool:
        return not self.closed.is_set()

    def exit(self, *args: Any, **kwargs: Any) -> None:
        self.closed.set()
        self.changed.set()

    def _start_job(
        self,
        job: Coroutine[Any, Any, None],
        *,
        group: str = "default",
        exclusive: bool = False,
        exit_on_error: bool = True,
    ) -> asyncio.Task[None]:
        if exclusive:
            self._cancel_jobs(group)
        task = asyncio.create_task(job)
        self.jobs[task] = group

        def done(finished: asyncio.Task[None]) -> None:
            self.jobs.pop(finished, None)
            if not finished.cancelled() and (error := finished.exception()) and exit_on_error:
                self._warn(f"Chat action failed: {error}")
            self._update_status()

        task.add_done_callback(done)
        return task

    def _cancel_jobs(self, group: str) -> None:
        for task, name in self.jobs.items():
            if name == group:
                task.cancel()

    def _cancel_file_count(self) -> None:
        self._cancel_jobs("file-count")

    def _event(self, kind: str, value: str = "", **kwargs: Any) -> None:
        self.events.append({"Kind": kind, "Value": value, **kwargs})
        self.changed.set()

    def notify(self, message: str, **kwargs: Any) -> None:
        self._event("toast", message)

    def bell(self) -> None:
        self._event("bell")

    def _update_status(self) -> None:
        self._pane_dirty = True
        self.changed.set()

    def _update_pane(self) -> None:
        self._update_status()

    def _update_activity_meta(self) -> None:
        self.changed.set()

    def _update_guidance(self) -> None:
        self.changed.set()

    def watch_is_generating(self, generating: bool) -> None:
        self._update_status()

    def _scroll_to_bottom(self, force: bool = False, output: bool = True) -> None:
        self._want_follow |= force
        self.changed.set()

    def _focus_default_target(self) -> None:
        self._event("focus")

    def _restore_draft(self, text: str) -> None:
        self._event("draft", text)

    def _hide_autocomplete(self) -> None:
        # Completion and find have already handled Escape in the client.
        pass

    def _find_open(self) -> bool:
        return False

    def _display_thinking(self, display: str) -> None:
        self.changed.set()

    async def _refresh_attachments(self) -> None:
        self.changed.set()

    def _apply_pane(self, width: int) -> None:
        self._update_status()

    async def _display_item(self, item: Message | ShellCommandEntry) -> None:
        assert isinstance(item, ClientMessage | ShellCommandEntry)
        self.items.append(item)
        self.changed.set()

    def _displayed(self, item: Message) -> bool:
        return item in self.items

    async def _discard(self, item: Message) -> None:
        if isinstance(item, ClientMessage):
            self.items.remove(item)
            for entry in item.tools:
                self._finished_tools.pop(entry, None)
            self.changed.set()

    def _display_queued(self, prompt_id: int, shown: str) -> QueuedMessage | None:
        # Reuse the controller's placeholders. Rebuilding user_content on every
        # frame would hash the bytes of every queued image again.
        self._queued_rows[prompt_id] = {"ID": str(prompt_id), "Role": "queue", "Body": shown}
        self.changed.set()
        return None

    async def _reset_transcript(self) -> None:
        self._checkpoint_key = None
        self.items.clear()
        self._finished_tools.clear()
        self._event("reset")
        self._scroll_to_bottom(force=True)

    def _order_tool(self, bubble: Message, entry: ToolCallEntry) -> None:
        assert isinstance(bubble, ClientMessage)
        bubble.tools.remove(entry)
        bubble.tools.append(entry)

    def _add_summary(self, bubble: Message, text: Content) -> Label:
        assert isinstance(bubble, ClientMessage)
        bubble.summary = Label(text, markup=False)
        return bubble.summary

    def _summary_active(self, summary: Label) -> bool:
        return any(isinstance(m, ClientMessage) and m.summary is summary for m in self.items)

    def _tool_clock(self, enabled: bool) -> None:
        self._live_tail = ""
        self._ticking = enabled

    async def tick(self) -> None:
        while not self.closed.is_set():
            await asyncio.sleep(0.1)
            if self._ticking:
                run, turn = self._shell_run, self._turn
                entry = run.entry if run else turn.tool_entry if turn else None
                output = run.tail if run else turn.tool_output if turn else None
                if entry and output and (tail := output.take()) is not None:
                    self._live_tail = tail
                    entry._live_output, _ = output.full()
                    entry.last_output_at = datetime.now()
                self.changed.set()
            elif self.is_generating:
                self.changed.set()

    def _present(self, screen: object, callback: Callable[[Any], Any] | None = None) -> Pending:
        self._dialog_number += 1
        pending = Pending(DialogAdapter(screen, str(self._dialog_number)), callback)
        self.dialogs.append(pending)
        self.changed.set()
        return pending

    def _open_dialog(
        self, screen: ModalScreen[Any], callback: Callable[[Any], Any] | None = None
    ) -> None:
        self._present(screen, callback)

    async def _wait(self, screen: object, future: asyncio.Future[Any]) -> Any:
        def resolve(result: Any) -> None:
            if not future.done():
                future.set_result(result)

        pending = self._present(screen, resolve)
        try:
            return await future
        finally:
            if pending in self.dialogs:
                self.dialogs.remove(pending)
            self.changed.set()

    async def push_screen_wait(self, screen: ModalScreen[Any]) -> Any:  # type: ignore[override]
        return await self._wait(screen, asyncio.get_running_loop().create_future())

    async def _ask_approval(self, approval: InlineToolApproval) -> str | None:
        self._active_approval = approval
        self._approval_future = asyncio.get_running_loop().create_future()
        self._update_status()
        if self._turn and self._turn_ran_long(self._turn, time.monotonic()):
            self._notify("approval")
        try:
            result = await self._wait(approval, self._approval_future)
            return result if isinstance(result, str) else None
        finally:
            self._dismiss_approval_sync(approval)
            self._update_status()

    async def _present_project(self, prompt: ProjectContextPrompt) -> None:
        self._present(prompt, self._decide_project_context)

    async def _show_update_prompt(self, info: UpdateInfo) -> None:
        if self.is_generating or self._last_reply_at or self.dialogs:
            self.notify(f"Update available: drove {info.latest_version}. Run drove upgrade.")
            return
        self._update_prompt = UpdatePrompt(info, on_decide=self._decide_update, autofocus=True)
        self._present(self._update_prompt, self._decide_update)

    def _hide_prompt_slot(self) -> None:
        self.changed.set()

    async def _answer(self, action: dict[str, Any]) -> None:
        if not self.dialogs:
            return
        pending = self.dialogs[-1]
        closed, result = await pending.dialog.handle(action)
        if closed and pending in self.dialogs:
            self.dialogs.remove(pending)
            if pending.callback is not None:
                pending.callback(result)
        self._update_status()

    async def start(self) -> None:
        if self._session.message_count:
            await self._replay_history()
        else:
            await self._maybe_ask_project_context()
            if self._project_choice and self._project:
                labels = ", ".join(self._project.project_labels())
                self.notify(f"Loaded project instructions: {labels} (remembered for this folder)")
        self._start_job(self._refresh_context_length(), exit_on_error=False)
        if self._update_check_file:
            self._start_job(self._check_for_updates(), exit_on_error=False)
        self._update_status()

    async def _files_for_client(self) -> None:
        await self._load_files()
        self._event("files", Values=self._files or [])

    def _chat_request_options(self, model: str) -> dict[str, Any]:
        return super()._chat_request_options(model) | self._sampling.get(model, {})

    def _set_sampling(self, action: dict[str, Any]) -> None:
        if self.is_generating or self.dialogs or self._session_command:
            self.notify("Wait for the current action to finish before changing sampling.")
            return
        if action.get("Values") != [self._model]:
            self.notify("Model changed. Reopen model parameters to edit this model.")
            return
        name, value = action.get("ID"), action.get("Value")
        if (
            name not in ("temperature", "top_p")
            or not isinstance(value, str)
            or not value.isascii()
            or "_" in value
        ):
            self.notify("Invalid sampling parameter.")
            return
        if value == "":
            self._sampling.get(self._model, {}).pop(name, None)
            self.notify(f"{name} reset to the model default.")
            return
        try:
            number = float(value)
        except ValueError:
            self.notify(f"Enter a number for {name}.")
            return
        if name == "temperature" and not 0 <= number <= 2:
            self.notify("Temperature must be between 0 and 2.")
            return
        if name == "top_p" and not 0 < number <= 1:
            self.notify("top_p must be greater than 0 and at most 1.")
            return
        self._sampling.setdefault(self._model, {})[name] = number
        self.notify(f"{name} set to {number} for {self._model}.")

    def _checkpoint_targets(self) -> list[dict[str, Any]]:
        return [m for m in self._session.user_messages() if not m.get("automated_check")]

    def _checkpoint_identity(self, targets: list[dict[str, Any]]) -> CheckpointKey:
        # Compare original messages, not captions (which can repeat or be truncated).
        # Only the listing generation crosses the socket.
        return self._session.id, tuple((id(m), m.get("snapshot")) for m in targets)

    def _list_checkpoints(self) -> None:
        """One caption per /undo target, including originals archived by compaction."""
        targets = self._checkpoint_targets()
        key = self._checkpoint_identity(targets)
        if self._checkpoint_key != key:
            self._checkpoint_key = key
            self._checkpoint_generation += 1
        snapshots = self._snapshot_off_reason() is None
        labels = []
        for msg in reversed(targets):
            text = msg.get("typed")
            if not isinstance(text, str):
                text = content_text(msg.get("content"), images=False)
            if self._api_key:
                text = text.replace(self._api_key, "[redacted]")
            files = snapshots and is_snapshot_id(msg.get("snapshot"))
            scope = "Files + chat" if files else "Chat only"
            labels.append(f"{scope} · {one_line(text, 80) or '[image]'}")
        self._event("checkpoints", ID=str(self._checkpoint_generation), Values=labels)

    def _valid_checkpoint(self, token: str, text: str) -> bool:
        if self.is_generating or self._queue or self.dialogs or self._model_picker_open:
            return False
        if not self._checkpoint_key or token != str(self._checkpoint_generation):
            return False
        targets = self._checkpoint_targets()
        if self._checkpoint_identity(targets) != self._checkpoint_key:
            return False
        parts = text.split()
        return (len(parts) == 1 and bool(targets)) or (
            len(parts) == 2 and parts[1].isdecimal() and 0 < int(parts[1]) <= len(targets)
        )

    async def _copy_native(self, text: str) -> None:
        await run_system_clipboard(text, system_clipboard_commands())

    async def _dispatch_command(self, text: str, *, checkpoint: str | None = None) -> None:
        if self.closed.is_set() or self._quit_requested:
            return
        # A restore or directory scan can yield to the socket reader. Do not
        # let a second session change race an in-flight restore or picker.
        command = self._resolve_alias(text).split(maxsplit=1)[0].lower()
        # Recheck at execution. A session switch or an entire turn may have
        # completed while the terminal was still showing the original draft.
        if checkpoint is not None and (
            command != "/undo" or not self._valid_checkpoint(checkpoint, text)
        ):
            self.notify("Checkpoint changed. Reopen Checkpoints to choose again.")
            return
        if command not in {"/undo", "/model", "/sessions", "/fork", "/new", "/clear"}:
            await super()._dispatch_command(text)
            return
        if self._session_command:
            self.notify(f"Wait for {self._session_command} to finish.")
            return
        if command == "/undo":
            if self._shell_run:
                await self._show_note("Wait for the command to finish before /undo.")
                return
            self._restore_task = asyncio.current_task()
        self._session_command = command
        try:
            await super()._dispatch_command(text)
        finally:
            self._session_command = ""
            self._restore_task = None

    async def action_quit(self) -> None:
        # A concurrent capability check can finish between exit() and the
        # receiver's cancellation. Never start a turn after quit, even if idle.
        self._quit_requested = True
        self._queue_paused = True
        if self._restore_task is not None:
            # Snapshot restoration runs in a thread. Cancelling its await would
            # leave the restored workspace out of sync with the saved session.
            await asyncio.shield(self._restore_task)
        await super().action_quit()

    async def _paste(self, value: str, token: str) -> None:
        # A paste may be ordinary prose ending in an image suffix. Resolve it
        # before accepting further edits, including an image-only Enter.
        if self.dialogs or self._session_command or self._quit_requested:
            self._event("paste-rejected", value, ID=token)
            return
        paths = await asyncio.to_thread(dropped_image_paths, value, self._cwd)
        if not paths:
            self._event("paste-result", value, ID=token)
            return
        added = await self._load_attachments(paths)
        # Release the editor as soon as the chips exist. A failed attachment
        # must not let a buffered Enter submit an incomplete message.
        self._event("paste-result" if added == len(paths) else "paste-rejected", ID=token)
        if added and await self._lacks_vision(self._model):
            await self._show_note(self._vision_block(self._model))

    async def handle(self, action: dict[str, Any], *, stop_count: int | None = None) -> None:
        try:
            await self._handle(action, self.stop_count if stop_count is None else stop_count)
        finally:
            if action["Kind"] == "submit" and action.get("ID"):
                # The editor needs to distinguish an accepted submission from
                # a draft still in flight when an approval arrives.
                self._event("submitted", ID=action["ID"])

    async def _handle(self, action: dict[str, Any], stop_count: int) -> None:
        kind, value = action["Kind"], action.get("Value", "")
        if kind == "quit":
            await self.action_quit()
        elif kind == "resize":
            width, height = value.split("x")
            self.terminal = Size(int(width), int(height))
        elif kind in ("answer", "session-delete", "session-rename"):
            await self._answer(action)
        elif kind == "paste":
            await self._paste(value, action.get("ID", ""))
        elif kind == "sampling" and not self._quit_requested:
            self._set_sampling(action)
        elif kind == "copy":
            self._start_job(
                self._copy_native(value),
                group="clipboard",
                exclusive=True,
                exit_on_error=False,
            )
        elif (
            self.dialogs
            or self._quit_requested
            or (
                kind in {"submit", "command", "resume", "rewind"}
                and (stop_count != self.stop_count or self._session_command)
            )
        ):
            if self._session_command and not self.dialogs:
                self.notify(f"Wait for {self._session_command} to finish.")
            # Never interpret dialog input as a command, or vice versa.
            if kind == "submit":
                self._restore_draft(value)
            return
        elif kind == "submit":
            if self._attachments and self._capabilities_model != self._model:
                await self._lacks_vision(self._model)
            if self.dialogs or self._quit_requested or stop_count != self.stop_count:
                self._restore_draft(value)
                return
            draft = Submission(value)
            if command := self._submit_draft(draft):
                if command.split(maxsplit=1)[0].lower() == "/image":
                    # Attach before processing a caption already in the socket.
                    await self._dispatch_command(command)
                else:
                    self._start_job(self._dispatch_command(command))
            if draft.text.strip():
                self._restore_draft(draft.text)
        elif kind == "command":
            self._start_job(self._dispatch_command(value))
        elif kind == "rewind" and value.strip():
            self._start_job(self._dispatch_command(value, checkpoint=action.get("ID") or ""))
        elif kind == "stop":
            self.stop_count += 1
            if self._queue:
                self._queue_paused = True
            self.action_stop_generation()
        elif kind == "tools":
            self._tool_output_expanded = not self._tool_output_expanded
        elif kind == "pane":
            self.action_toggle_pane()
        elif kind == "history":
            if self._sent:
                self._open_dialog(HistorySearch(self._sent), self._history_choice)
            else:
                self.notify("No sent messages yet.")
        elif kind == "files":
            self._start_job(self._files_for_client(), group="files", exclusive=True)
        elif kind == "checkpoints":
            if value != "bound":
                self.notify("Update the Go client to prepare a rewind.")
            elif not (self.is_generating or self._queue or self._session_command):
                self._list_checkpoints()
        elif kind == "takeback" and self._queue:
            prompt = self._queue.pop()
            self._restore_draft(prompt.typed or prompt.text)
            self._reattach(prompt.images)
        elif kind == "cancel-queue":
            for prompt in self._queue:
                if str(prompt.id) == action.get("ID"):
                    self._queue.remove(prompt)
                    break
        elif kind == "resume":
            self._queue_paused = False
            await self._dispatch_queued()
        elif kind == "remove-image":
            await self._remove_attachment(int(action["ID"]))
        elif kind == "newline":
            self._learn_hint("newline")
        elif kind == "dismiss":
            if hint := self._next_hint():
                self._learn_hint(hint)
        self._update_status()

    def _history_choice(self, text: str | None) -> None:
        if text is not None:
            self._event("history", text)

    def _tool_data(self, entry: ToolCallEntry) -> dict[str, Any]:
        active = entry.state in {"preparing", "pending", "running"}
        # Final output is immutable. Only the timestamp in its title depends
        # on the terminal width. Active calls still change on every tick.
        show_time = entry.started_at is not None and self.terminal.width >= 80
        if not active and (cached := self._finished_tools.get(entry)):
            if cached[0] == show_time and cached[1]["State"] == entry.state:
                return cached[1]

        shell = isinstance(entry, ShellCommandEntry)
        body, tail = entry._body_text(), ""
        if isinstance(entry, ShellCommandEntry):
            if entry.state == "running":
                body = entry._live_output or ""
            else:
                tail = _output_tail(entry.output)
        if entry.state == "running":
            tail = self._live_tail
        title = entry._title_text()
        if entry.duration_ms is not None:
            title += f" · {format_duration(entry.duration_ms / 1000)}"
        if show_time:
            title = f"{entry.started_at:%H:%M:%S}  {title}"
        row = {
            "ID": f"tool-{id(entry)}",
            "Role": "shell" if shell else "tool",
            "Title": title,
            "Body": "\n".join(filter(None, (entry._timing(), body))),
            "Tail": tail,
            "SearchText": entry.search_text() if not shell else body,
            "State": entry.state,
            "Active": active,
        }
        if not active:
            self._finished_tools[entry] = (show_time, row)
        return row

    def _entries(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for item in self.items:
            if isinstance(item, ShellCommandEntry):
                entries.append(self._tool_data(item))
                continue
            active = self._turn is not None and self._turn.bubble is item
            if not (item.has_class("tool-only") and item.has_class("continuation")):
                entries.append(
                    {
                        "ID": f"msg-{id(item)}",
                        "Role": item.role,
                        "Model": item._model or "",
                        "Body": item.source_text,
                        "Thinking": item.thinking,
                        "Active": active,
                        "Timestamp": item.timestamp.strftime("%H:%M:%S") if item.timestamp else "",
                        "Continuation": item.has_class("continuation"),
                        "Stopped": item._stopped,
                    }
                )
            entries.extend(self._tool_data(tool) for tool in item.tools)
            if item.summary is not None:
                entries.append(
                    {
                        "ID": f"summary-{id(item)}",
                        "Role": "summary",
                        "Title": str(item.summary.content),
                    }
                )
        # Enqueue appends to both collections. A shorter queue means a prompt
        # was sent, cancelled or taken back since the previous frame.
        if len(self._queued_rows) != len(self._queue):
            self._queued_rows = {prompt.id: self._queued_rows[prompt.id] for prompt in self._queue}
        entries.extend(self._queued_rows.values())
        return entries

    def _custom_help(self) -> str:
        return (
            super()._custom_help()
            + "Ctrl+P command palette · outline, workspace, checkpoints, live stats and timers\n"
            + "Click Copy or Expand on code blocks · Ctrl+B then v opens the viewer\n"
        )

    def _commands(self) -> list[dict[str, Any]]:
        custom = self._custom_entries()
        descriptions = dict(self._COMMANDS)
        for cmd, entry in custom.items():
            label = "skill" if isinstance(entry, Skill) else "command"
            desc = one_line(entry.description or str(entry.path), AUTOCOMPLETE_DESCRIPTION_LIMIT)
            descriptions[cmd] = f"{label}: {desc}"
        return [
            {
                "Name": name,
                "Description": desc,
                "Aliases": [a for a in aliases_for(name) if a not in custom],
                "NeedsArg": self._needs_argument(name),
                "Confirm": name in self._CONFIRM_BY_NAME,
            }
            for name, desc in descriptions.items()
        ]

    def _palettes(self) -> dict[str, Any]:
        return {name: _palette(theme) for name, theme in self.available_themes.items()}

    def _stream_data(self, now: float) -> dict[str, int | float | bool]:
        # The activity label can hide a stream while arguments are generated.
        # Freeze the counters and time at completion even if no live frame was sent.
        stream = self._request_stream
        if stream is None:
            return {}
        end = now if stream.finished is None else stream.finished
        return {
            "ID": stream.number,
            "Active": stream.finished is None,
            "Events": stream.events,
            "Span": end - stream.first_event if stream.first_event is not None else 0,
            "Elapsed": int(end - stream.started),
            "Quiet": int(end - stream.last_event) if stream.last_event is not None else 0,
        }

    def frame(self) -> dict[str, Any]:
        """Emit a small status update and only the changed suffix of the transcript."""
        self.changed.clear()
        if self._pane_dirty or self._last_pane is None:
            self._last_pane = asdict(self._pane_state())
            self._pane_dirty = False
        activity, status = self._status_parts()
        phase = self._activity_phase
        now = time.monotonic()
        hint = self._next_hint()
        frame: dict[str, Any] = {
            "Version": PROTOCOL_VERSION,
            "Model": self._model,
            "Reasoning": self._reasoning_summary(),
            "Sampling": self._sampling.get(self._model, {}).copy(),
            "Cwd": self._short_cwd(),
            "Theme": self.theme,
            "Activity": activity,
            "Stream": self._stream_data(now),
            "Status": "  ·  ".join(status),
            "Busy": self.is_generating or self._shell_run is not None,
            "Phase": phase.phase if phase else "",
            "Pulse": phase.pulse if phase else 0,
            "Elapsed": int(now - phase.created_at) if phase else 0,
            "Quiet": int(now - phase.last_event_at) if phase and phase.last_event_at else 0,
            "ShowPane": self._pane_wanted,
            "Pane": self._last_pane,
            "Thinking": self._thinking_display,
            "Tools": self._tool_output_expanded,
            "Follow": self._want_follow,
            "Hint": self._HINTS[hint] if hint else "",
            "Dialog": self.dialogs[-1].dialog.data if self.dialogs else None,
            "Images": [{"ID": str(chip), "Label": a.name} for chip, a in self._attachments],
            "Events": self.events,
        }
        self.events = []
        self._want_follow = False
        if self._initial:
            frame["Palettes"] = self._palettes()
            frame["Logo"] = _logo()
        if self._last_history is not self._sent:
            frame["History"] = self._sent
            self._last_history = self._sent
        if self._last_project != self._project_choice:
            frame["Commands"] = self._commands()
            self._last_project = self._project_choice
        entries = self._entries()
        if self._initial or entries != self._last_entries:
            start = 0
            for old, new in zip(self._last_entries, entries):
                if old != new:
                    break
                start += 1
            frame["Start"] = start
            frame["Entries"] = entries[start:]
            self._last_entries = entries
        self._initial = False
        return frame
