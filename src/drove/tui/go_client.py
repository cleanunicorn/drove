"""Event and frame adapter for the Go chat terminal frontend.

Keep the Python session, tools and their approval policy in the parent process.
Only display data crosses the socket, never the API key, system messages or image bytes.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import groupby
from typing import Any

from drove import logo
from drove.chat_commands import aliases_for
from drove.chat_extensions import (
    AUTOCOMPLETE_DESCRIPTION_LIMIT,
    CustomCommand,
    Skill,
    one_line,
    takes_arguments,
)
from drove.chat_images import content_text, dropped_image_paths
from drove.snapshots import is_snapshot_id
from drove.tool_output import INLINE_CHARS, output_id
from drove.tui.app import ChatApp, TerminalSize
from drove.tui.clipboard import run_system_clipboard, system_clipboard_commands
from drove.tui.modals import HistorySearch
from drove.tui.pane import format_duration
from drove.tui.previews import TOOL_HELP, _output_tail
from drove.tui.tips import CLIENT_TIPS, TIPS
from drove.tui.widgets import (
    Message,
    ShellCommandEntry,
    ToolCallEntry,
    batch_state,
    batch_title,
)
from drove.ui_palette import palette

PROTOCOL_VERSION = 2

CheckpointKey = tuple[str, tuple[tuple[int, str | None], ...]]


@dataclass
class Submission:
    text: str

    def clear(self) -> None:
        self.text = ""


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


class GoChat(ChatApp):
    """Protocol adapter exposing ChatApp state as incremental JSON frames for drove-chat."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.stop_count = 0
        self._session_command = ""
        self._checkpoint_key: CheckpointKey | None = None
        self._checkpoint_generation = 0
        self._sampling: dict[str, dict[str, float]] = {}
        self._restore_task: asyncio.Task[Any] | None = None
        self._last_entries: list[dict[str, Any]] = []
        self._finished_tools: dict[ToolCallEntry, tuple[bool, dict[str, Any]]] = {}
        self._last_history: list[str] | None = None
        self._last_project: object = object()
        self._last_pane: dict[str, Any] | None = None
        self._initial = True
        super().__init__(*args, **kwargs)

    async def _discard(self, item: Message) -> None:
        await super()._discard(item)
        for entry in item.tools:
            self._finished_tools.pop(entry, None)

    async def _reset_transcript(self) -> None:
        self.shell.close()
        self._checkpoint_key = None
        self._finished_tools.clear()
        await super()._reset_transcript()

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
        import drove.tui as _tui

        try:
            files = await asyncio.to_thread(_tui.list_files, self._cwd)
        except OSError:
            files = []
        self._event("files", Values=files)

    def _chat_request_options(self, model: str) -> dict[str, Any]:
        return super()._chat_request_options(model) | self._sampling.get(model, {})

    def _set_sampling(self, action: dict[str, Any]) -> None:
        # Read for each request, so a change mid-reply applies from the next one.
        if self.dialogs or self._session_command:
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
        if command not in {"/undo", "/model", "/sessions", "/fork", "/new", "/clear", "/shell"}:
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
        if kind == "terminal-ready":
            self.shell.ready(action.get("ID"))
        elif kind == "tip-shown":
            self._hint_shown(value, time.monotonic())
            return
        elif kind == "quit":
            await self.action_quit()
        elif kind == "resize":
            width, height = value.split("x")
            self.terminal = TerminalSize(int(width), int(height))
        elif kind in ("answer", "session-delete", "session-rename"):
            await self._answer(action)
        elif kind == "paste":
            await self._paste(value, action.get("ID", ""))
        elif kind == "sampling" and not self._quit_requested:
            self._set_sampling(action)
        elif kind == "copy":
            if action.get("ID") == "message" and value:
                self._learn_hint("copy")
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
            if (
                kind == "submit"
                and not self._quit_requested
                and stop_count == self.stop_count
                and not self._session_command
                and self._update_prompt is not None
                and len(self.dialogs) == 1
                and self.dialogs[0].dialog.screen is self._update_prompt
            ):
                self._dismiss_update_prompt()
            else:
                if self._session_command and not self.dialogs:
                    self.notify(f"Wait for {self._session_command} to finish.")
                # Never interpret dialog input as a command, or vice versa.
                if kind == "submit":
                    self._restore_draft(value)
                return
        if kind == "submit":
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
            self.action_stop_generation()
        elif kind == "tools":
            if value != "expand" or not self._tool_output_expanded:
                self._tool_output_expanded = not self._tool_output_expanded
                self._learn_hint("tools")
        elif kind == "pane":
            self.action_toggle_pane()
        elif kind == "history":
            if self._sent:
                self._learn_hint("history")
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
            self._learn_hint("takeback")
            prompt = self._queue.pop()
            self._restore_draft(prompt.typed or prompt.text)
            self._reattach(prompt.images)
        elif kind == "cancel-queue":
            for prompt in self._queue:
                if str(prompt.id) == action.get("ID"):
                    self._queue.remove(prompt)
                    self._learn_hint("cancel-queue")
                    break
        elif kind == "resume":
            was_paused = self._queue_paused
            self._queue_paused = False
            if await self._dispatch_queued() and was_paused:
                self._learn_hint("resume")
        elif kind == "remove-image":
            raw_id = action.get("ID")
            if isinstance(raw_id, str) and raw_id.isdecimal():
                await self._remove_attachment(int(raw_id))
        elif kind == "newline":
            self._learn_hint("newline")
        elif kind == "tip-use":
            if self.client_tips and value in CLIENT_TIPS:
                self._learn_hint(value)
            return
        elif kind == "dismiss":
            if action.get("ID") and action["ID"] != self._tips.offer_id:
                return
            self._next_hint(time.monotonic(), skip=True)
        self._update_status()

    def _history_choice(self, text: str | None) -> None:
        if text is not None:
            self._event("history", text)

    def _tool_data(self, entry: ToolCallEntry) -> dict[str, Any]:
        if entry not in self._finished_tools:
            entry.poll_background()
        state = entry.shown_state()
        active = state in {"preparing", "pending", "running"}
        # Final output is immutable. Only the timestamp in its title depends
        # on the terminal width. Active calls still change on every tick.
        show_time = entry.started_at is not None and self.terminal.width >= 80
        if not active and (cached := self._finished_tools.get(entry)):
            if cached[0] == show_time and cached[1]["State"] == state:
                return cached[1]

        shell = isinstance(entry, ShellCommandEntry)
        body, tail = entry._body_text(), ""
        if isinstance(entry, ShellCommandEntry):
            if entry.state == "running":
                body = entry._live_output or ""
            else:
                tail = _output_tail(entry.output)
        if entry.state == "running":
            tail = self._shell_tail if shell else self._live_tail
        title = entry._title_text()
        if (seconds := entry.shown_seconds()) is not None:
            title += f" · {format_duration(seconds)}"
        if show_time:
            title = f"{entry.started_at:%H:%M:%S}  {title}"
        row: dict[str, Any] = {
            "ID": f"tool-{id(entry)}",
            "Role": "shell" if shell else "tool",
            "Title": title,
            "Body": "\n".join(filter(None, (entry._timing(), body))),
            "Tail": tail,
            "SearchText": entry.search_text() if not shell else body,
            "State": state,
            "Active": active,
        }
        if not shell:
            row["ToolName"] = entry.tool_name
            row["ToolHelp"] = TOOL_HELP.get(entry.tool_name, "")
            if entry.result and len(entry.result) > INLINE_CHARS:
                row["OutputID"] = output_id(entry.result)
        if entry.batch is not None and seconds is not None:
            # The client moves this time from the end of the title to a column
            # once every call in a slow batch has finished.
            row["Duration"] = format_duration(seconds)
            row["Millis"] = round(seconds * 1000)
        if not active:
            self._finished_tools[entry] = (show_time, row)
        return row

    def _tool_rows(self, tools: list[ToolCallEntry]) -> Iterator[dict[str, Any]]:
        """Tool rows in call order, with a parent row before calls that ran together."""
        for batch, run in groupby(tools, key=lambda tool: tool.batch):
            members = list(run)
            if batch is None or len(members) < 2:
                yield from (self._tool_data(tool) for tool in members)
                continue
            parent = f"batch-{id(members[0])}"
            state = batch_state(members)
            title = batch_title(members)
            started = next((tool.started_at for tool in members if tool.started_at), None)
            if started is not None and self.terminal.width >= 80:
                title = f"{started:%H:%M:%S}  {title}"
            yield {
                "ID": parent,
                "Role": "batch",
                "Title": title,
                "State": state,
                "Active": state == "running",
            }
            for tool in members:
                yield {**self._tool_data(tool), "Group": parent}

    def _entries(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for item in self.items:
            if isinstance(item, ShellCommandEntry):
                entries.append(self._tool_data(item))
                continue
            active = self._turn is not None and self._turn.bubble is item
            if not (item.tool_only and item.continuation):
                entries.append(
                    {
                        "ID": f"msg-{id(item)}",
                        "Role": item.role,
                        "Model": item._model or "",
                        "Body": item.source_text,
                        "Thinking": item.thinking,
                        "Active": active,
                        "Timestamp": item.timestamp.strftime("%H:%M:%S") if item.timestamp else "",
                        "Continuation": item.continuation,
                        "Stopped": item._stopped,
                    }
                )
            entries.extend(self._tool_rows(item.tools))
            if item.summary is not None:
                entries.append(
                    {
                        "ID": f"summary-{id(item)}",
                        "Role": "summary",
                        "Title": item.summary.text,
                    }
                )
        # Enqueue appends to both collections. A shorter queue means a prompt
        # was sent, cancelled or taken back since the previous frame.
        if len(self._queued_rows) != len(self._queue):
            self._queued_rows = {prompt.id: self._queued_rows[prompt.id] for prompt in self._queue}
        entries.extend(self._queued_rows.values())
        return entries

    _EXTRA_HELP = (
        "Ctrl+P command palette · outline, workspace, checkpoints, live stats and timers\n"
        "Click Copy or Expand on code blocks · Ctrl+B then v opens the viewer\n"
    )

    def _commands(self) -> list[dict[str, Any]]:
        custom = self._custom_entries()
        descriptions = dict(self._COMMANDS)
        # Fill these in for editing instead of running them from autocomplete.
        needs_arg = {"/rename"}
        for cmd, entry in custom.items():
            label = "skill" if isinstance(entry, Skill) else "command"
            desc = one_line(entry.description or str(entry.path), AUTOCOMPLETE_DESCRIPTION_LIMIT)
            descriptions[cmd] = f"{label}: {desc}"
            if isinstance(entry, CustomCommand) and takes_arguments(entry):
                needs_arg.add(cmd)
        return [
            {
                "Name": name,
                "Description": desc,
                "Aliases": [a for a in aliases_for(name) if a not in custom],
                "NeedsArg": name in needs_arg,
                # Require the full name for commands that discard work.
                "Confirm": name in {"/clear", "/new", "/undo"},
            }
            for name, desc in descriptions.items()
        ]

    def _palettes(self) -> dict[str, Any]:
        return {name: palette(theme) for name, theme in self.available_themes.items()}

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
        activity, status, phase = self._status_parts()
        now = time.monotonic()
        hint = self._next_hint(now)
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
            "BatchesCollapsed": self._batches_collapsed,
            "Follow": self._want_follow,
            "Hint": TIPS[hint] if hint else "",
            "TipID": self._tips.offer_id if hint and self.client_tips else "",
            "TrackTips": self.client_tips and self._tips.track_client_actions,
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
