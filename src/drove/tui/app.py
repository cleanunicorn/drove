"""Chat conversation controller and turn orchestration for drove chat."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple, Protocol, get_args

import httpx
from textual.theme import BUILTIN_THEMES, Theme

from drove.chat_commands import (
    COMMANDS,
    EFFORTS,
    _format_threshold,
    _parse_auto_compact_arg,
    aliases_for,
    candidates,
    custom_entries,
    custom_message,
    reasoning_options,
    resolve_alias,
)
from drove.chat_extensions import (
    CustomCommand,
    Skill,
    one_line,
    takes_arguments,
)
from drove.chat_images import (
    ImageAttachment,
    ImageError,
    content_images,
    content_text,
    load_image,
    resolve_path,
    split_paths,
    user_content,
)
from drove.chat_models import CatalogError
from drove.chat_titles import collect_title, title_request
from drove.compaction import (
    CHARS_PER_TOKEN,
    RESTATED,
    CompactionKind,
    apply_summary,
    automatic_mask,
    drop_tool_outputs,
    masking_threshold,
    outgoing_payload_messages,
    past_threshold,
    pending_tokens,
    revert_compaction,
    summary_request,
    summary_span,
    threshold_tokens,
)
from drove.config import (
    DEFAULT_TUI_THEME,
    ChatHint,
    ChatNotify,
    ChatReasoning,
    ModelCost,
    ReasoningEffort,
    ThinkingDisplay,
    load_config,
    save_chat_permissions,
    save_chat_reasoning,
    save_project_context_choice,
    set_config_value,
)
from drove.input_history import add_entry, append_history, load_history
from drove.model_picker import ModelPicker
from drove.permissions import (
    ALLOW_ALL_LABEL,
    TOOL_LABELS,
    Permissions,
    PermissionsModal,
    access_summary,
)
from drove.project_context import ProjectContext, compose_system_prompt, estimate_tokens
from drove.session_export import (
    ExportFormat,
    default_export_path,
    export_format_for,
    render_session,
    write_export,
)
from drove.sessions import (
    Session,
    compute_usage_cost,
    fork_session,
    format_cost,
    list_all_sessions,
    load_session,
    new_session,
    read_asset,
    relocate_session,
    session_endpoint,
    session_path,
    session_plan,
    session_tool_stats,
    settle_background_run,
    validate_session_name,
)
from drove.snapshots import (
    RestoreResult,
    SnapshotError,
    SnapshotMissing,
    SnapshotStore,
    is_snapshot_id,
)
from drove.theme import DROVE_THEME
from drove.tool_policy import (
    TERMINAL,
    WRITE_TOOLS,
    Access,
    Decision,
    Grant,
    PolicyContext,
    cap_output,
    cap_tool_messages,
    command_grants,
    decide,
    is_local_endpoint,
    normalize_command,
    origin_decision,
    parse_grants,
    tool_access,
)
from drove.tools import (
    BackgroundRun,
    FileVersions,
    OriginApproval,
    ToolFailure,
    ToolLoopGuard,
    UserCommandResult,
    awaited_task,
    background_run,
    background_tasks_running,
    normalize_cd_workdir,
    running_background_tasks,
    stop_background_tasks,
)
from drove.tui.approval import (
    _ALLOW_CHOICES,
    _SCOPED_CHOICES,
    InlineToolApproval,
    ProjectContextPrompt,
    UpdatePrompt,
)
from drove.tui.go_dialogs import DialogAdapter
from drove.tui.modals import (
    ChatDetails,
    DetailsBody,
    DiffViewer,
    LegacySessionConfirmation,
    SessionPicker,
    ThemePicker,
)
from drove.tui.notify import NOTIFY_MESSAGES, NotifyEvent, run_system_notify, system_notify_argv
from drove.tui.pane import (
    PANE_MIN_WIDTH,
    PaneState,
    format_duration,
    gauge_bar,
    heading,
)
from drove.tui.previews import (
    TOOL_DENIED,
    TOOL_OUTPUT_LINES,
    WARNINGS_KEPT,
    ToolOutputTail,
    _compact_tokens,
    _context_used,
    compute_edit_diff,
    compute_write_diff,
)
from drove.tui.stream import _chat_error, stream_chat_events
from drove.tui.terminal import TERMINAL_TOOLS, ChatShell, TerminalRequest
from drove.tui.tips import Tips
from drove.tui.widgets import (
    Message,
    QueuedPrompt,
    ShellCommandEntry,
    ToolCallEntry,
    TurnSummary,
)
from drove.update_check import UpdateInfo
from drove.verification import TurnVerification

DIFF_VIEW_MAX_LINES = 2000
COMPACTING = "Compacting…"
logger = logging.getLogger(__name__)


def _take_snapshot(store: SnapshotStore) -> tuple[str | None, str | None]:
    """Snapshot in a worker thread; never raises, so the task's result is always retrieved."""
    try:
        return store.snapshot(), None
    except SnapshotError as error:
        return None, str(error)
    except Exception as error:
        return None, f"File snapshot failed: {error}"


def _restore_summary(result: RestoreResult) -> str:
    if not result.changed and not result.failed:
        return "Files were already as they were then."
    parts = []
    if result.restored:
        parts.append(f"restored {len(result.restored)} file(s)")
    if result.removed:
        parts.append(f"removed {len(result.removed)} created file(s)")
    summary = ("Files: " + ", ".join(parts) + ".") if parts else ""
    if result.failed:
        summary += f" Could not restore: {', '.join(result.failed[:10])}"
        if len(result.failed) > 10:
            summary += f" (+{len(result.failed) - 10} more)"
    return summary.strip()


def _cap_diff(diff: str) -> str:
    lines = diff.rstrip("\n").split("\n")
    if len(lines) <= DIFF_VIEW_MAX_LINES:
        return "\n".join(lines)
    shown = "\n".join(lines[:DIFF_VIEW_MAX_LINES])
    return f"{shown}\n… (+{len(lines) - DIFF_VIEW_MAX_LINES} more diff lines)"


#: Seconds between live tool-output and activity ticks.
PULSE_INTERVAL_SECONDS = 0.1
#: Seconds without a streamed event before the activity row says so.
QUIET_AFTER_SECONDS = 5
#: A model that produced tokens this recently is not probed for a cold start.
COLD_PROBE_AFTER_SECONDS = 60

# Shorter first-to-last-token spans are a burst (a tool call parsed after generation and
# sent at once), not a stream: tokens over that span would claim an absurd speed.
MIN_GENERATION_SPAN_SECONDS = 0.05


def _phase_text(turn: ChatTurn) -> str:
    if turn.phase == "thinking":
        return "Thinking…"
    if turn.phase == "replying":
        return "Replying…"
    if turn.phase == "waiting_after_tool":
        return "Waiting for model after tool…"
    if turn.cold:
        return "Cold start: loading the model…"
    return "Waiting for the first token…"


_IN_TURN_COMPACT_OFF = "Auto-compaction is off for the rest of this reply."


@dataclass
class RequestStream:
    """Counters for one chat request, retained through completion until the next request."""

    number: int
    started: float = field(default_factory=time.monotonic)
    first_event: float | None = None
    last_event: float | None = None
    finished: float | None = None
    events: int = 0


_TITLING = "Generating title…"
_WAIT_FOR_COMMAND = "Wait for the command to finish, or stop it with Esc, first."
_WAIT_TO_SWITCH = "Wait for the reply, or stop it with Esc, before switching models."
# A second Esc within this long of the last one also stops every background command.
STOP_ALL_WINDOW_SECONDS = 1.0


@dataclass
class ChatTurn:
    session: Session
    history: list[dict[str, Any]]
    text: str
    model: str = ""
    images: tuple[ImageAttachment, ...] = ()
    started: bool = False
    # Monotonic time the turn began sending; drives long-turn notifications
    started_at: float | None = None
    # Background commands already running when the turn began; Esc leaves them alone.
    earlier_tasks: frozenset[str] = frozenset()
    stop_requested: bool = False
    finalizing: bool = False
    record: dict[str, Any] = field(default_factory=lambda: {"role": "assistant", "content": ""})
    committed: bool = False
    bubble: Message | None = None
    guard: ToolLoopGuard = field(default_factory=ToolLoopGuard)
    verification: TurnVerification = field(default_factory=TurnVerification)
    tool_count: int = 0
    may_change_files: bool = False
    # Calls being authorized or run. Read-only calls can overlap; others run alone.
    tool_entries: list[ToolCallEntry] = field(default_factory=list)
    tool_tasks: set[asyncio.Task[str]] = field(default_factory=set)
    # Live output of a call that runs alone. Parallel reads do not stream any.
    tool_output: ToolOutputTail | None = None
    # Entries shown while the model writes their calls, until they run or are dropped
    preparing: list[ToolCallEntry] = field(default_factory=list)
    # The user message that started this turn; its file snapshot id is stored on it.
    user_message: dict[str, Any] | None = None
    snapshot_task: asyncio.Task[tuple[str | None, str | None]] | None = None
    # What the activity row reports: "waiting" until the first streamed event, then
    # "thinking" or "replying"; cold when the endpoint said the model was not loaded.
    phase: str = "waiting"
    cold: bool = False
    last_event_at: float | None = None
    # A failed or empty mid-turn summary turns auto-compaction off for the rest of the
    # turn, so it is not requested again after every tool call.
    auto_compact_failed: bool = False
    # When the turn was created, on the plain clock, for the activity row's elapsed time.
    created_at: float = field(default_factory=time.monotonic)
    # Counts streamed events for metrics and stall detection.
    pulse: int = 0

    @property
    def tool_entry(self) -> ToolCallEntry | None:
        return self.tool_entries[-1] if self.tool_entries else None

    def awaited_tasks(self) -> frozenset[str]:
        """Background tasks that a running check_background_task call is waiting for."""
        return frozenset(
            task_id
            for entry in self.tool_entries
            if entry.state == "running"
            and (task_id := awaited_task(entry.tool_name, entry.arguments)) is not None
        )


@dataclass
class ShellRun:
    """A ``!cmd`` the user started: its transcript entry, live output, and stop signal."""

    entry: ShellCommandEntry
    tail: ToolOutputTail = field(default_factory=ToolOutputTail)
    stop: threading.Event = field(default_factory=threading.Event)


def _take_output(entry: ToolCallEntry, output: ToolOutputTail) -> str | None:
    """New live output for *entry*'s view, or None when nothing arrived since last time."""
    if (tail := output.take()) is not None:
        entry._live_output, _ = output.full()
        entry.last_output_at = datetime.now()
    return tail


def _escape_draft(text: str) -> str:
    """Escape *text* so Enter sends it as a message rather than running it as a command."""
    if text.startswith("/"):
        return f"/{text}"
    return f"\\{text}" if text.startswith("!") else text


def _background_commands(count: int) -> str:
    return f"{count} background command{'s' if count != 1 else ''}"


def _output_tail(output: str) -> str:
    """The last lines of *output*, as the live view shows them."""
    lines = output.rstrip("\n").split("\n")
    shown = "\n".join(lines[-TOOL_OUTPUT_LINES:])
    if len(lines) > TOOL_OUTPUT_LINES:
        shown = "… earlier output omitted\n" + shown
    return shown


def _request_chars(history: list[dict[str, Any]]) -> int:
    """Characters *history* adds to a request, to scale and extend token estimates."""
    return len(json.dumps(outgoing_payload_messages(history), ensure_ascii=False))


class Draft(Protocol):
    @property
    def text(self) -> str: ...
    def clear(self) -> object: ...


class TerminalSize(NamedTuple):
    width: int
    height: int


@dataclass
class Pending:
    dialog: DialogAdapter
    callback: Callable[[Any], Any] | None = None


class ChatApp:
    """Headless chat conversation controller driving the Go terminal frontend."""

    def __init__(
        self,
        base_url: str,
        model: str,
        sessions_dir: Path,
        config_path: Path | None,
        system_prompt: str | None = None,
        resume_session: Session | None = None,
        theme: str = DEFAULT_TUI_THEME,
        api_key: str | None = None,
        skip_permissions: bool = False,
        accept_edits: bool = False,
        allow_all: bool = False,
        tool_permissions: Mapping[str, Access] | None = None,
        plan_mode: bool = False,
        project_context: ProjectContext | None = None,
        notify: ChatNotify = "bell",
        notify_after_seconds: float = 30,
        history_file: Path | None = None,
        snapshots_dir: Path | None = None,
        update_check_file: Path | None = None,
    ) -> None:
        self.changed = asyncio.Event()
        self.closed = asyncio.Event()
        self.terminal = TerminalSize(80, 24)
        self.jobs: dict[asyncio.Task[None], str] = {}
        self.items: list[Message | ShellCommandEntry] = []
        self.dialogs: list[Pending] = []
        self.events: list[dict[str, Any]] = []
        self._dialog_number = 0
        self._ticking = False
        self._live_tail = ""
        self._shell_tail = ""
        self._last_stop_at: float | None = None
        # Background tasks whose end is not saved yet, with the sessions that show them.
        self._launches: dict[str, list[Session]] = {}
        # Cleared while the /permissions editor is open: calls that would ask wait for it.
        self._permissions_settled = asyncio.Event()
        self._permissions_settled.set()
        self._want_follow = True
        self._pane_dirty = True
        self._is_generating = False
        self._queued_rows: dict[int, dict[str, str]] = {}
        self._notify_mode: ChatNotify = notify
        self._notify_after_seconds = notify_after_seconds
        self._base_url = base_url.rstrip("/")
        self._endpoint = session_endpoint(self._base_url)
        self._model = model
        self._sessions_dir = sessions_dir
        self._config_path = config_path
        self._system_prompt = system_prompt
        self._api_key = api_key
        self._queue: deque[QueuedPrompt] = deque()
        # Sent-message history (Up/Down, Ctrl+R); None keeps it for this run only.
        self._history_file = history_file
        self._sent: list[str] = load_history(history_file) if history_file is not None else []
        self._history_save_failed = False
        self._next_queue_id = 0
        self._queue_paused = False
        self._generation_worker: asyncio.Task[None] | None = None
        self._turn: ChatTurn | None = None
        self._active_approval: InlineToolApproval | None = None
        self._approval_future: asyncio.Future[str] | None = None
        self._quit_requested = False
        self._model_picker_open = False
        self._last_speed: float | None = None
        self._last_rate_note = ""
        self._last_prompt_tps: float | None = None
        self._last_gen_tps: float | None = None
        self._last_ttft: float | None = None
        self._request_number = 0
        self._request_stream: RequestStream | None = None
        self._last_usage: dict[str, Any] = {}
        # Compaction invalidates the context reading but preserves request metrics.
        self._last_request_usage: dict[str, Any] = {}
        self._last_request_cost: float | None = None
        self._last_files: int | None = None
        self._resumed_estimate = False
        # Context use estimated after a compaction or a resume, shown until the next reply
        # reports it, and the request characters of the history it describes.
        self._context_estimate: int | None = None
        self._context_estimate_chars = 0
        self._context_length: int | None = None
        self._context_request = 0
        # Ctrl+O: tool entries open with full output, for the whole app run.
        self._tool_output_expanded = False
        # The turn whose phase the activity row shows (pulse and elapsed beside it).
        self._activity_phase: ChatTurn | None = None
        # Per model: when it last produced a token. A recent one cannot be a cold start.
        self._model_warm_at: dict[str, float] = {}
        # Warnings shown as toasts, kept so Info can show them after the toast fades.
        self._warnings: deque[str] = deque(maxlen=WARNINGS_KEPT)
        self._tips = Tips()
        self.client_tips = False
        self._tips_path = None
        self._hint_save_failed = False
        self._file_versions: FileVersions = {}
        self._ruff_check = False
        self._auto_compact = True
        self._auto_compact_threshold = 0.85
        self._summary_task: asyncio.Task[str] | None = None
        self._summary_stopped = False
        # Per-model /effort and /thinking choices; read where used, so a model switch
        # (picker, session load) needs no separate restore step.
        self._reasoning: dict[str, ChatReasoning] = {}
        self._model_costs: dict[str, ModelCost] = {}
        self._thinking_display: ThinkingDisplay = "fold"
        # Side pane wanted (F2, /pane); shown only on terminals at least PANE_MIN_WIDTH wide.
        self._pane_wanted = False
        self._last_reply_at: datetime | None = None
        # Or Stopped / Failed, or "Tool calls" mid-turn, for the side pane
        self._last_reply_outcome = "Ended"
        if config_path is not None:
            try:
                config = load_config(config_path)
            except OSError, ValueError:
                pass
            else:
                # The old list included dismissals, so it cannot establish usage.
                # A full list was also how /tips off was saved. Honor that choice.
                legacy_off = set(config.tui_completed_hints) == set(get_args(ChatHint))
                self._tips_path = config_path.with_name(config_path.name + ".tips.json")
                try:
                    self._tips = Tips.load(self._tips_path, enabled=not legacy_off)
                except OSError:
                    self._tips = Tips(enabled=not legacy_off)
                self._ruff_check = config.chat_ruff_check
                self._auto_compact = config.tui_auto_compact
                self._auto_compact_threshold = config.tui_auto_compact_threshold
                self._reasoning = dict(config.tui_reasoning)
                self._model_costs = dict(config.chat_model_costs)
                self._thinking_display = config.tui_thinking_display
                self._pane_wanted = config.tui_side_pane
        self.available_themes: dict[str, Theme] = {
            **BUILTIN_THEMES,
            DROVE_THEME.name: DROVE_THEME,
        }
        self._theme = theme if theme in self.available_themes else DEFAULT_TUI_THEME
        self._session_allowed_tools: set[str] = set()
        self._conversation_rules: frozenset[Grant] | None = None
        # chat_permissions = "allow-all": the state every conversation starts with.
        # /permissions can turn it off for the open conversation.
        self._default_allow_all = allow_all
        self._allow_all = allow_all
        # chat_tool_permissions, and what /permissions chose for the open conversation.
        self._default_access: Mapping[str, Access] = dict(tool_permissions or {})
        self._access: Mapping[str, Access] = self._default_access
        # --dangerously-skip-permissions: approve every call for the whole app run. Never
        # reset by /new, /model or loading a session, and never saved to allowed_tools.
        self._skip_permissions = skip_permissions
        self._accept_edits = accept_edits
        self._plan_mode = plan_mode
        self._cwd = Path.cwd().resolve()
        # File snapshots before each user message, for /undo and /diff; None = off.
        self._snapshots = (
            SnapshotStore(snapshots_dir, self._cwd) if snapshots_dir is not None else None
        )
        self._remote_endpoint = not is_local_endpoint(self._base_url)
        self._call_grant: Grant | None = None
        # Project instruction files are sent only after the user agrees, once per run:
        # None = not asked yet; a remembered choice for this folder answers up front.
        self._project = project_context
        self._project_choice: bool | None = False
        if project_context is not None and project_context.has_project_content():
            self._project_choice = (
                None
                if project_context.remembered is None
                else project_context.remembered == "always"
            )
        self._project_prompt: ProjectContextPrompt | None = None
        self._update_check_file = update_check_file
        self._update_prompt: UpdatePrompt | None = None
        self._pending_update: UpdateInfo | None = None
        self.upgrade_requested = False
        # `!cmd`: the running command, and finished ones waiting for the next message
        self._shell_run: ShellRun | None = None
        self.shell = ChatShell(self._event)
        self._shell_context: list[str] = []
        self._files: list[str] | None = None
        # Images waiting in the composer for the next message, by chip id.
        self._attachments: list[tuple[int, ImageAttachment]] = []
        self._next_attachment_id = 0
        # Capabilities of _capabilities_model from the catalog; None when unknown.
        self._capabilities: tuple[str, ...] | None = None
        self._capabilities_model: str | None = None

        if resume_session:
            if resume_session.model != model:
                raise ValueError("Saved conversation belongs to a different model.")
            if resume_session.endpoint not in {None, self._endpoint}:
                raise ValueError("Saved conversation belongs to a different endpoint.")
            resume_session.endpoint = self._endpoint
            self._session = resume_session
            self._system_prompt = resume_session.system_prompt
            self._history = cap_tool_messages(resume_session.messages)
            self._restore_context_estimate()
        else:
            self._session = new_session(
                model,
                system_prompt,
                endpoint=self._endpoint,
                context=self._context_text(),
                cwd=self._cwd,
            )
            self._history = list(self._session.messages)

    @property
    def session(self) -> Session:
        """The active conversation session."""
        return self._session

    @property
    def size(self) -> TerminalSize:
        return self.terminal

    @property
    def is_running(self) -> bool:
        return not self.closed.is_set()

    @property
    def is_generating(self) -> bool:
        return self._is_generating

    @is_generating.setter
    def is_generating(self, value: bool) -> None:
        if value != self._is_generating:
            self._is_generating = value
            self._update_status()

    @property
    def theme(self) -> str:
        return self._theme

    @theme.setter
    def theme(self, value: str) -> None:
        if value not in self.available_themes:
            raise ValueError(f"Unknown theme: {value}")
        self._theme = value
        self._update_status()

    def exit(self, *args: Any, **kwargs: Any) -> None:
        self.closed.set()
        self.changed.set()

    def _short_cwd(self, directory: Path | None = None) -> str:
        """*directory*, by default the chat's own, with the home directory as ``~``."""
        directory = directory or self._cwd
        try:
            home = Path.home().resolve()
            if directory.is_relative_to(home):
                rel = directory.relative_to(home)
                return "~" if str(rel) == "." else f"~/{rel}"
        except OSError, RuntimeError, ValueError:
            pass
        return str(directory)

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
        self.shell.ring()

    def _update_status(self) -> None:
        self._pane_dirty = True
        self.changed.set()

    def _update_pane(self) -> None:
        self._update_status()

    def _update_activity_meta(self) -> None:
        self.changed.set()

    def _update_guidance(self) -> None:
        self.changed.set()

    def _scroll_to_bottom(self, force: bool = False, output: bool = True) -> None:
        self._want_follow |= force
        self.changed.set()

    def _focus_default_target(self) -> None:
        self._event("focus")

    def _restore_draft(self, text: str) -> None:
        self._event("draft", text)

    def _display_thinking(self, display: str) -> None:
        self.changed.set()

    def _refresh_attachments(self) -> None:
        self.changed.set()

    def _present(self, screen: object, callback: Callable[[Any], Any] | None = None) -> Pending:
        self._dialog_number += 1
        dialog = DialogAdapter(screen, str(self._dialog_number))
        if isinstance(screen, SessionPicker):
            dialog.on_rename = lambda: self._learn_hint("rename")
        pending = Pending(dialog, callback)
        self.dialogs.append(pending)
        self.changed.set()
        return pending

    def _open_dialog(self, screen: object, callback: Callable[[Any], Any] | None = None) -> None:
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

    async def push_screen_wait(self, screen: object) -> Any:
        return await self._wait(screen, asyncio.get_running_loop().create_future())

    def action_show_details(self) -> None:
        self._learn_hint("details")

        def focus_input(result: None) -> None:
            self._focus_default_target()

        self._open_dialog(ChatDetails(self._details_text), focus_input)

    def action_toggle_pane(self) -> None:
        if self.size.width < PANE_MIN_WIDTH:
            self._learn_hint("pane")
            self._open_dialog(ChatDetails(self._stats_text, title="Session stats"))
        else:
            self._set_pane(not self._pane_wanted)

    def _set_pane(self, wanted: bool) -> None:
        """Want the side pane or not, remembered; it shows only on wide terminals."""
        changed = wanted != self._pane_wanted
        if changed:
            self._learn_hint("pane")
        self._pane_wanted = wanted
        self._update_status()
        # Only a change is written: /pane on with the pane already on leaves the file alone.
        warning = self._save_config_value("tui_side_pane", wanted) if changed else None
        if wanted and self.size.width < PANE_MIN_WIDTH:
            # A toast, not a transcript note: it can't land inside a streaming reply.
            self.notify(
                f"Side pane on: it appears at {PANE_MIN_WIDTH}+ columns "
                f"(this terminal has {self.size.width}). F2 shows stats here. /pane off hides it."
            )
        if warning is not None and self._config_path is not None:
            self._warn(f"Side pane choice not saved. {warning}")

    def _pane_state(self) -> PaneState:
        status = ""
        if self._summary_task and self._summary_task.get_name() == COMPACTING:
            status = "Stopping summary…" if self._summary_stopped else "Writing summary…"
        elif self._turn and self._turn.auto_compact_failed:
            status = "Suspended for this turn"

        gen = self._session.generation
        return PaneState(
            model=self._model,
            reasoning=self._reasoning_summary(),
            context_used=self._context_shown(),
            context_estimated=self._context_is_estimate(),
            resumed=self._resumed_estimate,
            context_total=self._context_length,
            threshold=self._auto_compact_threshold if self._auto_compact else None,
            compact_status=status,
            location=f"{self._short_cwd()} · {'remote' if self._remote_endpoint else 'local'}",
            generated=gen.display,
            input_tokens=gen.prompt_display if gen.prompt_reported else "",
            total_tokens=gen.total_display if (gen.prompt_reported or gen.cost_reported) else "",
            cost_usd=gen.cost_display,
            since_fork=gen.since_fork,
            turns=self._session.message_count,
            compactions=len(self._session.compactions),
            snapshots=self._snapshot_off_reason() is None,
            unsafe=self._skip_permissions,
            files=self._last_files,
            title=self._session.title if self._session.name or self._has_turns() else "",
            messages=sum(1 for m in self._history if m.get("role") in {"user", "assistant"}),
            queued=len(self._queue),
            allow_all=self._allow_all,
            allow_limits=self._allow_all and access_summary(True, self._access) != ALLOW_ALL_LABEL,
            outcome=self._last_reply_outcome,
            last_reply_at=self._last_reply_at.strftime("%H:%M:%S") if self._last_reply_at else None,
            ttft=f"{self._last_ttft:.2f}s" if self._last_ttft is not None else None,
            speed=self._format_speed(),
            prompt_tokens=self._last_request_usage.get("prompt_tokens"),
            completion_tokens=self._last_request_usage.get("completion_tokens"),
            last_cost_usd=(
                format_cost(self._last_request_cost)
                if self._last_request_cost is not None
                else None
            ),
            tool_stats=session_tool_stats(self._session),
            plan=tuple(session_plan(self._session)),
            warnings=len(self._warnings),
        )

    # ── Project context ─────────────────────────────────────────────────────────

    def _context_text(self) -> str | None:
        if self._project is None:
            return None
        return self._project.text(include_project=self._project_choice is True)

    def _has_turns(self) -> bool:
        return bool(self._session.compactions) or any(
            msg.get("role") != "system" for msg in self._history
        )

    async def _maybe_ask_project_context(self) -> None:
        """Ask once per run, before the first message of an empty conversation."""
        project = self._project
        if (
            project is None
            or self._project_choice is not None
            or self._project_prompt is not None
            or self._has_turns()
        ):
            return
        prompt = ProjectContextPrompt(
            project.project_labels(),
            estimate_tokens(project.project_size()),
        )
        self._project_prompt = prompt
        await self._present_project(prompt)

    async def _present_project(self, prompt: ProjectContextPrompt) -> None:
        self._present(prompt, self._decide_project_context)

    def _hide_prompt_slot(self) -> None:
        self.changed.set()

    def _decide_project_context(self, choice: str) -> None:
        project = self._project
        self._project_prompt = None
        if project is None:
            return
        load = choice in {"load-once", "load-always"}
        self._project_choice = load
        if choice in {"load-always", "skip-always"}:
            if self._config_path is None:
                self.notify("No config file was supplied; this choice was not remembered.")
            else:
                try:
                    save_project_context_choice(
                        project.root, "always" if load else "never", self._config_path
                    )
                except Exception:
                    self._warn("Could not save this choice to the config file.")
        if not self._has_turns():
            content = compose_system_prompt(self._system_prompt, self._context_text())
            self._history = [{"role": "system", "content": content}] if content else []
            self._session.messages = self._history
        if load:
            self.notify(f"Loaded project instructions: {', '.join(project.project_labels())}")
        self._hide_prompt_slot()
        if self._pending_update is not None:
            pending, self._pending_update = self._pending_update, None
            self._start_job(self._show_update_prompt(pending), exit_on_error=False)
        self._focus_default_target()

    # ── Startup update check ────────────────────────────────────────────────────

    async def _check_for_updates(self) -> None:
        import drove.tui as _tui

        if self._update_check_file is None:
            return
        info = await _tui.check_for_update(self._update_check_file)
        if info is None or not self.is_running:
            return
        needs_project_prompt = (
            self._project is not None and self._project_choice is None and not self._has_turns()
        )
        if self._project_prompt is not None or needs_project_prompt:
            self._pending_update = info
            return
        await self._show_update_prompt(info)

    async def _show_update_prompt(self, info: UpdateInfo) -> None:
        if self._update_prompt is not None:
            return
        if self.is_generating or self._last_reply_at is not None or self.dialogs:
            self.notify(f"Update available: drove {info.latest_version}. Run drove upgrade.")
            return
        self._update_prompt = UpdatePrompt(info)
        self._present(self._update_prompt, self._decide_update)

    def _dismiss_update_prompt(self) -> None:
        prompt, self._update_prompt = self._update_prompt, None
        if prompt is not None:
            self.dialogs = [p for p in self.dialogs if p.dialog.screen is not prompt]
        if self._active_approval is None and self._project_prompt is None:
            self._hide_prompt_slot()

    def _decide_update(self, choice: str) -> None:
        self._dismiss_update_prompt()
        if choice == "upgrade":
            self.upgrade_requested = True
            self.exit()
            return
        if choice == "disable":
            if self._config_path is None:
                self.notify("No config file was supplied; update checks disabled for this run.")
            else:
                try:
                    set_config_value("check_updates", False, self._config_path)
                except Exception:
                    self._warn("Could not save check_updates to the config file.")
                else:
                    self.notify(
                        "Update checks disabled. Re-enable with: drove config check_updates true"
                    )
        self._update_status()
        self._focus_default_target()

    def _project_details(self) -> str:
        project = self._project
        if project is None:
            return "Instructions: Not loaded"
        loaded: list[str] = []
        if project.user_file is not None:
            loaded.append(str(project.user_file.path))
        if self._project_choice:
            loaded.extend(project.project_labels())
        lines = [f"Instructions: {', '.join(loaded) if loaded else 'None'}"]
        if project.has_project_content() and not self._project_choice:
            state = "not asked yet" if self._project_choice is None else "skipped"
            lines.append(f"Project instructions {state}: {', '.join(project.project_labels())}")
        include = self._project_choice is True
        lines.append(
            f"Custom commands: {len(project.commands(include_project=include))}"
            f" · Skills: {len(project.skills(include_project=include))}"
        )
        lines.append(f"Environment context: {'on' if project.environment else 'off'}")
        return "\n".join(lines)

    async def _refresh_context_length(self) -> None:
        import drove.tui as _tui

        self._context_request += 1
        request, model = self._context_request, self._model
        length = await _tui.fetch_context_length(self._base_url, self._api_key, model)
        if request == self._context_request and model == self._model:
            self._context_length = length
            self._update_status()

    def _set_context_length(self, length: int | None) -> None:
        """Supersede any catalog lookup started before this reply or model choice."""
        self._context_request += 1
        self._context_length = length

    async def _display_item(self, item: Message | ShellCommandEntry) -> None:
        self.items.append(item)
        self.changed.set()

    def _displayed(self, item: Message) -> bool:
        return item in self.items

    async def _discard(self, item: Message) -> None:
        if item in self.items:
            self.items.remove(item)
            self.changed.set()

    def _display_queued(self, prompt_id: int, shown: str) -> None:
        # Reuse the controller's placeholders. Rebuilding user_content on every
        # frame would hash the bytes of every queued image again.
        self._queued_rows[prompt_id] = {"ID": str(prompt_id), "Role": "queue", "Body": shown}
        self.changed.set()

    async def _reset_transcript(self) -> None:
        self.items.clear()
        self._event("reset")
        self._scroll_to_bottom(force=True)

    def _order_tool(self, bubble: Message, entry: ToolCallEntry) -> None:
        bubble.tools.remove(entry)
        bubble.tools.append(entry)

    async def _replay_history(self) -> None:
        if self._history and "summary" in self._history[0]:
            await self._display_item(
                Message("system-note", "Earlier turns were compacted into a summary.")
            )
        prev_assistant_model: str | None = None
        for position, msg in enumerate(self._history):
            role = msg["role"]
            if role in ("system", "tool") or msg.get("automated_check"):
                continue
            content = content_text(msg.get("content")) if role == "user" else msg.get("content")
            content = content or ""
            msg_model = msg.get("model") or (self._session.model if role == "assistant" else None)
            if role == "assistant" and msg_model is not None:
                if prev_assistant_model is not None and msg_model != prev_assistant_model:
                    await self._display_item(
                        Message("system-note", f"Switched model to {msg_model}")
                    )
                prev_assistant_model = msg_model
            bubble = Message(
                role,
                content,
                stopped=bool(msg.get("stopped")),
                continuation=(
                    role == "assistant"
                    and position > 0
                    and (
                        self._history[position - 1]["role"] == "tool"
                        or bool(self._history[position - 1].get("automated_check"))
                    )
                    and not msg.get("stopped")
                ),
                model=msg_model,
                thinking_display=self._thinking_display,
            )
            if msg.get("tool_calls"):
                if not content and not msg.get("thinking"):
                    bubble.tool_only = True
            await self._display_item(bubble)

            thinking = msg.get("thinking", "")
            if thinking:
                await bubble.append_thinking(thinking)
                bubble.finish_thinking()

            # Tool IDs need only be unique within their own response.
            tool_results = {}
            for following in range(position + 1, len(self._history)):
                item = self._history[following]
                if item["role"] != "tool":
                    break
                tool_results[item["tool_call_id"]] = item.get("content", "")
            runs = msg.get("tool_runs")
            for index, tc in enumerate(msg.get("tool_calls", [])):
                func = tc.get("function", {})
                name = func.get("name", "")
                arguments = func.get("arguments", "")
                result = tool_results.get(tc.get("id", ""), "")
                entry = await bubble.append_tool_call(
                    name, arguments, result, expanded=self._tool_output_expanded
                )
                if isinstance(runs, list) and index < len(runs):
                    entry.restore_run(runs[index])

        self._scroll_to_bottom(force=True)

    # ── Slash commands ──────────────────────────────────────────────────────────

    _COMMANDS = COMMANDS | {
        "/shell": "/shell [close] — take over Bash · Ctrl+] switches between it and chat",
    }

    # Built-ins that do nothing useful without an argument: Enter on a partly typed one
    # in autocomplete fills it in (with a trailing space) instead of running it.
    _ARGUMENT_REQUIRED = frozenset({"/rename"})
    # Commands that discard work run from autocomplete only when typed in full: Enter
    # on a partly typed one fills it in, and a second Enter runs it.
    _CONFIRM_BY_NAME = frozenset({"/clear", "/new", "/undo"})

    def _needs_argument(self, cmd: str) -> bool:
        """Whether Enter in autocomplete should fill *cmd* in rather than run it."""
        if cmd in self._COMMANDS:
            return cmd in self._ARGUMENT_REQUIRED
        entry = self._custom_entries().get(cmd)
        return isinstance(entry, CustomCommand) and takes_arguments(entry)

    def _custom_entries(self) -> dict[str, CustomCommand | Skill]:
        return custom_entries(self._project, self._project_choice is True, reserved=self._COMMANDS)

    def _shadowed_entries(self) -> list[CustomCommand | Skill]:
        """Custom commands and skills hidden by a built-in or an earlier entry's name."""
        used = self._custom_entries()
        return [
            item
            for item in candidates(self._project, self._project_choice is True)
            if used.get(f"/{item.name}") is not item
        ]

    def _custom_message(self, text: str) -> str | None:
        """The message a custom ``/name args`` sends; None when *text* is not custom."""
        parts = text.split(None, 1)
        entry = self._custom_entries().get(parts[0].lower())
        if entry is None:
            return None
        arguments = parts[1].strip() if len(parts) > 1 else ""
        return custom_message(entry, arguments)

    def _resolve_alias(self, text: str) -> str:
        """*text* with a built-in alias (``/resume``) spelled as its command (``/sessions``)."""
        return resolve_alias(text, self._custom_entries())

    def _typed_command_error(self, text: str) -> str | None:
        """:meth:`_command_error` for *text* as typed, naming an alias the way it was typed.

        ``/reset now`` reports "/reset takes no arguments", not "/clear takes …".
        """
        resolved = self._resolve_alias(text)
        error = self._command_error(resolved)
        if error is None or resolved == text:
            return error
        alias, command = text.split(None, 1)[0].lower(), resolved.split(None, 1)[0]
        return re.sub(rf"(?<![\w/]){re.escape(command)}(?![\w-])", alias, error)

    def _command_error(self, text: str) -> str | None:
        parts = text.split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd not in self._COMMANDS:
            if cmd in self._custom_entries():
                return None
            return f"Unknown command '{cmd}'. Try /help, or start with // to send literal text."
        if arg and cmd not in {
            "/shell",
            "/theme",
            "/tips",
            "/compact",
            "/autocompact",
            "/effort",
            "/thinking",
            "/undo",
            "/diff",
            "/pane",
            "/plan",
            "/rename",
            "/export",
            "/image",
        }:
            return f"{cmd} takes no arguments. Start with // to send literal slash-prefixed text."
        if cmd == "/shell" and arg not in {"", "close"}:
            return "Use /shell to open Bash or /shell close to end it."
        if cmd == "/compact" and arg not in {"", "tools"}:
            return (
                "Use /compact to summarise the conversation or /compact tools to drop old output."
            )
        if cmd == "/autocompact" and arg.split() and _parse_auto_compact_arg(arg) is None:
            return "Use /autocompact on or off, or a threshold between 0 and 1 (e.g. 0.8 or 80%)."
        if cmd == "/effort" and arg.lower() not in {"", "off", *self._EFFORTS}:
            return "Use /effort low, medium or high, or /effort off to send no effort."
        if cmd == "/thinking" and arg.lower() not in {"", "on", "off", *self._DISPLAYS}:
            return (
                "Use /thinking on or off to ask the model to think, "
                "or /thinking show, fold or hide to change how thinking is shown."
            )
        if cmd == "/tips" and arg not in {"", "off"}:
            return "Use /tips to restart guidance or /tips off to hide it."
        if cmd == "/undo" and arg and not (arg.isdigit() and int(arg) > 0):
            return "Use /undo to rewind your last message, or /undo N for the last N."
        if cmd == "/pane" and arg not in {"", "on", "off"}:
            return "Use /pane to toggle the side pane, or /pane on or /pane off."
        if cmd == "/plan" and arg.lower() not in {"", "on", "off"}:
            return (
                "Use /plan to view the current plan, or /plan on or /plan off for"
                " read-only planning mode."
            )
        if cmd == "/diff" and arg not in {"", "all"}:
            return "Use /diff for changes since your last message, or /diff all for the session."
        if cmd == "/rename":
            if not arg:
                return "Use /rename NAME to name this conversation."
            try:
                validate_session_name(arg)
            except ValueError as exc:
                return str(exc)
        if cmd == "/theme" and len(arg.split()) > 1:
            return "Use /theme to pick a theme, or /theme NAME to set one."
        if cmd == "/theme" and arg and arg not in self.available_themes:
            return f"Unknown theme '{arg}'. Run /theme to pick one."
        return None

    async def _dispatch_command(self, text: str) -> None:
        if error := self._typed_command_error(text):
            await self._show_note(error)
            return
        text = self._resolve_alias(text)
        parts = text.split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if self._shell_run is not None and cmd in {
            "/new",
            "/clear",
        }:
            await self._show_note(_WAIT_FOR_COMMAND)
            return

        if self.is_generating and cmd in {"/new", "/clear", "/fork"}:
            await self._show_note(
                "Stop the reply and wait for any running tool before changing sessions."
            )
            return

        self._tips.advance()
        if cmd == "/shell":
            if self.dialogs:
                self.notify("Answer or close the prompt before you switch to Bash.")
            elif self.shell.in_use:
                self.notify("Wait for the model to finish with the shell.")
            elif arg == "close":
                self.shell.close()
                await self._show_note("Shell closed.")
            elif self._plan_mode and not self.shell.active:
                await self._show_note("Turn off plan mode before opening a shell.")
            elif not self.shell.supported:
                await self._show_note("Update the Go chat client to use /shell.")
            else:
                result = await self.shell.run(
                    TerminalRequest("", private=True),
                    self._cwd,
                    on_handoff=lambda: self._learn_hint("shell"),
                )
                if not isinstance(result, ToolFailure):
                    result = "Still running" if self.shell.busy else "Shell stays open"
                    result += " · Ctrl+] to go back"
                self.notify(result)
        elif cmd == "/permissions":
            self._learn_hint("permissions")
            policy = self._policy_context()
            self._permissions_settled.clear()
            self._open_dialog(
                PermissionsModal(
                    policy.grants,
                    self._allow_all,
                    self._cwd,
                    self._remote_endpoint,
                    self._configured_grants(),
                    access=self._access,
                    accept_edits=self._accept_edits,
                    skip=self._skip_permissions,
                    shell_trusted=self.shell.trusted,
                ),
                self._apply_permissions,
            )
        elif cmd == "/context":
            self._learn_hint("context")
            self._open_dialog(ChatDetails(self._context_details, title="Context"))
        elif cmd == "/info":
            self.action_show_details()
        elif cmd == "/compact":
            if await self._compact("tools" if arg == "tools" else "summary"):
                self._learn_hint("compact-tools" if arg == "tools" else "compact")
            if not self._quit_requested:
                await self._dispatch_queued()
        elif cmd == "/autocompact":
            await self._set_auto_compact(arg)
        elif cmd == "/undo":
            await self._undo(int(arg) if arg else 1)
        elif cmd == "/diff":
            await self._show_diff(everything=arg == "all")
        elif cmd == "/pane":
            self._set_pane(not self._pane_wanted if not arg else arg == "on")
        elif cmd == "/plan":
            token = arg.lower()
            if not token:
                self._learn_hint("plan")
                self._open_plan_dialog()
                return
            if self._plan_mode != (token == "on"):
                self._learn_hint("plan-mode")
            self._plan_mode = token == "on"
            self._update_status()
            if self._plan_mode:
                await self._show_note(
                    "Plan mode is on (read-only: write_file, edit_file, and shell_execute are"
                    " blocked). Use /plan off when ready to implement."
                )
            else:
                await self._show_note(
                    "Plan mode is off. Edits and shell commands follow normal tool permissions."
                )
        elif cmd == "/tips":
            self._tips = Tips(enabled=arg != "off")
            self._save_hint_progress()
            self._update_guidance()
        elif cmd == "/skills":
            self._learn_hint("skills")
            await self._show_note(self._skills_note())
        elif cmd == "/help":
            self._learn_hint("help")
            custom = self._custom_entries()
            help_lines = []
            for k, v in self._COMMANDS.items():
                aliases = [a for a in aliases_for(k) if a not in custom]
                also = f" (also {', '.join(aliases)})" if aliases else ""
                help_lines.append(f"  {k:<12} {v}{also}")
            lines = "\n".join(help_lines)
            await self._show_note(
                f"Available commands:\n{lines}\n\n"
                f"{self._custom_help()}"
                "Enter send · Shift+Enter newline · Esc stop reply\n"
                "Esc twice quickly also stops every background command\n"
                "Inline approvals: y allow · n/Esc deny · s session · a always · g allow all\n"
                "Project instructions: y load · n/Esc skip · a always here · x never here\n"
                "↑/↓ on the first/last line recall sent messages · Ctrl+R search them\n"
                "↑ in an empty composer takes back the last queued message\n"
                "F1 this help · F2 side pane or stats · Ctrl+C / Ctrl+Q quit\n"
                "Tab focus messages and controls\n"
                "Ctrl+Y copy focused message · Ctrl+B copy its code\n"
                "Ctrl+] switch between chat and Bash · programs keep running\n"
                "Ctrl+O show or fold full tool output · Enter on a focused tool toggles it\n"
                "Ctrl+F find · Enter/F3 older · Shift+Enter/Shift+F3 newer · Esc close\n"
                "Alt+↑ / Alt+↓ previous / next prompt you sent\n"
                "Alt+← / Alt+→ previous / next failed command · Enter expands\n"
                "Ctrl+End jump to the newest output and keep following it\n"
                "Paste or drop an image file to attach it · Delete removes a focused image\n"
                "/ lists commands: Enter or a click runs one · Tab fills it in to add arguments\n"
                "Start with // to send literal text beginning with /\n"
                "@ picks a file path from the working directory (Tab/Enter insert, Esc closes)\n"
                "!cmd runs cmd with /bin/sh here and sends its output with your next message\n"
                "!!cmd runs it without sharing · Esc stops it · \\! sends a literal !"
            )

        elif cmd == "/model":
            await self._choose_model()
            # A command that finished behind the picker left its queued messages waiting.
            await self._dispatch_queued()

        elif cmd == "/effort":
            await self._set_effort(arg.lower())

        elif cmd == "/thinking":
            await self._set_thinking(arg.lower())

        elif cmd == "/image":
            await self._image_command(arg)

        elif cmd in ("/clear", "/new"):
            self._learn_hint("new")
            await self._reset_transcript()
            self._session = new_session(
                self._model,
                self._system_prompt,
                endpoint=self._endpoint,
                context=self._context_text(),
                cwd=self._cwd,
            )
            self._history = list(self._session.messages)
            self._shell_context.clear()
            self._return_queue()
            self._reset_permissions()
            self._reset_last_reply_metrics()
            self._update_status()
            await self._maybe_ask_project_context()

        elif cmd == "/sessions":
            warnings: list[str] = []
            sessions = await asyncio.to_thread(
                list_all_sessions,
                self._sessions_dir,
                endpoint=self._endpoint,
                include_legacy=True,
                warn=warnings.append,
            )
            for message in warnings:
                logger.warning("%s", message)
            if not sessions:
                await self._show_note("No saved conversations for this endpoint.")
                return
            self._learn_hint("sessions")
            picker = SessionPicker(
                sessions,
                current_model=self._model,
                sessions_dir=self._sessions_dir,
                active_session_id=self._session.id,
                cwd=str(self._cwd),
                rename_active=self._set_name,
            )
            result = await self.push_screen_wait(picker)
            if result is not None:
                if (result.model, result.id) == (self._session.model, self._session.id):
                    # Already open; the picker's copy may predate a reply that ran behind it.
                    return
                if await self._session_change_blocked():
                    return
                if result.endpoint is None and not await self.push_screen_wait(
                    LegacySessionConfirmation(self._endpoint)
                ):
                    return
                await self._load_session(result)

        elif cmd == "/theme":
            if not arg:
                # The picker previews each highlighted theme and restores the original on Esc.
                picked = await self.push_screen_wait(
                    ThemePicker(sorted(self.available_themes), self.theme)
                )
                if picked is not None:
                    await self._apply_theme(picked)
            elif arg not in self.available_themes:
                await self._show_note(f"Unknown theme '{arg}'. Run /theme to pick one.")
            else:
                await self._apply_theme(arg)

        elif cmd == "/save":
            try:
                self._save_current()
            except Exception as error:
                await self._show_note(f"Could not save the session: {error}")
            else:
                self._learn_hint("save")
                await self._show_note(f"Session saved  ({self._session.id})")

        elif cmd == "/title":
            await self._generate_title()
            if not self._quit_requested:
                await self._dispatch_queued()

        elif cmd == "/rename":
            await self._rename(arg)

        elif cmd == "/fork":
            await self._fork()

        elif cmd == "/export":
            await self._export(arg)

        else:
            await self._show_note(f"Unknown command '{cmd}'. Try /help.")

    def _custom_help(self) -> str:
        """The /help section for custom commands and skills, with a blank line after it."""
        commands = [
            (key, entry)
            for key, entry in self._custom_entries().items()
            if isinstance(entry, CustomCommand)
        ]
        lines: list[str] = []
        if commands:
            lines.append("Custom commands:")
            lines.extend(
                f"  {key:<12} {entry.description or entry.path}" for key, entry in commands
            )
        skills = [key for key, entry in self._custom_entries().items() if isinstance(entry, Skill)]
        if skills:
            lines.append(f"Skills (/skills to list): {' '.join(skills)}")
        shadowed = self._shadowed_entries()
        if shadowed:
            lines.append("Ignored (name already taken):")
            lines.extend(f"  /{item.name}  {item.path}" for item in shadowed)
        return "\n".join(lines) + "\n\n" if lines else ""

    def _skills_note(self) -> str:
        project = self._project
        include = self._project_choice is True
        skills = project.skills(include_project=include) if project is not None else []
        if not skills:
            hidden = project is not None and project.project_skills and not include
            note = "No skills found. Add skills/<name>/SKILL.md beside the config file."
            if hidden:
                note += " The project's skills load with its instructions."
            return note
        entries = self._custom_entries()
        lines = ["Skills (the model reads one when relevant):"]
        for skill in skills:
            usable = entries.get(f"/{skill.name}") is skill
            command = f"/{skill.name}" if usable else f"{skill.name} (name taken)"
            lines.append(f"  {command} — {skill.description}\n      {skill.path}")
        return "\n".join(lines)

    # ── Reasoning controls ─────────────────────────────────────────────────────

    _EFFORTS = EFFORTS
    _DISPLAYS: tuple[ThinkingDisplay, ...] = ("show", "fold", "hide")

    def _reasoning_prefs(self, model: str) -> tuple[ReasoningEffort | None, bool]:
        prefs = self._reasoning.get(model, {})
        return prefs.get("effort"), prefs.get("thinking", True)

    def _reasoning_options(self, model: str) -> dict[str, Any]:
        return reasoning_options(*self._reasoning_prefs(model))

    def _chat_request_options(self, model: str) -> dict[str, Any]:
        """Options for chat replies, separate from summaries and tool requests."""
        options = self._reasoning_options(model)
        if self.shell.supported and not self._plan_mode:
            options["tools"] = TERMINAL_TOOLS
        return options

    def _reasoning_summary(self) -> str:
        effort, thinking = self._reasoning_prefs(self._model)
        parts = [] if effort is None else [f"effort {effort}"]
        if not thinking:
            parts.append("thinking off")
        return " · ".join(parts)

    async def _set_effort(self, arg: str) -> None:
        effort, thinking = self._reasoning_prefs(self._model)
        if not arg:
            current = effort or "off (not sent)"
            await self._show_note(
                f"Reasoning effort for {self._model}: {current}\n"
                "Use /effort low, medium or high, or /effort off."
            )
            return
        new_effort: ReasoningEffort | None = next((e for e in self._EFFORTS if e == arg), None)
        warning = self._store_reasoning(new_effort, thinking)
        if new_effort != effort:
            self._learn_hint("effort")
        label = f"set to {new_effort}" if new_effort else "off; no effort is sent"
        note = f"Reasoning effort {label} for {self._model}."
        if new_effort and not thinking:
            note += " Thinking is off, so the effort is not sent until /thinking on."
        await self._show_note(f"{note} {warning}" if warning else note)

    async def _set_thinking(self, arg: str) -> None:
        effort, thinking = self._reasoning_prefs(self._model)
        if not arg:
            state = "on (model default)" if thinking else "off (enable_thinking=false)"
            await self._show_note(
                f"Thinking for {self._model}: {state}\n"
                f"Display: {self._thinking_display}\n"
                "Use /thinking on or off, or /thinking show, fold or hide."
            )
            return
        display = next((d for d in self._DISPLAYS if d == arg), None)
        if display is not None:
            if display != self._thinking_display:
                self._learn_hint("thinking")
            self._thinking_display = display
            self._display_thinking(display)
            warning = self._save_config_value("tui_thinking_display", display)
            note = f"Thinking display set to {display}."
            await self._show_note(f"{note} {warning}" if warning else note)
            return
        enabled = arg == "on"
        warning = self._store_reasoning(effort, enabled)
        if enabled != thinking:
            self._learn_hint("thinking")
        note = (
            f"Thinking on for {self._model}; the model decides."
            if enabled
            else f"Thinking off for {self._model}; models whose template reads "
            "enable_thinking reply without thinking."
        )
        await self._show_note(f"{note} {warning}" if warning else note)

    def _store_reasoning(self, effort: ReasoningEffort | None, thinking: bool) -> str | None:
        """Apply *model*'s choice now and save it; return a warning when it was not saved."""
        model = self._model
        entry: ChatReasoning = {}
        if effort is not None:
            entry["effort"] = effort
        if not thinking:
            entry["thinking"] = False
        if entry:
            self._reasoning[model] = entry
        else:
            self._reasoning.pop(model, None)
        self._update_status()
        if self._config_path is None:
            return "Not saved: no config file was supplied."
        try:
            save_chat_reasoning(model, effort, thinking, self._config_path)
        except Exception:
            return "Warning: could not save it; it applies until you quit."
        return None

    async def _set_auto_compact(self, arg: str) -> None:
        if not arg.split():
            pct = _format_threshold(self._auto_compact_threshold)
            state = f"on at {pct} of context" if self._auto_compact else f"off (threshold: {pct})"
            await self._show_note(
                f"Auto-compaction: {state}.\n"
                "Use /autocompact on or off, or /autocompact 0.8 (or 80%) to turn it on "
                "at that threshold."
            )
            return
        parsed = _parse_auto_compact_arg(arg)
        if parsed is None:
            return
        enabled, threshold = parsed
        previous = self._auto_compact, self._auto_compact_threshold
        warnings: list[str] = []
        if threshold is not None:
            self._auto_compact_threshold = threshold
            if warning := self._save_config_value("tui_auto_compact_threshold", threshold):
                warnings.append(warning)
        self._auto_compact = enabled
        if previous != (self._auto_compact, self._auto_compact_threshold):
            self._learn_hint("autocompact")
        if warning := self._save_config_value("tui_auto_compact", enabled):
            warnings.append(warning)
        pct = _format_threshold(self._auto_compact_threshold)
        note = f"Auto-compaction on at {pct} of context." if enabled else "Auto-compaction off."
        unique_warnings = list(dict.fromkeys(warnings))
        if unique_warnings:
            note = f"{note} {' '.join(unique_warnings)}"
        await self._show_note(note)

    def _save_config_value(self, key: str, value: Any) -> str | None:
        if self._config_path is None:
            return "Not saved: no config file was supplied."
        try:
            set_config_value(key, value, self._config_path)
        except Exception:
            return "Warning: could not save it; it applies until you quit."
        return None

    def _save_current(self, *, touch: bool = True) -> None:
        """Save the open conversation. Saving a live draft always counts as activity."""
        import drove.tui as _tui

        if self._turn is not None and self._turn.session is self._session:
            self._save_turn(self._turn, include_draft=True)
        else:
            _tui.save_session(self._sessions_dir, self._session, touch=touch)

    async def _generate_title(self) -> None:
        if self.is_generating:
            await self._show_note("Wait for the reply or stop it before generating a title.")
            return
        if not self._session.message_count:
            await self._show_note("Send a message before generating a title.")
            return

        previous = self._session.name
        self.is_generating = True
        try:
            result = await self._run_summary(title_request(self._history), self._model, title=True)
            if result is None:
                await self._show_note("Title generation stopped.")
            elif self._session.name != previous:
                await self._show_note("Kept the name you set while the title was generating.")
            else:
                await self._rename(result, generated=True)
        except Exception as error:
            await self._show_note(
                f"Could not generate a title: {_chat_error(error, self._endpoint)}"
            )
        finally:
            self.is_generating = False
            self._update_status()
            if self._quit_requested:
                self.exit()

    def _set_name(self, name: str | None) -> None:
        """Name the open conversation and save it, keeping the old name if that fails."""
        previous = self._session.name
        self._session.name = name
        if self._session.message_count > 0:
            try:
                self._save_current(touch=False)
            except Exception:
                self._session.name = previous
                raise
        self._update_status()

    async def _rename(self, name: str, *, generated: bool = False) -> None:
        name = validate_session_name(name)
        previous = self._session.name
        try:
            self._set_name(name)
        except Exception as error:
            await self._show_note(f"Could not save the new name: {error}")
            return
        if generated or previous != name:
            self._learn_hint("title" if generated else "rename")
        await self._show_note(f"Conversation renamed to “{self._session.name}”.")

    async def _fork(self) -> None:
        import drove.tui as _tui

        if self._session.message_count == 0:
            await self._show_note("Nothing to fork yet: send a message first.")
            return
        self._session.messages = self._history
        try:
            # Forking is not activity in the original: keep its place in the picker.
            _tui.save_session(self._sessions_dir, self._session, touch=False)
            fork = fork_session(self._session, self._sessions_dir)
            _tui.save_session(self._sessions_dir, fork)
        except Exception as error:
            await self._show_note(f"Could not fork the conversation: {error}")
            return
        for sessions in self._launches.values():
            if any(session.id == self._session.id for session in sessions):
                sessions.append(fork)
        self.shell.close()
        self._session = fork
        self._learn_hint("fork")
        self._history = fork.messages
        self._reset_last_reply_metrics()
        self._restore_context_estimate()
        self._update_status()
        await self._show_note(
            f"Forked into “{fork.title}”. Replies now continue the copy; "
            "the original is unchanged under /sessions."
        )

    def _export_target(self, arg: str) -> tuple[ExportFormat, Path | None]:
        """Parse ``[md|html] [PATH]``; a relative PATH is inside the chat's directory."""
        fmt: str | None = None
        rest = arg.strip()
        head, _, tail = rest.partition(" ")
        if head.lower() in {"md", "html", "markdown"}:
            fmt, rest = head, tail.strip()
        path = Path(rest).expanduser() if rest else None
        if path is not None and not path.is_absolute():
            path = self._cwd / path
        return export_format_for(path, fmt), path

    async def _export(self, arg: str) -> None:
        fmt, path = self._export_target(arg)
        snapshot = Session(
            self._session.model,
            self._session.id,
            list(self._history),
            self._session.system_prompt,
            self._session.created_at,
            self._session.updated_at,
            self._session.endpoint,
            cwd=self._session.cwd,
            name=self._session.name,
        )
        path = path or default_export_path(snapshot, fmt, self._cwd)
        text = render_session(snapshot, fmt)
        try:
            await asyncio.to_thread(write_export, path, text)
        except FileExistsError:
            await self._show_note(f"{path} already exists. Choose another path: /export {fmt} PATH")
            return
        except OSError as error:
            await self._show_note(f"Could not export the conversation: {error}")
            return
        self._learn_hint("export")
        await self._show_note(f"Exported to {path}")

    async def _choose_model(self) -> None:
        import drove.tui as _tui

        if self._model_picker_open:
            return
        if self.is_generating:
            await self._show_note(_WAIT_TO_SWITCH)
            return
        self._model_picker_open = True
        try:
            try:
                models = await _tui.fetch_models_async(self._base_url, self._api_key)
            except CatalogError as exc:
                await self._show_note(str(exc))
                return
            if self.is_generating:
                await self._show_note(_WAIT_TO_SWITCH)
                return
            picker = ModelPicker(models, self._model)
            selected = await self.push_screen_wait(picker)
            start_new = getattr(picker, "start_new", False)
            if selected is None:
                return
            if self.is_generating:
                await self._show_note(_WAIT_TO_SWITCH)
                return
            if start_new and self._shell_run is not None:
                await self._show_note(_WAIT_FOR_COMMAND)
                return
            selected_model = next(model for model in models if model.id == selected)
            if selected == self._model and not start_new:
                self._set_context_length(selected_model.context_length)
                self._update_status()
                return

            has_turns = any(msg.get("role") != "system" for msg in self._history)
            if start_new:
                if has_turns:
                    try:
                        _tui.save_session(self._sessions_dir, self._session)
                    except OSError, ValueError:
                        await self._show_note(
                            "Could not save this conversation. Model was not changed."
                        )
                        return
                system_prompt = self._session.system_prompt
                self._session = new_session(
                    selected,
                    system_prompt,
                    endpoint=self._endpoint,
                    context=self._context_text(),
                    cwd=self._cwd,
                )
                self._system_prompt = system_prompt
                self._history = list(self._session.messages)
                self._shell_context.clear()
                await self._reset_transcript()
                self._return_queue()
                await self._maybe_ask_project_context()
            else:
                try:
                    relocate_session(
                        self._sessions_dir,
                        self._session,
                        selected,
                        save_fn=_tui.save_session,
                    )
                except OSError, ValueError:
                    await self._show_note(
                        "Could not save this conversation. Model was not changed."
                    )
                    return
                if has_turns:
                    await self._show_note(f"Switched model to {selected}")

            self._learn_hint("model")
            self._model = selected
            self._capabilities_model = selected
            self._capabilities = selected_model.capabilities
            self._set_context_length(selected_model.context_length)
            self._reset_permissions()
            self._reset_last_reply_metrics()
            self._update_status()
            self._focus_default_target()
        finally:
            self._model_picker_open = False

    async def _show_note(self, text: str) -> None:
        bubble = Message("system-note", text)
        await self._display_item(bubble)
        self._update_status()
        self._scroll_to_bottom()

    # ── File snapshots (/undo, /diff) ──────────────────────────────────────────

    def _snapshot_off_reason(self) -> str | None:
        if self._snapshots is None:
            return "File snapshots are off (snapshots = false in the config)."
        return self._snapshots.disabled

    async def _await_snapshot(self, turn: ChatTurn) -> None:
        """Wait for this turn's file snapshot and record its id on the user message.

        Tools never run before the snapshot is taken, so /undo can restore what they change.
        """
        task = turn.snapshot_task
        if task is None:
            return
        snapshot_id, error = await asyncio.shield(task)
        if turn.snapshot_task is not task:
            return
        turn.snapshot_task = None
        message = turn.user_message
        if snapshot_id is not None and message is not None:
            message["snapshot"] = snapshot_id
        elif error is not None:
            await self._show_note(f"{error}\n/undo will not restore files for this message.")

    async def _undo(self, count: int) -> None:
        """Restore files to before the Nth-last user message and rewind the conversation."""
        import drove.tui as _tui

        if self.is_generating:
            await self._show_note("Stop the reply and wait for any running tool before /undo.")
            return
        # Live messages plus those compactions archived (a restated copy counts once).
        available = sum(
            1
            for msg in [
                *(m for r in self._session.compactions for m in r["messages"]),
                *self._history,
            ]
            if msg["role"] == "user" and not msg.get(RESTATED)
        )
        if not available:
            await self._show_note("Nothing to undo yet.")
            return
        if count > available:
            await self._show_note(f"Only {available} message(s) in this conversation to undo.")
            return
        # A message a summary replaced comes back first: compactions are undone, newest
        # first, until it is live again (not a restated copy).
        history, compactions = list(self._history), list(self._session.compactions)
        users = [
            i
            for i, msg in enumerate(history)
            if msg["role"] == "user" and not msg.get("automated_check")
        ]
        while compactions and (count > len(users) or history[users[-count]].get(RESTATED)):
            record = compactions.pop()
            previous = next((r["summary"] for r in reversed(compactions) if "summary" in r), None)
            history = revert_compaction(history, record, previous)
            users = [
                i
                for i, msg in enumerate(history)
                if msg["role"] == "user" and not msg.get("automated_check")
            ]
        index = users[-count]
        message = history[index]
        snapshot_id = message.get("snapshot")
        files = self._snapshot_off_reason()
        if files is None and not is_snapshot_id(snapshot_id):
            files = "No file snapshot was recorded for that message."
        if files is None:
            assert self._snapshots is not None and isinstance(snapshot_id, str)
            try:
                result = await asyncio.to_thread(self._snapshots.restore, snapshot_id)
            except SnapshotMissing as error:
                files = str(error)
            except (SnapshotError, OSError) as error:
                await self._show_note(f"Could not restore files; nothing was undone. {error}")
                return
            else:
                self._file_versions.clear()
                files = _restore_summary(result)
        else:
            files += " Files were not changed."
        self._learn_hint("undo")
        self._history = history[:index]
        self._session.messages = self._history
        self._session.compactions = compactions
        self._reset_last_reply_metrics()
        # The saved count described the longer conversation; a resume would overstate it.
        self._session.context_tokens = None
        try:
            _tui.save_session(self._sessions_dir, self._session)
        except (OSError, ValueError) as error:
            self._warn(f"Could not save the session: {error}")
        await self._reset_transcript()
        await self._replay_history()
        content = message["content"]
        typed = message.get("typed")
        text = typed if isinstance(typed, str) else content_text(content, images=False)
        self._restore_draft(_escape_draft(text))
        session = self._session
        images, missing = await asyncio.to_thread(
            content_images, content, lambda asset: read_asset(self._sessions_dir, session, asset)
        )
        self._reattach(images)
        if missing:
            files += f"\nImages no longer available: {', '.join(missing)}."
        rewound = "your last message" if count == 1 else f"your last {count} messages"
        await self._show_note(f"Rewound {rewound}; the message is back in the composer.\n{files}")

    async def _show_diff(self, *, everything: bool) -> None:
        """Show file changes since the last user message (or the session's first snapshot)."""
        if reason := self._snapshot_off_reason():
            await self._show_note(reason)
            return
        assert self._snapshots is not None
        # A summary can archive the last snapshot just before the user opens /diff.
        users = list(self._session.user_messages())
        if everything:
            message = next((m for m in users if is_snapshot_id(m.get("snapshot"))), None)
        else:
            message = users[-1] if users else None
        snapshot_id = message.get("snapshot") if message is not None else None
        if not isinstance(snapshot_id, str) or not is_snapshot_id(snapshot_id):
            await self._show_note("No file snapshot was recorded for this conversation yet.")
            return
        since = "the start of this conversation" if everything else "your last message"
        try:
            stat, diff = await asyncio.to_thread(self._snapshots.diff, snapshot_id)
        except (SnapshotError, OSError) as error:
            await self._show_note(f"Could not compute the diff: {error}")
            return
        self._learn_hint("diff")
        if not diff:
            await self._show_note(f"No file changes since {since}.")
            return
        self._open_dialog(DiffViewer(f"Changes since {since} · {stat}", _cap_diff(diff)))

    async def _session_change_blocked(self) -> bool:
        """Say why another conversation cannot be opened now, if it cannot."""
        if self.is_generating:
            await self._show_note("Stop the reply before changing sessions.")
        elif self._shell_run is not None:
            await self._show_note(_WAIT_FOR_COMMAND)
        else:
            return False
        return True

    async def _load_session(self, session: Session) -> None:
        import drove.tui as _tui

        if await self._session_change_blocked():
            return
        if session.endpoint not in {None, self._endpoint}:
            await self._show_note("This conversation belongs to a different endpoint.")
            return
        if session.endpoint is None:
            session.endpoint = self._endpoint
            try:
                _tui.save_session(self._sessions_dir, session)
            except OSError, ValueError:
                session.endpoint = None
                await self._show_note(
                    "Could not assign this conversation. Session was not changed."
                )
                return
        model_changed = session.model != self._model
        self._model = session.model
        self._session = session
        self._system_prompt = session.system_prompt
        self._reset_permissions()
        self._history = cap_tool_messages(session.messages)
        self._shell_context.clear()
        self._reset_last_reply_metrics()
        self._restore_context_estimate()
        if model_changed:
            self._context_length = None
            self._start_job(self._refresh_context_length(), exit_on_error=False)
        await self._reset_transcript()
        self._return_queue()
        self._update_status()
        await self._replay_history()

    async def _apply_theme(self, theme: str) -> None:
        previous = self.theme
        self.theme = theme
        if theme != previous:
            self._learn_hint("theme")
        save_warning = self._save_theme(theme)
        if save_warning:
            await self._show_note(f"Theme '{theme}' applied for this session. {save_warning}")
        else:
            await self._show_note(f"Theme set to '{theme}' and saved.")

    def _save_theme(self, theme: str) -> str | None:
        if self._config_path is None:
            return "No config file was supplied; the theme was not saved."
        try:
            set_config_value("tui_theme", theme, self._config_path)
        except Exception:
            return "Warning: could not save the theme. Check the config path and permissions."
        return None

    # ── Input handling ──────────────────────────────────────────────────────────

    def _submit_draft(self, textarea: Draft) -> str | None:
        """Submit a message or return the validated command for the client to dispatch."""
        text = textarea.text.strip()
        if not text and not self._attachments:
            return None

        if self._model_picker_open:
            self._start_job(self._show_note("Finish choosing a model before sending a message."))
            return None

        typed = text
        features = ["send"]

        if text.startswith("\\!"):
            text = text[1:]
        elif text.startswith("!"):
            self._submit_command(textarea, text)
            return None
        elif text.startswith("//"):
            text = text[1:]
            features.append("literal")
        elif text.startswith("/"):
            if error := self._typed_command_error(text):
                self._start_job(self._show_note(error))
                return None
            text = self._resolve_alias(text)
            custom = self._custom_message(text)
            if custom is None:
                if text.split(maxsplit=1)[0].lower() != "/tips":
                    self._learn_hint("commands")
                textarea.clear()
                return text
            if not custom:
                name = text.split(None, 1)[0]
                self._start_job(
                    self._show_note(f"Nothing to send: the file for {name} is missing or empty.")
                )
                return None
            text = custom
            features.append("commands")

        if self._project_prompt is not None:
            # The first message must carry the answer, so hold it in the composer.
            self.notify("Answer the project instructions question first: y load · n skip.")
            self._focus_default_target()
            return None

        if self._update_prompt is not None:
            self._dismiss_update_prompt()

        if self._attachments and self._known_without_vision(self._model):
            self._start_job(self._show_note(self._vision_block(self._model)))
            return None

        textarea.clear()
        self._record_sent(typed)
        images = self._take_attachments()
        if self.is_generating or self._queue or self._awaiting_command():
            features.append("queue")
            self._enqueue(text, typed, images)
            self._focus_default_target()
        else:
            self._start_turn(text, images)
        self._learn_hint(*features)
        self._tips.advance()
        return None

    # ── Image attachments ──────────────────────────────────────────────────────

    async def _image_command(self, arg: str) -> None:
        if arg.lower() == "clear":
            count = len(self._attachments)
            if count:
                self._learn_hint("remove-image")
            self._attachments.clear()
            self._refresh_attachments()
            await self._show_note(
                f"Removed {count} image{'s' if count != 1 else ''}." if count else "No images."
            )
            return
        if not arg:
            names = ", ".join(image.name for _, image in self._attachments)
            await self._show_note(
                (f"Attached: {names}\n" if names else "")
                + "Use /image PATH to attach a PNG, JPEG, GIF or WebP image (up to 10 MB), "
                "or paste/drop the file. /image clear removes attachments."
            )
            return
        # An unquoted path with spaces is one file when it exists; otherwise split shell-style.
        try:
            whole = resolve_path(arg, self._cwd)
            tokens = [arg] if whole.exists() else split_paths(arg)
            if not tokens:
                await self._show_note("Could not read the path. Quote paths that contain spaces.")
                return
            paths = [resolve_path(token, self._cwd) for token in tokens]
        except (ImageError, OSError) as error:
            await self._show_note(f"Image not attached: {error}")
            return
        await self._attach_paths(paths)

    async def _attach_paths(self, paths: list[Path]) -> None:
        if await self._load_attachments(paths) and await self._lacks_vision(self._model):
            await self._show_note(self._vision_block(self._model))

    async def _load_attachments(self, paths: list[Path]) -> int:
        """Load the local files separately from the remote capability check."""
        added = 0
        for path in paths:
            try:
                image = await asyncio.to_thread(load_image, path)
            except ImageError as error:
                await self._show_note(f"Image not attached: {error}")
                continue
            self._next_attachment_id += 1
            self._attachments.append((self._next_attachment_id, image))
            added += 1
        if added:
            self._learn_hint("image")
        self._refresh_attachments()
        return added

    def _reattach(self, images: Sequence[ImageAttachment]) -> None:
        """Put *images* back in the attachment strip (a message taken back to edit)."""
        for image in images:
            self._next_attachment_id += 1
            self._attachments.append((self._next_attachment_id, image))
        if images:
            self._refresh_attachments()

    def _take_attachments(self) -> tuple[ImageAttachment, ...]:
        images = tuple(image for _, image in self._attachments)
        if images:
            self._attachments.clear()
            self._refresh_attachments()
        return images

    async def _remove_attachment(self, chip: int) -> None:
        if any(key == chip for key, _ in self._attachments):
            self._learn_hint("remove-image")
        self._attachments = [entry for entry in self._attachments if entry[0] != chip]
        self._refresh_attachments()
        self._focus_default_target()

    async def _lacks_vision(self, model: str) -> bool:
        """True only when the catalog lists *model* without vision; unknown is not a no."""
        import drove.tui as _tui

        if self._capabilities_model != model:
            try:
                models = await _tui.fetch_models_async(self._base_url, self._api_key)
            except CatalogError:
                capabilities = None
            else:
                capabilities = next(
                    (entry.capabilities for entry in models if entry.id == model), None
                )
            self._capabilities_model, self._capabilities = model, capabilities
        return self._known_without_vision(model)

    def _known_without_vision(self, model: str) -> bool:
        """From the cached catalog lookup only: True when *model* is listed without vision."""
        capabilities = self._capabilities if self._capabilities_model == model else None
        return capabilities is not None and "vision" not in capabilities

    @staticmethod
    def _vision_block(model: str) -> str:
        return (
            f"{model} does not list the vision capability, so images are not sent to it. "
            "Switch to a vision model with /model, or remove the images with /image clear."
        )

    # ── !cmd shell passthrough ─────────────────────────────────────────────────

    def _submit_command(self, textarea: Draft, text: str) -> None:
        """Run ``!cmd`` (shared with the next message) or ``!!cmd`` (not shared)."""
        shared = not text.startswith("!!")
        command = normalize_command(text[1:] if shared else text[2:])
        error = None
        if not command:
            error = "Type a command after ! to run it, or after !! to keep its output private."
        elif self.is_generating:
            error = "Wait for the reply, or stop it with Esc, before running a command."
        elif self._shell_run is not None:
            error = "A command is already running. Esc stops it."
        if error is not None:
            self._start_job(self._show_note(error))
            return
        textarea.clear()
        self._record_sent(text)
        self._learn_hint("run" if shared else "private")
        self._tips.advance()
        run = ShellRun(ShellCommandEntry(command, shared=shared))
        self._cancel_file_count()
        self._shell_run = run
        self._start_job(self._run_command(run), group="shell")

    async def _run_command(self, run: ShellRun) -> None:
        import drove.tui as _tui

        entry = run.entry
        result: UserCommandResult | None = None
        try:
            await self._display_item(entry)
            entry.start()
            self._shell_tail = ""
            self._update_status()
            self._scroll_to_bottom(force=True)
            task = asyncio.ensure_future(
                asyncio.to_thread(
                    _tui.run_user_command,
                    entry.command,
                    self._cwd,
                    on_output=run.tail.append,
                    stop=run.stop,
                )
            )
            try:
                result = await asyncio.shield(task)
            except asyncio.CancelledError:
                run.stop.set()
                raise
        finally:
            run.tail.close()
            if self._shell_run is run:
                self._shell_run = None
            if result is None and entry.state == "running":
                entry.finish_command("stopped", "", "stopped")
        assert result is not None
        if result.status == "stopped":
            # Esc means "never mind": a stopped command's partial output is not shared,
            # and messages queued behind it pause, as they do after a stopped reply.
            # Nothing queues behind an unshared one.
            if self._queue and entry.shared:
                self._queue_paused = True
            entry.shared = False
            state = "stopped"
        else:
            state = "done" if result.ok else "failed"
            if entry.shared:
                self._shell_context.append(result.as_context())
        entry.finish_command(result.outcome(), result.output, state)
        self._update_status()
        self._scroll_to_bottom()
        if self._quit_requested:
            # A reply running beside the command saves first, then exits itself.
            if not self.is_generating:
                self.exit()
            return
        await self._dispatch_queued()

    def _awaiting_command(self) -> bool:
        """Whether messages wait for a running ``!cmd``, whose output goes with the next one.

        ``!!cmd`` output is never sent, so nothing waits for it.
        """
        return self._shell_run is not None and self._shell_run.entry.shared

    def _take_shell_context(self, text: str) -> str:
        """*text* behind the shared ``!`` command output waiting for it, capped together."""
        if not self._shell_context:
            return text
        context = cap_output("\n".join(self._shell_context))
        self._shell_context.clear()
        return f"{context}\n{text}"

    # ── Workspace files & input history ────────────────────────────────────────

    async def _load_files(self) -> None:
        import drove.tui as _tui

        try:
            files = await asyncio.to_thread(_tui.list_files, self._cwd)
        except OSError:
            files = []
        self._files = files

    def _record_sent(self, text: str) -> None:
        """Remember a sent (or queued) message; slash commands never reach here."""
        self._sent = add_entry(self._sent, text)
        if self._history_file is None:
            return
        try:
            append_history(self._history_file, text)
        except OSError:
            if not self._history_save_failed:
                self._history_save_failed = True
                self._warn(f"Could not save input history to {self._history_file}.")

    # ── Generation ──────────────────────────────────────────────────────────────

    async def action_quit(self) -> None:
        # Background commands run in their own process groups and would outlive the chat.
        stop_background_tasks()
        self._settle_background(quitting=True)
        if self._shell_run is not None:
            self._shell_run.stop.set()
        if self.is_generating:
            self._quit_requested = True
            self.action_stop_generation()
        else:
            self.exit()

    def action_stop_generation(self) -> None:
        """Stop what is running now; pressed again at once, stop background commands too.

        One press reaches only the commands the current turn started, so a server left
        running by an earlier turn survives it. So does a command that the model is waiting
        for: Esc is the only way to talk to the model meanwhile, and ends just the wait.
        """
        now, last = time.monotonic(), self._last_stop_at
        self._last_stop_at = now
        repeated = last is not None and now - last <= STOP_ALL_WINDOW_SECONDS
        turn = self._turn
        if repeated:
            if stopped := stop_background_tasks():
                self.notify(f"Stopped {_background_commands(stopped)}")
        else:
            waited = ""
            if turn is not None and not turn.stop_requested:
                awaited = turn.awaited_tasks()
                keep = turn.earlier_tasks | awaited
                stop_background_tasks(keep=keep)
                left = running_background_tasks() & keep
                waited = "Stopped waiting · " if left & awaited else ""
            else:
                left = running_background_tasks()
            if left:
                self.notify(
                    f"{waited}{_background_commands(len(left))} still running · "
                    "press Esc twice quickly to stop"
                )
        task = self._summary_task
        if task is not None and not task.done():
            if not self._quit_requested and not self._summary_stopped:
                self._learn_hint("stop")
            self._summary_stopped = True
            # A cancelled title changes nothing queued messages depend on.
            if repeated or task.get_name() != _TITLING:
                self._queue_paused = True
            task.cancel()
            self._update_status()
            return
        if turn is None or turn.stop_requested:
            if (run := self._shell_run) is not None:
                run.stop.set()
            if self._queue and (run is None or run.entry.shared):
                self._queue_paused = True
            self._update_status()
            return
        self._queue_paused = True
        if turn.finalizing:
            # The reply has ended. Pause follow-up work without cancelling
            # the pending snapshot and save or relabelling the reply as stopped.
            self._update_status()
            return
        turn.stop_requested = True
        if not self._quit_requested:
            self._learn_hint("stop")
        if self._approval_future is not None and not self._approval_future.done():
            self._approval_future.set_result("deny-once")
        if turn.started and self._generation_worker is not None:
            self._generation_worker.cancel()
        self._update_status()

    def _enqueue(
        self, text: str, typed: str | None = None, images: tuple[ImageAttachment, ...] = ()
    ) -> None:
        self._next_queue_id += 1
        shown = content_text(user_content(text, images))
        self._display_queued(self._next_queue_id, shown)
        self._queue.append(QueuedPrompt(self._next_queue_id, text, typed or text, images))
        self._update_status()
        self._scroll_to_bottom()

    def _clear_queue(self) -> None:
        self._queue.clear()
        self._queued_rows.clear()
        self._queue_paused = False

    def _return_queue(self) -> None:
        """Put queued messages back in the composer: their conversation is no longer open."""
        prompts = list(self._queue)
        self._clear_queue()
        if not prompts:
            return
        if len(prompts) == 1:
            text = prompts[0].typed or prompts[0].text
        else:
            text = _escape_draft("\n\n".join(p.text for p in prompts if p.text))
        self._restore_draft(text)
        self._reattach([image for p in prompts for image in p.images])
        self.notify("Your queued messages are back in the composer.")

    async def _dispatch_queued(self) -> bool:
        """Return whether a queued message started a turn."""
        if (
            self.is_generating
            or self._awaiting_command()
            or self._model_picker_open
            or self._queue_paused
            or not self._queue
        ):
            return False
        prompt = self._queue[0]
        if prompt.images and await self._lacks_vision(self._model):
            if self._queue and self._queue[0] is prompt and not self._queue_paused:
                self._queue_paused = True
                await self._show_note(
                    f"Queue paused: {self._model} does not list the vision capability, so the "
                    "queued message with images was not sent. Cancel it, then resume the queue."
                )
            return False
        if (
            self.is_generating
            or self._awaiting_command()
            or self._model_picker_open
            or self._queue_paused
            or not self._queue
            or self._queue[0] is not prompt
        ):
            return False
        self._queue.popleft()
        self._start_turn(prompt.text, prompt.images)
        return True

    def _new_turn_record(self, model: str) -> dict[str, Any]:
        record: dict[str, Any] = {"role": "assistant", "content": ""}
        # Compacted replies count too: a summary may have replaced every labelled one.
        archived = (m for r in self._session.compactions for m in r["messages"])
        if any("model" in msg for msg in [*self._history, *archived]):
            record["model"] = model
        return record

    def _start_turn(self, text: str, images: tuple[ImageAttachment, ...] = ()) -> None:
        if self.is_generating or self._awaiting_command():
            self._enqueue(text, images=images)
            return
        if not self._queue:
            self._queue_paused = False
        turn = ChatTurn(
            self._session,
            self._history,
            text,
            model=self._model,
            images=images,
            record=self._new_turn_record(self._model),
            earlier_tasks=running_background_tasks(),
        )
        # The bubble shows what was typed; the model also gets any shared `!` output.
        turn.session.assets.update((image.asset, image.data) for image in images)
        shared = self._take_shell_context(text)
        turn.user_message = {"role": "user", "content": user_content(shared, images)}
        if shared != text:
            # Kept locally so /undo puts back what was typed, not the shared output.
            turn.user_message["typed"] = text
        turn.history.append(turn.user_message)
        turn.session.messages = turn.history
        self._turn = turn
        self._cancel_file_count()
        self._last_files = None
        self.is_generating = True
        self._update_status()
        self._generation_worker = self._start_job(self._send_message(turn), group="generation")

    def _save_turn(self, turn: ChatTurn, *, include_draft: bool = False) -> None:
        import drove.tui as _tui

        messages = list(turn.history)
        if include_draft and not turn.committed:
            messages.append(dict(turn.record))
        turn.session.messages = messages
        _tui.save_session(self._sessions_dir, turn.session)

    def _commit_draft(self, turn: ChatTurn) -> None:
        if not turn.committed:
            turn.history.append(turn.record)
            turn.committed = True

    def _finish_tool_history(self, turn: ChatTurn) -> None:
        from drove.agent_loop import AgentLoop

        AgentLoop.finish_tool_history(turn)

    def _tool_clock(self, enabled: bool) -> None:
        self._live_tail = ""
        self._ticking = enabled

    def _settle_background(self, *, quitting: bool = False) -> None:
        """Save how background commands ended, in every conversation that launched them.

        When *quitting*, commands still running were just stopped and count as ended now.
        """
        for task_id in list(self._launches):
            run = background_run(task_id)
            if run is not None and run.status == "running":
                if not quitting:
                    continue
                run = BackgroundRun("stopped", run.seconds)
            sessions = self._launches.pop(task_id)
            if run is None:
                continue
            try:
                if settle_background_run(
                    [*self._session._all_messages(), *self._history], task_id, run
                ):
                    self._save_current(touch=False)
                for session in sessions:
                    if session.id != self._session.id:
                        self._settle_saved(session, task_id, run)
            except (OSError, ValueError) as error:
                self._warn(f"Could not save how a background command ended: {error}")
            self._update_status()

    def _settle_saved(self, session: Session, task_id: str, run: BackgroundRun) -> None:
        """Update a conversation that is not open, from its file: it may have moved on."""
        import drove.tui as _tui

        try:
            saved = load_session(session_path(self._sessions_dir, session))
        except FileNotFoundError:
            return  # deleted since
        if settle_background_run(saved._all_messages(), task_id, run):
            _tui.save_session(self._sessions_dir, saved, touch=False)

    async def tick(self) -> None:
        clock: int | None = None
        while not self.closed.is_set():
            await asyncio.sleep(PULSE_INTERVAL_SECONDS)
            run, turn = self._shell_run, self._turn
            # An unshared command can run beside a reply; each keeps its own live output.
            if run is not None and (tail := _take_output(run.entry, run.tail)) is not None:
                self._shell_tail = tail
            if self._ticking and turn is not None and turn.tool_entry and turn.tool_output:
                if (tail := _take_output(turn.tool_entry, turn.tool_output)) is not None:
                    self._live_tail = tail
            # Background commands outlive the reply. Twice a second keeps their clocks from
            # skipping one; the change to None shows how the last command ended.
            self._settle_background()
            if self._tips.deadline and time.monotonic() >= self._tips.deadline:
                self._tips.advance()
                self._update_guidance()
            last = clock
            clock = int(time.monotonic() * 2) if background_tasks_running() else None
            if run is not None or self._ticking or self.is_generating or clock != last:
                self.changed.set()

    async def _show_preparing(
        self,
        turn: ChatTurn,
        entries: dict[int, ToolCallEntry],
        index: int,
        call: dict[str, str],
    ) -> None:
        if (entry := entries.get(index)) is not None:
            entry.tool_name, entry.arguments = call["name"], call["arguments"]
            return
        if not call["name"]:
            return
        assert turn.bubble is not None
        entry = await turn.bubble.append_tool_call(
            call["name"], call["arguments"], preparing=True, expanded=self._tool_output_expanded
        )
        entries[index] = entry
        turn.preparing.append(entry)
        self._tool_clock(True)
        self._update_status()

    def _drop_preparing(self, turn: ChatTurn) -> None:
        for entry in turn.preparing:
            if entry.state in {"preparing", "pending"}:
                entry.finish(None, "stopped")
        turn.preparing.clear()
        self._update_status()

    async def _run_tool_call(
        self,
        turn: ChatTurn,
        call: dict[str, str],
        entry: ToolCallEntry | None = None,
        position: int | None = None,
    ) -> str:
        diff_fn = (
            compute_write_diff
            if call["name"] == "write_file"
            else compute_edit_diff
            if call["name"] == "edit_file"
            else None
        )
        diff = (
            await asyncio.to_thread(diff_fn, call["arguments"], self._cwd)
            if diff_fn is not None
            else None
        )
        assert turn.bubble is not None
        if entry is None:
            entry = await turn.bubble.append_tool_call(
                call["name"], call["arguments"], diff=diff, expanded=self._tool_output_expanded
            )
        elif diff is not None:
            entry.set_diff(diff)
        turn.tool_entries.append(entry)
        output: ToolOutputTail | None = None
        grant: Grant | None = None
        terminal = self.shell.parse(call["arguments"]) if call["name"] == "shell_execute" else None
        self._scroll_to_bottom()
        from drove.agent_loop import AgentLoop

        async def authorize() -> bool:
            nonlocal grant, terminal
            alerted = False
            if isinstance(terminal, TerminalRequest) and self.shell.in_use:
                # The user can change the directory or start a program until they
                # leave. Only then describe the shell in an approval.
                alerted = self._alert_after_long_turn("shell")
                await self.shell.wait_until_free()
                terminal = self.shell.parse(call["arguments"])
            if isinstance(terminal, TerminalRequest):
                # A saved command grant never covers this shell: its directory and
                # credentials can change between calls.
                approved = await self._terminal_allowed(terminal, alert=not alerted)
                allowed = approved is not None
                terminal = approved or terminal
            elif isinstance(terminal, ToolFailure):
                allowed = True  # Return the validation error without prompting or executing.
            else:
                allowed = await self._tool_allowed(call["name"], call["arguments"])
                # Take this call's grant before another parallel call can replace it.
                grant, self._call_grant = self._call_grant, None
            # Verification may inspect the workspace before run(). Let the initial
            # snapshot finish creating its private Git repo before that inspection.
            if allowed and call["name"] == "shell_execute":
                await self._await_snapshot(turn)
            if turn.stop_requested:
                raise asyncio.CancelledError
            return allowed

        async def run() -> str:
            nonlocal output
            await self._await_snapshot(turn)
            if turn.stop_requested:
                raise asyncio.CancelledError
            if entry.batch is None:
                turn.tool_output = output = ToolOutputTail()
            entry.start()
            turn.tool_count += 1
            turn.may_change_files |= call["name"] in {*WRITE_TOOLS, "shell_execute"}
            self._tool_clock(True)
            self._update_status()
            if isinstance(terminal, ToolFailure):
                return terminal
            if terminal is not None:
                return await self.shell.run(terminal, self._cwd)
            return await self._run_tool(
                turn, call["name"], call["arguments"], grant=grant, output=output
            )

        try:
            result, state = await AgentLoop.dispatch(
                call,
                turn.guard,
                self._plan_mode,
                authorize,
                run,
                denied=TOOL_DENIED,
                verification=turn.verification,
                snapshots=self._snapshots,
                cwd=self._cwd,
            )
            if state == "failed" and entry.started is None:
                entry.start()
                turn.tool_count += 1
            entry.finish(result, state)
            return result
        except Exception as error:
            entry.finish(f"Error executing tool: {error}", "failed")
            raise
        finally:
            if entry.state in {"pending", "running"}:
                entry.finish(None, "interrupted" if entry.started is not None else "stopped")
            # Positional, since call IDs can repeat across requests. Skips have no clock.
            # Parallel calls finish in any order, so each fills its own slot.
            runs = turn.record.setdefault("tool_runs", [])
            slot = len(runs) if position is None else position
            runs.extend([None] * (slot + 1 - len(runs)))
            runs[slot] = entry.run_record()
            if (task_id := entry.launched_task()) is not None:
                self._launches[task_id] = [turn.session]
            if output is not None:
                output.close()
                turn.tool_output = None
            turn.tool_entries.remove(entry)
            if not turn.tool_entries:
                self._tool_clock(False)
            self._update_status()

    async def _run_tool(
        self,
        turn: ChatTurn,
        name: str,
        arguments: str,
        *,
        grant: Grant | None = None,
        output: ToolOutputTail | None = None,
    ) -> str:
        import drove.tui as _tui
        from drove.agent_loop import AgentLoop

        active_model = turn.model or self._model
        stop = threading.Event()
        running: asyncio.Task[str] | None = None

        def track(task: asyncio.Task[str] | None) -> None:
            nonlocal running
            if running is not None:
                turn.tool_tasks.discard(running)
            running = task
            if task is not None:
                turn.tool_tasks.add(task)

        def interrupted() -> None:
            turn.stop_requested = True
            self._queue_paused = True
            if self._approval_future is not None and not self._approval_future.done():
                self._approval_future.set_result("deny-once")
            self._update_status()

        return await AgentLoop.execute_local(
            name,
            arguments,
            policy=self._policy_context(),
            grant=grant,
            versions=self._file_versions,
            ruff_check=self._ruff_check,
            approve_origin=self._origin_approver(turn),
            stop=stop,
            base_url=self._base_url,
            model=active_model,
            api_key=self._api_key,
            options=self._reasoning_options(active_model),
            stream=lambda **kw: stream_chat_events(client_factory=_tui.httpx.AsyncClient, **kw),
            execute=_tui.execute_tool,
            interrupted=interrupted,
            owner=turn.session.id,
            track=track,
            on_output=output.append if output is not None else None,
        )

    def _configured_grants(self) -> frozenset[Grant]:
        try:
            cfg = load_config(self._config_path)
            groups = cfg.chat_command_groups.get(str(self._cwd), ())
            return parse_grants(cfg.allowed_tools) | command_grants(
                self._cwd, groups, self._remote_endpoint
            )
        except OSError, ValueError:
            return frozenset()

    def _reset_permissions(self) -> None:
        self._file_versions.clear()
        self._session_allowed_tools.clear()
        self._conversation_rules = None
        self._allow_all = self._default_allow_all
        self._access = self._default_access
        self._call_grant = None

    def _apply_permissions(self, result: Permissions | None) -> None:
        self._permissions_settled.set()
        if result is None:
            return
        self._conversation_rules = result.rules
        self._allow_all, self._access = result.allow_all, result.access
        if result.save:
            self._save_permissions(result)
        self._update_status()

    def _save_permissions(self, chosen: Permissions) -> None:
        self._default_allow_all, self._default_access = chosen.allow_all, chosen.access
        if self._config_path is None:
            return
        try:
            save_chat_permissions(chosen.allow_all, chosen.access, self._config_path)
        except ValueError, OSError:
            self._warn("The defaults could not be saved to config; they last until you quit.")
        else:
            message = "Saved as the default for new conversations"
            if chosen.rules != self._configured_grants():
                message += ". Rule changes stay in this one"
            self.notify(message)

    def _describe_scope(self, grant: Grant) -> str:
        if grant.command is not None and grant.directory is not None:
            return f"this exact command in {self._short_cwd(Path(grant.directory))}"
        label = TOOL_LABELS.get(grant.tool, grant.tool)
        if grant.directory is not None:
            return f"{label} in {self._short_cwd(Path(grant.directory))} and below"
        internal = ", including private addresses" if grant.internal else ""
        return f"{grant.origin}{internal}"

    def _policy_context(self) -> PolicyContext:
        grants = self._conversation_rules
        if grants is None:
            grants = self._configured_grants() | parse_grants(self._session_allowed_tools)
        return PolicyContext(
            self._cwd,
            self._remote_endpoint,
            grants,
            self._allow_all,
            self._conversation_rules is not None,
            skill_roots=self._skill_roots(),
            accept_edits=self._accept_edits,
            # Nothing asks with that flag, so an Ask must not narrow what a call may read.
            # The usual limits stay, for example for links that lead out of the workspace.
            access={
                key: access
                for key, access in self._access.items()
                if not (self._skip_permissions and access == "ask")
            },
        )

    def _edits_accepted(self) -> str:
        """Where file changes run without asking: "everywhere", "workspace" or "". Ignores rules."""
        # _policy_context() reads the config file, which is too slow for the status line.
        policy = PolicyContext(self._cwd, False, allow_all=self._allow_all, access=self._access)
        access = {tool_access(tool, policy) for tool in WRITE_TOOLS}
        if self._skip_permissions or access == {"allow"}:
            return "everywhere"
        if self._accept_edits and not self._remote_endpoint and "default" in access:
            return "workspace"
        return ""

    def _skill_roots(self) -> tuple[Path, ...]:
        """Directories of the skills listed to the model in this run."""
        if self._project is None:
            return ()
        skills = self._project.skills(include_project=self._project_choice is True)
        return tuple(dict.fromkeys(skill.directory for skill in skills))

    async def _tool_allowed(self, name: str, arguments: str) -> bool:
        decision = decide(name, arguments, self._policy_context())
        if decision.prompt and await self._permission_edit_finished():
            decision = decide(name, arguments, self._policy_context())
        allowed = not decision.prompt or await self._confirm(name, arguments, decision)
        unlimited = tool_access(name, self._policy_context()) == "allow"
        self._call_grant = decision.grant if allowed and not unlimited else None
        return allowed

    async def _terminal_allowed(
        self, request: TerminalRequest, *, alert: bool = True
    ) -> TerminalRequest | None:
        """The request to run in the interactive shell, or None if the user denied it."""
        await self._permission_edit_finished(mandatory=True)
        request = replace(request, approved_revision=self.shell.revision)
        access = tool_access(TERMINAL, self._policy_context())
        trusted = self.shell.trusted and access != "ask"
        if self._skip_permissions or access == "allow" or trusted:
            if request.private and alert:
                self._alert_after_long_turn("shell")
            return replace(request, unasked=True)
        choice = await self._ask_approval(
            request.approval(
                remote=self._remote_endpoint,
                existing_directory=self.shell.existing_directory,
                access=access,
            ),
            alert=alert,
        )
        if choice == "allow-all":
            self._allow_all = True
            self._update_status()
        elif choice not in _ALLOW_CHOICES:
            return None
        return replace(request, trust_shell=choice == "allow-session")

    async def _permission_edit_finished(self, *, mandatory: bool = False) -> bool:
        """Wait out an open /permissions editor; True if there was one.

        *mandatory* also waits when nothing asks, for calls that take over the screen.

        Asking over it would discard the user's edits, and applying them afterwards would
        overwrite whatever the approval granted.
        """
        if self._permissions_settled.is_set() or (self._skip_permissions and not mandatory):
            return False
        for pending in self.dialogs:
            if isinstance(pending.dialog.screen, PermissionsModal):
                pending.dialog.hint = "A tool call is waiting for these permissions."
        self._update_status()
        await self._permissions_settled.wait()
        return True

    def _dismiss_approval_sync(self, approval: InlineToolApproval | None = None) -> None:
        self._active_approval = None
        self._approval_future = None
        self._hide_prompt_slot()

    async def _settle_approval_removal(self) -> None:
        self._dismiss_approval_sync()

    def _alert_after_long_turn(self, event: NotifyEvent = "approval") -> bool:
        """Signal that a long turn waits for the user, and tell whether it did."""
        import drove.tui as _tui

        turn = self._turn
        if turn is None or not self._turn_ran_long(turn, float(_tui.time.monotonic())):
            return False
        self._notify(event)
        return True

    async def _ask_approval(
        self, approval: InlineToolApproval, *, alert: bool = True
    ) -> str | None:
        self._active_approval = approval
        self._approval_future = asyncio.get_running_loop().create_future()
        self._update_status()
        if alert:
            self._alert_after_long_turn()
        try:
            result = await self._wait(approval, self._approval_future)
            return result if isinstance(result, str) else None
        finally:
            self._dismiss_approval_sync(approval)
            self._update_status()

    async def _confirm(
        self,
        name: str,
        arguments: str,
        decision: Decision,
    ) -> bool:
        if self._skip_permissions:
            return True
        grant = decision.grant if decision.scoped_choices else None
        # The transcript cuts long diffs. The user must be able to check all of this one.
        diff = None
        if name == "write_file":
            diff = await asyncio.to_thread(compute_write_diff, arguments, self._cwd, None)
        elif name == "edit_file":
            diff = await asyncio.to_thread(compute_edit_diff, arguments, self._cwd, None)
        # A shell command's grant names the directory it runs in, which may not be the chat's.
        runs_in = None
        if name == "shell_execute" and decision.grant and decision.grant.directory:
            runs_in = Path(decision.grant.directory)
        approval = InlineToolApproval(
            name,
            arguments,
            reason=decision.reason,
            destination=(
                f"{'In' if name == 'shell_execute' else 'Working directory'} "
                f"{self._short_cwd(runs_in)} · output to "
                f"{'remote' if self._remote_endpoint else 'local'} model"
            ),
            scope=self._describe_scope(grant) if grant is not None else "",
            per_call=grant is None,
            allow_all=tool_access(name, self._policy_context()) == "default",
            diff=diff,
        )
        choice = await self._ask_approval(approval)
        if choice == "allow-all":
            self._allow_all = True
            self._update_status()
            return True
        if choice not in _ALLOW_CHOICES:
            return False
        if grant is not None and choice in _SCOPED_CHOICES:
            self._session_allowed_tools.add(grant.token())
            if self._conversation_rules is not None:
                self._conversation_rules = self._conversation_rules | {grant}
            if choice == "allow-always" and self._config_path is not None:
                try:
                    from drove.config import add_allowed_tool

                    add_allowed_tool(grant.token(), self._config_path)
                except Exception:
                    self._warn(
                        "The approval could not be saved to config; it applies to this session."
                    )
        return True

    def _origin_approver(self, turn: ChatTurn) -> OriginApproval:
        loop = asyncio.get_running_loop()

        def approve(origin: str, internal: bool) -> bool:
            if turn.stop_requested:
                return False
            future = asyncio.run_coroutine_threadsafe(
                self._approve_origin(turn, origin, internal), loop
            )
            while True:
                try:
                    return future.result(timeout=0.2)
                except TimeoutError:
                    if turn.stop_requested or loop.is_closed():
                        future.cancel()
                        return False
                except Exception:
                    return False

        return approve

    async def _approve_origin(self, turn: ChatTurn, origin: str, internal: bool) -> bool:
        if turn.stop_requested:
            return False
        arguments = json.dumps({"origin": origin})

        def granted() -> bool:
            policy = self._policy_context()
            return tool_access("fetch_url", policy) == "allow" or any(
                g.tool == "fetch_url" and g.origin == origin and (not internal or g.internal)
                for g in policy.grants
            )

        allowed = granted() or (await self._permission_edit_finished() and granted())
        if not allowed:
            allowed = await self._confirm("fetch_url", arguments, origin_decision(origin, internal))
        return allowed and not turn.stop_requested

    async def _send_message(self, turn: ChatTurn) -> None:
        import drove.tui as _tui

        turn.started = True
        if turn.snapshot_task is None and self._snapshot_off_reason() is None:
            assert self._snapshots is not None
            turn.snapshot_task = asyncio.create_task(
                asyncio.to_thread(_take_snapshot, self._snapshots)
            )
        t_start = float(_tui.time.monotonic())
        turn.started_at = t_start
        warm_at = self._model_warm_at.get(turn.model or self._model)
        if warm_at is None or time.monotonic() - warm_at >= COLD_PROBE_AFTER_SECONDS:
            # Ask only after a quiet spell: a model that just answered is still loaded.
            self._start_job(self._probe_cold_start(turn), exit_on_error=False)
        t_first: float | None = None
        had_tool_calls = False
        successful = False
        # A request the endpoint rejects as too long is compacted and resent once.
        try:
            shown = content_text(user_content(turn.text, turn.images))
            await self._display_item(Message("user", shown, timestamp=datetime.now()))
            self._scroll_to_bottom(force=True)
            from drove.agent_loop import AgentLoop

            entries: dict[int, ToolCallEntry] = {}
            positions: dict[int, int] = {}  # a call's place in the saved reply
            stop_reason = "end_turn"

            async def recover() -> bool:
                if not self._auto_compact:
                    return False
                if not await self._compact_in_turn(turn, forced=True):
                    if turn.stop_requested:
                        raise asyncio.CancelledError
                    return False
                assert turn.bubble is not None
                await self._discard(turn.bubble)
                return True

            async def reply() -> dict[int, dict[str, str]]:
                return await AgentLoop.with_overflow_retry(request, recover)

            async def request() -> dict[int, dict[str, str]]:
                nonlocal t_first, had_tool_calls, stop_reason
                turn.bubble = Message(
                    "assistant",
                    model="Drove" if "model" not in turn.record else turn.model,
                    continuation=had_tool_calls,
                    timestamp=datetime.now(),
                    thinking_display=self._thinking_display,
                )
                await self._display_item(turn.bubble)
                if turn.stop_requested:
                    raise asyncio.CancelledError
                entries.clear()
                timings: dict[str, float] = {}
                req_first: float | None = None
                req_chunks = 0

                async def present(
                    event: dict[str, Any], tool_calls: dict[int, dict[str, str]]
                ) -> None:
                    nonlocal req_first, req_chunks, t_first
                    assert turn.bubble is not None
                    if event["kind"] in {"thinking", "content", "tool_call"} and req_first is None:
                        # One clock read marks both first tokens.
                        # a tool call's arguments are generated tokens too.
                        req_first = float(_tui.time.monotonic())
                        if t_first is None:
                            t_first = req_first
                    if event["kind"] == "context_length":
                        self._set_context_length(event["context_length"])
                        self._update_status()
                        return
                    if event["kind"] == "timings":
                        timings.update(event["timings"])
                    elif event["kind"] == "thinking":
                        req_chunks += 1
                        await turn.bubble.append_thinking(event["chunk"])
                        self._mark_event(turn, "thinking")
                    elif event["kind"] == "content":
                        req_chunks += 1
                        turn.bubble.finish_thinking()
                        await turn.bubble.append_text(event["chunk"])
                        self._mark_event(turn, "replying")
                    elif event["kind"] == "tool_call":
                        tc = tool_calls[event["index"]]
                        self._mark_event(turn, "replying")
                        await self._show_preparing(turn, entries, event["index"], tc)
                    self._scroll_to_bottom()

                # Tool follow-ups and overflow retries are separate streams within a turn.
                self._request_number += 1
                self._request_stream = stream = RequestStream(self._request_number)
                try:
                    tool_calls, usage, stop_reason = await AgentLoop.consume_stream(
                        self._stream_chat(turn.history),
                        turn.record,
                        turn.session,
                        present,
                        cost_fn=lambda u: self._usage_cost(u, turn.model or self._model),
                    )
                    req_end = float(_tui.time.monotonic())
                except BaseException:
                    self._drop_preparing(turn)
                    raise
                finally:
                    stream.finished = time.monotonic()
                    await turn.bubble.finish_text()
                    if turn.tool_entry is None:
                        self._tool_clock(False)
                turn.bubble.finish_thinking()
                self._record_usage(usage)
                self._record_request_rate(
                    timings, req_chunks, req_first, req_end, after_tools=had_tool_calls
                )
                self._last_ttft = t_first - t_start if t_first is not None else None
                self._last_reply_at = datetime.now()
                self._last_reply_outcome = (
                    "Max tokens"
                    if stop_reason == "max_tokens"
                    else "Refused"
                    if stop_reason == "refusal"
                    else "Tool calls"
                    if tool_calls
                    else "Ended"
                )
                self._update_status()
                if tool_calls and stop_reason == "end_turn":
                    if not turn.record.get("content") and not turn.record.get("thinking"):
                        turn.bubble.tool_only = True
                    had_tool_calls = True
                    positions.clear()
                    for position, index in enumerate(sorted(tool_calls)):
                        positions[index] = position
                        if (entry := entries.get(index)) is not None:
                            self._order_tool(turn.bubble, entry)
                            # Show the form that is saved, so a resumed chat looks the same.
                            entry.arguments = normalize_cd_workdir(
                                entry.tool_name, tool_calls[index]["arguments"]
                            )
                            entry.ready()
                    self._update_status()
                return tool_calls

            def can_parallelize(call: dict[str, str]) -> bool:
                # Approval prompts open one at a time, so a call that asks runs alone.
                return (
                    self._skip_permissions
                    or not decide(call["name"], call["arguments"], self._policy_context()).prompt
                )

            def batched(number: int, indexes: list[int]) -> None:
                for index in indexes:
                    if (entry := entries.get(index)) is not None:
                        entry.batch = number

            async def execute(index: int, call: dict[str, str]) -> tuple[str, str]:
                entry = entries.get(index)
                result = await self._run_tool_call(turn, call, entry, positions[index])
                self._scroll_to_bottom()
                return result, entry.state if entry else "done"

            async def advance() -> None:
                self._drop_preparing(turn)
                if not turn.committed and turn.bubble is not None:
                    await self._discard(turn.bubble)
                turn.phase = "waiting_after_tool"
                turn.last_event_at = time.monotonic()
                self._update_status()
                turn.record = self._new_turn_record(turn.model or self._model)
                turn.committed = False
                if not turn.auto_compact_failed and self._should_auto_compact(
                    pending=pending_tokens(turn.history), mask=True
                ):
                    await self._compact_in_turn(turn)
                    if turn.stop_requested:
                        raise asyncio.CancelledError

            async def paused(text: str) -> None:
                self._queue_paused = True
                self._last_reply_outcome = "Paused"
                await self._show_note(text)

            try:
                await AgentLoop.drive_turn(
                    turn,
                    reply=reply,
                    commit=lambda: self._commit_draft(turn),
                    execute=execute,
                    advance=advance,
                    stopped=lambda: turn.stop_requested,
                    finished=lambda: stop_reason != "end_turn",
                    paused=paused,
                    can_parallelize=can_parallelize,
                    batched=batched,
                )
                successful = True
            finally:
                self._drop_preparing(turn)
        except asyncio.CancelledError:
            turn.stop_requested = True
        except Exception as error:
            self._queue_paused = True
            await self._display_item(Message("error", _chat_error(error, self._endpoint)))
        finally:
            turn.finalizing = True
            if not successful:
                self._record_usage({})
            try:
                if turn.stop_requested:
                    turn.record["stopped"] = True
                    self._commit_draft(turn)
                    self._finish_tool_history(turn)
                    self._queue_paused = True
                elif not successful:
                    if turn.record.get("content") or turn.record.get("thinking"):
                        self._commit_draft(turn)
                    self._finish_tool_history(turn)
                if turn.stop_requested and (
                    turn.bubble is None or not self._displayed(turn.bubble)
                ):
                    turn.bubble = Message(
                        "assistant",
                        turn.record.get("content") or "",
                        stopped=True,
                        model=turn.model or self._model,
                        thinking_display=self._thinking_display,
                    )
                    await self._display_item(turn.bubble)
                    if turn.record.get("thinking"):
                        await turn.bubble.append_thinking(turn.record["thinking"])
                if turn.bubble is not None and self._displayed(turn.bubble):
                    turn.bubble.finish_thinking()
                    if turn.stop_requested:
                        turn.bubble.mark_stopped()
                if turn.snapshot_task is not None and not turn.snapshot_task.done():
                    self._update_status()
                await self._await_snapshot(turn)
                self._save_turn(turn)
            except Exception as error:
                successful = False
                self._queue_paused = True
                await self._display_item(Message("error", f"Could not save the session: {error}"))
            finally:
                await self._settle_approval_removal()
                t_end = float(_tui.time.monotonic())
                if t_first is not None:
                    self._model_warm_at[turn.model or self._model] = time.monotonic()
                if not successful or turn.stop_requested:
                    self._clear_request_rate()
                    self._last_ttft = t_first - t_start if t_first is not None else None
                    self._last_reply_at = datetime.now()
                    self._last_reply_outcome = "Stopped" if turn.stop_requested else "Failed"
                self._show_turn_summary(turn, t_end - t_start)
                if self._turn is turn:
                    self._turn = None
                    self._generation_worker = None
                    self.is_generating = False
                    if not turn.stop_requested and self._turn_ran_long(turn, t_end):
                        if self._last_reply_outcome == "Paused":
                            self._notify("paused")
                        else:
                            self._notify("done" if successful else "failed")
                    self._update_status()
                    self._focus_default_target()
                if self._quit_requested:
                    self.exit()
            if (
                successful
                and not turn.stop_requested
                and not self._quit_requested
                and not self._queue_paused
            ):
                if self._should_auto_compact(mask=True) and not turn.auto_compact_failed:
                    if not await self._try_mask() and self._should_auto_compact():
                        await self._compact("summary", auto=True)
                if not self._quit_requested:
                    await self._dispatch_queued()

    def _show_turn_summary(self, turn: ChatTurn, duration: float) -> None:
        if turn.bubble is None or not self._displayed(turn.bubble) or not self.is_running:
            return
        outcome = {
            "Ended": "✓ Finished",
            "Failed": "✗ Failed",
            "Stopped": "⊘ Stopped",
            "Max tokens": "⊘ Max tokens",
            "Refused": "✗ Refused",
        }.get(self._last_reply_outcome, self._last_reply_outcome)
        parts = [f"{datetime.now():%H:%M:%S}", format_duration(duration)]
        if turn.tool_count:
            parts.append(f"{turn.tool_count} tool{'s' if turn.tool_count != 1 else ''}")
        text = f"{outcome}  {' · '.join(parts)}"
        summary = self._add_summary(turn.bubble, text)
        self._scroll_to_bottom()
        # A queued turn would immediately supersede this comparison.
        base = (turn.user_message or {}).get("snapshot")
        if (
            turn.may_change_files
            and not self._quit_requested
            and (not self._queue or self._queue_paused)
            and isinstance(base, str)
            and is_snapshot_id(base)
        ):
            self._start_job(
                self._update_file_count(base, summary, text),
                group="file-count",
                exit_on_error=False,
            )

    def _add_summary(self, bubble: Message, text: str) -> TurnSummary:
        bubble.summary = TurnSummary(text)
        return bubble.summary

    def _summary_active(self, summary: TurnSummary) -> bool:
        return any(isinstance(m, Message) and m.summary is summary for m in self.items)

    async def _update_file_count(self, base: str, summary: TurnSummary, text: str) -> None:
        """Fill in the optional count without delaying turn completion or queue dispatch."""
        if self._snapshots is None:
            return
        try:
            count = await asyncio.to_thread(self._snapshots.changed_count, base)
        except SnapshotError, OSError:
            return  # /diff explains missing snapshots.
        if not self.is_running or not self._summary_active(summary):
            return
        self._last_files = count
        summary.text = f"{text} · {count} file{'s' if count != 1 else ''} changed"
        self._update_pane()
        self._scroll_to_bottom(output=False)

    # ── Attention signals ───────────────────────────────────────────────────────

    def _turn_ran_long(self, turn: ChatTurn, now: float) -> bool:
        if self._notify_mode == "off" or turn.started_at is None:
            return False
        return now - turn.started_at >= self._notify_after_seconds

    def _notify(self, event: NotifyEvent) -> None:
        """Signal *event* without blocking or raising: bell, or a desktop notification."""
        if self._notify_mode == "off":
            return
        if self._notify_mode == "system":
            argv = system_notify_argv(NOTIFY_MESSAGES[event])
            if argv is not None:
                self._start_job(self._system_notify(argv), exit_on_error=False)
                return
        self.bell()

    async def _system_notify(self, argv: list[str]) -> None:
        if not await run_system_notify(argv):
            self.bell()

    async def _stream_chat(
        self,
        messages: list[dict[str, Any]],
    ) -> AsyncGenerator[dict[str, Any]]:
        import drove.tui as _tui

        active_model = (
            self._turn.model if self._turn is not None and self._turn.model else self._model
        )
        from drove.agent_loop import AgentLoop
        from drove.progress import adaptive_options

        messages = await AgentLoop.prepare_messages(
            messages,
            self._plan_mode,
            self._turn.session if self._turn else self._session,
            self._sessions_dir,
        )
        async for event in stream_chat_events(
            base_url=self._base_url,
            model=active_model,
            messages=messages,
            api_key=self._api_key,
            client_factory=_tui.httpx.AsyncClient,
            request_options=adaptive_options(
                active_model, messages, self._chat_request_options(active_model)
            ),
        ):
            yield event

    async def _stream_summary(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
    ) -> AsyncGenerator[dict[str, Any]]:
        """Stream a summary or title without tool definitions.

        *model* is the running turn's model inside a turn (asking another model could
        evict the loaded one); the active model otherwise.
        """
        import drove.tui as _tui

        async for event in stream_chat_events(
            base_url=self._base_url,
            model=model or self._model,
            messages=messages,
            api_key=self._api_key,
            client_factory=_tui.httpx.AsyncClient,
            tools=False,
            request_options=self._reasoning_options(model or self._model),
            report_completion=True,
        ):
            yield event

    # ── Compaction ──────────────────────────────────────────────────────────────

    def _should_auto_compact(self, pending: int = 0, *, mask: bool = False) -> bool:
        """Whether the last reported context use, plus *pending* tokens, passes the threshold.

        *pending* estimates tool results appended since that report, which the next
        request will carry too.
        """
        return self._auto_compact and past_threshold(
            _context_used(self._last_usage),
            pending,
            self._context_length,
            masking_threshold(self._auto_compact_threshold)
            if mask
            else self._auto_compact_threshold,
        )

    async def _collect_summary(
        self, request: list[dict[str, Any]], model: str | None, *, title: bool
    ) -> str:
        from drove.agent_loop import AgentLoop

        async with aclosing(self._stream_summary(request, model)) as stream:
            if title:
                return await collect_title(stream)
            return await AgentLoop.collect_summary(stream, self._set_context_length)

    async def _run_summary(
        self, request: list[dict[str, Any]], model: str | None, *, title: bool = False
    ) -> str | None:
        """Run a tool-free request that Esc can stop without cancelling the chat worker."""
        self._summary_stopped = False
        task = asyncio.create_task(
            self._collect_summary(request, model, title=title),
            name=_TITLING if title else COMPACTING,
        )
        self._summary_task = task
        self._update_status()
        try:
            return await task
        except asyncio.CancelledError:
            if not self._summary_stopped:
                raise
            return None
        finally:
            self._summary_task = None

    async def _request_summary(
        self,
        history: list[dict[str, Any]],
        span: slice,
        model: str | None = None,
        *,
        in_turn: bool = False,
    ) -> str | None:
        """The model's summary of ``history[span]``, or None when it failed or was stopped.

        Esc cancels the request (``_summary_stopped`` then tells why). A failure
        between turns pauses queued messages; inside a turn the reply carries on.
        """
        try:
            summary = await self._run_summary(summary_request(history, span), model)
        except Exception as error:
            reason = f"Could not compact: {_chat_error(error, self._endpoint)}"
            if in_turn:
                await self._show_note(f"{reason}\n{_IN_TURN_COMPACT_OFF}")
            else:
                self._queue_paused = True
                await self._display_item(Message("error", reason))
            return None
        if summary is None:
            await self._show_note("Compaction stopped; the conversation is unchanged.")
            return None
        if not summary:
            empty = "The model returned an empty summary; nothing was compacted."
            if in_turn:
                empty += f"\n{_IN_TURN_COMPACT_OFF}"
            else:
                self._queue_paused = True
            await self._show_note(empty)
            return None
        return summary

    async def _compact(self, kind: CompactionKind, *, auto: bool = False) -> bool:
        """Compact the live history between replies; return True when it changed.

        A summary asks the active model for a summary of the whole conversation;
        ``tools`` stubs older tool results without a request. The replaced messages
        are archived in the session, so the saved file keeps them.
        """
        if self.is_generating:
            await self._show_note("Stop the reply before compacting the conversation.")
            return False
        if kind == "tools":
            compaction = drop_tool_outputs(self._history)
            if not compaction.archived:
                await self._show_note("No older tool output to drop.")
                return False
            count = len(compaction.archived)
            await self._commit_compaction(
                kind,
                compaction.history,
                compaction.archived,
                None,
                f"Dropped {count} older tool output{'s' * (count != 1)} from context",
                "the saved session keeps them",
            )
            return True

        span = summary_span(self._history)
        if span is None:
            if not auto:
                await self._show_note("Nothing to compact yet.")
            return False
        # Claim the busy state before the first await, so no turn, session change or
        # second compaction can start while the summary is requested.
        self.is_generating = True
        try:
            summary = await self._request_summary(self._history, span)
        finally:
            self.is_generating = False
            self._update_status()
            if self._quit_requested:
                self.exit()
        if summary is None:
            return False
        compaction = apply_summary(self._history, span, summary)
        count = len(compaction.archived)
        await self._commit_compaction(
            kind,
            compaction.history,
            compaction.archived,
            summary,
            f"{'Auto-compacted' if auto else 'Compacted'} {count} messages into a summary",
            "the saved session keeps the originals",
        )
        return True

    async def _try_mask(self) -> bool:
        masked = automatic_mask(
            self._history,
            _context_used(self._last_usage),
            self._context_length,
            self._auto_compact_threshold,
        )
        if masked is None:
            return False
        count = len(masked.archived)
        await self._commit_compaction(
            "tools",
            masked.history,
            masked.archived,
            None,
            f"Auto-masked {count} older tool output{'s' * (count != 1)}",
            "the saved session keeps them",
        )
        return True

    async def _compact_in_turn(self, turn: ChatTurn, *, forced: bool = False) -> bool:
        """Compact a running turn's history before its next request; True if it did.

        Tier-1 observation masking replaces bulky tool outputs older than recent steps
        when that brings estimated context below the threshold without an extra LLM call.
        Otherwise everything but the latest tool call and its results is summarised, and
        the turn's user message is carried after the summary. *forced* summarises the
        latest call too. A stop during the summary stops the turn.
        """
        from drove.agent_loop import AgentLoop

        async def mask() -> bool:
            if not await self._try_mask():
                return False
            turn.history = self._history
            return True

        async def summarise(span: slice, carried: int | None) -> bool:
            # The snapshot id must be on the user message before it is archived and copied:
            # /undo restores files from the original once the compaction is undone.
            await self._await_snapshot(turn)
            summary = await self._request_summary(
                turn.history, span, turn.model or self._model, in_turn=True
            )
            self._update_status()
            if summary is None:
                if self._summary_stopped:
                    turn.stop_requested = True
                else:
                    turn.auto_compact_failed = True
                return False
            compaction = apply_summary(turn.history, span, summary, carried)
            # The carried copy now stands for the turn's message (its snapshot id included).
            turn.user_message = compaction.history[1]
            count = len(compaction.archived)
            await self._commit_compaction(
                "summary",
                compaction.history,
                compaction.archived,
                summary,
                f"Auto-compacted {count} messages into a summary mid-reply",
                "the saved session keeps the originals",
            )
            return True

        return await AgentLoop.compact_turn(
            turn.history,
            forced=forced,
            try_mask=mask,
            above_threshold=lambda: self._should_auto_compact(pending=pending_tokens(turn.history)),
            summarise=summarise,
        )

    def _estimate_compaction(self, new_history: list[dict[str, Any]]) -> tuple[int, int] | None:
        """Tokens in context now and after switching to *new_history*, or None if unknown.

        The last reported context use is scaled by the share of request characters
        *new_history* keeps; real token counts arrive with the next reply. Without a
        report since an earlier compaction or a resume, that estimate is the base.
        """
        before = _request_chars(self._history)
        used = _context_used(self._last_usage)
        if used is not None:
            # Tool results appended since that report are in the history too.
            used += pending_tokens(self._history)
        elif self._context_estimate is not None:
            # Whatever the history gained since that estimate, tool output included.
            grown = max(0, before - self._context_estimate_chars)
            used = self._context_estimate + grown // CHARS_PER_TOKEN
        if used is None:
            return None
        after = round(used * _request_chars(new_history) / before) if before else used
        return used, min(used, after)

    def _usage_cost(self, usage: dict[str, Any], model: str | None = None) -> float | None:
        return compute_usage_cost(usage, self._model_costs.get(model or self._model))

    def _record_usage(self, usage: dict[str, Any]) -> None:
        """Take a reply's reported usage: it replaces any estimate and is saved for resumes."""
        self._last_request_usage = self._last_usage = usage
        model = self._turn.model if self._turn is not None and self._turn.model else self._model
        self._last_request_cost = self._usage_cost(usage, model)
        self._resumed_estimate = False
        self._context_estimate = None
        session = self._turn.session if self._turn is not None else self._session
        session.context_tokens = _context_used(usage)

    def _set_context_estimate(self, tokens: int | None) -> None:
        self._resumed_estimate = False
        self._context_estimate = tokens
        self._context_estimate_chars = _request_chars(self._history) if tokens is not None else 0

    def _restore_context_estimate(self) -> None:
        """Show a resumed session's saved context use, plus tool output it ends with."""
        saved = self._session.context_tokens
        if saved is not None:
            self._set_context_estimate(saved + pending_tokens(self._history))
            self._resumed_estimate = True

    def _context_shown(self) -> int | None:
        """Tokens in context for the meters: the last report, else a post-compaction estimate."""
        used = _context_used(self._last_usage)
        return used if used is not None else self._context_estimate

    def _context_is_estimate(self) -> bool:
        return _context_used(self._last_usage) is None and self._context_estimate is not None

    async def _commit_compaction(
        self,
        kind: CompactionKind,
        history: list[dict[str, Any]],
        archived: list[dict[str, Any]],
        summary: str | None,
        note: str,
        detail: str,
    ) -> None:
        import drove.tui as _tui

        estimate = self._estimate_compaction(history)
        saved = estimate[0] - estimate[1] if estimate is not None else None
        if saved is not None and saved > 0:
            note += f" · ~{_compact_tokens(saved)} tokens saved"
        note += f"; {detail}."

        # In place: a running turn appends to this same list.
        self._history[:] = history
        self._session.messages = self._history
        self._session.record_compaction(kind, archived, summary)
        # Usage described the old history: the meters show an estimate until the next reply.
        self._last_usage = {}
        self._set_context_estimate(estimate[1] if estimate is not None else None)
        self._session.context_tokens = self._context_estimate
        self._update_status()
        await self._show_note(note)
        try:
            _tui.save_session(self._sessions_dir, self._session)
        except Exception as error:
            await self._show_note(f"Could not save the session: {error}")

    # ── Helpers ─────────────────────────────────────────────────────────────────

    def _next_hint(self, now: float, *, skip: bool = False) -> str | None:
        # The open question owns Enter and Esc. Its own controls take precedence.
        if self.dialogs or self._active_approval or self._project_prompt or self._update_prompt:
            return None
        hint = self._tips.choose(
            now,
            snapshots=self._snapshot_off_reason() is None,
            shell=self.shell.supported,
            client_tips=self.client_tips,
            skip=skip,
            progress=None if self._hint_save_failed else self._tips_path,
        )
        if hint and not self.client_tips:
            # Older clients have no display acknowledgement.
            self._hint_shown(self._tips.offer_id, now)
        return hint

    def _hint_shown(self, offer_id: str, now: float) -> None:
        if shown := self._tips.shown(offer_id, now):
            self._save_hint_progress(shown=shown)
            if self._tips.current is None:
                # Another chat retired the feature or turned tips off.
                self._update_guidance()

    def _learn_hint(self, *features: str) -> None:
        if self._tips.record(*features):
            self._save_hint_progress(used=features)
            self._update_guidance()

    def _warn(self, text: str) -> None:
        """Toast a warning and keep it for Info, so it outlives the toast."""
        self._warnings.append(f"{datetime.now():%H:%M} {text}")
        self.notify(text, severity="warning")
        self._update_pane()

    def _save_hint_progress(self, *, used: tuple[str, ...] = (), shown: str | None = None) -> None:
        if self._tips_path is None or self._hint_save_failed:
            return
        try:
            self._tips.save(self._tips_path, used=used, shown=shown)
        except OSError, ValueError:
            self._warn("Tip progress could not be saved. Remembered for this run only.")
            self._hint_save_failed = True

    def _reset_last_reply_metrics(self) -> None:
        self._clear_request_rate()
        self._request_stream = None
        self._last_ttft = self._last_reply_at = None
        self._cancel_file_count()
        self._last_files = None
        self._last_request_usage = self._last_usage = {}
        self._last_request_cost = None
        self._set_context_estimate(None)

    def _clear_request_rate(self) -> None:
        self._last_speed = self._last_prompt_tps = self._last_gen_tps = None
        self._last_rate_note = ""

    def _record_request_rate(
        self,
        timings: dict[str, float],
        chunks: int,
        first: float | None,
        end: float,
        *,
        after_tools: bool,
    ) -> None:
        """Measure just this stream. Tool waits and rendering the final text are excluded."""
        self._clear_request_rate()
        # A follow-up prompt is mostly cached. Its speed covers very few new tokens.
        if not after_tools:
            self._last_prompt_tps = timings.get("prompt_per_second")
        elapsed = end - first if first is not None else 0
        tokens = self._last_request_usage.get("completion_tokens")
        if (rate := timings.get("predicted_per_second")) is not None:
            self._last_gen_tps = rate
            self._last_rate_note = "Generation speed reported by the endpoint"
        elif tokens and elapsed >= MIN_GENERATION_SPAN_SECONDS:
            self._last_gen_tps = tokens / elapsed
            self._last_rate_note = f"Measured over {elapsed:.2f}s from the first streamed token"
        elif chunks and elapsed > 0:
            self._last_speed = chunks / elapsed
            self._last_rate_note = (
                f"Received {chunks:,} text and reasoning chunks in {elapsed:.2f}s"
            )

    def _format_speed(self, *, for_details: bool = False) -> str | None:
        prompt_tps, gen_tps = self._last_prompt_tps, self._last_gen_tps
        if for_details and prompt_tps is not None and gen_tps is not None:
            return f"{prompt_tps:,.1f} in · {gen_tps:,.1f} out tok/s"
        if gen_tps is not None:
            return f"{gen_tps:,.1f} tok/s"
        if for_details and prompt_tps is not None:
            return f"{prompt_tps:,.1f} in tok/s"
        if self._last_speed is not None:
            suffix = "chunks/s (received)" if for_details else "chunks/s received"
            return f"{self._last_speed:.1f} {suffix}"
        return None

    def _stats_text(self) -> DetailsBody:
        state = self._pane_state()
        bar = state.bar()
        before_bar: list[str] = [
            state.title or "New conversation",
            state.location,
            "\n" + state.metrics(),
            state.token_cost(),
            "\n" + heading("Context"),
            state.usage(),
        ]
        after_bar: list[str] = [
            state.setting(),
            state.distance,
            "\n" + heading("Last request"),
            state.reply(),
        ]
        if state.plan:
            after_bar.extend(["\n" + state.plan_heading(), state.plan_items()])
        if state.tool_stats.calls:
            after_bar.extend(["\n" + state.tools_heading(), state.tools()])
        after_bar.extend(
            [
                "\n" + state.session_heading(),
                state.counts(),
                self._generation_coverage(),
                "\n" + heading("Workspace"),
                state.model,
                state.reasoning,
                state.workspace(),
                "/context for summary details",
            ]
        )
        head = [line for line in before_bar if line]
        tail = [line for line in after_bar if line]
        bar_row: int | None = None
        if bar:
            prefix = "\n".join(head)
            bar_row = prefix.count("\n") + 1 if prefix else 0
            text = "\n".join([*head, bar, *tail])
        else:
            text = "\n".join([*head, *tail])
        return DetailsBody(text, context_bar_row=bar_row, context_bar_percent=False)

    def _open_plan_dialog(self) -> None:
        self._open_dialog(
            ChatDetails(
                self._plan_details,
                title="Plan",
                plan_view=True,
                plan_mode=lambda: self._plan_mode,
            ),
            lambda _: self._focus_default_target(),
        )

    def _plan_details(self) -> str:
        plan = session_plan(self._session)
        mode_line = (
            "Plan mode: on (read-only)  ·  /plan off to allow edits"
            if self._plan_mode
            else "Plan mode: off  ·  /plan on for read-only planning"
        )
        if not plan:
            return "\n".join(
                [
                    "No active plan yet.",
                    "The model creates and updates a plan with todo_write during a conversation.",
                    "",
                    mode_line,
                ]
            )
        done = sum(1 for item in plan if item.status == "completed")
        active = sum(1 for item in plan if item.status == "in_progress")
        pending = len(plan) - done - active
        fraction = done / len(plan)
        bar = f"{gauge_bar(fraction, 20)}  {fraction:.0%}"
        parts = [f"{done}/{len(plan)} completed"]
        if active:
            parts.append(f"{active} in progress")
        if pending:
            parts.append(f"{pending} pending")
        summary = "  ·  ".join(parts)
        glyphs = {"completed": "✓", "in_progress": "▸", "pending": "○"}
        num_width = len(str(len(plan)))
        indent = " " * (num_width + 4)
        rows: list[str] = [bar, summary, mode_line, ""]
        for index, item in enumerate(plan, start=1):
            glyph = glyphs.get(item.status, "○")
            num = f"{index:>{num_width}}. "
            item_lines = item.content.splitlines() or [""]
            rendered = f"{glyph} {num}{item_lines[0]}"
            for extra in item_lines[1:]:
                rendered += f"\n{indent}{extra}"
            rows.append(rendered)
            if index < len(plan):
                rows.append("")
        return "\n".join(rows)

    def _context_details(self) -> DetailsBody:
        state = self._pane_state()
        gauge = state.gauge()
        lines: list[str] = [gauge, state.context_lines(), state.distance]
        if state.context_total and state.threshold is not None:
            lines.append(
                f"Threshold at {threshold_tokens(state.context_total, state.threshold):,} tokens"
            )
            if state.context_used is not None:
                free = max(0, state.context_total - state.context_used)
                approx = "~" if state.context_estimated else ""
                lines.append(f"{approx}{free:,} tokens free in window")
            lines.append(
                "Checked after replies and tool batches. "
                "Pending tool output can trigger an earlier check."
            )
        lines.append(
            f"\n{state.messages} chat messages in context · {state.compactions} compactions"
        )
        lines.append(
            "/autocompact sets the threshold. /compact tools trims old results. "
            "/compact summarizes older messages."
        )
        if self._session.compactions:
            last = self._session.compactions[-1]
            lines.append(
                f"Latest {last['kind']} compaction archived {len(last['messages'])} messages."
            )
        if self._history and isinstance(summary := self._history[0].get("summary"), str):
            lines.extend(["\n── Active summary ──", summary])
        non_empty = [line for line in lines if line]
        return DetailsBody(
            "\n".join(non_empty),
            context_bar_row=0 if gauge else None,
            context_bar_percent=True,
        )

    def _generation_coverage(self) -> str:
        stats = self._session.generation
        legacy = " · earlier usage unknown" if stats.legacy else ""
        return f"{stats.reported}/{stats.requests} chat requests reported{legacy}"

    def _generation_text(self) -> str:
        stats = self._session.generation
        scope = " since fork" if stats.since_fork else ""
        return f"Generated{scope}: {stats.display} ({self._generation_coverage()})"

    def _details_text(self) -> str:
        speed = self._format_speed(for_details=True) or "Not available"
        ttft = f"{self._last_ttft:.2f}s" if self._last_ttft is not None else "Not available"
        prompt = self._last_request_usage.get("prompt_tokens")
        completion = self._last_request_usage.get("completion_tokens")
        used = self._context_shown()
        total = self._context_length
        approx = "~" if self._context_is_estimate() else ""
        if used is None:
            context = "Not reported"
        elif total is None:
            context = f"{approx}{used:,} tokens (context size unknown)"
        else:
            context = f"{approx}{used:,} / {total:,} tokens ({used / total:.0%})"
        if approx:
            context += (
                ", estimated on resume"
                if self._resumed_estimate
                else ", estimated after compaction"
            )
        effort, thinking = self._reasoning_prefs(self._model)
        thinking_state = "on (model default)" if thinking else "off (enable_thinking=false)"
        auto_compact = (
            f"on at {_format_threshold(self._auto_compact_threshold)} (/autocompact)"
            if self._auto_compact
            else "off (/autocompact)"
        )
        model = [
            f"Model: {self._model}",
            f"Endpoint: {httpx.URL(self._base_url).copy_with(username=None, password=None)}",
            f"Reasoning effort: {effort or 'Not set'}"
            + (" (not sent while thinking is off)" if effort and not thinking else ""),
            f"Thinking: {thinking_state} · display {self._thinking_display}",
        ]
        gen = self._session.generation
        scope = " since fork" if gen.since_fork else ""
        token_lines = [self._generation_text()]
        if gen.prompt_reported or gen.cost_reported:
            cost_part = f"{gen.cost_display} · " if gen.cost_display is not None else ""
            token_lines.append(
                f"Token cost{scope}: {cost_part}{gen.total_display}"
                f" (input: {gen.prompt_display}, output: {gen.display})"
            )
        tool_stats = session_tool_stats(self._session)
        tool_lines: list[str] = []
        if tool_stats.calls:
            summary = f"{tool_stats.calls} call{'s' if tool_stats.calls != 1 else ''}"
            if tool_stats.failed:
                summary += f" ({tool_stats.failed} failed)"
            if tool_stats.timed:
                summary += (
                    f" · {format_duration(tool_stats.total_ms / 1000)} total"
                    f" · {format_duration((tool_stats.avg_ms or 0.0) / 1000)} avg"
                )
            tool_lines.append(f"Tools: {summary}")
        conversation = [
            f"Conversation: {self._session.title}",
            *token_lines,
            *tool_lines,
            f"Turns: {self._session.message_count} · Compactions: {len(self._session.compactions)}",
            f"Session: {self._session.id}",
            f"Context messages: {len(self._history)}",
            self._project_details(),
            f"Plan mode: {'on (read-only)' if self._plan_mode else 'off'}",
            f"Accept edits: {f'on ({edits})' if (edits := self._edits_accepted()) else 'off'}",
            f"File snapshots: {self._snapshot_off_reason() or 'on (/undo, /diff)'}",
        ]
        context_lines = [f"Context: {context}", f"Auto-compaction: {auto_compact}"]
        last_reply = [
            f"Last prompt tokens: {prompt if prompt is not None else 'Not reported'}",
            f"Last completion tokens: {completion if completion is not None else 'Not reported'}",
            *(
                [f"Last request cost: {format_cost(self._last_request_cost)}"]
                if self._last_request_cost is not None
                else []
            ),
            f"Last reply speed: {speed}",
            f"Time to first token: {ttft}",
        ]
        if self._last_rate_note:
            last_reply.append(self._last_rate_note)
        sections = [
            ("Model", model),
            ("Conversation", conversation),
            ("Context", context_lines),
            ("Last reply", last_reply),
        ]
        plan = session_plan(self._session)
        if plan:
            glyphs = {"completed": "[x]", "in_progress": "[~]", "pending": "[ ]"}
            done = sum(1 for item in plan if item.status == "completed")
            plan_lines = [f"{done}/{len(plan)} completed"] + [
                f"{glyphs.get(item.status, '[ ]')} {i}. {item.content}"
                for i, item in enumerate(plan, start=1)
            ]
            sections.append(("Plan", plan_lines))
        if self._warnings:
            sections.append(("Warnings this run", list(self._warnings)))
        # Plain text with labelled separators: the dialog renders it literally, unstyled.
        return "\n\n".join(f"── {title} ──\n" + "\n".join(lines) for title, lines in sections)

    def _status_parts(self) -> tuple[str, list[str]]:
        activity = "Replying…" if self.is_generating else ""
        # The turn's own phase, while nothing more specific (a tool, an approval) applies.
        phase_text = ""
        if self.is_generating and self._turn is not None:
            phase_text = activity = _phase_text(self._turn)
        if self._summary_task is not None:
            activity = "Stopping…" if self._summary_stopped else self._summary_task.get_name()
        preparing = self._turn.preparing if self._turn is not None else []
        writing = next((e for e in reversed(preparing) if e.state == "preparing"), None)
        if writing is not None:
            activity = f"Preparing {writing.tool_name}…"
        tools = self._turn.tool_entries if self._turn is not None else []
        if active := [entry for entry in tools if entry.state == "running"]:
            what = active[0].tool_name if len(active) == 1 else f"{len(active)} tools in parallel"
            activity = f"Running {what}… {max(entry.elapsed() for entry in active)}s"
        run = self._shell_run
        running = run is not None and run.entry.state == "running"
        beside = running and self.is_generating
        if run is not None and running and not beside:
            activity = f"Running {run.entry.command}… {run.entry.elapsed()}s · Esc stops"
            if run.stop.is_set():
                activity = "Stopping…"
        if self._active_approval is not None:
            activity = f"Awaiting approval ({self._active_approval._tool_name})…"
        if self._turn is not None and self._turn.stop_requested:
            activity = "Stopping…"
        elif self._turn is not None and self._turn.finalizing:
            activity = "Saving conversation…"
        elif not activity and self._queue_paused and self._queue:
            activity = "Queue paused"
        self._activity_phase = self._turn if phase_text and activity == phase_text else None
        parts: list[str] = []
        if self._plan_mode:
            parts.append("Plan mode (read-only)")
        if self.shell.active:
            parts.append("Bash open · Ctrl+] switches · /shell close")
        access = access_summary(self._allow_all, self._access)
        if access and not self._skip_permissions:
            parts.append(f"{access} · this conversation")
        if self._edits_accepted() == "workspace":
            parts.append("Accept edits · workspace")
        if run is not None and beside:
            parts.append(f"Running {one_line(run.entry.command, 40)}… {run.entry.elapsed()}s")
        if self._shell_context:
            count = len(self._shell_context)
            plural = "" if count == 1 else "s"
            parts.append(f"{count} command output{plural} go with your next message")
        if self._queue:
            paused = " (paused)" if self._queue_paused else ""
            parts.append(f"{len(self._queue)} queued{paused}")
        if self._turn is not None and self._turn.stop_requested and self._turn.tool_tasks:
            plural = "" if len(self._turn.tool_tasks) == 1 else "s"
            parts.append(f"Stopping: waiting for running tool{plural}")
        return activity, parts

    async def _probe_cold_start(self, turn: ChatTurn) -> None:
        """Ask the catalog whether the model is loaded; not loaded means a cold start."""
        import drove.tui as _tui

        loaded = await _tui.fetch_model_loaded(
            self._base_url, self._api_key, turn.model or self._model
        )
        # A late answer for an earlier turn, or after the first token, changes nothing.
        if loaded is False and self._turn is turn and turn.phase == "waiting":
            turn.cold = True
            self._update_status()

    def _mark_event(self, turn: ChatTurn, phase: str) -> None:
        # The plain clock, not drove.tui.time: tests script that one call by call.
        turn.last_event_at = time.monotonic()
        turn.pulse += 1
        if (stream := self._request_stream) is not None:
            if stream.first_event is None:
                stream.first_event = turn.last_event_at
            stream.last_event = turn.last_event_at
            stream.events += 1
        if turn.phase != phase:
            turn.phase = phase
            self._update_status()
        else:
            self._update_activity_meta()
