"""Main Textual application and turn orchestration for drove chat."""

from __future__ import annotations

import asyncio
import json
import re
import textwrap
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable, Coroutine, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import httpx
from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.css.query import NoMatches
from textual.errors import NoWidget
from textual.geometry import Offset
from textual.reactive import reactive
from textual.screen import ModalScreen, Screen
from textual.style import Style
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Button, Input, Label, OptionList, TextArea
from textual.widgets.input import Selection as InputSelection
from textual.widgets.option_list import Option
from textual.widgets.text_area import Selection as AreaSelection
from textual.worker import Worker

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
    AUTOCOMPLETE_DESCRIPTION_LIMIT,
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
    save_chat_reasoning,
    save_project_context_choice,
    save_tui_completed_hints,
    set_config_value,
)
from drove.file_mentions import fuzzy_match, mention_at
from drove.input_history import add_entry, append_history, load_history
from drove.model_picker import ModelPicker
from drove.permissions import PermissionsModal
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
    new_session,
    read_asset,
    relocate_session,
    session_endpoint,
    session_plan,
    session_tool_stats,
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
    WRITE_TOOLS,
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
)
from drove.tools import (
    OriginApproval,
    ToolLoopGuard,
    UserCommandResult,
    background_tasks_running,
    stop_background_tasks,
)
from drove.tui.approval import (
    _ALLOW_CHOICES,
    _SCOPED_CHOICES,
    InlineToolApproval,
    ProjectContextPrompt,
    UpdatePrompt,
)
from drove.tui.clipboard import run_system_clipboard, system_clipboard_commands
from drove.tui.find import FindBar
from drove.tui.modals import (
    ChatDetails,
    DiffViewer,
    HistorySearch,
    LegacySessionConfirmation,
    SessionPicker,
    ThemePicker,
)
from drove.tui.notify import NOTIFY_MESSAGES, NotifyEvent, run_system_notify, system_notify_argv
from drove.tui.pane import (
    PANE_MIN_WIDTH,
    PaneState,
    SidePane,
    format_duration,
    gauge_bar,
    heading,
    near_threshold,
)
from drove.tui.previews import (
    PERMISSIONS_OFF_CONTROLS_MIN_WIDTH,
    PERMISSIONS_OFF_FULL_MIN_WIDTH,
    PERMISSIONS_OFF_LABEL,
    PERMISSIONS_OFF_SHORT_LABEL,
    PERMISSIONS_OFF_TOOLTIP,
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
from drove.tui.styles import CSS
from drove.tui.widgets import (
    AttachmentChip,
    BrandLabel,
    ChatInput,
    Message,
    QueuedMessage,
    QueuedPrompt,
    ShellCommandEntry,
    ToolCallEntry,
    Transcript,
)
from drove.update_check import UpdateInfo
from drove.verification import TurnVerification
from drove.welcome import Welcome

DIFF_VIEW_MAX_LINES = 2000
COMPACTING = "Compacting…"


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


#: Pulse frames: calm braille rotation, paced to one step per PULSE_INTERVAL_SECONDS.
PULSE_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
#: Seconds between spinner steps (100 ms = 10 fps, one rotation per second).
PULSE_INTERVAL_SECONDS = 0.1
#: Seconds without a streamed event before the activity row says so.
QUIET_AFTER_SECONDS = 5
#: A model that produced tokens this recently is not probed for a cold start.
COLD_PROBE_AFTER_SECONDS = 60


#: The slash menu's command column never grows past this many cells.
COMMAND_COLUMN_MAX = 24
#: Key legend shown in the guidance row while the autocomplete menu is open.
AUTOCOMPLETE_KEYS = {
    "command": "↑↓ choose · Enter run · Tab fill in · Esc close",
    "file": "↑↓ choose · Enter or Tab insert · Esc close",
}


def _command_row(cmd: str, desc: str) -> tuple[str, str, str]:
    """Split "/cmd ARGS — what it does" into (cmd, ARGS, what it does)."""
    usage, sep, rest = desc.partition(" — ")
    if sep and (usage == cmd or usage.startswith(f"{cmd} ")):
        return cmd, usage[len(cmd) :].strip(), rest
    return cmd, "", desc


def _command_usage_cells(cmd: str, args: str) -> int:
    """Cells "/cmd ARGS" takes in the menu, including the space before ARGS."""
    return cell_len(cmd) + (cell_len(args) + 1 if args else 0)


def _command_description_start(cmd: str, args: str, width: int) -> int:
    """Cells before a menu row's description: "/cmd ARGS", then at least a two-cell gap."""
    usage = _command_usage_cells(cmd, args)
    return usage + max(2, width - usage + 2)


def _command_prompt(cmd: str, args: str, desc: str, typed: str, width: int, wrap: int = 0) -> Text:
    """One menu row: the typed part underlined, arguments italic, the description dimmed.

    Rows stay on one line, cut with an ellipsis, so a long description never wraps under
    the command column. With *wrap* (the description column's width, for the highlighted
    row) a longer description continues on lines indented to that column instead.
    Built from Text pieces, never markup: custom command descriptions come from files.
    """
    matched = len(typed) if typed and cmd.startswith(typed) else 0
    row = Text(no_wrap=True, overflow="ellipsis")
    row.append(cmd[:matched], style="bold underline")
    row.append(cmd[matched:], style="bold")
    if args:
        row.append(f" {args}", style="italic")
    start = _command_description_start(cmd, args, width)
    row.append(" " * (start - _command_usage_cells(cmd, args)))
    lines = textwrap.wrap(desc, wrap) if wrap > 0 and cell_len(desc) > wrap else [desc]
    row.append(("\n" + " " * start).join(lines), style="dim")
    return row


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
    stop_requested: bool = False
    finalizing: bool = False
    record: dict[str, Any] = field(default_factory=lambda: {"role": "assistant", "content": ""})
    committed: bool = False
    bubble: Message | None = None
    guard: ToolLoopGuard = field(default_factory=ToolLoopGuard)
    verification: TurnVerification = field(default_factory=TurnVerification)
    tool_count: int = 0
    may_change_files: bool = False
    tool_task: asyncio.Task[str] | None = None
    tool_entry: ToolCallEntry | None = None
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
    # Current spinner step, last streamed event count reflected, and time of last step.
    pulse_frame: int = 0
    pulse_seen: int = 0
    pulse_advanced_at: float | None = None


@dataclass
class ShellRun:
    """A ``!cmd`` the user started: its transcript entry, live output, and stop signal."""

    entry: ShellCommandEntry
    tail: ToolOutputTail = field(default_factory=ToolOutputTail)
    stop: threading.Event = field(default_factory=threading.Event)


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


class ChatApp(App[None]):
    async def push_screen_wait(self, screen: ModalScreen[Any]) -> Any:  # type: ignore[override]
        """Await this modal without leaving a callback or screen behind on cancellation."""
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        def dismissed(result: Any) -> None:
            if not future.done():
                future.set_result(result)

        self.push_screen(screen, callback=dismissed)
        try:
            return await future
        finally:
            if screen in self.screen_stack and self.screen is screen:
                screen.dismiss(None)

    CSS = CSS

    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True, show=False),
        Binding("escape", "stop_generation", "Stop"),
        Binding("ctrl+o", "toggle_tool_output", "Tool output", show=False),
        # Priority: the composer's TextArea binds Ctrl+F to delete-word-right.
        Binding("ctrl+f", "find", "Find", priority=True, show=False),
        Binding("alt+left", "jump_failure(-1)", "Previous failure", show=False),
        Binding("alt+right", "jump_failure(1)", "Next failure", show=False),
        Binding("alt+up", "jump_user_message(-1)", "Previous prompt", show=False),
        Binding("alt+down", "jump_user_message(1)", "Next prompt", show=False),
        # Priority: the composer's TextArea would take Ctrl+End to its own last line.
        Binding("ctrl+end", "follow_output", "Follow output", priority=True, show=False),
        Binding("f1", "help", "Help", show=False),
        Binding("f2", "toggle_pane", "Side pane", show=False),
    ]

    is_generating: reactive[bool] = reactive(False)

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
        plan_mode: bool = False,
        project_context: ProjectContext | None = None,
        notify: ChatNotify = "bell",
        notify_after_seconds: float = 30,
        history_file: Path | None = None,
        snapshots_dir: Path | None = None,
        update_check_file: Path | None = None,
    ) -> None:
        super().__init__()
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
        self._recall_index: int | None = None  # entry shown in the composer while browsing
        self._recall_draft = ""  # unsent text restored after Down past the newest entry
        self._history_save_failed = False
        self._next_queue_id = 0
        self._queue_paused = False
        self._generation_worker: Worker[None] | asyncio.Task[None] | None = None
        self._turn: ChatTurn | None = None
        self._active_approval: InlineToolApproval | None = None
        self._approval_future: asyncio.Future[str] | None = None
        self._approval_removing: Any = None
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
        self._tool_seconds = 0
        # Ctrl+O: tool entries open with full output, for the whole app run.
        self._tool_output_expanded = False
        # The turn whose phase the activity row shows (pulse and elapsed beside it).
        self._activity_phase: ChatTurn | None = None
        # Ticks the elapsed seconds; paused whenever no reply phase is shown.
        self._activity_timer: Timer | None = None
        # Per model: when it last produced a token. A recent one cannot be a cold start.
        self._model_warm_at: dict[str, float] = {}
        # Warnings shown as toasts, kept so Info can show them after the toast fades.
        self._warnings: deque[str] = deque(maxlen=WARNINGS_KEPT)
        self._completed_hints: set[ChatHint] = set()
        self._hint_save_failed = False
        self._selection_screen: Screen[Any] | None = None
        self._file_versions: dict[Path, tuple[int, int, int, int]] = {}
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
                self._completed_hints.update(config.tui_completed_hints)
                self._ruff_check = config.chat_ruff_check
                self._auto_compact = config.tui_auto_compact
                self._auto_compact_threshold = config.tui_auto_compact_threshold
                self._reasoning = dict(config.tui_reasoning)
                self._model_costs = dict(config.chat_model_costs)
                self._thinking_display = config.tui_thinking_display
                self._pane_wanted = config.tui_side_pane
        self.register_theme(DROVE_THEME)
        self.theme = theme
        self._session_allowed_tools: set[str] = set()
        self._conversation_rules: frozenset[Grant] | None = None
        self._allow_all = False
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
        self._shell_context: list[str] = []
        # Autocomplete shows slash commands or, after an @, the working directory's files
        self._autocomplete_mode = "command"
        # The open slash menu's rows (cmd, args, description), column width and typed prefix
        self._command_rows: list[tuple[str, str, str]] = []
        self._command_width = 0
        self._command_typed = ""
        self._expanded_command: int | None = None
        self._mentioning = False
        self._files: list[str] | None = None
        self._files_loading = False
        # Images waiting in the composer for the next message, by chip id.
        self._attachments: list[tuple[int, ImageAttachment]] = []
        self._next_attachment_id = 0
        # Serializes chip rebuilds so overlapping refreshes never mount duplicate ids.
        self._attachments_lock = asyncio.Lock()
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

    def _short_cwd(self) -> str:
        try:
            home = Path.home().resolve()
            if self._cwd.is_relative_to(home):
                rel = self._cwd.relative_to(home)
                return "~" if str(rel) == "." else f"~/{rel}"
        except OSError, RuntimeError, ValueError:
            pass
        return str(self._cwd)

    def compose(self) -> ComposeResult:
        with Horizontal(id="chat-header"):
            brand = BrandLabel(self._brand_content(), id="brand", markup=False)
            brand.tooltip = self._brand_tooltip()
            yield brand
            if self._skip_permissions:
                badge = Label(PERMISSIONS_OFF_LABEL, id="permissions-off", markup=False)
                badge.tooltip = PERMISSIONS_OFF_TOOLTIP
                yield badge
            yield Button("model", id="change-model", compact=True, tooltip="Switch model · /model")
            yield Button(
                "sessions",
                id="open-sessions",
                compact=True,
                tooltip="All conversations · /sessions",
            )
            yield Button("+new", id="new-chat", compact=True, tooltip="New conversation · /new")
            yield Button(
                "info", id="chat-details", compact=True, tooltip="Connection and reply details"
            )
            yield Button("F2 pane", id="toggle-pane", compact=True, tooltip="Side pane · F2")
            yield Label("", id="ctx-meter", markup=False)
        with Horizontal(id="session-strip"):
            yield Label("", id="session-title", markup=False)
            yield Label("", id="session-rate", markup=False)
        with Horizontal(id="body"):
            with Vertical(id="conversation", classes="empty"):
                with Welcome(id="welcome"):
                    with Vertical(id="welcome-content"):
                        yield Label("", id="welcome-logo", markup=False)
                        yield Label("drove chat", id="welcome-title", markup=False)
                        yield Label(
                            f"{self._model}  ·  {self._short_cwd()}",
                            id="welcome-meta",
                            markup=False,
                        )
                        yield Label(
                            "Ask a question, edit files, or run commands.",
                            id="welcome-description",
                            markup=False,
                        )
                        with Horizontal(id="welcome-actions"):
                            yield Button("/model", id="welcome-model", compact=True)
                            yield Button("/sessions", id="welcome-sessions", compact=True)
                            yield Button("/help", id="welcome-help", compact=True)
                yield Transcript(id="messages")
            yield SidePane(id="side-pane")
        yield FindBar()
        yield Vertical(id="approval-slot")
        with Horizontal(id="status-bar"):
            with Horizontal(id="status-text"):
                yield Label("", id="activity-pulse", markup=False)
                yield Label("", id="activity-label", markup=False)
                yield Label("", id="activity-elapsed", markup=False)
                yield Label("", id="status-label", markup=False)
            yield Button(
                "↓ Bottom",
                id="follow-output",
                compact=True,
                tooltip="Jump to the newest output and follow it · Ctrl+End",
            )
        yield OptionList(id="autocomplete")
        with Vertical(id="input-bar"):
            yield Button("▸ resume queued", id="resume-queue", compact=True)
            yield Horizontal(id="attachments")
            with Horizontal(id="composer"):
                yield Label("❯ ", id="prompt-glyph", markup=False)
                yield ChatInput(id="user-input", placeholder="Message…")
                yield Button("Send ↵", id="send-message", compact=True, tooltip="Send message")
                yield Button("Stop", id="stop-reply", compact=True, tooltip="Stop reply · Esc")
        with Horizontal(id="guidance"):
            yield Label("", id="guidance-label", markup=False)
            yield Button("×", id="dismiss-tip", compact=True, tooltip="Dismiss this tip")

        with Horizontal(id="review-actions"):
            yield Button(
                Content("Ctrl+O").stylize("bold") + Content("  Output"),
                id="review-output",
                compact=True,
            )
            yield Button("/plan", id="review-plan", compact=True, tooltip="View the full plan")
            yield Button(
                "/diff", id="review-diff", compact=True, tooltip="Review changes in the workspace"
            )
            yield Button(
                "/context",
                id="review-context",
                compact=True,
                tooltip="Inspect context and compaction",
            )
            yield Button(
                Content("Alt+←").stylize("bold") + Content("  Previous failure"),
                id="review-failure",
                compact=True,
            )

    # Presentation hooks shared by the Textual screen and the Go client adapter.
    def _start_job(
        self,
        job: Coroutine[Any, Any, None],
        *,
        group: str = "default",
        exclusive: bool = False,
        exit_on_error: bool = True,
    ) -> Worker[None] | asyncio.Task[None]:
        return self.run_worker(job, group=group, exclusive=exclusive, exit_on_error=exit_on_error)

    def _cancel_file_count(self) -> None:
        self.workers.cancel_group(self, "file-count")

    _message_type = Message

    def _open_dialog(
        self, screen: ModalScreen[Any], callback: Callable[[Any], Any] | None = None
    ) -> None:
        self.push_screen(screen, callback)

    def action_show_details(self) -> None:
        self._learn_hint("details")

        def focus_input(result: None) -> None:
            self._focus_default_target()

        self._open_dialog(ChatDetails(self._details_text), focus_input)

    # ── Find and prompt navigation ────────────────────────────────────────────

    def action_find(self) -> None:
        self._hide_autocomplete()
        self.query_one(FindBar).open()

    def _find_open(self) -> bool:
        try:
            return self.query_one(FindBar).is_open
        except NoMatches:
            return False

    def on_find_bar_closed(self, event: FindBar.Closed) -> None:
        self._focus_default_target()

    def action_jump_user_message(self, direction: int) -> None:
        """Scroll the previous (-1) or next (+1) prompt you sent to the top of the view."""
        transcript = self.query_one(Transcript)
        top = round(transcript.scroll_y)
        prompts = [
            (child.virtual_region.y, child)
            for child in transcript.children
            if isinstance(child, Message) and child.role == "user"
        ]
        if direction < 0:
            target = next((m for y, m in reversed(prompts) if y < top), None)
        else:
            target = next((m for y, m in prompts if y > top), None)
        if target is not None:
            transcript.scroll_to_widget(target, animate=False, top=True, immediate=True)
        elif direction > 0:
            transcript.follow()

    def action_jump_failure(self, direction: int) -> None:
        """Cycle through failed commands. Enter opens the focused result."""
        if self._active_approval is not None:
            return
        failures = [
            e.query_one("CollapsibleTitle")
            for e in self.query(ToolCallEntry)
            if e.state == "failed"
        ]
        if not failures:
            self.notify("No failed commands in this transcript.")
            return
        index = (
            failures.index(self.focused)
            if self.focused in failures
            else (-1 if direction > 0 else 0)
        )
        title = failures[(index + direction) % len(failures)]
        title.focus()

    def action_follow_output(self) -> None:
        """Scroll to the newest output and keep following it."""
        self.query_one(Transcript).follow()

    def action_toggle_pane(self) -> None:
        if self.size.width < PANE_MIN_WIDTH:
            self._open_dialog(
                ChatDetails(self._stats_text, title="Session stats", classes="session-stats")
            )
        else:
            self._set_pane(not self._pane_wanted)

    def _set_pane(self, wanted: bool) -> None:
        """Want the side pane or not, remembered; it shows only on wide terminals."""
        changed = wanted != self._pane_wanted
        self._pane_wanted = wanted
        self._apply_pane(self.size.width)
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

    def _apply_pane(self, width: int) -> None:
        # A wanted pane hides below the width and comes back, unchanged, once there is room.
        wide = width >= PANE_MIN_WIDTH
        shown = self._pane_wanted and wide
        self.set_class(wide, "wide")
        self.set_class(shown, "pane-on")
        if shown:
            self._update_pane()
        self._update_guidance()

    def _update_pane(self) -> None:
        if not self.has_class("pane-on"):
            return
        try:
            pane = self.query_one(SidePane)
        except NoMatches:
            return
        pane.show(self._pane_state())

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

    def action_help(self) -> None:
        self._start_job(self._dispatch_command("/help"))

    def _on_new_below(self, new_below: bool) -> None:
        button = self.query_one("#follow-output", Button)
        button.label = "↓ new output" if new_below else "↓ Bottom"

    def _focus_default_target(self) -> None:
        if self._active_approval is not None and self._active_approval.is_mounted:
            self._active_approval.focus()
        elif self._project_prompt is not None and self._project_prompt.is_mounted:
            self._project_prompt.focus()
        elif self._update_prompt is not None and self._update_prompt.is_mounted:
            self._update_prompt.focus()
        else:
            self.query_one("#user-input", ChatInput).focus(scroll_visible=False)

    def copy_to_clipboard(self, text: str) -> None:
        super().copy_to_clipboard(text)
        if self.is_headless or self._driver is None:
            return
        commands = system_clipboard_commands()
        if commands:
            self.run_worker(
                run_system_clipboard(text, commands),
                group="clipboard",
                exclusive=True,
                exit_on_error=False,
            )

    def _is_readonly_selection_target(self, widget: Widget | None) -> bool:
        return (
            widget is not None and widget.allow_select and not isinstance(widget, (Input, TextArea))
        )

    async def on_event(self, event: events.Event) -> None:
        # Arm auto-copy when a press lands on read-only text (TextSelected follows every
        # mouse-up). Textual 8.2.6+ no longer publishes text_selection_started_signal.
        # Forwarded presses bubble back here, possibly after the release: skip them.
        if (
            isinstance(event, events.MouseDown)
            and not event.is_forwarded
            and not self.mouse_captured
        ):
            screen = self.screen
            try:
                widget, _ = screen.get_widget_at(event.screen_x, event.screen_y)
            except NoWidget:
                widget = None
            if self._is_readonly_selection_target(widget):
                self._selection_screen = screen
                self._drop_editor_selections(screen)
            else:
                self._selection_screen = None
        await super().on_event(event)

    @staticmethod
    def _drop_editor_selections(screen: Screen[Any]) -> None:
        # Textual collapsed editor selections when a screen selection began, so a later
        # Ctrl+C copies the transcript text, not a stale draft. 8.2.6 lost that; restore it.
        # set_reactive skips the selection watchers, which would clear the new drag too.
        for area in screen.query(TextArea):
            if not area.selection.is_empty:
                area.set_reactive(TextArea.selection, AreaSelection.cursor(area.selection.end))
                area.refresh()
        for line in screen.query(Input):
            if not line.selection.is_empty:
                line.set_reactive(Input.selection, InputSelection.cursor(line.selection.end))
                line.refresh()

    def on_text_selected(self, event: events.TextSelected) -> None:
        screen, self._selection_screen = self._selection_screen, None
        if screen is not None:
            self._copy_screen_selection(screen)

    def _copy_screen_selection(self, screen: Screen[Any]) -> None:
        if screen is not self.screen or not screen.selections:
            return
        parts: list[str] = []
        for widget, selection in screen.selections.items():
            if isinstance(widget, (Input, TextArea)):
                continue
            extracted = widget.get_selection(selection)
            if extracted is not None:
                parts.extend(extracted)
        selected = "".join(parts).rstrip("\n")
        if selected:
            self.copy_to_clipboard(selected)

    def on_click(self, event: events.Click) -> None:
        """Copy multi-click selections and return focus to the prompt on main-screen clicks."""
        if event.widget is None:
            return
        if (
            event.chain >= 2
            and event.button == 1
            and self._is_readonly_selection_target(event.widget)
        ):
            self.call_after_refresh(self._copy_screen_selection, self.screen)
        if self.screen is not self.screen_stack[0]:
            return
        for node in event.widget.ancestors_with_self:
            if isinstance(node, Widget) and node.focusable and node.focus_on_click():
                return
        self._focus_default_target()

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(
            event.size.width
            < (PERMISSIONS_OFF_CONTROLS_MIN_WIDTH if self._skip_permissions else 60),
            "narrow",
        )
        for badge in self.query("#permissions-off"):
            assert isinstance(badge, Label)
            badge.update(
                PERMISSIONS_OFF_SHORT_LABEL
                if event.size.width < PERMISSIONS_OFF_FULL_MIN_WIDTH
                else PERMISSIONS_OFF_LABEL
            )
        self.set_class(event.size.height < 24, "short")
        self._apply_pane(event.size.width)

    def on_brand_label_resized(self, event: BrandLabel.Resized) -> None:
        # The brand's room is known only after layout; refit its text to it.
        self._update_status()

    def on_mount(self) -> None:
        self.title = "drove chat"
        transcript = self.query_one(Transcript)
        self.watch(transcript, "scrolled_back", self._update_status, init=False)
        self.watch(transcript, "new_below", self._on_new_below, init=False)
        self._tool_timer = self.set_interval(0.1, self._tick_tool, pause=True)
        # Ticks the spinner and elapsed seconds; paused whenever no reply phase is shown.
        self._activity_timer = self.set_interval(
            PULSE_INTERVAL_SECONDS, self._tick_activity_meta, pause=True
        )
        self._start_job(self._refresh_context_length(), exit_on_error=False)
        if self._update_check_file is not None:
            self._start_job(self._check_for_updates(), exit_on_error=False)
        self._update_status()
        self.query_one("#user-input", ChatInput).focus()

        if self._session.message_count > 0:
            self.call_after_refresh(self._replay_history)
        else:
            self.call_after_refresh(self._maybe_ask_project_context)
            if self._project_choice and self._project is not None:
                labels = ", ".join(self._project.project_labels())
                self.notify(f"Loaded project instructions: {labels} (remembered for this folder)")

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
            on_decide=self._decide_project_context,
        )
        self._project_prompt = prompt
        await self._present_project(prompt)

    async def _present_project(self, prompt: ProjectContextPrompt) -> None:
        slot = self.query_one("#approval-slot", Vertical)
        await slot.mount(prompt)
        slot.add_class("visible")
        self._scroll_to_bottom()

    def _hide_prompt_slot(self) -> None:
        try:
            self.query_one("#approval-slot", Vertical).remove_class("visible")
        except NoMatches:
            pass

    def _decide_project_context(self, choice: str) -> None:
        project = self._project
        prompt, self._project_prompt = self._project_prompt, None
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
        if prompt is not None and prompt.is_mounted:
            prompt.remove()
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
        if (
            self.is_generating
            or self._active_approval is not None
            or self._last_reply_at is not None
            or self.screen is not self.screen_stack[0]
        ):
            self.notify(
                f"Update available: drove {info.current_version} → {info.latest_version}. "
                "Run drove upgrade.",
                timeout=8,
            )
            return
        try:
            has_draft = bool(self.query_one("#user-input", ChatInput).text.strip())
            slot = self.query_one("#approval-slot", Vertical)
        except NoMatches:
            return
        prompt = UpdatePrompt(info, on_decide=self._decide_update, autofocus=not has_draft)
        self._update_prompt = prompt
        await slot.mount(prompt)
        slot.add_class("visible")
        self._update_status()
        self._scroll_to_bottom()

    def _dismiss_update_prompt(self) -> None:
        prompt, self._update_prompt = self._update_prompt, None
        if prompt is not None and prompt.is_mounted:
            prompt.remove()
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
        await self.query_one("#messages").mount(item)

    def _displayed(self, item: Message) -> bool:
        return item.is_mounted

    async def _discard(self, item: Message) -> None:
        await item.remove()

    def _display_queued(self, prompt_id: int, shown: str) -> QueuedMessage | None:
        bubble = QueuedMessage(prompt_id, shown)
        self.query_one("#messages").mount(bubble)
        return bubble

    async def _reset_transcript(self) -> None:
        await self.query_one("#messages").remove_children()
        self.query_one(Transcript).follow()

    def _order_tool(self, bubble: Message, entry: ToolCallEntry) -> None:
        bubble.move_child(entry, after=bubble.children[-1])

    def _restore_draft(self, text: str) -> None:
        composer = self.query_one("#user-input", ChatInput)
        composer.load_text(text)
        composer.focus()

    async def _replay_history(self) -> None:
        if self._history and "summary" in self._history[0]:
            await self._display_item(
                self._message_type("system-note", "Earlier turns were compacted into a summary.")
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
                        self._message_type("system-note", f"Switched model to {msg_model}")
                    )
                prev_assistant_model = msg_model
            bubble = self._message_type(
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
                bubble.add_class("has-tools")
                if not content and not msg.get("thinking"):
                    bubble.add_class("tool-only")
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

    _COMMANDS = COMMANDS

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
        return custom_entries(self._project, self._project_choice is True)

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
            "/sessions",
            "/model",
            "/title",
            "/fork",
        }:
            await self._show_note("Wait for the command to finish, or stop it with Esc, first.")
            return

        if self.is_generating and cmd in {"/new", "/clear", "/sessions", "/fork"}:
            await self._show_note(
                "Stop the reply and wait for any running tool before changing sessions."
            )
            return

        if cmd == "/permissions":
            if self.is_generating or self._queue:
                await self._show_note(
                    "Stop the reply and clear pending prompts before editing permissions."
                )
                return
            policy = self._policy_context()
            self._open_dialog(
                PermissionsModal(
                    policy.grants,
                    self._allow_all,
                    self._cwd,
                    self._remote_endpoint,
                    self._configured_grants(),
                ),
                self._apply_permissions,
            )
        elif cmd == "/context":
            self._open_dialog(ChatDetails(self._context_details, title="Context"))
        elif cmd == "/info":
            self.action_show_details()
        elif cmd == "/compact":
            await self._compact("tools" if arg == "tools" else "summary")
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
                self._open_plan_dialog()
                return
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
            self._completed_hints = set(self._HINTS) if arg == "off" else set()
            self._save_hint_progress()
            self._update_guidance()
        elif cmd == "/skills":
            await self._show_note(self._skills_note())
        elif cmd == "/help":
            self._learn_hint("commands")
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
                "Inline approvals: y allow · n/Esc deny · s session · a always · g allow all\n"
                "Project instructions: y load · n/Esc skip · a always here · x never here\n"
                "↑/↓ on the first/last line recall sent messages · Ctrl+R search them\n"
                "↑ in an empty composer takes back the last queued message\n"
                "F1 this help · F2 side pane or stats · Ctrl+C / Ctrl+Q quit\n"
                "Tab focus messages and controls\n"
                "Ctrl+Y copy focused message · Ctrl+B copy its code\n"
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

        elif cmd == "/effort":
            await self._set_effort(arg.lower())

        elif cmd == "/thinking":
            await self._set_thinking(arg.lower())

        elif cmd == "/image":
            await self._image_command(arg)

        elif cmd in ("/clear", "/new"):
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
            self._clear_queue()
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
                self.log.warning(message)
            if not sessions:
                await self._show_note("No saved conversations for this endpoint.")
                return
            picker = SessionPicker(
                sessions,
                current_model=self._model,
                sessions_dir=self._sessions_dir,
                active_session_id=self._session.id,
                cwd=str(self._cwd),
            )
            result = await self.push_screen_wait(picker)
            # The picker renames its own copies; keep the open conversation's name in step
            # so the next autosave does not undo a rename made there.
            key = (self._session.model, self._session.id)
            if key in picker.renamed:
                self._session.name = picker.renamed[key]
            if result is not None:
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
        return self._reasoning_options(model)

    def _reasoning_summary(self) -> str:
        effort, thinking = self._reasoning_prefs(self._model)
        parts = [] if effort is None else [f"effort {effort}"]
        if not thinking:
            parts.append("thinking off")
        return " · ".join(parts)

    def _brand_text(self) -> str:
        summary = self._reasoning_summary()
        if self.has_class("compact"):
            return self._model.rsplit("/", 1)[-1] + (f" · {summary}" if summary else "")
        return f"drove · {self._model}" + (f" · {summary}" if summary else "")

    def _brand_content(self) -> Content:
        brand = Content(self._brand_text())
        if self.has_class("compact"):
            return brand
        return brand.stylize("bold $text-accent", 0, 5).stylize("$text-muted", 5, 8)

    def _brand_tooltip(self) -> str:
        summary = self._reasoning_summary()
        return f"Active model: {self._model}" + (f" ({summary})" if summary else "")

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
        label = f"set to {new_effort}" if new_effort else "off; no effort is sent"
        note = f"Reasoning effort {label} for {self._model}."
        if new_effort and not thinking:
            note += " Thinking is off, so the effort is not sent until /thinking on."
        await self._show_note(f"{note} {warning}" if warning else note)

    def _display_thinking(self, display: str) -> None:
        for bubble in self.query(Message):
            bubble.set_thinking_display(display)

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
            self._thinking_display = display
            self._display_thinking(display)
            warning = self._save_config_value("tui_thinking_display", display)
            note = f"Thinking display set to {display}."
            await self._show_note(f"{note} {warning}" if warning else note)
            return
        warning = self._store_reasoning(effort, arg == "on")
        note = (
            f"Thinking on for {self._model}; the model decides."
            if arg == "on"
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
        warnings: list[str] = []
        if threshold is not None:
            self._auto_compact_threshold = threshold
            if warning := self._save_config_value("tui_auto_compact_threshold", threshold):
                warnings.append(warning)
        self._auto_compact = enabled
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
            from drove.config import set_config_value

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
                await self._rename(result)
        except Exception as error:
            await self._show_note(
                f"Could not generate a title: {_chat_error(error, self._endpoint)}"
            )
        finally:
            self.is_generating = False
            self._update_status()
            if self._quit_requested:
                self.exit()

    async def _rename(self, name: str) -> None:
        previous = self._session.name
        self._session.name = validate_session_name(name)
        if self._session.message_count > 0:
            try:
                self._save_current(touch=False)
            except Exception as error:
                self._session.name = previous
                await self._show_note(f"Could not save the new name: {error}")
                return
        self._update_status()
        await self._show_note(f"Conversation renamed to “{self._session.name}”.")

    async def _fork(self) -> None:
        import drove.tui as _tui

        if self._queue:
            await self._show_note("Send or clear pending prompts before forking.")
            return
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
        self._session = fork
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
        await self._show_note(f"Exported to {path}")

    async def _choose_model(self) -> None:
        import drove.tui as _tui

        if self._model_picker_open:
            return
        if self.is_generating or self._queue:
            await self._show_note("Wait for pending replies before switching models.")
            return
        self._model_picker_open = True
        try:
            try:
                models = await _tui.fetch_models_async(self._base_url, self._api_key)
            except CatalogError as exc:
                await self._show_note(str(exc))
                return
            if self.is_generating or self._queue:
                await self._show_note("Wait for pending replies before switching models.")
                return
            picker = ModelPicker(models, self._model)
            selected = await self.push_screen_wait(picker)
            start_new = getattr(picker, "start_new", False)
            if selected is None:
                return
            if self.is_generating or self._queue:
                await self._show_note("Wait for pending replies before switching models.")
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
        bubble = self._message_type("system-note", text)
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
        # Escape it again, so Enter resends it as a message rather than a command.
        if text.startswith("/"):
            text = f"/{text}"
        elif text.startswith("!"):
            text = f"\\{text}"
        self._restore_draft(text)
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
        if not diff:
            await self._show_note(f"No file changes since {since}.")
            return
        self._open_dialog(DiffViewer(f"Changes since {since} · {stat}", _cap_diff(diff)))

    async def _load_session(self, session: Session) -> None:
        import drove.tui as _tui

        if self.is_generating:
            await self._show_note("Stop the reply before changing sessions.")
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
        self._clear_queue()
        self._update_status()
        await self._replay_history()

    async def _apply_theme(self, theme: str) -> None:
        self.theme = theme
        save_warning = self._save_theme(theme)
        if save_warning:
            await self._show_note(f"Theme '{theme}' applied for this session. {save_warning}")
        else:
            await self._show_note(f"Theme set to '{theme}' and saved.")

    def _save_theme(self, theme: str) -> str | None:
        if self._config_path is None:
            return "No config file was supplied; the theme was not saved."
        try:
            from drove.config import set_config_value

            set_config_value("tui_theme", theme, self._config_path)
        except Exception:
            return "Warning: could not save the theme. Check the config path and permissions."
        return None

    # ── Input handling ──────────────────────────────────────────────────────────

    def action_submit(self) -> None:
        textarea = self.query_one("#user-input", ChatInput)
        if self._autocomplete_visible():
            if self._autocomplete_mode == "file":
                self._accept_autocomplete()
                return
            # Enter takes the highlighted command and runs it. A partly typed command
            # that needs an argument is filled in instead, so the argument comes next,
            # and a partly typed command that discards work is filled in to confirm;
            # typed in full, either runs as typed (and explains its usage).
            command = self._highlighted_option()
            # A fully typed alias (/reset) counts as its command typed in full.
            typed_command = self._resolve_alias(textarea.text.lower())
            if command is not None and command != typed_command:
                # Only a changed draft is rewritten: a rewrite reopens the suggestions.
                if self._needs_argument(command):
                    self._fill_command(f"{command} ")
                    return
                self._fill_command(command)
                if command in self._CONFIRM_BY_NAME:
                    return
        if command := self._submit_draft(textarea):
            self._start_job(self._dispatch_command(command))

    def _submit_draft(self, textarea: Draft) -> str | None:
        """Submit a message or return the validated command for the client to dispatch."""
        text = textarea.text.strip()
        if not text and not self._attachments:
            return None

        if self._model_picker_open:
            self._start_job(self._show_note("Finish choosing a model before sending a message."))
            return None

        self._learn_hint("send")
        self._hide_autocomplete()
        typed = text

        if text.startswith("\\!"):
            text = text[1:]
        elif text.startswith("!"):
            self._submit_command(textarea, text)
            return None
        elif text.startswith("//"):
            text = text[1:]
        elif text.startswith("/"):
            self._learn_hint("commands")
            if error := self._typed_command_error(text):
                self._start_job(self._show_note(error))
                return None
            text = self._resolve_alias(text)
            custom = self._custom_message(text)
            if custom is None:
                textarea.clear()
                return text
            if not custom:
                name = text.split(None, 1)[0]
                self._start_job(
                    self._show_note(f"Nothing to send: the file for {name} is missing or empty.")
                )
                return None
            text = custom

        if self._project_prompt is not None:
            # The first message must carry the answer, so hold it in the composer.
            self.notify("Answer the project instructions question first: y load · n skip.")
            self._focus_default_target()
            return None

        if self._update_prompt is not None:
            self._dismiss_update_prompt()

        if self._attachments and self._capabilities_model != self._model:
            # Look the model's capabilities up once, then submit again with the answer cached.
            self._start_job(self._submit_after_vision_check(), exclusive=False)
            return None
        if self._attachments and self._known_without_vision(self._model):
            self._start_job(self._show_note(self._vision_block(self._model)))
            return None

        textarea.clear()
        self._record_sent(typed)
        images = self._take_attachments()
        if self.is_generating or self._queue or self._shell_run is not None:
            self._enqueue(text, typed, images)
            self._focus_default_target()
        else:
            self._start_turn(text, images)
        return None

    # ── Image attachments ──────────────────────────────────────────────────────

    async def _image_command(self, arg: str) -> None:
        if arg.lower() == "clear":
            count = len(self._attachments)
            self._attachments.clear()
            await self._refresh_attachments()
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
        await self._refresh_attachments()
        return added

    def _reattach(self, images: Sequence[ImageAttachment]) -> None:
        """Put *images* back in the attachment strip (a message taken back to edit)."""
        for image in images:
            self._next_attachment_id += 1
            self._attachments.append((self._next_attachment_id, image))
        if images:
            self._start_job(self._refresh_attachments())

    def _take_attachments(self) -> tuple[ImageAttachment, ...]:
        images = tuple(image for _, image in self._attachments)
        if images:
            self._attachments.clear()
            self._start_job(self._refresh_attachments())
        return images

    async def _refresh_attachments(self) -> None:
        async with self._attachments_lock:
            strip = self.query_one("#attachments", Horizontal)
            await strip.remove_children()
            await strip.mount_all(
                AttachmentChip(chip, image.name) for chip, image in self._attachments
            )
            strip.set_class(bool(self._attachments), "visible")

    async def _remove_attachment(self, chip: int) -> None:
        self._attachments = [entry for entry in self._attachments if entry[0] != chip]
        await self._refresh_attachments()
        self._focus_default_target()

    def on_chat_input_images_pasted(self, event: ChatInput.ImagesPasted) -> None:
        self._start_job(self._attach_paths(event.paths))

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

    async def _submit_after_vision_check(self) -> None:
        await self._lacks_vision(self._model)
        if self._capabilities_model == self._model:
            self.action_submit()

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
        run = ShellRun(ShellCommandEntry(command, shared=shared))
        self._cancel_file_count()
        self._shell_run = run
        self.refresh_bindings()
        self._start_job(self._run_command(run), group="shell")

    async def _run_command(self, run: ShellRun) -> None:
        import drove.tui as _tui

        entry = run.entry
        result: UserCommandResult | None = None
        try:
            await self._display_item(entry)
            entry.start()
            self._tool_seconds = 0
            self._tool_clock(True)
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
            if self._turn is None:
                self._tool_clock(False)
            self.refresh_bindings()
            if result is None and entry.state == "running":
                entry.finish_command("stopped", "", None, "stopped")
        assert result is not None
        if result.status == "stopped":
            # Esc means "never mind": a stopped command's partial output is not shared,
            # and messages queued behind it pause, as they do after a stopped reply.
            entry.shared = False
            state = "stopped"
            if self._queue:
                self._queue_paused = True
        else:
            state = "done" if result.ok else "failed"
            if entry.shared:
                self._shell_context.append(result.as_context())
        entry.finish_command(
            result.outcome(), result.output, _output_tail(result.output) or None, state
        )
        self._update_status()
        self._scroll_to_bottom()
        if self._quit_requested:
            self.exit()
            return
        await self._dispatch_queued()

    def _take_shell_context(self, text: str) -> str:
        """*text* behind the shared ``!`` command output waiting for it, capped together."""
        if not self._shell_context:
            return text
        context = cap_output("\n".join(self._shell_context))
        self._shell_context.clear()
        return f"{context}\n{text}"

    # ── Autocomplete ───────────────────────────────────────────────────────────

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        text = event.text_area.text
        if text.startswith("/") and "\n" not in text:
            self._mentioning = False
            prefix = text.lower()
            custom = self._custom_entries()
            matches = []
            # Typing an alias (/resume) offers the command it stands for (/sessions),
            # after every name that matches directly, so /re still leads with /rename.
            by_alias = []
            for cmd, desc in self._COMMANDS.items():
                if cmd.startswith(prefix):
                    matches.append((cmd, desc))
                    continue
                alias = next(
                    (a for a in aliases_for(cmd) if a.startswith(prefix) and a not in custom),
                    None,
                )
                if alias is not None:
                    _, args, rest = _command_row(cmd, desc)
                    usage = f"{cmd} {args} — " if args else ""
                    by_alias.append((cmd, f"{usage}{alias} · {rest}"))
            for cmd, entry in custom.items():
                if cmd.startswith(prefix):
                    label = "skill" if isinstance(entry, Skill) else "command"
                    detail = one_line(
                        entry.description or str(entry.path), AUTOCOMPLETE_DESCRIPTION_LIMIT
                    )
                    matches.append((cmd, f"{label}: {detail}"))
            matches.extend(by_alias)
            self._show_autocomplete(matches, prefix)
            return
        self._update_mention()

    def _current_mention(self) -> tuple[int, int, int, str] | None:
        """The ``@query`` the cursor ends, as (row, @ column, cursor column, query)."""
        textarea = self.query_one("#user-input", ChatInput)
        row, column = textarea.cursor_location
        found = mention_at(textarea.document.get_line(row), column)
        if found is None:
            return None
        return row, found[0], column, found[1]

    def _update_mention(self) -> None:
        mention = self._current_mention()
        if mention is None:
            self._mentioning = False
            self._hide_autocomplete()
            return
        if not self._mentioning:
            # A new mention: refresh the listing so new files show up.
            self._mentioning = True
            self._request_files()
        if self._files is not None:
            self._show_files(fuzzy_match(mention[3], self._files))

    def _request_files(self) -> None:
        if self._files_loading:
            return
        self._files_loading = True
        self._start_job(self._load_files(), group="files", exit_on_error=False)

    async def _load_files(self) -> None:
        import drove.tui as _tui

        try:
            files = await asyncio.to_thread(_tui.list_files, self._cwd)
        except OSError:
            files = []
        finally:
            self._files_loading = False
        self._files = files
        if self._mentioning:
            self._update_mention()

    def _show_files(self, paths: list[str]) -> None:
        ac = self.query_one("#autocomplete", OptionList)
        ac.clear_options()
        if not paths:
            self._hide_autocomplete()
            return
        self._autocomplete_mode = "file"
        # File names are untrusted text: Content keeps them literal.
        ac.add_options(Option(Content(path), id=path) for path in paths)
        ac.highlighted = 0
        ac.add_class("visible")
        self._update_guidance()

    def _insert_mention(self, path: str | None) -> None:
        mention = self._current_mention()
        self._hide_autocomplete()
        if path is None or mention is None:
            return
        row, start, end, _ = mention
        textarea = self.query_one("#user-input", ChatInput)
        # The trailing space ends the mention, so the picker does not reopen.
        textarea.replace(f"{path} ", (row, start), (row, end), maintain_selection_offset=False)
        self._mentioning = False
        self._hide_autocomplete()

    def _show_autocomplete(self, matches: list[tuple[str, str]], typed: str = "") -> None:
        ac = self.query_one("#autocomplete", OptionList)
        ac.clear_options()
        if not matches:
            self._hide_autocomplete()
            return
        self._autocomplete_mode = "command"
        rows = [_command_row(cmd, desc) for cmd, desc in matches]
        longest = max(_command_usage_cells(cmd, args) for cmd, args, _ in rows)
        width = max(12, min(COMMAND_COLUMN_MAX, longest))
        self._command_rows, self._command_width, self._command_typed = rows, width, typed
        self._expanded_command = None
        for cmd, args, desc in rows:
            ac.add_option(Option(_command_prompt(cmd, args, desc, typed, width), id=cmd))
        # A fully typed command (or alias) stays highlighted, so Enter runs what was typed.
        full = self._resolve_alias(typed)
        ac.highlighted = next((i for i, (cmd, _) in enumerate(matches) if cmd == full), 0)
        ac.add_class("visible")
        self._update_guidance()
        # The menu's width is known only once it is laid out.
        self.call_after_refresh(self._expand_highlighted_command)

    def _expand_highlighted_command(self) -> None:
        """Show the highlighted command's whole description; collapse the one before."""
        ac = self.query_one("#autocomplete", OptionList)
        if self._autocomplete_mode != "command" or ac.option_count != len(self._command_rows):
            return
        index = ac.highlighted
        previous = self._expanded_command
        if previous is not None and previous != index and previous < ac.option_count:
            cmd, args, desc = self._command_rows[previous]
            prompt = _command_prompt(cmd, args, desc, self._command_typed, self._command_width)
            ac.replace_option_prompt_at_index(previous, prompt)
        self._expanded_command = None
        available = ac.scrollable_content_region.width
        if index is None or available <= 0:
            return
        cmd, args, desc = self._command_rows[index]
        wrap = available - _command_description_start(cmd, args, self._command_width)
        if wrap < 12 or cell_len(desc) <= wrap:
            return  # it fits, or too little room to be worth wrapping
        prompt = _command_prompt(cmd, args, desc, self._command_typed, self._command_width, wrap)
        ac.replace_option_prompt_at_index(index, prompt)
        self._expanded_command = index

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list.id == "autocomplete" and self._autocomplete_mode == "command":
            self._expand_highlighted_command()

    def _autocomplete_visible(self) -> bool:
        return self.query_one("#autocomplete", OptionList).has_class("visible")

    def _hide_autocomplete(self) -> None:
        ac = self.query_one("#autocomplete", OptionList)
        if not ac.has_class("visible"):
            return
        ac.remove_class("visible")
        self._update_guidance()

    def _highlighted_option(self) -> str | None:
        ac = self.query_one("#autocomplete", OptionList)
        if ac.highlighted is None:
            return None
        return ac.get_option_at_index(ac.highlighted).id

    def _accept_autocomplete(self) -> None:
        if (option_id := self._highlighted_option()) is not None:
            self._choose_option(option_id)

    def _choose_option(self, option_id: str | None) -> None:
        if self._autocomplete_mode == "file":
            self._insert_mention(option_id)
        else:
            self._fill_command(option_id)

    def _fill_command(self, cmd: str | None) -> None:
        if cmd is None:
            return
        textarea = self.query_one("#user-input", ChatInput)
        textarea.clear()
        textarea.insert(cmd)
        self._hide_autocomplete()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != "autocomplete":
            return
        self.query_one("#user-input", ChatInput).focus()
        if self._autocomplete_mode == "file":
            self._choose_option(event.option.id)
            return
        # A clicked command acts like Enter on it: it runs, or is filled in when it
        # needs an argument or discards work.
        event.option_list.highlighted = event.option_index
        self.action_submit()

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        self.action_submit()

    def on_chat_input_newline_inserted(self, event: ChatInput.NewlineInserted) -> None:
        self._learn_hint("newline")

    def on_key(self, event: events.Key) -> None:
        ac = self.query_one("#autocomplete", OptionList)
        ac_visible = ac.has_class("visible")

        if not ac_visible:
            if event.key in {"up", "down"} and self._recall(event.key == "up"):
                event.prevent_default()
                event.stop()
            return

        if event.key == "up":
            if ac.highlighted is not None and ac.highlighted > 0:
                ac.highlighted -= 1
            event.prevent_default()
            event.stop()
        elif event.key == "down":
            if ac.highlighted is not None and ac.highlighted < ac.option_count - 1:
                ac.highlighted += 1
            event.prevent_default()
            event.stop()
        elif event.key == "tab":
            self._accept_autocomplete()
            event.prevent_default()
            event.stop()
        elif event.key == "escape":
            # Like find: the first Esc only closes the menu, the next one stops a reply.
            self._hide_autocomplete()
            event.prevent_default()
            event.stop()

    # ── Input history ───────────────────────────────────────────────────────────

    def _record_sent(self, text: str) -> None:
        """Remember a sent (or queued) message; slash commands never reach here."""
        self._sent = add_entry(self._sent, text)
        self._recall_index = None
        self._recall_draft = ""
        if self._history_file is None:
            return
        try:
            append_history(self._history_file, text)
        except OSError:
            if not self._history_save_failed:
                self._history_save_failed = True
                self._warn(f"Could not save input history to {self._history_file}.")

    def _show_in_composer(self, text: str, *, cursor_on_first_line: bool = False) -> None:
        textarea = self.query_one("#user-input", ChatInput)
        textarea.load_text(text)
        if cursor_on_first_line:
            # End of the first visual line, so the next Up steps to an older entry.
            far_right = Offset(1 << 30, 0)  # clamped to the end of the first visual line
            textarea.move_cursor(textarea.wrapped_document.offset_to_location(far_right))
        else:
            textarea.move_cursor(textarea.document.end)

    def _recall(self, older: bool) -> bool:
        """Handle Up/Down in the composer; return whether the key was used.

        Up on the first line shows the previous sent message (an empty composer with
        queued messages takes the last one back instead); Down on the last line goes
        forward, and past the newest entry restores the draft. Elsewhere the keys move
        the cursor as usual.
        """
        textarea = self.query_one("#user-input", ChatInput)
        if self.screen is not self.screen_stack[0] or self.focused is not textarea:
            return False
        # Visual rows, so a soft-wrapped line moves the cursor before switching entries.
        row = textarea.wrapped_document.location_to_offset(textarea.cursor_location).y
        index = self._recall_index
        if index is not None and (index >= len(self._sent) or textarea.text != self._sent[index]):
            # The recalled text was edited: it is now the draft, not a history entry.
            index = self._recall_index = None
        if older:
            if row != 0:
                return False
            if index is None and not textarea.text.strip() and self._queue:
                self._take_back_queued()
                return True
            if index is None:
                if not self._sent:
                    return False
                self._recall_draft = textarea.text
                index = len(self._sent)
            if index == 0:
                return True  # already at the oldest entry
            self._recall_index = index - 1
            self._show_in_composer(self._sent[index - 1], cursor_on_first_line=True)
            return True
        if index is None or row != textarea.wrapped_document.height - 1:
            return False
        if index < len(self._sent) - 1:
            self._recall_index = index + 1
            self._show_in_composer(self._sent[index + 1])
        else:
            self._recall_index = None
            self._show_in_composer(self._recall_draft)
            self._recall_draft = ""
        return True

    def _take_back_queued(self) -> None:
        prompt = self._queue.pop()
        if prompt.bubble is not None:
            prompt.bubble.remove()
        self._show_in_composer(prompt.typed or prompt.text)
        self._reattach(prompt.images)
        self._update_status()

    def action_search_history(self) -> None:
        if self.screen is not self.screen_stack[0]:
            return
        if not self._sent:
            self.notify("No sent messages yet.")
            return

        def picked(text: str | None) -> None:
            if text is not None:
                self._recall_index = None
                self._recall_draft = ""
                self._show_in_composer(text)
            self._focus_default_target()

        self._open_dialog(HistorySearch(self._sent), picked)

    # ── Generation ──────────────────────────────────────────────────────────────

    def watch_is_generating(self, generating: bool) -> None:
        try:
            self.query_one("#composer").set_class(generating, "generating")
            self.query_one("#prompt-glyph", Label).update("▪ " if generating else "❯ ")
            self.query_one("#user-input", ChatInput).placeholder = (
                "Queue a follow-up…" if generating else "Message…"
            )
        except NoMatches:
            return
        self.refresh_bindings()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "quit" and isinstance(self.screen, ModelPicker):
            return False
        if (
            action == "stop_generation"
            and not self.is_generating
            and not self._find_open()
            and self._shell_run is None
            and not background_tasks_running()
        ):
            return None
        if action in {"find", "jump_user_message", "jump_failure", "follow_output"} and (
            self.screen is not self.screen_stack[0]
        ):
            return False
        return super().check_action(action, parameters)

    async def action_quit(self) -> None:
        # Background commands run in their own process groups and would outlive the chat.
        stop_background_tasks()
        if self._shell_run is not None:
            self._shell_run.stop.set()
        if self.is_generating:
            self._quit_requested = True
            self.action_stop_generation()
        else:
            self.exit()

    def action_toggle_tool_output(self) -> None:
        """Show every tool entry's full output, or fold them all back to their titles."""
        self._tool_output_expanded = not self._tool_output_expanded
        for entry in self.query(ToolCallEntry):
            entry.set_expanded(self._tool_output_expanded)
        # Focus stays where it was; a transcript following the reply keeps following it.
        self.call_after_refresh(self._scroll_to_bottom, output=False)

    def action_stop_generation(self) -> None:
        self._hide_autocomplete()
        task = self._summary_task
        if task is not None and not task.done():
            self._learn_hint("stop")
            self._summary_stopped = True
            self._queue_paused = True
            task.cancel()
            self._update_status()
            return
        if self._find_open():
            # Focus left the find bar (a click or Tab): Esc still closes it first.
            self.query_one(FindBar).close()
            return
        if (run := self._shell_run) is not None:
            run.stop.set()
            self._update_status()
            return
        turn = self._turn
        if turn is None:
            # Idle: Esc is the only way to stop commands the model left running.
            if stopped := stop_background_tasks():
                plural = "s" if stopped > 1 else ""
                self.notify(f"Stopped {stopped} background command{plural}")
            return
        if turn.stop_requested:
            return
        self._learn_hint("stop")
        stop_background_tasks()
        self._queue_paused = True
        if turn.finalizing:
            # The reply has ended. Pause follow-up work without cancelling
            # the pending snapshot and save or relabelling the reply as stopped.
            self._update_status()
            return
        turn.stop_requested = True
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
        bubble = self._display_queued(self._next_queue_id, shown)
        self._queue.append(QueuedPrompt(self._next_queue_id, text, bubble, typed or text, images))
        self._update_status()
        self._scroll_to_bottom()

    def _clear_queue(self) -> None:
        for prompt in self._queue:
            if prompt.bubble is not None:
                prompt.bubble.remove()
        self._queue.clear()
        self._queue_paused = False

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        commands = {
            "change-model": "/model",
            "welcome-model": "/model",
            "open-sessions": "/sessions",
            "welcome-sessions": "/sessions",
            "new-chat": "/new",
            "welcome-help": "/help",
            "review-context": "/context",
            "review-diff": "/diff",
            "review-plan": "/plan",
        }
        if button_id == "chat-details":
            event.stop()
            self.action_show_details()
        elif button_id == "toggle-pane":
            event.stop()
            self.action_toggle_pane()
            self._focus_default_target()
        elif button_id == "review-output":
            event.stop()
            self.action_toggle_tool_output()
            self._focus_default_target()
        elif button_id == "review-failure":
            event.stop()
            self.action_jump_failure(-1)
        elif button_id == "follow-output":
            event.stop()
            self.action_follow_output()
            self._focus_default_target()
        elif button_id == "dismiss-tip":
            event.stop()
            hint = self._next_hint()
            if hint is not None:
                self._learn_hint(hint)
            self._focus_default_target()
        elif button_id in commands:
            event.stop()
            self._start_job(self._dispatch_command(commands[button_id]))
            self._focus_default_target()
        elif button_id == "send-message":
            event.stop()
            self.action_submit()
            self._focus_default_target()
        elif button_id == "stop-reply":
            event.stop()
            self.action_stop_generation()
        elif button_id == "resume-queue":
            event.stop()
            self._queue_paused = False
            await self._dispatch_queued()
        elif button_id.startswith("remove-image-"):
            event.stop()
            await self._remove_attachment(int(button_id.removeprefix("remove-image-")))
        elif button_id.startswith("cancel-queued-"):
            event.stop()
            prompt_id = int(button_id.removeprefix("cancel-queued-"))
            for prompt in self._queue:
                if prompt.id == prompt_id:
                    self._queue.remove(prompt)
                    if prompt.bubble is not None:
                        await prompt.bubble.remove()
                    break
            self._update_status()

    async def _dispatch_queued(self) -> None:
        if (
            self.is_generating
            or self._shell_run is not None
            or self._queue_paused
            or not self._queue
        ):
            return
        prompt = self._queue[0]
        if prompt.images and await self._lacks_vision(self._model):
            if self._queue and self._queue[0] is prompt and not self._queue_paused:
                self._queue_paused = True
                await self._show_note(
                    f"Queue paused: {self._model} does not list the vision capability, so the "
                    "queued message with images was not sent. Cancel it, then resume the queue."
                )
            return
        if (
            self.is_generating
            or self._queue_paused
            or not self._queue
            or self._queue[0] is not prompt
        ):
            return
        self._queue.popleft()
        self._start_turn(prompt.text, prompt.images)
        if prompt.bubble is not None:
            await prompt.bubble.remove()

    def _new_turn_record(self, model: str) -> dict[str, Any]:
        record: dict[str, Any] = {"role": "assistant", "content": ""}
        # Compacted replies count too: a summary may have replaced every labelled one.
        archived = (m for r in self._session.compactions for m in r["messages"])
        if any("model" in msg for msg in [*self._history, *archived]):
            record["model"] = model
        return record

    def _start_turn(self, text: str, images: tuple[ImageAttachment, ...] = ()) -> None:
        if self.is_generating or self._shell_run is not None:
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
        if enabled:
            self._tool_timer.resume()
        else:
            self._tool_timer.pause()

    def _tick_tool(self) -> None:
        if (run := self._shell_run) is not None:
            self._tick_entry(run.entry, run.tail)
            return
        turn = self._turn
        if turn is None:
            return
        for preparing in turn.preparing:
            if preparing.state == "preparing":
                preparing.follow_arguments()
        if turn.tool_entry is not None:
            self._tick_entry(turn.tool_entry, turn.tool_output)

    def _tick_entry(self, entry: ToolCallEntry, output: ToolOutputTail | None) -> None:
        """Show a running command's new output and elapsed time."""
        if entry.state != "running":
            return
        if output is not None and (text := output.take()) is not None:
            full, cut = output.full()
            entry.show_output(text, full, cut=cut)
        else:
            entry.follow_live_output()
            self._scroll_to_bottom()
        seconds = entry.elapsed()
        if seconds != self._tool_seconds:
            self._tool_seconds = seconds
            entry.refresh_title()
            # Avoid rebuilding the pane or walking history on every tick.
            if isinstance(entry, ShellCommandEntry):
                if self._shell_run is not None and not self._shell_run.stop.is_set():
                    self.query_one("#activity-label", Label).update(
                        f"Running {entry.command}… {seconds}s · Esc stops"
                    )
            elif self._turn and not self._turn.stop_requested and not self._active_approval:
                self.query_one("#activity-label", Label).update(
                    f"Running {entry.tool_name}… {seconds}s"
                )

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
        self, turn: ChatTurn, call: dict[str, str], entry: ToolCallEntry | None = None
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
        turn.tool_entry = entry
        self._scroll_to_bottom()
        from drove.agent_loop import AgentLoop

        async def authorize() -> bool:
            allowed = await self._tool_allowed(call["name"], call["arguments"])
            if turn.stop_requested:
                raise asyncio.CancelledError
            return allowed

        async def run() -> str:
            await self._await_snapshot(turn)
            if turn.stop_requested:
                raise asyncio.CancelledError
            turn.tool_output = ToolOutputTail()
            entry.start()
            turn.tool_count += 1
            turn.may_change_files |= call["name"] in {*WRITE_TOOLS, "shell_execute"}
            self._tool_seconds = 0
            self._tool_clock(True)
            self._update_status()
            return await self._run_tool(turn, call["name"], call["arguments"])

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
            turn.record.setdefault("tool_runs", []).append(entry.run_record())
            if turn.tool_output is not None:
                turn.tool_output.close()
            turn.tool_entry = turn.tool_output = None
            self._tool_clock(False)
            self._update_status()

    async def _run_tool(self, turn: ChatTurn, name: str, arguments: str) -> str:
        import drove.tui as _tui
        from drove.agent_loop import AgentLoop

        grant, self._call_grant = self._call_grant, None
        active_model = turn.model or self._model
        stop = threading.Event()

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
            track=lambda task: setattr(turn, "tool_task", task),
            on_output=turn.tool_output.append if turn.tool_output is not None else None,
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
        self._allow_all = False
        self._call_grant = None

    def _apply_permissions(self, result: tuple[frozenset[Grant], bool] | None) -> None:
        if result is not None:
            self._conversation_rules, self._allow_all = result
            self._update_status()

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
        )

    def _skill_roots(self) -> tuple[Path, ...]:
        """Directories of the skills listed to the model in this run."""
        if self._project is None:
            return ()
        skills = self._project.skills(include_project=self._project_choice is True)
        return tuple(dict.fromkeys(skill.directory for skill in skills))

    async def _tool_allowed(self, name: str, arguments: str) -> bool:
        decision = decide(name, arguments, self._policy_context())
        diff = (
            self._turn.tool_entry.diff
            if self._turn is not None and self._turn.tool_entry is not None
            else None
        )
        allowed = not decision.prompt or await self._confirm(name, arguments, decision, diff=diff)
        self._call_grant = decision.grant if allowed and not self._allow_all else None
        return allowed

    def _dismiss_approval_sync(self, approval: InlineToolApproval | None = None) -> None:
        target = approval or self._active_approval
        self._active_approval = None
        self._approval_future = None
        self._hide_prompt_slot()
        if target is not None and target.is_mounted and not target._pruning:
            self._approval_removing = target.remove()

    async def _settle_approval_removal(self) -> None:
        self._dismiss_approval_sync()
        removing, self._approval_removing = self._approval_removing, None
        if removing is not None:
            try:
                await asyncio.shield(removing)
            except Exception:
                pass

    async def _ask_approval(self, approval: InlineToolApproval) -> str | None:
        """Mount *approval* inline above the composer while keeping the transcript visible."""
        import drove.tui as _tui

        slot = self.query_one("#approval-slot", Vertical)
        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        approval.attach_future(future)
        self._active_approval = approval
        self._approval_future = future
        await slot.mount(approval)
        slot.add_class("visible")
        self._update_status()
        self._scroll_to_bottom()
        if self._turn is not None and self._turn_ran_long(self._turn, float(_tui.time.monotonic())):
            self._notify("approval")
        try:
            return await future
        finally:
            self._dismiss_approval_sync(approval)
            try:
                await self._settle_approval_removal()
                if self.is_running and self.screen is self.screen_stack[0]:
                    self.query_one("#user-input", ChatInput).focus(scroll_visible=False)
                self._update_status()
            except NoMatches:
                pass

    async def _confirm(
        self,
        name: str,
        arguments: str,
        decision: Decision,
        *,
        diff: tuple[str, str] | None = None,
    ) -> bool:
        if self._skip_permissions:
            return True
        grant = decision.grant if decision.scoped_choices else None
        if diff is None and name == "write_file":
            diff = await asyncio.to_thread(compute_write_diff, arguments, self._cwd)
        elif diff is None and name == "edit_file":
            diff = await asyncio.to_thread(compute_edit_diff, arguments, self._cwd)
        approval = InlineToolApproval(
            name,
            arguments,
            reason=decision.reason,
            destination=(
                f"{self._short_cwd()} · output to "
                f"{'remote' if self._remote_endpoint else 'local'} model"
            ),
            scope=grant.describe() if grant is not None else "",
            per_call=grant is None,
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
        policy = self._policy_context()
        allowed = policy.allow_all or any(
            g.tool == "fetch_url" and g.origin == origin and (not internal or g.internal)
            for g in policy.grants
        )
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
            await self._display_item(self._message_type("user", shown, timestamp=datetime.now()))
            self._scroll_to_bottom(force=True)
            from drove.agent_loop import AgentLoop

            entries: dict[int, ToolCallEntry] = {}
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
                turn.bubble = self._message_type(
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
                    nonlocal req_first, req_chunks, timings, t_first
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
                        timings = event["timings"]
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
                    turn.bubble.add_class("has-tools")
                    if not turn.record.get("content") and not turn.record.get("thinking"):
                        turn.bubble.add_class("tool-only")
                    had_tool_calls = True
                    for index in sorted(tool_calls):
                        if (entry := entries.get(index)) is not None:
                            self._order_tool(turn.bubble, entry)
                            entry.ready()
                    self._update_status()
                return tool_calls

            async def execute(index: int, call: dict[str, str]) -> tuple[str, str]:
                entry = entries.get(index)
                result = await self._run_tool_call(turn, call, entry)
                self._scroll_to_bottom()
                return result, entry.state if entry else "done"

            async def advance() -> None:
                self._drop_preparing(turn)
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

            try:
                await AgentLoop.drive_turn(
                    turn,
                    reply=reply,
                    commit=lambda: self._commit_draft(turn),
                    execute=execute,
                    advance=advance,
                    stopped=lambda: turn.stop_requested,
                    finished=lambda: stop_reason != "end_turn",
                )
                successful = True
            finally:
                self._drop_preparing(turn)
        except asyncio.CancelledError:
            turn.stop_requested = True
        except Exception as error:
            self._queue_paused = True
            await self._display_item(
                self._message_type("error", _chat_error(error, self._endpoint))
            )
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
                    turn.bubble = self._message_type(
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
                await self._display_item(
                    self._message_type("error", f"Could not save the session: {error}")
                )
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
                        self._notify("done" if successful else "failed")
                    try:
                        self._update_status()
                        self._focus_default_target()
                    except NoMatches:
                        pass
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
        outcome, style = {
            "Ended": ("✓ Finished", "$text-success"),
            "Failed": ("✗ Failed", "$text-error"),
            "Stopped": ("⊘ Stopped", "$text-warning"),
            "Max tokens": ("⊘ Max tokens", "$text-warning"),
            "Refused": ("✗ Refused", "$text-error"),
        }.get(self._last_reply_outcome, (self._last_reply_outcome, "$text-muted"))
        parts = [f"{datetime.now():%H:%M:%S}", format_duration(duration)]
        if turn.tool_count:
            parts.append(f"{turn.tool_count} tool{'s' if turn.tool_count != 1 else ''}")
        text = Content(outcome).stylize("bold " + style) + Content("  " + " · ".join(parts))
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

    def _add_summary(self, bubble: Message, text: Content) -> Label:
        summary = Label(text, markup=False, classes="turn-summary")
        bubble.mount(summary)
        return summary

    def _summary_active(self, summary: Label) -> bool:
        return summary.is_attached

    async def _update_file_count(self, base: str, summary: Label, text: Content) -> None:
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
        summary.update(text + Content(f" · {count} file{'s' if count != 1 else ''} changed"))
        self._update_pane()
        self._refresh_details()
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
            request_options=self._chat_request_options(active_model),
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
            name="Generating title…" if title else COMPACTING,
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
                await self._display_item(self._message_type("error", reason))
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

    _HINTS: dict[ChatHint, str] = {
        "send": "Enter sends your message.",
        "newline": "Shift+Enter adds a new line.",
        "commands": "Type / to explore commands.",
        "details": "Info keeps model, connection, and reply details out of your way.",
        "stop": "Esc stops the current reply; your partial text is saved.",
    }

    def _next_hint(self) -> ChatHint | None:
        if (
            self._active_approval is not None
            or self._project_prompt is not None
            or self._update_prompt is not None
        ):
            # The open question owns Enter and Esc (Esc denies or skips), and its buttons
            # name their keys: a tip about sending or stopping would mislead.
            return None
        if self.is_generating and "stop" not in self._completed_hints:
            return "stop"
        return next(
            (key for key in self._HINTS if key != "stop" and key not in self._completed_hints), None
        )

    def _update_guidance(self) -> None:
        try:
            ac = self.query_one("#autocomplete", OptionList)
        except NoMatches:
            return
        actions = self.query_one("#review-actions")
        actions.remove_class("visible")
        if ac.has_class("visible"):
            # While the menu is open, Enter and Tab act on it: name its keys, not a tip.
            legend = AUTOCOMPLETE_KEYS[self._autocomplete_mode]
            self.query_one("#guidance").display = True
            self.query_one("#guidance-label", Label).update(legend)
            self.query_one("#dismiss-tip").display = False
            return
        self.query_one("#dismiss-tip").display = True
        hint = self._next_hint()
        if (
            hint is None
            and self.has_class("pane-on")
            and self._has_turns()
            and not self.is_generating
            and self._shell_run is None
            and not self._active_approval
        ):
            actions.add_class("visible")
            self.query_one("#review-plan").display = bool(session_plan(self._session))
            self.query_one("#review-diff").display = self._snapshot_off_reason() is None
            self.query_one("#review-failure").display = bool(self.query(".tool-call.-failed"))
        self.query_one("#guidance").display = hint is not None
        self.query_one("#guidance-label", Label).update(self._HINTS[hint] if hint else "")

    def _learn_hint(self, hint: ChatHint) -> None:
        if hint in self._completed_hints:
            return
        self._completed_hints.add(hint)
        self._save_hint_progress()
        self._update_guidance()

    def _warn(self, text: str) -> None:
        """Toast a warning and keep it for Info, so it outlives the toast."""
        self._warnings.append(f"{datetime.now():%H:%M} {text}")
        self.notify(text, severity="warning")
        self._update_pane()
        self._refresh_details()

    def _refresh_details(self) -> None:
        """Redraw an open Info dialog; safe before the first screen is mounted."""
        if self.screen_stack and isinstance(self.screen, ChatDetails):
            self.screen.refresh_details()

    def _save_hint_progress(self) -> None:
        if self._config_path is None:
            return
        try:
            save_tui_completed_hints(list(self._completed_hints), self._config_path)
        except OSError, ValueError:
            if not self._hint_save_failed:
                self._warn("Tip progress could not be saved; remembered for this run only.")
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

    def _stats_text(self) -> Content:
        state = self._pane_state()
        distance = Content(state.distance)
        if state.warning or state.compact_status:
            distance = distance.stylize("$text-warning")
        lines: list[str | Content] = [
            Content(state.title or "New conversation").stylize("bold"),
            Content(state.location).stylize("$text-muted"),
            Content("\n") + state.metrics(),
            state.token_cost(),
            Content("\n") + heading("Context"),
            state.usage(),
            state.bar().stylize(Style.from_meta({"context_bar_percent": False})),
            state.setting(),
            distance,
            Content("\n") + heading("Last request"),
            state.reply(),
        ]
        if state.plan:
            lines.extend([Content("\n") + state.plan_heading(), state.plan_items()])
        if state.tool_stats.calls:
            lines.extend([Content("\n") + state.tools_heading(), state.tools()])
        lines.extend(
            [
                Content("\n") + state.session_heading(),
                state.counts(),
                Content(self._generation_coverage()).stylize("$text-muted"),
                Content("\n") + heading("Workspace"),
                state.model,
                state.reasoning,
                state.workspace(),
                Content("/context for summary details").stylize("$text-muted"),
            ]
        )
        return Content("\n").join(filter(None, lines))

    def _open_plan_dialog(self) -> None:
        self._open_dialog(
            ChatDetails(
                self._plan_details,
                title="Plan",
                classes="plan-details",
                plan_view=True,
                plan_mode=lambda: self._plan_mode,
            ),
            lambda _: self._focus_default_target(),
        )

    def on_side_pane_open_plan(self, event: SidePane.OpenPlan) -> None:
        event.stop()
        self._open_plan_dialog()

    def _plan_details(self) -> Content:
        plan = session_plan(self._session)
        mode_line = (
            Content("Plan mode: on (read-only)  ·  /plan off to allow edits").stylize(
                "$text-warning"
            )
            if self._plan_mode
            else Content("Plan mode: off  ·  /plan on for read-only planning").stylize(
                "$text-muted"
            )
        )
        if not plan:
            return Content("\n").join(
                [
                    Content("No active plan yet.").stylize("bold"),
                    Content(
                        "The model creates and updates a plan with todo_write during a"
                        " conversation."
                    ).stylize("$text-muted"),
                    Content(""),
                    mode_line,
                ]
            )
        done = sum(1 for item in plan if item.status == "completed")
        active = sum(1 for item in plan if item.status == "in_progress")
        pending = len(plan) - done - active
        fraction = done / len(plan)
        bar = Content(gauge_bar(fraction, 20)).stylize(
            "$text-success" if done == len(plan) else "$text-primary"
        ) + Content(f"  {fraction:.0%}").stylize("bold")
        parts = [f"{done}/{len(plan)} completed"]
        if active:
            parts.append(f"{active} in progress")
        if pending:
            parts.append(f"{pending} pending")
        summary = Content("  ·  ".join(parts)).stylize(
            "bold $text-success" if done == len(plan) else "$text-muted"
        )
        glyphs = {
            "completed": ("✓", "$text-success", "$text-muted"),
            "in_progress": ("▸", "bold $text-primary", "bold $foreground"),
            "pending": ("○", "$text-muted", "$foreground"),
        }
        num_width = len(str(len(plan)))
        indent = " " * (num_width + 4)
        rows: list[Content] = [bar, summary, mode_line, Content("")]
        for index, item in enumerate(plan, start=1):
            glyph, glyph_style, text_style = glyphs.get(
                item.status, ("○", "$text-muted", "$foreground")
            )
            num = f"{index:>{num_width}}. "
            item_lines = item.content.splitlines() or [""]
            rendered = (
                Content(f"{glyph} ").stylize(glyph_style)
                + Content(num).stylize("$text-muted")
                + Content(item_lines[0]).stylize(text_style)
            )
            for extra in item_lines[1:]:
                rendered += Content(f"\n{indent}{extra}").stylize(text_style)
            rows.append(rendered)
            if index < len(plan):
                rows.append(Content(""))
        return Content("\n").join(rows)

    def _context_details(self) -> Content:
        state = self._pane_state()
        gauge = Content(state.gauge()).stylize(Style.from_meta({"context_bar_percent": True}))
        lines: list[str | Content] = [gauge, state.context_lines(), state.distance]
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
        return Content("\n").join(filter(None, lines))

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
            f"Accept edits: {'on (workspace)' if self._accept_edits else 'off'}",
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

    def _update_context_meter(self) -> None:
        meter = self.query_one("#ctx-meter", Label)
        used = self._context_shown()
        total = self._context_length
        approx = "~" if self._context_is_estimate() else ""
        note = (
            (
                " · estimated on resume"
                if self._resumed_estimate
                else " · estimated after compaction"
            )
            if approx
            else ""
        )
        meter.set_class(used is not None, "visible")
        if used is None:
            meter.set_class(False, "warn")
            return
        if total is None:
            meter.update(f"ctx {approx}{_compact_tokens(used)}")
            meter.tooltip = f"{approx}{used:,} tokens in context · context size unknown{note}"
            meter.set_class(False, "warn")
            return
        fraction = used / total
        threshold = self._auto_compact_threshold if self._auto_compact else None
        limit = _format_threshold(threshold) if threshold is not None else "off"
        meter.update(f"ctx {approx}{fraction:.0%} / {limit}")
        meter.tooltip = f"{approx}{used:,} / {total:,} tokens{note}"
        meter.set_class(near_threshold(fraction, threshold), "warn")

    def _update_status(self) -> None:
        try:
            brand = self.query_one("#brand", Label)
        except NoMatches:
            return
        # When the full brand would be cut off, drop the "drove" prefix and the provider
        # path before truncating the model name itself.
        full = f"drove · {self._model}"
        summary = self._reasoning_summary()
        if summary:
            full += f" · {summary}"
        room = brand.content_size.width
        self.set_class(room > 0 and cell_len(full) > room, "compact")
        brand.update(self._brand_content())
        brand.tooltip = self._brand_tooltip()
        for meta in self.query("#welcome-meta"):
            assert isinstance(meta, Label)
            meta.update(f"{self._model}  ·  {self._short_cwd()}")

        self.query_one("#conversation").set_class(
            not any(msg["role"] != "system" for msg in self._history)
            and not self.query_one("#messages").children,
            "empty",
        )
        activity, parts = self._status_parts()
        self.query_one("#activity-label", Label).update(activity)
        if self._activity_timer is not None:
            if self._activity_phase is None:
                self._activity_timer.pause()
            else:
                self._activity_timer.resume()
        self._update_activity_meta()
        self.query_one("#resume-queue", Button).set_class(
            bool(self._queue) and not self.is_generating, "visible"
        )
        self.query_one("#status-label", Label).update("  ·  ".join(parts))
        scrolled_back = self.query_one(Transcript).scrolled_back
        self.query_one("#follow-output").set_class(scrolled_back, "visible")
        self.query_one("#status-bar").set_class(bool(activity or parts or scrolled_back), "visible")
        strip = self.query_one("#session-strip")
        strip.set_class(self._has_turns() or bool(self._session.name), "visible")
        if not self.has_class("pane-on"):
            self.query_one("#session-title", Label).update(self._session.title)
            speed = self._format_speed()
            gen = self._session.generation
            rate = Content("")
            if gen.cost_display is not None:
                rate += Content(gen.cost_display + "  ").stylize("$text-accent")
            rate += Content(gen.display).stylize("$text-success")
            if speed:
                rate += Content("  " + speed).stylize("$text-primary")
            if not self.has_class("wide"):
                rate += Content("  F2").stylize("$text-muted")
            self.query_one("#session-rate", Label).update(rate)
        self._update_context_meter()
        self._refresh_details()
        self._update_pane()
        self._update_guidance()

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
        entry = self._turn.tool_entry if self._turn is not None else None
        if entry is not None and entry.state == "running":
            activity = f"Running {entry.tool_name}… {entry.elapsed()}s"
        if (run := self._shell_run) is not None and run.entry.state == "running":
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
        if self._allow_all:
            parts.append("Allow all tools · this conversation")
        elif self._accept_edits and not self._skip_permissions:
            parts.append("Accept edits · workspace")
        if self._shell_context:
            count = len(self._shell_context)
            plural = "" if count == 1 else "s"
            parts.append(f"{count} command output{plural} go with your next message")
        if self._queue:
            paused = " (paused)" if self._queue_paused else ""
            parts.append(f"{len(self._queue)} queued{paused}")
        if (
            self._turn is not None
            and self._turn.stop_requested
            and self._turn.tool_task is not None
        ):
            parts.append("Stopping: waiting for running tool")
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

    def _advance_pulse(self, turn: ChatTurn, now: float, *, quiet: int, from_tick: bool) -> str:
        """Advance the spinner by at most one frame per interval; freeze on stall."""
        if self.animation_level == "none":
            return PULSE_FRAMES[0]
        min_gap = PULSE_INTERVAL_SECONDS * 0.85 if from_tick else PULSE_INTERVAL_SECONDS
        if turn.phase in {"waiting", "waiting_after_tool"}:
            turn.pulse_seen = turn.pulse
            if quiet < QUIET_AFTER_SECONDS:
                if turn.pulse_advanced_at is None:
                    turn.pulse_advanced_at = now
                elif now - turn.pulse_advanced_at >= min_gap:
                    turn.pulse_frame += 1
                    turn.pulse_advanced_at = now
        elif turn.pulse > turn.pulse_seen:
            if turn.pulse_advanced_at is None:
                turn.pulse_advanced_at = now
                turn.pulse_seen = turn.pulse
            elif now - turn.pulse_advanced_at >= min_gap:
                turn.pulse_frame += 1
                turn.pulse_seen = turn.pulse
                turn.pulse_advanced_at = now
        return PULSE_FRAMES[turn.pulse_frame % len(PULSE_FRAMES)]

    def _tick_activity_meta(self) -> None:
        self._refresh_activity_meta(from_tick=True)

    def _update_activity_meta(self) -> None:
        """Pulse glyph and elapsed seconds beside the turn's phase; empty otherwise."""
        self._refresh_activity_meta(from_tick=False)

    def _refresh_activity_meta(self, *, from_tick: bool) -> None:
        try:
            pulse = self.query_one("#activity-pulse", Label)
            elapsed = self.query_one("#activity-elapsed", Label)
        except NoMatches:
            return
        turn = self._activity_phase
        glyph = text = ""
        show_phase = True
        if turn is not None and turn is self._turn:
            now = time.monotonic()
            text = f"{int(now - turn.created_at)}s"
            quiet = int(now - turn.last_event_at) if turn.last_event_at is not None else 0
            glyph = self._advance_pulse(turn, now, quiet=quiet, from_tick=from_tick)
            if turn.last_event_at is not None and quiet >= QUIET_AFTER_SECONDS:
                # A stalled stream must not look busy: say how long nothing arrived.
                text += f" · no data {quiet}s"
                # Keep both the stall duration and the jump button readable.
                show_phase = not (
                    self.has_class("narrow") and self.query_one(Transcript).scrolled_back
                )
        self.query_one("#activity-label").display = show_phase
        if str(pulse.render()) != glyph:
            pulse.update(glyph, layout=False)  # Fixed-width cell, one line on every frame.
        if str(elapsed.render()) != text:
            elapsed.update(text)
        pulse.display = bool(glyph)
        elapsed.display = bool(text)

    def _scroll_to_bottom(self, force: bool = False, output: bool = True) -> None:
        """Keep a following transcript at the end; *output* marks newly appended content."""
        container = self.query_one(Transcript)
        if force or (not container.is_anchored and container.scroll_y >= container.max_scroll_y):
            container.follow()
        if output:
            container.note_output()
