"""Terminal UI package for chatting with a running drove server."""

from __future__ import annotations

import time

import httpx

from drove.chat_models import fetch_context_length, fetch_model_loaded, fetch_models_async
from drove.file_mentions import list_files
from drove.sessions import save_session
from drove.tools import execute_tool, run_user_command
from drove.tui.app import ChatApp, ChatTurn, ShellRun
from drove.tui.approval import InlineToolApproval, ToolConfirmationModal, UpdatePrompt
from drove.tui.find import FindBar, FindInput, FindMatch, find_matches
from drove.tui.modals import (
    ChatDetails,
    CodePicker,
    HistorySearch,
    LegacySessionConfirmation,
    RenameSession,
    SessionPicker,
    ThemePicker,
)
from drove.tui.previews import (
    CONTEXT_METER_CELLS,
    CONTEXT_WARN_FRACTION,
    PERMISSIONS_OFF_CONTROLS_MIN_WIDTH,
    PERMISSIONS_OFF_FULL_MIN_WIDTH,
    PERMISSIONS_OFF_LABEL,
    PERMISSIONS_OFF_SHORT_LABEL,
    PERMISSIONS_OFF_TOOLTIP,
    TOOL_ARGUMENTS_PREVIEW,
    TOOL_DENIED,
    TOOL_OUTPUT_LINES,
    TOOL_OUTPUT_TAIL_CHARS,
    ToolOutputTail,
    _compact_tokens,
    _context_used,
    _markdown_parser,
    _preview_arguments,
    compute_write_diff,
    format_tool_body,
    format_tool_target,
    summarize_result,
)
from drove.tui.stream import _chat_error, _http_error, stream_chat_events
from drove.tui.styles import CSS
from drove.tui.widgets import (
    AttachmentChip,
    ChatInput,
    Message,
    QueuedMessage,
    QueuedPrompt,
    ShellCommandEntry,
    ToolCallEntry,
    Transcript,
)
from drove.update_check import check_for_update

__all__ = [
    "AttachmentChip",
    "CONTEXT_METER_CELLS",
    "CONTEXT_WARN_FRACTION",
    "CSS",
    "ChatApp",
    "ChatDetails",
    "ChatInput",
    "ChatTurn",
    "CodePicker",
    "HistorySearch",
    "FindBar",
    "FindInput",
    "FindMatch",
    "InlineToolApproval",
    "LegacySessionConfirmation",
    "Message",
    "PERMISSIONS_OFF_CONTROLS_MIN_WIDTH",
    "PERMISSIONS_OFF_FULL_MIN_WIDTH",
    "PERMISSIONS_OFF_LABEL",
    "PERMISSIONS_OFF_SHORT_LABEL",
    "PERMISSIONS_OFF_TOOLTIP",
    "QueuedMessage",
    "QueuedPrompt",
    "RenameSession",
    "SessionPicker",
    "ShellCommandEntry",
    "ShellRun",
    "TOOL_ARGUMENTS_PREVIEW",
    "TOOL_DENIED",
    "TOOL_OUTPUT_LINES",
    "TOOL_OUTPUT_TAIL_CHARS",
    "ThemePicker",
    "ToolCallEntry",
    "ToolConfirmationModal",
    "ToolOutputTail",
    "Transcript",
    "UpdatePrompt",
    "_chat_error",
    "_compact_tokens",
    "_context_used",
    "_http_error",
    "_markdown_parser",
    "_preview_arguments",
    "check_for_update",
    "compute_write_diff",
    "execute_tool",
    "fetch_context_length",
    "fetch_model_loaded",
    "fetch_models_async",
    "find_matches",
    "format_tool_body",
    "format_tool_target",
    "httpx",
    "list_files",
    "run_user_command",
    "save_session",
    "stream_chat_events",
    "summarize_result",
    "time",
]
