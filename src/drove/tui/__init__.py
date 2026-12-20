"""Chat controller and Go terminal transport package for drove chat."""

from __future__ import annotations

import time

import httpx

from drove.chat_models import fetch_context_length, fetch_model_loaded, fetch_models_async
from drove.file_mentions import list_files
from drove.sessions import save_session
from drove.tools import execute_tool, run_user_command
from drove.tui.app import ChatApp, ChatTurn, TerminalSize
from drove.tui.approval import InlineToolApproval
from drove.tui.go_client import GoChat
from drove.tui.modals import SessionPicker
from drove.tui.previews import (
    TOOL_DENIED,
    TOOL_OUTPUT_LINES,
    ToolOutputTail,
    _compact_tokens,
)
from drove.tui.stream import _http_error, stream_chat_events
from drove.tui.widgets import Message, ToolCallEntry
from drove.update_check import check_for_update

__all__ = [
    "ChatApp",
    "ChatTurn",
    "GoChat",
    "InlineToolApproval",
    "Message",
    "SessionPicker",
    "TOOL_DENIED",
    "TOOL_OUTPUT_LINES",
    "TerminalSize",
    "ToolCallEntry",
    "ToolOutputTail",
    "_compact_tokens",
    "_http_error",
    "check_for_update",
    "execute_tool",
    "fetch_context_length",
    "fetch_model_loaded",
    "fetch_models_async",
    "httpx",
    "list_files",
    "run_user_command",
    "save_session",
    "stream_chat_events",
    "time",
]
