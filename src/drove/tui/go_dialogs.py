"""Dialog data for the Go frontend. Commands keep their existing result types.

The terminal receives display values and identifiers, never the session objects
or permission grants it can select.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from drove.model_picker import ModelPicker, model_label
from drove.permissions import Permissions, PermissionsModal, make_rule, parse_access
from drove.sessions import Session, delete_session, save_session, validate_session_name
from drove.tui.approval import InlineToolApproval, ProjectContextPrompt, UpdatePrompt
from drove.tui.modals import (
    ChatDetails,
    DetailsBody,
    DiffViewer,
    HistorySearch,
    LegacySessionConfirmation,
    RenameSession,
    SessionPicker,
    ThemePicker,
    _short_dir,
)
from drove.tui.previews import approval_body, approval_title, shell_details, visible


def _button(key: str, action: str, label: str) -> dict[str, str]:
    return {"ID": action, "Label": f"{key}·{label}", "Key": key}


def _tool_request(prompt: InlineToolApproval) -> dict[str, Any]:
    name, arguments, diff = prompt._tool_name, prompt._arguments, prompt._diff
    detail = prompt._destination
    if detail and name == "shell_execute" and not prompt._shell:
        detail += " · " + shell_details(arguments).removeprefix("foreground · ")
    about = [detail, *prompt._reason.splitlines()]
    if prompt._shell == "shell":
        rows = [_button("y", "allow-session", "allow this shell")]
    else:
        rows = [_button("y", "allow-once", "allow")]
    rows.append(_button("n", "deny-once", "deny"))
    if prompt._shell == "either":
        about.append("“This shell” allows every request until that shell closes.")
        rows.append(_button("s", "allow-session", "this shell"))
    if not prompt._per_call:
        if prompt._scope:
            about.append(f"Session and always cover {prompt._scope}.")
        rows.extend(
            [_button("s", "allow-session", "session"), _button("a", "allow-always", "always")]
        )
    if prompt._allow_all:
        rows.append(_button("g", "allow-all", "all"))
    # The client dims everything above the first blank line, so keep that part solid.
    facts = "\n".join(visible(line).replace("\n", " ") for line in about if line.strip())
    body = approval_body(name, arguments, diff=diff[1] if diff else None)
    return {
        "Kind": "approval",
        "Title": "⚡ " + approval_title(name, arguments, diff_stat=diff[0] if diff else None),
        "Body": f"{facts}\n\n{body}" if facts and body else facts or body,
        "Rows": rows,
        "Inline": True,
    }


def _session_row(screen: SessionPicker, key: str, session: Session) -> dict[str, Any]:
    active = session.model == screen._current_model
    model = ("● " if active else "") + session.model.rsplit("/", 1)[-1]
    date = session.updated_at[:16].replace("T", " ")
    return {
        "ID": key,
        "Label": session.title + (" [legacy]" if session.endpoint is None else ""),
        "Detail": f"{date}  ·  {model}  ·  {session.message_count} turns",
        "Group": _short_dir(session.cwd),
        "Key": session.name or "",
        "Search": "\n".join(
            [session.derived_title, session.model, session.cwd or "", session.updated_at]
        ),
        "Selected": session.cwd is None or session.cwd == screen._cwd,
        "Disabled": active and session.id == screen._active_session_id,
    }


def _permissions(screen: PermissionsModal) -> dict[str, Any]:
    return {
        "Kind": "permissions",
        "Title": "Permissions · this conversation",
        "Body": (
            "--dangerously-skip-permissions is on, so no tool asks."
            if screen._skip
            else "The closest setting wins: rule, tool, category, then Allow all."
        ),
        "Settings": screen.settings(),
        "Rows": [
            {
                "ID": str(i),
                "Label": screen._row(grant),
                "Key": grant.tool,
                "Group": grant.command or grant.directory or grant.origin or "",
                "Selected": grant.internal,
            }
            for i, grant in enumerate(screen.rules)
        ],
        "Value": "all" if screen._allow_all else "rules",
    }


def _parse_permissions(screen: PermissionsModal, values: list[str], save: bool) -> Permissions:
    """Resolve unchanged grants by ID and validate new rules using the shared policy."""
    if not values or values[0] not in {"all", "rules"}:
        raise ValueError("Invalid permission setting.")
    known = {str(i): grant for i, grant in enumerate(screen.rules)}
    grants = set()
    # A client that does not know these settings must not reset them.
    access = dict(screen.access)
    for raw in values[1:]:
        data = json.loads(raw)
        match data:
            case {"id": str(key)} if len(data) == 1 and key in known:
                grants.add(known[key])
            case {"access": chosen} if len(data) == 1:
                access = parse_access(chosen)
            case {"tool": str(tool), "scope": str(scope), "internal": bool(internal)}:
                grants.add(make_rule(tool, scope, screen._cwd, internal))
            case _:
                raise ValueError("Invalid permission rule.")
    return Permissions(frozenset(grants), values[0] == "all", access, save)


class DialogAdapter:
    """One prompt lifetime, identified by a unique token supplied by the controller."""

    def __init__(self, screen: Any, token: str):
        self.screen = screen
        self.token = token
        self.hint = ""
        self._closed = False
        self.on_rename: Callable[[], None] | None = None
        # Keep identifiers stable as the session picker deletes rows.
        self._sessions = (
            {str(i): s for i, s in enumerate(screen._sessions)}
            if isinstance(screen, SessionPicker)
            else {}
        )

    @property
    def data(self) -> dict[str, Any]:
        return {"ID": self.token, "Hint": self.hint, **self._describe()}

    def _describe(self) -> dict[str, Any]:
        s = self.screen
        if isinstance(s, ChatDetails):
            body = s._text()
            details: dict[str, Any] = {
                "Kind": "details",
                "Title": s.heading,
                "Body": body.text if isinstance(body, DetailsBody) else body,
            }
            if s.plan_view:
                details["PlanView"] = True
                if s.plan_mode is not None:
                    details["Value"] = "on" if s.plan_mode() else "off"
            if isinstance(body, DetailsBody) and body.context_bar_row is not None:
                details["ContextBarRow"] = body.context_bar_row
                details["ContextBarPercent"] = body.context_bar_percent
            return details
        if isinstance(s, DiffViewer):
            return {"Kind": "diff", "Title": s.title_text, "Body": s.diff}
        if isinstance(s, InlineToolApproval):
            return _tool_request(s)
        if isinstance(s, ProjectContextPrompt):
            size = f"{s._tokens / 1000:.1f}k" if s._tokens >= 1000 else str(s._tokens)
            return {
                "Kind": "project",
                "Inline": True,
                "Title": "Load project instructions?",
                "Body": f"{', '.join(s._labels)} · ~{size} tokens\n"
                "They are sent to the model as instructions. Load only folders you trust.",
                "Rows": [
                    _button("y", "load-once", "load"),
                    _button("n", "skip-once", "skip"),
                    _button("a", "load-always", "always here"),
                    _button("x", "skip-always", "never here"),
                ],
            }
        if isinstance(s, UpdatePrompt):
            info = s._info
            return {
                "Kind": "update",
                "Inline": True,
                "Title": f"Update available: drove {info.current_version} → {info.latest_version}",
                "Body": "Exit chat and run drove upgrade now?\n"
                "The local background service will restart if running.",
                "Rows": [
                    _button("y", "upgrade", "upgrade"),
                    _button("n", "later", "later"),
                    _button("x", "disable", "don't check"),
                ],
            }
        if isinstance(s, LegacySessionConfirmation):
            return {
                "Kind": "legacy",
                "Title": "Assign saved conversation",
                "Body": "This older conversation has no saved endpoint. Loading it assigns it to "
                f"{s._endpoint}. Future messages send its history to this endpoint.",
                "Rows": [_button("n", "cancel", "cancel"), _button("y", "assign", "assign")],
            }
        if isinstance(s, PermissionsModal):
            return _permissions(s)
        if isinstance(s, ModelPicker):
            return {
                "Kind": "model",
                "Title": (
                    "Switch model — continues this conversation"
                    if s._switching
                    else "Choose a model"
                ),
                "Value": s._current or "",
                "Rows": [
                    {
                        "ID": m.id,
                        "Label": m.id + (" · ● active" if m.id == s._current else ""),
                        "Detail": model_label(m).partition("\n")[2].strip(),
                        "Selected": m.id == s._preferred,
                    }
                    for m in s._models
                ],
            }
        if isinstance(s, SessionPicker):
            return {
                "Kind": "sessions",
                "Title": "Saved conversations — all models",
                "Value": s._cwd or "",
                "Rows": [_session_row(s, k, row) for k, row in self._sessions.items()],
            }
        if isinstance(s, ThemePicker):
            return {
                "Kind": "theme",
                "Title": "Theme",
                "Value": s._original,
                "Rows": [{"ID": t, "Label": t, "Selected": t == s._original} for t in s._themes],
            }
        if isinstance(s, HistorySearch):
            return {
                "Kind": "history",
                "Title": "Search sent messages",
                "Rows": [{"ID": str(i), "Label": e} for i, e in enumerate(s._entries)],
            }
        if isinstance(s, RenameSession):
            return {"Kind": "rename", "Title": "Rename conversation", "Value": s._initial}
        raise TypeError(f"Unknown Go chat dialog: {type(s).__name__}")

    async def _edit_session(
        self, screen: SessionPicker, kind: str, key: str, values: list[str]
    ) -> bool:
        target = self._sessions.get(key)
        directory = screen._sessions_dir
        if directory is None or target is None:
            return False
        if kind == "session-rename" and len(values) == 1:
            previous = target.name
            target.name = validate_session_name(values[0]) or None
            active = (target.id, target.model) == (
                screen._active_session_id,
                screen._current_model,
            )
            try:
                if active and screen.rename_active is not None:
                    screen.rename_active(target.name)
                else:
                    await asyncio.to_thread(save_session, directory, target, touch=False)
            except OSError, ValueError:
                target.name = previous
                self.hint = "Could not rename the conversation."
                return False
            screen.renamed[(target.model, target.id)] = target.name
            if self.on_rename is not None and target.name != previous:
                self.on_rename()
        elif kind == "session-delete":
            if target.id == screen._active_session_id and target.model == screen._current_model:
                self.hint = "Cannot delete the currently open conversation."
                return False
            try:
                await asyncio.to_thread(delete_session, directory, target)
            except OSError, ValueError:
                self.hint = "Could not delete the conversation."
                return False
            del self._sessions[key]
            return not self._sessions
        return False

    async def handle(self, action: dict[str, Any]) -> tuple[bool, Any]:
        """Return (closed, result). Ignore stale answers and unoffered choices."""
        if self._closed or action.get("ID") != self.token:
            return False, None
        kind = action.get("Kind")
        key = action.get("Value", "")
        values = action.get("Values")
        if values is None:
            values = []
        if (
            not isinstance(key, str)
            or not isinstance(values, list)
            or not all(isinstance(v, str) for v in values)
        ):
            return False, None
        screen = self.screen
        self.hint = ""
        try:
            if kind in ("session-rename", "session-delete") and isinstance(screen, SessionPicker):
                self._closed = await self._edit_session(screen, kind, key, values)
                return self._closed, None
            if kind != "answer":
                return False, None
            result: Any = None
            if not key:
                if isinstance(screen, LegacySessionConfirmation):
                    result = False
                elif isinstance(screen, InlineToolApproval):
                    result = "deny-once"
                elif isinstance(screen, ProjectContextPrompt):
                    result = "skip-once"
                elif isinstance(screen, UpdatePrompt):
                    result = "later"
            elif isinstance(screen, PermissionsModal) and key in {"apply", "save"}:
                result = _parse_permissions(screen, values, key == "save")
            elif isinstance(screen, RenameSession) and key == "rename" and len(values) == 1:
                result = validate_session_name(values[0])
            elif key not in {row["ID"] for row in self.data.get("Rows", [])}:
                return False, None
            elif isinstance(screen, ModelPicker):
                screen.start_new = screen._switching and values == ["new"]
                result = key
            elif isinstance(screen, SessionPicker):
                result = self._sessions[key]
            elif isinstance(screen, HistorySearch):
                result = screen._entries[int(key)]
            elif isinstance(screen, LegacySessionConfirmation):
                result = key == "assign"
            elif isinstance(screen, PermissionsModal):
                return False, None
            else:
                result = key
        except ValueError as exc:
            self.hint = str(exc)
            return False, None
        self._closed = True
        return True, result
