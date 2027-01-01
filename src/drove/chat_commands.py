"""Slash command rules shared by terminal chat and ACP."""

import math
from collections.abc import Container
from typing import Any

from drove.chat_extensions import CustomCommand, Skill, expand_command, skill_message
from drove.config import ReasoningEffort
from drove.project_context import ProjectContext

EFFORTS: tuple[ReasoningEffort, ...] = ("low", "medium", "high")
_PLAN_GLYPHS = {"completed": "✓", "in_progress": "▸", "pending": "○"}
_PLAN_USAGE = (
    "Use /plan to view the current plan, or /plan on or /plan off for read-only planning mode."
)

COMMANDS = {
    "/help": "Show commands and keyboard shortcuts",
    "/model": "Switch active model in-place (or Ctrl+N for new chat)",
    "/sessions": "Search and resume conversations across all models",
    "/permissions": "Choose which tools ask for approval, now or by default",
    "/context": "Inspect the context window, compaction threshold, and active summary",
    "/info": "Show connection, context, and last-reply details",
    "/new": "Start a new conversation",
    "/clear": "Clear current chat (starts new session)",
    "/continue": "Continue after a resume, cancelled or failed request, or pressing Esc",
    "/save": "Save session now (auto-saves after each reply)",
    "/compact": "/compact [tools] — summarise the conversation, or drop old tool output",
    "/autocompact": "/autocompact [on|off|THRESHOLD] — auto-compact near the context limit",
    "/effort": "/effort [low|medium|high|off] — reasoning effort for this model",
    "/thinking": "/thinking [on|off|show|fold|hide] — model thinking and how it shows",
    "/blocks": "/blocks [expand|collapse] — expand or collapse all chat blocks (existing and new)",
    "/rename": "/rename NAME — name this conversation",
    "/fork": "Continue in a copy of this conversation; the original stays as it was",
    "/export": "/export [md|html] [PATH] — write this conversation to a file",
    "/image": "/image PATH — attach an image · /image clear",
    "/theme": "/theme [name] — pick a theme with live preview, or set one",
    "/tips": "/tips [off] — restart guidance or hide all tips",
    "/title": "Generate a new conversation title with the active model",
    "/skills": "List skills the model can use",
    "/undo": "/undo [N] — restore files and rewind the last N messages",
    "/diff": "/diff [all] — file changes since your last message (or session start)",
    "/pane": "/pane [on|off] — side pane with the context gauge (F2; wide terminals)",
    "/plan": "/plan [on|off] — view the current plan, or turn read-only planning mode on/off",
}

# Short or familiar names for built-ins. An enabled custom command or skill with the
# same name wins over an alias, so adding one here never hides a user's own command.
ALIASES = {
    "/resume": "/sessions",
    "/history": "/sessions",
    "/h": "/help",
    "/?": "/help",
    "/m": "/model",
    "/models": "/model",
    "/status": "/info",
    "/perms": "/permissions",
    "/reset": "/clear",
    "/think": "/thinking",
    "/name": "/rename",
    "/branch": "/fork",
    "/img": "/image",
    "/attach": "/image",
    "/rewind": "/undo",
    "/changes": "/diff",
}


def _plan_mode_note(enabled: bool) -> str:
    if enabled:
        return (
            "Plan mode is on (read-only: write_file, edit_file, and shell_execute are"
            " blocked). Use /plan off when ready to implement."
        )
    return "Plan mode is off. Edits and shell commands follow normal tool permissions."


def _split_command(text: str) -> tuple[str, str]:
    """Split nonempty command text, keeping argument case and internal spacing."""
    parts = text.split(None, 1)
    return parts[0].lower(), parts[1].strip() if len(parts) > 1 else ""


def aliases_for(command: str) -> list[str]:
    """The aliases of built-in *command*, in table order."""
    return [alias for alias, target in ALIASES.items() if target == command]


def resolve_alias(text: str, custom: Container[str] = ()) -> str:
    """*text* with a leading built-in alias replaced by its command.

    Names in *custom* (enabled custom commands and skills) are left as typed.
    """
    parts = text.split(None, 1)
    if not parts:
        return text
    key = parts[0].lower()
    target = ALIASES.get(key)
    if target is None or key in custom:
        return text
    return f"{target} {parts[1]}" if len(parts) > 1 else target


def _parse_auto_compact_threshold(token: str) -> float | None:
    """Parse a fraction (0 < x <= 1) or percentage (0 < x% <= 100%)."""
    is_percent = token.endswith("%")
    raw = token[:-1] if is_percent else token
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    if is_percent:
        value = round(value / 100, 6)
    if not (0 < value <= 1):
        return None
    return value


def _parse_auto_compact_arg(arg: str) -> tuple[bool, float | None] | None:
    """Parse ``/autocompact`` arguments into ``(enabled, threshold)``.

    Returns None when there is nothing to set (no arguments) or the arguments are
    invalid. Setting a threshold always enables auto-compaction: ``/autocompact 80%``
    means "compact at 80%", not "remember 80% for later".
    """
    tokens = arg.lower().split()
    if len(tokens) == 1:
        token = tokens[0]
        if token == "on":
            return True, None
        if token == "off":
            return False, None
        threshold = _parse_auto_compact_threshold(token)
        return (True, threshold) if threshold is not None else None
    if len(tokens) == 2 and tokens[0] == "on":
        threshold = _parse_auto_compact_threshold(tokens[1])
        return (True, threshold) if threshold is not None else None
    return None


def _format_threshold(threshold: float) -> str:
    return f"{threshold * 100:g}%"


def candidates(
    project: ProjectContext | None, include_project: bool
) -> list[CustomCommand | Skill]:
    """User entries win over project entries, commands over skills at each level."""
    if project is None:
        return []
    items: list[CustomCommand | Skill] = [*project.user_commands, *project.user_skills]
    if include_project:
        items.extend(project.project_commands)
        items.extend(project.project_skills)
    return items


def custom_entries(
    project: ProjectContext | None, include_project: bool, *, reserved: Container[str] = COMMANDS
) -> dict[str, CustomCommand | Skill]:
    entries: dict[str, CustomCommand | Skill] = {}
    for item in candidates(project, include_project):
        key = f"/{item.name}"
        if key not in reserved:
            entries.setdefault(key, item)
    return entries


def custom_message(entry: CustomCommand | Skill, arguments: str) -> str:
    if isinstance(entry, Skill):
        return skill_message(entry, arguments)
    return expand_command(entry, arguments) or ""


def reasoning_options(effort: ReasoningEffort | None, thinking: bool) -> dict[str, Any]:
    # Sending an effort can turn thinking back on in llama-server.
    if not thinking:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {"reasoning_effort": effort} if effort else {}
