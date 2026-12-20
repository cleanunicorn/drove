"""Slash commands advertised by a Drove ACP session."""

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from drove.chat_commands import (
    EFFORTS,
    _format_threshold,
    _parse_auto_compact_arg,
    custom_entries,
    custom_message,
    reasoning_options,
    resolve_alias,
)
from drove.chat_extensions import Skill, one_line, valid_name
from drove.config import (
    Config,
    save_chat_reasoning,
    set_config_value,
    user_commands_dir,
    user_instructions_path,
    user_skills_dir,
)
from drove.project_context import compose_system_prompt, discover_project_context
from drove.sessions import session_plan, validate_session_name
from drove.tui.previews import _context_used
from drove.tui.stream import _chat_error

if TYPE_CHECKING:
    from drove.acp import Conversation

# Names in availableCommands omit the slash. Keep the help text and input hints together.
_BUILTINS = {
    "help": ("List available Drove commands", ""),
    "info": ("Show session, model and context usage", ""),
    "compact": ("Summarise the conversation or drop older tool output", "[tools]"),
    "autocompact": ("Show or set automatic compaction", "[on|off|80%]"),
    "effort": ("Show or set the model's reasoning effort", "[low|medium|high|off]"),
    "thinking": ("Control model thinking or visibility in this client", "[on|off|show|hide]"),
    "skills": ("List skills or enable project skills and commands for this session", "[project]"),
    "save": ("Save the Drove session", ""),
    "rename": ("Name the saved Drove session", "NAME"),
    "permissions": ("Show tool permission mode and grant count", ""),
    "plan": ("View the current plan or set read-only planning mode", "[on|off]"),
}
_RESERVED = frozenset(f"/{name}" for name in _BUILTINS)


class SlashCommands:
    def __init__(self, chat: Conversation, config: Config) -> None:
        self.chat = chat
        self.agent = chat.agent
        self.run = self.agent.run
        self.reasoning = config.tui_reasoning.copy()
        self.show_thinking = True
        self.project = discover_project_context(
            self.run.cwd,
            user_instructions=user_instructions_path(chat.path),
            user_commands=user_commands_dir(chat.path),
            user_skills=user_skills_dir(chat.path),
            include_environment=config.chat_environment_context,
            include_coding_prompt=config.chat_coding_prompt,
            remembered=config.chat_project_context,
        )
        self.include_project = self.project.remembered == "always"
        self.entries = custom_entries(self.project, self.include_project, reserved=_RESERVED)

    def _has_turns(self) -> bool:
        return bool(self.agent.session.compactions) or any(
            msg.get("role") != "system" for msg in self.agent.history
        )

    def _sync_context(self, *, save: bool = True) -> None:
        skills = self.project.skills(include_project=self.include_project)
        roots = tuple(dict.fromkeys(skill.directory for skill in skills))
        self.agent.policy = replace(self.agent.policy, skill_roots=roots)
        if not self._has_turns():
            content = compose_system_prompt(
                self.agent.session.system_prompt,
                self.project.text(include_project=self.include_project),
            )
            updated = [{"role": "system", "content": content}] if content else []
            if updated != self.agent.history:
                self.agent.history = updated
                if save:
                    self.agent.save()

    async def advertise(self, *, save: bool = True) -> None:
        self._sync_context(save=save)
        commands: list[dict[str, Any]] = []
        for name, (description, hint) in _BUILTINS.items():
            commands.append(
                {
                    "name": name,
                    "description": description,
                    **({"input": {"hint": hint}} if hint else {}),
                }
            )
        for entry in self.entries.values():
            commands.append(
                {
                    "name": entry.name,
                    "description": one_line(entry.description) or entry.name,
                    "input": {"hint": "[arguments]"},
                }
            )
        await self.chat.update("available_commands_update", availableCommands=commands)

    def apply_reasoning(self) -> None:
        prefs = self.reasoning.get(self.run.model, {})
        self.agent.request_options = reasoning_options(
            prefs.get("effort"), prefs.get("thinking", True)
        )

    def _reasoning(self, name: str, arg: str) -> str:
        model = self.run.model
        prefs = self.reasoning.get(model, {})
        effort = prefs.get("effort")
        thinking = prefs.get("thinking", True)
        if arg:
            if name == "thinking" and arg in {"show", "hide"}:
                self.show_thinking = arg == "show"
            else:
                if name == "thinking" and arg in {"on", "off"}:
                    thinking = arg == "on"
                elif name == "effort" and arg in {"off", *EFFORTS}:
                    effort = next((e for e in EFFORTS if e == arg), None)
                else:
                    return f"Use /{name} {_BUILTINS[name][1]}."
                save_chat_reasoning(model, effort, thinking, self.chat.path)
                self.reasoning[model] = {"thinking": thinking}
                if effort:
                    self.reasoning[model]["effort"] = effort
                self.apply_reasoning()
        if name == "effort":
            note = " Thinking is off, so effort is inactive." if effort and not thinking else ""
            return f"Reasoning effort for {model} is {effort or 'off'}.{note}"
        display = "visible" if self.show_thinking else "hidden"
        return (
            f"Thinking is {'on' if thinking else 'off'} for {model}. Thought chunks are {display}."
        )

    def _auto(self, arg: str = "") -> str:
        if arg:
            parsed = _parse_auto_compact_arg(arg)
            if parsed is None:
                return "Use /autocompact on, off, or a threshold such as 0.8 or 80%."
            enabled, threshold = parsed
            if threshold is not None:
                set_config_value("tui_auto_compact_threshold", threshold, self.chat.path)
                self.run.auto_compact_threshold = threshold
            set_config_value("tui_auto_compact", enabled, self.chat.path)
            self.run.auto_compact = enabled
        pct = _format_threshold(self.run.auto_compact_threshold)
        state = f"on at {pct}" if self.run.auto_compact else f"off (threshold {pct})"
        return f"Auto-compaction is {state}."

    async def compact(self, tools: bool = False) -> str:
        cid = uuid4().hex

        async def report(status: str, **fields: str) -> None:
            await self.chat.update("compaction_update", compactionId=cid, status=status, **fields)

        await report("in_progress")
        try:
            count = await self.agent.compact(tools_only=tools)
        except asyncio.CancelledError:
            await report("cancelled")
            raise
        except Exception as exc:
            error = _chat_error(exc, self.run.base_url)
            await report("failed", error=error)
            return f"Could not compact. {error}"
        if not count:
            note = "No older tool output to drop." if tools else "Nothing to compact yet."
            await report("failed", error=note)
            return note
        self.agent.save()
        await report("completed")
        return f"Dropped {count} older tool results." if tools else f"Compacted {count} messages."

    async def _builtin(self, name: str, arg: str) -> str:
        if arg and not _BUILTINS[name][1]:
            return f"/{name} takes no arguments."
        if name == "compact":
            if arg not in ("", "tools"):
                return "Use /compact or /compact tools."
            return await self.compact(arg == "tools")
        if name == "autocompact":
            return self._auto(arg)
        if name in ("thinking", "effort"):
            return self._reasoning(name, arg.lower())
        if name == "info":
            used = _context_used(self.agent.last_usage)
            limit = self.agent.context_length
            context = f"{used if used is not None else 'unknown'} of {limit or 'unknown'}"
            plan = "on (read-only)" if self.agent.plan_mode else "off"
            return (
                f"Model: {self.run.model}\nSession: {self.chat.id}\nDirectory: {self.run.cwd}\n"
                f"Endpoint: {self.run.base_url}\nContext tokens: {context}\n"
                f"Plan mode: {plan}\n{self._auto()}"
            )
        if name == "permissions":
            plan_prefix = (
                "Plan mode is active (read-only: write_file, edit_file, shell_execute, and"
                " MCP tools are blocked). "
                if self.agent.plan_mode
                else ""
            )
            if self.run.skip_permissions:
                return f"{plan_prefix}All tool calls run without approval."
            mode = (
                "Workspace file edits auto-approved; other tool approvals enabled."
                if self.run.accept_edits
                else "Tool approvals enabled."
            )
            return f"{plan_prefix}{mode} {len(self.agent.policy.grants)} active grants."
        if name == "plan":
            token = arg.lower()
            if token not in ("", "on", "off"):
                return (
                    "Use /plan to view the current plan, or /plan on or /plan off for"
                    " read-only planning mode."
                )
            if not token:
                return self._plan_text()
            self.agent.plan_mode = token == "on"
            if self.agent.plan_mode:
                return (
                    "Plan mode is on (read-only: write_file, edit_file, and shell_execute are"
                    " blocked). Use /plan off when ready to implement."
                )
            return "Plan mode is off. Edits and shell commands follow normal tool permissions."
        if name == "save":
            self.agent.save()
            return f"Saved session {self.chat.id}."
        if name == "rename":
            if not arg:
                return "Use /rename NAME."
            self.agent.session.name = validate_session_name(arg)
            self.agent.save()
            return f"Saved session name: {self.agent.session.name}"
        if name == "skills":
            if arg == "project":
                self.include_project = True
                self.entries = custom_entries(self.project, True, reserved=_RESERVED)
                await self.advertise()
            elif arg:
                return "Use /skills or /skills project."
            lines = [
                f"{key} — {entry.description}"
                for key, entry in self.entries.items()
                if isinstance(entry, Skill)
            ]
            if not lines:
                lines.append("No skills enabled.")
            if not self.include_project and (
                self.project.project_skills or self.project.project_commands
            ):
                lines.append(
                    "Use /skills project to enable project commands and skills for this session."
                )
            elif arg:
                lines.append("Project commands and skills enabled for this session.")
            return "\n".join(lines)
        lines = [
            f"/{key} {hint}".rstrip() + f" — {desc}" for key, (desc, hint) in _BUILTINS.items()
        ]
        lines.extend(f"{key} — {entry.description}" for key, entry in self.entries.items())
        return "\n".join(lines)

    def _plan_text(self) -> str:
        plan = session_plan(self.agent.session)
        mode = (
            "Plan mode: on (read-only) · use /plan off to allow edits."
            if self.agent.plan_mode
            else "Plan mode: off · use /plan on for read-only planning."
        )
        if not plan:
            return f"No active plan yet.\n{mode}"
        glyphs = {"completed": "✓", "in_progress": "▸", "pending": "○"}
        done = sum(1 for item in plan if item.status == "completed")
        lines = [f"Plan ({done}/{len(plan)} completed):", mode, ""]
        for index, item in enumerate(plan, start=1):
            lines.append(f"{glyphs.get(item.status, '○')} {index}. {item.content}")
        return "\n".join(lines)

    async def dispatch(self, text: str) -> str | None:
        """Return text for the model, or None when a local command consumed the prompt."""
        stripped = text.lstrip()
        if not stripped.startswith("/"):
            return text
        if stripped.startswith("//"):
            return stripped[1:]
        # Only aliases of commands ACP offers (/status, /perms…), and only ones shaped
        # like a command name: anything else (/?) reaches the model as text, as before.
        resolved = resolve_alias(stripped, self.entries)
        if valid_name(stripped.split(None, 1)[0][1:]) and resolved.split(None, 1)[0][1:] in (
            _BUILTINS
        ):
            stripped = resolved
        parts = stripped.split(None, 1)
        key = parts[0].lower()
        name = key[1:]
        arg = parts[1].strip() if len(parts) > 1 else ""
        if name in _BUILTINS:
            try:
                reply = await self._builtin(name, arg)
            except (ValueError, OSError) as exc:
                reply = f"Could not run {key}. {exc}"
        elif key in self.entries:
            expanded = custom_message(self.entries[key], arg)
            if expanded:
                return expanded
            reply = f"Could not read {key} or its body is empty."
        elif valid_name(name):
            reply = f"Unknown command {key}. Try /help or use // to send literal text."
        else:
            return text
        await self.chat.event("text", delta=reply)
        return None
