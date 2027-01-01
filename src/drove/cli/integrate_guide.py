"""The guided `drove integrate`: agents, models, default model, then a review.

The guide only collects answers. `drove.cli.integrate` prepares and writes the
changes, for guided and scripted runs alike. Esc returns to the previous step
and nothing is written before the review is accepted.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import typer

from drove.cli.output import console, error, unknown, warning
from drove.cli.tui_logging import suppress_terminal_logging
from drove.config import Config
from drove.go_screens import (
    ScreenBack,
    ScreenFailed,
    ScreenUnavailable,
    run_checklist,
    run_picker,
)
from drove.integrations import (
    AGENTS,
    Agent,
    ConfigFiles,
    ModelSpec,
    collect_model_specs,
    has_comments,
)

Option = tuple[str, str, bool]  # id, label, separator before

_TITLE = "drove integrate"
#: Commands that show an agent is installed.
_COMMANDS = {
    "opencode": ("opencode",),
    "pi": ("pi",),
    "kilo": ("kilo", "kilocode"),
    "bb": ("bb",),
}
_KEEP = "keep"
_MODEL = "model:"


class Cancelled(Exception):
    """The user left the guide. Nothing was changed."""


@dataclass(frozen=True)
class Answers:
    """What the user chose. Every agent gets exactly the models in *specs*."""

    agents: list[str]
    specs: list[ModelSpec] = field(default_factory=list)
    default: str | None = None
    remove: bool = False
    dry_run: bool = False


#: The files an answer would change, without writing them.
Preview = Callable[[Answers], list[Path]]


class Screens:
    """Go screens, or numbered prompts once the Go client proves unavailable."""

    def __init__(self, theme: str) -> None:
        self.theme = theme
        self.plain = False

    def _go[T](self, run: Callable[[], T | None]) -> T | None:
        """Return the answer, or None when the plain prompt has to ask instead."""
        if self.plain:
            return None
        try:
            with suppress_terminal_logging():
                answer = run()
        except ScreenUnavailable as exc:
            warning(
                f"The Go picker is unavailable ({exc}). Using plain prompts.",
                next_step=exc.next_step,
            )
            self.plain = True
            return None
        except ScreenFailed as exc:
            error(
                str(exc),
                next_step=(
                    "Rebuild with `make install-go-chat`, clear DROVE_CHAT_BIN, "
                    "or name the agent: drove integrate AGENT"
                ),
            )
            raise typer.Exit(1) from None
        if answer is None:
            raise Cancelled
        return answer

    def choose(
        self, guidance: str, options: list[Option], *, selected: str = "", back: bool = True
    ) -> str:
        selected = selected or options[0][0]
        answer = self._go(
            lambda: run_picker(
                title=_TITLE,
                guidance=guidance,
                options=options,
                selected=selected,
                theme=self.theme,
                back=back,
            )
        )
        if answer is not None:
            return answer
        ids = [option_id for option_id, _, _ in options]
        _print_options(guidance, [label for _, label, _ in options])
        default = ids.index(selected) + 1
        while True:
            raw = _ask(f"Selection [{default}] ({_exits(back)}): ", back)
            picked = _numbers(raw, len(ids)) if raw else [default]
            if picked and len(picked) == 1:
                return ids[picked[0] - 1]
            console().print(f"Enter a number between 1 and {len(ids)}.")

    def check(
        self,
        guidance: str,
        options: list[Option],
        *,
        checked: list[str],
        selected: str = "",
        back: bool = True,
    ) -> list[str]:
        """Choose several options. With *selected*, Enter alone chooses that one."""
        answer = self._go(
            lambda: run_checklist(
                title=_TITLE,
                guidance=guidance,
                options=options,
                checked=checked,
                theme=self.theme,
                back=back,
                selected=selected,
                enter_picks=bool(selected),
            )
        )
        if answer is not None:
            return answer
        ids = [option_id for option_id, _, _ in options]
        _print_options(
            guidance, [f"{'[x]' if i in checked else '[ ]'} {label}" for i, label, _ in options]
        )
        while True:
            enter = ""
            if checked:
                enter = "Enter keeps the checked ones, "
            elif selected:
                enter = f"Enter chooses {ids.index(selected) + 1}, "
            raw = _ask(f"Numbers such as 1 3, or all ({enter}{_exits(back)}): ", back)
            if not raw and (checked or selected):
                return checked or [selected]
            if raw.lower() == "all":
                return ids
            if picked := _numbers(raw, len(ids)):
                return [i for n, i in enumerate(ids, 1) if n in picked]
            console().print(f"Enter numbers between 1 and {len(ids)}, or all.")


def _exits(back: bool) -> str:
    return "b to go back, q to cancel" if back else "q to cancel"


def _print_options(guidance: str, labels: list[str]) -> None:
    from rich.text import Text

    out = console()
    out.print()
    out.print(Text(guidance))
    for number, label in enumerate(labels, 1):
        out.print(Text(f"  [{number}] {label}"))


def _ask(prompt: str, back: bool) -> str:
    try:
        raw = input(prompt).strip()
    except EOFError, KeyboardInterrupt:
        typer.echo()
        raise Cancelled from None
    if raw.lower() in {"q", "quit", "cancel"}:
        raise Cancelled
    if back and raw.lower() in {"b", "back"}:
        raise ScreenBack
    return raw


def _numbers(raw: str, count: int) -> list[int] | None:
    """Parse ``1 3`` or ``1,3``; None unless every number is an option."""
    valid = {str(n): n for n in range(1, count + 1)}
    picked = [valid.get(part) for part in raw.replace(",", " ").split()]
    return [n for n in picked if n is not None] if picked and None not in picked else None


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _names(names: list[str], limit: int = 3) -> str:
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _joined(names: list[str]) -> str:
    """``a, b and c``"""
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _agent_name(key: str) -> str:
    return "bb" if key == "bb" else AGENTS[key].display_name


def _installed(key: str) -> bool:
    return any(shutil.which(command) for command in _COMMANDS[key])


def _model_label(spec: ModelSpec) -> str:
    caps = [
        name
        for name, on in (
            ("vision", spec.vision),
            ("tools", spec.tool_call),
            ("reasoning", spec.reasoning),
        )
        if on
    ]
    return " · ".join([spec.id, f"{spec.context_window:,} context", *caps])


@dataclass
class Guide:
    """One guided run. Options given on the command line are not asked again."""

    config: Config
    screens: Screens
    preview: Preview
    #: Whether bb already has the drove agent.
    bb_registered: Callable[[], bool]
    base_url: str
    provider_id: str
    file: Path | None = None
    default: str | None = None
    remove: bool = False
    dry_run: bool = False
    #: False when the command line has options bb does not support.
    offer_bb: bool = True

    def run(self) -> Answers:
        keys: list[str] = []
        while True:
            keys = self._agents(keys)
            try:
                return self._configure(keys)
            except ScreenBack:
                continue

    def _path(self, agent: Agent) -> Path:
        return self.file or agent.config_path()

    def _registered(self, agent: Agent) -> list[str]:
        return agent.model_ids(ConfigFiles(), self._path(agent), provider_id=self.provider_id)

    def _agent_status(self, agent: Agent) -> str:
        try:
            registered = len(self._registered(agent))
        except OSError, ValueError, AttributeError, TypeError:
            return f"cannot read {self._path(agent)}"
        if registered:
            return f"connected with {_count(registered, 'drove model')}"
        return (
            "installed, not connected yet"
            if _installed(agent.key)
            else "not found on this computer"
        )

    def _agents(self, chosen: list[str]) -> list[str]:
        keys = ["opencode", "pi", "kilo"]
        statuses = {key: self._agent_status(AGENTS[key]) for key in keys}
        if self.offer_bb and _installed("bb"):
            keys.append("bb")
            statuses["bb"] = "installed, runs drove itself as an agent"
        options = [(key, f"{_agent_name(key)} · {statuses[key]}", False) for key in keys]
        found = next((key for key in keys if _installed(key)), keys[0])
        selected = chosen[0] if chosen else found
        verb = "stop using" if self.remove else "use"
        detail = (
            "opencode, pi and Kilo Code get your local models as a provider.\n"
            "You review every change before it is written."
        )
        if self.file:  # One config file belongs to one agent.
            guidance = f"Which coding agent should {verb} drove?\n{detail}"
            return [self.screens.choose(guidance, options, selected=selected, back=False)]
        return self.screens.check(
            f"Which coding agents should {verb} drove?\n{detail}",
            options,
            # A lone choice stays highlighted, so Enter still follows the cursor.
            checked=chosen if len(chosen) > 1 else [],
            selected=selected,
            back=False,
        )

    def _configure(self, keys: list[str]) -> Answers:
        registered = {key: self._registered(AGENTS[key]) for key in keys if key != "bb"}
        if self.remove:
            return self._review(Answers(keys, remove=True), self._removals(keys, registered))
        bb_connected = "bb" in keys and self.bb_registered()
        connected = [key for key in keys if registered.get(key) or (key == "bb" and bb_connected)]
        bb_facts = []
        if "bb" in keys:
            bb_facts = [
                "bb: refreshes the drove agent entry"
                if bb_connected
                else "bb: adds drove as an agent, started with `drove acp`"
            ]
        while True:
            if connected and self._action(keys, connected, registered) == "remove":
                try:
                    return self._review(
                        Answers(connected, remove=True), self._removals(connected, registered)
                    )
                except ScreenBack:
                    continue
            try:
                if registered:
                    return self._models(keys, registered, bb_facts)
                return self._review(Answers(keys), bb_facts)
            except ScreenBack:
                if not connected:
                    raise

    def _removals(self, keys: list[str], registered: dict[str, list[str]]) -> list[str]:
        facts = []
        for key in keys:
            if key == "bb":
                facts.append("bb: removes the drove agent")
            else:
                models = _names(registered[key]) or "nothing, it has no drove models"
                facts.append(f"{_agent_name(key)}: removes {models}")
        return [*facts, "Local model files stay in place."]

    def _action(
        self, keys: list[str], connected: list[str], registered: dict[str, list[str]]
    ) -> str:
        """Ask what to do when some of the chosen agents are already connected."""
        names = _joined([_agent_name(key) for key in connected])
        if keys == ["bb"]:
            update = "Refresh the registration"
        elif len(keys) == 1:
            update = "Change or refresh its models"
        else:
            update = f"Connect or refresh {_joined([_agent_name(key) for key in keys])}"
        return self.screens.choose(
            "\n".join(
                [
                    f"{names} {'is' if len(connected) == 1 else 'are'} already connected to drove.",
                    *(f"{_agent_name(k)}: {_names(registered[k])}" for k in connected if k != "bb"),
                ]
            ),
            [("update", update, False), ("remove", f"Remove drove from {names}", False)],
        )

    def _models(
        self, keys: list[str], registered: dict[str, list[str]], bb_facts: list[str]
    ) -> Answers:
        specs = collect_model_specs(self.config)
        ids = [spec.id for spec in specs]
        if not specs:
            error("No chat models found.", next_step="Download one with drove models download.")
            raise typer.Exit(1)
        if self.default and self.default not in ids:
            error(
                unknown("default model", self.default, ids),
                next_step="List models with drove models list.",
            )
            raise typer.Exit(1)
        known = {model for models in registered.values() for model in models}
        checked = [i for i in ids if i in known] or ids
        guidance = f"Which models should {_joined([_agent_name(key) for key in registered])} see?"
        if known:
            guidance += "\nUnchecked models are removed from the drove provider."
        while True:
            checked = self.screens.check(
                guidance, [(s.id, _model_label(s), False) for s in specs], checked=checked
            )
            answers = Answers(keys, [s for s in specs if s.id in checked])
            try:
                return self._default(answers, registered, bb_facts)
            except ScreenBack:
                continue

    def _default(
        self, answers: Answers, registered: dict[str, list[str]], bb_facts: list[str]
    ) -> Answers:
        ids = [spec.id for spec in answers.specs]
        facts = [f"Models ({len(ids)}): {_names(ids)}"]
        current: dict[str, str | None] = {}
        for key, models in registered.items():
            dropped = [i for i in models if i not in ids]
            if dropped:
                facts.append(f"{_agent_name(key)}: removes {_names(dropped)}")
            model = AGENTS[key].current_default(ConfigFiles(), self._path(AGENTS[key]))
            # Removing a model clears its selection too.
            cleared = model in {f"{self.provider_id}/{i}" for i in dropped}
            current[key] = None if cleared else model
        facts.append(f"Server: {self.base_url}")

        def review(default: str | None) -> Answers:
            if default:
                shown = f"{self.provider_id}/{default}"
            elif len(current) == 1:
                shown = next(iter(current.values())) or "none"
            else:
                shown = ", ".join(f"{_agent_name(k)} {m or 'none'}" for k, m in current.items())
            return self._review(
                replace(answers, default=default), [*facts, f"Default model: {shown}", *bb_facts]
            )

        if self.default in ids:
            return review(self.default)

        names = _joined([_agent_name(key) for key in current])
        if not any(current.values()):
            keep = f"No default · choose a model inside {names}"
        elif len(current) == 1:
            keep = f"Keep {next(iter(current.values()))}"
        else:
            keep = "Keep each agent's current default"
        chosen = _KEEP
        while True:
            chosen = self.screens.choose(
                f"Which model should {names} start with?",
                [
                    (_KEEP, keep, False),
                    *((_MODEL + i, i, n == 0) for n, i in enumerate(ids)),
                ],
                selected=chosen,
            )
            try:
                return review(None if chosen == _KEEP else chosen.removeprefix(_MODEL))
            except ScreenBack:
                continue

    def _review(self, answers: Answers, facts: list[str]) -> Answers:
        if self.dry_run:
            return replace(answers, dry_run=True)
        changed = self.preview(answers)
        if not changed and "bb" not in answers.agents:
            return answers  # Reported as already up to date.
        for path in changed:
            backup = f" (backup: {path.name}.bak)" if path.exists() else " (new file)"
            facts = [*facts, f"Writes: {path}{backup}"]
            if has_comments(path):
                facts.append(f"Comments in {path.name} will be lost.")
        missing = [_agent_name(key) for key in answers.agents if not _installed(key)]
        if missing and not answers.remove:
            facts = [*facts, f"Not found on this computer, configured anyway: {_joined(missing)}"]
        verb = "Remove drove from" if answers.remove else "Connect"
        names = _joined([_agent_name(key) for key in answers.agents])
        action = self.screens.choose(
            "\n".join([f"Review: {verb} {names}", *facts]),
            [
                ("apply", "Apply these changes", False),
                ("preview", "Print the resulting config without writing", False),
            ],
        )
        return replace(answers, dry_run=action == "preview")
