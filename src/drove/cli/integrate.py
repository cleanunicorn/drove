"""`drove integrate` — register drove models with local coding agents."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NoReturn

import typer
from rich.text import Text

from drove.cli.logo import banner
from drove.cli.models import _find_model, complete_model_name
from drove.cli.output import console, error, fields, heading, info, success, table, unknown, warning
from drove.config import Config
from drove.integrations import (
    AGENTS,
    DEFAULT_PROVIDER_ID,
    Agent,
    ConfigFiles,
    IncompleteRollbackError,
    ModelSpec,
    collect_model_specs,
    default_base_url,
    dump_json,
    get_agent,
    has_comments,
    write_configs,
)

if TYPE_CHECKING:
    from drove.cli.integrate_guide import Answers


def _complete_agent(incomplete: str) -> list[str]:
    return [k for k in sorted([*AGENTS, "bb"]) if k.startswith(incomplete.lower())]


def integrate(
    ctx: typer.Context,
    agent: Annotated[
        str | None,
        typer.Argument(
            help=(
                f"Agent to configure: {', '.join(sorted([*AGENTS, 'bb']))}. "
                "Omit it for a guided setup."
            ),
            autocompletion=_complete_agent,
        ),
    ] = None,
    models: Annotated[
        list[str] | None,
        typer.Argument(
            help="Models to add (default: every chat model drove has).",
            autocompletion=complete_model_name,
        ),
    ] = None,
    default: Annotated[
        str | None,
        typer.Option(
            "--default",
            "-d",
            help="Also make this model the agent's default.",
            autocompletion=complete_model_name,
        ),
    ] = None,
    remove: Annotated[
        bool,
        typer.Option(
            "--remove", help="Remove the given models, or the whole drove provider if none."
        ),
    ] = False,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="drove URL the agent connects to (default: from config)."),
    ] = None,
    provider_id: Annotated[
        str, typer.Option("--provider-id", help="Provider name used in the agent's config.")
    ] = DEFAULT_PROVIDER_ID,
    file: Annotated[
        Path | None,
        typer.Option("--file", "-f", help="Agent config file to edit (default: auto-detected)."),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", "-n", help="Print the resulting config without writing.")
    ] = False,
) -> None:
    """Add drove models, fully configured, to a local coding agent.

    Without an agent, a guided setup asks for the agents, models and default,
    then shows the changes for review before writing them.

    For bb, register the drove ACP agent with `drove integrate bb`.

    For other agents, write a `drove` provider pointing at this server into the agent's config,
    with each model's context window, output limit, vision, tool-calling and
    reasoning support filled in. Other providers and settings are left alone.

    With no model names every chat model is added and models that no longer
    exist in drove are dropped from the provider. Re-run after downloading or
    reconfiguring models to keep the agent in sync.

    Examples:

        drove integrate                              # guided setup

        drove integrate opencode                     # all models

        drove integrate pi qwen3-coder -d qwen3-coder

        drove integrate kilo --dry-run

        drove integrate opencode --remove            # undo
    """
    config = ctx.obj["config"]
    bb_supported = not (models or default or base_url or file or provider_id != DEFAULT_PROVIDER_ID)
    path_override = file.expanduser() if file else None
    specs: list[ModelSpec] | None = None
    if agent is None:
        answers = _guide(
            config,
            file=path_override,
            provider_id=provider_id,
            base_url=base_url,
            default=default,
            remove=remove,
            dry_run=dry_run,
            offer_bb=bb_supported,
        )
        agents, remove, dry_run = answers.agents, answers.remove, answers.dry_run
        default, specs = answers.default, answers.specs or None
    else:
        agents = [agent]
    with_bb = any(key.lower() == "bb" for key in agents)
    if with_bb and not bb_supported:
        raise typer.BadParameter("bb supports only --remove and --dry-run")
    try:
        targets = [get_agent(key) for key in agents if key.lower() != "bb"]
    except ValueError as e:
        error(str(e), next_step="Run drove integrate to choose from a list.")
        raise typer.Exit(1)

    if targets:
        files = ConfigFiles()
        try:
            plans = [
                _plan(
                    target,
                    files,
                    path_override or target.config_path(),
                    config,
                    models,
                    default,
                    remove,
                    base_url,
                    provider_id,
                    specs,
                )
                for target in targets
            ]
        except (ValueError, OSError) as e:  # Unreadable file or invalid JSON object
            _unreadable(e)
        if dry_run:
            _print_dry_run(plans, files)
        else:
            _write(plans, files, remove)
    if with_bb:
        if dry_run and targets:
            typer.echo("\n# bb customAgents")
        _integrate_bb(remove, dry_run)


@dataclass(frozen=True)
class _Plan:
    """One agent's prepared edits; *changed* lists the files they touch."""

    target: Agent
    path: Path
    result: _IntegrationResult
    changed: list[Path]


def _plan(target: Agent, files: ConfigFiles, path: Path, *args: Any) -> _Plan:
    before = {p: dump_json(data) for p, data in files.changed()}
    result = _run(target, files, path, *args)
    changed = [p for p, data in files.changed() if before.get(p) != dump_json(data)]
    return _Plan(target, path, result, changed)


def _print_dry_run(plans: list[_Plan], files: ConfigFiles) -> None:
    _print_plain_result(plans[0].result)  # Every agent gets the same models.
    for out_path, out_data in files.changed():
        typer.echo(f"\n# {out_path}")
        typer.echo(dump_json(out_data), nl=False)
    for plan in plans:
        if not plan.changed:
            typer.echo(f"{plan.target.display_name} is already up to date: {plan.path}")


def _write(plans: list[_Plan], files: ConfigFiles, remove: bool) -> None:
    """Write every agent's files together, so a failure changes none of them."""
    changed = files.changed()
    banner()
    for out_path, _ in changed:
        if has_comments(out_path):
            warning(f"Comments in {out_path} are not preserved.")
    try:
        backups = write_configs(changed)
    except IncompleteRollbackError as e:
        error(
            f"Could not write agent config, and the rollback failed: {e}",
            next_step="Inspect the config and backup files before retrying.",
        )
        raise typer.Exit(1)
    except OSError as e:
        error(
            f"Could not write agent config; nothing was changed: {e}",
            next_step="Check permissions and retry.",
        )
        raise typer.Exit(1)
    out = console()
    heading(out, "Integration", ", ".join(plan.target.display_name for plan in plans))
    if specs := plans[0].result.specs:
        listing = table("MODEL", "CONTEXT", "OUTPUT", "VISION", "TOOLS", "REASONING")
        for spec in specs:
            listing.add_row(
                Text(spec.id),
                f"{spec.context_window:,}",
                f"{spec.max_output:,}",
                "yes" if spec.vision else "no",
                "yes" if spec.tool_call else "no",
                "yes" if spec.reasoning else "no",
            )
        out.print(listing)
    fields(out, [("Written", p) for p, _ in changed] + [("Backup", p) for p in backups])
    updated = ", ".join(plan.target.display_name for plan in plans if plan.changed)
    if updated:
        next_step = f"Restart {updated} to load the updated configuration."
        if not remove:
            next_step += " Keep drove serve running while you use it."
    else:
        names = ", ".join(plan.target.display_name for plan in plans)
        next_step = f"Open {names} to use its configuration."
    for plan in plans:
        name = plan.target.display_name
        if plan.changed:
            paths = ", ".join(map(str, plan.changed))
            message = f"{plan.result.action}. Updated {name}: {paths}"
        else:
            message = f"{name} is already up to date: {plan.path}"
        success(message, next_step=next_step if plan is plans[-1] else None)


def _unreadable(exc: Exception) -> NoReturn:
    error(
        f"Could not read an agent config file: {exc}",
        next_step="Check the config path and its JSON syntax.",
    )
    raise typer.Exit(1)


def _guide(
    config: Config,
    *,
    file: Path | None,
    provider_id: str,
    base_url: str | None,
    default: str | None,
    remove: bool,
    dry_run: bool,
    offer_bb: bool,
) -> Answers:
    """Ask for everything the command line left out."""
    from drove import go_screens

    if default and remove:
        error("--default cannot be combined with --remove.")
        raise typer.Exit(1)
    if not go_screens.is_terminal():
        raise typer.BadParameter(
            f"Choose one of {', '.join(sorted([*AGENTS, 'bb']))} when not using a terminal, "
            "for example: drove integrate opencode",
            param_hint="AGENT",
        )
    from drove.cli.integrate_guide import Cancelled, Guide, Screens

    def preview(answers: Answers) -> list[Path]:
        files = ConfigFiles()
        for key in answers.agents:
            if key == "bb":
                continue
            target = get_agent(key)
            _run(
                target,
                files,
                file or target.config_path(),
                config,
                None,
                answers.default,
                answers.remove,
                base_url,
                provider_id,
                answers.specs or None,
            )
        return [path for path, _ in files.changed()]

    guide = Guide(
        config=config,
        screens=Screens(config.tui_theme),
        preview=preview,
        bb_registered=_bb_registered,
        base_url=base_url or default_base_url(config),
        provider_id=provider_id,
        file=file,
        default=default,
        remove=remove,
        dry_run=dry_run,
        offer_bb=offer_bb,
    )
    try:
        return guide.run()
    except Cancelled:
        info("Cancelled. Nothing was changed.")
        raise typer.Exit(0) from None
    except (ValueError, OSError) as e:
        _unreadable(e)


@dataclass(frozen=True)
class _IntegrationResult:
    specs: list[ModelSpec]
    note: str | None = None
    action: str = "Registered models"


def _print_plain_result(result: _IntegrationResult) -> None:
    """Keep the existing dry-run preamble byte-for-byte plain."""
    if result.note:
        typer.echo(result.note)
    for spec in result.specs:
        caps = [
            c
            for c, on in (
                ("vision", spec.vision),
                ("tools", spec.tool_call),
                ("reasoning", spec.reasoning),
            )
            if on
        ]
        typer.echo(
            f"  {spec.id}: context {spec.context_window:,}, output {spec.max_output:,}"
            + (f", {', '.join(caps)}" if caps else "")
        )


def _run(
    target: Agent,
    files: ConfigFiles,
    path: Path,
    config: Config,
    models: list[str] | None,
    default: str | None,
    remove: bool,
    base_url: str | None,
    provider_id: str,
    chosen: list[ModelSpec] | None = None,
) -> _IntegrationResult:
    """Prepare edits and return display facts without claiming a successful write.

    *chosen* is the exact set of models to keep, already described by the guide.
    """
    if remove:
        if default:
            error("--default cannot be combined with --remove.")
            raise typer.Exit(1)
        target.remove(files, path, models or None, provider_id=provider_id)
        return _IntegrationResult([], action="Removed drove integration")

    for name in models or []:
        _find_model(config.models_dir, name)
    try:
        specs = chosen or collect_model_specs(config, models or None)
    except (FileNotFoundError, ValueError) as e:
        error(str(e))
        raise typer.Exit(1)

    if not specs:
        # Full sync with nothing left to offer: drop what is still registered
        # rather than leaving the agent pointing at deleted models.
        stale = target.model_ids(files, path, provider_id=provider_id)
        if not stale or default:
            error("No chat models found.", next_step="Download one with drove models download.")
            raise typer.Exit(1)
        target.remove(files, path, stale, provider_id=provider_id)
        return _IntegrationResult(
            [],
            f"No chat models left; removing {len(stale)} stale model(s).",
            f"Removed {len(stale)} stale model(s)",
        )

    if default and default not in {s.id for s in specs}:
        error(
            unknown("default model", default, (s.id for s in specs)),
            next_step="Select a model being added; list models with drove models list.",
        )
        raise typer.Exit(1)

    target.apply(
        files,
        path,
        specs,
        provider_id=provider_id,
        base_url=base_url or default_base_url(config),
        prune=not models,
    )
    if default:
        target.set_default(files, path, default, provider_id=provider_id)

    return _IntegrationResult(specs)


_BB_CONFIG = ["bb", "plugin", "config", "provider-acp"]
_BB_ERRORS = (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError)


def _bb_agents() -> list[dict[str, Any]]:
    import json

    raw = subprocess.run([*_BB_CONFIG, "--json"], capture_output=True, text=True, check=True)
    value = json.loads(raw.stdout)["values"]["customAgents"]
    agents = json.loads(value or "[]") if isinstance(value, str) else value
    if not isinstance(agents, list) or not all(isinstance(a, dict) for a in agents):
        raise ValueError("Invalid customAgents array")
    return agents


def _bb_failed(exc: Exception) -> NoReturn:
    # A failed set command may contain credentials for unrelated providers.
    reason = "bb command failed" if isinstance(exc, subprocess.CalledProcessError) else str(exc)
    error(f"Could not configure bb: {reason}")
    raise typer.Exit(1) from exc


def _bb_registered() -> bool:
    try:
        return any(a.get("id") == "drove" for a in _bb_agents())
    except _BB_ERRORS as exc:
        _bb_failed(exc)


def _integrate_bb(remove: bool, dry_run: bool) -> None:
    """Merge just our provider into the plugin's JSON string setting."""
    import json

    try:
        agents = _bb_agents()
        updated = [a for a in agents if a.get("id") != "drove"]
        if not remove:
            updated.append(
                {
                    "id": "drove",
                    "displayName": "drove",
                    "command": "drove",
                    "args": ["acp"],
                    "supportsManualCompaction": True,
                    "permissionCli": {
                        "workspaceWrite": ["--accept-edits"],
                        "full": ["--dangerously-skip-permissions"],
                        "insertAfterArgs": 1,
                    },
                }
            )
        if dry_run:
            typer.echo(json.dumps(updated, indent=2))
        elif updated != agents:
            subprocess.run(
                [*_BB_CONFIG, "set", "customAgents", json.dumps(updated)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            if remove:
                success("Removed acp-drove.")
            else:
                success(
                    "Registered acp-drove.",
                    next_step="Keep drove serve running, then start a bb thread with drove.",
                )
        else:
            typer.echo("bb is already up to date.")
    except _BB_ERRORS as exc:
        _bb_failed(exc)
