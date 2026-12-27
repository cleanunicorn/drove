"""drove CLI — root app and subcommand registration."""

from __future__ import annotations

import importlib
import logging
import select
import shlex
import sys
from difflib import get_close_matches
from importlib.metadata import version as _package_version
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NoReturn

import click
import typer
from typer.core import TyperCommand, TyperGroup

from drove.cli.output import (
    console,
    error,
    fields,
    heading,
    info,
    success,
    unknown,
    warning,
)

if TYPE_CHECKING:
    from drove.config import Config, ConfigError
    from drove.hardware import HardwareProfile
    from drove.sessions import Session


_LAZY_SUBCOMMANDS: dict[str, tuple[str, str, bool]] = {
    "models": ("drove.cli.models", "models_app", True),
    "runtime": ("drove.cli.runtime", "runtime_app", True),
    "completions": ("drove.cli.completions", "completions_app", True),
    "server": ("drove.cli.server", "server_app", True),
    "serve": ("drove.cli.server", "server_app", True),
    "sessions": ("drove.cli.sessions", "sessions_app", True),
    "integrate": ("drove.cli.integrate", "integrate", False),
    "logo": ("drove.cli.logo", "logo", False),
    "doctor": ("drove.cli.doctor", "doctor", False),
    "tune": ("drove.cli.doctor", "tune", False),
    "upgrade": ("drove.cli.upgrade", "upgrade", False),
}
_HIDDEN_SUBCOMMANDS = frozenset({"serve"})


def banner(*, help_text: bool = False) -> None:
    """Lazy wrapper so importing drove.cli.main doesn't import drove.cli.logo eagerly."""
    from drove.cli.logo import banner as _banner

    _banner(help_text=help_text)


def detect_hardware(llama_server_bin: str = "llama-server") -> HardwareProfile:
    """Lazy wrapper preserving drove.cli.main.detect_hardware for callers and tests."""
    from drove.hardware import detect_hardware as _detect_hardware

    return _detect_hardware(llama_server_bin)


def upgrade(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper so chat's /upgrade trigger doesn't import drove.cli.upgrade eagerly."""
    from drove.cli.upgrade import upgrade as _upgrade

    return _upgrade(*args, **kwargs)


def _complete_model_name(ctx: typer.Context, incomplete: str) -> list[str]:
    from drove.cli.models import complete_model_name

    return complete_model_name(ctx, incomplete)


class _RootGroup(TyperGroup):
    def list_commands(self, ctx: click.Context) -> list[str]:
        return sorted({*super().list_commands(ctx), *_LAZY_SUBCOMMANDS})

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        command = super().get_command(ctx, cmd_name)
        if command is not None:
            return command
        spec = _LAZY_SUBCOMMANDS.get(cmd_name)
        if spec is None:
            return None
        module_name, attr_name, is_group = spec
        module = importlib.import_module(module_name)
        target = getattr(module, attr_name)
        wrapper = typer.Typer(add_completion=False)
        hidden = cmd_name in _HIDDEN_SUBCOMMANDS
        if is_group:
            wrapper.add_typer(target, name=cmd_name, hidden=hidden)
        else:
            wrapper.command(cmd_name, hidden=hidden)(target)
        group = typer.main.get_group(wrapper)
        loaded = group.commands[cmd_name]
        self.commands[cmd_name] = loaded
        return loaded

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        # Typer's own hint only knows commands that are already loaded. ctx.fail raises
        # the right error type whether Typer uses click or its own copy of it.
        if args and not ctx.resilient_parsing and self.get_command(ctx, args[0]) is None:
            visible = [
                name
                for name in self.list_commands(ctx)
                if name not in _HIDDEN_SUBCOMMANDS
                and not (name in self.commands and self.commands[name].hidden)
            ]
            if matches := get_close_matches(args[0], visible):
                hint = ", ".join(repr(name) for name in matches)
                ctx.fail(f"No such command {args[0]!r}. Did you mean {hint}?")
        return super().resolve_command(ctx, args)

    def format_help(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        banner(help_text=True)
        super().format_help(ctx, formatter)


app = typer.Typer(
    cls=_RootGroup,
    name="drove",
    help="llama.cpp server manager and proxy.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"drove {_package_version('drove')}")
        raise typer.Exit()


@app.callback()
def _root(
    ctx: typer.Context,
    config_file: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to config TOML file."),
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the drove version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ctx.ensure_object(dict)
    # `upgrade` needs no configuration file, so it still works when config.toml
    # or DROVE_CONFIG is broken or uses settings introduced in a newer version.
    if ctx.invoked_subcommand in ("upgrade", "logo"):
        return
    from drove.config import ConfigError, resolve_config_path

    try:
        ctx.obj["config_path"] = resolve_config_path(config_file)
        ctx.obj["config_file"] = config_file
    except ConfigError as exc:
        _exit_config_error(exc)
    # `config` and `init` load on their own terms, so they can repair or replace a
    # broken config file instead of failing on it.
    if ctx.invoked_subcommand not in ("config", "init"):
        ctx.obj["config"] = _load_or_exit(ctx.obj["config_path"])


def _exit_config_error(exc: ConfigError) -> NoReturn:
    """Print a ConfigError and its next step, then exit 1."""
    error(str(exc), next_step=exc.next_step)
    raise typer.Exit(1) from exc


def _load_or_exit(config_path: Path) -> Config:
    """Load the effective config, or explain what is wrong with it and exit 1."""
    from drove.config import ConfigError, load_config

    try:
        return load_config(config_path)
    except ConfigError as exc:
        _exit_config_error(exc)


def _complete_config_key(ctx: typer.Context, incomplete: str) -> list[str]:
    """Complete global config keys (including llama_server. nested keys)."""
    from drove.config import Config, LlamaServerDefaults

    keys: list[str] = []
    for field in Config.model_fields:
        if field == "llama_server":
            for subfield in LlamaServerDefaults.model_fields:
                keys.append(f"llama_server.{subfield}")
        else:
            keys.append(field)

    return [k for k in sorted(keys) if k.startswith(incomplete)]


@app.command()
def config(
    ctx: typer.Context,
    key: Annotated[
        str | None,
        typer.Argument(help="Config key to get or set.", autocompletion=_complete_config_key),
    ] = None,
    value: Annotated[str | None, typer.Argument(help="Value to set.")] = None,
) -> None:
    """Show or edit configuration values.

    Examples:

        drove config                              # show all values

        drove config idle_timeout_seconds         # get one value

        drove config idle_timeout_seconds 3600    # set a value
    """
    cfg_path: Path = ctx.obj["config_path"]

    if value is not None:
        _config_set_command(ctx, cfg_path, key, value)
        return

    conf = _load_or_exit(cfg_path)
    if key is None:
        out = console()
        heading(out, "Configuration", str(ctx.obj["config_path"]))
        rows: list[tuple[str, object]] = []
        for field, val in conf.model_dump().items():
            if isinstance(val, dict):
                rows.extend((f"{field}.{k}", v) for k, v in val.items())
            else:
                rows.append((field, val))
        fields(out, rows)
        return

    # Get single key (supports dot notation for nested: llama_server.n_gpu_layers)
    val = _config_get(conf, key)
    if val is _MISSING:
        error(
            unknown("key", key, _complete_config_key(ctx, "")),
            next_step="List valid keys: drove config",
        )
        raise typer.Exit(1)
    typer.echo(str(val))


def _config_set_command(ctx: typer.Context, cfg_path: Path, key: str | None, value: str) -> None:
    """Write one key to the file. Needs no loadable config, so it can repair one."""
    valid_keys = _complete_config_key(ctx, "")
    if key not in valid_keys:
        error(unknown("key", str(key), valid_keys), next_step="List valid keys: drove config")
        raise typer.Exit(1)

    if not cfg_path.exists():
        error(
            f"Config file not found at {cfg_path}.",
            next_step="Run drove init first or use --config.",
        )
        raise typer.Exit(1)

    from drove.config import ConfigError

    try:
        _config_set(cfg_path, key, value)
    except ConfigError as exc:
        _exit_config_error(exc)
    except ValueError as exc:
        error(str(exc))
        raise typer.Exit(1) from exc
    except OSError as exc:
        error(
            f"Could not write configuration: {exc}",
            next_step="Check the config path and permissions.",
        )
        raise typer.Exit(1) from exc
    success(f"Set {key} = {value} in {cfg_path}.", next_step="Review configuration: drove config")


_MISSING = object()


def _config_get(conf: Config, key: str) -> object:
    """Return the config value for key, or _MISSING if the key doesn't exist."""
    parts = key.split(".", 1)
    data = conf.model_dump()
    if len(parts) == 1:
        return data.get(parts[0], _MISSING)
    section = data.get(parts[0], _MISSING)
    if section is _MISSING or not isinstance(section, dict):
        return _MISSING
    return section.get(parts[1], _MISSING)


def _config_set(cfg_path: Path, key: str, raw_value: str) -> None:
    """Coerce *raw_value* to the key's type and write only that key to *cfg_path*."""
    from drove.config import Config, LlamaServerDefaults, set_config_value

    section, _, name = key.rpartition(".")
    fields = LlamaServerDefaults.model_fields if section else Config.model_fields
    set_config_value(key, _coerce(fields[name].annotation, raw_value), cfg_path)


def _coerce(annotation: object, raw: str) -> object:
    """Best-effort string → Python type coercion based on field annotation."""
    import types

    # Unwrap Optional[X] / X | None → X
    origin = getattr(annotation, "__origin__", None)
    args = getattr(annotation, "__args__", ())

    if origin is types.UnionType or origin is type(None):
        non_none = [a for a in args if a is not type(None)]
        if non_none:
            annotation = non_none[0]

    if annotation is bool:
        normalized = raw.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        raise ValueError("Invalid boolean value. Use true/false, yes/no, on/off, or 1/0.")
    if annotation is int:
        return int(raw)
    if annotation is float:
        return float(raw)
    return raw


_RESUME_LATEST = "\x00"


class _ChatCommand(TyperCommand):
    """Allow ``--resume`` / ``-r`` as a bare flag (latest) or with a session ID."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        value_opts: set[str] = set()
        for param in self.params:
            if isinstance(param, click.Option) and not param.is_flag and param.name != "resume":
                value_opts.update(param.opts)
                value_opts.update(param.secondary_opts)

        out: list[str] = []
        i = 0
        while i < len(args):
            arg = args[i]
            if arg == "--":
                out.extend(args[i:])
                break
            if arg in value_opts:
                out.append(arg)
                if i + 1 < len(args):
                    out.append(args[i + 1])
                    i += 2
                else:
                    i += 1
                continue
            if arg in ("--resume", "-r"):
                out.append(arg)
                if i + 1 >= len(args) or args[i + 1].startswith("-"):
                    out.append(_RESUME_LATEST)
                    i += 1
                else:
                    out.append(args[i + 1])
                    i += 2
                continue
            out.append(arg)
            i += 1
        return super().parse_args(ctx, out)


def _resolve_resume_by_id(
    sessions_dir: Path,
    ref: str,
    *,
    model: str | None,
    endpoint: str,
    headless: bool,
) -> Session:
    """Resolve an explicit ``--resume ID`` reference, or report why it failed and exit."""
    from drove.sessions import SessionLookupError, find_session, latest_session

    try:
        return find_session(sessions_dir, ref, model=model, endpoint=endpoint)
    except SessionLookupError as exc:
        # Preserve backwards compatibility with ``drove chat -r MODEL`` (flag before model).
        if not exc.ambiguous and model is None and ref.strip():
            fallback = latest_session(sessions_dir, ref.strip(), endpoint=endpoint)
            if fallback is not None:
                return fallback
        if exc.ambiguous:
            next_step = "Pass more of the session id, or pass MODEL to narrow the match."
        elif not ref.strip():
            next_step = (
                "Pass a session id (from /info or chat exit), or omit the value to resume the "
                "latest session."
            )
        elif headless:
            next_step = "Run without --resume to start a new conversation."
        else:
            next_step = (
                "Start without --resume, pass --endpoint if it belongs to another endpoint, "
                "or use /sessions."
            )
        if headless:
            error(str(exc), next_step=next_step)
            raise typer.Exit(2) from None
        warning(str(exc), next_step=next_step)
        raise typer.Exit(1) from None


def _chat_resume_command(
    session_id: str,
    *,
    config_file: Path | None = None,
    host: str | None = None,
    port: int | None = None,
    endpoint: str | None = None,
) -> str:
    """Build the shell command that reopens *session_id* at the same endpoint."""
    parts = ["drove"]
    if config_file is not None:
        parts.extend(["--config", str(config_file)])
    parts.extend(["chat", "--resume", session_id])
    if endpoint is not None:
        parts.extend(["--endpoint", endpoint])
    else:
        if host is not None:
            parts.extend(["--host", host])
        if port is not None:
            parts.extend(["--port", str(port)])
    return shlex.join(parts)


def _print_resume_command(command: str) -> None:
    """Print the resume command after leaving the interactive chat screen."""
    from rich.text import Text

    out = console()
    out.print(Text("Resume this session with:", style="dim"))
    out.print(Text(command), soft_wrap=True)


@app.command(cls=_ChatCommand)
def chat(
    ctx: typer.Context,
    model: Annotated[
        str | None,
        typer.Argument(help="Model name to chat with.", autocompletion=_complete_model_name),
    ] = None,
    host: Annotated[str | None, typer.Option(help="drove host (overrides config).")] = None,
    port: Annotated[int | None, typer.Option(help="drove port (overrides config).")] = None,
    endpoint: Annotated[
        str | None,
        typer.Option(
            "--endpoint", "-e", help="OpenAI-compatible base URL (e.g. https://api.openai.com/v1)."
        ),
    ] = None,
    api_key: Annotated[
        str | None,
        typer.Option("--api-key", "-k", help="API key for the endpoint."),
    ] = None,
    system: Annotated[str | None, typer.Option("--system", "-s", help="System prompt.")] = None,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            "-r",
            metavar="[ID]",
            help=(
                "Resume the model's latest saved session, or a specific saved session "
                "by ID (or unique prefix)."
            ),
        ),
    ] = None,
    continue_: Annotated[
        bool,
        typer.Option(
            "--continue",
            "-c",
            help=(
                "Continue the latest session started in this directory, with any model "
                "(or only MODEL's, when given)."
            ),
        ),
    ] = False,
    dangerously_skip_permissions: Annotated[
        bool,
        typer.Option(
            "--dangerously-skip-permissions",
            help=(
                "DANGEROUS: run all tools without asking. "
                "This includes interactive shell access, file writes and URL fetches. "
                "Use only in a disposable sandbox."
            ),
        ),
    ] = False,
    accept_edits: Annotated[
        bool,
        typer.Option(
            "--accept-edits",
            help="Auto-approve write_file and edit_file inside the working directory.",
        ),
    ] = False,
    plan_mode: Annotated[
        bool,
        typer.Option(
            "--plan",
            help="Start in read-only planning mode (blocks file edits and shell commands).",
        ),
    ] = False,
    task: Annotated[
        str | None,
        typer.Option(
            "--print",
            "-p",
            metavar="TASK",
            help=(
                "Run TASK headlessly (no TUI, no prompts): print the final reply on stdout "
                "and progress on stderr. Use - to read the task from stdin."
            ),
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="With -p: write one JSON event per line on stdout."),
    ] = False,
    coding_prompt: Annotated[
        bool | None,
        typer.Option(
            "--coding-prompt/--no-coding-prompt",
            help="Include built-in coding agent guidelines in the system message.",
        ),
    ] = None,
) -> None:
    """Open an interactive TUI chat session, or run one task headlessly with -p.

    By default connects to the local drove server. Use --endpoint to connect
    to any OpenAI-compatible API (OpenAI, Anthropic, Groq, etc.).

    Use /help inside the chat to see available commands (/sessions, /theme, …).
    With -p TASK the reply goes to stdout; tool calls that would ask for approval are
    denied unless allowed_tools grants them or --dangerously-skip-permissions is set.
    Exit codes: 0 success, 1 error, 2 could not start, 130 interrupted.
    """
    from drove.cli.tui_logging import suppress_terminal_logging
    from drove.config import user_commands_dir, user_instructions_path, user_skills_dir
    from drove.project_context import discover_project_context
    from drove.sessions import (
        latest_session,
        latest_session_in_directory,
        session_endpoint,
        session_exists,
    )
    from drove.tui.go_client import GoChat

    config = ctx.obj["config"]
    resume_requested = resume is not None
    resume_latest = resume == _RESUME_LATEST

    if resume_requested and continue_:
        error(
            "--continue cannot be combined with --resume.",
            next_step="Use --continue for this directory's chat, or --resume for a saved session.",
        )
        raise typer.Exit(2)
    if continue_ and system is not None:
        error(
            "--system cannot be combined with --continue; the saved system prompt is preserved.",
            next_step="Omit --system to continue, or omit --continue to start a new conversation.",
        )
        raise typer.Exit(2)
    if resume_requested and system is not None:
        error(
            "--system cannot be combined with --resume; the saved system prompt is preserved.",
            next_step="Omit --system to resume, or omit --resume to start a new conversation.",
        )
        raise typer.Exit(2)
    if json_output and task is None:
        error("--json needs -p TASK.", next_step="Run drove chat MODEL -p TASK --json.")
        raise typer.Exit(2)

    if endpoint:
        base_url = endpoint.rstrip("/")
        # Strip /v1 suffix if present — the TUI adds /v1/chat/completions
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
    else:
        base_url = f"http://{host or config.listen_host}:{port or config.listen_port}"
        base_url = base_url.replace("//0.0.0.0:", "//127.0.0.1:")

    try:
        endpoint_identity = session_endpoint(base_url)
    except ValueError as exc:
        error(
            f"Invalid chat endpoint URL: {exc}",
            next_step="Use an HTTP or HTTPS base URL without a query string or fragment.",
        )
        raise typer.Exit(2) from None

    resume_session = None
    if continue_:
        cwd = Path.cwd().resolve()
        resume_session = latest_session_in_directory(
            config.sessions_dir, cwd, endpoint=endpoint_identity, model=model
        )
        if resume_session is None:
            owner = f" for model '{model}'" if model else ""
            message = f"No saved sessions{owner} started in {cwd} at this endpoint."
            if task is not None:
                # Headless runs report "could not start" as 2, like -r -p.
                error(message, next_step="Run without --continue to start a new conversation.")
                raise typer.Exit(2)
            warning(
                message,
                next_step="Start without --continue, or pick a conversation with /sessions.",
            )
            raise typer.Exit(1)
        model = resume_session.model
    elif resume is not None and not resume_latest:
        resume_session = _resolve_resume_by_id(
            config.sessions_dir,
            resume,
            model=model,
            endpoint=endpoint_identity,
            headless=task is not None,
        )
        model = resume_session.model

    if model is None:
        model = config.default_model
    if task is not None:
        _chat_headless(
            config,
            config_path=ctx.obj.get("config_path"),
            base_url=base_url,
            model=model,
            task=task,
            api_key=api_key,
            system=system,
            resume=resume_latest,
            continued=resume_session,
            skip_permissions=dangerously_skip_permissions,
            accept_edits=accept_edits,
            plan_mode=plan_mode,
            json_output=json_output,
            coding_prompt=config.chat_coding_prompt if coding_prompt is None else coding_prompt,
        )
        return
    if model is None and (not sys.stdin.isatty() or not sys.stdout.isatty()):
        typer.echo("Pass a model name when not in a terminal: drove chat MODEL", err=True)
        raise typer.Exit(1)

    from drove.tui.go_transport import ClientError, binary_path, run_client

    try:
        client = binary_path()
    except ClientError as exc:
        error(
            str(exc),
            next_step=exc.next_step
            or "Install Go 1.25+ with `make install-go` (or https://go.dev/dl/).",
        )
        raise typer.Exit(2) from None
    if model is None:
        model = _select_model_from_endpoint(base_url, api_key, config.tui_theme, client)
        if model is None:
            raise typer.Exit()

    if resume_latest:
        resume_session = latest_session(config.sessions_dir, model, endpoint=endpoint_identity)
        if resume_session is None:
            warning(
                f"No saved sessions found for model '{model}' at this endpoint.",
                next_step=(
                    "Start without --resume. Use /sessions to assign an older conversation "
                    "with no saved endpoint."
                ),
            )
            raise typer.Exit(1)

    # Discovered even on --resume: a later /new in this run starts with it.
    project_context = discover_project_context(
        Path.cwd(),
        user_instructions=user_instructions_path(ctx.obj.get("config_path")),
        user_commands=user_commands_dir(ctx.obj.get("config_path")),
        user_skills=user_skills_dir(ctx.obj.get("config_path")),
        include_environment=config.chat_environment_context,
        include_coding_prompt=(
            config.chat_coding_prompt if coding_prompt is None else coding_prompt
        ),
        remembered=config.chat_project_context,
    )

    tui = GoChat(
        base_url=base_url,
        model=model,
        sessions_dir=config.sessions_dir,
        config_path=ctx.obj.get("config_path"),
        system_prompt=system,
        resume_session=resume_session,
        theme=config.tui_theme,
        api_key=api_key,
        skip_permissions=dangerously_skip_permissions,
        accept_edits=accept_edits,
        allow_all=config.chat_permissions == "allow-all",
        tool_permissions=config.chat_tool_permissions,
        plan_mode=plan_mode,
        project_context=project_context,
        notify=config.chat_notify,
        notify_after_seconds=config.chat_notify_after_seconds,
        history_file=config.chat_history_file,
        snapshots_dir=config.snapshots_dir if config.snapshots else None,
        update_check_file=config.update_check_file if config.check_updates else None,
    )
    with suppress_terminal_logging():
        try:
            run_client(tui, client)
        except ClientError as exc:
            # A disconnected renderer can leave the terminal output queue full.
            # Don't block shutdown trying to print the last diagnostic there.
            if sys.stderr.isatty() and not select.select([], [sys.stderr], [], 0.1)[1]:
                raise typer.Exit(1) from None
            error(
                str(exc),
                next_step=(
                    "Rebuild with `make install-go-chat`, clear DROVE_CHAT_BIN, "
                    "or remove ~/.local/bin/drove-chat."
                ),
            )
            raise typer.Exit(1) from None
    resume_command = (
        _chat_resume_command(
            tui.session.id,
            config_file=ctx.obj.get("config_file"),
            host=host,
            port=port,
            endpoint=endpoint_identity if endpoint else None,
        )
        if session_exists(config.sessions_dir, tui.session)
        else None
    )
    if tui.upgrade_requested is True:
        try:
            upgrade()
        finally:
            if resume_command is not None:
                _print_resume_command(resume_command)
    elif resume_command is not None:
        _print_resume_command(resume_command)


def _chat_headless(
    config: Config,
    *,
    config_path: Path | None = None,
    base_url: str,
    model: str | None,
    task: str,
    api_key: str | None,
    system: str | None,
    resume: bool,
    continued: Session | None = None,
    skip_permissions: bool,
    accept_edits: bool = False,
    plan_mode: bool = False,
    json_output: bool,
    coding_prompt: bool = False,
) -> NoReturn:
    """Run one task without the TUI and exit with the run's code (see drove.headless).

    *continued* is the session --continue already found for this directory.
    """
    import asyncio

    from drove.chat_commands import reasoning_options
    from drove.config import user_commands_dir, user_instructions_path, user_skills_dir
    from drove.headless import EXIT_INTERRUPTED, EXIT_USAGE, HeadlessRun, run_headless
    from drove.project_context import discover_project_context
    from drove.sessions import latest_session, session_endpoint
    from drove.tool_policy import parse_grants

    if model is None:
        error(
            "Headless chat needs a model.",
            next_step="Pass one (drove chat MODEL -p TASK) or set default_model.",
        )
        raise typer.Exit(EXIT_USAGE)
    if task == "-":
        if sys.stdin.isatty():
            error(
                "-p - reads the task from stdin, but stdin is a terminal.",
                next_step="Pipe the task in, e.g. git diff | drove chat MODEL -p -.",
            )
            raise typer.Exit(EXIT_USAGE)
        task = sys.stdin.read()
    if not task.strip():
        error("The task is empty.", next_step="Pass the task text to -p, or pipe it with -p -.")
        raise typer.Exit(EXIT_USAGE)
    resume_session = continued
    if resume:
        resume_session = latest_session(
            config.sessions_dir, model, endpoint=session_endpoint(base_url)
        )
        if resume_session is None:
            error(
                f"No saved sessions found for model '{model}' at this endpoint.",
                next_step="Run without --resume to start a new conversation.",
            )
            raise typer.Exit(EXIT_USAGE)
    cwd = Path.cwd().resolve()
    project_context = discover_project_context(
        cwd,
        user_instructions=user_instructions_path(config_path),
        user_commands=user_commands_dir(config_path),
        user_skills=user_skills_dir(config_path),
        include_environment=config.chat_environment_context,
        include_coding_prompt=coding_prompt,
        remembered=config.chat_project_context,
    )
    include_project = project_context.remembered == "always"
    skills = project_context.skills(include_project=include_project)
    skill_roots = tuple(dict.fromkeys(skill.directory for skill in skills))
    prefs = config.tui_reasoning.get(model, {})
    req_options = reasoning_options(prefs.get("effort"), prefs.get("thinking", True))

    run = HeadlessRun(
        base_url=base_url,
        model=model,
        task=task,
        sessions_dir=config.sessions_dir,
        api_key=api_key,
        system_prompt=system,
        context=project_context.text(include_project=include_project),
        resume_session=resume_session,
        grants=parse_grants(config.allowed_tools),
        skill_roots=skill_roots,
        request_options=req_options,
        skip_permissions=skip_permissions,
        accept_edits=accept_edits,
        plan_mode=plan_mode,
        json_output=json_output,
        ruff_check=config.chat_ruff_check,
        command_groups=tuple(config.chat_command_groups.get(str(cwd), ())),
        snapshots_dir=config.snapshots_dir if config.snapshots else None,
        auto_compact=config.tui_auto_compact,
        auto_compact_threshold=config.tui_auto_compact_threshold,
        cwd=cwd,
    )
    # stderr carries progress for scripts: keep httpx's per-request INFO lines out of it
    # unless -v asked for debug logging.
    httpx_logger = logging.getLogger("httpx")
    saved_level = httpx_logger.level
    if not logging.getLogger().isEnabledFor(logging.DEBUG):
        httpx_logger.setLevel(logging.WARNING)
    try:
        code = asyncio.run(run_headless(run))
    except KeyboardInterrupt:
        code = EXIT_INTERRUPTED
    finally:
        httpx_logger.setLevel(saved_level)
    raise typer.Exit(code)


def _select_model_from_endpoint(
    base_url: str, api_key: str | None, theme: str, client: Path
) -> str | None:
    """Fetch eligible models and show the Go keyboard picker."""
    from drove.chat_models import CatalogError, fetch_models
    from drove.cli.tui_logging import suppress_terminal_logging
    from drove.tui.go_transport import ClientError, pick_model

    try:
        models = fetch_models(base_url, api_key)
    except CatalogError as exc:
        error(str(exc), next_step="Check the endpoint, server and available chat models.")
        raise typer.Exit(1) from exc
    try:
        with suppress_terminal_logging():
            try:
                return pick_model(client, models, theme)
            except ClientError as exc:
                error(
                    str(exc),
                    next_step=(
                        "Rebuild with `make install-go-chat`, clear DROVE_CHAT_BIN, "
                        "or remove ~/.local/bin/drove-chat."
                    ),
                )
                raise typer.Exit(1) from None
    except KeyboardInterrupt:
        return None


observe_app = typer.Typer(
    help="Browse logged API requests and responses.",
    invoke_without_command=True,
    no_args_is_help=False,
)
app.add_typer(observe_app, name="observe")


def _run_go_observe(config: Config, model: str | None) -> None:
    """Show the Go request browser, or exit with a clear next step."""
    from drove.cli.tui_logging import suppress_terminal_logging
    from drove.go_screens import (
        ScreenFailed,
        ScreenUnavailable,
        is_terminal,
        run_observe,
    )

    if not is_terminal():
        if not config.observe_dir.exists():
            warning(
                "No observe logs found.",
                next_step=(
                    "Run drove config observe true, then make some requests."
                    if not config.observe
                    else "Make some requests through drove, then open observe again."
                ),
            )
            raise typer.Exit(1)
        error(
            "drove observe requires an interactive terminal.",
            next_step="Use `drove observe web` to browse logs in a browser.",
        )
        raise typer.Exit(1)
    try:
        with suppress_terminal_logging():
            run_observe(
                config.observe_dir, model, logging_enabled=config.observe, theme=config.tui_theme
            )
    except ScreenUnavailable as exc:
        error(
            f"The Go request browser is unavailable: {exc}.",
            next_step=exc.next_step
            or "Use `drove observe web` or install Go with `make install-go`.",
        )
        raise typer.Exit(1) from None
    except ScreenFailed as exc:
        error(
            str(exc),
            next_step=(
                "Rebuild with `make install-go-chat`, clear DROVE_CHAT_BIN, "
                "or use `drove observe web`."
            ),
        )
        raise typer.Exit(1) from None


@observe_app.callback()
def _observe_default(
    ctx: typer.Context,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Filter by model name."),
    ] = None,
) -> None:
    """Browse logged API requests and responses.

    Enable observation logging by setting `observe = true` in config.
    Logs are stored in the observe_dir (default ~/.local/share/drove/observe/).

    Run with no subcommand to open the TUI browser, or use `drove observe web`
    to start a web interface.

    Examples:

        drove observe                    # TUI, all models

        drove observe -m mymodel         # TUI, filter by model

        drove observe web                # web UI

        drove observe -m mymodel web     # web UI, filter by model
    """
    ctx.ensure_object(dict)
    ctx.obj["observe_model"] = model

    if ctx.invoked_subcommand is not None:
        return

    config = ctx.obj["config"]
    _run_go_observe(config, model)


@observe_app.command()
def web(
    ctx: typer.Context,
    host: Annotated[str, typer.Option(help="Listen host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Listen port.")] = 8877,
) -> None:
    """Start a web UI for browsing observe logs.

    Examples:

        drove observe web
        drove observe web --port 9090
    """
    import uvicorn

    from drove.observe_web import create_observe_app

    config = ctx.obj["config"]
    model: str | None = ctx.obj.get("observe_model")

    if not config.observe_dir.exists():
        warning(
            "No observe logs found.",
            next_step=(
                "Run drove config observe true, then make some requests."
                if not config.observe
                else "Make some requests through drove, then open observe again."
            ),
        )
        raise typer.Exit(1)

    banner()
    web_app = create_observe_app(config.observe_dir, model=model)
    info(f"Observe web UI: http://{host}:{port}")
    uvicorn.run(web_app, host=host, port=port, log_level="warning")


@app.command("init")
def init_config(
    ctx: typer.Context,
    force: Annotated[
        bool, typer.Option("--force", "-f", help="Overwrite existing config.")
    ] = False,
    auto_tune: Annotated[
        bool,
        typer.Option(
            "--auto-tune/--no-auto-tune",
            help=(
                "Detect the host (Apple Silicon unified memory, Linux CUDA/ROCm GPU or CPU) "
                "and write tuned defaults."
            ),
        ),
    ] = False,
) -> None:
    """Create the config file at its default location with all default values.

    Writes to ~/.config/drove/config.toml (or the path from --config / DROVE_CONFIG).
    With --auto-tune, hardware-tuned values for Apple Silicon or Linux hosts are written
    explicitly and runtime auto-tuning is enabled.
    """
    cfg_path: Path = ctx.obj["config_path"]

    if cfg_path.exists() and not force:
        warning(
            f"Config already exists: {cfg_path}", next_step="Use drove init --force to overwrite."
        )
        raise typer.Exit(1)

    banner()
    from drove.config import write_default_config

    hw = detect_hardware() if auto_tune else None
    try:
        conf = write_default_config(cfg_path, hardware=hw)
    except OSError as exc:
        error(
            f"Could not write configuration: {exc}",
            next_step="Check the config path and permissions.",
        )
        raise typer.Exit(1) from exc
    out = console()
    summary_rows: list[tuple[str, object]] = [
        ("Config", cfg_path),
        ("Models", conf.models_dir),
        ("Listen", f"{conf.listen_host}:{conf.listen_port}"),
        ("Idle timeout", f"{conf.idle_timeout_seconds} seconds"),
    ]
    if hw is not None and hw.is_apple_silicon:
        summary_rows.append(
            (
                "Apple Silicon",
                f"{hw.chip_brand or 'arm64'} · max_memory={conf.max_memory} · flash_attn=on",
            )
        )
    elif hw is not None and hw.is_linux:
        accel = hw.gpu_name or "CPU"
        budget = (
            f"max_memory={conf.max_memory}" if conf.max_memory != "0" else "max_loaded_models=1"
        )
        summary_rows.append(("Auto-tuned", f"{accel} · {budget} · flash_attn=on"))
    fields(out, summary_rows)
    success(
        f"Config written to {cfg_path}.", next_step="Review drove config, then start drove server."
    )


@app.command()
def acp(
    ctx: typer.Context,
    dangerously_skip_permissions: Annotated[
        bool,
        typer.Option(
            "--dangerously-skip-permissions",
            help="Allow every tool call without asking the client.",
        ),
    ] = False,
    accept_edits: Annotated[
        bool,
        typer.Option(
            "--accept-edits",
            help="Auto-approve write_file and edit_file inside the working directory.",
        ),
    ] = False,
    plan: Annotated[
        bool,
        typer.Option(
            "--plan",
            help="Start in read-only plan mode (blocks write_file, edit_file, shell_execute).",
        ),
    ] = False,
) -> None:
    """Run drove's chat agent over the Agent Client Protocol on stdio."""
    import asyncio

    from drove.acp import serve

    asyncio.run(
        serve(
            ctx.obj["config_path"],
            dangerously_skip_permissions,
            accept_edits=accept_edits,
            plan_mode=plan,
        )
    )
