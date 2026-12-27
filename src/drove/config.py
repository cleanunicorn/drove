"""Global configuration loaded from TOML file with env var overrides."""

from __future__ import annotations

import errno
import math
import os
import re
import stat
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import tomli_w
from pydantic import Field, ValidationError, field_validator
from pydantic_core import ErrorDetails
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    SettingsError,
    TomlConfigSettingsSource,
)

from drove.atomic_write import write_text_atomic

if TYPE_CHECKING:
    from drove.hardware import HardwareProfile

DEFAULT_TUI_THEME = "drove"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "drove" / "config.toml"
LEGACY_CONFIG_PATH = Path.home() / ".config" / "vllama" / "config.toml"
DEFAULT_MODELS_DIR = Path.home() / ".local" / "share" / "drove" / "models"
DEFAULT_SESSIONS_DIR = Path.home() / ".local" / "share" / "drove" / "sessions"
DEFAULT_CHAT_HISTORY_FILE = Path.home() / ".local" / "share" / "drove" / "chat-history.json"
DEFAULT_OBSERVE_DIR = Path.home() / ".local" / "share" / "drove" / "observe"
DEFAULT_PROMPT_CACHE_DIR = Path.home() / ".local" / "share" / "drove" / "prompt-cache"
DEFAULT_BENCHMARKS_DIR = Path.home() / ".local" / "share" / "drove" / "benchmarks"
DEFAULT_SNAPSHOTS_DIR = Path.home() / ".local" / "share" / "drove" / "snapshots"
DEFAULT_UPDATE_CHECK_FILE = Path.home() / ".local" / "share" / "drove" / "update-check.json"

# Module-level mutable so load_config() can point to a custom path
_config_path: Path = DEFAULT_CONFIG_PATH

_SIZE_UNITS = {
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
}


def parse_size(value: str | int) -> int:
    """Parse a human-readable size ('24GB', '16GiB', '512 MB', plain bytes) to bytes.

    Decimal units (KB, MB, GB, TB) use powers of 1000; binary units
    (KiB, MiB, GiB, TiB) use powers of 1024. A bare number means bytes.
    """
    if isinstance(value, int):
        return value
    text = value.strip().lower().replace(" ", "")
    if not text:
        return 0
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([kmgt]i?b|b)?", text)
    if match is None:
        raise ValueError(
            f"Invalid size '{value}'. Use a number of bytes or a unit suffix, e.g. '24GB', '16GiB'."
        )
    number, unit = match.groups()
    return int(float(number) * _SIZE_UNITS[unit or "b"])


class LlamaServerDefaults(BaseSettings):
    """Default llama-server args applied to all models (overridable per-model)."""

    model_config = SettingsConfigDict(env_prefix="DROVE_LLAMA_")

    n_gpu_layers: int = -1
    threads: int | None = None
    flash_attn: str | None = None
    cache_reuse: int | None = None
    cache_ram: int | None = None
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    no_warmup: bool | None = None
    mlock: bool | None = None

    @field_validator("flash_attn", mode="before")
    @classmethod
    def _coerce_flash_attn(cls, v: Any) -> str | None:
        if v is None:
            return None
        if isinstance(v, bool):
            return "on" if v else "off"
        return str(v)


ChatHint = Literal["send", "newline", "commands", "details", "stop"]
# A remembered answer to "load this folder's AGENTS.md?" in drove chat.
ProjectContextChoice = Literal["always", "never"]
ChatNotify = Literal["bell", "system", "off"]
ChatPermissions = Literal["ask", "allow-all"]
# The settings and choices of /permissions. tool_policy.TOOL_CATEGORIES groups them.
ChatPermissionSetting = Literal[
    "read_files",
    "read_file",
    "list_files",
    "search_files",
    "explore_codebase",
    "edit_files",
    "write_file",
    "edit_file",
    "shell_execute",
    "terminal",
    "fetch_url",
]
ChatAccess = Literal["allow", "ask", "once"]
ReasoningEffort = Literal["low", "medium", "high"]
ThinkingDisplay = Literal["show", "fold", "hide"]


class ChatReasoning(TypedDict, total=False):
    """One model's saved chat reasoning choices; an absent key means "send nothing"."""

    effort: ReasoningEffort
    thinking: bool


class ModelCost(TypedDict, total=False):
    """Per-model token pricing in USD per 1M tokens."""

    input: float
    output: float


class Config(BaseSettings):
    """Global drove configuration.

    Source priority (highest → lowest):
      1. Environment variables (DROVE_*)
      2. TOML config file
      3. Field defaults
    """

    model_config = SettingsConfigDict(
        env_prefix="DROVE_",
        env_nested_delimiter="__",
        extra="ignore",
        toml_file=str(DEFAULT_CONFIG_PATH),
    )

    models_dir: Path = DEFAULT_MODELS_DIR
    default_model: str | None = None
    sessions_dir: Path = DEFAULT_SESSIONS_DIR
    # Sent chat messages recalled with Up/Down and Ctrl+R, kept across launches.
    chat_history_file: Path = DEFAULT_CHAT_HISTORY_FILE
    observe: bool = False
    observe_dir: Path = DEFAULT_OBSERVE_DIR
    # Observe records older than this are deleted at startup and hourly; 0 = keep forever.
    observe_max_age_days: int = Field(default=30, ge=0)
    listen_host: str = "0.0.0.0"
    listen_port: int = 8080
    # Chat tool grants (tool_policy.Grant tokens); bare tool names are ignored.
    allowed_tools: list[str] = []
    runtimes_dir: Path = Path.home() / ".local" / "share" / "drove" / "runtimes"
    runtime: str = "auto"
    llama_server_bin: str = "llama-server"
    startup_timeout_seconds: int = 300  # max wait for llama-server to become healthy
    speech_timeout_seconds: int = Field(default=600, gt=0)  # read timeout for buffered speech
    idle_timeout_seconds: int = Field(default=1800, ge=0)  # 30 minutes; 0 = never unload on idle
    max_loaded_models: int = 1
    max_memory: str = "0"  # combined memory budget for loaded models, e.g. "24GB"; "0" = unlimited
    # Opt-in hardware auto-tuning on Apple Silicon and Linux: layer detected
    # llama-server defaults (Flash Attention, KV reuse, host prompt cache,
    # physical/P-core threads, GPU batch sizes) beneath [llama_server], and lift
    # the single-model cap to a GPU/RAM weight budget when neither
    # max_loaded_models nor max_memory is set. Off by default so upgrades keep
    # their behaviour; `drove init --auto-tune` or `drove tune --apply` turn it on.
    auto_tune: bool = False
    # Persist each model's prompt (KV) cache to disk across idle shutdowns, so a
    # woken model does not have to re-process a prompt it already saw. On by
    # default; the TTL is what keeps the cache directory from growing forever.
    prompt_cache: bool = True
    prompt_cache_dir: Path = DEFAULT_PROMPT_CACHE_DIR
    prompt_cache_ttl_seconds: int = 3600  # discard cache files older than this; 0 = never expire
    prompt_cache_timeout_seconds: int = 60  # max wait for a single save/restore call
    # Latest verified `drove tune --bench` result per model, reused by --apply-last.
    benchmarks_dir: Path = DEFAULT_BENCHMARKS_DIR
    llama_server_host: str = "127.0.0.1"
    tui_theme: str = DEFAULT_TUI_THEME
    tui_completed_hints: list[ChatHint] = []
    # drove chat: summarise older turns after a reply once the reported context use
    # reaches this fraction of the model's context length. Off by default; needs an
    # endpoint that reports both token usage and the context length.
    tui_auto_compact: bool = True
    tui_auto_compact_threshold: float = Field(default=0.85, gt=0, le=1)
    # drove chat: start each conversation with cwd, git root, OS and date.
    chat_environment_context: bool = True
    # drove chat: include concise built-in coding agent guidelines in the system message.
    chat_coding_prompt: bool = True
    chat_ruff_check: bool = False
    # What each interactive drove chat conversation starts with: "ask" before tool calls
    # that need approval, or "allow-all" to run them all. /permissions overrides it for
    # one conversation. Headless and ACP runs ignore it and need their explicit flag.
    chat_permissions: ChatPermissions = "ask"
    chat_tool_permissions: dict[ChatPermissionSetting, ChatAccess] = {}
    chat_command_groups: dict[str, list[Literal["git", "ruff", "pytest"]]] = {}
    # drove chat: remembered answers to loading a folder's AGENTS.md / CLAUDE.md,
    # keyed by the folder's git root (or the directory, outside a repository).
    chat_project_context: dict[str, ProjectContextChoice] = {}
    # How drove chat signals a turn that ran longer than chat_notify_after_seconds:
    # "bell" rings the terminal bell, "system" sends a desktop notification
    # (notify-send / osascript, bell when missing), "off" stays silent.
    chat_notify: ChatNotify = "bell"
    chat_notify_after_seconds: int = Field(default=30, gt=0)
    # How drove chat shows a reply's thinking: in full, folded to one line, or hidden.
    tui_thinking_display: ThinkingDisplay = "fold"
    # drove chat's side pane (F2, /pane): context gauge and live facts, shown only on
    # terminals at least 120 columns wide.
    tui_side_pane: bool = False
    # Per-model chat reasoning choices (/effort, /thinking), keyed by model name.
    tui_reasoning: dict[str, ChatReasoning] = {}
    # Optional per-model token pricing in USD per 1M tokens ({input, output}), keyed by model name.
    chat_model_costs: dict[str, ModelCost] = {}
    # drove chat snapshots its working directory before each user message so /undo
    # and /diff can restore and show file changes; one private git repo per directory.
    snapshots: bool = True
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR
    # drove chat: check GitHub for a newer drove release at most once every 24 hours.
    check_updates: bool = True
    update_check_file: Path = DEFAULT_UPDATE_CHECK_FILE

    # A factory, not an instance: DROVE_LLAMA_* is then read (and can fail) in
    # load_config() rather than at import time.
    llama_server: LlamaServerDefaults = Field(default_factory=LlamaServerDefaults)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Priority: init kwargs > env vars > TOML file > defaults
        return (init_settings, env_settings, TomlConfigSettingsSource(settings_cls))

    @field_validator(
        "models_dir",
        "runtimes_dir",
        "sessions_dir",
        "chat_history_file",
        "observe_dir",
        "prompt_cache_dir",
        "benchmarks_dir",
        "snapshots_dir",
        "update_check_file",
        mode="before",
    )
    @classmethod
    def expand_path(cls, v: Any) -> Path:
        # Raise ValueError, not TypeError/RuntimeError, so a bad path is a validation error.
        try:
            return Path(v).expanduser()
        except TypeError as exc:
            raise ValueError(f"Invalid path {v!r}; use a string such as '~/models'.") from exc
        except RuntimeError as exc:
            raise ValueError(f"Cannot expand '~' in {v!r}: unknown user or home.") from exc

    @field_validator("default_model")
    @classmethod
    def normalize_default_model(cls, value: str | None) -> str | None:
        return value if value is not None and value.strip() else None

    @field_validator("max_memory", mode="before")
    @classmethod
    def validate_max_memory(cls, v: Any) -> str:
        text = str(v)
        parse_size(text)  # raises ValueError on invalid input
        return text

    @field_validator("chat_tool_permissions")
    @classmethod
    def validate_chat_tool_permissions(
        cls, v: dict[ChatPermissionSetting, ChatAccess]
    ) -> dict[ChatPermissionSetting, ChatAccess]:
        for setting, access in v.items():
            if access == "once" and setting != "terminal":
                raise ValueError(f"'once' only works for terminal, not {setting}")
        return v

    @field_validator("chat_model_costs")
    @classmethod
    def validate_chat_model_costs(cls, v: dict[str, ModelCost]) -> dict[str, ModelCost]:
        for model, rates in v.items():
            for field_name in ("input", "output"):
                if field_name in rates:
                    rate = rates[field_name]
                    if (
                        isinstance(rate, bool)
                        or not isinstance(rate, int | float)
                        or not math.isfinite(rate)
                        or rate < 0
                    ):
                        raise ValueError(
                            f"chat_model_costs[{model!r}].{field_name} "
                            "must be a non-negative number."
                        )
        return v

    @property
    def max_memory_bytes(self) -> int:
        return parse_size(self.max_memory)


class _InitOnlySources(BaseSettings):
    """Mixin: validate explicit (init) values only, never env vars or files."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


class _FileLlamaServerDefaults(_InitOnlySources, LlamaServerDefaults):
    """``LlamaServerDefaults`` validated from explicit values only (no ``DROVE_LLAMA_*``)."""


class _FileConfig(_InitOnlySources, Config):
    """``Config`` validated from explicit values only: no env vars, no TOML source.

    Used to check what is (or would be) in the file, and for true defaults.
    """

    model_config = SettingsConfigDict(toml_file=None)

    llama_server: _FileLlamaServerDefaults = Field(default_factory=_FileLlamaServerDefaults)


class ConfigError(ValueError):
    """A config file or ``DROVE_*`` value that cannot be loaded or saved, said plainly."""

    def __init__(self, message: str, next_step: str | None = None) -> None:
        super().__init__(message)
        self.next_step = next_step


def resolve_config_path(path: Path | None = None) -> Path:
    """Return the config file to use: *path*, else ``$DROVE_CONFIG``, else the default."""
    if path is not None:
        return _expand_config_path(path, "--config")
    env_path = os.environ.get("DROVE_CONFIG")
    if env_path:
        return _expand_config_path(Path(env_path), "DROVE_CONFIG")
    return DEFAULT_CONFIG_PATH


def _expand_config_path(path: Path, source: str) -> Path:
    try:
        return path.expanduser()
    except RuntimeError as exc:
        raise ConfigError(
            f"Cannot expand '~' in config path {str(path)!r} from {source}: unknown user or home.",
            next_step=f"Pass an absolute path in {source}.",
        ) from exc


def load_config(path: Path | None = None) -> Config:
    """Load config from TOML file (if it exists), then apply env var overrides.

    Raises ConfigError naming the file or ``DROVE_*`` variable and the key at fault.
    """
    config_path = resolve_config_path(path)
    _migrate_legacy_config(config_path)
    data = read_config_file(config_path)  # surfaces TOML syntax errors with the path
    # Point the TOML source at the requested file by temporarily updating model_config
    Config.model_config["toml_file"] = str(config_path)
    try:
        return Config()
    except (ValidationError, SettingsError) as exc:
        _validate_file_data(data, config_path)  # blame the file first, if it is at fault
        raise _env_error(exc) from exc


def read_config_file(path: Path | None = None) -> dict[str, Any]:
    """Return the raw TOML mapping of the config file ({} when it does not exist)."""
    config_path = resolve_config_path(path)
    if not config_path.exists():
        return {}
    try:
        return tomllib.loads(config_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(
            f"Config file {config_path} is not valid TOML: {exc}.",
            next_step=f"Fix the syntax in {config_path}, or reset it: drove init --force",
        ) from exc


def set_config_value(key: str, value: Any, path: Path | None = None) -> None:
    """Write one key (``name`` or ``llama_server.name``) into the config file.

    Every other key keeps its file value; env overrides and defaults are never
    written. The merged file is validated first, so an invalid value, or another
    invalid key already in the file, raises ConfigError and leaves the file as is.
    A value that normalizes to None (an empty ``default_model``) removes the key.
    """
    section, _, name = key.rpartition(".")
    model: type[BaseSettings] = _FileLlamaServerDefaults if section else _FileConfig
    if section not in ("", "llama_server") or name not in model.model_fields:
        raise ValueError(f"Unknown config key '{key}'.")
    config_path = resolve_config_path(path)
    data = read_config_file(config_path)
    table = data
    if section:
        nested = data.setdefault(section, {})
        if not isinstance(nested, dict):
            raise ConfigError(f"Config file {config_path}: '{section}' must be a table.")
        table = nested
    table[name] = value
    validated: BaseSettings = _validate_file_data(data, config_path)
    if section:
        validated = getattr(validated, section)
    stored = getattr(validated, name)
    if stored is None:
        del table[name]
    else:
        table[name] = str(stored) if isinstance(stored, Path) else stored
    _write_config_file(data, config_path)


def add_allowed_tool(entry: str, path: Path | None = None) -> None:
    """Append a chat tool grant to the file's ``allowed_tools``.

    *entry* is a token from ``tool_policy.Grant.token()``; bare tool names are
    ignored by the approval policy. Env-provided entries are never copied in.
    """
    tools = read_config_file(path).get("allowed_tools", [])
    if not isinstance(tools, list):
        tools = []
    if entry not in tools:
        set_config_value("allowed_tools", [*tools, entry], path)


def save_chat_permissions(
    allow_all: bool, access: Mapping[str, str], path: Path | None = None
) -> None:
    """Make the choices from /permissions the default for new conversations."""
    # Never publish a new set of exceptions with the old Allow all switch.
    config_path = resolve_config_path(path)
    data = read_config_file(config_path)
    data["chat_permissions"] = "allow-all" if allow_all else "ask"
    data["chat_tool_permissions"] = dict(access)
    _validate_file_data(data, config_path)
    _write_config_file(data, config_path)


def save_tui_completed_hints(hints: list[ChatHint], path: Path | None = None) -> None:
    """Persist chat tip progress without rewriting any other key."""
    set_config_value("tui_completed_hints", sorted(hints), path)


def save_project_context_choice(
    root: Path, choice: ProjectContextChoice, path: Path | None = None
) -> None:
    """Remember whether drove chat loads *root*'s instruction files, keeping other folders."""
    choices = read_config_file(path).get("chat_project_context", {})
    if not isinstance(choices, dict):
        choices = {}
    set_config_value("chat_project_context", {**choices, str(root): choice}, path)


def user_instructions_path(path: Path | None = None) -> Path:
    """The user's own chat instructions: ``AGENTS.md`` beside the config file."""
    return resolve_config_path(path).parent / "AGENTS.md"


def user_commands_dir(path: Path | None = None) -> Path:
    """The user's custom chat commands: ``commands/*.md`` beside the config file."""
    return resolve_config_path(path).parent / "commands"


def user_skills_dir(path: Path | None = None) -> Path:
    """The user's chat skills: ``skills/<name>/SKILL.md`` beside the config file."""
    return resolve_config_path(path).parent / "skills"


def save_chat_reasoning(
    model: str,
    effort: ReasoningEffort | None,
    thinking: bool,
    path: Path | None = None,
) -> None:
    """Persist *model*'s chat reasoning choices without rewriting any other key.

    Defaults (no effort, thinking on) are stored by removing the model's entry.
    Env-provided entries are never copied into the file.
    """
    saved = read_config_file(path).get("tui_reasoning", {})
    prefs: dict[str, Any] = dict(saved) if isinstance(saved, dict) else {}
    entry: dict[str, Any] = {}
    if effort is not None:
        entry["effort"] = effort
    if not thinking:
        entry["thinking"] = False
    if entry:
        prefs[model] = entry
    else:
        prefs.pop(model, None)
    set_config_value("tui_reasoning", prefs, path)


def write_default_config(
    path: Path | None = None,
    *,
    hardware: HardwareProfile | None = None,
) -> Config:
    """Overwrite the config file with every setting at its built-in default.

    When *hardware* is an Apple Silicon profile, hardware-tuned values for
    unified-memory residency and Metal execution are layered onto the defaults.
    Env overrides are ignored: this is what ``drove init`` writes.
    """
    defaults = _FileConfig()
    data: dict[str, Any] = {
        "models_dir": str(defaults.models_dir),
        "sessions_dir": str(defaults.sessions_dir),
        "chat_history_file": str(defaults.chat_history_file),
        "observe": defaults.observe,
        "observe_dir": str(defaults.observe_dir),
        "observe_max_age_days": defaults.observe_max_age_days,
        "listen_host": defaults.listen_host,
        "listen_port": defaults.listen_port,
        "allowed_tools": defaults.allowed_tools,
        "runtimes_dir": str(defaults.runtimes_dir),
        "runtime": defaults.runtime,
        "llama_server_bin": defaults.llama_server_bin,
        "startup_timeout_seconds": defaults.startup_timeout_seconds,
        "speech_timeout_seconds": defaults.speech_timeout_seconds,
        "idle_timeout_seconds": defaults.idle_timeout_seconds,
        "max_loaded_models": defaults.max_loaded_models,
        "max_memory": defaults.max_memory,
        "auto_tune": defaults.auto_tune,
        "prompt_cache": defaults.prompt_cache,
        "prompt_cache_dir": str(defaults.prompt_cache_dir),
        "prompt_cache_ttl_seconds": defaults.prompt_cache_ttl_seconds,
        "prompt_cache_timeout_seconds": defaults.prompt_cache_timeout_seconds,
        "benchmarks_dir": str(defaults.benchmarks_dir),
        "llama_server_host": defaults.llama_server_host,
        "tui_theme": defaults.tui_theme,
        "tui_completed_hints": defaults.tui_completed_hints,
        "tui_auto_compact": defaults.tui_auto_compact,
        "tui_auto_compact_threshold": defaults.tui_auto_compact_threshold,
        "chat_environment_context": defaults.chat_environment_context,
        "chat_coding_prompt": defaults.chat_coding_prompt,
        "chat_ruff_check": defaults.chat_ruff_check,
        "chat_permissions": defaults.chat_permissions,
        "chat_tool_permissions": defaults.chat_tool_permissions,
        "chat_command_groups": defaults.chat_command_groups,
        "chat_project_context": defaults.chat_project_context,
        "chat_notify": defaults.chat_notify,
        "chat_notify_after_seconds": defaults.chat_notify_after_seconds,
        "tui_thinking_display": defaults.tui_thinking_display,
        "tui_side_pane": defaults.tui_side_pane,
        "tui_reasoning": defaults.tui_reasoning,
        "chat_model_costs": defaults.chat_model_costs,
        "snapshots": defaults.snapshots,
        "snapshots_dir": str(defaults.snapshots_dir),
        "check_updates": defaults.check_updates,
        "update_check_file": str(defaults.update_check_file),
        "llama_server": {
            k: v for k, v in defaults.llama_server.model_dump().items() if v is not None
        },
    }
    if hardware is not None:
        overrides = hardware.recommended_config_overrides()
        llama_overrides = overrides.pop("llama_server", None)
        data.update(overrides)
        if isinstance(llama_overrides, dict):
            data["llama_server"].update(llama_overrides)
    config_path = resolve_config_path(path)
    validated = _validate_file_data(data, config_path)
    _write_config_file(data, config_path)
    return validated


def _write_config_file(data: dict[str, Any], config_path: Path) -> None:
    _write_config_text(tomli_w.dumps(data), config_path)


def _write_config_text(text: str, config_path: Path) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists() and not config_path.is_file():
        # A pipe such as /dev/stdout has no path to resolve, and root could replace
        # /dev/null for the whole system.
        config_path.write_bytes(text.encode())
        return
    # Keep a config that is linked from elsewhere, such as a dotfiles repository.
    target = config_path.resolve() if config_path.is_symlink() else config_path
    if _replaceable(target):
        try:
            write_text_atomic(target, text, mode=0o666, keep_mode=True)
            return
        except OSError as error:
            # A single file mounted into a container cannot be replaced, and neither can
            # one in a read-only directory. Such a file can still be writable. If not, or
            # if the directory is missing, this error names the config.
            direct = (errno.EBUSY, errno.EACCES, errno.EPERM, errno.EROFS, errno.ENOENT)
            if error.errno not in direct:
                raise
    target.write_bytes(text.encode())


def _replaceable(target: Path) -> bool:
    """Whether a new file in place of *target* keeps its owner, links, ACL and write protection."""
    try:
        info = target.stat()
    except FileNotFoundError:
        return True
    # Only Linux exposes the ACLs we check below through os.listxattr.
    listxattr = getattr(os, "listxattr", None)
    if sys.platform != "linux" or listxattr is None:
        return False
    folder = target.parent.stat()  # New files take the group of a setgid directory.
    group = folder.st_gid if folder.st_mode & stat.S_ISGID else os.getegid()
    ours = (info.st_uid, info.st_gid) == (os.geteuid(), group)
    if not ours or info.st_nlink != 1 or not os.access(target, os.W_OK):
        return False
    try:
        # SELinux labels new files. Other attributes would be lost on replacement.
        if any(name != "security.selinux" for name in listxattr(target)):
            return False
        # New files also take the default ACL of their directory.
        return "system.posix_acl_default" not in listxattr(target.parent)
    except OSError, NotImplementedError:
        return False  # Keep the original file if either check failed.


def _validate_file_data(data: dict[str, Any], config_path: Path) -> _FileConfig:
    """Validate file values alone (no env); raise ConfigError naming the bad keys."""
    try:
        return _FileConfig(**data)
    except ValidationError as exc:
        problems = "; ".join(f"{_error_key(err)}: {_error_message(err)}" for err in exc.errors())
        raise ConfigError(
            f"Invalid config file {config_path}: {problems}.",
            next_step=f"Set a valid value with drove config <key> <value>, or edit {config_path}.",
        ) from exc


def _env_error(exc: ValidationError | SettingsError) -> ConfigError:
    """Describe a load failure the file is not responsible for: a bad ``DROVE_*`` value."""
    if isinstance(exc, ValidationError):
        keys = [_error_key(err) for err in exc.errors()]
        details = "; ".join(_error_message(err) for err in exc.errors())
    else:
        match = re.search(r'field "(\w+)"', str(exc))
        keys = [match.group(1)] if match else []
        details = "not valid JSON" if match else str(exc)
    names = list(dict.fromkeys(name for key in keys for name in _env_names(key))) or ["DROVE_*"]
    return ConfigError(
        f"Invalid environment variable {', '.join(names)} ({', '.join(keys) or 'unknown key'}): "
        f"{details}.",
        next_step="Fix or unset the variable; DROVE_* values override config.toml.",
    )


def _error_key(err: ErrorDetails) -> str:
    """Dotted config key of a validation error (``llama_server.`` added for its fields)."""
    key = ".".join(str(part) for part in err["loc"])
    return f"llama_server.{key}" if key in LlamaServerDefaults.model_fields else key


def _error_message(err: ErrorDetails) -> str:
    return err["msg"].removeprefix("Value error, ").rstrip(".")


def _env_names(key: str) -> list[str]:
    """Return the set ``DROVE_*`` variables that can supply *key* (env names ignore case)."""
    root, _, rest = key.partition(".")
    candidates = [f"DROVE_{root}"]  # the whole field, e.g. a JSON list or object
    if root == "llama_server" and rest:
        leaf = rest.partition(".")[0]
        candidates = [f"DROVE_LLAMA_SERVER__{leaf}", f"DROVE_LLAMA_{leaf}", *candidates]
    present = {name.upper(): name for name in os.environ}
    return [present[c.upper()] for c in candidates if c.upper() in present]


def _migrate_legacy_config(config_path: Path) -> None:
    """Move ~/.config/vllama/config.toml to ~/.config/drove/config.toml on first run."""
    if config_path != DEFAULT_CONFIG_PATH:
        return
    if config_path.exists() or not LEGACY_CONFIG_PATH.exists():
        return

    _write_config_text(LEGACY_CONFIG_PATH.read_text(encoding="utf-8"), config_path)
    print(f"[drove] migrated config from {LEGACY_CONFIG_PATH} to {config_path}")
