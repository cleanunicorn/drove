"""Tests for global config loading."""

from __future__ import annotations

import contextlib
import errno
import os
import resource
import struct
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import Mock

import pytest
import tomli_w

from drove.config import (
    ChatAccess,
    ChatPermissionSetting,
    ConfigError,
    _write_config_file,
    load_config,
    parse_size,
    resolve_config_path,
    save_chat_permissions,
    save_chat_reasoning,
    save_tui_completed_hints,
    set_config_value,
    write_default_config,
)
from drove.tool_policy import PER_CALL_TOOLS, READ_TOOLS, TOOL_CATEGORIES, Access


def test_defaults(tmp_path: Path) -> None:
    """Config has sensible defaults when no file or env vars exist."""
    cfg = load_config(tmp_path / "nonexistent.toml")
    assert cfg.listen_port == 8080
    assert cfg.idle_timeout_seconds == 1800
    assert cfg.speech_timeout_seconds == 600
    assert cfg.llama_server_bin == "llama-server"
    assert cfg.tui_theme == "drove"


def test_default_theme_and_explicit_preference(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("DROVE_TUI_THEME", raising=False)
    path = tmp_path / "config.toml"
    write_default_config(path)
    assert tomllib.loads(path.read_text())["tui_theme"] == "drove"
    path.write_text('tui_theme = "textual-dark"\n')
    assert load_config(path).tui_theme == "textual-dark"


def test_toml_overrides_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_bytes(
        tomli_w.dumps(
            {"listen_port": 9090, "idle_timeout_seconds": 600, "speech_timeout_seconds": 900}
        ).encode()
    )
    cfg = load_config(cfg_file)
    assert cfg.listen_port == 9090
    assert cfg.idle_timeout_seconds == 600
    assert cfg.speech_timeout_seconds == 900


def test_env_var_overrides_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_bytes(
        tomli_w.dumps({"listen_port": 9090, "speech_timeout_seconds": 900}).encode()
    )
    monkeypatch.setenv("DROVE_LISTEN_PORT", "7777")
    monkeypatch.setenv("DROVE_SPEECH_TIMEOUT_SECONDS", "1200")
    cfg = load_config(cfg_file)
    assert cfg.listen_port == 7777
    assert cfg.speech_timeout_seconds == 1200


def test_models_dir_expands_home(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_bytes(tomli_w.dumps({"models_dir": "~/mymodels"}).encode())
    cfg = load_config(cfg_file)
    assert not str(cfg.models_dir).startswith("~")
    assert cfg.models_dir == Path.home() / "mymodels"


def test_save_and_reload(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    set_config_value("listen_port", 1234, cfg_file)
    set_config_value("speech_timeout_seconds", 2400, cfg_file)

    reloaded = load_config(cfg_file)
    assert reloaded.listen_port == 1234
    assert reloaded.speech_timeout_seconds == 2400


@pytest.mark.parametrize("value", [0, -1])
def test_speech_timeout_must_be_positive(tmp_path: Path, value: int) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_bytes(tomli_w.dumps({"speech_timeout_seconds": value}).encode())
    with pytest.raises(ConfigError, match="speech_timeout_seconds"):
        load_config(cfg_file)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0", 0),
        ("", 0),
        ("1024", 1024),
        ("500b", 500),
        ("24GB", 24 * 1000**3),
        ("16GiB", 16 * 1024**3),
        ("512 MB", 512 * 1000**2),
        ("1.5gib", int(1.5 * 1024**3)),
        (2048, 2048),
    ],
)
def test_parse_size(value: str | int, expected: int) -> None:
    assert parse_size(value) == expected


@pytest.mark.parametrize("value", ["24 gigabytes", "GB", "-1GB", "1..5GB"])
def test_parse_size_invalid(value: str) -> None:
    with pytest.raises(ValueError, match="Invalid size"):
        parse_size(value)


def test_max_memory_defaults_to_unlimited(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "nonexistent.toml")
    assert cfg.max_memory == "0"
    assert cfg.max_memory_bytes == 0


def test_max_memory_from_toml(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_bytes(tomli_w.dumps({"max_memory": "24GB"}).encode())
    cfg = load_config(cfg_file)
    assert cfg.max_memory_bytes == 24 * 1000**3


def test_max_memory_invalid_rejected(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_bytes(tomli_w.dumps({"max_memory": "lots"}).encode())
    with pytest.raises(ConfigError, match="Invalid size"):
        load_config(cfg_file)


def test_max_memory_survives_save_and_reload(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    set_config_value("max_memory", "16GiB", cfg_file)

    reloaded = load_config(cfg_file)
    assert reloaded.max_memory == "16GiB"
    assert reloaded.max_memory_bytes == 16 * 1024**3


def test_resolve_config_path_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    default = tmp_path / "default.toml"
    monkeypatch.setattr("drove.config.DEFAULT_CONFIG_PATH", default)
    monkeypatch.delenv("DROVE_CONFIG", raising=False)
    assert resolve_config_path() == default

    monkeypatch.setenv("DROVE_CONFIG", str(tmp_path / "env.toml"))
    assert resolve_config_path() == tmp_path / "env.toml"
    assert resolve_config_path(tmp_path / "flag.toml") == tmp_path / "flag.toml"


def test_load_config_reads_drove_config_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "custom.toml"
    cfg.write_text(tomli_w.dumps({"listen_port": 9123}))
    monkeypatch.setenv("DROVE_CONFIG", str(cfg))
    assert load_config().listen_port == 9123


@pytest.mark.parametrize("model", [None, "", "   ", "org/model:Q4_K_M"])
def test_default_model_roundtrip(tmp_path: Path, model: str | None) -> None:
    from drove.config import Config

    cfg = Config(default_model=model)
    expected = model if model and model.strip() else None
    assert cfg.default_model == expected
    path = tmp_path / "config.toml"
    set_config_value("default_model", model, path)
    assert load_config(path).default_model == expected
    assert ("default_model" in path.read_text()) == (expected is not None)


def test_default_model_env_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "config.toml"
    assert load_config(path).default_model is None
    path.write_text('default_model = "file-model"\n')
    assert load_config(path).default_model == "file-model"
    monkeypatch.setenv("DROVE_DEFAULT_MODEL", "env-model")
    assert load_config(path).default_model == "env-model"
    monkeypatch.setenv("DROVE_DEFAULT_MODEL", " ")
    assert load_config(path).default_model is None


def test_tutorial_progress_round_trips_without_losing_settings(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    set_config_value("listen_port", 1234, cfg_file)
    set_config_value("tui_theme", "textual-light", cfg_file)
    set_config_value("tui_completed_hints", ["send", "commands"], cfg_file)
    reloaded = load_config(cfg_file)
    assert reloaded.tui_completed_hints == ["send", "commands"]
    assert reloaded.listen_port == 1234
    assert reloaded.tui_theme == "textual-light"


def test_saving_tip_progress_keeps_env_overrides_out_of_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('listen_port = 8080\nallowed_tools = ["shell_execute"]\n')
    monkeypatch.setenv("DROVE_LISTEN_PORT", "9999")
    save_tui_completed_hints(["send", "commands"], cfg_file)
    assert cfg_file.read_text() == (
        'listen_port = 8080\nallowed_tools = [\n    "shell_execute",\n]\n'
        'tui_completed_hints = [\n    "commands",\n    "send",\n]\n'
    )
    monkeypatch.delenv("DROVE_LISTEN_PORT")
    assert load_config(cfg_file).tui_completed_hints == ["commands", "send"]


def test_saving_chat_reasoning_updates_one_model_and_keeps_env_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[tui_reasoning."org/a.gguf"]\neffort = "low"\n')
    monkeypatch.setenv("DROVE_TUI_REASONING", '{"env-model": {"effort": "high"}}')
    save_chat_reasoning("b", "medium", False, cfg_file)
    data = tomllib.loads(cfg_file.read_text())
    assert data["tui_reasoning"] == {
        "org/a.gguf": {"effort": "low"},
        "b": {"effort": "medium", "thinking": False},
    }
    save_chat_reasoning("org/a.gguf", None, True, cfg_file)
    monkeypatch.delenv("DROVE_TUI_REASONING")
    assert load_config(cfg_file).tui_reasoning == {"b": {"effort": "medium", "thinking": False}}


@pytest.mark.parametrize(
    "text",
    [
        'tui_thinking_display = "collapsed"\n',
        '[tui_reasoning.m]\neffort = "extreme"\n',
        "[tui_reasoning.m]\nthinking = 3\n",
    ],
)
def test_invalid_chat_reasoning_values_are_rejected(tmp_path: Path, text: str) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(text)
    with pytest.raises(ConfigError):
        load_config(cfg_file)


def test_saving_tip_progress_creates_minimal_file(tmp_path: Path) -> None:
    cfg_file = tmp_path / "nested" / "config.toml"
    save_tui_completed_hints([], cfg_file)
    assert cfg_file.read_text() == "tui_completed_hints = []\n"


def test_set_config_value_patches_one_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from drove.config import set_config_value

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('models_dir = "~/m"\nunknown = "kept"\n[llama_server]\nthreads = 8\n')
    monkeypatch.setenv("DROVE_LISTEN_PORT", "9000")
    monkeypatch.setenv("DROVE_LLAMA_SERVER__N_GPU_LAYERS", "3")

    set_config_value("llama_server.n_gpu_layers", 10, cfg_file)
    set_config_value("prompt_cache_dir", "~/cache", cfg_file)

    assert tomllib.loads(cfg_file.read_text()) == {
        "models_dir": "~/m",
        "unknown": "kept",
        "llama_server": {"threads": 8, "n_gpu_layers": 10},
        "prompt_cache_dir": str(Path.home() / "cache"),
    }


def test_set_config_value_none_removes_key(tmp_path: Path) -> None:
    from drove.config import set_config_value

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('default_model = "m"\nlisten_port = 1\n')
    set_config_value("default_model", " ", cfg_file)
    assert cfg_file.read_text() == "listen_port = 1\n"


def test_set_config_value_refuses_a_non_table_llama_server(tmp_path: Path) -> None:
    from drove.config import set_config_value

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('llama_server = "fast"\n')
    with pytest.raises(ConfigError, match="'llama_server' must be a table"):
        set_config_value("llama_server.threads", 4, cfg_file)
    assert cfg_file.read_text() == 'llama_server = "fast"\n'


def test_set_config_value_rejects_unknown_key(tmp_path: Path) -> None:
    from drove.config import set_config_value

    cfg_file = tmp_path / "config.toml"
    with pytest.raises(ValueError, match="Unknown config key"):
        set_config_value("nope", 1, cfg_file)
    with pytest.raises(ValueError, match="Unknown config key"):
        set_config_value("llama_server.nope", 1, cfg_file)
    assert not cfg_file.exists()


def test_write_default_config_ignores_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from drove.config import write_default_config

    monkeypatch.setenv("DROVE_LISTEN_PORT", "9000")
    monkeypatch.setenv("DROVE_LLAMA_N_GPU_LAYERS", "4")
    cfg_file = tmp_path / "new" / "config.toml"
    cfg = write_default_config(cfg_file)
    assert cfg.listen_port == 8080
    data = tomllib.loads(cfg_file.read_text())
    assert data["listen_port"] == 8080
    assert data["llama_server"] == {"n_gpu_layers": -1}
    assert "default_model" not in data
    monkeypatch.delenv("DROVE_LISTEN_PORT")
    monkeypatch.delenv("DROVE_LLAMA_N_GPU_LAYERS")
    monkeypatch.delenv("DROVE_BENCHMARKS_DIR")  # set for every test by conftest
    assert load_config(cfg_file).model_dump() == cfg.model_dump()


def test_write_default_config_writes_every_setting(tmp_path: Path) -> None:
    """drove init must not silently miss a newly added Config field."""
    from drove.config import Config, write_default_config

    cfg_file = tmp_path / "config.toml"
    write_default_config(cfg_file)
    written = set(tomllib.loads(cfg_file.read_text()))
    # default_model has no default to write (None is never stored).
    assert written | {"default_model"} == set(Config.model_fields)


def test_chat_model_costs_validation(tmp_path: Path) -> None:
    from drove.config import ConfigError

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[chat_model_costs."gpt-4o"]\ninput = 2.5\noutput = 10.0\n')
    cfg = load_config(cfg_file)
    assert cfg.chat_model_costs == {"gpt-4o": {"input": 2.5, "output": 10.0}}

    cfg_file.write_text('[chat_model_costs."gpt-4o"]\ninput = -1.0\n')
    with pytest.raises(ConfigError, match="chat_model_costs"):
        load_config(cfg_file)


def test_load_config_names_file_and_key(tmp_path: Path) -> None:
    from drove.config import ConfigError

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[llama_server]\nthreads = "x"\n')
    with pytest.raises(ConfigError) as info:
        load_config(cfg_file)
    assert str(cfg_file) in str(info.value) and "llama_server.threads" in str(info.value)


def test_invalid_nested_env_fails_in_load_not_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.config import ConfigError

    monkeypatch.setenv("DROVE_LLAMA_N_GPU_LAYERS", "all")
    with pytest.raises(ConfigError, match="DROVE_LLAMA_N_GPU_LAYERS"):
        load_config(tmp_path / "missing.toml")


@pytest.mark.parametrize(
    "name,value",
    [("DROVE_ALLOWED_TOOLS", "[1]"), ("DROVE_LLAMA_SERVER", '{"threads": "x"}')],
)
def test_invalid_env_json_member_names_its_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError) as info:
        load_config(tmp_path / "missing.toml")
    assert f"variable {name} (" in str(info.value)


def test_observe_max_age_days_defaults_to_30(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "nonexistent.toml")
    assert cfg.observe_max_age_days == 30


def test_observe_max_age_days_zero_allowed_and_survives_save(tmp_path: Path) -> None:
    from drove.config import set_config_value

    cfg_file = tmp_path / "config.toml"
    set_config_value("observe_max_age_days", 0, cfg_file)
    assert load_config(cfg_file).observe_max_age_days == 0

    set_config_value("observe_max_age_days", 7, cfg_file)
    assert load_config(cfg_file).observe_max_age_days == 7


def test_observe_max_age_days_rejects_negative(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_bytes(tomli_w.dumps({"observe_max_age_days": -1}).encode())
    with pytest.raises(ConfigError, match="observe_max_age_days"):
        load_config(cfg_file)


def test_observe_max_age_days_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DROVE_OBSERVE_MAX_AGE_DAYS", "3")
    assert load_config(tmp_path / "nonexistent.toml").observe_max_age_days == 3


@pytest.mark.parametrize(
    "entry",
    ["shell_execute", '{"dir":"/srv/a, b","tool":"read_file","v":1}'],
    ids=["bare-name", "grant-token"],
)
def test_add_allowed_tool_appends_once_without_copying_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    from drove.config import add_allowed_tool

    path = tmp_path / "config.toml"
    path.write_text('listen_port = 7000\nallowed_tools = ["old"]\n')
    monkeypatch.setenv("DROVE_LISTEN_PORT", "9000")
    monkeypatch.setenv("DROVE_ALLOWED_TOOLS", '["from-env"]')

    add_allowed_tool(entry, path)
    add_allowed_tool(entry, path)

    assert tomllib.loads(path.read_text()) == {
        "listen_port": 7000,
        "allowed_tools": ["old", entry],
    }


def test_add_allowed_tool_creates_a_missing_file(tmp_path: Path) -> None:
    import tomllib

    from drove.config import add_allowed_tool

    path = tmp_path / "new" / "config.toml"
    add_allowed_tool("entry", path)

    assert tomllib.loads(path.read_text()) == {"allowed_tools": ["entry"]}


def test_project_context_choice_merges_with_other_folders(tmp_path: Path) -> None:
    from drove.config import save_project_context_choice

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('listen_port = 8080\n[chat_project_context]\n"/a" = "never"\n')
    save_project_context_choice(tmp_path / "b", "always", cfg_file)
    data = tomllib.loads(cfg_file.read_text())
    assert data["listen_port"] == 8080
    assert data["chat_project_context"] == {"/a": "never", str(tmp_path / "b"): "always"}
    assert load_config(cfg_file).chat_project_context[str(tmp_path / "b")] == "always"


def test_project_context_choice_rejects_unknown_values(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('[chat_project_context]\n"/a" = "sometimes"\n')
    with pytest.raises(ConfigError):
        load_config(cfg_file)


def test_chat_context_defaults(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "nonexistent.toml")
    assert cfg.chat_environment_context is True
    assert cfg.chat_project_context == {}


def test_user_instructions_live_beside_the_config_file(tmp_path: Path) -> None:
    from drove.config import user_instructions_path

    assert user_instructions_path(tmp_path / "c.toml") == tmp_path / "AGENTS.md"


def test_user_commands_and_skills_live_beside_the_config_file(tmp_path: Path) -> None:
    from drove.config import user_commands_dir, user_skills_dir

    assert user_commands_dir(tmp_path / "c.toml") == tmp_path / "commands"
    assert user_skills_dir(tmp_path / "c.toml") == tmp_path / "skills"


def test_chat_notify_defaults_and_round_trip(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    defaults = load_config(cfg_file)
    assert defaults.chat_notify == "bell"
    assert defaults.chat_notify_after_seconds == 30
    set_config_value("chat_notify", "system", cfg_file)
    set_config_value("chat_notify_after_seconds", 45, cfg_file)
    reloaded = load_config(cfg_file)
    assert reloaded.chat_notify == "system"
    assert reloaded.chat_notify_after_seconds == 45


def test_chat_permissions_default_and_round_trip(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    assert load_config(cfg_file).chat_permissions == "ask"
    set_config_value("chat_permissions", "allow-all", cfg_file)
    assert load_config(cfg_file).chat_permissions == "allow-all"


def test_saved_chat_permissions_keep_other_settings(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("listen_port = 7000\n")
    save_chat_permissions(True, {"terminal": "once", "write_file": "ask"}, cfg_file)
    config = load_config(cfg_file)
    assert config.chat_permissions == "allow-all" and config.listen_port == 7000
    assert config.chat_tool_permissions == {"terminal": "once", "write_file": "ask"}
    save_chat_permissions(False, {}, cfg_file)
    config = load_config(cfg_file)
    assert config.chat_permissions == "ask" and config.chat_tool_permissions == {}


def test_disabling_allow_all_saves_the_switch_and_exceptions_together(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.toml"
    save_chat_permissions(True, {"terminal": "ask"}, cfg_file)
    writes = []
    monkeypatch.setattr("drove.config._write_config_file", lambda data, path: writes.append(data))
    save_chat_permissions(False, {}, cfg_file)
    assert writes == [{"chat_permissions": "ask", "chat_tool_permissions": {}}]


@pytest.fixture
def linux_attributes(monkeypatch):
    """Exercise the replacement path even on hosts without Linux attribute support."""
    monkeypatch.setattr("drove.config.sys", SimpleNamespace(platform="linux"))
    attributes = Mock(return_value=[])
    monkeypatch.setattr(os, "listxattr", attributes, raising=False)
    return attributes


@pytest.mark.usefixtures("linux_attributes")
@pytest.mark.parametrize("linked", [False, True])
def test_failed_write_keeps_the_config(tmp_path, linked) -> None:
    cfg_file = target = tmp_path / "config.toml"
    if linked:
        target = tmp_path / "dotfiles.toml"
        cfg_file.symlink_to(target)
    save_chat_permissions(True, {"shell_execute": "ask"}, cfg_file)
    target.chmod(0o600)
    before = target.read_bytes()
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (len(before) // 2, limits[1]))
    try:
        with pytest.raises(OSError):
            set_config_value("listen_port", "7000", cfg_file)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    assert target.read_bytes() == before
    set_config_value("listen_port", "7000", cfg_file)
    assert load_config(cfg_file).listen_port == 7000
    assert cfg_file.is_symlink() == linked and target.stat().st_mode & 0o777 == 0o600
    assert {path.name for path in tmp_path.iterdir()} == {cfg_file.name, target.name}


@pytest.mark.usefixtures("linux_attributes")
@pytest.mark.parametrize(
    ("error", "saved"),
    [(errno.EBUSY, True), (errno.EACCES, True), (errno.ENOSPC, False)],
    ids=["mounted-file", "read-only-directory", "full-disk"],
)
def test_config_that_cannot_be_replaced_is_written_in_place(
    tmp_path, monkeypatch, error, saved
) -> None:
    cfg_file = tmp_path / "config.toml"
    set_config_value("listen_port", "7000", cfg_file)
    monkeypatch.setattr("drove.atomic_write.os.replace", Mock(side_effect=OSError(error, "no")))
    with contextlib.nullcontext() if saved else pytest.raises(OSError):
        set_config_value("listen_port", "7001", cfg_file)
    assert load_config(cfg_file).listen_port == (7001 if saved else 7000)
    assert list(tmp_path.iterdir()) == [cfg_file]


@pytest.mark.parametrize("why", ["hard-link", "other-owner"])
def test_config_that_a_new_file_would_change_is_written_in_place(tmp_path, monkeypatch, why):
    cfg_file = tmp_path / "config.toml"
    set_config_value("listen_port", "7000", cfg_file)
    before = cfg_file.stat().st_ino
    if why == "hard-link":
        os.link(cfg_file, tmp_path / "second-name.toml")
    else:  # For example root, saving the config of the user it acts for.
        monkeypatch.setattr("drove.config.os.geteuid", lambda: cfg_file.stat().st_uid + 1)
    set_config_value("listen_port", "7001", cfg_file)
    assert load_config(cfg_file).listen_port == 7001 and cfg_file.stat().st_ino == before


@pytest.mark.usefixtures("linux_attributes")
def test_config_in_a_shared_directory_survives_a_failed_write(tmp_path, monkeypatch) -> None:
    # New files take the group of a setgid directory, so replacing one keeps its group.
    cfg_file = tmp_path / "config.toml"
    monkeypatch.setattr("drove.config.os.getegid", lambda: tmp_path.stat().st_gid + 1)
    tmp_path.chmod(0o2755)
    set_config_value("listen_port", "7000", cfg_file)
    before = cfg_file.stat().st_ino
    set_config_value("listen_port", "7001", cfg_file)
    assert cfg_file.stat().st_ino != before


@pytest.mark.parametrize("failure", ["macos", "file", "folder", "missing-api"])
def test_config_keeps_its_inode_when_attributes_are_unknown(
    tmp_path, monkeypatch, linux_attributes, failure
):
    cfg_file = tmp_path / "config.toml"
    set_config_value("listen_port", "7000", cfg_file)
    before = cfg_file.stat().st_ino
    if failure == "macos":
        monkeypatch.setattr("drove.config.sys.platform", "darwin")
    elif failure == "missing-api":
        monkeypatch.delattr(os, "listxattr")
    elif failure == "file":
        linux_attributes.side_effect = PermissionError()
    else:
        # The file looks plain, but its directory may have a default ACL.
        linux_attributes.side_effect = [[], PermissionError()]
    set_config_value("listen_port", "7001", cfg_file)
    assert load_config(cfg_file).listen_port == 7001
    assert cfg_file.stat().st_ino == before


@pytest.mark.skipif(sys.platform != "linux", reason="Linux attributes")
@pytest.mark.parametrize("folder", [False, True], ids=["file", "folder"])
def test_config_with_an_acl_is_written_in_place(tmp_path, folder) -> None:
    # The owner, another user and nobody else, as setfacl would store it.
    entries = [(1, 6, -1), (2, 6, 65534), (4, 0, -1), (16, 6, -1), (32, 0, -1)]
    acl = struct.pack("<I", 2) + b"".join(struct.pack("<HHi", *entry) for entry in entries)
    cfg_file = tmp_path / "config.toml"
    set_config_value("listen_port", "7000", cfg_file)
    path, name = (tmp_path, "default") if folder else (cfg_file, "access")
    try:
        os.setxattr(path, f"system.posix_acl_{name}", acl)
    except OSError:
        pytest.skip("this filesystem has no ACLs")
    before = os.listxattr(cfg_file), cfg_file.stat().st_ino
    set_config_value("listen_port", "7001", cfg_file)
    assert (os.listxattr(cfg_file), cfg_file.stat().st_ino) == before


@pytest.mark.parametrize(
    ("name", "replace"),
    [("security.selinux", True), ("security.other", False), ("user.note", False)],
)
def test_config_replacement_only_assumes_selinux_will_relabel(
    tmp_path, linux_attributes, name, replace
) -> None:
    cfg_file = tmp_path / "config.toml"
    linux_attributes.return_value = [name]
    set_config_value("listen_port", "7000", cfg_file)
    before = cfg_file.stat().st_ino
    set_config_value("listen_port", "7001", cfg_file)
    assert (cfg_file.stat().st_ino != before) == replace


def test_failed_migration_leaves_no_partial_config(tmp_path, monkeypatch) -> None:
    old, new = tmp_path / "old.toml", tmp_path / "new.toml"
    old.write_text('listen_port = 7000\nmodels_dir = "/data/models"\n')
    monkeypatch.setattr("drove.config.LEGACY_CONFIG_PATH", old)
    monkeypatch.setattr("drove.config.DEFAULT_CONFIG_PATH", new)
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (19, limits[1]))
    try:
        with pytest.raises(OSError):
            load_config(new)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    assert not new.exists()
    assert load_config(new).models_dir == Path("/data/models")  # The next run tries again.


@pytest.mark.parametrize("linked", [False, True])
def test_config_that_is_not_a_file_is_never_replaced(tmp_path, linked) -> None:
    # As root, a new file in place of /dev/null would break the whole system.
    device = path = tmp_path / "null"
    os.mkfifo(device)
    if linked:
        path = tmp_path / "config.toml"
        path.symlink_to(device)
    reader = os.open(device, os.O_RDONLY | os.O_NONBLOCK)
    try:
        _write_config_file({"listen_port": 7000}, path)
        assert os.read(reader, 100) == b"listen_port = 7000\n"
    finally:
        os.close(reader)
    assert device.is_fifo()


@pytest.mark.skipif(sys.platform != "linux", reason="/proc")
def test_config_can_be_written_to_a_pipe() -> None:
    reader, writer = os.pipe()
    try:
        _write_config_file({"listen_port": 7000}, Path(f"/proc/self/fd/{writer}"))
        assert os.read(reader, 100) == b"listen_port = 7000\n"
    finally:
        os.close(reader)
        os.close(writer)


def test_paths_survive_migration_and_saving_in_any_locale(tmp_path) -> None:
    old = tmp_path / ".config/vllama/config.toml"
    old.parent.mkdir(parents=True)
    old.write_bytes('models_dir = "/data/modèles"\n'.encode())
    code = (
        "from drove.config import load_config, set_config_value; load_config();"
        "set_config_value('listen_port', '7000'); print(ascii(str(load_config().models_dir)))"
    )
    # Python then reads text as ASCII unless told otherwise.
    env = {"HOME": str(tmp_path), "LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.stdout.splitlines()[-1:] == ["'/data/mod\\xe8les'"], done.stderr
    assert "modèles".encode() in (tmp_path / ".config/drove/config.toml").read_bytes()


def test_failed_config_write_names_the_config(tmp_path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.symlink_to(tmp_path / "missing" / "dotfiles.toml")
    with pytest.raises(FileNotFoundError) as caught:
        set_config_value("listen_port", "7000", cfg_file)
    assert caught.value.filename == str(tmp_path / "missing" / "dotfiles.toml")


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write to any file")
def test_read_only_config_is_left_alone(tmp_path) -> None:
    cfg_file = tmp_path / "config.toml"
    set_config_value("listen_port", "7000", cfg_file)
    cfg_file.chmod(0o444)
    with pytest.raises(PermissionError):
        set_config_value("listen_port", "7001", cfg_file)
    assert load_config(cfg_file).listen_port == 7000


def test_chat_permission_settings_match_the_policy() -> None:
    tools = {tool for group in TOOL_CATEGORIES.values() for tool in group}
    assert set(get_args(ChatPermissionSetting)) == {*TOOL_CATEGORIES, *tools}
    assert {"default", *get_args(ChatAccess)} == set(get_args(Access))
    # Every tool that can ask has a setting.
    assert {*READ_TOOLS, *PER_CALL_TOOLS, "fetch_url"} <= {*TOOL_CATEGORIES, *tools}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("chat_permissions", "all"),
        ("chat_tool_permissions", {"write_file": "never"}),
        ("chat_tool_permissions", {"todo_write": "ask"}),
        ("chat_tool_permissions", {"shell_execute": "once"}),
        ("chat_notify", "loud"),
        ("chat_notify", ""),
        ("chat_notify_after_seconds", 0),
        ("chat_notify_after_seconds", -5),
    ],
)
def test_chat_settings_reject_invalid_values(tmp_path: Path, key: str, value: object) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_bytes(tomli_w.dumps({key: value}).encode())
    with pytest.raises(ConfigError, match=key):
        load_config(cfg_file)
    with pytest.raises(ConfigError, match=key):
        set_config_value(key, value, tmp_path / "other.toml")
