"""Go request browser and quantization picker: selection, fallback and the launch handshake."""

from __future__ import annotations

import stat
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from drove import go_screens
from drove.cli.main import app
from drove.cli.quant_picker import ALL_VARIANTS, QuantPicker, build_candidates
from drove.downloader import DownloadPlan
from drove.go_screens import ScreenFailed, ScreenUnavailable, selected_impl


@pytest.fixture
def cfg(tmp_path: Path) -> Path:
    (tmp_path / "observe").mkdir()
    path = tmp_path / "config.toml"
    path.write_text(f'observe_dir = "{tmp_path / "observe"}"\nobserve = true\n')
    return path


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(go_screens, "is_terminal", lambda: True)


@pytest.fixture
def python_browser(monkeypatch: pytest.MonkeyPatch) -> Mock:
    run = Mock()
    monkeypatch.setattr("drove.observe_tui.ObserveApp.run", run)
    return run


def _plan() -> DownloadPlan:
    return DownloadPlan(
        "org/model", {"model-Q4_K_M.gguf": 400, "model-Q8_0.gguf": 800}, "org/model", False
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, "auto"), ("", "auto"), (" GO ", "go"), ("python", "python"), ("rust", None)],
)
def test_selected_impl(monkeypatch: pytest.MonkeyPatch, value: str | None, expected: str) -> None:
    if value is None:
        monkeypatch.delenv("DROVE_OBSERVE_IMPL", raising=False)
    else:
        monkeypatch.setenv("DROVE_OBSERVE_IMPL", value)
    assert selected_impl("DROVE_OBSERVE_IMPL") == expected


def test_observe_uses_go_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch, cfg: Path, terminal: None, python_browser: Mock
) -> None:
    monkeypatch.setenv("DROVE_OBSERVE_IMPL", "auto")
    run = Mock()
    monkeypatch.setattr(go_screens, "run_observe", run)
    result = CliRunner().invoke(app, ["-c", str(cfg), "observe", "-m", "org/m"])
    assert result.exit_code == 0, result.output
    run.assert_called_once()
    args, kwargs = run.call_args
    assert args[1] == "org/m" and kwargs["logging_enabled"] is True
    python_browser.assert_not_called()


def test_observe_without_a_terminal_quietly_uses_python(
    monkeypatch: pytest.MonkeyPatch, cfg: Path, python_browser: Mock
) -> None:
    monkeypatch.setenv("DROVE_OBSERVE_IMPL", "auto")
    run = Mock()
    monkeypatch.setattr(go_screens, "run_observe", run)
    result = CliRunner().invoke(app, ["-c", str(cfg), "observe"])
    assert result.exit_code == 0, result.output
    run.assert_not_called()
    python_browser.assert_called_once()
    assert "Warning" not in result.output


def test_observe_falls_back_when_go_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, cfg: Path, terminal: None, python_browser: Mock
) -> None:
    monkeypatch.setenv("DROVE_OBSERVE_IMPL", "auto")
    monkeypatch.setattr(
        go_screens, "run_observe", Mock(side_effect=ScreenUnavailable("no Go toolchain"))
    )
    result = CliRunner().invoke(app, ["-c", str(cfg), "observe"])
    assert result.exit_code == 0, result.output
    assert "no Go toolchain" in result.output and "Python browser" in result.output
    python_browser.assert_called_once()


@pytest.mark.parametrize("failure", [ScreenUnavailable("missing"), ScreenFailed("crashed")])
def test_observe_go_mode_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    cfg: Path,
    terminal: None,
    python_browser: Mock,
    failure: Exception,
) -> None:
    monkeypatch.setenv("DROVE_OBSERVE_IMPL", "go")
    monkeypatch.setattr(go_screens, "run_observe", Mock(side_effect=failure))
    result = CliRunner().invoke(app, ["-c", str(cfg), "observe"])
    assert result.exit_code == 1
    python_browser.assert_not_called()


def test_observe_after_go_screen_failure_does_not_reopen_python(
    monkeypatch: pytest.MonkeyPatch, cfg: Path, terminal: None, python_browser: Mock
) -> None:
    monkeypatch.setenv("DROVE_OBSERVE_IMPL", "auto")
    monkeypatch.setattr(go_screens, "run_observe", Mock(side_effect=ScreenFailed("crashed")))
    result = CliRunner().invoke(app, ["-c", str(cfg), "observe"])
    assert result.exit_code == 1
    assert "DROVE_OBSERVE_IMPL=python" in result.output
    python_browser.assert_not_called()


@pytest.mark.parametrize("value", ["python", "bogus"])
def test_observe_python_and_unknown_values_use_textual(
    monkeypatch: pytest.MonkeyPatch, cfg: Path, terminal: None, python_browser: Mock, value: str
) -> None:
    monkeypatch.setenv("DROVE_OBSERVE_IMPL", value)
    run = Mock()
    monkeypatch.setattr(go_screens, "run_observe", run)
    result = CliRunner().invoke(app, ["-c", str(cfg), "observe"])
    assert result.exit_code == 0, result.output
    run.assert_not_called()
    python_browser.assert_called_once()
    assert ("Unknown DROVE_OBSERVE_IMPL" in result.output) == (value == "bogus")


@pytest.fixture
def picker_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("drove.cli.quant_picker.available_memory", lambda: 10_000)


def test_picker_sends_labels_and_recommendation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, picker_terminal: None
) -> None:
    from drove.cli.models import _prompt_quant_choice

    monkeypatch.setenv("DROVE_PICKER_IMPL", "auto")
    run = Mock(return_value="Q8_0")
    monkeypatch.setattr(go_screens, "run_picker", run)
    monkeypatch.setattr(QuantPicker, "run", Mock(side_effect=AssertionError("Textual ran")))
    candidates = build_candidates(_plan(), None, tmp_path)
    assert _prompt_quant_choice(candidates, "textual-light") == "Q8_0"
    kwargs = run.call_args.kwargs
    assert kwargs["selected"] == "Q4_K_M" and kwargs["theme"] == "textual-light"
    assert "available RAM" in kwargs["guidance"]
    ids = [(option_id, separator) for option_id, _, separator in kwargs["options"]]
    assert ids == [("Q4_K_M", False), ("Q8_0", False), (ALL_VARIANTS, True)]
    assert kwargs["options"][0][1].startswith("Q4_K_M · ")


def test_picker_cancel_returns_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, picker_terminal: None
) -> None:
    from drove.cli.models import _prompt_quant_choice

    monkeypatch.setenv("DROVE_PICKER_IMPL", "go")
    monkeypatch.setattr(go_screens, "run_picker", Mock(return_value=None))
    assert _prompt_quant_choice(build_candidates(_plan(), None, tmp_path), "drove") is None


def test_picker_falls_back_to_textual(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, picker_terminal: None
) -> None:
    from drove.cli.models import _prompt_quant_choice

    monkeypatch.setenv("DROVE_PICKER_IMPL", "auto")
    monkeypatch.setattr(go_screens, "run_picker", Mock(side_effect=ScreenUnavailable("old")))
    monkeypatch.setattr(QuantPicker, "run", Mock(return_value="Q8_0"))
    assert _prompt_quant_choice(build_candidates(_plan(), None, tmp_path), "drove") == "Q8_0"


def test_picker_go_mode_exits_instead_of_falling_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, picker_terminal: None
) -> None:
    import typer

    from drove.cli.models import _prompt_quant_choice

    monkeypatch.setenv("DROVE_PICKER_IMPL", "go")
    monkeypatch.setattr(go_screens, "run_picker", Mock(side_effect=ScreenUnavailable("old")))
    monkeypatch.setattr(QuantPicker, "run", Mock(side_effect=AssertionError("Textual ran")))
    with pytest.raises(typer.Exit):
        _prompt_quant_choice(build_candidates(_plan(), None, tmp_path), "drove")


def _fake_client(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "drove-chat"
    script.write_text(f"#!{sys.executable}\nimport os, sys\n{body}\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_client_that_never_gets_ready_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, terminal: None
) -> None:
    # An older drove-chat has no observe subcommand and exits at once.
    client = _fake_client(
        tmp_path, 'print("Start this client with drove chat.", file=sys.stderr)\nsys.exit(2)'
    )
    monkeypatch.setenv("DROVE_CHAT_BIN", str(client))
    with pytest.raises(ScreenUnavailable, match="no observe screen"):
        go_screens.run_observe(tmp_path, None, logging_enabled=False, theme="drove")


def test_client_with_wrong_handshake_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, terminal: None
) -> None:
    client = _fake_client(
        tmp_path, 'os.write(int(sys.argv[3]), b\'{"Kind":"ready","Value":"9"}\\n\')'
    )
    monkeypatch.setenv("DROVE_CHAT_BIN", str(client))
    with pytest.raises(ScreenUnavailable, match="incompatible"):
        go_screens.run_observe(tmp_path, None, logging_enabled=False, theme="drove")


def test_invalid_override_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, terminal: None
) -> None:
    monkeypatch.setenv("DROVE_CHAT_BIN", "relative/drove-chat")
    with pytest.raises(ScreenUnavailable, match="DROVE_CHAT_BIN"):
        go_screens.run_picker(
            title="t", guidance="g", options=[("a", "A", False)], selected="a", theme="drove"
        )


def test_no_terminal_is_unavailable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(go_screens, "is_terminal", lambda: False)
    with pytest.raises(ScreenUnavailable, match="terminal"):
        go_screens.run_observe(tmp_path, None, logging_enabled=False, theme="drove")


def test_unknown_theme_uses_drove_palette() -> None:
    from drove.ui_palette import theme_palette

    assert theme_palette("no-such-theme") == theme_palette("drove")
    assert theme_palette("textual-light")["Dark"] is False


def test_nonzero_exit_after_ready_resets_terminal_and_ignores_tcsetattr_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, terminal: None
) -> None:
    import os
    import termios

    client = _fake_client(
        tmp_path,
        'os.write(int(sys.argv[3]), b\'{"Kind":"ready","Value":"1"}\\n\')\nsys.exit(2)',
    )
    monkeypatch.setenv("DROVE_CHAT_BIN", str(client))
    monkeypatch.setattr(termios, "tcgetattr", lambda _fd: [0])
    monkeypatch.setattr(
        termios, "tcsetattr", Mock(side_effect=termios.error(5, "Input/output error"))
    )
    written: list[bytes] = []
    monkeypatch.setattr(sys.stdout, "fileno", lambda: 1)
    monkeypatch.setattr(os, "write", lambda _fd, data: written.append(data) or len(data))

    with pytest.raises(ScreenFailed, match="stopped unexpectedly"):
        go_screens.run_observe(tmp_path, None, logging_enabled=False, theme="drove")
    assert written == [go_screens._RESET_TERMINAL]
