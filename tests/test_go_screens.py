"""Go request browser and quantization picker: fallback and launch handshake."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from drove import go_screens
from drove.cli.main import app
from drove.cli.quant_picker import ALL_VARIANTS, build_candidates
from drove.downloader import DownloadPlan
from drove.go_screens import ScreenFailed, ScreenUnavailable


@pytest.fixture
def cfg(tmp_path: Path) -> Path:
    (tmp_path / "observe").mkdir()
    path = tmp_path / "config.toml"
    path.write_text(f'observe_dir = "{tmp_path / "observe"}"\nobserve = true\n')
    return path


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(go_screens, "is_terminal", lambda: True)


def _plan() -> DownloadPlan:
    return DownloadPlan(
        "org/model", {"model-Q4_K_M.gguf": 400, "model-Q8_0.gguf": 800}, "org/model", False
    )


def test_observe_uses_go_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch, cfg: Path, terminal: None
) -> None:
    run = Mock()
    monkeypatch.setattr(go_screens, "run_observe", run)
    result = CliRunner().invoke(app, ["-c", str(cfg), "observe", "-m", "org/m"])
    assert result.exit_code == 0, result.output
    run.assert_called_once()
    args, kwargs = run.call_args
    assert args[1] == "org/m" and kwargs["logging_enabled"] is True


def test_observe_without_a_terminal_guides_to_web_ui(
    monkeypatch: pytest.MonkeyPatch, cfg: Path
) -> None:
    monkeypatch.setattr(go_screens, "is_terminal", lambda: False)
    run = Mock()
    monkeypatch.setattr(go_screens, "run_observe", run)
    result = CliRunner().invoke(app, ["-c", str(cfg), "observe"])
    assert result.exit_code == 1
    assert "interactive terminal" in result.output and "drove observe web" in result.output
    run.assert_not_called()


def test_observe_missing_dir_without_terminal_warns_about_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(go_screens, "is_terminal", lambda: False)
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'observe_dir = "{tmp_path / "missing"}"\nobserve = false\n')
    result = CliRunner().invoke(app, ["-c", str(cfg), "observe"])
    assert result.exit_code == 1
    assert "No observe logs found" in result.output


@pytest.mark.parametrize("failure", [ScreenUnavailable("no Go toolchain"), ScreenFailed("crashed")])
def test_observe_reports_go_screen_errors(
    monkeypatch: pytest.MonkeyPatch,
    cfg: Path,
    terminal: None,
    failure: Exception,
) -> None:
    monkeypatch.setattr(go_screens, "run_observe", Mock(side_effect=failure))
    result = CliRunner().invoke(app, ["-c", str(cfg), "observe"])
    assert result.exit_code == 1
    assert "drove observe web" in " ".join(result.output.split())


@pytest.fixture
def picker_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("drove.cli.quant_picker.available_memory", lambda: 10_000)


def test_picker_sends_labels_and_recommendation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, picker_terminal: None
) -> None:
    from drove.cli.models import _prompt_quant_choice

    run = Mock(return_value="Q8_0")
    monkeypatch.setattr(go_screens, "run_picker", run)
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

    monkeypatch.setattr(go_screens, "run_picker", Mock(return_value=None))
    assert _prompt_quant_choice(build_candidates(_plan(), None, tmp_path), "drove") is None


def test_picker_falls_back_to_plain_prompt_when_go_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, picker_terminal: None
) -> None:
    from drove.cli.models import _prompt_quant_choice

    monkeypatch.setattr(go_screens, "run_picker", Mock(side_effect=ScreenUnavailable("no Go")))
    plain = Mock(return_value="Q8_0")
    monkeypatch.setattr("drove.cli.quant_picker.prompt_quant_plain", plain)
    candidates = build_candidates(_plan(), None, tmp_path)
    assert _prompt_quant_choice(candidates, "drove") == "Q8_0"
    plain.assert_called_once_with(candidates, 10_000)


def test_picker_exits_after_go_screen_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, picker_terminal: None
) -> None:
    import typer

    from drove.cli.models import _prompt_quant_choice

    monkeypatch.setattr(go_screens, "run_picker", Mock(side_effect=ScreenFailed("crashed")))
    plain = Mock(side_effect=AssertionError("plain prompt should not run after crash"))
    monkeypatch.setattr("drove.cli.quant_picker.prompt_quant_plain", plain)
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


def _reply_client(tmp_path: Path, reply: str) -> Path:
    """Complete the handshake, save the request, then send *reply*."""
    return _fake_client(
        tmp_path,
        "fd = int(sys.argv[3])\n"
        f"open({str(tmp_path / 'request.json')!r}, 'wb').write(os.read(fd, 65536))\n"
        'os.write(fd, b\'{"Kind":"ready","Value":"1"}\\n\')\n'
        f"os.write(fd, {reply.encode() + b'\n'!r})",
    )


_OPTIONS = [("a", "A", False), ("b", "B", False)]


def test_checklist_sends_checked_ids_and_returns_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, terminal: None
) -> None:
    client = _reply_client(tmp_path, '{"Kind":"chosen","Values":["a","b"]}')
    monkeypatch.setenv("DROVE_CHAT_BIN", str(client))
    assert go_screens.run_checklist(
        title="t", guidance="g", options=_OPTIONS, checked=["b"], theme="drove", back=True
    ) == ["a", "b"]
    request = json.loads((tmp_path / "request.json").read_text())
    assert request["Kind"] == "checklist" and request["Checked"] == ["b"]
    assert request["Back"] is True


@pytest.mark.parametrize(
    "reply",
    [
        '{"Kind":"chosen"}',
        '{"Kind":"chosen","Values":["a","zz"]}',
        '{"Kind":"chosen","Values":[[]]}',
    ],
)
def test_checklist_rejects_an_invalid_choice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, terminal: None, reply: str
) -> None:
    monkeypatch.setenv("DROVE_CHAT_BIN", str(_reply_client(tmp_path, reply)))
    with pytest.raises(ScreenFailed, match="unknown option"):
        go_screens.run_checklist(
            title="t", guidance="g", options=_OPTIONS, checked=[], theme="drove"
        )


def test_picker_back_is_only_accepted_when_offered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, terminal: None
) -> None:
    monkeypatch.setenv("DROVE_CHAT_BIN", str(_reply_client(tmp_path, '{"Kind":"back"}')))

    def pick(back: bool) -> str | None:
        return go_screens.run_picker(
            title="t", guidance="g", options=_OPTIONS, selected="a", theme="drove", back=back
        )

    with pytest.raises(go_screens.ScreenBack):
        pick(True)
    with pytest.raises(ScreenFailed, match="invalid reply"):
        pick(False)
