"""The guided `drove integrate`, driven through scripted screens."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from click.testing import Result
from typer.testing import CliRunner

from drove import go_screens
from drove.cli import integrate_guide
from drove.cli.main import app
from drove.go_screens import ScreenBack, ScreenFailed, ScreenUnavailable
from tests.test_integrations import TOOL_THINK_TEMPLATE, _model

BACK = object()
CANCEL = object()
Run = Callable[..., Result]


class Script:
    """Answer each screen in turn and record what it showed."""

    def __init__(self) -> None:
        self.answers: list[Any] = []
        self.shown: list[dict[str, Any]] = []

    def __call__(self, **screen: Any) -> Any:
        self.shown.append(screen)
        answer = self.answers.pop(0)
        if answer is BACK:
            assert screen["back"]
            raise ScreenBack
        if answer is CANCEL:
            return None
        ids = [option_id for option_id, _, _ in screen["options"]]
        for value in answer if isinstance(answer, list) else [answer]:
            assert value in ids
        assert isinstance(answer, list) == ("checked" in screen)
        return answer

    def labels(self, index: int) -> dict[str, str]:
        return {option_id: label for option_id, label, _ in self.shown[index]["options"]}


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Script:
    script = Script()
    monkeypatch.setattr(integrate_guide, "run_picker", script)
    monkeypatch.setattr(integrate_guide, "run_checklist", script)
    return script


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Run:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi"))
    monkeypatch.delenv("OPENCODE_CONFIG", raising=False)
    monkeypatch.delenv("KILO_CONFIG", raising=False)
    monkeypatch.setattr(go_screens, "is_terminal", lambda: True)
    monkeypatch.setattr(
        integrate_guide.shutil, "which", lambda name: name if name == "pi" else None
    )
    _model(tmp_path / "models", "coder", ctx=65536, template=TOOL_THINK_TEMPLATE)
    _model(tmp_path / "models", "small", ctx=8192)
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'models_dir = "{tmp_path / "models"}"\nlisten_port = 9999\n')

    def invoke(*args: str, input: str | None = None) -> Result:
        return CliRunner().invoke(app, ["-c", str(cfg), "integrate", *args], input=input)

    return invoke


@pytest.fixture
def opencode(tmp_path: Path) -> Path:
    return tmp_path / "xdg" / "opencode" / "opencode.json"


def test_first_run_registers_checked_models_and_default(
    script: Script, run: Run, opencode: Path
) -> None:
    script.answers = [["opencode"], ["coder"], "model:coder", "apply"]
    result = run()
    assert result.exit_code == 0, result.output

    data = json.loads(opencode.read_text())
    assert list(data["provider"]["drove"]["models"]) == ["coder"]
    assert data["model"] == "drove/coder"
    agents, models, default, review = script.shown
    assert agents["selected"] == "pi"  # The first installed agent.
    assert not agents["back"]
    assert script.labels(0)["pi"] == "pi · installed, not connected yet"
    assert "not found" in script.labels(0)["opencode"]
    assert models["checked"] == ["coder", "small"]
    assert script.labels(1)["coder"] == "coder · 65,536 context · tools · reasoning"
    assert default["selected"] == "keep"
    assert f"Writes: {opencode} (new file)" in review["guidance"]
    assert "Default model: drove/coder" in review["guidance"]
    assert "drove serve" in result.output


def test_connected_agent_starts_from_its_models_and_drops_unchecked_ones(
    script: Script, run: Run, opencode: Path
) -> None:
    assert run("opencode", "-d", "coder").exit_code == 0
    script.answers = [["opencode"], "update", ["small"], "keep", "apply"]
    result = run()
    assert result.exit_code == 0, result.output

    data = json.loads(opencode.read_text())
    assert list(data["provider"]["drove"]["models"]) == ["small"]
    assert "model" not in data
    assert script.labels(0)["opencode"] == "opencode · connected with 2 drove models"
    assert script.shown[2]["checked"] == ["coder", "small"]
    # The current default is going away, so there is nothing to keep.
    assert script.labels(3)["keep"].startswith("No default")
    assert "opencode: removes coder" in script.shown[4]["guidance"]


def test_guided_removal_deletes_the_provider(script: Script, run: Run, opencode: Path) -> None:
    run("opencode")
    script.answers = [["opencode"], "remove", "apply"]
    result = run()
    assert result.exit_code == 0, result.output
    assert json.loads(opencode.read_text())["provider"] == {}
    assert "opencode.json.bak" in script.shown[2]["guidance"]


def test_back_returns_through_every_step(script: Script, run: Run, opencode: Path) -> None:
    run("opencode", "small")
    before = opencode.read_bytes()
    script.answers = [
        *(["opencode"], "update", ["coder"], "model:coder"),
        *(BACK, BACK, BACK, BACK),  # review, default, models, action
        ["pi"],
        CANCEL,
    ]
    result = run()
    assert result.exit_code == 0 and "Nothing was changed" in result.output
    assert opencode.read_bytes() == before
    shown = script.shown
    assert shown[5]["selected"] == "model:coder"  # Earlier answers are kept.
    assert shown[6]["checked"] == ["coder"]
    assert shown[8]["selected"] == "opencode"


def test_back_from_removal_review_returns_to_the_action(script: Script, run: Run) -> None:
    run("opencode")
    script.answers = [["opencode"], "remove", BACK, BACK, CANCEL]
    assert run().exit_code == 0
    assert script.answers == []


@pytest.mark.parametrize("flag", [True, False])
def test_dry_run_prints_without_writing(
    script: Script, run: Run, opencode: Path, flag: bool
) -> None:
    # --dry-run already promises not to write, so it needs no review.
    script.answers = [["opencode"], ["coder"], "keep", *([] if flag else ["preview"])]
    result = run(*(["--dry-run"] if flag else []))
    assert result.exit_code == 0, result.output
    assert f"# {opencode}" in result.stdout and not opencode.exists()
    assert script.answers == []


def test_command_line_options_are_not_asked_again(script: Script, run: Run, tmp_path: Path) -> None:
    target = tmp_path / "other" / "models.json"
    script.answers = ["pi", ["coder"], "apply"]
    result = run("-d", "coder", "--base-url", "http://host/v1", "-f", str(target))
    assert result.exit_code == 0, result.output
    assert "bb" not in script.labels(0)  # It supports none of these options.
    assert "http://host/v1" in target.read_text()
    assert json.loads(target.with_name("settings.json").read_text())["defaultModel"] == "coder"


def test_remove_flag_skips_to_the_review(script: Script, run: Run, opencode: Path) -> None:
    run("opencode")
    script.answers = [["opencode"], "apply"]
    assert run("--remove").exit_code == 0
    assert json.loads(opencode.read_text())["provider"] == {}


def test_up_to_date_agent_skips_the_review(script: Script, run: Run) -> None:
    run("opencode")
    script.answers = [["opencode"], "update", ["coder", "small"], "keep"]
    result = run()
    assert result.exit_code == 0 and "already up to date" in result.output


def test_unknown_default_fails_before_choosing_models(script: Script, run: Run) -> None:
    script.answers = [["pi"]]
    result = run("-d", "codr")
    assert result.exit_code == 1 and "Did you mean 'coder'" in result.stderr


def test_unreadable_config_is_labelled_and_reported(
    script: Script, run: Run, opencode: Path
) -> None:
    opencode.parent.mkdir(parents=True)
    opencode.write_text("[1]")
    script.answers = [["opencode"]]
    result = run()
    assert script.labels(0)["opencode"] == f"opencode · cannot read {opencode}"
    assert result.exit_code == 1 and "Could not read" in result.stderr


def test_no_chat_models_points_to_download(script: Script, run: Run, tmp_path: Path) -> None:
    for primary in (tmp_path / "models").rglob("*.gguf"):
        primary.unlink()
    script.answers = [["pi"]]
    result = run()
    assert result.exit_code == 1 and "drove models download" in result.stderr


@pytest.mark.parametrize("registered", [True, False])
def test_bb_offers_removal_only_when_registered(
    script: Script, run: Run, monkeypatch: pytest.MonkeyPatch, registered: bool
) -> None:
    monkeypatch.setattr(integrate_guide.shutil, "which", lambda name: name)
    agents = [{"id": "other"}, *([{"id": "drove"}] if registered else [])]
    bb = Mock()
    bb.return_value.stdout = json.dumps({"values": {"customAgents": json.dumps(agents)}})
    monkeypatch.setattr("drove.cli.integrate.subprocess.run", bb)
    script.answers = [["bb"], *(["remove"] if registered else []), "apply"]
    result = run()
    assert result.exit_code == 0, result.output
    saved = json.loads(bb.call_args.args[0][-1])
    assert [a["id"] for a in saved] == (["other"] if registered else ["other", "drove"])


def test_missing_bb_is_not_offered(script: Script, run: Run) -> None:
    script.answers = [CANCEL]
    run()
    assert set(script.labels(0)) == {"opencode", "pi", "kilo"}


def test_several_agents_share_models_default_and_review(
    script: Script, run: Run, opencode: Path, tmp_path: Path
) -> None:
    run("opencode", "-d", "coder")
    script.answers = [["opencode", "pi"], "update", ["small"], "keep", "apply"]
    result = run()
    assert result.exit_code == 0, result.output

    data = json.loads(opencode.read_text())
    assert list(data["provider"]["drove"]["models"]) == ["small"] and "model" not in data
    pi = json.loads((tmp_path / "pi" / "models.json").read_text())
    assert [m["id"] for m in pi["providers"]["drove"]["models"]] == ["small"]
    _, action, models, _, review = script.shown
    assert action["guidance"].startswith("opencode is already connected")
    # Only the connected agent can be removed.
    assert script.labels(1) == {
        "update": "Connect or refresh opencode and pi",
        "remove": "Remove drove from opencode",
    }
    assert "opencode and pi see" in models["guidance"]
    text = review["guidance"]
    assert text.startswith("Review: Connect opencode and pi\n")
    assert "opencode: removes coder" in text and "opencode none, pi none" in text
    assert str(opencode) in text and str(tmp_path / "pi" / "models.json") in text
    assert "Updated opencode" in result.output and "Updated pi" in result.output
    assert result.output.count("Next:") == 1


def test_removing_several_agents_only_touches_connected_ones(
    script: Script, run: Run, opencode: Path, tmp_path: Path
) -> None:
    run("opencode")
    run("kilo")
    script.answers = [["opencode", "pi", "kilo"], "remove", "apply"]
    result = run()
    assert result.exit_code == 0, result.output
    assert json.loads(opencode.read_text())["provider"] == {}
    kilo = tmp_path / "xdg" / "kilo" / "kilo.json"
    assert json.loads(kilo.read_text())["provider"] == {}
    assert not (tmp_path / "pi").exists()


def test_several_agents_keep_their_own_defaults(
    script: Script, run: Run, opencode: Path, tmp_path: Path
) -> None:
    opencode.parent.mkdir(parents=True)
    opencode.write_text('{"model": "other/x"}')
    script.answers = [["opencode", "pi"], ["coder"], "keep", "apply"]
    assert run().exit_code == 0
    assert script.labels(2)["keep"] == "Keep each agent's current default"
    assert "Default model: opencode other/x, pi none" in script.shown[3]["guidance"]
    assert json.loads(opencode.read_text())["model"] == "other/x"
    assert not (tmp_path / "pi" / "settings.json").exists()


def test_a_failed_write_changes_no_agent(
    script: Script, run: Run, opencode: Path, tmp_path: Path
) -> None:
    (tmp_path / "pi").write_text("not a directory")
    script.answers = [["opencode", "pi"], ["coder"], "keep", "apply"]
    result = run()
    assert result.exit_code == 1 and "nothing was changed" in " ".join(result.stderr.split())
    assert not opencode.exists()


@pytest.mark.parametrize("preview", [True, False])
def test_bb_joins_other_agents_in_one_review(
    script: Script,
    run: Run,
    monkeypatch: pytest.MonkeyPatch,
    opencode: Path,
    preview: bool,
) -> None:
    monkeypatch.setattr(integrate_guide.shutil, "which", lambda name: name)
    bb = Mock()
    bb.return_value.stdout = json.dumps({"values": {"customAgents": "[]"}})
    monkeypatch.setattr("drove.cli.integrate.subprocess.run", bb)
    script.answers = [["opencode", "bb"], ["coder"], "keep", "preview" if preview else "apply"]
    result = run()
    assert result.exit_code == 0, result.output
    assert "see" in script.shown[1]["guidance"] and "bb" not in script.shown[1]["guidance"]
    assert "bb: adds drove as an agent" in script.shown[3]["guidance"]
    assert opencode.exists() is not preview
    assert ("set" in bb.call_args.args[0]) is not preview
    assert ("# bb customAgents" in result.stdout) is preview


def test_going_back_keeps_several_agents_checked(script: Script, run: Run) -> None:
    script.answers = [["opencode", "pi"], BACK, ["pi"], BACK, CANCEL]
    run()
    agents = [screen for screen in script.shown if not screen["back"]]
    assert agents[1]["checked"] == ["opencode", "pi"]
    # One agent is only highlighted, so Enter on another row chooses that row.
    assert agents[2]["checked"] == [] and agents[2]["selected"] == "pi"


def test_without_a_terminal_an_agent_is_required(
    script: Script, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(go_screens, "is_terminal", lambda: False)
    result = run()
    assert result.exit_code == 2 and "drove integrate opencode" in result.output
    assert script.shown == []


def test_plain_prompts_replace_an_unavailable_go_client(
    run: Run, monkeypatch: pytest.MonkeyPatch, opencode: Path
) -> None:
    pick = Mock(side_effect=ScreenUnavailable("no Go"))
    monkeypatch.setattr(integrate_guide, "run_checklist", pick)
    # Invalid agent, opencode, back, opencode, invalid and valid models, default, apply.
    result = run(input="9\n1\nb\n1\n1 7\n1,2\n2\n\n")
    assert result.exit_code == 0, result.output
    pick.assert_called_once()  # It warns once, then stays with plain prompts.
    data = json.loads(opencode.read_text())
    assert set(data["provider"]["drove"]["models"]) == {"coder", "small"}
    assert data["model"] == "drove/coder"


@pytest.mark.parametrize("answer", ["q\n", ""])
def test_plain_prompt_quit_and_eof_change_nothing(
    run: Run, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answer: str
) -> None:
    monkeypatch.setattr(
        integrate_guide, "run_checklist", Mock(side_effect=ScreenUnavailable("no Go"))
    )
    result = run(input=answer)
    assert result.exit_code == 0 and "Nothing was changed" in result.output
    assert not (tmp_path / "xdg").exists()


def test_crashed_screen_names_the_scripted_command(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(integrate_guide, "run_checklist", Mock(side_effect=ScreenFailed("crashed")))
    result = run()
    assert result.exit_code == 1 and "drove integrate AGENT" in " ".join(result.stderr.split())
