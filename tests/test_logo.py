"""CLI artwork, terminal motion, and safe fallbacks."""

from dataclasses import replace
from io import StringIO
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from drove.cli.logo import banner
from drove.cli.main import app
from drove.logo import ANIMATIONS, STYLES, animation, choose_style, logo_frame


def test_style_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DROVE_LOGO", raising=False)
    with patch("drove.logo.random.choice", return_value="wire") as pick:
        assert choose_style() == "block"
        monkeypatch.setenv("DROVE_LOGO", "typo")
        assert choose_style() == "block"
        pick.assert_not_called()
        monkeypatch.setenv("DROVE_LOGO", "random")
        assert choose_style() == "wire"
        pick.assert_called_once_with(tuple(STYLES))
    monkeypatch.setenv("DROVE_LOGO", "pixel")
    assert choose_style() == "pixel"
    monkeypatch.setenv("DROVE_LOGO", "off")
    assert choose_style() is None


def test_preview_gallery() -> None:
    result = CliRunner().invoke(app, ["logo"], env={"COLUMNS": "80", "NO_COLOR": "1"})
    assert result.exit_code == 0
    assert len(STYLES) == 11
    for name in STYLES:
        assert name + "\n" + logo_frame(name, 80).plain in result.output


@pytest.mark.parametrize("name", STYLES)
def test_logo_frames(name: str) -> None:
    for width in (30, 80):
        frames = [logo_frame(name, width, pose).plain for pose in ANIMATIONS["reveal"]]
        frames.append(logo_frame(name, width).plain)
        assert frames[-2] != frames[-1]
        if name in {"block", "pixel", "stampede", "crest", "shade"}:
            assert all(set(frame) <= set(" ▀▄█\n") for frame in frames)
            assert frames[-1].count("▀") - frames[-2].count("▀") == (2 if name == "crest" else 1)
            assert ("██  ██ ██▄▄██" in frames[-1]) == (width == 80)
        else:
            assert frames[-2] == frames[-1].replace("o", "-")
            assert all(frame.isascii() for frame in frames)
        assert frames[0] != frames[-1]
        assert len({frame.count("\n") for frame in frames}) == 1
        assert all(len(line) <= width for frame in frames for line in frame.splitlines())


@pytest.mark.parametrize("interactive,animate", [(True, True), (True, False), (False, True)])
def test_startup_motion(monkeypatch: pytest.MonkeyPatch, interactive: bool, animate: bool) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    stream = StringIO()
    out = Console(file=stream, width=80, force_terminal=True, force_interactive=True)
    monkeypatch.setenv("DROVE_LOGO", "classic")
    monkeypatch.setenv("DROVE_LOGO_ANIMATION", str(int(animate)))
    with (
        patch("drove.cli.logo.console", return_value=out),
        patch("sys.stdout.isatty", return_value=interactive),
        patch("drove.cli.logo.time.sleep") as sleep,
    ):
        banner()
    assert sleep.call_count == (len(ANIMATIONS["reveal"]) if interactive and animate else 0)
    assert ("/#o#" in stream.getvalue()) == interactive
    assert ("/#-#" in stream.getvalue()) == (interactive and animate)


def test_block_motion_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DROVE_LOGO_ANIMATION", raising=False)
    with patch("drove.logo.random.choice", return_value=ANIMATIONS["hop"]) as pick:
        assert animation("block") == ANIMATIONS["hop"]
        pick.assert_called_once_with(tuple(ANIMATIONS.values()))
    monkeypatch.setenv("DROVE_LOGO_ANIMATION", "off")
    assert not animation("block")


@pytest.mark.parametrize("move", ANIMATIONS)
def test_block_animation(move: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DROVE_LOGO_ANIMATION", move)
    poses = animation("block")
    assert poses == ANIMATIONS[move]
    assert animation("classic") == ANIMATIONS["reveal"]
    duration = sum(p.ms for p in poses)
    if move == "charge":
        assert 600 < duration <= 800
        assert not any(p.effect for p in poses)
    else:
        assert 0 < duration < 600
    resting = logo_frame("block", 80).plain.split("\n")
    assert not logo_frame("block", 17)
    frames = set()
    for pose in poses:
        lines = logo_frame("block", 80, pose).plain.split("\n")
        assert len(lines) == len(resting)
        assert [line[21:] for line in lines] == [line[21:] for line in resting]
        assert [line[:18].rstrip() for line in lines] == logo_frame("block", 18, pose).plain.split(
            "\n"
        )
        frames.add(tuple(lines))
    assert len(frames) >= 3


@pytest.mark.parametrize("move", ["snort", "sparkle"])
def test_colored_effects_stay_clear_of_bison(move: str) -> None:
    console = Console(color_system="truecolor")
    colors = set()
    for pose in ANIMATIONS[move]:
        base = logo_frame("block", 18, replace(pose, effect=())).plain.split("\n")
        lines = logo_frame("block", 18, pose).split("\n", allow_blank=True)
        for x, y, glyphs in pose.effect:
            assert not base[y][x : x + len(glyphs)].strip()
            assert lines[y].plain[x : x + len(glyphs)] == glyphs
            color = lines[y].get_style_at_offset(console, x).color
            assert color is not None
            assert color.name == pose.tint
            colors.add(color.get_truecolor())
    assert colors
    if move == "snort":
        assert len(colors) > 1
        assert all(rgb.blue > rgb.red for rgb in colors)


def test_logo_style_argument() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["logo", "block"], env={"COLUMNS": "80"})
    assert result.exit_code == 0
    assert result.output.strip() == logo_frame("block", 80).plain.strip()
    invalid = runner.invoke(app, ["logo", "unknown"])
    assert invalid.exit_code == 2
    assert "Choose from" in invalid.output


def test_init_and_wizard_use_startup_banner(tmp_path) -> None:
    runner = CliRunner()
    with patch("drove.cli.main.banner") as show:
        result = runner.invoke(app, ["-c", str(tmp_path / "config.toml"), "init"])
        assert result.exit_code == 0
        show.assert_called_once_with()
    with patch("drove.cli.logo.banner") as show:
        result = runner.invoke(app, ["logo", "--startup"])
        assert result.exit_code == 0 and not result.stdout
        show.assert_called_once_with()
