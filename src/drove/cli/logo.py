"""Render a startup banner or preview the available logos."""

import sys
import time
from typing import Annotated

import typer
from rich.console import Console
from rich.live import Live

from drove.cli.output import console
from drove.logo import STYLES, animation, choose_style, logo_frame


def banner(*, help_text: bool = False, style: str | None = None) -> None:
    out = console()
    interactive = sys.stdout.isatty() and out.is_interactive
    if not interactive and not (help_text or style):
        return
    name = style or choose_style()
    if name is None:
        return
    render_banner(out, name, animate=interactive)


def render_banner(out: Console, name: str, *, animate: bool, reserve: int = 0) -> None:
    """Redraw a chosen style at the current width without replaying on refresh."""
    final = logo_frame(name, out.width)
    height = final.plain.count("\n") + 1
    if not final or (reserve and height + reserve >= out.height):
        return
    poses = animation(name) if animate and out.height > height else ()
    if not poses:
        out.print(final)
        return
    with Live(console=out, auto_refresh=False) as live:
        for pose in poses:
            live.update(logo_frame(name, out.width, pose), refresh=True)
            time.sleep(pose.ms / 1000)
        live.update(final)


def logo(
    style: Annotated[str | None, typer.Argument(help=", ".join(STYLES))] = None,
    startup: Annotated[bool, typer.Option("--startup", hidden=True)] = False,
) -> None:
    """Preview all logos or animate one. Set DROVE_LOGO to a style name to keep it."""
    if startup:
        banner()
        return
    if style is not None:
        if style not in STYLES:
            raise typer.BadParameter("Choose from " + ", ".join(STYLES), param_hint="STYLE")
        banner(style=style)
        return
    out = console()
    for name in STYLES:
        out.print(name, style="bold")
        out.print(logo_frame(name, out.width))
        out.print()
