"""Terminal colors for the Go screens, derived from Drove's Textual themes."""

from __future__ import annotations

from textual.color import Color
from textual.theme import BUILTIN_THEMES, Theme

from drove.theme import DROVE_THEME


def palette(theme: Theme) -> dict[str, str | bool]:
    """Resolve theme defaults and explicit overrides into concrete terminal colors."""
    colors = theme.to_color_system().generate() | theme.variables

    def text_color(name: str) -> str:
        value = colors[f"text-{name}"]
        if theme.ansi:
            index = Color.parse(value).ansi
            if index is not None and index >= 0:
                return str(index)  # Lip Gloss uses numeric ANSI color indices.
        return value

    # Default "auto 60%" needs a concrete substitute in a terminal.
    muted = theme.variables.get("text-muted", "#a0abbd" if theme.dark else "#616970")
    return {
        "Dark": theme.dark,
        "Primary": text_color("primary"),
        "Accent": text_color("accent"),
        "Good": text_color("success"),
        "Warn": text_color("warning"),
        "Bad": text_color("error"),
        "Text": theme.foreground or colors["foreground"],
        "Muted": "8" if theme.ansi else muted,
        "Surface": theme.surface or colors["surface"],
        "Background": theme.background or colors["background"],
    }


def theme_palette(name: str) -> dict[str, str | bool]:
    """The palette for a configured ``tui_theme``; unknown names use Drove's theme."""
    theme = DROVE_THEME if name == DROVE_THEME.name else BUILTIN_THEMES.get(name, DROVE_THEME)
    return palette(theme)
