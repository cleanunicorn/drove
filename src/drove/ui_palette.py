"""Terminal color palettes for the Go screens."""

from __future__ import annotations

from drove.theme import AVAILABLE_THEMES, DROVE_THEME, Theme


def palette(theme: Theme) -> dict[str, str | bool]:
    """Serialize a theme into the concrete terminal palette expected by drove-chat."""
    return {
        "Dark": theme.dark,
        "Primary": theme.primary,
        "Accent": theme.accent,
        "Good": theme.good,
        "Warn": theme.warn,
        "Bad": theme.bad,
        "Text": theme.text,
        "Muted": theme.muted,
        "Surface": theme.surface,
        "Background": theme.background,
    }


def theme_palette(name: str) -> dict[str, str | bool]:
    """The palette for a configured ``tui_theme``; unknown names use Drove's theme."""
    return palette(AVAILABLE_THEMES.get(name, DROVE_THEME))
