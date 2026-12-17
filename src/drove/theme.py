"""Shared Textual theme for Drove's chat, pickers and observer."""

from textual.theme import Theme

DROVE_THEME = Theme(
    name="drove",
    primary="#4378ad",
    secondary="#325479",
    accent="#ff916a",
    foreground="#e3e7ed",
    background="#11141a",
    surface="#181c24",
    panel="#303640",
    success="#73dbb2",
    warning="#f6cb75",
    error="#ff9090",
    variables={
        "text": "#e3e7ed",
        "text-muted": "#a0abbd",
        "text-accent": "#ff916a",
        "text-primary": "#8dc6ff",
        "text-success": "#73dbb2",
        "text-warning": "#f6cb75",
        "text-error": "#ff9090",
    },
)
