"""Time that shell commands of the model spend in ``sleep``.

``scripts/bench_chat.py`` also loads this file on its own to measure older versions, so it
imports nothing from drove.
"""

from __future__ import annotations

import re

# A number right before < or > is a file descriptor, as in "sleep 30 2>/dev/null".
_SLEEP_RE = re.compile(r"(?<![\w./-])sleep((?:[ \t]+(?:\d+(?:\.\d+)?|\.\d+)[smhd]?(?![\w.<>]))+)")
_SLEEP_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def literal_sleep_seconds(command: str) -> float:
    """Seconds of ``sleep N`` written out in *command*. One inside a loop counts once."""
    return sum(
        float(value.rstrip("smhd")) * _SLEEP_UNITS.get(value[-1], 1)
        for match in _SLEEP_RE.finditer(command)
        for value in match[1].split()
    )
