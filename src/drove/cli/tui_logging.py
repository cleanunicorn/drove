"""Keep Python logging off the terminal while a full-screen Go UI owns it."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def suppress_terminal_logging() -> Iterator[None]:
    """Swap root log handlers for a silent NullHandler while a terminal UI owns stderr.

    The root callback's stderr handler holds the real terminal stream, so records such as
    httpx's "HTTP Request" lines would corrupt the Bubble Tea screen. The original handlers
    are restored, unclosed and in order, on exit. The root level is left alone, so
    ``drove -v`` still lets DEBUG records through.
    """
    root = logging.getLogger()
    saved = root.handlers[:]
    handler = logging.NullHandler()
    handler.setFormatter(next((h.formatter for h in saved if h.formatter), None))
    for original in saved:
        root.removeHandler(original)
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()
        for original in saved:
            root.addHandler(original)
