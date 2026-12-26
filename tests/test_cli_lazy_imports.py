"""Ensure CLI startup stays lazy and avoids heavy modules until needed."""

from __future__ import annotations

import json
import subprocess
import sys

_EAGER_FORBIDDEN = (
    "drove.bench",
    "drove.cli.doctor",
    "drove.cli.models",
    "drove.cli.server",
    "drove.cli.runtime",
    "drove.cli.integrate",
    "drove.cli.upgrade",
    "drove.config",
    "drove.hardware",
    "httpx",
    "uvicorn",
    "pydantic",
    "rich.console",
)


def test_cli_main_import_stays_lazy() -> None:
    code = (
        "import json, sys, drove.cli.main\n"
        f"forbidden = {list(_EAGER_FORBIDDEN)!r}\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert json.loads(result.stdout) == []
