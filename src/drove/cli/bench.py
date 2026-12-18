"""CLI helpers for ``drove tune --bench``."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import typer
from rich.text import Text

from drove.atomic_write import write_text_atomic
from drove.bench import BENCH_GROUPS, BenchReport
from drove.cli.output import error, fields, info, section, success, table
from drove.config import Config

_BENCH_FLAGS_CACHE: dict[tuple[str, int], set[str]] = {}
_FLAG_TOKEN_RE = re.compile(r"(?:^|[\s,\[|])(--?[A-Za-z0-9][A-Za-z0-9-]*)")


@dataclass(frozen=True)
class BenchOptions:
    """Parsed CLI options for empirical GGUF benchmarking."""

    enabled: bool = False
    wait_seconds: int = 0
    groups: tuple[str, ...] = BENCH_GROUPS
    n_prompt: int = 256
    n_gen: int = 64
    repetitions: int = 1
    timeout_seconds: float = 600.0


def print_bench_summary(out: Any, report: BenchReport) -> None:
    """Render empirical stage results and end-to-end speedup into *out*."""
    section(out, "Empirical benchmark")
    delta_pct = report.speedup_pct
    delta_sign = "+" if delta_pct >= 0 else ""
    fields(
        out,
        [
            ("llama-bench", report.llama_bench_bin),
            *(
                [("llama-completion", report.llama_completion_bin)]
                if report.llama_completion_bin
                else []
            ),
            *([("Pinned (--fix)", ", ".join(report.fixed_keys))] if report.fixed_keys else []),
            (
                "Baseline speed",
                f"{report.baseline_pp_tps:.1f} pp tok/s · {report.baseline_tg_tps:.1f} tg tok/s "
                f"({report.baseline_score:.1f} eff tok/s)",
            ),
            (
                "Tuned speed",
                f"{report.final_pp_tps:.1f} pp tok/s · {report.final_tg_tps:.1f} tg tok/s "
                f"({report.final_score:.1f} eff tok/s · {delta_sign}{delta_pct:.1f}%)",
            ),
        ],
    )
    if report.stages:
        stage_table = table("STAGE", "RUNNER", "WINNER", "PP (tok/s)", "TG (tok/s)", "GAIN")
        stage_table.columns[0].style = "cyan"
        for st in report.stages:
            gain = st.speedup_pct
            gain_str = f"+{gain:.1f}%" if gain > 0.05 else "0.0% (kept)"
            tg_str = f"{st.winner_tg_tps:.1f}" if st.winner_tg_tps > 0 else "—"
            stage_table.add_row(
                Text(st.stage),
                Text(st.runner),
                Text(st.winner_label),
                Text(f"{st.winner_pp_tps:.1f}"),
                Text(tg_str),
                Text(gain_str),
            )
        out.print(stage_table)


def discover_bench_flags(binary: str) -> set[str] | None:
    """Discover optional switches on *binary* once per executable mtime."""
    cache_key: tuple[str, int] | None = None
    try:
        cache_key = (binary, os.stat(binary).st_mtime_ns)
        if cache_key in _BENCH_FLAGS_CACHE:
            return _BENCH_FLAGS_CACHE[cache_key]
    except OSError:
        pass
    try:
        help_result = subprocess.run(
            [binary, "--help"], capture_output=True, text=True, errors="replace", timeout=10
        )
    except OSError, subprocess.SubprocessError:
        return None
    help_text = help_result.stdout + "\n" + help_result.stderr
    flags = set(_FLAG_TOKEN_RE.findall(help_text))
    if "-m" not in flags and "--model" not in flags:
        return None
    if cache_key is not None:
        _BENCH_FLAGS_CACHE[cache_key] = flags
    return flags


def wait_for_idle_server(conf: Config, seconds: int) -> None:
    """Wait for normal idle eviction without interrupting serving requests."""
    host = conf.listen_host.strip("[]")
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    if ":" in host:
        host = f"[{host}]"
    deadline = time.monotonic() + seconds
    info("Waiting for the Drove server to release loaded models ...")
    while True:
        try:
            response = httpx.get(
                f"http://{host}:{conf.listen_port}/status", timeout=2.0, trust_env=False
            )
            response.raise_for_status()
            status = response.json()
            if status["models"] == [] and status["requests"]["active"] == 0:
                return
        except httpx.ConnectError:
            # No running proxy is the normal case for standalone tuning.
            return
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            error(f"Cannot check Drove server status: {exc}")
            raise typer.Exit(1) from exc
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            error(
                "Timed out waiting for Drove to release models.",
                next_step="Check drove server status and the idle timeout, then retry.",
            )
            raise typer.Exit(1)
        time.sleep(min(5.0, remaining))


def write_bench_output(
    output_path: Path | None,
    reports: list[BenchReport],
    *,
    multi: bool,
) -> None:
    """Persist structured JSON benchmark reports when ``--bench-output`` is set."""
    if output_path is None:
        return
    payload: Any = (
        {"models": [r.to_json_dict() for r in reports]}
        if multi
        else (reports[0].to_json_dict() if reports else {})
    )
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(output_path, json.dumps(payload, indent=2) + "\n")
    except OSError as exc:
        error(f"Could not write benchmark report to {output_path}: {exc}")
        raise typer.Exit(1) from exc
    success(f"Saved benchmark report to {output_path}.")
