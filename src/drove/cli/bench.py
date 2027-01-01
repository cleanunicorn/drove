"""CLI helpers for ``drove tune --bench``."""

from __future__ import annotations

import json
import shlex
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

import httpx
import typer
from rich.text import Text

from drove.atomic_write import write_text_atomic
from drove.bench import BENCH_GROUPS, BenchReport
from drove.bench_results import (
    Evidence,
    SavedBenchmark,
    load_result,
    portable_report,
    result_path,
    save_result,
)
from drove.cli.output import error, fields, heading, info, section, success, table, warning
from drove.config import Config
from drove.model_config import ModelConfig


@dataclass(frozen=True)
class BenchOptions:
    """Parsed CLI options for empirical GGUF benchmarking."""

    enabled: bool = False
    wait_seconds: int = 0
    groups: tuple[str, ...] = BENCH_GROUPS
    n_prompt: int = 512
    n_gen: int = 64
    repetitions: int | None = None
    timeout_seconds: float = 600.0
    drove_command: str = "drove"
    #: Apply saved results instead of measuring.
    apply_last: bool = False
    #: With *apply_last*, use the last run over every group instead of the latest run.
    apply_full: bool = False
    #: Options to record with each result, so its plan can be rebuilt later.
    fix: tuple[str, ...] = ()
    perf_cores: int | None = None
    arguments: tuple[str, ...] = ()
    #: Models with a saved result that still has to be applied.
    pending: list[str] = field(default_factory=list)
    #: The subset whose saved file also holds an earlier full result.
    pending_full: list[str] = field(default_factory=list)


def print_bench_header(
    out: Any,
    model_name: str,
    opts: BenchOptions,
    *,
    pinned: set[str],
    values: Mapping[str, Any],
    rows: Iterable[tuple[str, object]],
) -> None:
    """Name the model before its first trial. The plan only follows the last one."""
    fixed = []
    for key in sorted(pinned):
        value = values.get(key)
        # A list reads as it was typed: --fix ple=a.gguf,b.gguf
        text = ",".join(value) if isinstance(value, list) else value
        fixed.append(key if value is None else f"{key}={text}")
    heading(out, "Model benchmark", model_name)
    fields(
        out,
        [
            *rows,
            ("Groups", ", ".join(opts.groups)),
            *([("Pinned (--fix)", ", ".join(fixed))] if fixed else []),
        ],
    )
    out.print()


def print_bench_summary(out: Any, report: BenchReport, *, pinned: set[str]) -> None:
    """Render empirical stage results and end-to-end speedup into *out*.

    *pinned* holds the keys of ``--fix``. The report also fixes every key that
    the configuration sets outside the sidecar.
    """
    section(out, "Empirical benchmark")
    delta_pct = report.speedup_pct
    delta_sign = "+" if delta_pct >= 0 else ""
    configured = [key for key in report.fixed_keys if key not in pinned]
    fields(
        out,
        [
            ("llama-server", report.llama_server_bin),
            *([("Pinned (--fix)", ", ".join(sorted(pinned)))] if pinned else []),
            *([("Fixed by config", ", ".join(configured))] if configured else []),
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


def load_saved_result(conf: Config, model_name: str, opts: BenchOptions) -> SavedBenchmark:
    """Return the model's saved benchmark, or exit with the command that creates one."""
    command = shlex.join(["tune", model_name])
    rerun = f"Run the benchmark first:\n  {opts.drove_command} {command} --bench"
    try:
        saved = load_result(conf.benchmarks_dir, model_name)
    except (OSError, ValueError) as exc:
        detail = str(exc) if isinstance(exc, OSError) else "not a valid benchmark result"
        path = result_path(conf.benchmarks_dir, model_name)
        error(f"Could not use the saved benchmark in {path}: {detail}.", next_step=rerun)
        raise typer.Exit(1) from None
    if saved is None:
        error(f"No saved benchmark for '{model_name}'.", next_step=rerun)
        raise typer.Exit(1)
    if opts.apply_full and not saved.is_full:
        if saved.full is None:
            error(
                f"No full benchmark saved for '{model_name}', only one of "
                f"{', '.join(saved.groups)}.",
                next_step=rerun,
            )
            raise typer.Exit(1)
        return saved.full
    return saved


def note_full_result(saved: SavedBenchmark, current: ModelConfig) -> None:
    """Before a partial result is written, mention an unapplied full one."""
    if saved.full is not None and not saved.full.winners_in(current):
        info(
            f"This result only covers {', '.join(saved.groups)}. The full benchmark from "
            f"{local_time(saved.full)} stays saved, but it was measured with your previous "
            "settings. To use it instead, restore them and run --apply-full."
        )


def refuse_stale_result(saved: SavedBenchmark, reasons: list[str], drove_command: str) -> NoReturn:
    error(
        f"The benchmark saved for '{saved.model}' on {local_time(saved)} is out of date: "
        f"{'; '.join(reasons)}. No settings written.",
        next_step=f"Run the benchmark again:\n  {saved.rerun_command(drove_command)}",
    )
    raise typer.Exit(1)


def local_time(saved: SavedBenchmark) -> str:
    return saved.created_at.astimezone().strftime("%Y-%m-%d %H:%M")


def _fail_verification(model_name: str, report: BenchReport) -> NoReturn:
    """Explain a failed run once per distinct cause, then stop tuning this model."""
    if failure := report.verification_failure:
        # Sweeps can share a failed launch. A fresh verification can
        # fail differently, so preserve each distinct cause once.
        for reason in dict.fromkeys(report.sweep_failures.values()):
            if reason != failure.reason:
                warning(f"Earlier benchmark sweep failed: {reason}.")
        detail = f": {failure.reason}"
        if report.baseline_score > 0:
            detail = f": baseline passed, but the tuned settings failed ({failure.reason})"
        next_step = failure.hint
    else:
        for note in report.notes:
            warning(note)
        detail = ""
        next_step = "Check free memory and llama.cpp compatibility, then retry."
    error(
        f"Benchmark verification failed for {model_name}{detail}. No settings written.",
        next_step=next_step,
    )
    raise typer.Exit(1)


def save_verified_result(
    conf: Config,
    model_name: str,
    primary: Path,
    opts: BenchOptions,
    report: BenchReport,
    evidence: Evidence | OSError,
    *,
    current: ModelConfig,
    kv_quant: bool,
    lock_weights: bool,
) -> str | None:
    """Keep a verified result for ``--apply-last`` and return the name it is saved under.

    *model_name* is the store's own name. A failure only costs the reuse, so it
    warns and returns None.
    """
    try:
        if isinstance(evidence, OSError):
            raise evidence
        saved = save_result(
            conf.benchmarks_dir,
            SavedBenchmark(
                created_at=datetime.now(UTC),
                model=model_name,
                kv_quant=kv_quant,
                perf_cores=opts.perf_cores,
                fix=list(opts.fix),
                bench_arguments=list(opts.arguments),
                lock_weights=lock_weights,
                groups=list(opts.groups),
                evidence=evidence,
                report=portable_report(report, primary, conf.models_dir),
            ),
        )
    except (OSError, ValueError) as exc:
        warning(f"Could not save the benchmark result for later use: {exc}")
        return None
    info(f"Saved the benchmark result to {result_path(conf.benchmarks_dir, model_name)}.")
    if saved.full is not None and not saved.full.winners_in(current):
        opts.pending_full.append(model_name)
    return model_name


def finish_bench(
    opts: BenchOptions, output_path: Path | None, reports: list[BenchReport], *, multi: bool
) -> None:
    """Write the requested report, then end with the command that applies saved results."""
    try:
        if reports:
            write_bench_output(output_path, reports, multi=multi)
    finally:
        if opts.pending:
            target = "--all" if multi else shlex.quote(opts.pending[0])
            command = f"{opts.drove_command} tune {target}"
            earlier = (
                f"\nOr apply the earlier full benchmark instead:\n  {command} --apply-full"
                if opts.pending_full
                else ""
            )
            info(
                "Nothing was applied, but the benchmark result is saved.",
                next_step="Apply it without running the benchmark again:\n"
                f"  {command} --apply-last{earlier}",
            )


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
