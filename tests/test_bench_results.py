"""Tests for saved ``drove tune --bench`` results and ``--apply-last``."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from click.testing import Result
from typer.testing import CliRunner

import drove.bench as bench_mod
from drove.bench import BenchReport, ServerTrialResult
from drove.cli.main import app
from drove.gguf import GGUFModelProfile, ModelMetadata
from drove.hardware import HardwareProfile, LlamaServerCapabilities
from drove.model_config import load_model_config

_GIB = 1024**3
_BENCH = ("--bench", "--bench-vars", "threads")
_FULL = ("--bench",)
_SIDECAR = """\
mmproj = "mmproj.gguf"
cache_reuse = 64
extra_args = ["--api-key", "private", "--device", "CUDA0"]

[download]
repo_id = "org/repo"
files = ["{name}.gguf"]
"""


@dataclass
class Host:
    """One fake machine: a model store, a llama-server file and the hardware."""

    root: Path
    models: Path
    server: Path
    config: Path
    hardware: HardwareProfile
    launches: int = 0
    can_lock: bool = False

    def write_config(self, extra: str = "") -> None:
        self.config.write_text(
            f'models_dir = "{self.models}"\nllama_server_bin = "{self.server}"\n{extra}'
        )

    def add_model(self, name: str) -> None:
        directory = self.models / name
        directory.mkdir(parents=True)
        (directory / f"{name}.gguf").write_bytes(b"GGUF")
        (directory / "mmproj.gguf").write_bytes(b"GGUF")
        self.sidecar(name).write_text(_SIDECAR.format(name=name))

    def sidecar(self, name: str = "qwen") -> Path:
        return self.models / name / f"{name}.toml"

    def result(self, name: str = "qwen") -> Path:
        return Path(os.environ["DROVE_BENCHMARKS_DIR"]) / f"{name}.json"

    def tune(self, *args: str) -> Result:
        return CliRunner().invoke(app, ["--config", str(self.config), "tune", *args])


def _text(result: Result) -> str:
    return " ".join(result.output.split())


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Host:
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\nexit 0\n")
    server.chmod(0o755)
    hardware = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=64 * _GIB,
        perf_cores=8,
        logical_cpus=16,
        gpu_backend="cuda",
        gpu_name="NVIDIA RTX",
        gpu_vram_bytes=24 * _GIB,
        gpu_count=1,
    )
    host = Host(tmp_path, tmp_path / "models", server, tmp_path / "config.toml", hardware)
    host.write_config()
    host.add_model("qwen")

    profile = GGUFModelProfile(
        metadata=ModelMetadata(
            architecture="qwen3",
            block_count=32,
            context_length=131072,
            head_count=32,
            head_count_kv=8,
            key_length=128,
            value_length=128,
        ),
        total_bytes=8 * _GIB,
    )
    doctor = "drove.cli.doctor"
    monkeypatch.setattr(f"{doctor}.detect_hardware", lambda *_a: host.hardware)
    monkeypatch.setattr(
        f"{doctor}.detect_llama_capabilities",
        lambda *_a: LlamaServerCapabilities(fit=True, ctx_checkpoints=True, mlock=True),
    )
    monkeypatch.setattr(f"{doctor}.runtime_device_sizes", lambda *_a: {"CUDA0": 24576})
    monkeypatch.setattr(f"{doctor}.inspect_gguf_model", lambda *_a, **_k: profile)
    monkeypatch.setattr(f"{doctor}.uses_sliding_window_attention", lambda *_a: False)
    monkeypatch.setattr("drove.workload.can_lock_weights", lambda _size: host.can_lock)

    def runner(cmd: list[str], *_args: Any) -> ServerTrialResult:
        host.launches += 1
        fast = cmd[cmd.index("--poll") + 1] == "0" if "--poll" in cmd else False
        return ServerTrialResult(*((220.0, 48.0) if fast else (180.0, 40.0)))

    measure = bench_mod.benchmark_model_settings

    def benchmark(**kwargs: Any) -> BenchReport:
        # No sweep clears this key, so drop it here to cover cleared settings too.
        return replace(measure(**kwargs, runner=runner), cleared_keys=("cache_reuse",))

    monkeypatch.setattr(f"{doctor}.benchmark_model_settings", benchmark)
    return host


@pytest.mark.parametrize(
    "options",
    [
        (),
        ("--profile", "coding", "--kv-quant", "--perf-cores", "6"),
        ("--fix", "ctx_size=32768", "--fix", "batch_size,flash_attn"),
    ],
)
def test_apply_last_writes_what_bench_apply_would(host: Host, options: tuple[str, ...]) -> None:
    before = host.sidecar().read_text()
    preview = host.tune("qwen", *_BENCH, *options)
    assert preview.exit_code == 0, preview.output
    assert host.sidecar().read_text() == before
    lines = preview.output.rstrip().splitlines()
    assert lines[-1].endswith(f"drove --config {host.config} tune qwen --apply-last")
    launches = host.launches

    applied = host.tune("qwen", "--apply-last")
    assert applied.exit_code == 0, applied.output
    assert host.launches == launches
    replayed = host.sidecar().read_text()

    host.sidecar().write_text(before)
    direct = host.tune("qwen", *_BENCH, *options, "--apply")
    assert direct.exit_code == 0, direct.output
    assert host.launches > launches
    assert "--apply-last" not in direct.output
    assert replayed == host.sidecar().read_text()

    config = load_model_config(host.sidecar())
    assert config.poll == 0
    assert config.cache_reuse is None
    assert config.workload == ("coding" if "coding" in options else "auto")
    assert config.tuned_keys
    assert config.extra_args is not None and "private" in config.extra_args

    again = host.tune("qwen", "--apply-last")
    assert again.exit_code == 0, again.output
    assert "Already applied" in again.output
    assert replayed == host.sidecar().read_text()


def test_saved_result_has_no_secrets_or_store_paths(host: Host) -> None:
    assert host.tune("qwen", *_BENCH).exit_code == 0
    raw = host.result().read_text()
    assert "private" not in raw and "api-key" not in raw
    assert str(host.models) not in raw
    data = json.loads(raw)
    assert data["report"]["verified"] is True
    assert data["report"]["baseline_settings"]["mmproj"] == "mmproj.gguf"
    assert set(data["evidence"]["files"]) == {"qwen.gguf", "mmproj.gguf"}
    assert host.result().stat().st_mode & 0o077 == 0


def test_saved_result_survives_a_models_dir_move(host: Host) -> None:
    sidecar = host.sidecar().read_text()
    host.sidecar().write_text(
        sidecar.replace('"mmproj.gguf"', f'"{host.models}/qwen/mmproj.gguf"', 1)
    )
    assert host.tune("qwen", *_BENCH).exit_code == 0
    # Copied without modification times, the hardest case.
    new = host.root / "fast disk" / "models"
    shutil.copytree(host.models, new, copy_function=shutil.copyfile)
    shutil.rmtree(host.models)
    host.models = new
    host.write_config()
    host.sidecar().write_text(sidecar)

    result = host.tune("qwen", "--apply-last")
    assert result.exit_code == 0, result.output
    config = load_model_config(host.sidecar())
    assert config.poll == 0
    assert config.mmproj == "mmproj.gguf"


def _change_content(host: Host) -> None:
    (host.models / "qwen" / "qwen.gguf").write_bytes(b"GGUX")


def _change_weights(host: Host) -> None:
    (host.models / "qwen" / "qwen.gguf").write_bytes(b"GGUF other")


def _change_server(host: Host) -> None:
    host.server.write_text("#!/bin/sh\n# newer build\nexit 0\n")


def _change_gpu(host: Host) -> None:
    host.hardware = replace(host.hardware, gpu_name="Other GPU", gpu_vram_bytes=16 * _GIB)


def _change_sidecar(host: Host) -> None:
    host.sidecar().write_text("ctx_size = 4096\n" + host.sidecar().read_text())


def _change_host_config(host: Host) -> None:
    host.write_config("[llama_server]\ncache_ram = 1234\n")


def _lock_winner(host: Host) -> None:
    # Same effective value as measured, but raw flags now override the sidecar.
    text = host.sidecar().read_text()
    host.sidecar().write_text(text.replace('"CUDA0"', '"CUDA0", "--poll", "50"'))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_change_content, "model files changed (qwen.gguf)"),
        (_change_weights, "model files changed (qwen.gguf)"),
        (_change_server, "llama-server build changed"),
        (_change_gpu, "gpu_name: NVIDIA RTX → Other GPU"),
        (_change_sidecar, "effective settings changed (ctx_size"),
        (_change_host_config, "effective settings changed (cache_ram"),
        (_lock_winner, "effective settings changed (poll"),
    ],
)
def test_apply_last_refuses_a_stale_result(
    host: Host, change: Callable[[Host], None], reason: str
) -> None:
    bench = host.tune("qwen", *_BENCH, "--profile", "chat", "--fix", "threads=8")
    assert bench.exit_code == 0, bench.output
    launches = host.launches
    change(host)
    before = host.sidecar().read_text()

    result = host.tune("qwen", "--apply-last")
    assert result.exit_code == 1, result.output
    assert reason in _text(result)
    rerun = "tune qwen --bench --profile chat --fix threads=8 --bench-vars threads"
    assert any(line.endswith(rerun) for line in result.output.splitlines())
    assert host.sidecar().read_text() == before
    assert host.launches == launches


def test_apply_last_finishes_a_partly_applied_result(host: Host) -> None:
    assert host.tune("qwen", *_BENCH).exit_code == 0
    # One winner set by hand; the other setting is not cleared yet.
    host.sidecar().write_text("poll = 0\n" + host.sidecar().read_text())

    result = host.tune("qwen", "--apply-last")
    assert result.exit_code == 0, result.output
    config = load_model_config(host.sidecar())
    assert (config.poll, config.cache_reuse) == (0, None)


def test_partial_run_keeps_the_last_full_result(host: Host) -> None:
    assert host.tune("qwen", *_FULL).exit_code == 0
    full = json.loads(host.result().read_text())
    assert full["full"] is None
    for _ in range(2):  # A second partial run must not drop it either.
        partial = host.tune("qwen", *_BENCH)
        assert partial.exit_code == 0, partial.output
        lines = partial.output.rstrip().splitlines()
        assert lines[-1].endswith("tune qwen --apply-full")
        assert any(line.endswith("tune qwen --apply-last") for line in lines)
    data = json.loads(host.result().read_text())
    assert data["groups"] == ["threads"]
    assert data["full"] == {k: v for k, v in full.items()}

    before = host.sidecar().read_text()
    launches = host.launches
    last = host.tune("qwen", "--apply-last")
    assert last.exit_code == 0, last.output
    assert "only covers threads" in _text(last)
    host.sidecar().write_text(before)
    applied = host.tune("qwen", "--apply-full")
    assert applied.exit_code == 0, applied.output
    assert host.launches == launches
    config = load_model_config(host.sidecar())
    for key, value in full["report"]["changed_settings"].items():
        assert getattr(config, key) == value

    # A new full run replaces both.
    host.sidecar().write_text(before)
    assert host.tune("qwen", *_FULL).exit_code == 0
    assert json.loads(host.result().read_text())["full"] is None


def test_apply_full_needs_a_full_result(host: Host) -> None:
    host.add_model("other")
    assert host.tune("qwen", *_BENCH).exit_code == 0
    single = host.tune("qwen", "--apply-full")
    assert single.exit_code == 1
    assert "No full benchmark saved for 'qwen', only one of threads" in _text(single)
    assert host.tune("other", *_FULL).exit_code == 0
    both = host.tune("--all", "--apply-full")
    assert both.exit_code == 0, both.output
    assert "Skipped 1 model(s) without a saved benchmark" in _text(both)
    assert host.tune("qwen", "--apply-full", "--apply-last").exit_code == 1


def test_apply_last_ignores_memory_drift(host: Host) -> None:
    host.can_lock = True
    assert host.tune("qwen", *_BENCH, "--fix", "n_gpu_layers=0").exit_code == 0
    # Free memory decides whether weights can be locked, and totals vary by kernel.
    host.can_lock = False
    host.hardware = replace(
        host.hardware, total_memory_bytes=host.hardware.total_memory_bytes - 64 * 1024**2
    )
    result = host.tune("qwen", "--apply-last")
    assert result.exit_code == 0, result.output
    assert load_model_config(host.sidecar()).poll == 0


def test_apply_last_without_a_usable_result(host: Host) -> None:
    missing = host.tune("qwen", "--apply-last")
    assert missing.exit_code == 1
    assert "No saved benchmark for 'qwen'" in missing.output
    assert "tune qwen --bench" in missing.output
    nothing = host.tune("--all", "--apply-last")
    assert nothing.exit_code == 1
    assert "No saved benchmarks" in nothing.output

    host.result().parent.mkdir(parents=True, exist_ok=True)
    host.result().write_text("{}")
    broken = host.tune("qwen", "--apply-last")
    assert broken.exit_code == 1
    assert "not a valid benchmark result" in _text(broken)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX paths")
def test_save_failure_warns_and_keeps_the_results(host: Host) -> None:
    host.result().parent.write_text("a file, not a directory")
    output = host.root / "report.json"
    result = host.tune("qwen", *_BENCH, "--apply", "--bench-output", str(output))
    assert result.exit_code == 0, result.output
    assert "Could not save the benchmark result" in _text(result)
    assert load_model_config(host.sidecar()).poll == 0
    assert json.loads(output.read_text())["verified"] is True

    preview = host.tune("qwen", *_BENCH, "--fix", "n_parallel=2")
    assert preview.exit_code == 0, preview.output
    assert "--apply-last" not in preview.output
    assert "add --apply" in _text(preview)


def test_all_models_save_and_apply_separately(host: Host) -> None:
    host.add_model("gemma")
    bench = host.tune("--all", *_BENCH)
    assert bench.exit_code == 0, bench.output
    assert bench.output.rstrip().splitlines()[-1].endswith("tune --all --apply-last")
    assert host.result("qwen").exists() and host.result("gemma").exists()

    host.add_model("later")
    (host.models / "gemma" / "gemma.gguf").write_bytes(b"GGUF other")
    result = host.tune("--all", "--apply-last")
    assert result.exit_code == 1
    assert "model files changed (gemma.gguf)" in _text(result)
    assert "Skipped 1 model(s) without a saved benchmark" in _text(result)
    assert load_model_config(host.sidecar("qwen")).poll == 0
    assert load_model_config(host.sidecar("gemma")).poll is None


def test_result_is_shared_by_a_hugging_face_alias(host: Host) -> None:
    bench = host.tune("org/repo", *_BENCH)
    assert bench.exit_code == 0, bench.output
    assert host.result("qwen").exists()
    assert host.tune("org/repo", "--apply-last").exit_code == 0


def _fields(result: Result, title: str) -> dict[str, str]:
    """Return the rows under one heading, up to the first line that is not a row."""
    lines = result.output.splitlines()
    rows = {}
    for line in lines[lines.index(title) + 1 :]:
        label, _, value = line.strip().partition("  ")
        if line.strip() and not value:
            if rows:
                break
            continue
        if value:
            rows[label] = value.strip()
    return rows


def test_benchmark_names_the_model_before_the_first_trial(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    pins = ("ctx_size=32768", "flash_attn", "override_tensor=blk.0=CPU,blk.1=CPU")
    result = host.tune("org/repo", *_BENCH, *(arg for pin in pins for arg in ("--fix", pin)))
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    start = lines.index("drove / Model benchmark")
    # The alias is the name of a repository. The header names the model it selected.
    assert lines[start + 1] == "qwen"
    assert start < next(i for i, line in enumerate(lines) if line.startswith("Info: Benchmarking"))
    assert _fields(result, "drove / Model benchmark") == {
        "Architecture": "qwen3 · dense · 32 layers",
        "Model size": "8.0 GiB",
        "Target hardware": "NVIDIA RTX · 24.0 GiB VRAM · 64.0 GiB RAM",
        "Workload": "auto",
        "llama-server": str(host.server),
        "Groups": "threads",
        "Pinned (--fix)": "ctx_size=32768, flash_attn, override_tensor=blk.0=CPU,blk.1=CPU",
    }
    plan = lines.index("drove / Model tuning plan")
    assert plan > start and lines[plan + 1] == "qwen"
    # The sidecar's extra_args set the device. Nobody passed it to --fix.
    summary = _fields(result, "Empirical benchmark")
    assert summary["Pinned (--fix)"] == "ctx_size, flash_attn, override_tensor"
    assert summary["Fixed by config"] == "device"


def test_benchmark_header_lists_every_group_and_no_pins_by_default(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    result = host.tune("qwen", *_FULL)
    assert result.exit_code == 0, result.output
    header = _fields(result, "drove / Model benchmark")
    assert header["Groups"] == ", ".join(bench_mod.BENCH_GROUPS)
    assert "Pinned (--fix)" not in header
    assert "Pinned (--fix)" not in _fields(result, "Empirical benchmark")


def test_every_model_of_a_batch_benchmark_gets_its_own_header(host: Host) -> None:
    host.add_model("gemma")
    result = host.tune("--all", *_BENCH)
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    starts = [i for i, line in enumerate(lines) if line == "drove / Model benchmark"]
    plans = [i for i, line in enumerate(lines) if line == "drove / Model tuning plan"]
    assert [lines[i + 1] for i in starts] == ["gemma", "qwen"]
    assert [lines[i + 1] for i in plans] == ["gemma", "qwen"]
    assert starts[0] < plans[0] < starts[1] < plans[1]
    assert lines[starts[1] - 1] == "" and lines[starts[1] - 2] != ""

    preview = host.tune("--all").output.splitlines()
    second = [i for i, line in enumerate(preview) if line == "drove / Model tuning plan"][1]
    assert preview[0] == "drove / Model tuning plan"
    assert preview[second - 1] == "" and preview[second - 2] != ""


def test_plan_and_saved_result_name_the_model_behind_an_alias(host: Host) -> None:
    plan = host.tune("org/repo")
    assert plan.exit_code == 0, plan.output
    assert plan.output.splitlines()[:2] == ["drove / Model tuning plan", "qwen"]
    assert "Model benchmark" not in plan.output

    report = host.root / "report.json"
    assert host.tune("org/repo", *_BENCH, "--bench-output", str(report)).exit_code == 0
    assert json.loads(report.read_text())["model_name"] == "qwen"
    applied = host.tune("org/repo", "--apply-last")
    assert applied.exit_code == 0, applied.output
    assert "Model benchmark" not in applied.output
    assert "drove / Model tuning plan\nqwen\n" in applied.output


@pytest.mark.parametrize(
    "extra",
    [
        ("--bench",),
        ("--bench-output", "x.json"),
        ("--profile", "chat"),
        ("--fix", "ctx_size"),
        ("--kv-quant",),
        ("--perf-cores", "4"),
        ("--vram", "24GiB"),
        ("--platform", "linux"),
    ],
)
def test_apply_last_rejects_options_it_replays(host: Host, extra: tuple[str, ...]) -> None:
    result = host.tune("qwen", "--apply-last", *extra)
    assert result.exit_code == 1
    assert "cannot be combined with" in _text(result)
    assert extra[0].split("-output")[0] in _text(result)


def test_apply_last_needs_a_model(host: Host) -> None:
    result = host.tune("--apply-last")
    assert result.exit_code == 1
    assert "requires a MODEL or --all" in _text(result)


def test_stuck_server_ends_tune_all_and_keeps_finished_results(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drove.bench import ServerStuckError
    from drove.cli import doctor

    host.add_model("second")
    host.add_model("third")
    measure = doctor.benchmark_model_settings
    started: list[str] = []

    def benchmark(**kwargs: Any) -> BenchReport:
        started.append(kwargs["model_name"])
        if len(started) == 2:
            raise ServerStuckError(4321)
        return measure(**kwargs)

    monkeypatch.setattr(doctor, "benchmark_model_settings", benchmark)
    report = host.root / "report.json"
    before = {name: host.sidecar(name).read_bytes() for name in ("qwen", "second", "third")}
    result = host.tune("--all", *_BENCH, "--apply", "--bench-output", str(report))

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "PID 4321) did not exit after it was killed. No settings written." in _text(result)
    # A third model would compete with the stuck server for memory.
    assert len(started) == 2
    finished, _stuck = started
    for name, sidecar in before.items():
        assert host.result(name).exists() == (name == finished)
        assert (host.sidecar(name).read_bytes() != sidecar) == (name == finished)
    assert [m["model_name"] for m in json.loads(report.read_text())["models"]] == [finished]
