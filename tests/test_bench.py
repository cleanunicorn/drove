"""Tests for empirical ``llama-server`` benchmarking and ``drove tune --bench``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import drove.bench as bench_mod
from drove.bench import (
    BENCH_GROUPS,
    BenchReport,
    ServerTrialResult,
    _candidate_moe_cache_mibs,
    _default_server_runner,
    benchmark_model_settings,
    build_harness_benchmark_payload,
    build_llama_server_command,
    parse_bench_groups,
    parse_fixed_params,
    parse_server_timings,
    score_throughput,
)
from drove.cli.bench import wait_for_idle_server
from drove.cli.main import app
from drove.config import Config
from drove.gguf import GGUFModelProfile, ModelMetadata
from drove.hardware import HardwareProfile, LlamaServerCapabilities
from drove.model_config import load_model_config, save_model_config

_GIB = 1024**3
_MIB = 1024**2
_RUNNER = CliRunner()


def _linux_rtx_hw(vram_gib: float = 10.0, ram_gib: int = 64) -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=ram_gib * _GIB,
        perf_cores=12,
        eff_cores=0,
        logical_cpus=24,
        preferred_cpus=tuple(range(12)),
        gpu_backend="cuda",
        gpu_name="NVIDIA GeForce RTX 3080",
        gpu_vram_bytes=int(vram_gib * _GIB),
        gpu_count=1,
    )


def _moe_profile(*, has_ple: bool = True, mmproj_mib: int = 861) -> GGUFModelProfile:
    meta = ModelMetadata(
        architecture="qwen4exp",
        block_count=41,
        context_length=262144,
        head_count=16,
        head_count_kv=4,
        key_length=256,
        value_length=256,
        expert_count=256,
        expert_used_count=8,
        has_ple=has_ple,
    )
    expert_blocks = tuple((i, 816 * _MIB) for i in range(41))
    routed = sum(sz for _, sz in expert_blocks)
    mmproj_bytes = mmproj_mib * _MIB
    non_expert_core = 3006 * _MIB
    ple = 20 * _GIB if has_ple else 0
    active = non_expert_core + routed + mmproj_bytes
    return GGUFModelProfile(
        metadata=meta,
        total_bytes=active + ple,
        ple_bytes=ple,
        has_ple=has_ple,
        expert_bytes=routed,
        mmproj_bytes=mmproj_bytes,
        expert_block_bytes=expert_blocks,
    )


def _caps() -> LlamaServerCapabilities:
    return LlamaServerCapabilities(
        cpu_moe=True,
        n_cpu_moe=True,
        moe_cache_mib=True,
        moe_cache_cpu_share=True,
        lazy_mode=True,
        override_tensor=True,
        fit=True,
        fit_ctx=True,
        fit_target=True,
        ctx_checkpoints=True,
        draft_mtp=True,
    )


def _flag_value(cmd: list[str], flag: str) -> str | None:
    for i, tok in enumerate(cmd):
        if tok == flag and i + 1 < len(cmd):
            return cmd[i + 1]
    return None


def test_parse_fixed_params_supports_keys_values_and_commas() -> None:
    keys, vals = parse_fixed_params(
        ["ctx_size,flash_attn", "tensor_split=3,1", "moe-cache-mib=3584"]
    )
    assert keys == {"ctx_size", "flash_attn", "tensor_split", "moe_cache_mib"}
    assert vals == {"tensor_split": "3,1", "moe_cache_mib": 3584}

    with pytest.raises(ValueError, match="Unknown or non-tunable"):
        parse_fixed_params(["not_a_real_key=1"])
    with pytest.raises(ValueError, match="Missing value"):
        parse_fixed_params(["ctx_size="])


def test_parse_bench_groups_aliases_and_order() -> None:
    assert parse_bench_groups(None) == BENCH_GROUPS
    assert parse_bench_groups("all") == BENCH_GROUPS
    assert parse_bench_groups("cache,threads,load_mode") == ("load", "threads", "moe_cache")
    with pytest.raises(ValueError, match="Unknown benchmark variable group"):
        parse_bench_groups("bogus")


def test_score_throughput_uses_workload_turn_weights() -> None:
    assert score_throughput(0.0, 0.0, "coding") == 0.0
    coding = score_throughput(400.0, 50.0, "coding")
    chat = score_throughput(400.0, 50.0, "chat")
    # Coding weights prefill more heavily than chat.
    assert coding > chat > 50.0


def test_build_llama_server_command_matches_server_manager_flags(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    model_dir = models_dir / "qwen4"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "model.gguf"
    mmproj_path = model_dir / "mmproj-bf16.gguf"
    ple_path = model_dir / "ple.gguf"
    draft_path = model_dir / "draft.gguf"
    for p in (model_path, mmproj_path, ple_path, draft_path):
        p.write_bytes(b"GGUF")

    hw = _linux_rtx_hw()
    cmd = build_llama_server_command(
        "/usr/local/bin/llama-server",
        model_path,
        hw,
        {
            "ctx_size": 98000,
            "n_gpu_layers": -1,
            "threads": 12,
            "threads_batch": 12,
            "cpu_moe": True,
            "moe_cache_mib": 3584,
            "moe_cache_cpu_share": 0.5,
            "load_mode": "dio",
            "lazy_mode": "on",
            "override_tensor": ["per_layer_token_embd=CPU"],
            "mmproj": "mmproj-bf16.gguf",
            "ple": ["ple.gguf"],
            "model_draft": "draft.gguf",
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
        },
        port=12345,
        models_dir=models_dir,
        auto_tune=True,
        prompt_cache=True,
        uses_swa=True,
    )

    assert cmd[0] == "/usr/local/bin/llama-server"
    assert _flag_value(cmd, "--model") == str(model_path)
    assert _flag_value(cmd, "--host") == "127.0.0.1"
    assert _flag_value(cmd, "--port") == "12345"
    assert _flag_value(cmd, "--mmproj") == str(mmproj_path)
    assert _flag_value(cmd, "--ple") == str(ple_path)
    assert _flag_value(cmd, "--model-draft") == str(draft_path)
    assert _flag_value(cmd, "--gpu-layers-draft") == "-1"
    assert "--swa-full" in cmd
    assert _flag_value(cmd, "--cpu-mask") == "0xfff"
    assert _flag_value(cmd, "--cpu-strict") == "1"
    assert _flag_value(cmd, "--moe-cache-mib") == "3584"
    assert _flag_value(cmd, "--ctx-size") == "98000"


def test_build_harness_benchmark_payload_includes_tools_and_deterministic_flags() -> None:
    payload = build_harness_benchmark_payload(n_prompt=512, n_gen=64, ctx_size=8192)
    assert payload["temperature"] == 0.0
    assert payload["stream"] is False
    assert payload["cache_prompt"] is False
    assert payload["ignore_eos"] is True
    assert payload["max_tokens"] == 64
    assert "tools" in payload and len(payload["tools"]) > 0
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"

    small = build_harness_benchmark_payload(n_prompt=256, n_gen=64, ctx_size=2048)
    assert "tools" not in small
    tiny = build_harness_benchmark_payload(n_prompt=256, n_gen=64, ctx_size=1024)
    assert tiny["messages"][0]["content"] == "You are a helpful coding assistant."


def test_parse_server_timings_direct_and_fallback() -> None:
    assert parse_server_timings(
        {"timings": {"prompt_per_second": 210.5, "predicted_per_second": 48.2}}
    ) == (210.5, 48.2)
    assert parse_server_timings(
        {
            "timings": {
                "prompt_n": 500,
                "prompt_ms": 2000.0,
                "predicted_n": 64,
                "predicted_ms": 1000.0,
            }
        }
    ) == (250.0, 64.0)
    assert parse_server_timings({}) is None
    assert (
        parse_server_timings({"timings": {"prompt_per_second": 0.0, "predicted_per_second": 50.0}})
        is None
    )


def test_candidate_moe_cache_mibs_reserves_mmproj_compute_headroom() -> None:
    hw = _linux_rtx_hw(vram_gib=9.6)
    with_mmproj = _moe_profile(mmproj_mib=861)
    without_mmproj = _moe_profile(mmproj_mib=0)
    settings = {
        "ctx_size": 98000,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "lazy_mode": "on",
        "override_tensor": ["per_layer_token_embd=CPU"],
        "cpu_moe": True,
        "moe_cache_mib": 3584,
    }
    cands_with = _candidate_moe_cache_mibs(hw, with_mmproj, settings, 98000)
    cands_without = _candidate_moe_cache_mibs(hw, without_mmproj, settings, 98000)
    assert max(cands_with) < max(cands_without)


def test_default_server_runner_measures_real_http_server_and_diagnoses_oom(tmp_path: Path) -> None:
    fake_server = tmp_path / "fake_server.py"
    fake_server.write_text(
        """
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

if "--oom" in sys.argv:
    sys.stderr.write(
        "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4864.00 MiB "
        "on device 0: cudaMalloc failed: out of memory\\n"
    )
    sys.exit(1)

port = int(sys.argv[sys.argv.index("--port") + 1])

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        body = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "timings": {"prompt_per_second": 320.0, "predicted_per_second": 51.5},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

HTTPServer(("127.0.0.1", port), Handler).serve_forever()
""".strip()
        + "\n",
        encoding="utf-8",
    )

    payload = build_harness_benchmark_payload(n_prompt=256, n_gen=32, ctx_size=8192)
    ok = _default_server_runner([sys.executable, str(fake_server), "--port", "0"], payload, 2, 15.0)
    assert ok.error is None
    assert ok.pp_tps == pytest.approx(320.0)
    assert ok.tg_tps == pytest.approx(51.5)

    oom = _default_server_runner(
        [sys.executable, str(fake_server), "--port", "0", "--oom"], payload, 1, 15.0
    )
    assert oom.error is not None
    assert "out of memory" in oom.error.lower()


def test_benchmark_model_settings_rejects_oom_with_mmproj_and_caches_trials(tmp_path: Path) -> None:
    model_path = tmp_path / "qwen4.gguf"
    mmproj_path = tmp_path / "mmproj.gguf"
    model_path.write_bytes(b"GGUF")
    mmproj_path.write_bytes(b"GGUF")

    calls: list[list[str]] = []

    def fake_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        calls.append(cmd)
        assert _flag_value(cmd, "--mmproj") == str(mmproj_path)
        assert payload["cache_prompt"] is False

        cache_mib = int(_flag_value(cmd, "--moe-cache-mib") or "0")
        # Simulate RTX 3080 with mmproj loaded: >4096 MiB OOMs!
        if cache_mib > 4096:
            return ServerTrialResult(0.0, 0.0, "it ran out of memory while loading")

        lm = _flag_value(cmd, "--load-mode") or "mmap"
        poll = int(_flag_value(cmd, "--poll") or "50")
        share = float(_flag_value(cmd, "--moe-cache-cpu-share") or "0.5")

        pp = 150.0 + (40.0 if lm == "dio" else 0.0) + (15.0 if poll == 0 else 0.0)
        tg = 32.0 + (6.0 if lm == "dio" else 0.0) + (5.0 if cache_mib == 4096 else 0.0)
        if abs(share - 0.25) < 1e-3:
            tg += 3.0
        return ServerTrialResult(pp, tg, None)

    report = benchmark_model_settings(
        model_name="qwen4",
        model_path=model_path,
        profile=_moe_profile(mmproj_mib=861),
        hw=_linux_rtx_hw(vram_gib=9.6),
        caps=_caps(),
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 98000,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": "on",
            "batch_size": 2048,
            "ubatch_size": 512,
            "threads": 12,
            "threads_batch": 12,
            "load_mode": "mmap",
            "lazy_mode": "on",
            "cpu_moe": True,
            "moe_cache_mib": 3584,
            "moe_cache_cpu_share": 0.5,
            "override_tensor": ["per_layer_token_embd=CPU"],
            "mmproj": "mmproj.gguf",
        },
        llama_server_bin="/fake/llama-server",
        models_dir=tmp_path,
        fixed_keys={"ctx_size", "batch_size", "ubatch_size", "flash_attn", "threads"},
        groups=("load", "threads", "moe_cache"),
        available_ram_bytes=48 * _GIB,
        runner=fake_runner,
    )

    assert report.verified is True
    assert report.llama_server_bin == "/fake/llama-server"
    assert all(stage.runner == "llama-server" for stage in report.stages)
    assert report.recommended_settings["load_mode"] == "dio"
    assert report.recommended_settings["poll"] == 0
    assert report.recommended_settings["moe_cache_mib"] == 4096
    assert report.recommended_settings["moe_cache_cpu_share"] == 0.25
    assert report.recommended_settings["ctx_size"] == 98000
    assert report.final_score > report.baseline_score
    # Cache prevents duplicate server launches for identical configs.
    assert len({tuple(c) for c in calls}) == len(calls)


def test_benchmark_model_settings_reverts_on_end_to_end_regression(tmp_path: Path) -> None:
    model_path = tmp_path / "dense.gguf"
    model_path.write_bytes(b"GGUF")

    # Simulate a config that looks good in load sweep, then regresses when combined in threads.
    def fake_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        poll = int(_flag_value(cmd, "--poll") or "50")
        t = int(_flag_value(cmd, "--threads") or "12")
        if t == 12 and poll == 50:
            return ServerTrialResult(200.0, 40.0, None)
        if t == 6:
            return ServerTrialResult(180.0, 50.0, None)
        # Combined split (threads=6, threads_batch=12) regresses badly.
        if t == 6 and _flag_value(cmd, "--threads-batch") == "12":
            return ServerTrialResult(100.0, 20.0, None)
        return ServerTrialResult(150.0, 30.0, None)

    report = benchmark_model_settings(
        model_name="dense",
        model_path=model_path,
        profile=_moe_profile(has_ple=False, mmproj_mib=0),
        hw=_linux_rtx_hw(),
        caps=_caps(),
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 8192,
            "threads": 12,
            "threads_batch": 12,
            "poll": 50,
            "cpu_strict": 0,
        },
        llama_server_bin="/fake/llama-server",
        groups=("threads",),
        runner=fake_runner,
    )

    assert report.recommended_settings["threads"] == 12
    assert report.changed_settings == {}
    assert any("failed to match baseline" in n for n in report.notes)


def test_benchmark_model_settings_kv_and_batch_sweeps(tmp_path: Path) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"GGUF")

    def fake_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        ctk = _flag_value(cmd, "--cache-type-k") or "f16"
        ub = int(_flag_value(cmd, "--ubatch-size") or "512")
        pp = 200.0 + (40.0 if ctk == "q8_0" else 0.0) + (50.0 if ub == 1024 else 0.0)
        tg = 40.0 + (5.0 if ctk == "q8_0" else 0.0)
        return ServerTrialResult(pp, tg, None)

    report = benchmark_model_settings(
        model_name="model",
        model_path=model_path,
        profile=_moe_profile(has_ple=False, mmproj_mib=0),
        hw=_linux_rtx_hw(vram_gib=24.0),
        caps=_caps(),
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 8192,
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "flash_attn": "on",
            "batch_size": 2048,
            "ubatch_size": 512,
        },
        llama_server_bin="/fake/llama-server",
        groups=("kv", "batch"),
        runner=fake_runner,
    )

    assert report.verified is True
    assert report.recommended_settings["cache_type_k"] == "q8_0"
    assert report.recommended_settings["cache_type_v"] == "q8_0"
    assert report.recommended_settings["ubatch_size"] == 1024


def test_cli_tune_bench_writes_json_and_applies_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    model_dir = models_dir / "qwen4"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "qwen4.gguf"
    model_path.write_bytes(b"GGUF")

    fake_server = tmp_path / "llama-server"
    fake_server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_server.chmod(0o755)

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'models_dir = "{models_dir}"\nllama_server_bin = "{fake_server}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda *_a, **_kw: _linux_rtx_hw())
    monkeypatch.setattr("drove.cli.doctor.detect_llama_capabilities", lambda *_a, **_kw: _caps())
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: _moe_profile())
    monkeypatch.setattr("drove.cli.doctor.uses_sliding_window_attention", lambda *_a, **_kw: False)

    orig_bench = bench_mod.benchmark_model_settings

    def fake_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        poll = int(_flag_value(cmd, "--poll") or "50")
        return ServerTrialResult(220.0 if poll == 0 else 180.0, 48.0 if poll == 0 else 40.0, None)

    def patched_bench(**kwargs: Any) -> BenchReport:
        kwargs["runner"] = fake_runner
        return orig_bench(**kwargs)

    monkeypatch.setattr("drove.cli.doctor.benchmark_model_settings", patched_bench)

    out_json = tmp_path / "bench.json"
    result = _RUNNER.invoke(
        app,
        [
            "--config",
            str(cfg_file),
            "tune",
            "qwen4",
            "--bench",
            "--bench-vars",
            "threads",
            "--fix",
            "ctx_size=65536",
            "--bench-output",
            str(out_json),
            "--apply",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "llama-server" in result.output
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["verified"] is True
    assert data["llama_server_bin"] == str(fake_server)

    saved = load_model_config(model_path)
    assert saved.ctx_size == 65536
    assert saved.poll == 0


def test_cli_tune_bench_aborts_without_writing_when_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    model_dir = models_dir / "qwen4"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "qwen4.gguf"
    model_path.write_bytes(b"GGUF")
    save_model_config(
        model_path, load_model_config(model_path).model_copy(update={"ctx_size": 32768})
    )

    fake_server = tmp_path / "llama-server"
    fake_server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_server.chmod(0o755)

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'models_dir = "{models_dir}"\nllama_server_bin = "{fake_server}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda *_a, **_kw: _linux_rtx_hw())
    monkeypatch.setattr("drove.cli.doctor.detect_llama_capabilities", lambda *_a, **_kw: _caps())
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: _moe_profile())
    monkeypatch.setattr("drove.cli.doctor.uses_sliding_window_attention", lambda *_a, **_kw: False)

    def failed_bench(**kwargs: Any) -> BenchReport:
        return BenchReport(
            model_name="qwen4",
            workload="auto",
            llama_server_bin=str(fake_server),
            fixed_keys=(),
            fixed_values={},
            baseline_settings={},
            recommended_settings={},
            changed_settings={},
            cleared_keys=(),
            reasons={},
            baseline_pp_tps=0.0,
            baseline_tg_tps=0.0,
            baseline_score=0.0,
            final_pp_tps=0.0,
            final_tg_tps=0.0,
            final_score=0.0,
            notes=("baseline OOM",),
        )

    monkeypatch.setattr("drove.cli.doctor.benchmark_model_settings", failed_bench)
    result = _RUNNER.invoke(app, ["--config", str(cfg_file), "tune", "qwen4", "--bench", "--apply"])
    assert result.exit_code == 1
    assert load_model_config(model_path).ctx_size == 32768


def test_wait_for_idle_server_returns_immediately_when_not_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    def raise_connect(*_a: Any, **_kw: Any) -> Any:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("drove.cli.bench.httpx.get", raise_connect)
    wait_for_idle_server(Config(), 5)


def test_sweep_threads_skips_poll_trials_when_poll_locked(tmp_path: Path) -> None:
    model_path = tmp_path / "dense.gguf"
    model_path.write_bytes(b"GGUF")

    calls: list[list[str]] = []

    def fake_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        calls.append(cmd)
        return ServerTrialResult(200.0, 40.0, None)

    report = benchmark_model_settings(
        model_name="dense",
        model_path=model_path,
        profile=_moe_profile(has_ple=False, mmproj_mib=0),
        hw=_linux_rtx_hw(),
        caps=_caps(),
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 8192,
            "threads": 12,
            "threads_batch": 12,
            "poll": 0,
            "cpu_strict": 0,
        },
        llama_server_bin="/fake/llama-server",
        fixed_keys={"threads", "threads_batch", "poll", "cpu_strict", "cpu_mask"},
        groups=("threads",),
        runner=fake_runner,
    )
    assert report.stages == ()
    assert len(calls) == 1  # Only baseline verification, no bogus poll trial.
