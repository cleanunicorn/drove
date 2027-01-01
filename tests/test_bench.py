"""Tests for empirical ``llama-server`` benchmarking and ``drove tune --bench``."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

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
from drove.model_config import load_model_config, raw_llama_tuning_overrides, save_model_config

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
    assert parse_bench_groups("draft,cache,threads,load_mode") == (
        "load",
        "threads",
        "moe_cache",
        "spec",
    )
    assert parse_bench_groups("speculative") == ("spec",)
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
    payload = build_harness_benchmark_payload(n_prompt=3072, n_gen=64, ctx_size=8192)
    assert payload["temperature"] == 0.0
    assert payload["stream"] is False
    assert payload["cache_prompt"] is False
    assert "ignore_eos" not in payload
    assert payload["max_tokens"] == 64
    assert "tools" in payload and len(payload["tools"]) > 0
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"

    small = build_harness_benchmark_payload(n_prompt=256, n_gen=64, ctx_size=2048)
    assert "tools" not in small
    assert small["ignore_eos"] is True
    tiny = build_harness_benchmark_payload(n_prompt=256, n_gen=64, ctx_size=1024)
    assert tiny["messages"][0]["content"] == "You are a helpful coding assistant."


def test_build_harness_benchmark_payload_varies_prompt_and_padding_per_sample() -> None:
    # Distinct prompts both across the base prompt pool and beyond it (--bench-reps > 6).
    prompts = [
        build_harness_benchmark_payload(n_prompt=512, n_gen=64, ctx_size=8192, sample_index=i)[
            "messages"
        ][1]["content"]
        for i in range(10)
    ]
    assert len(set(prompts)) == 10
    # Even tiny prompts that truncate to ~80 chars stay distinct from character 0.
    short_prompts = [
        build_harness_benchmark_payload(n_prompt=32, n_gen=16, ctx_size=1024, sample_index=i)[
            "messages"
        ][1]["content"]
        for i in range(10)
    ]
    assert len(set(short_prompts)) == 10
    # Padding lines inside a long prompt do not repeat verbatim blocks.
    long_user = build_harness_benchmark_payload(
        n_prompt=3072, n_gen=64, ctx_size=8192, sample_index=0
    )["messages"][1]["content"]
    trace_lines = [line for line in long_user.splitlines() if line.startswith("Lease trace #")]
    assert len(trace_lines) >= 5
    assert len(set(trace_lines)) == len(trace_lines)
    # Every repetition in a trial keeps the same tools/system mode even at boundary sizes.
    for n_prompt in (512, 2200, 3072):
        modes = {
            ("tools" in p, "ignore_eos" in p, p["messages"][0]["content"])
            for p in (
                build_harness_benchmark_payload(
                    n_prompt=n_prompt, n_gen=64, ctx_size=8192, sample_index=i
                )
                for i in range(6)
            )
        }
        assert len(modes) == 1


def test_default_server_runner_sends_distinct_prompts_per_repetition(tmp_path: Path) -> None:
    """A stateful n-gram server that accelerates repeated prompts must never see a repeat."""
    seen_file = tmp_path / "seen_prompts.json"
    server = tmp_path / "stateful_ngram_server.py"
    server.write_text(
        f"""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

seen = []

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def reply(self, result):
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health":
            self.reply({{"status": "ok"}})
        else:
            self.reply({{"default_generation_settings": {{"n_ctx": 2048}}}})
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            self.reply({{"prompt": data["messages"][1]["content"]}})
        elif self.path == "/tokenize":
            self.reply({{"tokens": [0] * len(data["content"])}})
        else:
            user = data["messages"][1]["content"]
            repeated = user in seen
            seen.append(user)
            with open({str(seen_file)!r}, "w", encoding="utf-8") as fh:
                json.dump(seen, fh)
            # Simulate ngram-mod inflating decode speed when a prompt repeats.
            tg = 450.0 if repeated else 110.0
            self.reply({{
                "choices": [{{"message": {{"role": "assistant", "content": "ok"}}}}],
                "timings": {{
                    "prompt_per_second": 2400.0,
                    "predicted_per_second": tg,
                    "prompt_n": len(user),
                    "predicted_n": 64,
                }},
            }})

HTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
""".strip()
        + "\n",
        encoding="utf-8",
    )

    result = _default_server_runner([sys.executable, str(server), "--port", "0"], 512, 64, 3, 15.0)
    assert result.error is None
    assert len(result.samples) == 3
    assert result.tg_tps == pytest.approx(110.0)
    recorded = json.loads(seen_file.read_text(encoding="utf-8"))
    assert len(recorded) == 3
    assert len(set(recorded)) == 3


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


@pytest.mark.parametrize(
    ("returncode", "reason", "hint"),
    [(7, "code 7", "doctor"), (-11, "signal 11", "doctor"), (None, "timed out", "--bench-timeout")],
)
def test_unknown_startup_failure_uses_status_without_log_output(
    returncode: int | None, reason: str, hint: str
) -> None:
    result = bench_mod._server_startup_failure("unknown error: private text", returncode)
    assert result.error and reason in result.error
    assert result.startup_failure and hint in result.startup_failure.hint
    assert "private" not in repr(result)


def test_stalled_server_reports_logged_cause_without_moving_log_offset(tmp_path: Path) -> None:
    with (tmp_path / "log").open("w+b") as log:
        log.write(b"\xff" * (300 * 1024) + b"\nunknown projector type: muse-glimmer-1.5\n")
        log.seek(7)
        tail = bench_mod._read_log_tail(log.fileno())
        assert log.tell() == 7
    result = bench_mod._server_startup_failure(tail, None)
    assert result.error and "projector type 'muse-glimmer-1.5'" in result.error
    assert result.startup_failure and "Update llama.cpp" in result.startup_failure.hint


def test_non_executable_server_has_a_startup_diagnosis(tmp_path: Path) -> None:
    server = tmp_path / "llama-server"
    server.touch(mode=0o600)
    result = _default_server_runner([str(server)], 512, 64, 1, 30)
    assert result.startup_failure is not None
    assert result.error == result.startup_failure.reason
    assert "could not launch llama-server" in result.error
    assert "drove runtime doctor" in result.startup_failure.hint
    assert "llama_server_bin" in result.startup_failure.hint
    assert str(server) not in result.error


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
        self.send_response(200)
        self.end_headers()
        if self.path == "/health":
            self.wfile.write(b'{"status":"ok"}')
        else:
            assert self.path == "/props"
            self.wfile.write(b'{"default_generation_settings": {"n_ctx": 1024}}')
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        data = json.loads(self.rfile.read(length))
        if self.path == "/apply-template":
            result = {"prompt": "template" + data["messages"][1]["content"]}
        elif self.path == "/tokenize":
            result = {"tokens": [0] * len(data["content"])}
        else:
            assert self.path == "/v1/chat/completions"
            assert "tools" not in data
            assert len("template" + data["messages"][1]["content"]) == 991
            result = {
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "timings": {"prompt_per_second": 320.0, "predicted_per_second": 51.5,
                            "prompt_n": 991, "predicted_n": 32},
            }
        body = json.dumps(result).encode()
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

    ok = _default_server_runner(
        [sys.executable, str(fake_server), "--port", "0"], 4096, 32, 2, 15.0
    )
    assert ok.error is None
    assert (ok.prompt_n, ok.predicted_n) == (991, 32)
    assert ok.pp_tps == pytest.approx(320.0)
    assert ok.tg_tps == pytest.approx(51.5)

    oom = _default_server_runner(
        [sys.executable, str(fake_server), "--port", "0", "--oom"], 4096, 32, 1, 15.0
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
    # Only the fresh baseline and winner may repeat earlier commands.
    assert len({tuple(c) for c in calls[:-2]}) == len(calls) - 2
    assert calls[-2] == calls[0]
    assert calls[-1] in calls[:-2]


@pytest.mark.parametrize("fresh_pp", [180.0, 202.0])
def test_benchmark_model_settings_rejects_unconfirmed_gain(tmp_path: Path, fresh_pp: float) -> None:
    model_path = tmp_path / "dense.gguf"
    model_path.write_bytes(b"GGUF")

    samples: list[tuple[int, int]] = []

    def fake_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        poll = int(_flag_value(cmd, "--poll") or "50")
        samples.append((poll, repetitions))
        if poll == 0:
            return ServerTrialResult(300.0 if repetitions == 1 else fresh_pp, 40.0)
        return ServerTrialResult(200.0, 40.0)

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
        fixed_keys={"threads", "threads_batch", "cpu_mask", "cpu_strict"},
        runner=fake_runner,
    )

    assert report.recommended_settings["threads"] == 12
    assert report.changed_settings == {}
    assert samples[-2:] == [(50, 3), (0, 3)]
    assert samples.count((0, 1)) == 1
    assert any("failed to beat baseline" in n for n in report.notes)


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


@pytest.mark.parametrize(
    ("placement", "tuned_fails"),
    [([], False), (["--fit", "on", "--n-gpu-layers", "7"], False), ([], True)],
)
def test_cli_tune_bench_writes_json_and_applies_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placement: list[str], tuned_fails: bool
) -> None:
    models_dir = tmp_path / "models"
    model_dir = models_dir / "qwen4"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "qwen4.gguf"
    model_path.write_bytes(b"GGUF")

    save_model_config(
        model_path,
        load_model_config(model_path).model_copy(
            update={
                "extra_args": [
                    "--device",
                    "CUDA1",
                    "--split-mode=none",
                    "--api-key",
                    "private",
                    *placement,
                ]
            }
        ),
    )
    monkeypatch.setattr("drove.cli.doctor.runtime_device_sizes", lambda _: {"CUDA1": 10240})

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
        assert _flag_value(cmd, "--device") == "CUDA1"
        assert _flag_value(cmd, "--split-mode") == "none"
        if placement:
            assert _flag_value(cmd, "--n-gpu-layers") == "7"
        assert "private" not in cmd
        poll = int(_flag_value(cmd, "--poll") or "50")
        if tuned_fails and repetitions >= 3 and poll == 0:
            return bench_mod._server_startup_failure("", 1)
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
    if tuned_fails:
        assert result.exit_code == 1, result.output
        assert "baseline passed, but the tuned settings failed" in " ".join(result.output.split())
        assert load_model_config(model_path).poll is None
        return
    assert result.exit_code == 0, result.output
    assert "llama-server" in result.output
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "private" not in out_json.read_text(encoding="utf-8")
    assert data["verified"] is True
    assert data["llama_server_bin"] == str(fake_server)

    saved = load_model_config(model_path)
    assert saved.ctx_size == 65536
    assert saved.poll == 0


@pytest.mark.parametrize(
    ("config_source", "silent_retry"),
    [("flag", False), ("env", False), ("models_dir", False), ("flag", True)],
)
def test_cli_tune_bench_aborts_without_writing_when_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_source: str, silent_retry: bool
) -> None:
    models_dir = tmp_path / "other models"
    model_dir = models_dir / "qwen4"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "qwen4.gguf"
    model_path.write_bytes(b"GGUF")
    (model_dir / "mmproj.gguf").write_bytes(b"GGUF")
    save_model_config(
        model_path,
        load_model_config(model_path).model_copy(
            update={"ctx_size": 32768, "mmproj": "mmproj.gguf"}
        ),
    )
    sidecar = model_path.with_suffix(".toml")
    before = sidecar.read_bytes()

    fake_server = tmp_path / "llama-server"
    retry = 'if [ -f "$0.started" ]; then exit 1; fi\ntouch "$0.started"\n' if silent_retry else ""
    fake_server.write_text(
        f"#!/bin/sh\n{retry}"
        "echo 'mtmd_init_from_file: error: load_hparams: "
        "unknown projector type: muse-glimmer-1.5' >&2\n"
        "echo 'failed to load multimodal model, /private/mmproj.gguf' >&2\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_server.chmod(0o755)

    cfg_file = tmp_path / "other config.toml"
    monkeypatch.chdir(tmp_path)
    config_args = ["--config", cfg_file.name] if config_source == "flag" else []
    if not config_args:
        monkeypatch.setenv("DROVE_CONFIG", cfg_file.name)
    configured_dir = models_dir
    if config_source == "models_dir":
        configured_dir = tmp_path / "default"
        monkeypatch.setenv("DROVE_MODELS_DIR", models_dir.name)
    cfg_file.write_text(
        f'models_dir = "{configured_dir}"\nllama_server_bin = "{fake_server}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda *_a, **_kw: _linux_rtx_hw())
    monkeypatch.setattr("drove.cli.doctor.detect_llama_capabilities", lambda *_a, **_kw: _caps())
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: _moe_profile())
    monkeypatch.setattr("drove.cli.doctor.uses_sliding_window_attention", lambda *_a, **_kw: False)

    monkeypatch.delenv("DROVE_BENCHMARKS_DIR")  # nothing verified, so nothing is saved
    monkeypatch.setenv("COLUMNS", "80")
    report = tmp_path / "report.json"
    result = _RUNNER.invoke(
        app,
        [
            *config_args,
            "tune",
            "qwen4",
            "--bench",
            "--apply",
            "--bench-output",
            str(report),
        ],
    )
    assert result.exit_code == 1
    assert sidecar.read_bytes() == before
    output = " ".join(result.output.split())
    assert output.count("projector type 'muse-glimmer-1.5'") == 1
    assert "Check free memory" not in output
    raw = report.read_text()
    assert "/private/mmproj.gguf" not in raw + output
    data = json.loads(raw)
    assert not data["verified"]
    assert data["baseline_settings"]["mmproj"] == str(model_dir / "mmproj.gguf")
    assert "muse-glimmer-1.5" in data["sweep_failures"]["threads"]
    failure = data["verification_failure"]
    if silent_retry:
        assert "code 1" in failure["reason"]
        assert "code 1" in output
    else:
        assert "Next: Update llama.cpp" in output
        assert "muse-glimmer-1.5" in failure["reason"]
        command = f"drove --config '{cfg_file}' models config qwen4"
        if config_source == "models_dir":
            command = f"DROVE_MODELS_DIR='{models_dir}' {command}"
        for action in ("runtime managed", "--unset mmproj"):
            assert f"{command} {action}" in failure["hint"]
            assert f"  {command} {action}" in result.output.splitlines()
    assert any("verification failed" in note for note in data["notes"])


def test_shared_sweep_failure_reported_once_when_fresh_verification_succeeds(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"GGUF")

    def runner(
        cmd: list[str], payload: dict[str, Any], reps: int, timeout: float
    ) -> ServerTrialResult:
        if reps == 1:
            return bench_mod._server_startup_failure("cudaMalloc failed: out of memory", 1)
        return ServerTrialResult(400, 60)

    groups = ("batch", "threads", "moe_cache")
    report = benchmark_model_settings(
        model_name="model",
        model_path=model_path,
        profile=_moe_profile(),
        hw=_linux_rtx_hw(),
        caps=_caps(),
        workload="auto",
        baseline_settings={"cpu_moe": True, "ctx_size": 4096},
        llama_server_bin="fake",
        groups=groups,
        runner=runner,
    )
    assert report.baseline_score > 0 and not report.verified
    assert report.verification_failure is None
    assert set(report.to_json_dict()["sweep_failures"]) == set(groups)
    assert sum("out of memory" in note for note in report.notes) == 1
    assert any("No requested sweep" in note for note in report.notes)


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


def test_preserve_safe_runtime_overrides_only(tmp_path: Path) -> None:
    raw = [
        "--device",
        "CUDA1",
        "--split-mode=none",
        "--kv-unified-per-slot",
        "1024",
        "--kv-unified",
        "--device-draft",
        "CUDA0",
        "--cache-ram",
        "512",
        "--swa-full",
        "--api-key",
        "private",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]
    settings = {**raw_llama_tuning_overrides(raw), "extra_args": raw}
    cmd = build_llama_server_command("server", tmp_path / "Qwen4.gguf", _linux_rtx_hw(), settings)
    assert _flag_value(cmd, "--host") == "127.0.0.1"
    assert cmd.count("--host") == cmd.count("--port") == 1
    assert "private" not in cmd and "--api-key" not in cmd
    assert _flag_value(cmd, "--device") == "CUDA1"
    assert _flag_value(cmd, "--split-mode") == "none"
    assert _flag_value(cmd, "--device-draft") == "CUDA0"
    assert _flag_value(cmd, "--kv-unified-per-slot") == "1024"
    assert _flag_value(cmd, "--cache-ram") == "512"
    assert "--kv-unified" in cmd and "--swa-full" in cmd
    assert "--jinja" in cmd and _flag_value(cmd, "--reasoning-format") == "deepseek"


def test_rendered_prompt_fits_target_and_slot() -> None:
    def count_tokens(payload: dict[str, Any]) -> int:
        return (
            12
            + sum(len(m["content"]) // 3 for m in payload["messages"])
            + (1500 if "tools" in payload else 0)
        )

    for target, slot in [(32, 1024), (512, 8192), (2048, 8192), (3072, 8192), (4096, 1024)]:
        payload = build_harness_benchmark_payload(
            n_prompt=target, n_gen=64, ctx_size=slot, count_tokens=count_tokens
        )
        assert count_tokens(payload) == min(target, slot - 65)
        assert ("tools" in payload) == (target == 3072)
        assert ("ignore_eos" in payload) == ("tools" not in payload)
    with pytest.raises(ValueError, match="No room"):
        build_harness_benchmark_payload(n_gen=512, ctx_size=512)


def test_batch_uses_workload_score_and_threshold_against_baseline(tmp_path: Path) -> None:
    def runner(cmd: list[str], *_: Any) -> ServerTrialResult:
        ub = int(_flag_value(cmd, "--ubatch-size") or "512")
        batch = int(_flag_value(cmd, "--batch-size") or "2048")
        if ub == 256:
            return ServerTrialResult(1300, 20)  # Highest prefill but poor overall.
        if ub == 1024:
            return ServerTrialResult(1200, 55)
        if batch == 4096:
            return ServerTrialResult(1201, 55)  # Beats runner-up by less than 1.5%.
        return ServerTrialResult(1000, 50)

    report = benchmark_model_settings(
        model_name="test",
        model_path=tmp_path / "model.gguf",
        profile=_moe_profile(),
        hw=_linux_rtx_hw(),
        caps=_caps(),
        workload="coding",
        baseline_settings={"batch_size": 2048, "ubatch_size": 512},
        llama_server_bin="server",
        groups=("batch",),
        runner=runner,
    )
    assert report.changed_settings == {"batch_size": 4096}
    assert report.final_score == max(t.score for t in report.stages[0].trials)


@pytest.mark.parametrize("fixed", ["threads", "threads_batch"])
def test_thread_probes_keep_fixed_count(tmp_path: Path, fixed: str) -> None:
    other = "threads_batch" if fixed == "threads" else "threads"

    def runner(cmd: list[str], *_: Any) -> ServerTrialResult:
        assert _flag_value(cmd, "--" + fixed.replace("_", "-")) == "12"
        n = _flag_value(cmd, "--" + other.replace("_", "-"))
        return ServerTrialResult(200, 55 if n == "6" else 40)

    report = benchmark_model_settings(
        model_name="test",
        model_path=tmp_path / "model.gguf",
        profile=_moe_profile(),
        hw=_linux_rtx_hw(),
        caps=_caps(),
        workload="coding",
        baseline_settings={"threads": 12, "threads_batch": 12},
        llama_server_bin="server",
        groups=("threads",),
        fixed_keys={fixed},
        runner=runner,
    )
    assert report.changed_settings == {other: 6}
    assert all(t.params[fixed] == 12 for t in report.stages[0].trials)
    assert [t.params[other] for t in report.stages[0].trials if t.is_winner] == [6]


def test_thread_split_must_beat_best_measured_pair(tmp_path: Path) -> None:
    def runner(cmd: list[str], *_: Any) -> ServerTrialResult:
        pair = (_flag_value(cmd, "--threads"), _flag_value(cmd, "--threads-batch"))
        if pair == ("6", "6"):
            return ServerTrialResult(200, 60)
        if pair == ("18", "18"):
            return ServerTrialResult(220, 25)
        if pair == ("6", "18"):
            return ServerTrialResult(100, 20)
        return ServerTrialResult(200, 40)

    report = benchmark_model_settings(
        model_name="test",
        model_path=tmp_path / "model.gguf",
        profile=_moe_profile(),
        hw=_linux_rtx_hw(),
        caps=_caps(),
        workload="coding",
        baseline_settings={"threads": 12, "threads_batch": 12},
        llama_server_bin="server",
        groups=("threads",),
        runner=runner,
    )
    assert report.changed_settings == {"threads": 6, "threads_batch": 6}
    assert any(t.params == {"threads": 6, "threads_batch": 18} for t in report.stages[0].trials)


def test_live_server_tool_grammar_and_parallel_slots() -> None:
    model = os.environ.get("DROVE_BENCH_TEST_MODEL")
    server = shutil.which("llama-server")
    if not model or not server:
        pytest.skip("Set DROVE_BENCH_TEST_MODEL to a tool-capable GGUF and install llama-server")
    for slots, target in [(1, 3072), (4, 512)]:
        cmd = build_llama_server_command(
            server,
            Path(model),
            _linux_rtx_hw(),
            {"device": "none", "threads": 2, "ctx_size": 4096, "n_parallel": slots},
            auto_tune=False,
        )
        result = _default_server_runner(cmd, target, 64, 1, 120)
        assert not result.error, result.error
        assert result.prompt_n == pytest.approx(target, abs=4)
        assert result.predicted_n and result.predicted_n >= 16


def test_losing_request_budget_never_cuts_a_winning_trial() -> None:
    for workload in ("auto", "chat", "coding", "throughput"):
        for n_prompt, n_gen in ((512, 64), (4096, 16), (32, 512)):
            for best_pp, best_tg in ((100.0, 50.0), (5000.0, 10.0), (50.0, 200.0)):
                best = score_throughput(best_pp, best_tg, workload)
                budget = bench_mod.losing_request_seconds(best, workload, n_prompt, n_gen)
                assert budget is not None
                for pp, tg in ((20.0, 400.0), (9000.0, 5.0), (120.0, 60.0), (100.0, 49.0)):
                    # Tool grammars can end generation before the requested tokens.
                    for generated in (16, n_gen):
                        if n_prompt / pp + generated / tg >= budget:
                            assert score_throughput(pp, tg, workload) < best
    assert bench_mod.losing_request_seconds(0.0, "auto", 512, 64) is None


def test_server_runner_stops_a_request_that_already_lost(tmp_path: Path) -> None:
    server = tmp_path / "slow_server.py"
    server.write_text(
        """
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def reply(self, result):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())
    def do_GET(self):
        self.reply({"default_generation_settings": {"n_ctx": 1024}})
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            self.reply({"prompt": data["messages"][1]["content"]})
        elif self.path == "/tokenize":
            self.reply({"tokens": [0] * len(data["content"])})
        else:
            time.sleep(60)

HTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
"""
    )
    start = time.monotonic()
    result = _default_server_runner(
        [sys.executable, str(server), "--port", "0"], 512, 16, 1, 30.0, request_budget=0.3
    )
    assert result.stopped_early
    assert result.error and "slower than the best trial" in result.error
    assert time.monotonic() - start < 15


def test_early_stops_are_losses_and_never_apply_to_the_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    budgets: list[tuple[str | None, int | None, float | None]] = []

    def runner(
        cmd: list[str],
        n_prompt: int,
        n_gen: int,
        reps: int | None,
        timeout: float,
        *,
        request_budget: float | None = None,
    ) -> ServerTrialResult:
        size = _flag_value(cmd, "--moe-cache-mib")
        budgets.append((size, reps, request_budget))
        if size != "4096":
            assert request_budget is not None
            return ServerTrialResult(0, 0, "stopped", stopped_early=True)
        return ServerTrialResult(200, 40)

    monkeypatch.setattr(bench_mod, "_default_server_runner", runner)
    report = benchmark_model_settings(
        model_name="test",
        model_path=tmp_path / "model.gguf",
        profile=_moe_profile(has_ple=False),
        hw=_linux_rtx_hw(vram_gib=12.0),
        caps=_caps(),
        workload="coding",
        baseline_settings={"cpu_moe": True, "moe_cache_mib": 4096, "ctx_size": 8192},
        llama_server_bin="server",
        groups=("moe_cache",),
        fixed_keys={"moe_cache_cpu_share", "n_cpu_moe"},
        runner=None,
    )
    assert report.verified and report.changed_settings == {}
    assert report.completed_groups == ("moe_cache",)
    assert budgets[0] == ("4096", None, None)  # Nothing to beat yet.
    assert budgets[-1] == ("4096", 3, None)  # Verification always runs in full.
    # One step up and one step down, instead of every size.
    assert len(budgets) == 4


def test_climb_walks_outward_until_each_direction_drops() -> None:
    tried: list[int] = []

    def improves(value: int) -> bool:
        tried.append(value)
        return value == 4

    bench_mod._climb([1, 2, 3, 4, 5, 6], 3, improves)
    assert tried == [4, 5, 2]


@pytest.mark.parametrize(
    ("free", "backend", "largest"),
    [(700, "cuda", 4608), (None, "cuda", 5120), (700, "rocm", 5120)],
)
def test_cache_sizes_beyond_free_vram_are_not_launched(
    tmp_path: Path, free: int | None, backend: Any, largest: int
) -> None:
    sizes: list[int] = []

    def runner(cmd: list[str], *_: Any) -> ServerTrialResult:
        size = int(_flag_value(cmd, "--moe-cache-mib") or 0)
        sizes.append(size)
        if size > 4608:
            return ServerTrialResult(0, 0, "it ran out of memory while loading")
        left = None if free is None else free - (size - 4096)
        return ServerTrialResult(200, size / 100, free_vram_mib=left)

    report = benchmark_model_settings(
        model_name="test",
        model_path=tmp_path / "model.gguf",
        profile=_moe_profile(has_ple=False),
        # nvidia-smi says nothing about the VRAM of another vendor's GPU.
        hw=replace(_linux_rtx_hw(vram_gib=12.0), gpu_backend=backend),
        caps=_caps(),
        workload="coding",
        baseline_settings={"cpu_moe": True, "moe_cache_mib": 4096, "ctx_size": 8192},
        llama_server_bin="server",
        groups=("moe_cache",),
        fixed_keys={"moe_cache_cpu_share", "n_cpu_moe"},
        runner=runner,
    )
    assert report.changed_settings == {"moe_cache_mib": 4608}
    assert max(sizes) == largest
    assert any("moe_cache_mib=5120 and larger" in n for n in report.notes) == (largest == 4608)


def _timed_server(tmp_path: Path, delay: float, rates: list[float]) -> list[str]:
    """A server whose Nth request takes *delay* seconds and reports the Nth rate."""
    server = tmp_path / "timed_server.py"
    server.write_text(
        f"""
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

rates = {rates!r}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def reply(self, result):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())
    def do_GET(self):
        self.reply({{"default_generation_settings": {{"n_ctx": 1024}}}})
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            self.reply({{"prompt": data["messages"][1]["content"]}})
        elif self.path == "/tokenize":
            self.reply({{"tokens": [0] * len(data["content"])}})
        else:
            time.sleep({delay})
            self.reply({{"timings": {{"prompt_per_second": rates.pop(0) * 1e4,
                "predicted_per_second": 1e4, "prompt_n": 100, "predicted_n": 16}}}})

HTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
"""
    )
    return [sys.executable, str(server), "--port", "0"]


@pytest.mark.parametrize(("delay", "requests"), [(0.05, 3), (3.1, 1)])
def test_runner_repeats_requests_only_while_they_are_cheap(
    tmp_path: Path, delay: float, requests: int
) -> None:
    result = _default_server_runner(
        _timed_server(tmp_path, delay, [1.0, 9.0, 2.0]), 512, 16, None, 30.0
    )
    assert result.error is None
    assert len(result.samples) == requests
    # The outlier does not decide the result.
    assert result.pp_tps == (2e4 if requests == 3 else 1e4)
    assert delay * 0.9 < result.overhead_seconds < delay + 2


def test_later_trials_reuse_the_request_count_and_compare_the_slowest_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int | None, float | None]] = []

    def runner(
        cmd: list[str],
        n_prompt: int,
        n_gen: int,
        reps: int | None,
        timeout: float,
        *,
        request_budget: float | None = None,
    ) -> ServerTrialResult:
        calls.append((reps, request_budget))
        samples = ((100.0, 20.0), (200.0, 40.0), (200.0, 40.0))
        return ServerTrialResult(200, 40, samples=samples, overhead_seconds=2.0)

    monkeypatch.setattr(bench_mod, "_default_server_runner", runner)
    benchmark_model_settings(
        model_name="test",
        model_path=tmp_path / "model.gguf",
        profile=_moe_profile(),
        hw=_linux_rtx_hw(),
        caps=_caps(),
        workload="coding",
        baseline_settings={"batch_size": 2048, "ubatch_size": 512, "ctx_size": 8192},
        llama_server_bin="server",
        groups=("batch",),
    )
    assert calls[0] == (None, None)
    assert calls[1][0] == 3
    slowest = score_throughput(100, 20, "coding")
    assert calls[1][1] == bench_mod.losing_request_seconds(slowest, "coding", 512, 64, 2.0)


def test_benchmark_model_settings_kv_sweep_supports_k8v4(tmp_path: Path) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"GGUF")
    seen_kv: list[tuple[str | None, str | None, str | None]] = []

    def fake_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        ctk = _flag_value(cmd, "--cache-type-k")
        ctv = _flag_value(cmd, "--cache-type-v")
        fa = _flag_value(cmd, "--flash-attn")
        seen_kv.append((ctk, ctv, fa))
        if (ctk, ctv) == ("q8_0", "q4_0"):
            return ServerTrialResult(260.0, 58.0, None)
        return ServerTrialResult(220.0, 45.0, None)

    report = benchmark_model_settings(
        model_name="model",
        model_path=model_path,
        profile=_moe_profile(has_ple=False, mmproj_mib=0),
        hw=_linux_rtx_hw(vram_gib=12.0),
        caps=_caps(),
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 32768,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": "on",
        },
        llama_server_bin="/fake/llama-server",
        groups=("kv",),
        runner=fake_runner,
    )

    assert ("q8_0", "q4_0", "on") in seen_kv
    assert report.verified is True
    assert report.recommended_settings["cache_type_k"] == "q8_0"
    assert report.recommended_settings["cache_type_v"] == "q4_0"


def test_kv_sweep_reuses_shared_baseline_command_when_flash_attn_unset(tmp_path: Path) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"GGUF")
    calls: list[list[str]] = []

    def failing_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        calls.append(cmd)
        return bench_mod._server_startup_failure("unknown projector type: demo-vl", 1)

    report = benchmark_model_settings(
        model_name="model",
        model_path=model_path,
        profile=_moe_profile(has_ple=False, mmproj_mib=0),
        hw=_linux_rtx_hw(vram_gib=10.0),
        caps=_caps(),
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 32768,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "cpu_moe": True,
            "moe_cache_mib": 3584,
        },
        llama_server_bin="/fake/llama-server",
        groups=("kv", "batch", "threads"),
        runner=failing_runner,
    )

    # All three sweeps share one cached baseline attempt, plus one fresh verification.
    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert set(report.sweep_failures) == {"kv", "batch", "threads"}


def test_benchmark_model_settings_spec_sweep_mtp_ngram_and_p_min(tmp_path: Path) -> None:
    model_path = tmp_path / "qwen4.gguf"
    model_path.write_bytes(b"GGUF")
    meta = replace(_moe_profile(has_ple=False, mmproj_mib=0).metadata, nextn_predict_layers=1)
    profile = replace(_moe_profile(has_ple=False, mmproj_mib=0), metadata=meta)
    caps = replace(_caps(), spec_ngram_mod=True, spec_ngram_cache=True)
    seen_specs: list[tuple[str | None, str | None]] = []

    def fake_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        spec = _flag_value(cmd, "--spec-type")
        p_min = _flag_value(cmd, "--spec-draft-p-min")
        seen_specs.append((spec, p_min))
        if spec == "draft-mtp":
            tg = 72.0 if p_min == "0.65" else 64.0
            return ServerTrialResult(210.0, tg, None)
        if spec == "ngram-mod":
            return ServerTrialResult(210.0, 48.0, None)
        return ServerTrialResult(210.0, 40.0, None)

    report = benchmark_model_settings(
        model_name="qwen4",
        model_path=model_path,
        profile=profile,
        hw=_linux_rtx_hw(vram_gib=12.0),
        caps=caps,
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 32768,
            "cpu_moe": True,
            "moe_cache_mib": 3584,
        },
        llama_server_bin="/fake/llama-server",
        groups=("spec",),
        runner=fake_runner,
    )

    assert report.verified is True
    assert report.recommended_settings["spec_type"] == "draft-mtp"
    assert report.recommended_settings["draft_p_min"] == 0.65
    tried_types = {spec for spec, _ in seen_specs}
    assert {"draft-mtp", "ngram-mod", "ngram-cache"} <= tried_types


def test_benchmark_model_settings_spec_sweep_clears_stale_ngram_and_preserves_draft_model(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.gguf"
    draft_path = tmp_path / "draft.gguf"
    model_path.write_bytes(b"GGUF")
    draft_path.write_bytes(b"GGUF")
    caps = replace(_caps(), spec_ngram_mod=True, spec_ngram_cache=False)

    # 1. Switching away from ngram-simple clears stale spec_ngram_size_n cleanly.
    def ngram_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        spec = _flag_value(cmd, "--spec-type")
        if spec == "ngram-mod":
            assert "--spec-ngram-simple-size-n" not in cmd
            return ServerTrialResult(200.0, 56.0, None)
        return ServerTrialResult(200.0, 40.0, None)

    ngram_report = benchmark_model_settings(
        model_name="model",
        model_path=model_path,
        profile=_moe_profile(has_ple=False, mmproj_mib=0),
        hw=_linux_rtx_hw(vram_gib=12.0),
        caps=caps,
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 8192,
            "spec_type": "ngram-simple",
            "spec_ngram_size_n": 4,
        },
        llama_server_bin="/fake/llama-server",
        groups=("spec",),
        runner=ngram_runner,
    )
    assert ngram_report.verified is True
    assert ngram_report.recommended_settings["spec_type"] == "ngram-mod"
    assert "spec_ngram_size_n" not in ngram_report.recommended_settings
    assert "spec_ngram_size_n" in ngram_report.cleared_keys

    # 2. With an explicit model_draft, spec sweep keeps model_draft and tunes draft_p_min.
    def draft_runner(
        cmd: list[str], payload: dict[str, Any], repetitions: int, timeout: float
    ) -> ServerTrialResult:
        assert _flag_value(cmd, "--model-draft") == str(draft_path)
        p_min = _flag_value(cmd, "--spec-draft-p-min")
        return ServerTrialResult(200.0, 68.0 if p_min == "0.4" else 52.0, None)

    draft_report = benchmark_model_settings(
        model_name="model",
        model_path=model_path,
        profile=_moe_profile(has_ple=False, mmproj_mib=0),
        hw=_linux_rtx_hw(vram_gib=12.0),
        caps=caps,
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 8192,
            "model_draft": "draft.gguf",
        },
        llama_server_bin="/fake/llama-server",
        models_dir=tmp_path,
        groups=("spec",),
        runner=draft_runner,
    )
    assert draft_report.verified is True
    assert draft_report.recommended_settings["model_draft"] == "draft.gguf"
    assert draft_report.recommended_settings["draft_p_min"] == 0.4

    # 3. Switching from ngram-mod (with spec_ngram_size_n) to ngram-cache clears size_n cleanly,
    #    and disabling an unhelpful draft-mtp selects spec_type="none" and clears draft_p_min.
    ngram_mod_report = benchmark_model_settings(
        model_name="model",
        model_path=model_path,
        profile=_moe_profile(has_ple=False, mmproj_mib=0),
        hw=_linux_rtx_hw(vram_gib=12.0),
        caps=replace(_caps(), spec_ngram_mod=True, spec_ngram_cache=True),
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 8192,
            "spec_type": "ngram-mod",
            "spec_ngram_size_n": 4,
        },
        llama_server_bin="/fake/llama-server",
        groups=("spec",),
        runner=lambda cmd, *_a: ServerTrialResult(
            200.0, 58.0 if _flag_value(cmd, "--spec-type") == "ngram-cache" else 40.0, None
        ),
    )
    assert ngram_mod_report.verified is True
    assert ngram_mod_report.recommended_settings["spec_type"] == "ngram-cache"
    assert "spec_ngram_size_n" not in ngram_mod_report.recommended_settings
    assert "spec_ngram_size_n" in ngram_mod_report.cleared_keys

    disable_mtp = benchmark_model_settings(
        model_name="model",
        model_path=model_path,
        profile=_moe_profile(has_ple=False, mmproj_mib=0),
        hw=_linux_rtx_hw(vram_gib=12.0),
        caps=replace(_caps(), spec_ngram_mod=False, spec_ngram_cache=False),
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 8192,
            "spec_type": "draft-mtp",
            "draft_p_min": 0.5,
        },
        llama_server_bin="/fake/llama-server",
        groups=("spec",),
        runner=lambda cmd, *_a: ServerTrialResult(
            200.0, 62.0 if _flag_value(cmd, "--spec-type") == "none" else 42.0, None
        ),
    )
    assert disable_mtp.verified is True
    assert disable_mtp.recommended_settings["spec_type"] == "none"
    assert "draft_p_min" not in disable_mtp.recommended_settings

    # 4. Raw --spec-draft-p-min in extra_args is parsed as a float tuning override.
    assert raw_llama_tuning_overrides(["--spec-draft-p-min", "0.7"]) == {"draft_p_min": 0.7}

    # 5. With auto_tune=False and flash_attn unset, winning k8v4 writes flash_attn="on".
    kv_no_auto = benchmark_model_settings(
        model_name="model",
        model_path=model_path,
        profile=_moe_profile(has_ple=False, mmproj_mib=0),
        hw=_linux_rtx_hw(vram_gib=12.0),
        caps=_caps(),
        workload="coding",
        baseline_settings={
            "n_gpu_layers": -1,
            "ctx_size": 32768,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
        },
        llama_server_bin="/fake/llama-server",
        auto_tune=False,
        groups=("kv",),
        runner=lambda cmd, *_a: ServerTrialResult(
            260.0 if _flag_value(cmd, "--cache-type-v") == "q4_0" else 200.0,
            58.0 if _flag_value(cmd, "--cache-type-v") == "q4_0" else 40.0,
            None,
        ),
    )
    assert kv_no_auto.verified is True
    assert kv_no_auto.recommended_settings["cache_type_v"] == "q4_0"
    assert kv_no_auto.recommended_settings["flash_attn"] == "on"


class _SlowExit:
    """A process that needs *exit_after* seconds to go away once it is killed."""

    pid = 4321

    def __init__(self, exit_after: float) -> None:
        self.exit_after = exit_after
        self.signals: list[str] = []

    def terminate(self) -> None:
        self.signals.append("term")

    def kill(self) -> None:
        self.signals.append("kill")

    def wait(self, timeout: float) -> int:
        if "kill" not in self.signals or timeout < self.exit_after:
            raise subprocess.TimeoutExpired("llama-server", timeout)
        return -9


@pytest.mark.parametrize(("force", "signals"), [(False, ["term", "kill"]), (True, ["kill"])])
def test_stop_server_waits_for_a_killed_server_to_release_its_memory(
    force: bool, signals: list[str]
) -> None:
    proc = _SlowExit(exit_after=30)
    bench_mod._stop_server(cast(Any, proc), force=force)
    assert proc.signals == signals


def test_stop_server_reports_a_server_that_never_exits() -> None:
    with pytest.raises(bench_mod.ServerStuckError, match=r"PID 4321"):
        bench_mod._stop_server(cast(Any, _SlowExit(exit_after=1e9)), force=False)


def test_moe_sweep_compares_each_gain_to_the_last_winner(tmp_path, monkeypatch):
    monkeypatch.setattr(bench_mod, "_candidate_ncmoe_cutoffs", lambda *_: [20, 30, 40, 41])

    def runner(cmd, *_):
        cutoff = _flag_value(cmd, "--n-cpu-moe")
        if cutoff == "20":
            return ServerTrialResult(0, 0, "out of memory")
        rate = {None: 100, "40": 110, "30": 111}[cutoff]
        return ServerTrialResult(rate, rate, prompt_n=50, predicted_n=10, samples=((rate, rate),))

    report = benchmark_model_settings(
        model_name="test",
        model_path=tmp_path / "model.gguf",
        profile=_moe_profile(),
        hw=_linux_rtx_hw(),
        caps=_caps(),
        workload="coding",
        baseline_settings={"cpu_moe": True, "moe_cache_mib": 512},
        llama_server_bin="server",
        groups=("moe",),
        runner=runner,
    )
    (stage,) = report.stages
    assert [t.label for t in stage.trials] == [f"n_cpu_moe={n}" for n in (41, 40, 30, 20)]
    baseline, winner, close, failed = stage.trials
    assert baseline.is_baseline and winner.is_winner and not close.is_winner
    assert winner.samples == ((110, 110),) and (winner.prompt_n, winner.predicted_n) == (50, 10)
    assert failed.error == "out of memory" and failed.score == 0
    assert stage.winner_label == winner.label and stage.winner_score == winner.score
    assert report.recommended_settings == {"n_cpu_moe": 40}
    assert report.cleared_keys == ("cpu_moe", "moe_cache_mib")
