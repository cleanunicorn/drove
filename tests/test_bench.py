"""Tests for empirical benchmark tuning (drove.bench and `drove tune --bench` / `--fix`)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from drove.bench import (
    BENCH_GROUPS,
    BenchReport,
    RunnerFn,
    benchmark_model_settings,
    build_llama_bench_command,
    build_llama_completion_command,
    parse_bench_groups,
    parse_fixed_params,
    parse_llama_bench_jsonl,
    parse_llama_completion_perf,
    resolve_sibling_binary,
    score_throughput,
)
from drove.cli import app
from drove.config import set_config_value, write_default_config
from drove.gguf import GGUFModelProfile, ModelMetadata
from drove.hardware import HardwareProfile, LlamaServerCapabilities
from drove.model_config import (
    ModelConfig,
    load_model_config,
    raw_llama_tuning_overrides,
    save_model_config,
)
from tests.hardware_helpers import GIB

MIB = 1024**2


def _rtx_3080_host() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        total_memory_bytes=60 * GIB,
        chip_brand="AMD Ryzen 9 3900X 12-Core Processor",
        perf_cores=12,
        logical_cpus=24,
        preferred_cpus=tuple(range(12)),
        gpu_backend="cuda",
        gpu_name="NVIDIA GeForce RTX 3080",
        gpu_vram_bytes=10 * GIB,
        gpu_count=1,
    )


def _moe_profile() -> GGUFModelProfile:
    blocks = tuple((idx, 400 * MIB) for idx in range(40))
    return GGUFModelProfile(
        metadata=ModelMetadata(
            architecture="qwen4moe",
            context_length=131072,
            block_count=40,
            expert_count=256,
            expert_used_count=8,
            embedding_length=2048,
            head_count=16,
            head_count_kv=4,
            key_length=128,
            value_length=128,
            has_ple=True,
        ),
        total_bytes=35 * GIB,
        ple_bytes=16 * GIB,
        expert_bytes=sum(sz for _, sz in blocks),
        expert_block_bytes=blocks,
        has_ple=True,
    )


def _full_caps() -> LlamaServerCapabilities:
    return LlamaServerCapabilities(
        cpu_moe=True,
        n_cpu_moe=True,
        moe_cache_mib=True,
        moe_cache_cpu_share=True,
        lazy_mode=True,
        override_tensor=True,
        fit=True,
        fit_target=True,
        fit_ctx=True,
        ctx_checkpoints=True,
        tensor_split=True,
        mlock=True,
        mmap_mlock=True,
        probed=True,
    )


def test_parse_fixed_params_coerces_values_and_preserves_commas() -> None:
    keys, values = parse_fixed_params(
        [
            "ctx_size=96000",
            "flash_attn,load-mode",
            "tensor_split=3,1",
            "repack=false",
            "poll=0",
        ]
    )
    assert keys == {"ctx_size", "flash_attn", "load_mode", "tensor_split", "repack", "poll"}
    assert values == {
        "ctx_size": 96000,
        "tensor_split": "3,1",
        "repack": False,
        "poll": 0,
    }

    with pytest.raises(ValueError, match="Unknown or non-tunable"):
        parse_fixed_params(["tts_voice=female"])
    with pytest.raises(ValueError, match="Unknown or non-tunable"):
        parse_fixed_params(["nonexistent_key"])
    with pytest.raises(ValueError):
        parse_fixed_params(["repack=typo"])
    assert parse_fixed_params(["repack=on"])[1] == {"repack": True}
    with pytest.raises(ValueError, match="Missing value"):
        parse_fixed_params(["ctx_size="])


def test_parse_bench_groups_supports_all_and_aliases() -> None:
    assert parse_bench_groups(None) == BENCH_GROUPS
    assert parse_bench_groups("all") == BENCH_GROUPS
    assert parse_bench_groups("affinity, cache, ubatch") == ("batch", "threads", "moe_cache")
    with pytest.raises(ValueError, match="Unknown benchmark variable group"):
        parse_bench_groups("bogus")


def test_resolve_sibling_binary_follows_symlinks(tmp_path: Path) -> None:
    install_dir = tmp_path / "llama-b13335"
    install_dir.mkdir()
    for name in ("llama-server", "llama-bench", "llama-completion"):
        exe = install_dir / name
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    symlink = bin_dir / "llama-server"
    symlink.symlink_to(install_dir / "llama-server")

    assert resolve_sibling_binary(str(symlink), "llama-bench") == str(install_dir / "llama-bench")
    assert resolve_sibling_binary(str(symlink), "llama-completion") == str(
        install_dir / "llama-completion"
    )


def test_model_config_serializes_new_bench_fields() -> None:
    cfg = ModelConfig(cpu_mask="0xfff", cpu_strict=1, poll=0, repack=False)
    args = cfg.to_llama_args()
    assert "--cpu-mask" in args and "0xfff" in args
    assert "--cpu-strict" in args and "1" in args
    assert "--poll" in args and "0" in args
    assert "--no-repack" in args

    cfg_repack = ModelConfig(repack=True)
    assert "--repack" in cfg_repack.to_llama_args()

    overrides = raw_llama_tuning_overrides(
        ["-t", "8", "-C", "0xff", "--cpu-strict", "0", "--poll", "100", "-nr"]
    )
    assert overrides == {
        "threads": 8,
        "cpu_mask": "0xff",
        "cpu_strict": 0,
        "poll": 100,
        "repack": False,
    }


def test_build_llama_bench_and_completion_commands_format_separators(tmp_path: Path) -> None:
    hw = _rtx_3080_host()
    profile = _moe_profile()
    model_file = tmp_path / "m.gguf"
    base = {
        "ctx_size": 96000,
        "cpu_moe": True,
        "moe_cache_mib": 3584,
        "moe_cache_cpu_share": 0.5,
        "tensor_split": "3,1",
        "device": "CUDA0,CUDA1",
        "override_tensor": ["per_layer_token_embd=CPU", "blk\\.0\\.=CPU"],
        "threads": 12,
        "repack": False,
    }
    bench_cmd = build_llama_bench_command(
        "/bin/llama-bench",
        model_file,
        profile,
        hw,
        base,
        {"batch_size": [1024, 2048], "ubatch_size": [512, 1024]},
    )
    assert bench_cmd[bench_cmd.index("-ncmoe") + 1] == "40"
    assert bench_cmd[bench_cmd.index("-b") + 1] == "1024,2048"
    assert bench_cmd[bench_cmd.index("-ub") + 1] == "512,1024"
    assert bench_cmd[bench_cmd.index("-ts") + 1] == "3/1"
    assert bench_cmd[bench_cmd.index("-dev") + 1] == "CUDA0/CUDA1"
    assert bench_cmd[bench_cmd.index("-ot") + 1] == "per_layer_token_embd=CPU;blk\\.0\\.=CPU"
    assert bench_cmd[bench_cmd.index("--repack") + 1] == "0"
    assert bench_cmd[bench_cmd.index("-C") + 1] == "0xfff"

    comp_cmd = build_llama_completion_command(
        "/bin/llama-completion",
        model_file,
        hw,
        {**base, "cache_reuse": 256, "ctx_checkpoints": 32, "cache_prompt": True, "mlock": True},
    )
    assert "--ctx-size" in comp_cmd and "96000" in comp_cmd
    assert "--cpu-moe" in comp_cmd
    assert "--moe-cache-mib" in comp_cmd and "3584" in comp_cmd
    assert "--moe-cache-cpu-share" in comp_cmd and "0.5" in comp_cmd
    assert "--ignore-eos" in comp_cmd and "--perf" in comp_cmd
    for server_only in ("--cache-reuse", "--ctx-checkpoints", "--cache-prompt", "--mlock"):
        assert server_only not in comp_cmd


def test_parse_outputs_and_score_throughput() -> None:
    jsonl = (
        "ggml_cuda_init: found 1 CUDA devices\n"
        '{"n_prompt": 512, "n_gen": 0, "n_threads": 12, "avg_ts": 1200.5}\n'
        '{"n_prompt": 0, "n_gen": 128, "n_threads": 12, "avg_ts": 42.25}\n'
    )
    rows = parse_llama_bench_jsonl(jsonl)
    assert len(rows) == 2
    assert rows[0]["avg_ts"] == 1200.5
    assert rows[1]["avg_ts"] == 42.25

    perf_log = (
        "llama_perf_context_print:        load time =    2145.12 ms\n"
        "llama_perf_context_print: prompt eval time =     310.50 ms /   265 tokens "
        "(    1.17 ms per token,   853.46 tokens per second)\n"
        "llama_perf_context_print:        eval time =    3120.00 ms /   128 runs   "
        "(   24.38 ms per token,    41.03 tokens per second)\n"
    )
    parsed = parse_llama_completion_perf(perf_log)
    assert parsed == (853.46, 41.03)
    assert parse_llama_completion_perf(perf_log.splitlines()[-1]) is None

    # Improving decode (tg) outweighs a tiny prefill (pp) dip on chat/coding turns.
    assert score_throughput(1000.0, 40.0, "coding") > score_throughput(1050.0, 20.0, "coding")


def _fake_bench_runner_factory() -> Any:
    """Simulate realistic CUDA MoE timings where pinned load_mode=none, ubatch=1024,
    threads=10, poll=0, and moe_cache_mib=4096 + cpu_share=0.0 outperform baseline."""

    def parse_opt(cmd: list[str], flag: str, default: str = "") -> str:
        if flag in cmd:
            idx = cmd.index(flag)
            if idx + 1 < len(cmd):
                return cmd[idx + 1]
        return default

    def runner(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        exe = Path(cmd[0]).name
        if exe == "llama-bench":
            p_val = int(parse_opt(cmd, "-p", "512"))
            n_val = int(parse_opt(cmd, "-n", "128"))
            b_list = [int(x) for x in parse_opt(cmd, "-b", "2048").split(",")]
            ub_list = [int(x) for x in parse_opt(cmd, "-ub", "512").split(",")]
            t_list = [int(x) for x in parse_opt(cmd, "-t", "12").split(",")]
            lm_list = parse_opt(cmd, "-lm", "mmap").split(",")
            lzm_list = parse_opt(cmd, "-lzm", "on").split(",")
            rpk_list = [int(x) for x in parse_opt(cmd, "--repack", "1").split(",")]
            ctk_list = parse_opt(cmd, "-ctk", "q8_0").split(",")
            ctv_list = parse_opt(cmd, "-ctv", "q8_0").split(",")
            fa_list = parse_opt(cmd, "-fa", "on").split(",")
            poll_list = [int(x) for x in parse_opt(cmd, "--poll", "50").split(",")]
            ncmoe_list = [int(x) for x in parse_opt(cmd, "-ncmoe", "40").split(",")]
            mask_list = parse_opt(cmd, "-C", "0x0").split(",")
            strict_list = [x == "1" for x in parse_opt(cmd, "--cpu-strict", "0").split(",")]

            lines: list[str] = []
            for ncmoe in ncmoe_list:
                for lm in lm_list:
                    for lzm in lzm_list:
                        for rpk in rpk_list:
                            for b in b_list:
                                for ub in ub_list:
                                    if ub > b:
                                        continue
                                    for ctk in ctk_list:
                                        for ctv in ctv_list:
                                            for fa in fa_list:
                                                for nt in t_list:
                                                    for mask_val in mask_list:
                                                        for strict_val in strict_list:
                                                            for pl in poll_list:
                                                                pp = 600.0
                                                                tg = 28.0
                                                                if lm == "none":
                                                                    pp += 180.0
                                                                    tg += 6.0
                                                                if ub >= 1024:
                                                                    pp += 140.0
                                                                if (
                                                                    ctk == "q8_0"
                                                                    and ctv == "q8_0"
                                                                    and fa == "on"
                                                                ):
                                                                    tg += 3.0
                                                                if nt == 10:
                                                                    tg += 3.5
                                                                if nt == 18:
                                                                    pp += 90.0
                                                                if not strict_val and pl == 0:
                                                                    tg += 2.0
                                                                    pp += 30.0
                                                                fa_int = 1 if fa == "on" else 0
                                                                base_row = {
                                                                    "n_cpu_moe": ncmoe,
                                                                    "load_mode": lm,
                                                                    "lazy_mode": lzm,
                                                                    "repack": bool(rpk),
                                                                    "n_batch": b,
                                                                    "n_ubatch": ub,
                                                                    "type_k": ctk,
                                                                    "type_v": ctv,
                                                                    "flash_attn": fa_int,
                                                                    "n_threads": nt,
                                                                    "cpu_mask": mask_val,
                                                                    "cpu_strict": strict_val,
                                                                    "poll": pl,
                                                                }
                                                                if p_val > 0:
                                                                    lines.append(
                                                                        json.dumps(
                                                                            {
                                                                                **base_row,
                                                                                "n_prompt": p_val,
                                                                                "n_gen": 0,
                                                                                "avg_ts": pp,
                                                                            }
                                                                        )
                                                                    )
                                                                if n_val > 0:
                                                                    lines.append(
                                                                        json.dumps(
                                                                            {
                                                                                **base_row,
                                                                                "n_prompt": 0,
                                                                                "n_gen": n_val,
                                                                                "avg_ts": tg,
                                                                            }
                                                                        )
                                                                    )
            return subprocess.CompletedProcess(cmd, 0, "\n".join(lines) + "\n", "")

        # llama-completion
        mib = int(parse_opt(cmd, "--moe-cache-mib", "0"))
        share = float(parse_opt(cmd, "--moe-cache-cpu-share", "0.0"))
        lm = parse_opt(cmd, "--load-mode", "mmap")
        ub = int(parse_opt(cmd, "--ubatch-size", "512"))
        # Simulate OOM if cache > 4608 MiB at ctx_size=96000
        if mib > 4608:
            return subprocess.CompletedProcess(cmd, 1, "", "CUDA error: out of memory")
        pp = 650.0 + (200.0 if lm == "none" else 0.0) + (120.0 if ub >= 1024 else 0.0)
        tg = 26.0 + (mib / 512.0) * 3.0 + (8.0 if lm == "none" else 0.0)
        if lm == "none" and share == 0.0:
            tg += 5.0
        elif lm != "none" and share == 0.5:
            tg += 2.0
        out = (
            "llama_perf_context_print: prompt eval time = 200.00 ms / 260 tokens "
            f"(0.77 ms per token, {pp:.2f} tokens per second)\n"
            "llama_perf_context_print:        eval time = 2500.00 ms / 128 runs   "
            f"(19.53 ms per token, {tg:.2f} tokens per second)\n"
        )
        return subprocess.CompletedProcess(cmd, 0, out, "")

    return runner


def test_benchmark_model_settings_improves_variables_and_honors_fixed_params(
    tmp_path: Path,
) -> None:
    hw = _rtx_3080_host()
    profile = _moe_profile()
    caps = _full_caps()
    baseline = {
        "ctx_size": 64000,
        "n_gpu_layers": -1,
        "flash_attn": "on",
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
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
    }

    report = benchmark_model_settings(
        model_name="qwen4-35b-a3b",
        model_path=tmp_path / "model.gguf",
        profile=profile,
        hw=hw,
        caps=caps,
        workload="coding",
        baseline_settings=baseline,
        llama_bench_bin="/fake/llama-bench",
        llama_completion_bin="/fake/llama-completion",
        fixed_keys={"ctx_size", "cache_type_k"},
        fixed_values={"ctx_size": 96000},
        available_ram_bytes=48 * GIB,
        runner=_fake_bench_runner_factory(),
    )

    assert report.recommended_settings["ctx_size"] == 96000
    assert report.recommended_settings["cache_type_k"] == "q8_0"
    assert report.recommended_settings["load_mode"] == "none"
    assert report.recommended_settings["ubatch_size"] >= 1024
    assert report.recommended_settings["threads"] == 10
    assert report.recommended_settings["threads_batch"] == 18
    assert report.recommended_settings["poll"] == 0
    assert report.recommended_settings["moe_cache_mib"] == 4608
    assert report.recommended_settings["moe_cache_cpu_share"] == 0.0
    assert report.final_score > report.baseline_score
    assert report.speedup_pct > 15.0


def test_benchmark_model_settings_reverts_on_end_to_end_regression(tmp_path: Path) -> None:
    hw = _rtx_3080_host()
    profile = GGUFModelProfile(ModelMetadata(context_length=32768, block_count=32), 4 * GIB)
    caps = _full_caps()
    calls = 0

    def regressing_runner(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        # Stage 1 claims ubatch=1024 is faster, but end-to-end verification sees a drop.
        ub_arg = cmd[cmd.index("-ub") + 1]
        rows: list[str] = []
        for ub_s in ub_arg.split(","):
            ub = int(ub_s)
            is_sweep = "," in ub_arg
            pp = (900.0 if ub == 1024 else 700.0) if is_sweep else (500.0 if ub == 1024 else 750.0)
            tg = 50.0 if ub != 1024 or is_sweep else 30.0
            rows.append(
                json.dumps(
                    {"n_prompt": 2048, "n_gen": 0, "n_batch": 2048, "n_ubatch": ub, "avg_ts": pp}
                )
            )
            rows.append(
                json.dumps(
                    {"n_prompt": 0, "n_gen": 128, "n_batch": 2048, "n_ubatch": ub, "avg_ts": tg}
                )
            )
        return subprocess.CompletedProcess(cmd, 0, "\n".join(rows) + "\n", "")

    baseline = {"ctx_size": 16384, "batch_size": 2048, "ubatch_size": 512, "n_gpu_layers": -1}
    report = benchmark_model_settings(
        model_name="dense-4b",
        model_path=tmp_path / "dense.gguf",
        profile=profile,
        hw=hw,
        caps=caps,
        workload="auto",
        baseline_settings=baseline,
        llama_bench_bin="/fake/llama-bench",
        groups=("batch",),
        runner=regressing_runner,
    )
    assert report.recommended_settings["ubatch_size"] == 512
    assert report.changed_settings == {}
    assert any("keeping baseline" in note for note in report.notes)


def test_cli_tune_fix_and_bench_writes_sidecar_and_json_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    model_dir = models_dir / "qwen4-35b"
    model_dir.mkdir(parents=True)
    primary = model_dir / "qwen4-35b.gguf"
    primary.write_bytes(b"GGUF")
    save_model_config(
        primary,
        ModelConfig(ctx_size=64000, batch_size=2048, extra_args=["--api-key", "test-secret"]),
        workload="coding",
        tuned={"ctx_size": 64000, "batch_size": 2048},
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for exe_name in ("llama-server", "llama-bench", "llama-completion"):
        exe = bin_dir / exe_name
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)

    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)
    set_config_value("auto_tune", True, cfg_path)
    set_config_value("llama_server_bin", str(bin_dir / "llama-server"), cfg_path)

    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin="": _rtx_3080_host())
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: _moe_profile())
    monkeypatch.setattr("drove.cli.doctor.detect_llama_capabilities", lambda _bin="": _full_caps())
    monkeypatch.setattr("drove.bench._default_runner", _fake_bench_runner_factory())
    # Patch default runner argument on benchmark_model_settings via monkeypatching _default_runner
    import drove.bench as bench_mod

    orig_bench = bench_mod.benchmark_model_settings

    def patched_bench(**kwargs: Any) -> Any:
        kwargs.setdefault("runner", _fake_bench_runner_factory())
        kwargs.setdefault("available_ram_bytes", 48 * GIB)
        return orig_bench(**kwargs)

    monkeypatch.setattr("drove.cli.doctor.benchmark_model_settings", patched_bench)

    (models_dir / "_global.toml").write_text("threads = 12\n")
    report_path = tmp_path / "bench-report.json"
    res = CliRunner().invoke(
        app,
        [
            "-c",
            str(cfg_path),
            "tune",
            "qwen4-35b",
            "--bench",
            "--fix",
            "ctx_size=96000",
            "--bench-output",
            str(report_path),
            "--apply",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Empirical benchmark" in res.stdout
    assert report_path.is_file()
    payload = json.loads(report_path.read_text())
    assert payload["fixed_values"] == {"ctx_size": 96000}
    assert payload["speedup_pct"] > 10.0
    assert "test-secret" not in report_path.read_text()
    assert payload["recommended_settings"]["threads"] == 12
    assert load_model_config(primary).threads is None

    saved = load_model_config(primary)
    assert saved.ctx_size == 96000
    assert "ctx_size" not in saved.tuned_keys  # Pinned via --fix, not owned by profile switcher
    assert saved.load_mode == "none"
    assert saved.moe_cache_mib == 4608
    assert saved.moe_cache_cpu_share == 0.0
    assert saved.poll == 0

    # Even if the baseline succeeds, a failed sole sweep must prevent --apply.
    def failed_sweep(**kwargs: Any) -> BenchReport:
        fake = _fake_bench_runner_factory()

        def runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
            if "-ub" in cmd and "," in cmd[cmd.index("-ub") + 1]:
                return subprocess.CompletedProcess(cmd, 1, "", "batch sweep failed")
            return fake(cmd, timeout)

        return orig_bench(**kwargs, runner=runner)

    monkeypatch.setattr("drove.cli.doctor.benchmark_model_settings", failed_sweep)
    failed = CliRunner().invoke(
        app,
        [
            "-c",
            str(cfg_path),
            "tune",
            "qwen4-35b",
            "--bench-vars",
            "batch",
            "--fix",
            "ctx_size=4096",
            "--bench-output",
            str(report_path),
            "--apply",
        ],
    )
    assert failed.exit_code == 1
    assert "batch sweep failed" in failed.output
    payload = json.loads(report_path.read_text())
    assert payload["baseline_score"] > 0
    assert payload["completed_groups"] == []
    assert payload["verified"] is False
    assert load_model_config(primary).ctx_size == 96000

    # A failed verification must retain diagnostics without applying the fixed value.
    def failed_bench(**kwargs: Any) -> Any:
        kwargs["runner"] = lambda cmd, timeout: subprocess.CompletedProcess(cmd, 1, "", "OOM")
        return orig_bench(**kwargs)

    monkeypatch.setattr("drove.cli.doctor.benchmark_model_settings", failed_bench)
    failed = CliRunner().invoke(
        app,
        [
            "-c",
            str(cfg_path),
            "tune",
            "qwen4-35b",
            "--bench",
            "--fix",
            "ctx_size=4096",
            "--bench-output",
            str(report_path),
            "--apply",
        ],
    )
    assert failed.exit_code == 1
    assert "No settings written" in failed.output
    assert json.loads(report_path.read_text())["verified"] is False
    assert load_model_config(primary).ctx_size == 96000


def test_cli_tune_validation_and_bare_fix_pinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    model_dir = models_dir / "dense-m"
    model_dir.mkdir(parents=True)
    primary = model_dir / "dense-m.gguf"
    primary.write_bytes(b"GGUF")
    save_model_config(
        primary,
        ModelConfig(ctx_size=32768),
        workload="coding",
        tuned={"ctx_size": 32768},
    )

    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)

    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin="": _rtx_3080_host())
    monkeypatch.setattr(
        "drove.cli.doctor.inspect_gguf_model",
        lambda *_a, **_kw: GGUFModelProfile(
            ModelMetadata(context_length=131072, block_count=32), 4 * GIB
        ),
    )
    monkeypatch.setattr("drove.cli.doctor.detect_llama_capabilities", lambda _bin="": _full_caps())

    runner = CliRunner()
    no_model = runner.invoke(app, ["-c", str(cfg_path), "tune", "--fix", "ctx_size=8192"])
    assert no_model.exit_code == 1
    assert "requires a MODEL or --all" in no_model.output

    sim_bench = runner.invoke(
        app, ["-c", str(cfg_path), "tune", "dense-m", "--bench", "--vram", "24GiB"]
    )
    assert sim_bench.exit_code == 1
    assert "cannot be combined with simulated" in sim_bench.output

    save_model_config(primary, ModelConfig(extra_args=["--ctx-size", "8192"]))
    conflict = runner.invoke(
        app, ["-c", str(cfg_path), "tune", "dense-m", "--fix", "ctx_size=32768", "--apply"]
    )
    assert conflict.exit_code == 1
    assert "conflicts with extra_args" in conflict.output
    assert load_model_config(primary).ctx_size is None
    save_model_config(
        primary, ModelConfig(ctx_size=32768), workload="coding", tuned={"ctx_size": 32768}
    )

    # Switching profile to "chat" normally caps ctx_size to 16384; bare --fix ctx_size keeps 32768!
    pinned = runner.invoke(
        app,
        [
            "-c",
            str(cfg_path),
            "tune",
            "dense-m",
            "--profile",
            "chat",
            "--fix",
            "ctx_size",
            "--apply",
        ],
    )
    assert pinned.exit_code == 0, pinned.output
    saved = load_model_config(primary)
    assert saved.ctx_size == 32768
    assert "ctx_size" not in saved.tuned_keys


def test_cache_verification_failure_keeps_baseline(tmp_path: Path) -> None:
    fake = _fake_bench_runner_factory()
    batches = set()

    def runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "llama-completion":
            return subprocess.CompletedProcess(cmd, 1, "", "out of memory")
        batches.update(cmd[cmd.index("-b") + 1].split(","))
        return fake(cmd, timeout)

    report = benchmark_model_settings(
        model_name="moe",
        model_path=tmp_path / "model.gguf",
        profile=_moe_profile(),
        hw=_rtx_3080_host(),
        caps=_full_caps(),
        workload="auto",
        baseline_settings={
            "cpu_moe": True,
            "moe_cache_mib": 4096,
            "batch_size": 2048,
            "ubatch_size": 512,
        },
        llama_bench_bin="llama-bench",
        llama_completion_bin="llama-completion",
        groups=("batch",),
        runner=runner,
    )
    assert {"1024", "2048"} <= batches
    assert report.changed_settings == {}
    assert any("out of memory" in note for note in report.notes)


def test_wait_for_idle_eviction_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    import typer

    from drove.cli.doctor import _wait_for_idle_server
    from drove.config import Config

    busy = {"models": [{"name": "active"}], "requests": {"active": 1}}
    idle = {"models": [], "requests": {"active": 0}}
    states = iter([busy, idle, busy])
    sleeps = []

    def status(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(200, json=next(states), request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", status)
    monkeypatch.setattr("time.sleep", sleeps.append)
    _wait_for_idle_server(Config(), 10)
    assert sleeps == [5]
    with pytest.raises(typer.Exit):
        _wait_for_idle_server(Config(), 0)


def test_bench_omits_unsupported_load_switches(tmp_path: Path) -> None:
    cmd = build_llama_bench_command(
        "llama-bench",
        tmp_path / "model.gguf",
        _moe_profile(),
        _rtx_3080_host(),
        {},
        bench_flags={"-m", "--repack"},
    )
    assert "-lm" not in cmd and "-lzm" not in cmd
    assert "--repack" in cmd


def test_nonzero_bench_exit_rejects_partial_results(tmp_path: Path) -> None:
    fake = _fake_bench_runner_factory()

    def fail(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        rows = fake(cmd, timeout).stdout
        return subprocess.CompletedProcess(cmd, 1, rows, "runtime failed")

    report = benchmark_model_settings(
        model_name="test",
        model_path=tmp_path / "test.gguf",
        hw=_rtx_3080_host(),
        profile=_moe_profile(),
        caps=_full_caps(),
        workload="auto",
        baseline_settings={},
        llama_bench_bin="llama-bench",
        groups=(),
        runner=fail,
    )
    assert not report.verified
    assert any("runtime failed" in note for note in report.notes)


def _simulate_sweeps(
    tmp_path: Path,
    groups: tuple[str, ...],
    settings: dict[str, Any],
    *,
    runner: RunnerFn | None = None,
    locked: set[str] | None = None,
) -> BenchReport:
    return benchmark_model_settings(
        model_name="test",
        model_path=tmp_path / "test.gguf",
        hw=_rtx_3080_host(),
        profile=_moe_profile(),
        caps=_full_caps(),
        workload="auto",
        baseline_settings=settings,
        fixed_keys=locked,
        llama_bench_bin="llama-bench",
        llama_completion_bin="llama-completion",
        groups=groups,
        runner=runner or _fake_bench_runner_factory(),
    )


@pytest.mark.parametrize("with_threads", [False, True])
def test_failed_batch_sweep_needs_another_successful_comparison(
    tmp_path: Path,
    with_threads: bool,
) -> None:
    fake = _fake_bench_runner_factory()

    def runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        if "," in cmd[cmd.index("-ub") + 1]:
            return subprocess.CompletedProcess(cmd, 1, "", "batch sweep failed")
        return fake(cmd, timeout)

    groups = ("batch", "threads") if with_threads else ("batch",)
    report = _simulate_sweeps(tmp_path, groups, {"threads": 12}, runner=runner)
    assert report.baseline_score > 0
    assert report.verified is with_threads
    assert report.to_json_dict()["completed_groups"] == (["threads"] if with_threads else [])
    assert any("batch sweep failed" in note for note in report.notes)


@pytest.mark.parametrize("outcome", ["faster", "slower", "failed"])
def test_verify_distinct_batch_and_decode_threads(tmp_path: Path, outcome: str) -> None:
    fake = _fake_bench_runner_factory()
    calls = []

    def runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        threads = cmd[cmd.index("-t") + 1]
        prompt = int(cmd[cmd.index("-p") + 1])
        gen = int(cmd[cmd.index("-n") + 1])
        calls.append((threads, prompt, gen))
        if threads == "18" and gen == 0:
            if outcome == "failed":
                return subprocess.CompletedProcess(cmd, 1, "", "prefill failed")
            if outcome == "slower":
                return subprocess.CompletedProcess(
                    cmd, 0, json.dumps({"n_prompt": prompt, "n_gen": 0, "avg_ts": 10.0}), ""
                )
        return fake(cmd, timeout)

    settings = {"threads": 12, "threads_batch": 12, "cpu_strict": 0, "poll": 0}
    report = _simulate_sweeps(
        tmp_path,
        ("threads",),
        settings,
        runner=runner,
        locked={"threads", "cpu_mask", "cpu_strict", "poll"},
    )
    assert calls[-3:] == [("12", 256, 64), ("18", 256, 0), ("12", 0, 64)]
    assert report.verified is (outcome != "failed")
    if outcome == "faster":
        assert report.changed_settings == {"threads_batch": 18}
        assert report.final_pp_tps > report.baseline_pp_tps
        assert report.final_tg_tps == report.baseline_tg_tps
    else:
        assert report.recommended_settings == settings


def test_partial_moe_competes_with_dynamic_cache(tmp_path: Path) -> None:
    fake = _fake_bench_runner_factory()
    commands = []

    def runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        commands.append(cmd)
        assert cmd[0] == "llama-completion"
        if "--moe-cache-mib" in cmd:
            assert "--cpu-moe" in cmd and "--n-cpu-moe" not in cmd
        else:
            assert "--n-cpu-moe" in cmd and "--cpu-moe" not in cmd
        return fake(cmd, timeout)

    report = _simulate_sweeps(
        tmp_path,
        ("moe_cache",),
        {"n_cpu_moe": 36, "ctx_size": 8192, "lazy_mode": "on"},
        runner=runner,
    )
    assert report.verified
    assert len(report.stages[0].trials) > 1
    assert report.changed_settings["cpu_moe"] is True
    assert report.changed_settings["moe_cache_mib"] == 4608
    assert report.cleared_keys == ("n_cpu_moe",)
    assert "--n-cpu-moe" in commands[-2] and "--moe-cache-mib" in commands[-1]


@pytest.mark.parametrize("locked", [True, False])
def test_partial_moe_reports_why_it_cannot_sweep(tmp_path: Path, locked: bool) -> None:
    report = _simulate_sweeps(
        tmp_path,
        ("moe_cache",),
        {"n_cpu_moe": 36, "ctx_size": 64000},
        locked={"n_cpu_moe"} if locked else set(),
    )
    assert not report.verified
    assert report.stages == ()
    assert report.changed_settings == {}
    reason = "placement is fixed" if locked else "no alternative cache sizes"
    assert any(reason in note for note in report.notes)


def test_failed_cache_candidates_do_not_count_as_completed(tmp_path: Path) -> None:
    fake = _fake_bench_runner_factory()

    def runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        if "--moe-cache-mib" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "allocation failed")
        return fake(cmd, timeout)

    report = _simulate_sweeps(
        tmp_path,
        ("moe_cache",),
        {"n_cpu_moe": 36, "ctx_size": 8192, "lazy_mode": "on"},
        runner=runner,
    )
    assert report.baseline_score > 0
    assert report.stages[0].trials[1].error == "allocation failed"
    assert not report.verified
    assert report.changed_settings == {}


def test_parse_fixed_params_rejects_non_positive_and_formats_concise_errors() -> None:
    for bad in ("ctx_size=0", "threads=-2", "batch_size=0", "repack=typo", "poll=999"):
        with pytest.raises(ValueError) as exc_info:
            parse_fixed_params([bad])
        assert "\n" not in str(exc_info.value)


def test_kv_sweep_handles_flash_attn_auto_and_reports_off_error(tmp_path: Path) -> None:
    report = _simulate_sweeps(
        tmp_path,
        ("kv",),
        {"flash_attn": "auto", "cache_type_k": "f16", "cache_type_v": "f16", "ctx_size": 8192},
    )
    assert report.verified
    assert report.completed_groups == ("kv",)
    assert report.changed_settings["cache_type_k"] == "q8_0"
    assert report.changed_settings["cache_type_v"] == "q8_0"
    assert not any("missing baseline" in note for note in report.notes)

    def fail_off(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, "", "fa=off unsupported")

    failed = _simulate_sweeps(
        tmp_path,
        ("kv",),
        {"flash_attn": "off", "cache_type_k": "f16", "cache_type_v": "f16"},
        runner=fail_off,
        locked={"flash_attn", "cache_type_v"},
    )
    assert not failed.verified
    assert any("fa=off unsupported" in note for note in failed.notes)


def test_affinity_sweep_avoids_invalid_pairs_and_preserves_split_threads_pp(
    tmp_path: Path,
) -> None:
    fake = _fake_bench_runner_factory()
    aff_pairs: list[tuple[str, str]] = []

    def runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        if "-C" in cmd and "--cpu-strict" in cmd:
            mask = cmd[cmd.index("-C") + 1]
            strict = cmd[cmd.index("--cpu-strict") + 1]
            assert "," not in mask and "," not in strict
            assert not (mask == "0x0" and strict == "1")
            assert not (mask != "0x0" and strict == "0")
            aff_pairs.append((mask, strict))
        return fake(cmd, timeout)

    # threads=12, threads_batch=12 locked so max(eff_t, eff_tb) <= 12 enables both affinity modes.
    report = _simulate_sweeps(
        tmp_path,
        ("threads",),
        {"threads": 10, "threads_batch": 10, "poll": 50},
        runner=runner,
        locked={"threads", "threads_batch"},
    )
    assert report.verified
    assert ("0xfff", "1") in aff_pairs and ("0x0", "0") in aff_pairs
    assert report.changed_settings["cpu_strict"] == 0
    assert report.changed_settings["poll"] == 0

    # When threads != threads_batch (10 vs 18), stage winner_pp_tps must preserve the 18-thread pp.
    split_report = _simulate_sweeps(
        tmp_path,
        ("threads",),
        {"threads": 12, "threads_batch": 12, "poll": 50},
    )
    threads_stage = split_report.stages[0]
    assert split_report.recommended_settings["threads"] == 10
    assert split_report.recommended_settings["threads_batch"] == 18
    assert threads_stage.winner_pp_tps > 690.0


def test_bench_gates_optional_flags_on_bench_flags(tmp_path: Path) -> None:
    cmd = build_llama_bench_command(
        "llama-bench",
        tmp_path / "model.gguf",
        _moe_profile(),
        _rtx_3080_host(),
        {
            "fit_target": "1024",
            "fit_ctx": 8192,
            "override_tensor": ["per_layer_token_embd=CPU"],
            "n_cpu_moe": 20,
        },
        bench_flags={"-m", "-b", "-ub", "-t", "-fa", "-ctk", "-ctv"},
    )
    for absent in ("-fitt", "-fitc", "-ncmoe", "-C", "--cpu-strict", "--poll", "-ot", "-lm"):
        assert absent not in cmd


def test_verify_skips_final_on_baseline_fail_and_fails_fast_without_completion(
    tmp_path: Path,
) -> None:
    fake = _fake_bench_runner_factory()
    verify_calls = 0

    def runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        nonlocal verify_calls
        if "," not in cmd[cmd.index("-ub") + 1]:
            verify_calls += 1
            return subprocess.CompletedProcess(cmd, 1, "", "baseline OOM")
        return fake(cmd, timeout)

    report = benchmark_model_settings(
        model_name="dense",
        model_path=tmp_path / "dense.gguf",
        profile=GGUFModelProfile(ModelMetadata(context_length=32768, block_count=32), 4 * GIB),
        hw=_rtx_3080_host(),
        caps=_full_caps(),
        workload="auto",
        baseline_settings={"batch_size": 2048, "ubatch_size": 512, "n_gpu_layers": -1},
        llama_bench_bin="llama-bench",
        groups=("batch",),
        runner=runner,
    )
    assert not report.verified
    assert verify_calls == 1
    assert report.changed_settings == {}

    # Fail fast when cached MoE verification requires llama-completion but binary is missing.
    calls = 0

    def should_not_run(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(cmd, 0, "", "")

    missing_comp = benchmark_model_settings(
        model_name="moe",
        model_path=tmp_path / "moe.gguf",
        profile=_moe_profile(),
        hw=_rtx_3080_host(),
        caps=_full_caps(),
        workload="auto",
        baseline_settings={"cpu_moe": True, "moe_cache_mib": 3584},
        llama_bench_bin="llama-bench",
        llama_completion_bin=None,
        groups=("batch",),
        runner=should_not_run,
    )
    assert not missing_comp.verified
    assert calls == 0
    assert any("llama-completion binary not found" in note for note in missing_comp.notes)


def test_load_sweep_matches_auto_as_mmap_and_moe_cache_skips_redundant_mmap(
    tmp_path: Path,
) -> None:
    fake = _fake_bench_runner_factory()
    comp_load_modes: list[str] = []

    def runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        res = fake(cmd, timeout)
        if Path(cmd[0]).name == "llama-bench":
            # Simulate llama-bench resolving -lm auto to "mmap" in JSONL output.
            replaced = res.stdout.replace('"load_mode": "auto"', '"load_mode": "mmap"')
            return subprocess.CompletedProcess(cmd, res.returncode, replaced, res.stderr)
        if "--load-mode" in cmd:
            comp_load_modes.append(cmd[cmd.index("--load-mode") + 1])
        else:
            comp_load_modes.append("auto")
        return res

    report = benchmark_model_settings(
        model_name="moe",
        model_path=tmp_path / "moe.gguf",
        profile=_moe_profile(),
        hw=_rtx_3080_host(),
        caps=_full_caps(),
        workload="auto",
        baseline_settings={
            "cpu_moe": True,
            "moe_cache_mib": 3584,
            "ctx_size": 8192,
            "lazy_mode": "on",
        },
        llama_bench_bin="llama-bench",
        llama_completion_bin="llama-completion",
        groups=("load", "moe_cache"),
        available_ram_bytes=48 * GIB,
        runner=runner,
    )
    assert report.verified
    assert "load" in report.completed_groups
    assert report.changed_settings["load_mode"] == "none"

    # When baseline load_mode is unset/auto and "none"/"dio" don't fit, moe_cache should not
    # redundantly re-test "mmap".
    comp_load_modes.clear()
    benchmark_model_settings(
        model_name="moe",
        model_path=tmp_path / "moe.gguf",
        profile=_moe_profile(),
        hw=_rtx_3080_host(),
        caps=_full_caps(),
        workload="auto",
        baseline_settings={
            "cpu_moe": True,
            "moe_cache_mib": 3584,
            "ctx_size": 8192,
            "lazy_mode": "on",
        },
        llama_bench_bin="llama-bench",
        llama_completion_bin="llama-completion",
        groups=("load", "moe_cache"),
        available_ram_bytes=8 * GIB,
        runner=runner,
    )
    assert "mmap" not in comp_load_modes


def test_cli_bench_flags_fit_conflict_bare_fix_unset_and_all_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    model_dir = models_dir / "moe-fit"
    model_dir.mkdir(parents=True)
    primary = model_dir / "moe-fit.gguf"
    primary.write_bytes(b"GGUF")
    save_model_config(primary, ModelConfig(fit="on", fit_target="1024", fit_ctx=8192))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for exe_name in ("llama-server", "llama-bench", "llama-completion"):
        exe = bin_dir / exe_name
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)

    cfg_path = tmp_path / "config.toml"
    write_default_config(cfg_path)
    set_config_value("models_dir", str(models_dir), cfg_path)
    set_config_value("llama_server_bin", str(bin_dir / "llama-server"), cfg_path)

    monkeypatch.setattr("drove.cli.doctor.detect_hardware", lambda _bin="": _rtx_3080_host())
    monkeypatch.setattr("drove.cli.doctor.inspect_gguf_model", lambda *_a, **_kw: _moe_profile())
    monkeypatch.setattr("drove.cli.doctor.detect_llama_capabilities", lambda _bin="": _full_caps())

    runner = CliRunner()
    # --bench-prompt without MODEL or --all must error instead of being silently ignored.
    no_model = runner.invoke(app, ["-c", str(cfg_path), "tune", "--bench-prompt", "512"])
    assert no_model.exit_code == 1
    assert "requires a MODEL or --all" in no_model.output

    # Bare --fix on an unset key keeps it unset rather than writing heuristic value.
    unset_fix = runner.invoke(
        app, ["-c", str(cfg_path), "tune", "moe-fit", "--fix", "ctx_size", "--apply"]
    )
    assert unset_fix.exit_code == 0, unset_fix.output
    assert load_model_config(primary).ctx_size is None
    assert "keeping it unset" in unset_fix.output

    # Reset sidecar to fit="on" before verifying that empirical MoE offload clears fit flags,
    # and verify --bench-prompt / --bench-timeout enable benchmarking without requiring --bench.
    save_model_config(primary, ModelConfig(fit="on", fit_target="1024", fit_ctx=8192))
    import drove.bench as bench_mod

    seen_kwargs: dict[str, Any] = {}
    orig_bench = bench_mod.benchmark_model_settings

    def moe_winning_bench(**kwargs: Any) -> BenchReport:
        seen_kwargs.update(kwargs)
        fake = _fake_bench_runner_factory()

        def moe_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
            if Path(cmd[0]).name == "llama-completion" and "--n-cpu-moe" in cmd:
                out = (
                    "llama_perf_context_print: prompt eval time = 100.00 ms / 260 tokens "
                    "(0.38 ms per token, 2000.00 tokens per second)\n"
                    "llama_perf_context_print:        eval time = 1000.00 ms / 128 runs   "
                    "(7.81 ms per token, 120.00 tokens per second)\n"
                )
                return subprocess.CompletedProcess(cmd, 0, out, "")
            res = fake(cmd, timeout)
            if Path(cmd[0]).name == "llama-bench" and "-ncmoe" in cmd:
                lines = []
                for line in res.stdout.splitlines():
                    row = json.loads(line)
                    if 0 < int(row.get("n_cpu_moe", 0)) < 40:
                        row["avg_ts"] = row["avg_ts"] * 1.5
                    lines.append(json.dumps(row))
                return subprocess.CompletedProcess(cmd, 0, "\n".join(lines) + "\n", "")
            return res

        return orig_bench(**kwargs, runner=moe_runner)

    monkeypatch.setattr("drove.cli.doctor.benchmark_model_settings", moe_winning_bench)
    report_path = tmp_path / "all-report.json"
    res = runner.invoke(
        app,
        [
            "-c",
            str(cfg_path),
            "tune",
            "--all",
            "--bench-vars",
            "moe",
            "--bench-prompt",
            "512",
            "--bench-timeout",
            "900",
            "--bench-output",
            str(report_path),
            "--apply",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen_kwargs["n_prompt"] == 512
    assert seen_kwargs["timeout_seconds"] == 900.0
    saved = load_model_config(primary)
    assert saved.n_cpu_moe is not None and 0 < saved.n_cpu_moe < 40
    assert saved.fit is None
    assert saved.fit_target is None
    assert saved.fit_ctx is None
    all_payload = json.loads(report_path.read_text())
    assert "models" in all_payload and len(all_payload["models"]) == 1
