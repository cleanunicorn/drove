"""Tests for the large-context planner behind ``drove models tune``."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from drove.cli.main import app
from drove.gguf import ModelMetadata
from drove.model_config import load_model_config
from drove.tuning import (
    GIB,
    MIB,
    TuneError,
    attention_layers,
    is_upper_bound,
    kv_cache_bytes,
    parse_tokens,
    plan_model,
)
from tests.gguf_helpers import kv_string, kv_uint32, write_gguf

# Header values of two real models, with the KV cache sizes llama-server
# (build 12825) logged for them: "llama_kv_cache: size = … MiB".
QWEN35 = ModelMetadata(
    architecture="qwen35",
    context_length=262144,
    block_count=65,
    embedding_length=5120,
    head_count=24,
    head_count_kv=4,
    key_length=256,
    value_length=256,
    full_attention_interval=4,
    nextn_predict_layers=1,
)
QWEN3MOE = ModelMetadata(
    architecture="qwen3moe",
    context_length=262144,
    block_count=48,
    embedding_length=2048,
    head_count=32,
    head_count_kv=4,
    key_length=128,
    value_length=128,
)
# Sliding-window models, started with --swa-full as drove starts them. E4B
# shares 18 of its 42 blocks' caches; 12B gives each layer its own KV heads.
GEMMA4_E4B = ModelMetadata(
    architecture="gemma4",
    context_length=131072,
    block_count=42,
    head_count_kv=2,
    key_length=512,
    value_length=512,
    sliding_window=512,
    shared_kv_layers=18,
    key_length_swa=256,
    value_length_swa=256,
    sliding_window_pattern=(True, True, True, True, True, False) * 7,
)
GEMMA4_12B = ModelMetadata(
    architecture="gemma4",
    context_length=131072,
    block_count=48,
    head_count_kv_layers=(8, 8, 8, 8, 8, 1) * 8,
    key_length=512,
    value_length=512,
    sliding_window=1024,
    shared_kv_layers=0,
    key_length_swa=256,
    value_length_swa=256,
    sliding_window_pattern=(True, True, True, True, True, False) * 8,
)


@pytest.mark.parametrize(
    ("meta", "ctx", "kv_type", "logged_mib"),
    [
        (QWEN35, 8192, "f16", 512),
        (QWEN35, 32768, "f16", 2048),
        (QWEN35, 32768, "q8_0", 1088),
        (QWEN3MOE, 8192, "f16", 768),
        (QWEN3MOE, 32768, "q8_0", 1632),
        (GEMMA4_E4B, 32768, "f16", 512 + 1280),  # 4 full layers + 20 windowed
        (GEMMA4_12B, 32768, "f16", 512 + 10240),  # 8 full layers + 40 windowed
    ],
)
def test_kv_cache_size_matches_what_llama_server_allocates(
    meta: ModelMetadata, ctx: int, kv_type: str, logged_mib: int
) -> None:
    assert kv_cache_bytes(meta, ctx, kv_type) == logged_mib * MIB


def test_hybrid_model_caches_only_its_attention_blocks() -> None:
    assert attention_layers(QWEN35) == 16
    assert attention_layers(QWEN3MOE) == 48


def test_sliding_window_model_without_a_layout_is_an_upper_bound() -> None:
    from dataclasses import replace

    unlisted = replace(GEMMA4_E4B, sliding_window_pattern=None)

    assert not is_upper_bound(GEMMA4_E4B)
    assert not is_upper_bound(QWEN35)
    assert is_upper_bound(unlisted)
    assert (kv_cache_bytes(unlisted, 32768) or 0) > (kv_cache_bytes(GEMMA4_E4B, 32768) or 0)
    plan = plan_model(unlisted, weights_bytes=5 * GIB, memory_bytes=128 * GIB)
    assert "upper bound" in plan.notes[0]


def test_too_few_per_layer_head_counts_are_not_guessed() -> None:
    from dataclasses import replace

    assert kv_cache_bytes(replace(GEMMA4_12B, head_count_kv_layers=(8, 1)), 8192) is None


def test_head_width_falls_back_to_embedding_over_heads() -> None:
    meta = ModelMetadata(block_count=2, embedding_length=64, head_count=8, head_count_kv=2)
    # 2 layers × 2 KV heads × (8 + 8) elements × 2 bytes × 10 tokens
    assert kv_cache_bytes(meta, 10) == 2 * 2 * 16 * 2 * 10


def test_unknown_shape_is_not_guessed() -> None:
    assert kv_cache_bytes(ModelMetadata(block_count=48), 8192) is None
    with pytest.raises(TuneError, match="attention layers"):
        plan_model(ModelMetadata(context_length=8192), weights_bytes=1, memory_bytes=GIB)


@pytest.mark.parametrize(
    ("text", "tokens"), [("262144", 262144), ("256k", 262144), ("1M", 1048576), ("8_192", 8192)]
)
def test_parse_tokens(text: str, tokens: int) -> None:
    assert parse_tokens(text) == tokens


@pytest.mark.parametrize("text", ["", "big", "0", "-4k", "256kb"])
def test_parse_tokens_rejects_invalid_sizes(text: str) -> None:
    with pytest.raises(ValueError):
        parse_tokens(text)


def test_full_context_plan_on_128_gb() -> None:
    plan = plan_model(QWEN35, weights_bytes=16 * GIB, memory_bytes=128 * 1000**3, ctx=262144)

    assert plan.fits
    assert plan.kv_type == "f16"
    assert plan.kv_bytes == 16 * GIB
    # Two full-context conversations with checkpoint headroom: llama-server's
    # 8 GiB default holds none.
    assert plan.settings == {
        "ctx_size": 262144,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "cache_ram": 48 * 1024,
    }
    assert plan.cached_conversations == 2
    assert plan.notes == ()


def test_context_defaults_to_and_is_capped_at_the_training_context() -> None:
    default = plan_model(QWEN35, weights_bytes=16 * GIB, memory_bytes=128 * GIB)
    capped = plan_model(QWEN35, weights_bytes=16 * GIB, memory_bytes=128 * GIB, ctx=1_000_000)

    assert default.ctx == capped.ctx == 262144
    assert default.notes == ()
    assert "trained for 262,144" in capped.notes[0]


def test_kv_cache_is_quantized_only_when_f16_does_not_fit() -> None:
    # 48 GiB usable: 16 weights + 24 KV (f16) + 2 reserve fits; 20 weights does not.
    fits = plan_model(QWEN3MOE, weights_bytes=16 * GIB, memory_bytes=64 * GIB)
    tight = plan_model(QWEN3MOE, weights_bytes=24 * GIB, memory_bytes=64 * GIB)

    assert (fits.kv_type, fits.fits) == ("f16", True)
    assert (tight.kv_type, tight.fits) == ("q8_0", True)
    assert tight.settings["cache_type_k"] == tight.settings["cache_type_v"] == "q8_0"
    assert "weights are left as they are" in tight.notes[0]


def test_misfit_names_the_largest_context_and_never_smaller_weights() -> None:
    plan = plan_model(QWEN3MOE, weights_bytes=18 * GIB, memory_bytes=32 * GIB)

    assert not plan.fits
    text = " ".join(plan.notes)
    # 24 GiB usable − 18 weights − 2 reserve = 4 GiB of q8_0 cache
    assert "largest context that fits is about 82,241 tokens" in text
    assert "quant" not in text.replace("quantized to q8_0", "")


def test_small_machine_keeps_llama_servers_prompt_cache_default() -> None:
    plan = plan_model(QWEN35, weights_bytes=16 * GIB, memory_bytes=48 * GIB)

    assert plan.fits
    assert "cache_ram" not in plan.settings
    assert plan.cache_ram_mib == 8192
    assert "re-processes the prompt" in plan.notes[-1]


def test_usable_fraction_must_be_a_share() -> None:
    with pytest.raises(TuneError, match="fraction"):
        plan_model(QWEN35, weights_bytes=GIB, memory_bytes=64 * GIB, usable_fraction=1.5)


# ── CLI ──────────────────────────────────────────────────────────────────────


def _qwen_gguf(models_dir: Path, name: str = "qwen", ctx: int = 262144) -> Path:
    directory = models_dir / name
    directory.mkdir(parents=True)
    return write_gguf(
        directory / f"{name}.gguf",
        [
            kv_string("general.architecture", "qwen3moe"),
            kv_uint32("qwen3moe.context_length", ctx),
            kv_uint32("qwen3moe.block_count", 48),
            kv_uint32("qwen3moe.attention.head_count_kv", 4),
            kv_uint32("qwen3moe.attention.key_length", 128),
            kv_uint32("qwen3moe.attention.value_length", 128),
            # A vision tower's blocks must not size the text model's cache.
            kv_uint32("clip.vision.block_count", 27),
        ],
    )


def test_tune_prints_the_plan_without_saving(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DROVE_MODELS_DIR", str(tmp_path))
    primary = _qwen_gguf(tmp_path)

    result = CliRunner().invoke(
        app, ["models", "tune", "qwen", "--ctx", "256k", "--memory", "128GiB"]
    )

    assert result.exit_code == 0, result.output
    assert "262,144 tokens" in result.output
    assert "24.0 GiB (f16)" in result.output
    assert "drove models tune qwen --ctx 256k --memory 128GiB --apply" in result.output
    assert not primary.with_suffix(".toml").exists()


def test_tune_apply_saves_settings_and_keeps_other_keys(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DROVE_MODELS_DIR", str(tmp_path))
    primary = _qwen_gguf(tmp_path)
    primary.with_suffix(".toml").write_text(
        'temp = 0.7\nn_parallel = 4\n[download]\nrepo_id = "o/r"\nfiles = ["qwen.gguf"]\n'
    )

    result = CliRunner().invoke(
        app, ["models", "tune", "qwen", "--ctx", "256k", "--memory", "128GiB", "--apply"]
    )

    assert result.exit_code == 0, result.output
    cfg = load_model_config(primary)
    assert (cfg.ctx_size, cfg.cache_reuse, cfg.cache_ram) == (262144, None, 72 * 1024)
    assert (cfg.cache_type_k, cfg.cache_type_v, cfg.temp) == ("f16", "f16", 0.7)
    assert 'repo_id = "o/r"' in primary.with_suffix(".toml").read_text()
    output = " ".join(result.output.split())
    assert "idle_timeout_seconds 0" in output
    assert "one request gets 65,536 of 262,144 tokens" in output  # n_parallel = 4


def test_tune_refuses_to_save_a_plan_that_does_not_fit(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DROVE_MODELS_DIR", str(tmp_path))
    primary = _qwen_gguf(tmp_path)

    result = CliRunner().invoke(app, ["models", "tune", "qwen", "--memory", "8GB", "--apply"])

    assert result.exit_code == 1
    assert "does not fit" in result.output
    assert not primary.with_suffix(".toml").exists()


def test_tune_rejects_models_it_cannot_size(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DROVE_MODELS_DIR", str(tmp_path))
    (tmp_path / "plain").mkdir()
    write_gguf(tmp_path / "plain" / "plain.gguf", [kv_string("general.architecture", "x")])

    result = CliRunner().invoke(app, ["models", "tune", "plain", "--ctx", "8k"])

    assert result.exit_code == 1
    assert "attention layers" in result.output


def test_tune_warns_when_global_settings_divide_the_context(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DROVE_MODELS_DIR", str(tmp_path))
    _qwen_gguf(tmp_path)
    (tmp_path / "_global.toml").write_text('extra_args = ["--parallel", "2"]\n')

    result = CliRunner().invoke(app, ["models", "tune", "qwen", "--memory", "128GiB"])

    assert result.exit_code == 0, result.output
    assert "one request gets 131,072 of 262,144 tokens" in " ".join(result.output.split())


def test_tune_counts_only_the_models_own_weights_and_projector(tmp_path: Path, monkeypatch) -> None:
    import os

    monkeypatch.setenv("DROVE_MODELS_DIR", str(tmp_path))
    primary = _qwen_gguf(tmp_path)
    os.truncate(primary, 2 * 1024**3)  # sparse: no data is written
    for name in ("mmproj-BF16.gguf", "zother-Q8_0.gguf"):  # the second: another quant
        (primary.parent / name).touch()
        os.truncate(primary.parent / name, 1024**3)

    result = CliRunner().invoke(app, ["models", "tune", "qwen", "--memory", "128GiB"])

    assert result.exit_code == 0, result.output
    assert "Weights 3.0 GiB" in " ".join(result.output.split())


def test_tune_warns_when_extra_args_replace_a_planned_setting(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DROVE_MODELS_DIR", str(tmp_path))
    primary = _qwen_gguf(tmp_path)
    primary.with_suffix(".toml").write_text('extra_args = ["-c", "8192", "--cache-ram=0"]\n')

    result = CliRunner().invoke(app, ["models", "tune", "qwen", "--memory", "128GiB"])

    assert "extra_args sets -c, --cache-ram" in " ".join(result.output.split())
