"""Tests for per-model config."""

from __future__ import annotations

from pathlib import Path

import pytest

from drove.model_config import (
    ModelConfig,
    load_model_config,
    save_model_config,
    set_global_model_config_key,
    set_model_config_key,
)


def fake_model(tmp_path: Path, name: str = "mymodel") -> Path:
    model_dir = tmp_path / name
    model_dir.mkdir(parents=True, exist_ok=True)
    p = model_dir / f"{name}.gguf"
    p.write_bytes(b"")  # empty placeholder
    return p


def test_defaults_when_no_sidecar(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    cfg = load_model_config(model)
    assert cfg.ctx_size is None
    assert cfg.n_gpu_layers is None


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    cfg = ModelConfig(ctx_size=4096, n_gpu_layers=32, flash_attn="on")
    save_model_config(model, cfg)

    loaded = load_model_config(model)
    assert loaded.ctx_size == 4096
    assert loaded.n_gpu_layers == 32
    assert loaded.flash_attn == "on"


def test_to_llama_args(tmp_path: Path) -> None:
    cfg = ModelConfig(ctx_size=8192, n_gpu_layers=-1, flash_attn="on", temp=0.7)
    args = cfg.to_llama_args()
    assert "--ctx-size" in args
    assert "8192" in args
    assert "--flash-attn" in args
    assert "on" in args
    assert "--temp" in args
    assert "0.7" in args


def test_set_model_config_key_int(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    updated = set_model_config_key(model, "ctx_size", "8192")
    assert updated.ctx_size == 8192
    assert load_model_config(model).ctx_size == 8192


def test_set_model_config_key_bool(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    updated = set_model_config_key(model, "flash_attn", "on")
    assert updated.flash_attn == "on"


def test_set_model_config_key_invalid(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    with pytest.raises(ValueError, match="Unknown config key"):
        set_model_config_key(model, "nonexistent_key", "value")


def test_drove_only_fields_excluded_from_llama_args(tmp_path: Path) -> None:
    cfg = ModelConfig(
        backend="asr",
        asr_model="nemo-parakeet-tdt-0.6b-v3",
        asr_quantization="int8",
        ctx_size=4096,
    )
    args = cfg.to_llama_args()
    assert "--backend" not in args
    assert "--asr-model" not in args
    assert "--asr-quantization" not in args
    assert "--ctx-size" in args


def test_set_model_config_key_accepts_asr_fields(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    updated = set_model_config_key(model, "asr_model", "nemo-parakeet-tdt-0.6b-v3")
    assert updated.asr_model == "nemo-parakeet-tdt-0.6b-v3"
    assert load_model_config(model).asr_model == "nemo-parakeet-tdt-0.6b-v3"


def test_set_model_config_key_rejects_malformed_asr_model(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    with pytest.raises(ValueError, match="Invalid value for 'asr_model'"):
        set_model_config_key(model, "asr_model", "bad value; rm -rf /")
    assert load_model_config(model).asr_model is None


def test_set_model_config_key_rejects_malformed_asr_quantization(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    with pytest.raises(ValueError, match="Invalid value for 'asr_quantization'"):
        set_model_config_key(model, "asr_quantization", "int8 --extra-flag")
    assert load_model_config(model).asr_quantization is None


def test_set_model_config_key_accepts_valid_asr_quantization(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    updated = set_model_config_key(model, "asr_quantization", "int8")
    assert updated.asr_quantization == "int8"


def test_set_model_config_key_rejects_unknown_backend(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    with pytest.raises(ValueError, match="Unknown backend"):
        set_model_config_key(model, "backend", "whisper")
    assert load_model_config(model).backend is None


def test_set_model_config_key_accepts_valid_backend(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    updated = set_model_config_key(model, "backend", "asr")
    assert updated.backend == "asr"


# ── llama-server argument mapping ─────────────────────────────────────────────


def test_prompt_cache_flags_map_to_llama_args() -> None:
    args = ModelConfig(cache_reuse=256, cache_ram=16384, ctx_checkpoints=8).to_llama_args()
    assert "--cache-reuse" in args
    assert args[args.index("--cache-reuse") + 1] == "256"
    assert args[args.index("--cache-ram") + 1] == "16384"
    assert args[args.index("--ctx-checkpoints") + 1] == "8"


def test_negatable_bools_emit_the_no_variant_when_false() -> None:
    args = ModelConfig(cache_prompt=False, context_shift=False).to_llama_args()
    assert "--no-cache-prompt" in args
    assert "--no-context-shift" in args
    assert "--cache-prompt" not in args


def test_negatable_bools_emit_the_plain_flag_when_true() -> None:
    args = ModelConfig(cache_prompt=True, context_shift=True).to_llama_args()
    assert args.count("--cache-prompt") == 1
    assert args.count("--context-shift") == 1
    assert not any(a.startswith("--no-") for a in args)


def test_plain_bool_is_omitted_when_false() -> None:
    assert ModelConfig(swa_full=False).to_llama_args() == []
    assert ModelConfig(swa_full=True).to_llama_args() == ["--swa-full"]


def test_n_parallel_uses_the_parallel_flag() -> None:
    """llama-server rejects --n-parallel outright, so the key must be remapped."""
    args = ModelConfig(n_parallel=4).to_llama_args()
    assert args == ["--parallel", "4"]


def test_extra_args_are_appended_last() -> None:
    args = ModelConfig(ctx_size=4096, extra_args=["--cache-reuse", "512"]).to_llama_args()
    assert args[:2] == ["--ctx-size", "4096"]
    assert args[-2:] == ["--cache-reuse", "512"]


def test_extra_args_is_never_emitted_as_a_flag() -> None:
    assert "--extra-args" not in ModelConfig(extra_args=["--verbose"]).to_llama_args()


def test_set_extra_args_splits_shell_style(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    cfg = set_model_config_key(model, "extra_args", "--lora /models/a.gguf")
    assert cfg.extra_args == ["--lora", "/models/a.gguf"]
    assert load_model_config(model).extra_args == ["--lora", "/models/a.gguf"]


def test_set_int_and_bool_cache_keys(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    assert set_model_config_key(model, "cache_reuse", "256").cache_reuse == 256
    assert set_model_config_key(model, "cache_prompt", "false").cache_prompt is False


# ── Speculative decoding validation ──────────────────────────────────────────


def test_draft_simple_needs_a_draft_model() -> None:
    with pytest.raises(ValueError, match="draft-simple needs a draft model"):
        ModelConfig(spec_type="draft-simple").validate_speculative("llama")
    with pytest.raises(ValueError, match="draft-simple needs a draft model"):
        ModelConfig(spec_type="draft-simple").validate_speculative("mlx")
    assert (
        ModelConfig(spec_type="draft-simple", model_draft="small").validate_speculative("llama")
        == []
    )


def test_mlx_ignores_ngram_settings_only() -> None:
    ngram = ModelConfig(spec_type="ngram-simple", spec_ngram_size_n=4, spec_ngram_size_m=8)
    assert ngram.validate_speculative("llama") == []
    assert ngram.validate_speculative("mlx") == [
        "spec_type",
        "spec_ngram_size_n",
        "spec_ngram_size_m",
    ]
    assert ModelConfig(spec_type="none").validate_speculative("mlx") == []
    assert ModelConfig(model_draft="small", draft_max=6).validate_speculative("mlx") == []
    assert ModelConfig(spec_type="draft-mtp").validate_speculative("mlx") == ["spec_type"]
    assert ModelConfig(spec_type="draft-mtp,ngram-mod").validate_speculative("mlx") == ["spec_type"]


def test_draft_mtp_and_chained_spec_type(tmp_path: Path) -> None:
    mtp = ModelConfig(spec_type="draft-mtp", draft_max=2)
    assert mtp.validate_speculative("llama") == []
    assert mtp.to_llama_args() == ["--spec-draft-n-max", "2", "--spec-type", "draft-mtp"]

    chained = ModelConfig(
        spec_type="draft-mtp, ngram-mod",
        draft_max=2,
        draft_min=1,
        spec_ngram_size_n=12,
    )
    assert chained.spec_type == "draft-mtp,ngram-mod"
    assert chained.validate_speculative("llama") == []
    args = chained.to_llama_args()
    assert args[args.index("--spec-type") + 1] == "draft-mtp,ngram-mod"
    assert args[args.index("--spec-draft-n-max") + 1] == "2"
    assert args[args.index("--spec-draft-n-min") + 1] == "1"
    assert args[args.index("--spec-ngram-mod-n-match") + 1] == "12"

    chained_simple = ModelConfig(
        spec_type="draft-mtp,ngram-simple",
        spec_ngram_size_n=8,
        spec_ngram_size_m=32,
    )
    args = chained_simple.to_llama_args()
    assert args[args.index("--spec-type") + 1] == "draft-mtp,ngram-simple"
    assert args[args.index("--spec-ngram-simple-size-n") + 1] == "8"
    assert args[args.index("--spec-ngram-simple-size-m") + 1] == "32"

    # Chaining multiple n-gram types is valid without ambiguous size overrides
    multi_ngram = ModelConfig(spec_type="ngram-simple,ngram-mod")
    assert multi_ngram.to_llama_args() == ["--spec-type", "ngram-simple,ngram-mod"]

    # CLI setter normalizes and persists chained spec_type
    model = fake_model(tmp_path)
    saved = set_model_config_key(model, "spec_type", "draft-mtp, ngram-mod")
    assert saved.spec_type == "draft-mtp,ngram-mod"
    assert load_model_config(model).spec_type == "draft-mtp,ngram-mod"


def test_chained_spec_type_validation_errors() -> None:
    for bad in ("", "draft-mtp,", ",ngram-mod", "draft-mtp,,ngram-mod"):
        with pytest.raises(ValueError, match="empty"):
            ModelConfig(spec_type=bad)

    with pytest.raises(ValueError, match="Unknown spec_type"):
        ModelConfig(spec_type="draft-mtp,bogus")

    with pytest.raises(ValueError, match="Duplicate"):
        ModelConfig(spec_type="draft-mtp,draft-mtp")

    with pytest.raises(ValueError, match="none"):
        ModelConfig(spec_type="none,draft-mtp")

    with pytest.raises(ValueError, match="draft-simple needs a draft model"):
        ModelConfig(spec_type="draft-simple,ngram-mod").validate_speculative("llama")

    with pytest.raises(ValueError, match="multiple n-gram spec_types"):
        ModelConfig(spec_type="ngram-simple,ngram-mod", spec_ngram_size_n=8).to_llama_args()


@pytest.mark.parametrize(
    "spec_type",
    [
        "draft-eagle3",
        "draft-dflash",
        "draft-dflash2",
        "draft-dspark",
        "draft-lilicorr",
        "draft-mtp,draft-eagle3",
    ],
)
def test_separate_drafter_spec_types_need_model_draft(spec_type: str) -> None:
    # llama-server starts these with no speculative decoding (and no error) when
    # no -md draft GGUF is given, so drove must refuse them before eviction.
    drafter = spec_type.split(",")[-1]
    with pytest.raises(ValueError, match=f"spec_type {drafter} needs a draft model"):
        ModelConfig(spec_type=spec_type).validate_speculative("llama")
    cfg = ModelConfig(spec_type=spec_type, model_draft="drafter")
    assert cfg.validate_speculative("llama") == []
    assert cfg.to_llama_args()[-2:] == ["--spec-type", spec_type]


def test_embedded_mtp_needs_no_model_draft() -> None:
    assert ModelConfig(spec_type="draft-mtp,ngram-cache").validate_speculative("llama") == []


def test_dflash_family_types_cannot_be_chained() -> None:
    with pytest.raises(ValueError, match="draft-dflash and draft-dspark cannot be combined"):
        ModelConfig(spec_type="draft-dflash,draft-dspark")
    # The exclusive family still chains with other types.
    assert ModelConfig(spec_type="draft-dflash,ngram-mod").spec_type == "draft-dflash,ngram-mod"


def test_model_free_ngram_chain_routes_draft_limits_to_ngram_mod() -> None:
    args = ModelConfig(spec_type="ngram-cache,ngram-mod", draft_min=4, draft_max=8).to_llama_args()
    assert args[args.index("--spec-ngram-mod-n-min") + 1] == "4"
    assert args[args.index("--spec-ngram-mod-n-max") + 1] == "8"
    assert not any(a.startswith("--spec-draft-n") for a in args)
    # A draft type or a draft model takes the limits back to --spec-draft-n-*.
    mtp = ModelConfig(spec_type="draft-mtp,ngram-mod", draft_max=2).to_llama_args()
    assert mtp[:2] == ["--spec-draft-n-max", "2"]
    drafted = ModelConfig(spec_type="ngram-cache,ngram-mod", model_draft="d", draft_max=2)
    assert "--spec-draft-n-max" in drafted.to_llama_args()


def test_mlx_ignores_separate_drafter_types_other_than_draft_simple() -> None:
    assert ModelConfig(spec_type="draft-eagle3", model_draft="d").mlx_ignored_keys() == [
        "spec_type"
    ]


# ── MoE, PLE/Engram, and memory-fit flags ────────────────────────────────────


def test_moe_ple_and_fit_flags_map_to_llama_args() -> None:
    cfg = ModelConfig(
        load_mode="mmap",
        lazy_mode="on",
        cpu_moe=True,
        n_cpu_moe=24,
        moe_cache_mib=3072,
        moe_cache_cpu_share=0.5,
        override_tensor=["per_layer_token_embd=CPU", ".ffn_.*_exps.=CPU"],
        fit="off",
        fit_target="1024",
        fit_ctx=8192,
        ple=["engram-Q8_0.gguf"],
    )
    args = cfg.to_llama_args()
    assert args == [
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "on",
        "--cpu-moe",
        "--n-cpu-moe",
        "24",
        "--moe-cache-mib",
        "3072",
        "--moe-cache-cpu-share",
        "0.5",
        "--override-tensor",
        "per_layer_token_embd=CPU",
        "--override-tensor",
        ".ffn_.*_exps.=CPU",
        "--fit",
        "off",
        "--fit-target",
        "1024",
        "--fit-ctx",
        "8192",
        "--ple",
        "engram-Q8_0.gguf",
    ]


def test_moe_and_fit_coercions_and_cli_validation(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    assert set_model_config_key(model, "lazy_mode", "on").lazy_mode == "on"
    assert set_model_config_key(model, "cpu_moe", "true").cpu_moe is True
    assert set_model_config_key(model, "moe_cache_mib", "2048").moe_cache_mib == 2048
    assert set_model_config_key(model, "moe_cache_cpu_share", "0.5").moe_cache_cpu_share == 0.5
    assert set_model_config_key(model, "fit", "false").fit == "off"
    assert set_model_config_key(
        model, "override_tensor", r"blk\.\d+\.ffn_.*_exps=CPU"
    ).override_tensor == [r"blk\.\d+\.ffn_.*_exps=CPU"]
    assert set_model_config_key(model, "ple", "/my models/engram.gguf").ple == [
        "/my models/engram.gguf"
    ]

    with pytest.raises(ValueError):
        set_model_config_key(model, "lazy_mode", "bogus")
    with pytest.raises(ValueError):
        set_model_config_key(model, "moe_cache_cpu_share", "1.5")
    with pytest.raises(ValueError):
        set_model_config_key(model, "moe_cache_mib", "-1")

    # Single string values in TOML coerce cleanly to single-item lists
    cfg = ModelConfig.model_validate({"ple": "engram.gguf", "override_tensor": "a=CPU"})
    assert cfg.ple == ["engram.gguf"]
    assert cfg.override_tensor == ["a=CPU"]


def test_list_config_keys_accept_several_comma_separated_entries(tmp_path: Path) -> None:
    model = fake_model(tmp_path)
    assert set_model_config_key(model, "ple", "a.gguf, /my models/b.gguf").ple == [
        "a.gguf",
        "/my models/b.gguf",
    ]
    cfg = set_model_config_key(
        model, "override_tensor", r"blk\.0\.ffn=CPU,per_layer_token_embd=CPU"
    )
    assert cfg.override_tensor == [r"blk\.0\.ffn=CPU", "per_layer_token_embd=CPU"]
    args = cfg.to_llama_args()
    assert args.count("--override-tensor") == 2
    assert args.count("--ple") == 2


def test_layered_drops_ngram_sizes_of_a_superseded_spec_type() -> None:
    global_cfg = ModelConfig(spec_type="ngram-mod", spec_ngram_size_n=12, draft_max=16)

    switched = global_cfg.layered({"spec_type": "ngram-cache"})
    assert switched.spec_type == "ngram-cache"
    assert switched.spec_ngram_size_n is None
    assert switched.draft_max == 16  # not tied to one n-gram algorithm
    args = switched.to_llama_args()
    assert args[args.index("--spec-type") + 1] == "ngram-cache"
    assert not any(a.startswith("--spec-ngram") for a in args)

    disabled = global_cfg.layered({"spec_type": "none"})
    assert disabled.spec_ngram_size_n is None
    disabled.to_llama_args()

    # The same spec_type, or sizes set alongside the new one, still apply.
    assert global_cfg.layered({"spec_type": "ngram-mod"}).spec_ngram_size_n == 12
    assert global_cfg.layered({"ctx_size": 4096}).spec_ngram_size_n == 12
    own = global_cfg.layered({"spec_type": "ngram-simple", "spec_ngram_size_n": 8})
    assert own.spec_ngram_size_n == 8

    # A size set without a spec_type is a default for the type a higher layer picks.
    size_only = ModelConfig(spec_ngram_size_n=12).layered({"spec_type": "ngram-mod"})
    assert size_only.spec_ngram_size_n == 12


def test_ngram_size_set_with_an_incompatible_spec_type_still_fails() -> None:
    with pytest.raises(ValueError, match="spec_ngram_size_n requires"):
        ModelConfig(spec_type="ngram-cache", spec_ngram_size_n=12).to_llama_args()


def test_flash_attn_values_are_normalized_and_validated(tmp_path: Path) -> None:
    assert ModelConfig(flash_attn="true").flash_attn == "on"
    assert ModelConfig(flash_attn="False").flash_attn == "off"
    assert ModelConfig(flash_attn="auto").flash_attn == "auto"

    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")

    # A bad value already on disk still loads (so it can be unset), but is refused
    # before llama-server is launched.
    model.with_suffix(".toml").write_text('flash_attn = "none"\n')
    loaded = load_model_config(model)
    assert loaded.flash_attn == "none"
    with pytest.raises(ValueError, match="Invalid flash_attn 'none'"):
        loaded.to_llama_args()

    assert set_model_config_key(model, "flash_attn", "yes").flash_attn == "on"
    with pytest.raises(ValueError, match="Invalid flash_attn 'none'"):
        set_model_config_key(model, "flash_attn", "none")
    with pytest.raises(ValueError, match="Invalid flash_attn"):
        set_global_model_config_key(tmp_path, "flash_attn", "none")
