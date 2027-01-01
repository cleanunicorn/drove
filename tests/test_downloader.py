"""Tests for downloader helpers."""

from __future__ import annotations

from drove.downloader import (
    DownloadPlan,
    available_onnx_quants,
    available_quants,
    filter_by_quant,
    filter_onnx_quant,
    is_onnx_files,
    quant_tag,
)


def test_quant_tag_extracts_common_tags() -> None:
    assert quant_tag("model-Q4_K_M.gguf") == "Q4_K_M"
    assert quant_tag("model-IQ3_XXS.gguf") == "IQ3_XXS"
    assert quant_tag("model-BF16.gguf") == "BF16"
    assert quant_tag("model-F16.gguf") == "F16"
    assert quant_tag("model-FP16.gguf") == "FP16"
    assert quant_tag("model-Q8_0.gguf") == "Q8_0"
    assert quant_tag("model-TQ1_0.gguf") == "TQ1_0"
    assert quant_tag("model-MXFP4_MOE.gguf") == "MXFP4_MOE"
    assert quant_tag("Qwen3-30B-A3B-UD-Q4_K_XL.gguf") == "UD-Q4_K_XL"
    assert quant_tag("Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf") == "2.6bpw"
    assert quant_tag("Qwen4-35B-A3B-Ora-3.5BPW-00002-of-00002.gguf") == "3.5bpw"
    assert quant_tag("model-4bpw.gguf") == "4bpw"


def test_quant_tag_returns_none_when_absent() -> None:
    assert quant_tag("plain-model.gguf") is None
    assert quant_tag("Qwen3.8-27B-OQ3.gguf") is None


def test_quant_tag_ignores_model_name_false_positives() -> None:
    assert quant_tag("Falcon-F3-8B-Q8_0.gguf") == "Q8_0"
    assert quant_tag("Model-F16-to-Q4_K_M.gguf") == "Q4_K_M"
    assert quant_tag("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf") == "Q4_K"


def test_available_quants_groups_and_sums_sizes() -> None:
    files = {
        "m-Q4_K_M.gguf": 100,
        "m-Q4_K_M-00001-of-00002.gguf": 50,
        "m-Q8_0.gguf": 200,
        "m-BF16.gguf": 400,
    }
    result = available_quants(files)
    assert result == {"Q4_K_M": 150, "Q8_0": 200, "BF16": 400}


def test_available_quants_groups_sharded_bpw_versions() -> None:
    files = {
        "Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf": 11_868,
        "Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf": 11_520,
        "Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf": 15_474,
        "Qwen4-35B-A3B-Ora-3.5bpw-00002-of-00002.gguf": 11_520,
    }
    assert available_quants(files) == {"2.6bpw": 23_388, "3.5bpw": 26_994}
    assert filter_by_quant(files, "2.6bpw") == {
        "Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf": 11_868,
        "Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf": 11_520,
    }
    assert filter_by_quant(files, "3.5BPW") == {
        "Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf": 15_474,
        "Qwen4-35B-A3B-Ora-3.5bpw-00002-of-00002.gguf": 11_520,
    }


def test_available_quants_distinguishes_ud_and_standard_quants() -> None:
    files = {"m-Q4_K_M.gguf": 100, "m-UD-Q4_K_M.gguf": 120}
    assert available_quants(files) == {"Q4_K_M": 100, "UD-Q4_K_M": 120}
    assert filter_by_quant(files, "Q4_K_M") == {"m-Q4_K_M.gguf": 100}
    assert filter_by_quant(files, "UD-Q4_K_M") == {"m-UD-Q4_K_M.gguf": 120}


def test_available_quants_falls_back_to_distinct_model_stems() -> None:
    sharded_versions = {
        "Model-v1-00001-of-00002.gguf": 100,
        "Model-v1-00002-of-00002.gguf": 150,
        "Model-v2-00001-of-00002.gguf": 200,
        "Model-v2-00002-of-00002.gguf": 250,
    }
    assert available_quants(sharded_versions) == {"v1": 250, "v2": 450}
    assert filter_by_quant(sharded_versions, "V1") == {
        "Model-v1-00001-of-00002.gguf": 100,
        "Model-v1-00002-of-00002.gguf": 150,
    }

    same_quant_versions = {"Model-v1-Q4_K_M.gguf": 100, "Model-v2-Q4_K_M.gguf": 200}
    assert available_quants(same_quant_versions) == {"v1": 100, "v2": 200}
    assert filter_by_quant(same_quant_versions, "v2") == {"Model-v2-Q4_K_M.gguf": 200}

    subdir_versions = {"v1/model.gguf": 100, "v2/model.gguf": 200}
    assert available_quants(subdir_versions) == {"v1": 100, "v2": 200}
    assert filter_by_quant(subdir_versions, "v1") == {"v1/model.gguf": 100}

    decimal_versions = {"model-1.5.gguf": 10, "model-1.8.gguf": 20}
    assert available_quants(decimal_versions) == {"1.5": 10, "1.8": 20}

    prefix_versions = {"Qwen3-8B.gguf": 10, "Qwen3-8B-Instruct.gguf": 20}
    assert available_quants(prefix_versions) == {"Qwen3-8B": 10, "Qwen3-8B-Instruct": 20}

    single_sharded = {
        "model-00001-of-00002.gguf": 100,
        "model-00002-of-00002.gguf": 100,
    }
    assert available_quants(single_sharded) == {}

    mixed_untagged_and_one_tagged = {
        "Model-OQ3-00001-of-00002.gguf": 100,
        "Model-OQ3-00002-of-00002.gguf": 100,
        "Model-OQ4-00001-of-00002.gguf": 200,
        "Model-OQ4-00002-of-00002.gguf": 200,
        "dflash-Model-Q4_K.gguf": 10,
    }
    assert available_quants(mixed_untagged_and_one_tagged) == {
        "Model-OQ3": 200,
        "Model-OQ4": 400,
        "dflash-Model-Q4-K": 10,
    }


def test_resolve_download_selects_single_bpw_version_and_lists_available(monkeypatch) -> None:
    from drove.downloader import resolve_download

    _hub(
        monkeypatch,
        {
            "Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf": 11_868,
            "Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf": 11_520,
            "Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf": 15_474,
            "Qwen4-35B-A3B-Ora-3.5bpw-00002-of-00002.gguf": 11_520,
            "mmproj-Qwen4-35B-A3B-BF16.gguf": 902,
        },
    )
    plan = resolve_download("oracomputing/Qwen4-35B-A3B-Ora-GGUF:2.6bpw")
    assert plan.local_name == "oracomputing/Qwen4-35B-A3B-Ora-GGUF:2.6bpw"
    assert plan.sharded
    assert plan.files == {
        "Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf": 11_868,
        "Qwen4-35B-A3B-Ora-2.6bpw-00002-of-00002.gguf": 11_520,
    }
    assert plan.mmproj_files == {"mmproj-Qwen4-35B-A3B-BF16.gguf": 902}

    with pytest.raises(ValueError, match="Available: 2.6bpw, 3.5bpw"):
        resolve_download("oracomputing/Qwen4-35B-A3B-Ora-GGUF:Q4_K_M")


def test_disambiguates_duplicate_quant_tags_across_stems_and_subdirs() -> None:
    atomic = {
        "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf": 18,
        "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf": 11,
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf": 23,
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf": 13,
        "recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf": 18,
        "recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf": 11,
        "recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf": 36,
    }
    assert available_quants(atomic) == {
        "IQ3_S": 29,
        "IQ3_S-recompute-20261205-gguf": 29,
        "Q4_K_M": 36,
        "Q4_K_M-recompute-20261205-gguf": 36,
    }
    assert filter_by_quant(atomic, "Q4_K_M") == {
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf": 23,
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf": 13,
    }
    assert filter_by_quant(atomic, "Q4_K_M-recompute-20261205-gguf") == {
        "recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf": 36,
    }

    gsq_rco = {
        "Model-v6-Q4_K_M-GSQ.gguf": 33,
        "Model-v6-Q4_K_M-RCO.gguf": 34,
        "Model-v6-Q8_0-GSQ.gguf": 45,
        "Model-v6-Q8_0-RCO.gguf": 46,
    }
    assert available_quants(gsq_rco) == {
        "Q4_K_M-GSQ": 33,
        "Q4_K_M-RCO": 34,
        "Q8_0-GSQ": 45,
        "Q8_0-RCO": 46,
    }

    unsloth = {
        "BF16/Qwen4-BF16-00001-of-00002.gguf": 50,
        "BF16/Qwen4-BF16-00002-of-00002.gguf": 50,
        "MTP/dflash-Qwen4-Q8_0.gguf": 1,
        "MTP/mtp-Qwen4-BF16.gguf": 4,
        "MTP/mtp-Qwen4-Q8_0.gguf": 3,
        "Q8_0/Qwen4-Q8_0-00001-of-00002.gguf": 30,
        "Q8_0/Qwen4-Q8_0-00002-of-00002.gguf": 20,
    }
    assert list(available_quants(unsloth).items()) == [
        ("BF16", 100),
        ("BF16-MTP-mtp", 4),
        ("Q8_0", 50),
        ("Q8_0-MTP-dflash", 1),
        ("Q8_0-MTP-mtp", 3),
    ]

    bare_and_imatrix = {
        "Model-Q4_K_M.gguf": 100,
        "Model-Q4_K_M-imatrix.gguf": 105,
        "Model-Q8_0.gguf": 200,
    }
    assert available_quants(bare_and_imatrix) == {
        "Q4_K_M": 100,
        "Q4_K_M-imatrix": 105,
        "Q8_0": 200,
    }

    single_quant_with_subdir_copy = {
        "Model-Q4_K_M.gguf": 100,
        "recompute-20261205/gguf/Model-Q4_K_M.gguf": 100,
        "Model-LoRA.gguf": 5,
    }
    assert available_quants(single_quant_with_subdir_copy) == {
        "Q4_K_M": 100,
        "Q4_K_M-recompute-20261205-gguf": 100,
    }
    assert filter_by_quant(single_quant_with_subdir_copy, "Q4_K_M") == {"Model-Q4_K_M.gguf": 100}


def test_available_quants_skips_files_without_tag() -> None:
    files = {"plain.gguf": 10, "m-Q5_K_M.gguf": 20}
    assert available_quants(files) == {"Q5_K_M": 20}


def test_filter_by_quant_is_case_insensitive() -> None:
    files = {"m-Q4_K_M.gguf": 1, "m-Q8_0.gguf": 2}
    assert filter_by_quant(files, "q4_k_m") == {"m-Q4_K_M.gguf": 1}


def test_filter_by_quant_exact_match_no_overlap() -> None:
    """Selecting F16 must not also match BF16 files (substring collision)."""
    files = {"m-F16.gguf": 100, "m-BF16.gguf": 200}
    assert filter_by_quant(files, "F16") == {"m-F16.gguf": 100}
    assert filter_by_quant(files, "BF16") == {"m-BF16.gguf": 200}


# ── ONNX (ASR) repos ─────────────────────────────────────────────────────────

_ONNX_FILES = {
    "encoder-model.onnx": 2_400,
    "encoder-model.int8.onnx": 600,
    "decoder_joint-model.onnx": 80,
    "decoder_joint-model.int8.onnx": 20,
}


def test_is_onnx_files() -> None:
    assert is_onnx_files(_ONNX_FILES)
    assert not is_onnx_files({"model-Q4_K_M.gguf": 1})


def test_filter_onnx_quant_default_excludes_quant_variants() -> None:
    assert filter_onnx_quant(_ONNX_FILES, None) == {
        "encoder-model.onnx": 2_400,
        "decoder_joint-model.onnx": 80,
    }


def test_filter_onnx_quant_int8_selects_only_int8() -> None:
    assert filter_onnx_quant(_ONNX_FILES, "int8") == {
        "encoder-model.int8.onnx": 600,
        "decoder_joint-model.int8.onnx": 20,
    }


def test_filter_onnx_quant_unknown_tag_returns_empty() -> None:
    assert filter_onnx_quant(_ONNX_FILES, "int4") == {}


def test_available_onnx_quants_groups_default_and_variants() -> None:
    assert available_onnx_quants(_ONNX_FILES) == {"default": 2_480, "int8": 620}


def test_available_onnx_quants_single_variant() -> None:
    files = {"encoder-model.onnx": 100, "decoder_joint-model.onnx": 50}
    assert available_onnx_quants(files) == {"default": 150}


def test_download_plan_keeps_full_onnx_file_set() -> None:
    """The plan retains all ONNX variants so the CLI can offer a quant choice."""
    plan = DownloadPlan(
        repo_id="istupakov/parakeet-tdt-0.6b-v3-onnx",
        files=filter_onnx_quant(_ONNX_FILES, None),
        local_name="istupakov/parakeet-tdt-0.6b-v3-onnx",
        sharded=False,
        onnx_files=_ONNX_FILES,
    )
    assert available_onnx_quants(plan.onnx_files) == {"default": 2_480, "int8": 620}
    assert filter_onnx_quant(plan.onnx_files, "int8") == {
        "encoder-model.int8.onnx": 600,
        "decoder_joint-model.int8.onnx": 20,
    }


def test_download_plan_includes_extra_files() -> None:
    plan = DownloadPlan(
        repo_id="istupakov/parakeet-tdt-0.6b-v3-onnx",
        files={"encoder-model.onnx": 2_400, "decoder_joint-model.onnx": 80},
        local_name="istupakov/parakeet-tdt-0.6b-v3-onnx",
        sharded=False,
        extra_files={"vocab.txt": 10, "config.json": 1},
    )
    assert plan.is_asr
    assert plan.total_bytes == 2_491
    assert set(plan._all_remote_files()) == {
        "encoder-model.onnx",
        "decoder_joint-model.onnx",
        "vocab.txt",
        "config.json",
    }


def test_download_plan_gguf_is_not_asr() -> None:
    plan = DownloadPlan(
        repo_id="unsloth/Qwen3-8B-GGUF",
        files={"Qwen3-8B-Q8_0.gguf": 100},
        local_name="unsloth/Qwen3-8B-GGUF:Q8_0",
        sharded=False,
    )
    assert not plan.is_asr


def test_download_events_track_resume_skip_and_cache_hits(tmp_path, monkeypatch):
    from pathlib import Path

    from drove.downloader import DownloadEvent

    plan = DownloadPlan(
        "org/repo",
        {"a.gguf": 10, "b.gguf": 20},
        "model",
        False,
        mmproj_files={"mmproj.gguf": 5},
        extra_files={"config.json": 2},
    )
    dest = plan.destination(tmp_path)
    dest.mkdir()
    (dest / "a.gguf").write_bytes(b"a" * 10)
    (dest / "mmproj.gguf").write_bytes(b"x")  # Partial final file is not resume evidence.
    events: list[DownloadEvent] = []
    legacy = []

    def download(*, repo_id, filename, local_dir, tqdm_class):
        if filename == "b.gguf":
            # Hidden Hub partial exists even though the final target is missing.
            with tqdm_class(initial=8, total=20, disable=True, name="http", unit="B") as bar:
                bar.update(4)
            # A retry reconstructs the callback at the saved offset.
            with tqdm_class(initial=12, total=20, disable=False, name="http") as bar:
                bar.update(8)
        elif filename == "mmproj.gguf":
            with tqdm_class(initial=0, total=5, name="xet") as bar:
                bar.update(5.0)
        # config.json is a cache hit: Hub need not construct a progress bar.
        path = Path(local_dir) / filename
        path.write_bytes(b"x" * plan._all_remote_files()[filename])
        return str(path)

    monkeypatch.setattr("drove.downloader.hf_hub_download", download)
    plan.execute(tmp_path, lambda *args: legacy.append(args), event_cb=events.append)
    assert legacy[0] == (1, 4, "a.gguf (skipped)")
    assert [e.completed for e in events if e.state == "resumed"] == [18, 22]
    assert sum(e.transferred for e in events) == 17
    assert events[-1].completed == events[-1].total == 37
    assert max(e.completed for e in events) <= 37
    assert [(e.filename, e.state) for e in events if e.state != "progress"] == [
        ("a.gguf", "skipped"),
        ("b.gguf", "new"),
        ("b.gguf", "resumed"),
        ("b.gguf", "resumed"),
        ("b.gguf", "complete"),
        ("mmproj.gguf", "retrying"),
        ("mmproj.gguf", "complete"),
        ("config.json", "new"),
        ("config.json", "complete"),
    ]


def test_xet_download_progress_counts_reconstruction_once(tmp_path, monkeypatch):
    plan = DownloadPlan("org/repo", {"model.gguf": 10}, "model", False)
    events = []

    def download(*, repo_id, filename, local_dir, tqdm_class):
        # Newer Hub Xet reporters route both counters to one bar when the
        # custom class exposes update_transfer. Reproduce that callback contract
        # without depending on Hub's private reporter (absent in older versions).
        assert callable(getattr(tqdm_class, "update_transfer", None))
        with tqdm_class(total=10, desc=filename, disable=True) as bar:
            previous_reconstructed = previous_transferred = 0
            for reconstructed, transferred in [(0, 3), (4, 6), (10, 8)]:
                if reconstructed > previous_reconstructed:
                    bar.update(reconstructed - previous_reconstructed)
                    bar.set_postfix_str("2B/s", refresh=False)
                bar.update_transfer(transferred - previous_transferred)
                bar.set_transfer_postfix_str("3B/s", refresh=False)
                previous_reconstructed, previous_transferred = reconstructed, transferred
                assert events[-1].completed == reconstructed
                assert sum(e.transferred for e in events) == reconstructed
        path = plan.destination(tmp_path) / filename
        path.write_bytes(b"x" * 10)
        return str(path)

    monkeypatch.setattr("drove.downloader.hf_hub_download", download)
    plan.execute(tmp_path, event_cb=events.append)
    assert events[-1].state == "complete"
    assert events[-1].completed == 10
    assert sum(e.transferred for e in events) == 10


def test_failed_transfer_never_emits_complete(tmp_path, monkeypatch):
    import pytest

    events = []
    plan = DownloadPlan("org/repo", {"model.gguf": 10}, "model", False)

    def download(**kwargs):
        with kwargs["tqdm_class"](initial=0, total=10) as bar:
            bar.update(100)  # Even a bad estimate must not overflow overall completion.
        raise RuntimeError("offline")

    monkeypatch.setattr("drove.downloader.hf_hub_download", download)
    with pytest.raises(RuntimeError, match="offline"):
        plan.execute(tmp_path, event_cb=events.append)
    assert max(e.completed for e in events) == 10
    assert not any(e.state == "complete" for e in events)


def test_interrupt_keeps_tts_unpublished(tmp_path, monkeypatch):
    import pytest

    plan = DownloadPlan("org/repo", {"weights.bin": 10}, "voice", False, tts_engine="kokoro")
    events = []

    def download(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("drove.downloader.hf_hub_download", download)
    with pytest.raises(KeyboardInterrupt):
        plan.execute(tmp_path, event_cb=events.append)
    assert not (plan.destination(tmp_path) / "model.tts").exists()
    assert not any(e.state in ("complete", "configuring") for e in events)


# ── servable downloads only, completion record (#117) ─────────────────────────


def _hub(monkeypatch, files: dict[str, int]):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    api = MagicMock()
    api.model_info.return_value = SimpleNamespace(
        siblings=[SimpleNamespace(rfilename=name, size=size) for name, size in files.items()]
    )
    monkeypatch.setattr("drove.downloader.HfApi", lambda: api)
    transfer = MagicMock(side_effect=AssertionError("must not download"))
    monkeypatch.setattr("drove.downloader.hf_hub_download", transfer)
    return transfer


def _fake_transfer(sizes: dict[str, int], fail_on: str | None = None):
    from pathlib import Path

    calls: list[str] = []

    def download(*, repo_id, filename, local_dir, **kwargs):
        calls.append(filename)
        if filename == fail_on:
            raise KeyboardInterrupt
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * sizes[filename])
        return str(path)

    download.calls = calls  # type: ignore[attr-defined]
    return download


import pytest  # noqa: E402


@pytest.mark.parametrize("extension", ["safetensors", "bin", "pt"])
def test_raw_weight_repository_is_refused_without_downloading(monkeypatch, extension):
    from drove.downloader import resolve_download

    transfer = _hub(
        monkeypatch,
        {f"model-00001-of-00002.{extension}": 10, "config.json": 1, "tokenizer.json": 1},
    )
    with pytest.raises(ValueError, match="GGUF") as excinfo:
        resolve_download("org/raw-model")
    assert "convert" in str(excinfo.value)
    transfer.assert_not_called()


def test_mixed_repository_downloads_only_gguf(monkeypatch):
    from drove.downloader import resolve_download

    _hub(monkeypatch, {"model.Q4_K_M.gguf": 10, "model.safetensors": 99, "pytorch_model.bin": 9})
    plan = resolve_download("org/mixed")
    assert plan.files == {"model.Q4_K_M.gguf": 10}


def test_projector_only_repository_is_refused(monkeypatch):
    from drove.downloader import resolve_download

    _hub(monkeypatch, {"mmproj-model-f16.gguf": 10})
    with pytest.raises(ValueError, match="GGUF"):
        resolve_download("org/proj-only")


def test_interrupted_shard_download_is_recorded_and_never_served(tmp_path, monkeypatch):
    from drove.download_state import read_state
    from drove.model_store import IncompleteModelError, ModelStore

    sizes = {
        "big-00001-of-00003.gguf": 3,
        "big-00002-of-00003.gguf": 4,
        "big-00003-of-00003.gguf": 5,
    }
    plan = DownloadPlan("org/big", sizes, "big", True, mmproj_files={"mmproj.gguf": 2})
    store = ModelStore(tmp_path)
    monkeypatch.setattr(
        "drove.downloader.hf_hub_download",
        _fake_transfer({**sizes, "mmproj.gguf": 2}, "big-00002-of-00003.gguf"),
    )
    with pytest.raises(KeyboardInterrupt):
        plan.execute(tmp_path)

    dest = plan.destination(tmp_path)
    state = read_state(dest)
    assert state is not None and not state.complete
    assert state.files == {**sizes, "mmproj.gguf": 2}
    assert (dest / "big-00001-of-00003.gguf").exists()  # kept for resume
    assert store.list() == []
    with pytest.raises(IncompleteModelError, match="did not finish"):
        store.resolve("big")

    retry = _fake_transfer({**sizes, "mmproj.gguf": 2})
    monkeypatch.setattr("drove.downloader.hf_hub_download", retry)
    primary = plan.execute(tmp_path)
    assert retry.calls == ["big-00002-of-00003.gguf", "big-00003-of-00003.gguf", "mmproj.gguf"]
    assert read_state(dest).complete
    assert store.resolve("big") == primary == dest / "big-00001-of-00003.gguf"


def test_record_is_incomplete_while_transferring(tmp_path, monkeypatch):
    """A running proxy never sees a model mid-download, even an ONNX one."""
    from drove.model_store import ModelStore

    sizes = {"model.onnx": 4, "model.onnx.data": 8, "vocab.txt": 1}
    plan = DownloadPlan(
        "org/asr",
        {"model.onnx": 4, "model.onnx.data": 8},
        "asr",
        False,
        extra_files={"vocab.txt": 1},
    )
    seen: list[list[str]] = []
    transfer = _fake_transfer(sizes)

    def observing(**kwargs):
        seen.append([e.name for e in ModelStore(tmp_path).list()])
        return transfer(**kwargs)

    monkeypatch.setattr("drove.downloader.hf_hub_download", observing)
    plan.execute(tmp_path)
    assert seen == [[], [], []]
    assert [e.name for e in ModelStore(tmp_path).list()] == ["asr"]


def test_tts_download_is_recorded_complete_after_marker(tmp_path, monkeypatch):
    from drove.download_state import read_state

    plan = DownloadPlan(
        "org/voice", {"weights.safetensors": 3}, "voice", False, tts_engine="kokoro"
    )
    monkeypatch.setattr(
        "drove.downloader.hf_hub_download", _fake_transfer({"weights.safetensors": 3})
    )
    primary = plan.execute(tmp_path)
    assert primary.name == "model.tts"
    state = read_state(primary.parent)
    assert state is not None and state.complete
    assert state.files == {"weights.safetensors": 3}


def test_unknown_remote_size_needs_only_the_file(tmp_path, monkeypatch):
    from drove.model_store import ModelStore

    plan = DownloadPlan("org/m", {"m.gguf": 0}, "m", False)
    monkeypatch.setattr("drove.downloader.hf_hub_download", _fake_transfer({"m.gguf": 6}))
    primary = plan.execute(tmp_path)
    assert ModelStore(tmp_path).resolve("m") == primary


def test_files_flattening_to_one_name_are_refused(tmp_path, monkeypatch):
    plan = DownloadPlan("org/m", {"a/model.gguf": 1, "b/model.gguf": 1}, "m", False)
    monkeypatch.setattr("drove.downloader.hf_hub_download", _fake_transfer({}))
    with pytest.raises(ValueError, match="model.gguf"):
        plan.execute(tmp_path)
    assert not plan.destination(tmp_path).exists()


def test_clef_download_and_register(monkeypatch, tmp_path):
    from drove.cli.models import _finish_download
    from drove.downloader import resolve_download
    from drove.model_config import load_model_config
    from drove.model_store import ModelStore, estimate_primary_memory

    files = {
        "Clef-2-Q4_K_XL.gguf": 15,
        "Clef-2-Q8_0.gguf": 30,
        "joint_head.safetensors": 5,
        "joint_head_config.json": 1,
        "tokenizer.json": 2,
        "clef2_mlx/server.py": 3,
    }
    _hub(monkeypatch, files)
    transfer = _fake_transfer(files)
    monkeypatch.setattr("drove.downloader.hf_hub_download", transfer)
    plan = resolve_download("netprojects/Clef-2-GGUF:Q4_K_XL", name_override="decision")
    assert plan.is_clef
    assert plan.total_bytes == 23
    primary = plan.execute(tmp_path)
    assert load_model_config(primary).backend == "clef"
    _finish_download(plan, primary, "Q4_K_XL")
    assert ModelStore(tmp_path).resolve("decision") == primary
    cfg = load_model_config(primary)
    assert cfg.backend == "clef"
    assert estimate_primary_memory(primary, cfg, tmp_path) == 20
    assert not (primary.parent / "server.py").exists()
    (primary.parent / "joint_head.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        ModelStore(tmp_path).resolve("decision")


def test_clef_requires_support_files_only_when_selected(monkeypatch):
    from drove.downloader import resolve_download

    _hub(monkeypatch, {"model.gguf": 10})
    with pytest.raises(ValueError, match="joint_head.safetensors"):
        resolve_download("org/other", backend="clef")
    assert not resolve_download("netprojects/Clef-2-GGUF", backend="llama").is_clef


# ── recovery from network changes ─────────────────────────────────────────────


def test_transfer_retry_is_shown_and_download_completes(tmp_path, monkeypatch):
    plan = DownloadPlan("org/repo", {"model.gguf": 10}, "model", False)
    events = []

    def fetch(repo_id, filename, local_dir, report, on_retry):
        report(0, 0, False)
        report(4, 4, False)
        on_retry(TimeoutError("no data received for 120s"))
        report(4, 0, True)
        report(10, 6, False)
        path = plan.destination(tmp_path) / filename
        path.write_bytes(b"x" * 10)
        return str(path)

    from contextlib import contextmanager

    @contextmanager
    def fetcher():
        yield fetch

    monkeypatch.setattr("drove.downloader._fetcher", fetcher)
    plan.execute(tmp_path, event_cb=events.append)
    states = [e.state for e in events if e.state != "progress"]
    assert states == ["new", "retrying", "resumed", "complete"]
    assert events[-1].completed == 10


def test_child_transfer_reports_progress_and_network_liveness(monkeypatch):
    from huggingface_hub import constants
    from huggingface_hub.utils import _http

    from drove.downloader import _HTTP_CHUNK_SIZE, _child_transfer

    monkeypatch.setattr(constants, "DOWNLOAD_CHUNK_SIZE", 10 * 1024 * 1024)
    monkeypatch.setattr(_http, "_WARNED_TOPICS", set())

    sent = []

    def download(*, repo_id, filename, local_dir, tqdm_class):
        with tqdm_class(initial=3, total=10) as bar:
            bar.update_transfer(5)  # Network bytes before any payload: alive, not progress.
            bar.update(7)
        return "/models/x.gguf"

    monkeypatch.setattr("drove.downloader.hf_hub_download", download)
    send = lambda p, alive: sent.append((p, alive))  # noqa: E731
    assert _child_transfer(send, "o/r", "x", "/m", set()) == "/models/x.gguf"
    assert sent == [
        (("progress", 3, 0, True), False),
        (("alive",), True),
        (("progress", 10, 7, False), True),
    ]
    # Small HTTP chunks keep a slow but healthy link reporting within the stall timeout.
    assert constants.DOWNLOAD_CHUNK_SIZE == _HTTP_CHUNK_SIZE


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ConnectionResetError("reset"), True),
        (TimeoutError("slow"), True),
        (RuntimeError("CAS Client Error: Reqwest Error: error sending request"), True),
        (RuntimeError("Data processing error: connection closed before message completed"), True),
        (RuntimeError("operation timed out"), True),
        (RuntimeError("CAS Client Error: File not found for hash: abc"), False),
        (RuntimeError("Auth error: invalid token"), False),
        (RuntimeError("Format error: bad shard"), False),
        (OSError("Consistency check failed: file should be of size 10"), True),
        (OSError(28, "No space left on device"), False),
        (ValueError("bad"), False),
        (KeyboardInterrupt(), False),
    ],
)
def test_only_network_failures_are_retried(error, expected):
    from drove.downloader import _transient

    assert _transient(error) is expected


def test_http_failures_retry_only_server_side():
    import httpx
    from huggingface_hub.errors import HfHubHTTPError

    from drove.downloader import _transient

    def http_error(status):
        request = httpx.Request("GET", "https://huggingface.co/x")
        return HfHubHTTPError("error", response=httpx.Response(status, request=request))

    assert _transient(httpx.ReadError("gone"))
    assert _transient(http_error(503))
    assert _transient(http_error(429))
    assert not _transient(http_error(404))
    assert not _transient(http_error(401))


def test_restarted_worker_does_not_repeat_hub_warnings(monkeypatch, caplog):
    """Hub prints each server warning once per process; a new worker must not repeat it."""
    import httpx
    from huggingface_hub.utils import _http

    from drove.downloader import _child_transfer

    monkeypatch.setattr(_http, "_WARNED_TOPICS", set())
    response = httpx.Response(200, headers={"X-HF-Warning": "unauthenticated; Set a HF_TOKEN"})

    def download(**kwargs):
        _http._warn_on_warning_headers(response)
        return "/models/x.gguf"

    monkeypatch.setattr("drove.downloader.hf_hub_download", download)
    sent = []
    with caplog.at_level("WARNING", logger="huggingface_hub"):
        _child_transfer(lambda p, alive: sent.append(p), "o/r", "x", "/m", set())
        first = caplog.text.count("HF_TOKEN")
        # The parent records what the first worker reported, and seeds the next one.
        seen = {p[1] for p in sent if p[0] == "warned"}
        _child_transfer(lambda p, alive: sent.append(p), "o/r", "x", "/m", seen)
    assert seen == {"unauthenticated"}
    assert first == 1
    assert caplog.text.count("HF_TOKEN") == 1


@pytest.mark.parametrize("backend", ["tts", "mlx"])
def test_worker_marker_progress_precedes_registration(tmp_path, monkeypatch, backend):
    from drove.download_state import read_state
    from drove.downloader import DownloadEvent
    from drove.model_config import load_model_config

    files = {"weights.safetensors": 3}
    options = {"tts_engine": "kokoro"} if backend == "tts" else {"mlx_model": True}
    plan = DownloadPlan("org/demo", files, "demo", False, **options)
    monkeypatch.setattr("drove.downloader.hf_hub_download", _fake_transfer(files))
    marker = tmp_path / "demo" / f"model.{backend}"
    events = []

    def record(event):
        if event.state == "configuring":
            assert not marker.exists() and not marker.with_suffix(".toml").exists()
            assert not read_state(marker.parent).complete
        events.append(event)

    assert plan.execute(tmp_path, event_cb=record) == marker
    assert events[-1] == DownloadEvent(marker.name, 1, 1, "configuring", 3, 3)
    assert marker.is_file() and read_state(marker.parent).complete
    assert load_model_config(marker).backend == backend
