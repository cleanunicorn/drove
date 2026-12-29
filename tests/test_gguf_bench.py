"""Exercise the standalone GGUF comparison without requiring a native compiler."""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from scripts.gguf import bench


def test_single_pass_matches_drove(tmp_path):
    bench.check_readers(tmp_path, {})
    for path in bench.fixtures(tmp_path, tokens=17):
        meta, window = bench.read(path)
        assert (meta, window) == bench.reference(path)
        assert window == (path.stem in {"early-window", "late-window"})
        assert meta.context_length == 32768
        assert meta.expert_block_bytes == ((0, 256),)
        assert meta.ple_bytes == 256
        assert meta.chat_template == "{{ messages }}"


def test_benchmark_checks_even_the_last_sample(tmp_path, monkeypatch):
    path = bench.fixtures(tmp_path, tokens=1)[0]
    good = asdict(bench.read_header(path, None))
    # Header check, metadata check, warmup, sample one, broken sample two.
    responses = iter([good] * 4 + [{**good, "sliding_window": True}])
    monkeypatch.setattr(
        subprocess, "check_output", lambda *a, **kw: json.dumps({"protocol": 1, **next(responses)})
    )
    with pytest.raises(ValueError, match="go disagrees"):
        bench.benchmark(path, {"go": Path("go")}, 2, None)


def test_benchmark_never_falls_back_on_helper_failure(tmp_path):
    path = bench.fixtures(tmp_path, tokens=1)[0]
    with pytest.raises(FileNotFoundError):
        bench.benchmark(path, {"go": tmp_path / "missing"}, 1, None)


def test_cli_benchmark_isolated_home_and_sparse_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("DROVE_MODELS_DIR", "/user/models")
    path = bench.fixtures(tmp_path, tokens=3)[-1]
    root = tmp_path / "home"
    readers = bench.cli_readers(root, path, bench.read_header(path, None), {})
    env = readers["drove"].args[0]
    assert env["HOME"] == str(root)
    assert "DROVE_MODELS_DIR" not in env
    copy = root / ".local/share/drove/models/benchmark.gguf"
    assert bench.reference(copy) == bench.reference(path)
    assert copy.read_bytes()[-512:] == bytes(512)
    assert path.read_bytes()[-512:] == b"\x01" * 512
