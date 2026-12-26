"""Offline checks for the PTY benchmark's marker and latency calculations."""

import os
import runpy
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

bench = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "bench_tui.py"))


def test_textual_worker_is_opt_in(monkeypatch):
    version = Mock(return_value="8.2.8")
    monkeypatch.setattr(metadata, "version", version)
    args = bench["parse_args"](["--go", __file__, "--native", __file__])
    assert tuple(args.apps) == ("native", "go")
    assert args.textual_version is None
    version.assert_not_called()
    args = bench["parse_args"](["--apps", "textual"])
    assert args.textual_version == "8.2.8"
    version.assert_called_once_with("textual")


def test_missing_optional_textual_explains_how_to_run_it(monkeypatch, capsys):
    missing = Mock(side_effect=metadata.PackageNotFoundError("textual"))
    monkeypatch.setattr(metadata, "version", missing)
    with pytest.raises(SystemExit) as exc:
        bench["parse_args"](["--apps", "textual"])
    assert exc.value.code == 2
    assert "uv run --with textual" in capsys.readouterr().err


def test_fixture_markers_are_unique_even_at_the_longest_supported_length():
    replay = bench["Replay"](30, 20, bench["MAX_DELTAS"] / 20)
    markers = bench["MARKS"].findall("".join(replay.chunks))
    assert len(set(markers)) == len(markers) == bench["MAX_DELTAS"] // 4 + 1
    assert markers[-1] == bench["COMPLETE"]
    history = "".join(m["content"] for m in replay.messages)
    assert bench["MARKS"].findall(history) == [bench["OLDER"], bench["LAST"]]


def test_terminal_handles_split_utf8_and_ignores_repaints():
    read, write = os.pipe()
    try:
        term = bench["Terminal"](
            read, SimpleNamespace(pid=os.getpid()), SimpleNamespace(error=None)
        )
        marker = bench["LAST"]
        os.write(write, marker.encode()[:1])
        term.read(0.1)
        assert not term.seen
        os.write(write, marker.encode()[1:])
        term.read(0.1)
        first = term.seen[marker]
        os.write(write, marker.encode())
        term.read(0.1)
        assert term.seen == {marker: first}
    finally:
        os.close(read)
        os.close(write)


@pytest.mark.parametrize("turns", [0, 6])
def test_integrated_command_isolates_resume(tmp_path, turns):
    endpoint = "http://127.0.0.1:8000"
    history = bench["history"](turns)
    argv = bench["command"]("native", tmp_path / "drove-chat", tmp_path, endpoint, history)
    assert Path(argv[0]).name == "drove"
    expected = ["chat", "bench", "--endpoint", endpoint]
    sessions = list((tmp_path / "sessions").rglob("*.json"))
    if turns:
        expected.append("--resume")
        assert len(sessions) == 1
    else:
        assert not sessions
    assert argv[1:] == expected


def test_native_metrics_require_and_include_the_go_client(tmp_path, monkeypatch):
    native = tmp_path / "drove-chat"
    controller = SimpleNamespace(
        memory_info=lambda: SimpleNamespace(rss=100),
        cpu_times=lambda: SimpleNamespace(user=1.5, system=0.1),
        children=lambda: [],
    )
    client = SimpleNamespace(
        exe=lambda: str(native),
        memory_info=lambda: SimpleNamespace(rss=30),
        cpu_times=lambda: SimpleNamespace(user=0.3, system=0.1),
    )
    monkeypatch.setattr(bench["psutil"], "Process", lambda pid: controller)
    term = bench["Terminal"](None, SimpleNamespace(pid=0), None, native)
    term.sample()
    with pytest.raises(RuntimeError, match="Go UI did not start"):
        term.cpu_seconds()
    controller.children = lambda: [client]
    term.sample()
    assert term.peak == 130
    assert term.cpu_seconds() == 2.0


def test_summary_pools_observed_samples_and_reports_misses():
    run = dict(
        app="native",
        turns=0,
        rate=60,
        startup_ms=100,
        first_ms=51,
        jump_ms=None,
        last_ms=5,
        peak_rss_mib=80,
        stream_cpu_ms=200,
        stream_bytes=1000,
        sse_ms=2400,
        keys_before_end=1,
        idle_ms=[1],
        busy_ms=[2],
        stream_ms=[1, None, 5],
    )
    other = {**run, "first_ms": 53, "stream_ms": [3, 10, 5]}
    (row,) = bench["summarize"]([run, other])
    assert row["setup_ms"] == 50
    assert row["jump_ms"] is None
    assert row["keys_before_end"] == 2
    assert row["stream_ms"] == {"observed": 5, "total": 6, "median": 5, "p95": 10}
