"""Offline checks for the PTY benchmark's marker and latency calculations."""

import os
import runpy
from pathlib import Path
from types import SimpleNamespace

bench = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "bench_tui.py"))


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


def test_summary_pools_observed_samples_and_reports_misses():
    run = dict(
        app="drove",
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
