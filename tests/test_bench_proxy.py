"""Offline checks for the SSE benchmark's reports."""

import json
from unittest.mock import AsyncMock, Mock

from scripts import bench_proxy


async def test_proxy_reports_keep_metric_order_and_raw_timings(tmp_path, monkeypatch, capsys):
    dest = tmp_path / "bench.json"
    monkeypatch.setenv("BENCH_OUT", str(dest))
    monkeypatch.setattr(bench_proxy, "_free_port", lambda: 8080)
    server = Mock(started=True, serve=AsyncMock())
    monkeypatch.setattr(bench_proxy.uvicorn, "Server", lambda _: server)
    single = {"median_ms": 1, "p95_ms": 2}
    concurrent = {"median_ms": 3, "p95_ms": 4, "wall_ms": 5}
    proxy = {"median_ms": 6, "p95_ms": 7}
    busy_proxy = {"median_ms": 8, "p95_ms": 9, "wall_ms": 10}
    monkeypatch.setattr(bench_proxy, "_run_workload", AsyncMock(side_effect=[single, concurrent]))
    monkeypatch.setattr(bench_proxy, "_bench_proxy", AsyncMock(side_effect=[proxy, busy_proxy]))

    await bench_proxy.main()

    labels = [
        "Single SSE (200 chunks) median",
        "Single SSE (200 chunks) p95",
        "16x Concurrent SSE median",
        "16x Concurrent SSE p95",
        "16x Concurrent SSE total wall",
    ]
    assert json.loads(dest.read_text()) == [
        {"name": label, "before": i, "after": i + 5, "better": "lower"}
        for i, label in enumerate(labels, 1)
    ]
    assert json.loads(capsys.readouterr().out) == {
        "direct": {"single": single, "concurrent": concurrent},
        "proxy": {"single": proxy, "concurrent": busy_proxy},
    }
