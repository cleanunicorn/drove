"""Benchmark Python proxy.py vs opt-in Go drove-proxy on synthetic SSE streams."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route

from drove.config import Config
from drove.proxy import create_app
from drove.proxy_binary import resolve_proxy_binary
from drove.proxy_runner import serve_with_go_proxy


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_fake_backend(chunks: int) -> Starlette:
    chunk_bytes = b'data: {"choices":[{"delta":{"content":"token "}}]}\n\n'
    tail_bytes = (
        b'data: {"choices":[],"usage":{"prompt_tokens":32,"completion_tokens":'
        + str(chunks).encode()
        + b'},"timings":{"predicted_per_second":120.0}}\n\ndata: [DONE]\n\n'
    )

    async def completions(request: object) -> StreamingResponse:
        async def gen():
            for _ in range(chunks):
                yield chunk_bytes
            yield tail_bytes

        return StreamingResponse(gen(), media_type="text/event-stream")

    return Starlette(routes=[Route("/v1/chat/completions", completions, methods=["POST"])])


def _mock_manager(backend_url: str) -> MagicMock:
    mgr = MagicMock()
    mgr.is_running = True
    mgr.loaded_models = ["bench"]
    mgr.ensure_running = AsyncMock(return_value="slot-bench")
    mgr.fallback_model = AsyncMock(return_value="bench")
    mgr.request_started = MagicMock(return_value="slot-fb")
    mgr.record_request = MagicMock()
    mgr.request_finished = MagicMock()
    mgr.base_url_for = MagicMock(return_value=backend_url)
    mgr.request_context_length = MagicMock(return_value=32768)
    mgr.get_all_model_info = MagicMock(return_value={})
    mgr.get_process_stats = MagicMock(return_value={})
    mgr.context_snapshot = MagicMock(return_value={})
    mgr.prune_prompt_cache = MagicMock()
    mgr.stop = AsyncMock()
    return mgr


async def _run_workload(
    base_url: str, *, concurrency: int, requests_per_worker: int
) -> dict[str, float]:
    latencies_ms: list[float] = []
    ttfts_ms: list[float] = []

    limits = httpx.Limits(
        max_connections=concurrency * 2, max_keepalive_connections=concurrency * 2
    )
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0, limits=limits) as client:
        # Warmup
        async with client.stream(
            "POST", "/v1/chat/completions", json={"model": "bench", "stream": True}
        ) as r:
            async for _ in r.aiter_raw():
                pass

        async def worker() -> None:
            for _ in range(requests_per_worker):
                t0 = time.perf_counter()
                t_first: float | None = None
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"model": "bench", "stream": True},
                ) as resp:
                    assert resp.status_code == 200
                    async for _chunk in resp.aiter_raw():
                        if t_first is None:
                            t_first = time.perf_counter()
                t1 = time.perf_counter()
                latencies_ms.append((t1 - t0) * 1000.0)
                if t_first is not None:
                    ttfts_ms.append((t_first - t0) * 1000.0)

        t_wall0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    latencies_ms.sort()
    p95_idx = min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))
    return {
        "wall_ms": round(wall_ms, 2),
        "median_ms": round(statistics.median(latencies_ms), 2),
        "p95_ms": round(latencies_ms[p95_idx], 2),
        "ttft_median_ms": round(statistics.median(ttfts_ms), 2) if ttfts_ms else 0.0,
    }


async def _bench_one(
    impl: str, backend_url: str, *, concurrency: int, requests_per_worker: int
) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="drove-bench-") as tmp:
        port = _free_port()
        cfg = Config(
            listen_host="127.0.0.1",
            listen_port=port,
            models_dir=Path(tmp) / "models",
            observe=False,
        )
        mgr = _mock_manager(backend_url)
        with patch("drove.proxy.ServerManager", return_value=mgr):
            if impl == "python":
                app = create_app(cfg)
                uv = uvicorn.Server(
                    uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
                )
                uv.install_signal_handlers = lambda: None  # type: ignore[method-assign]
                task = asyncio.create_task(uv.serve())
                while not uv.started:
                    await asyncio.sleep(0.01)
                try:
                    return await _run_workload(
                        f"http://127.0.0.1:{port}",
                        concurrency=concurrency,
                        requests_per_worker=requests_per_worker,
                    )
                finally:
                    uv.should_exit = True
                    await task
            else:
                proxy_bin = resolve_proxy_binary()
                ready = asyncio.Event()
                stop = asyncio.Event()
                bound: list[str] = []
                task = asyncio.create_task(
                    serve_with_go_proxy(
                        cfg,
                        proxy_bin=proxy_bin,
                        ready_event=ready,
                        bound_addr_out=bound,
                        stop_event=stop,
                    )
                )
                await asyncio.wait_for(ready.wait(), timeout=10.0)
                try:
                    return await _run_workload(
                        f"http://{bound[0]}",
                        concurrency=concurrency,
                        requests_per_worker=requests_per_worker,
                    )
                finally:
                    stop.set()
                    await task


async def main() -> None:
    backend_port = _free_port()
    backend_app = _make_fake_backend(chunks=200)
    backend_uv = uvicorn.Server(
        uvicorn.Config(backend_app, host="127.0.0.1", port=backend_port, log_level="error")
    )
    backend_uv.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    backend_task = asyncio.create_task(backend_uv.serve())
    while not backend_uv.started:
        await asyncio.sleep(0.01)

    backend_url = f"http://127.0.0.1:{backend_port}"
    try:
        py_single = await _bench_one("python", backend_url, concurrency=1, requests_per_worker=20)
        go_single = await _bench_one("go", backend_url, concurrency=1, requests_per_worker=20)
        py_conc = await _bench_one("python", backend_url, concurrency=16, requests_per_worker=5)
        go_conc = await _bench_one("go", backend_url, concurrency=16, requests_per_worker=5)
    finally:
        backend_uv.should_exit = True
        await backend_task

    results = [
        {
            "name": "Single SSE (200 chunks) median",
            "before": py_single["median_ms"],
            "after": go_single["median_ms"],
            "better": "lower",
        },
        {
            "name": "Single SSE (200 chunks) p95",
            "before": py_single["p95_ms"],
            "after": go_single["p95_ms"],
            "better": "lower",
        },
        {
            "name": "16x Concurrent SSE median",
            "before": py_conc["median_ms"],
            "after": go_conc["median_ms"],
            "better": "lower",
        },
        {
            "name": "16x Concurrent SSE p95",
            "before": py_conc["p95_ms"],
            "after": go_conc["p95_ms"],
            "better": "lower",
        },
        {
            "name": "16x Concurrent SSE total wall",
            "before": py_conc["wall_ms"],
            "after": go_conc["wall_ms"],
            "better": "lower",
        },
    ]
    out_path = os.environ.get("BENCH_OUT")
    if out_path:
        Path(out_path).write_text(json.dumps(results, indent=2) + "\n")
    print(
        json.dumps(
            {
                "python": {"single": py_single, "concurrent": py_conc},
                "go": {"single": go_single, "concurrent": go_conc},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
