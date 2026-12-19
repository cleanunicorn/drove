"""Compare the original CLI, single-scan Python and opt-in Go on synthetic stores.

Run with uv run python scripts/bench_inventory.py --original-src /path/to/old/src
--helper /path/to/drove-helper --repeats 30 > metrics.json
"""

import argparse
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import psutil

CURRENT = Path(__file__).resolve().parents[1] / "src"
CLI = [sys.executable, str(Path(sys.executable).with_name("drove")), "models", "list"]
VARIANTS = ("original", "python", "go")


def summary(times: list[float]) -> dict:
    """Keep the first invocation separate. Use nearest-rank p95 for the rest."""
    first, *samples = times
    return {
        "first_ms": first,
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[math.ceil(len(samples) * 0.95) - 1],
        "samples_ms": samples,
    }


def time_scans(variant: str, size: int, repeats: int) -> None:
    """Run in the selected source tree's process, outside the CLI timing loop."""
    import drove

    if Path(drove.__file__).resolve().parents[1] != Path(os.environ["PYTHONPATH"]):
        raise RuntimeError("Incorrect drove source tree on the Python path")

    if variant == "original":
        from drove.model_store import ModelStore

        def scan(root):
            return ModelStore(root).list(), ModelStore(root).incomplete()
    else:
        from drove.cli.inventory import list_inventory as scan

    root = Path(os.environ["DROVE_MODELS_DIR"])
    times = []
    for _ in range(repeats + 1):
        start = time.perf_counter_ns()
        entries, hidden = scan(root)
        times.append((time.perf_counter_ns() - start) / 1e6)
        if len(entries) != size or hidden:
            raise RuntimeError(f"Unexpected {variant} inventory for {size} models")
    print(json.dumps(summary(times)))


def checked(command: list[str], env: dict[str, str]) -> bytes:
    run = subprocess.run(command, env=env, capture_output=True, check=True)
    if run.stderr:
        raise RuntimeError(f"Unexpected diagnostic or fallback: {run.stderr[:500]!r}")
    return run.stdout


def peak_rss(env: dict[str, str], expected: bytes) -> int:
    """Sample combined RSS in a separate invocation to avoid disturbing timings."""
    peak = 0
    # A full pipe would block the CLI while the sampler waits for it to exit.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        with subprocess.Popen(CLI, env=env, stdout=out, stderr=err) as child:
            root = psutil.Process(child.pid)
            while child.poll() is None:
                with suppress(psutil.NoSuchProcess):
                    processes = [root, *root.children(recursive=True)]
                    peak = max(peak, sum(p.memory_info().rss for p in processes))
                time.sleep(0.002)
        out.seek(0)
        if child.returncode or err.tell() or out.read() != expected or not peak:
            raise RuntimeError("Unexpected CLI result during memory sampling")
    return peak


def benchmark(args: argparse.Namespace, root: Path, size: int) -> list[dict]:
    root.mkdir()
    for i in range(size):
        model = root / f"demo-{i:05d}"
        model.mkdir()
        (model / "model.gguf").write_bytes(b"GGUF")

    base = {
        "PATH": os.environ["PATH"],
        "HOME": str(root.parent),
        "DROVE_CONFIG": str(root.parent / "config.toml"),
        "DROVE_MODELS_DIR": str(root),
        "NO_COLOR": "1",
        "COLUMNS": "100",
    }
    envs = {
        "original": dict(base, PYTHONPATH=str(args.original_src)),
        "python": dict(base, PYTHONPATH=str(CURRENT), DROVE_INVENTORY_IMPL="python"),
        "go": dict(
            base,
            PYTHONPATH=str(CURRENT),
            DROVE_INVENTORY_IMPL="go",
            DROVE_GO_HELPER=str(args.helper),
        ),
    }
    times = {v: [] for v in VARIANTS}
    expected = None
    for iteration in range(args.repeats + 1):
        # Rotate the starting variant so no one always gets the warmest caches.
        offset = iteration % len(VARIANTS)
        for variant in VARIANTS[offset:] + VARIANTS[:offset]:
            start = time.perf_counter_ns()
            output = checked(CLI, envs[variant])
            times[variant].append((time.perf_counter_ns() - start) / 1e6)
            if expected is None:
                expected = output
            if output != expected:
                raise RuntimeError(f"Different {variant} CLI output for {size} models")

    results = []
    for variant, env in envs.items():
        worker = [sys.executable, __file__, "--scan", variant, str(size), str(args.repeats)]
        results.append(
            {
                "size": size,
                "variant": variant,
                "cli": summary(times[variant]),
                "scan": json.loads(checked(worker, env)),
                "peak_rss_bytes": peak_rss(env, expected),
            }
        )
    return results


def metadata(helper: Path) -> dict:
    cpu = platform.processor() or platform.machine()
    if sys.platform == "linux" and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    elif sys.platform == "darwin":
        with suppress(OSError, subprocess.CalledProcessError):
            cpu = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
    go = None
    if shutil.which("go"):
        go = subprocess.check_output(["go", "version", helper], text=True).strip().split(": ")[-1]
    return {
        "platform": platform.platform(),
        "cpu": cpu,
        "python": platform.python_version(),
        "go": go,
        "helper_bytes": helper.stat().st_size,
        "fixture": "One 4-byte model.gguf in each demo-NNNNN directory",
        "rss": "Peak sampled sum of CLI and child RSS in a separate run, 2 ms sleep",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-src", type=Path, required=True)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--sizes", type=int, nargs="+", default=[0, 10, 1000])
    args = parser.parse_args()
    args.original_src = args.original_src.resolve()
    args.helper = args.helper.resolve()
    if args.repeats < 1 or min(args.sizes) < 0:
        parser.error("Use positive repeats and non-negative sizes")
    if args.original_src == CURRENT or not (args.original_src / "drove/model_store.py").is_file():
        parser.error("--original-src must point to a separate, pre-migration src directory")
    if not args.helper.is_file() or not os.access(args.helper, os.X_OK):
        parser.error("--helper must point to an executable")
    results = []
    for size in args.sizes:
        with tempfile.TemporaryDirectory() as home:
            results.extend(benchmark(args, Path(home) / "models", size))
    print(json.dumps({"metadata": metadata(args.helper), "results": results}, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--scan"]:
        time_scans(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
