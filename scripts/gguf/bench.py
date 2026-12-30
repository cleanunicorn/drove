"""Compare GGUF metadata readers. Run with uv run python -m scripts.gguf.bench."""

import argparse
import json
import math
import mmap
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

from drove import gguf
from tests.test_gguf import (
    _key,
    _kv_string,
    _kv_string_array,
    _kv_uint32,
    _kv_uint32_array,
    _tensor_info,
    write_gguf,
)

HERE = Path(__file__).resolve().parent


def read_header(path: Path, binary: Path | None) -> gguf._Header | None:
    if binary is not None:
        data = json.loads(subprocess.check_output([binary, path], timeout=30))
        if data is None:
            return None
        data.pop("protocol")
        # The prototype reports every positive integer; Drove keeps the ones it uses.
        data["integers"] = {
            k: v
            for k, v in data["integers"].items()
            if k.endswith(gguf._ARCH_INT_SUFFIXES) or k == "general.alignment"
        }
        return gguf._Header(**data)
    if not path.stat().st_size:
        return None
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        try:
            return gguf._scan_header(buf)
        except gguf._MalformedGGUF:
            return None


def read(path: Path, binary: Path | None = None) -> tuple[gguf.ModelMetadata, bool] | None:
    """Finish every candidate with the same Drove tensor sizing and architecture rules."""
    h = read_header(path, binary)
    if h is None:
        return None
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        cur = gguf._Cursor(buf)
        cur.skip(h.tensor_offset)
        meta = gguf._metadata_from_header(cur, h)
    return meta, h.sliding_window


def reference(path: Path) -> tuple[gguf.ModelMetadata, bool] | None:
    """What Drove answers from a cold cache."""
    gguf._headers.clear()
    meta = gguf.read_model_metadata(path)
    if meta is None:
        return None
    return meta, gguf.uses_sliding_window_attention(path)


def fixtures(root: Path, tokens: int) -> list[Path]:
    """Exercise early return, a full vocabulary walk and a tiny header."""
    vocab = _kv_string_array("tokenizer.ggml.tokens", [f"token{i}" for i in range(tokens)])
    window = _kv_uint32("example.attention.sliding_window", 512)
    base = [
        _kv_uint32("clip.context_length", 512),
        _kv_uint32("example.context_length", 32768),
        _kv_string("general.architecture", "example"),
        _kv_string("general.name", "Example 🦙"),
    ]
    return [
        write_gguf(
            root / f"{name}.gguf",
            [*base, *extra, _kv_string("tokenizer.chat_template", "{{ messages }}")],
            tensors=[
                _tensor_info("per_layer_token_embd.weight", offset=256),
                _tensor_info("blk.0.ffn_gate_exps.weight", offset=0),
            ],
            data_bytes=512,
        )
        for name, extra in [
            ("tiny", []),
            ("no-window", [vocab]),
            ("early-window", [window, vocab]),
            ("late-window", [vocab, window]),
        ]
    ]


def check_readers(root: Path, binaries: dict[str, Path]) -> None:
    """Check all readers against the shipped implementation before timing anything."""
    path = root / "check.gguf"
    fields = [
        _kv_uint32("test.attention.sliding_window", 0),
        _kv_uint32("other.attention.sliding_window", 42),
        _kv_uint32_array("tokenizer.ggml.token_type", [1, 2]),
        _kv_string_array("tokens", ["", "abc"]),
        _key("general.alignment") + struct.pack("<Ii", 5, -1),
        _key("test.context_length") + struct.pack("<IQ", 10, 2**40),
        _kv_string("general.name", 'a\nquoted "name"'),
    ]
    valid = write_gguf(path, fields).read_bytes()[:-32]
    preamble = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + _key("bad")
    checks = {
        "mixed types": valid,
        "empty file": b"",
        "wrong magic": b"not GGUF",
        "short preamble": valid[:23],
        "truncated text": valid[:-1],
        "old version": valid[:4] + struct.pack("<I", 1) + valid[8:],
        "unknown type": preamble + struct.pack("<I", 99),
        "nested array": preamble + struct.pack("<IIQ", 9, 9, 0),
        "array size overflow": preamble + struct.pack("<IIQ", 9, 10, 2**63),
        "string size overflow": preamble + struct.pack("<IIQQ", 9, 8, 1, 2**64 - 1),
    }
    for label, data in checks.items():
        path.write_bytes(data)
        expected = reference(path)
        header = read_header(path, None)
        for name, binary in binaries.items():
            if read_header(path, binary) != header or read(path, binary) != expected:
                raise ValueError(f"{name} disagrees with Drove on {label}")


def build(root: Path) -> dict[str, Path]:
    binary = root / "gguf-go"
    subprocess.run(["go", "build", "-o", binary, HERE / "reader.go"], check=True)
    return {"go": binary}


def run_drove(env: dict[str, str]) -> bytes:
    """Run the real entry point."""
    return subprocess.check_output(
        [Path(sys.executable).with_name("drove"), "models", "config", "benchmark"],
        env=env,
        timeout=60,
    )


def cli_readers(root: Path, path: Path, header: gguf._Header, binaries: dict[str, Path]) -> dict:
    """Keep sidecars, downloads and weights out of the temporary model store."""
    store = root / ".local/share/drove/models"
    store.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        cur = gguf._Cursor(buf)
        cur.skip(header.tensor_offset)
        alignment = header.integers.get("general.alignment", gguf._DEFAULT_ALIGNMENT)
        gguf._scan_tensors(cur, header.tensor_count, alignment)
        with (store / "benchmark.gguf").open("wb") as target:
            target.write(buf[: cur.pos])
            target.truncate(len(buf))  # Sparse file, same size for the tuning heuristics.

    env = {k: v for k, v in os.environ.items() if not k.startswith("DROVE_")}
    env.update(
        HOME=str(root),
        DROVE_AUTO_TUNE="true",
        DROVE_PROMPT_CACHE="true",
        DROVE_CHECK_UPDATES="false",
        NO_COLOR="1",
    )
    readers = {
        name: partial(
            subprocess.check_output,
            [sys.executable, "-m", "scripts.gguf.cli", binary],
            env=env,
            timeout=60,
        )
        for name, binary in binaries.items()
    }
    readers["drove"] = partial(run_drove, env)
    return readers


def benchmark(path: Path, binaries: dict[str, Path], repeats: int, cli_root: Path | None) -> dict:
    header = read_header(path, None)
    if header is None:
        raise ValueError(f"unreadable GGUF metadata in {path}")
    expected = reference(path)
    readers: dict[str, Callable[[], object]] = {"drove": partial(reference, path)}
    for name, binary in binaries.items():
        if read_header(path, binary) != header or read(path, binary) != expected:
            raise ValueError(f"{name} disagrees with Drove for {path}")
        readers[name] = partial(read, path, binary)
    if cli_root is not None:
        readers = cli_readers(cli_root, path, header, binaries)
        expected = readers["drove"]()

    samples = {name: [] for name in readers}
    order = list(readers)
    for i in range(repeats + 1):
        for name in order:
            start = time.perf_counter_ns()
            result = readers[name]()
            elapsed = time.perf_counter_ns() - start
            if result != expected:
                raise ValueError(f"{name} disagrees with Drove for {path}")
            if i:  # One untimed warmup, then rotate who runs first.
                samples[name].append(elapsed / 1e6)
        order = order[1:] + order[:1]
    return {
        "name": path.name,
        "metadata_bytes": header.tensor_offset,
        "median_ms": {k: statistics.median(v) for k, v in samples.items()},
        "p95_ms": {k: sorted(v)[math.ceil(0.95 * repeats) - 1] for k, v in samples.items()},
        "samples_ms": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Local GGUF files to include")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--cli", action="store_true", help="Time the entire models config command")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not shutil.which("go"):
        parser.error("Go is required for this benchmark")
    for path in args.files:
        if not path.is_file():
            parser.error(f"not a regular file: {path}")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        binaries = build(root)
        check_readers(root, binaries)
        cases = []
        if args.cli:
            paths = args.files or [fixtures(root, 150_000)[1]]
        else:
            paths = [*fixtures(root, 150_000), *args.files]
        for path in paths:
            print(f"Checking and timing {path.name}", file=sys.stderr)
            cases.append(benchmark(path, binaries, args.repeats, root if args.cli else None))
        report = {
            "scope": "models config" if args.cli else "metadata",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "go": subprocess.check_output(["go", "version"], text=True).strip(),
            "binary_bytes": {k: v.stat().st_size for k, v in binaries.items()},
            "repeats": args.repeats,
            "cases": cases,
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
