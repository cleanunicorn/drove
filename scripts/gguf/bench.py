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
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from drove import gguf
from drove.gguf_binary import OVERRIDE, build_reader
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


@dataclass
class Header:
    tensor_count: int
    tensor_offset: int
    strings: dict[str, str]
    integers: dict[str, int]
    sliding_window: bool
    protocol: int


def python_header(buf: mmap.mmap) -> Header:
    """Scan once and keep the tokenizer loop local, avoiding two cursor calls per token."""
    cur, tensors = gguf._open_header(buf)
    strings, integers = {}, {}
    window = None
    for _ in range(cur.u64()):
        key, kind = cur.string(), cur.u32()
        value = None
        if kind == gguf._TYPE_ARRAY:
            item, count = cur.u32(), cur.u64()
            if item == gguf._TYPE_STRING:
                pos = cur.pos
                unpack = struct.Struct("<Q").unpack_from
                for _ in range(count):
                    pos += 8 + unpack(buf, pos)[0]
                cur.skip(pos - cur.pos)
            elif item in gguf._FIXED_WIDTHS:
                cur.skip(gguf._FIXED_WIDTHS[item] * count)
            else:
                raise gguf._MalformedGGUF("unsupported array element")
        elif kind == gguf._TYPE_STRING and key in gguf._METADATA_STRING_KEYS:
            strings[key] = cur.string()
        else:
            value = cur.read_int(kind)
            if value and value > 0:
                integers[key] = value
        if window is None and key.endswith(gguf._SLIDING_WINDOW_SUFFIX):
            window = bool(value)
    return Header(tensors, cur.pos, strings, integers, bool(window), protocol=1)


def read_header(path: Path, binary: Path | None) -> Header | None:
    if binary is not None:
        raw = subprocess.check_output([binary, path], timeout=30)
        data = json.loads(raw)
        return Header(**data) if data is not None else None
    if not path.stat().st_size:
        return None
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        try:
            return python_header(buf)
        except gguf._MalformedGGUF, struct.error, OverflowError:
            return None


def read(path: Path, binary: Path | None = None) -> tuple[gguf.ModelMetadata, bool] | None:
    """Finish every candidate with the same Drove tensor sizing and architecture rules."""
    h = read_header(path, binary)
    if h is None:
        return None
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        cur = gguf._Cursor(buf)
        cur.skip(h.tensor_offset)
        meta = gguf._metadata_from_header(cur, h.tensor_count, h.strings, h.integers)
    return meta, h.sliding_window


def reference(path: Path) -> tuple[gguf.ModelMetadata, bool] | None:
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
        for name, binary in {"python": None, **binaries}.items():
            if read_header(path, binary) != header or read(path, binary) != expected:
                raise ValueError(f"{name} disagrees with Drove on {label}")


def build(root: Path) -> dict[str, Path]:
    binaries = {"go": root / "gguf-go", "blood": root / "gguf-blood"}
    subprocess.run(["go", "build", "-o", binaries["go"], HERE / "reader.go"], check=True)
    build_reader(binaries["blood"])
    return binaries


def run_drove(env: dict[str, str]) -> bytes:
    """Run the real entry point. Reject a fallback even if the output matches."""
    result = subprocess.run(
        [Path(sys.executable).with_name("drove"), "-v", "models", "config", "benchmark"],
        capture_output=True,
        env=env,
        timeout=60,
        check=True,
    )
    if (
        result.stderr.count(b"Read GGUF metadata with Blood") != int(env.get(OVERRIDE) != "")
        or b"Blood GGUF reader failed" in result.stderr
        or b"Blood could not parse" in result.stderr
    ):
        raise RuntimeError("The CLI did not use the requested GGUF reader")
    return result.stdout


def cli_readers(root: Path, path: Path, header: Header, binaries: dict[str, Path]) -> dict:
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
            [sys.executable, "-m", "scripts.gguf.cli", reader],
            env=env,
            timeout=60,
        )
        for name, reader in {"python": "python", **binaries}.items()
        if name != "blood"
    }
    readers["drove"] = partial(run_drove, dict(env, DROVE_GGUF_BLOOD_BIN=""))
    if "blood" in binaries:
        readers["blood"] = partial(
            run_drove, dict(env, DROVE_GGUF_BLOOD_BIN=str(binaries["blood"]))
        )
    return readers


def benchmark(path: Path, binaries: dict[str, Path], repeats: int, cli_root: Path | None) -> dict:
    header = read_header(path, None)
    if header is None:
        raise ValueError(f"unreadable GGUF metadata in {path}")
    expected = reference(path)
    readers: dict[str, Callable[[], object]] = {"drove": partial(reference, path)}
    for name, binary in {"python": None, **binaries}.items():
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
    for tool in ("blood", "go"):
        if not shutil.which(tool):
            parser.error(f"{tool} is required for this benchmark. See docs/proposals/README.md")
    for path in args.files:
        if not path.is_file():
            parser.error(f"not a regular file: {path}")
    # Keep the reference independent even when the caller uses Blood by default.
    os.environ[OVERRIDE] = ""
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
            "blood": subprocess.check_output(["blood", "--version"], text=True).strip(),
            "binary_bytes": {k: v.stat().st_size for k, v in binaries.items()},
            "repeats": args.repeats,
            "cases": cases,
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
