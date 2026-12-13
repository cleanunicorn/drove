"""Supervise the Clef-2 GGUF backbone and NetProjects decision server."""

from __future__ import annotations

import argparse
import http.client
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import FrameType
from typing import BinaryIO

from drove.backend import CLEF_FILES


def validate_files(gguf: Path, models_dir: Path, ctx: int | None) -> None:
    if gguf.suffix.lower() != ".gguf":
        raise ValueError("The clef backend requires a GGUF model")
    if ctx is not None and ctx <= 0:
        raise ValueError("Clef ctx_size must be positive")
    for name in CLEF_FILES:
        path = gguf.with_name(name)
        if not path.is_file() or not path.resolve().is_relative_to(models_dir.resolve()):
            raise ValueError(f"Clef requires {name} beside the GGUF inside the models directory")


def _ready(port: int) -> bool:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", "/health")
        return conn.getresponse().status == 200
    except OSError, http.client.HTTPException:
        return False
    finally:
        conn.close()


def _watch_gpu_errors(stream: BinaryIO, failed: threading.Event) -> None:
    """Forward stderr without buffering the log, remembering GPU allocation errors."""
    with stream:
        for line in stream:
            sys.stderr.buffer.write(line)
            sys.stderr.buffer.flush()
            if re.search(rb"cuda|hip|vulkan|metal|gpu|sycl|rocm", line, re.I) and re.search(
                rb"out of memory|failed to alloc|allocat(?:ion|e) failed|"
                rb"cudaMalloc failed|hipMalloc failed|out_of_device_memory",
                line,
                re.I,
            ):
                failed.set()


def main() -> None:
    parser = argparse.ArgumentParser()
    for flag in ("llama", "clef", "gguf", "name", "host", "ctx"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu-layers")
    parser.add_argument("--fit", choices=("on", "off"))
    parser.add_argument("--fit-target")
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        if port == args.port:
            with socket.socket() as other:
                other.bind(("127.0.0.1", 0))
                port = other.getsockname()[1]

    # The head consumes a hidden state for every token in a single batch.
    backbone = [
        args.llama,
        "-m",
        args.gguf,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--embeddings",
        "--pooling",
        "none",
        "-np",
        "1",
        "-c",
        args.ctx,
        "-b",
        args.ctx,
        "-ub",
        args.ctx,
    ]
    cpu = [*backbone, "--fit", "off", "--device", "none", "-ngl", "0"]
    if args.gpu_layers is not None:
        backbone.extend(["-ngl", args.gpu_layers])
    elif args.fit:
        backbone.extend(["--fit", args.fit])
        if args.fit_target:
            backbone.extend(["--fit-target", args.fit_target])
    head = [
        args.clef,
        "serve",
        "--gguf",
        args.gguf,
        "--head-dir",
        str(Path(args.gguf).parent),
        "--llama-url",
        f"http://127.0.0.1:{port}",
        "--name",
        args.name,
        "--max-length",
        args.ctx,
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.clef.endswith(".py"):
        head[:0] = [sys.executable, "-I"]
    # The manager owns the startup deadline and signals the entire group on
    # unload. If either child fails independently, reap its sibling as well.
    stopping = False

    def stop(signum: int, frame: FrameType | None) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    children: list[subprocess.Popen[bytes]] = []
    watcher: threading.Thread | None = None
    try:
        env = {**os.environ, "CLEF2_EMBD_OUT_BASE": "1"}
        retry = args.fit == "on" and args.gpu_layers is None
        failed = threading.Event()
        child = subprocess.Popen(backbone, env=env, stderr=subprocess.PIPE if retry else None)
        children.append(child)
        if child.stderr is not None:
            watcher = threading.Thread(
                target=_watch_gpu_errors, args=(child.stderr, failed), daemon=True
            )
            watcher.start()
        while not stopping:
            for child, label in zip(children, ("llama-server", "clef2"), strict=False):
                if child.poll() is None or stopping:
                    continue
                if retry and len(children) == 1 and watcher is not None:
                    watcher.join(timeout=1)
                    if failed.is_set() and not stopping:
                        print(
                            "Clef GPU allocation failed. Retrying once on CPU.",
                            file=sys.stderr,
                            flush=True,
                        )
                        retry = False
                        children[0] = subprocess.Popen(cpu, env=env)
                        break
                raise SystemExit(f"Clef {label} exited unexpectedly ({child.returncode})")
            if len(children) == 1 and _ready(port) and not stopping:
                children.append(subprocess.Popen(head))
            time.sleep(0.2)
    finally:
        for child in children:
            child.terminate()
        for child in children:
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if watcher is not None:
            watcher.join(timeout=1)


if __name__ == "__main__":
    main()
