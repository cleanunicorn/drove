"""Supervise the Clef-2 GGUF backbone and NetProjects decision server."""

from __future__ import annotations

import argparse
import http.client
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import FrameType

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


def main() -> None:
    parser = argparse.ArgumentParser()
    for flag in ("llama", "clef", "gguf", "name", "host", "ctx"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu-layers")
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
    if args.gpu_layers is not None:
        backbone.extend(["-ngl", args.gpu_layers])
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
    try:
        children.append(subprocess.Popen(backbone, env={**os.environ, "CLEF2_EMBD_OUT_BASE": "1"}))
        while not stopping:
            for child, label in zip(children, ("llama-server", "clef2"), strict=False):
                if child.poll() is not None and not stopping:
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


if __name__ == "__main__":
    main()
