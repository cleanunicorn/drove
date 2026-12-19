"""Experimental inventory reader for the models list command only."""

from __future__ import annotations

import json
import os
import select
import selectors
import subprocess
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from drove.cli.output import warning
from drove.model_store import MMPROJ_RE, ModelEntry, ModelStore, is_within, validate_model_name

type Inventory = tuple[list[ModelEntry], list[str]]

_TIMEOUT = 10.0
_MAX_REPLY = 8 * 1024 * 1024


class _Entry(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    name: str
    primary: str
    total_bytes: int = Field(ge=0, le=2**63 - 1)


class _Reply(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    version: int = Field(ge=1, le=1)
    entries: list[_Entry]
    incomplete: list[str]


class _HelperError(Exception):
    """Fixed diagnostics only. Helper output may include private paths."""


def _request(helper: str, root: Path) -> bytearray:
    """Bound the entire exchange, including a stalled writer or an unterminated reply."""
    if not os.path.isabs(helper):
        raise _HelperError("set DROVE_GO_HELPER to an absolute executable path")
    data = json.dumps({"version": 1, "root": str(root.absolute())}, ensure_ascii=False).encode()
    reply = bytearray()
    deadline = time.monotonic() + _TIMEOUT
    with subprocess.Popen(
        [helper, "inventory"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as proc:
        assert proc.stdin and proc.stdout
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdin, selectors.EVENT_WRITE)
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not (events := selector.select(remaining)):
                        raise _HelperError("timed out")
                    for key, _ in events:
                        if key.fileobj is proc.stdin:
                            sent = os.write(key.fd, data[: select.PIPE_BUF])
                            data = data[sent:]
                            if not data:
                                selector.unregister(proc.stdin)
                                proc.stdin.close()
                            continue
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            if data or proc.wait(timeout=deadline - time.monotonic()) != 0:
                                raise _HelperError("helper failed")
                            return reply
                        reply.extend(chunk)
                        if len(reply) > _MAX_REPLY:
                            raise _HelperError("reply too large")
        finally:
            # Popen.__exit__ reaps the child, including on Ctrl-C or a protocol error.
            if proc.poll() is None:
                proc.kill()


def _valid_layout(name: str, rel: Path) -> bool:
    """Match the two store layouts without redoing selection or walking the tree."""
    if rel.is_absolute() or any(part.startswith(".") for part in rel.parts):
        return False
    suffix = rel.suffix.lower()
    if suffix == ".gguf" and MMPROJ_RE.search(rel.name):
        return False
    if len(rel.parts) == 1:
        return suffix == ".gguf" and rel.stem == name
    if suffix in {".tts", ".mlx"}:
        return rel.parent == Path(name)
    return suffix in {".gguf", ".onnx"} and rel.parent.is_relative_to(name)


def _read_go(root: Path) -> Inventory:
    reply = _Reply.model_validate_json(_request(os.environ.get("DROVE_GO_HELPER", ""), root))
    store = ModelStore(root)
    entries = []
    seen: set[Path] = set()
    for item in reply.entries:
        name = validate_model_name(item.name)
        rel = Path(item.primary)
        primary = root / rel
        # Capability detection also lists the parent directory. A link back into
        # the store must not authorize looking at siblings outside the store.
        if (
            rel.as_posix() != item.primary
            or rel in seen
            or not _valid_layout(name, rel)
            or (
                primary.parent != root
                and primary.is_symlink()
                and not is_within(root, primary.parent)
            )
            or not store.contains_primary_and_sidecar(primary)
            or not primary.is_file()
        ):
            raise _HelperError("invalid primary path")
        seen.add(rel)
        entries.append(ModelEntry(name, primary, item.total_bytes))
    return entries, [validate_model_name(name) for name in reply.incomplete]


def list_inventory(models_dir: Path) -> Inventory:
    """Opt into Go for one read. Keep other commands on the normal model store."""
    mode = os.getenv("DROVE_INVENTORY_IMPL", "python")
    store = ModelStore(models_dir)
    if mode == "python":
        return store.inventory()
    try:
        if mode not in {"compare", "go"}:
            raise _HelperError("unknown DROVE_INVENTORY_IMPL")
        candidate = _read_go(models_dir)
    except _HelperError as exc:
        reason = str(exc)
    except subprocess.TimeoutExpired:
        reason = "timed out"
    except OSError:
        reason = "could not run helper"
    except ValueError, RecursionError:
        reason = "invalid reply"
    else:
        if mode == "go":
            return candidate
        original = store.inventory()
        if original != candidate:
            differences = [
                f"{label} (Python {len(original[i])}, Go {len(candidate[i])})"
                for i, label in enumerate(("entries", "incomplete"))
                if original[i] != candidate[i]
            ]
            warning("Inventory mismatch in " + ", ".join(differences) + ". Using Python.")
        return original
    warning(f"Go inventory unavailable ({reason}). Using Python.")
    return store.inventory()
