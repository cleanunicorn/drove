"""Blood reader for GGUF key/value metadata."""

from __future__ import annotations

import logging
import os
import subprocess
from collections import OrderedDict
from threading import Lock
from typing import Annotated, BinaryIO

from pydantic import BaseModel, ConfigDict, Field

from drove import gguf_binary

logger = logging.getLogger(__name__)


class GGUFHeader(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    protocol: int
    tensor_count: int
    tensor_offset: int
    strings: dict[str, str]
    integers: dict[str, Annotated[int, Field(gt=0, le=2**64 - 1)]]
    sliding_window: bool


# Tuning and the prompt-cache check ask about the same file independently.
# Share successful scans only. Neither open files nor mappings enter the cache.
HEADER_CACHE_SIZE = 8
type _HeaderKey = tuple[str, gguf_binary.FileRevision, gguf_binary.FileRevision]
_headers: OrderedDict[_HeaderKey, GGUFHeader] = OrderedDict()
_lock = Lock()


def read_header(
    source: BinaryIO, *, tensor_count: int, kv_count: int, cache_result: bool = True
) -> GGUFHeader | None:
    """Return None to let the Python reader handle unsupported files and helper failures."""
    try:
        stat = os.fstat(source.fileno())
        model = gguf_binary.file_revision(stat)
        # Allow one retry with a replacement after a launch failure.
        for _ in range(2):
            binary = gguf_binary.resolve_reader()
            if not binary:
                return None
            if not os.path.isabs(binary):
                raise ValueError("expected an absolute path")
            executable = gguf_binary.file_revision(os.stat(binary))
            key = binary, executable, model
            with _lock:
                if key in _headers:
                    _headers.move_to_end(key)
                    return _headers[key]

            # Map the same open file as the tensor reader even if a download
            # replaces the path during a scan or local rebuild.
            try:
                result = subprocess.run(
                    [binary, "/dev/fd/0"],
                    stdin=source,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=True,
                )
                break
            except (OSError, subprocess.CalledProcessError) as exc:
                if not gguf_binary.reject_unusable_reader(binary, executable, exc):
                    raise
        else:
            return None
        if len(result.stdout) > 1024 * 1024:
            raise ValueError("oversized reply")
        if result.stdout.strip() == b"null":
            # Python can still answer an early sliding-window query if a later
            # metadata entry is unreadable.
            logger.debug("Blood could not parse GGUF metadata, using Python")
            return None
        header = GGUFHeader.model_validate_json(result.stdout)
        # Each pair has at least a key length, a type tag and one value byte.
        if (
            header.protocol != 1
            or header.tensor_count != tensor_count
            or len(header.strings) + len(header.integers) > kv_count
            or not 24 + 13 * kv_count <= header.tensor_offset <= stat.st_size
            or (not kv_count and header.tensor_offset != 24)
            or gguf_binary.file_revision(os.fstat(source.fileno())) != model
        ):
            raise ValueError("inconsistent GGUF header")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        # Validation errors can include the model's full chat template.
        logger.warning(
            "Blood GGUF reader failed (%s). Check DROVE_GGUF_BLOOD_BIN. Using Python.",
            type(exc).__name__,
        )
        return None

    logger.debug("Read GGUF metadata with Blood")
    if cache_result:
        with _lock:
            _headers[key] = header
            if len(_headers) > HEADER_CACHE_SIZE:
                _headers.popitem(last=False)
    return header
