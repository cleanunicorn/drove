"""One disposable 'models config' process for the experimental Python and Go baselines."""

import sys
from functools import cache
from pathlib import Path

from drove import gguf
from drove.cli import app, models
from scripts.gguf.bench import read


def main(reader: str) -> None:
    @cache
    def scan(path: Path) -> tuple[gguf.ModelMetadata, bool]:
        result = read(path, None if reader == "python" else Path(reader))
        if result is None:
            raise ValueError(f"{reader} could not read {path}")
        return result

    gguf.read_model_metadata = lambda path: scan(path)[0]
    models.uses_sliding_window_attention = lambda path: scan(path)[1]
    app(["models", "config", "benchmark"], prog_name="drove", standalone_mode=False)
    if (scan.cache_info().misses, scan.cache_info().hits) != (1, 1):
        raise RuntimeError("Expected the two CLI lookups to share exactly one scan")


if __name__ == "__main__":
    main(sys.argv[1])
