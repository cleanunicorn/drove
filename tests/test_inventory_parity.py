"""Run the Go binary directly so a Python fallback cannot mask a broken reader."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from drove.download_state import MANIFEST_NAME, write_state
from drove.model_config import DownloadInfo, save_download_info
from drove.model_store import ModelStore

pytestmark = pytest.mark.skipif(
    "DROVE_TEST_GO_HELPER" not in os.environ,
    reason="set DROVE_TEST_GO_HELPER to the absolute path of a built drove-helper",
)


def _file(path: Path, data: bytes = b"GGUF") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _tree(directory: Path) -> dict[Path, tuple[int, int, Path | bytes | None]]:
    """Include the link targets and outside files in the sandbox, ignoring access times."""
    snapshot = {}
    for path in directory.rglob("*"):
        stat = path.lstat()
        if path.is_symlink():
            content: Path | bytes | None = path.readlink()
        else:
            content = path.read_bytes() if path.is_file() else None
        snapshot[path.relative_to(directory)] = (stat.st_mode, stat.st_mtime_ns, content)
    return snapshot


def _assert_parity(root: Path) -> None:
    helper = Path(os.environ["DROVE_TEST_GO_HELPER"])
    assert helper.is_absolute() and helper.is_file(), f"Invalid DROVE_TEST_GO_HELPER: {helper}"
    before = _tree(root.parent)
    store = ModelStore(root)
    entries, incomplete = store.inventory()
    for entry in entries:
        assert store.resolve(entry.name) == entry.primary
    expected = {
        "version": 1,
        "entries": [
            {
                "name": e.name,
                "primary": e.primary.relative_to(root).as_posix(),
                "total_bytes": e.total_bytes,
            }
            for e in entries
        ],
        "incomplete": incomplete,
    }

    result = subprocess.run(
        [helper, "inventory"],
        input=json.dumps({"version": 1, "root": str(root)}).encode(),
        capture_output=True,
        timeout=10,
    )
    assert _tree(root.parent) == before
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == expected


def test_missing_then_empty_store(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _assert_parity(root)
    root.mkdir()
    _assert_parity(root)


def test_names_layouts_and_ordering(tmp_path: Path) -> None:
    root = tmp_path / "my 模型"
    for name in (
        "legacy.gguf",
        "legacy.gguf.gguf",
        "model..v2.gguf",
        "trailing..gguf",
        "org/Qwen:Q4_K_M/模型.gguf",
        "org/abc/a.gguf",
        "org-other/model.gguf",
        "raw/model.safetensors",
        "raw/weights/shard.gguf",
        "hidden/.cache/bad.gguf",
        "good/.partial/a.gguf",
        "good/b.gguf",
        "bad name.gguf",
        "org/-flag/weights.gguf",
        "模型/model.gguf",
        ".hidden/m.gguf",
        "invalid name/m-00001-of-00002.gguf",
    ):
        _file(root / name)
    _assert_parity(root)


def test_primary_format_priority_and_sizes(tmp_path: Path) -> None:
    root = tmp_path / "models"
    for name in (
        "speech/encoder.onnx",
        "speech/decoder.onnx",
        "speech/vocab.txt",
        "speech/mmproj.gguf",
        "mixed/model.onnx",
        "mixed/weights.GGUF",
        "mixed/backup/model.tts",
        "mixed/backup/model.mlx",
        "mlx/main.mlx",
        "mlx/a.gguf",
        "voice/main.TTS",
        "voice/a.mlx",
        "voice/weights/model.safetensors",
        "projector/AA-MMPROJ.GGUF",
        "mmproj-flat.gguf",
        "raw/model.bin",
        "cache/.cache/huggingface/a.gguf",
    ):
        _file(root / name, name.encode())
    write_state(root / "voice", "complete", {"weights/model.safetensors": 0})
    _assert_parity(root)


def test_sidecar_selection_and_fallback(tmp_path: Path) -> None:
    root = tmp_path / "models"
    for folder in ("preferred", "stale", "broken", "undecodable", "missing-repo"):
        _file(root / folder / "a.gguf")
        _file(root / folder / "z.gguf")
    save_download_info(
        root / "preferred/z.gguf",
        DownloadInfo(repo_id="org/m", files=["mmproj-F16.gguf", "remote/z.gguf"]),
    )
    save_download_info(root / "stale/z.gguf", DownloadInfo(repo_id="org/m", files=["old.gguf"]))
    _file(root / "broken/z.toml", b"[download")
    _file(root / "undecodable/z.toml", b"\xff")
    _file(root / "missing-repo/z.toml", b'[download]\nfiles = ["z.gguf"]')
    _assert_parity(root)


def test_download_records(tmp_path: Path) -> None:
    root = tmp_path / "models"
    for folder in ("org/done", "short", "missing", "stale", "corrupt", "unsafe", "symlink"):
        _file(root / folder / "m.gguf")
    write_state(root / "org/done", "complete", {"m.gguf": 4})
    write_state(root / "short", "complete", {"m.gguf": 10})
    write_state(root / "missing", "complete", {"m.gguf": 4, "vocab": 0})
    write_state(root / "stale", "complete", {})
    _file(root / "corrupt" / MANIFEST_NAME, b"{")
    write_state(root / "unsafe", "complete", {"m.gguf": 4, "../short/m.gguf": 4})
    (root / "symlink" / MANIFEST_NAME).symlink_to(root / "org/done" / MANIFEST_NAME)
    for folder, size in (("null", None), ("boolean", True), ("negative", -1), ("string", "1")):
        _file(root / folder / "m.gguf", b"w")
        payload = {"version": 1, "state": "complete", "files": {"m.gguf": size}}
        _file(root / folder / MANIFEST_NAME, json.dumps(payload).encode())
    _file(root / "org/early/.cache/partial")
    write_state(root / "org/early", "incomplete", {"m.gguf": 0})
    _file(root / "nested/weights/m.gguf")
    write_state(root / "nested", "incomplete", {"weights/m.gguf": 4})
    _file(root / "extra/m.gguf")
    _file(root / "extra/data/vocab")
    write_state(root / "extra", "complete", {"m.gguf": 4, "./data//vocab": 4})
    _assert_parity(root)


def test_shards_and_aliases(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _file(root / "vision/mmproj.gguf")
    _file(root / "vision/m-00001-of-00002.gguf")
    _file(root / "vision/m-00002-of-00002.gguf")
    _file(root / "flat-00002-of-00002.gguf")
    first = _file(root / "partial/m-00001-of-00003.gguf")
    _file(root / "partial/m-00003-of-00003.gguf")
    (root / "alias.gguf").symlink_to(first)
    _file(root / "escape/m-00001-of-00002.gguf")
    (root / "escape/m-00002-of-00002.gguf").symlink_to(_file(tmp_path / "outside.gguf"))
    _assert_parity(root)


def test_symlink_containment_and_target_records(tmp_path: Path) -> None:
    root = tmp_path / "models"
    real = _file(root / "real/m.gguf")
    real.with_suffix(".toml").symlink_to(_file(root / "shared.toml", b"ctx_size = 512"))
    (root / "alias-dir").symlink_to(real.parent)
    (root / "alias.gguf").symlink_to("real/m.gguf")
    outside = _file(tmp_path / "outside/m.gguf")
    (root / "escaping-dir").symlink_to(outside.parent)
    (root / "escaping.gguf").symlink_to(outside)
    _file(root / "multi/a.gguf")
    _file(root / "multi/b.gguf")
    (root / "multi/a.toml").symlink_to(_file(tmp_path / "outside.toml"))
    _file(root / "dangling.gguf")
    (root / "dangling.toml").symlink_to(tmp_path / "absent.toml")
    (root / "unfinished.gguf").symlink_to(_file(root / "target/m.gguf"))
    write_state(root / "target", "incomplete", {"m.gguf": 4})
    _assert_parity(root)
    linked = tmp_path / "linked"
    linked.symlink_to(root)
    _assert_parity(linked)


def test_aliases_preserve_complete_records(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _file(root / "real/weights/m.gguf")
    write_state(root / "real", "complete", {"weights/m.gguf": 4})
    (root / "alias").symlink_to("real")
    (root / "org").mkdir()
    (root / "org/relative").symlink_to("../real")
    (root / "org/absolute").symlink_to(root / "real")
    _assert_parity(root)


def test_dangling_sidecars(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _file(root / "relative.gguf")
    (root / "relative.toml").symlink_to("missing.toml")
    _file(root / "absolute.gguf")
    (root / "absolute.toml").symlink_to(root / "missing.toml")
    _file(root / "multi/a.gguf")
    _file(root / "multi/b.gguf")
    (root / "multi/a.toml").symlink_to("../missing/sub/dangling.toml")
    _assert_parity(root)


def test_model_root_with_escaping_or_dangling_weight(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _file(root / "nested/script/a.gguf")
    (root / "nested/escape.gguf").symlink_to(_file(tmp_path / "outside/m.gguf"))
    _file(root / "dangling/script/b.gguf")
    (root / "dangling/missing.gguf").symlink_to("absent.gguf")
    _assert_parity(root)
