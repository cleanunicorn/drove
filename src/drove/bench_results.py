"""Saved ``drove tune --bench`` results, so a plan can be applied without rerunning it.

Each model keeps its latest verified result in one JSON file under
``benchmarks_dir``, named after the model. A result records what it was measured
on, and :meth:`Evidence.changes` explains when that no longer matches. Files are
identified relative to the model's own directory, so results survive a move of
``models_dir``. Raw ``extra_args`` can hold credentials and are never recorded.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
from collections.abc import Iterable, Mapping
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from drove.atomic_write import write_text_atomic
from drove.bench import BENCH_GROUPS, BenchReport
from drove.gguf import gguf_shard_paths
from drove.hardware import HardwareProfile
from drove.model_config import ModelConfig
from drove.model_store import ModelStore, validate_model_name

#: Settings that name files; absolute paths inside the store are saved as relative ones.
_PATH_KEYS = ("mmproj", "ple", "model_draft")

#: Reported memory totals drift slightly with kernel and driver updates.
_MEMORY_TOLERANCE = 0.02
_MEMORY_FIELDS = ("total_memory_bytes", "gpu_vram_bytes")


#: Bytes hashed at each of several places in a file; reading all of it takes minutes.
_SAMPLE_BYTES = 256 * 1024
_SAMPLE_COUNT = 16


class FileIdentity(BaseModel):
    """Size of a model file and a hash of samples spread over its content.

    Modification times are left out because copying does not always preserve them.
    """

    size: int
    sample: str

    @classmethod
    def of(cls, path: Path) -> FileIdentity:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            last = max(0, size - _SAMPLE_BYTES)
            for offset in sorted({last * i // (_SAMPLE_COUNT - 1) for i in range(_SAMPLE_COUNT)}):
                file.seek(offset)
                digest.update(file.read(_SAMPLE_BYTES))
        return cls(size=size, sample=digest.hexdigest())


class ServerBuild(BaseModel):
    """Identity of a ``llama-server`` executable."""

    path: str
    size: int
    mtime_ns: int


class Evidence(BaseModel):
    """What a benchmark ran on: model files, ``llama-server`` build and hardware."""

    #: Keyed by path relative to the model's directory.
    files: dict[str, FileIdentity]
    server: ServerBuild
    hardware: HardwareProfile

    @classmethod
    def capture(
        cls, primary: Path, companions: Iterable[Path], server: str, hardware: HardwareProfile
    ) -> Evidence:
        """Record the current state; raises ``OSError`` when a file cannot be read."""
        root = primary.absolute().parent
        paths = [
            shard for path in (primary, *companions) for shard in gguf_shard_paths(path.absolute())
        ]
        binary = Path(server).expanduser().resolve()
        stat = binary.stat()
        return cls(
            files={Path(os.path.relpath(p, root)).as_posix(): FileIdentity.of(p) for p in paths},
            server=ServerBuild(path=str(binary), size=stat.st_size, mtime_ns=stat.st_mtime_ns),
            hardware=hardware,
        )

    def changes(self, current: Evidence) -> list[str]:
        """Explain every difference that invalidates measurements made on *self*."""
        reasons = []
        names = sorted(
            name
            for name in self.files.keys() | current.files.keys()
            if self.files.get(name) != current.files.get(name)
        )
        if names:
            reasons.append(f"the model files changed ({', '.join(names)})")
        old, new = self.server, current.server
        # The path alone proves nothing: an unchanged binary may have been moved.
        if (old.size, old.mtime_ns) != (new.size, new.mtime_ns):
            reasons.append(f"the llama-server build changed ({new.path})")
        if hardware := self.hardware_changes(current.hardware):
            reasons.append(f"the hardware changed ({', '.join(hardware)})")
        return reasons

    def hardware_changes(self, current: HardwareProfile) -> list[str]:
        changes = []
        for item in fields(HardwareProfile):
            was, now = getattr(self.hardware, item.name), getattr(current, item.name)
            if was == now or item.name == "gpu_warning":
                continue
            if item.name in _MEMORY_FIELDS and abs(was - now) <= _MEMORY_TOLERANCE * max(was, now):
                continue
            changes.append(f"{item.name}: {was} → {now}")
        return changes


class SavedBenchmark(BaseModel):
    """One verified benchmark plus the options needed to rebuild its tuning plan."""

    version: Literal[1] = 1
    created_at: datetime
    model: str
    kv_quant: bool = False
    perf_cores: int | None = None
    #: ``--fix`` and ``--bench-*`` arguments as given on the command line.
    fix: list[str] = []
    bench_arguments: list[str] = []
    #: Whether the plan locked weights in RAM, which depends on memory free at the time.
    lock_weights: bool = False
    #: Variable groups the run was asked to test.
    groups: list[str]
    evidence: Evidence
    report: BenchReport
    #: The last run over every group, kept when a partial run becomes the latest.
    full: SavedBenchmark | None = None

    @property
    def is_full(self) -> bool:
        return set(self.groups) >= set(BENCH_GROUPS)

    def rerun_command(self, drove_command: str) -> str:
        """Return the command that repeats this benchmark with the same options."""
        args = ["tune", self.model, "--bench", "--profile", self.report.workload]
        if self.kv_quant:
            args.append("--kv-quant")
        if self.perf_cores is not None:
            args.extend(["--perf-cores", str(self.perf_cores)])
        for spec in self.fix:
            args.extend(["--fix", spec])
        return f"{drove_command} {shlex.join([*args, *self.bench_arguments])}"

    def changed_baseline(self, baseline: Mapping[str, Any], locked: set[str]) -> list[str]:
        """Return settings that differ from the measured baseline, or that now block a winner."""
        old, new = self.report.baseline_settings, json.loads(json.dumps(baseline))
        # A setting that already has its winning value ends up the same either way.
        winners = {**dict.fromkeys(self.report.cleared_keys), **self.report.changed_settings}
        changed = {
            key
            for key in old.keys() | new.keys()
            if new.get(key) != old.get(key)
            and not (key in winners and new.get(key) == winners[key])
        }
        return sorted(changed | ((locked - set(self.report.fixed_keys)) & winners.keys()))

    def winners_in(self, config: ModelConfig) -> bool:
        """True when *config* already holds every setting the benchmark changed."""
        changed = self.report.changed_settings
        return (
            bool(changed or self.report.cleared_keys)
            and config.workload == self.report.workload
            and all(getattr(config, key, None) == value for key, value in changed.items())
            and all(getattr(config, key, None) is None for key in self.report.cleared_keys)
        )


def portable_settings(
    settings: Mapping[str, Any], primary: Path, models_dir: Path
) -> dict[str, Any]:
    """Copy *settings* with companion paths inside the store relative to the model."""
    root, store = primary.absolute().parent, models_dir.absolute()

    def relative(value: Any) -> Any:
        if isinstance(value, list):
            return [relative(item) for item in value]
        if isinstance(value, str) and Path(value).is_absolute():
            if Path(value).is_relative_to(store):
                return Path(os.path.relpath(value, root)).as_posix()
        return value

    return {k: relative(v) if k in _PATH_KEYS else v for k, v in settings.items()}


def portable_report(report: BenchReport, primary: Path, models_dir: Path) -> BenchReport:
    """Copy *report* without absolute paths in any settings that can be written back."""

    def portable(settings: Mapping[str, Any]) -> dict[str, Any]:
        return portable_settings(settings, primary, models_dir)

    return replace(
        report,
        fixed_values=portable(report.fixed_values),
        baseline_settings=portable(report.baseline_settings),
        recommended_settings=portable(report.recommended_settings),
        changed_settings=portable(report.changed_settings),
    )


def local_model_name(models_dir: Path, name: str) -> str:
    """Return the store's own name for *name*, which may be a Hugging Face alias."""
    root = ModelStore(models_dir).find_root(name)
    if root is None:
        return name
    relative = root.relative_to(models_dir)
    return (relative if root.is_dir() else relative.with_suffix("")).as_posix()


def result_path(benchmarks_dir: Path, model: str) -> Path:
    return benchmarks_dir / f"{validate_model_name(model)}.json"


def save_result(benchmarks_dir: Path, result: SavedBenchmark) -> SavedBenchmark:
    """Make *result* the model's latest one and return what was saved.

    A partial run keeps the last full result next to it.
    """
    path = result_path(benchmarks_dir, result.model)
    if not result.is_full:
        try:
            previous = load_result(benchmarks_dir, result.model)
        except OSError, ValueError:
            previous = None
        if previous is not None:
            full = previous.model_copy(update={"full": None}) if previous.is_full else previous.full
            result = result.model_copy(update={"full": full})
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(_to_json(result), indent=2) + "\n")
    return result


def _to_json(result: SavedBenchmark) -> dict[str, Any]:
    data = result.model_dump(mode="json", exclude={"report", "full"})
    data["report"] = result.report.to_json_dict()
    data["full"] = _to_json(result.full) if result.full is not None else None
    return data


def load_result(benchmarks_dir: Path, model: str) -> SavedBenchmark | None:
    """Return the saved result, or None without one; raises ``ValueError`` if it is unusable."""
    try:
        text = result_path(benchmarks_dir, model).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    result = SavedBenchmark.model_validate_json(text)
    for saved in (result, result.full):
        if saved is None:
            continue
        if not saved.report.verified:
            raise ValueError("the benchmark was not verified")
        # The values go straight into a sidecar, so reject ones it could not load again.
        ModelConfig.model_validate(saved.report.changed_settings)
    return result
