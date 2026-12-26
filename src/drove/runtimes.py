"""Local llama-server registry. Serving never provisions or mutates a runtime."""

from __future__ import annotations

import fcntl
import hashlib
import mmap
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel

from drove.atomic_write import write_text_atomic
from drove.config import Config

CLEF_HEAD_REVISION = "76d7a1c63a26bfe78631af11d55709f0b022d50d"


def clef_head(root: Path) -> Path:
    folder = f"clef-{CLEF_HEAD_REVISION}-{sys.implementation.cache_tag}"
    return root / "heads" / folder / "clef2.py"


Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}$")]
Backend = Literal["cpu", "cuda", "rocm", "metal", "vulkan", "sycl"]
Channel = Literal["recommended", "manual", "latest", "nightly"]


def check_name(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}", name):
        raise ValueError(f"Invalid runtime name: {name!r}")
    return name


class Recipe(BaseModel):
    """Only explicit CLI operations may execute a recipe."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    backend: Backend = "cpu"
    clef: bool = False
    flags: list[str] = Field(default_factory=list)
    from_catalog: bool = False
    patch_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    archive: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class Manifest(BaseModel):
    schema_version: Literal[1] = 1
    profile: Name
    recipe: Recipe
    fingerprint: str
    platform: str
    toolchain: dict[str, str]
    version: str
    files: dict[str, str]
    # Older builds only recorded the commit. The repository isn't part of build identity.
    git_source: str | None = None


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    active: Name
    previous: Name | None = None
    pinned: bool = False
    channel: Channel = "recommended"


class Registry(RootModel[dict[Name, Selection]]):
    pass


def host() -> str:
    return f"{platform.system()}-{platform.machine()}"


@lru_cache(maxsize=1)
def cpu_signature() -> str:

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        return hashlib.sha256(
            "\n".join(
                line
                for line in cpuinfo.read_text().split("\n\n")[0].splitlines()
                if line.startswith(("model name", "flags", "Features", "CPU part"))
            ).encode()
        ).hexdigest()
    return platform.processor()


def compatible(manifest: Manifest) -> bool:
    return manifest.platform == host() and (
        "cpu" not in manifest.toolchain or manifest.toolchain["cpu"] == cpu_signature()
    )


def has_clef_patch(binary: Path) -> bool:
    # The environment switch lives in libllama, or in the executable for static builds.
    for path in (binary, *binary.parent.glob("libllama.*")):
        if path.is_file() and not path.is_symlink() and path.stat().st_size:
            with (
                path.open("rb") as stream,
                mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data,
            ):
                if data.find(b"CLEF2_EMBD_OUT_BASE") >= 0:
                    return True
    return False


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(directory: Path) -> dict[str, str]:
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() and not path.resolve(strict=True).is_relative_to(directory.resolve()):
            raise ValueError(f"External runtime symlink: {path.name}")
        if path.is_file():
            files[str(path.relative_to(directory))] = digest(path)
    return files


def probe(binary: Path, recipe: Recipe) -> str:
    def run(option: str) -> str:
        result = subprocess.run(
            [binary, option],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
            text=True,
            errors="replace",
        )
        if result.returncode:
            raise ValueError(f"{binary.name} {option} failed: {result.stdout[-500:]}")
        return result.stdout

    version = run("--version")
    help_text = run("--help")
    if not version.strip() or "--port" not in help_text:
        raise ValueError("Invalid llama-server version or help output")
    if recipe.clef and not all(s in help_text for s in ("--embeddings", "--pooling")):
        raise ValueError("Clef requires embedding and pooling support")
    if recipe.clef and not has_clef_patch(binary):
        raise ValueError("Missing Clef embedding patch in runtime")
    if recipe.backend != "cpu":
        devices = run("--list-devices")
        kinds = {
            "rocm": "ROCm|HIP",
            "metal": "MTL|Metal",
            "cuda": "CUDA",
            "vulkan": "Vulkan",
            "sycl": "SYCL",
        }
        if not re.search(rf"^\s*(?:{kinds[recipe.backend]})\d*:", devices, re.I | re.M):
            raise ValueError(f"No {recipe.backend} device reported by llama-server --list-devices")
    return next(
        (s for s in version.splitlines() if "version:" in s), version.strip().splitlines()[0]
    )


class RuntimeStore:
    def __init__(self, root: Path):
        self.root = root.absolute()
        self.builds = self.root / "builds"
        self.source_cache = self.root / "source.git"
        self.index = self.root / "registry.json"

    def read(self) -> dict[str, Selection]:
        if not self.index.exists():
            return {}
        return Registry.model_validate_json(self.index.read_bytes()).root

    def save(self, state: dict[str, Selection]) -> None:
        write_text_atomic(self.index, Registry(state).model_dump_json(indent=2) + "\n")

    @contextmanager
    def lock(self) -> Iterator[None]:
        # Only writers serialize. A slow build never stalls a model load.
        self.builds.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def directory(self, key: str) -> Path:
        path = self.builds / check_name(key)
        if path.is_symlink():
            raise ValueError(f"Invalid runtime directory: {key}")
        return path

    def manifest(self, key: str) -> Manifest:
        path = self.directory(key) / "manifest.json"
        if not path.is_file():
            raise ValueError(f"Missing runtime {key}. Run 'drove runtime doctor'.")
        return Manifest.model_validate_json(path.read_bytes())

    def keys(self) -> list[str]:
        return sorted(
            p.name
            for p in self.builds.glob("*")
            if not p.name.startswith(".") and not p.is_symlink() and (p / "manifest.json").is_file()
        )

    def binary(self, key: str) -> Path:
        return self.directory(key) / "bin" / "llama-server"

    def verify(self, key: str) -> Manifest:
        manifest = self.manifest(key)
        if not compatible(manifest) or inventory(self.directory(key) / "bin") != manifest.files:
            raise ValueError(f"Runtime {key} has incompatible or changed files")
        probe(self.binary(key), manifest.recipe)
        return manifest

    def provision(
        self,
        profile: str,
        recipe: Recipe,
        toolchain: dict[str, str],
        populate: Callable[[Path], str | None],
        *,
        before_activate: Callable[[], object] | None = None,
        force: bool = False,
        channel: Channel | None = None,
        expected: str | None = None,
    ) -> str:
        check_name(profile)
        if profile in ("system", "auto", "managed"):
            raise ValueError("Reserved runtime profile name")
        fingerprint = hashlib.sha256(
            repr((recipe.model_dump_json(), host(), sorted(toolchain.items()))).encode()
        ).hexdigest()
        with self.lock():
            state = self.read()
            old = state.get(profile)
            if expected and (not old or old.active != expected):
                raise ValueError("Runtime changed during planning. Retry the command.")
            if old and old.pinned:
                raise ValueError(f"{profile} is pinned. Unpin it first.")
            if not force:
                candidates = self.keys()
                if old and old.active in candidates:
                    candidates.remove(old.active)
                    candidates.insert(0, old.active)
                for key in candidates:
                    try:
                        entry = self.manifest(key)
                    except ValueError, OSError:
                        # A damaged older build must not prevent a new installation.
                        continue
                    if entry.profile == profile and entry.fingerprint == fingerprint:
                        try:
                            self.verify(key)
                        except ValueError, OSError, subprocess.SubprocessError:
                            continue
                        break
                else:
                    key = ""
            else:
                key = ""
            if not key:
                key = f"{fingerprint[:16]}-{uuid.uuid4().hex[:12]}"
                with tempfile.TemporaryDirectory(dir=self.builds, prefix=".stage-") as tmp:
                    stage = Path(tmp)
                    git_source = populate(stage / "bin")
                    files = inventory(stage / "bin")
                    version = probe(stage / "bin" / "llama-server", recipe)
                    manifest = Manifest(
                        profile=profile,
                        recipe=recipe,
                        fingerprint=fingerprint,
                        platform=host(),
                        toolchain=toolchain,
                        version=version,
                        files=files,
                        git_source=git_source,
                    )
                    write_text_atomic(stage / "manifest.json", manifest.model_dump_json(indent=2))
                    stage.rename(self.directory(key))
            if before_activate:
                before_activate()
            if old and old.active == key:
                selected = old
            else:
                selected = Selection(active=key, previous=old.active if old else None)
            selected.channel = channel or (old.channel if old else "recommended")
            state[profile] = selected
            self.save(state)
            return key

    def switch(self, profile: str, action: str, key: str | None = None) -> str:
        with self.lock():
            state = self.read()
            if profile not in state:
                raise ValueError(f"Unknown runtime profile: {profile}")
            item = state[profile]
            if action == "rollback":
                if item.pinned:
                    raise ValueError("Unpin the runtime before rollback")
                key = item.previous
                if not key:
                    raise ValueError("No previous runtime")
            if key and key != item.active:
                if self.manifest(key).profile != profile:
                    raise ValueError("Build belongs to a different profile")
                self.verify(key)
                item.active, item.previous = key, item.active
            item.pinned = action == "pin"
            self.save(state)
            return item.active

    def collect(self, *, apply: bool, key: str | None = None) -> list[str]:
        with self.lock():
            state = self.read()
            protected = {k for s in state.values() for k in (s.active, s.previous)}
            removed = []
            for name in self.keys():
                if key is not None and key != name or name in protected:
                    continue
                try:
                    self.manifest(name)
                except ValueError, OSError:
                    # Leave unknown formats and damaged manifests for doctor.
                    continue
                path = self.directory(name)
                with (path / "manifest.json").open() as stream:
                    try:
                        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if apply:
                        shutil.rmtree(path)
                    removed.append(name)
            if key and not removed:
                raise ValueError("Build is unknown, active, reserved for rollback or in use")
            return removed


@lru_cache(maxsize=32)
def _system_works(exe: str, revision: tuple[int, int, int]) -> bool:
    try:
        result = subprocess.run([exe, "--help"], timeout=5, capture_output=True)
        return result.returncode == 0 and b"--port" in result.stdout + result.stderr
    except OSError, subprocess.SubprocessError:
        return False


def resolve_binary(config: Config, runtime: str | None = None, *, clef: bool = False) -> str:
    """Resolve locally on every start. Explicit paths take precedence in auto mode."""
    policy = runtime or config.runtime
    system = config.llama_server_bin
    override = os.getenv("DROVE_CLEF_LLAMA_SERVER_BIN") if clef else None
    if policy == "system":
        if clef and not override and system == "llama-server":
            raise ValueError("Set DROVE_CLEF_LLAMA_SERVER_BIN to a patched llama-server")
        return override or system
    store = RuntimeStore(config.runtimes_dir)
    if policy == "auto":
        if override:
            return override
        if not clef:
            if system != "llama-server" or not store.index.exists():
                return system
            exe = shutil.which(system)
            if exe:
                try:
                    stat = os.stat(exe)
                    if _system_works(exe, (stat.st_ino, stat.st_mtime_ns, stat.st_size)):
                        return system
                except OSError:
                    pass
    profile = ("clef" if clef else "default") if policy in ("auto", "managed") else policy
    item = store.read().get(check_name(profile))
    if item is None:
        if policy == "auto" and (not clef or system != "llama-server"):
            return system
        raise ValueError(f"No managed runtime '{profile}'. Run 'drove runtime install {profile}'.")
    manifest = store.manifest(item.active)
    if manifest.profile != profile or not compatible(manifest) or manifest.recipe.clef != clef:
        raise ValueError(f"Incompatible runtime profile: {profile}")
    binary = store.binary(item.active)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"Missing executable in {profile}. Run 'drove runtime doctor'.")
    return str(binary)


@contextmanager
def lease(config: Config, binary: str | None) -> Iterator[tuple[int, ...]]:
    """Pass a shared lock into the process so GC cannot unlink a live build."""
    if binary and Path(binary).parent.parent.parent == config.runtimes_dir.absolute() / "builds":
        path = Path(binary).parent.parent / "manifest.json"
        with path.open() as stream:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            if not path.is_file():
                raise ValueError("Runtime removed during startup. Retry the request.")
            yield (stream.fileno(),)
    else:
        yield ()


def diagnostic_binary(config: Config, runtime: str | None = None) -> str:
    """Keep non-GGUF backends available when the configured llama runtime is missing."""
    try:
        return resolve_binary(config, runtime)
    except OSError, ValueError:
        return ""
