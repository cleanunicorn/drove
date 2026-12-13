"""Explicit, CLI-only provisioning of llama.cpp. No shell or model-supplied flags."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import httpx

from drove.hardware import detect_hardware
from drove.runtimes import Backend, Channel, Recipe, RuntimeStore, check_name, cpu_signature, digest

UPSTREAM = "https://github.com/ggml-org/llama.cpp.git"
DEFAULT_COMMIT = "62e9a6c5690a52758c4c0e0ae2512b3f5ddb6d1c"
CLEF_COMMIT = "72a780e6a6b5e64aee96379f67765760003d7948"
# NetProjects' Apache-2.0 patch from netprojects/Clef-2-GGUF, revision 76d7a1c6.
PATCH = Path(__file__).with_name("clef2-embd-out.patch")
BACKENDS = {
    "cpu": "CPU",
    "cuda": "CUDA",
    "rocm": "HIP",
    "metal": "METAL",
    "vulkan": "VULKAN",
    "sycl": "SYCL",
}


def output(*cmd: str) -> str:
    return subprocess.check_output(cmd, text=True, timeout=60).strip()


def auto_backend() -> Backend:
    hw = detect_hardware()
    if hw.is_apple_silicon:
        return "metal"
    return hw.gpu_backend or "cpu"


def resolve_ref(ref: str, source: str = UPSTREAM) -> str:
    if re.fullmatch("[0-9a-f]{40}", ref):
        return ref
    if not re.fullmatch(r"b[0-9]+|latest|nightly", ref):
        raise ValueError("Use a full commit SHA, bNNNN tag, latest or nightly")
    if ref == "nightly":
        return output("git", "ls-remote", "--exit-code", source, "HEAD").split()[0]
    tags = output("git", "ls-remote", "--tags", source, "refs/tags/b*")
    commits = {name: sha for sha, name in (line.split() for line in tags.splitlines())}
    if ref == "latest":
        numbers = [int(name[11:]) for name in commits if re.fullmatch("refs/tags/b[0-9]+", name)]
        if not numbers:
            raise ValueError("No upstream build tags")
        ref = f"b{max(numbers)}"
    tag = f"refs/tags/{ref}"
    if tag not in commits:
        raise ValueError(f"Unknown upstream tag {ref}")
    return commits.get(tag + "^{}", commits[tag])


def recommended(store: RuntimeStore, profile: str, backend: Backend) -> Recipe:
    # Optional separately distributed, user-trusted recipes. Never read from models_dir.
    path = store.root / "recipes" / f"{check_name(profile)}.json"
    if path.exists():
        return Recipe.model_validate_json(path.read_bytes()).model_copy(
            update={"from_catalog": True}
        )
    clef = profile == "clef"
    return Recipe(
        commit=CLEF_COMMIT if clef else DEFAULT_COMMIT,
        backend=backend,
        clef=clef,
        patch_sha256=digest(PATCH) if clef else None,
    )


def upgrade(
    store: RuntimeStore, profile: str, recipe: Recipe, channel: Channel, source: str = UPSTREAM
) -> Recipe:
    if channel == "manual":
        return recipe
    if channel == "recommended":
        updated = recommended(store, profile, recipe.backend)
        if recipe.from_catalog and not updated.from_catalog:
            raise ValueError(f"Missing recommendation for {profile}. Restore its recipe first.")
        if updated.clef != recipe.clef:
            raise ValueError(f"Recipe for {profile} changed model capability")
        return updated
    if recipe.clef or recipe.archive:
        raise ValueError("Patched builds and prebuilt archives require a reviewed recipe")
    return recipe.model_copy(update={"commit": resolve_ref(channel, source)})


def toolchain(recipe: Recipe) -> dict[str, str]:
    if recipe.archive:
        return {}
    tools = ["cmake", os.getenv("CXX", "c++"), os.getenv("CC", "cc")]
    gpu_tool = {"cuda": "nvcc", "rocm": "hipcc", "vulkan": "glslc", "sycl": "icpx"}
    if recipe.backend in gpu_tool:
        tools.append(gpu_tool[recipe.backend])
    versions = {tool: output(tool, "--version") for tool in tools}
    versions["cpu"] = cpu_signature()
    if recipe.backend == "cuda" and shutil.which("nvidia-smi"):
        versions["gpu"] = output(
            "nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"
        )
    return versions


def apply_clef_patch(store: RuntimeStore, recipe: Recipe, src: Path) -> None:
    # Preserve the exact patch for offline rebuilds across Drove upgrades.
    patch = store.root / "patches" / f"{recipe.patch_sha256}.patch"
    if not patch.exists() and digest(PATCH) == recipe.patch_sha256:
        patch.parent.mkdir(exist_ok=True)
        from drove.atomic_write import write_text_atomic

        write_text_atomic(patch, PATCH.read_text())
    if not patch.is_file() or digest(patch) != recipe.patch_sha256:
        raise ValueError(f"Missing or damaged Clef patch {recipe.patch_sha256}")
    # git apply silently ignores paths outside a containing checkout's prefix.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(src.parent.resolve())
    subprocess.run(["git", "apply", str(patch)], cwd=src, env=env, check=True)
    if "CLEF2_EMBD_OUT_BASE" not in (src / "src/models/qwen4exp.cpp").read_text():
        raise ValueError("Clef patch did not modify qwen4exp.cpp")


def compile_server(
    store: RuntimeStore, recipe: Recipe, target: Path, source: str, jobs: int, offline: bool
) -> None:
    cache = store.root / "source.git"
    if not cache.exists():
        subprocess.run(["git", "init", "--bare", str(cache)], check=True)
    git = ["git", "-C", str(cache)]
    if subprocess.run(
        [*git, "cat-file", "-e", recipe.commit + "^{commit}"], stderr=subprocess.DEVNULL
    ).returncode:
        if offline and not Path(source).is_dir():
            raise ValueError("Source commit is not cached. Supply a local --source checkout.")
        subprocess.run([*git, "fetch", "--depth=1", source, recipe.commit], check=True)
        subprocess.run(
            [*git, "update-ref", f"refs/drove/{recipe.commit}", recipe.commit], check=True
        )
    with tempfile.TemporaryDirectory(dir=store.root) as tmp:
        src = Path(tmp) / "src"
        build = Path(tmp) / "build"
        src.mkdir()
        # A separate index keeps each build isolated from other revisions.
        subprocess.run(
            [*git, "--work-tree", str(src), "checkout", "-f", recipe.commit, "--", "."],
            check=True,
            env={**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")},
        )
        if recipe.clef:
            apply_clef_patch(store, recipe, src)
        flags = [f"-DGGML_{key}=OFF" for key in BACKENDS.values() if key != "CPU"]
        flags += [f"-DGGML_{BACKENDS[recipe.backend]}=ON", "-DGGML_NATIVE=ON"]
        flags += [f"-D{flag}" for flag in recipe.flags]
        origin = "@loader_path" if platform.system() == "Darwin" else "$ORIGIN"
        flags += [
            "-DCMAKE_BUILD_TYPE=Release",
            "-DLLAMA_BUILD_UI=OFF",
            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"
            if offline
            else "-DFETCHCONTENT_FULLY_DISCONNECTED=OFF",
            "-DLLAMA_USE_PREBUILT_UI=OFF",
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            f"-DCMAKE_INSTALL_RPATH={origin}",
            f"-DLLAMA_BUILD_COMMIT={recipe.commit[:9]}",
        ]
        gen = ["-G", "Ninja"] if shutil.which("ninja") else []
        subprocess.run(["cmake", "-S", str(src), "-B", str(build), *gen, *flags], check=True)
        subprocess.run(
            ["cmake", "--build", str(build), "--target", "llama-server", "-j", str(jobs)],
            check=True,
        )
        shutil.copytree(build / "bin", target, symlinks=True)


def unpack(recipe: Recipe, target: Path, offline: bool) -> None:
    if not recipe.archive or not recipe.sha256:
        raise ValueError("A prebuilt runtime requires an archive and SHA-256")
    archive = target.parent / "download.tar"
    if recipe.archive.startswith("https://"):
        if offline:
            raise ValueError("Network downloads disabled in offline mode")
        with httpx.stream("GET", recipe.archive, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with archive.open("wb") as stream:
                for chunk in response.iter_bytes():
                    stream.write(chunk)
    else:
        shutil.copyfile(recipe.archive, archive)
    if digest(archive) != recipe.sha256:
        raise ValueError("Runtime archive SHA-256 mismatch")
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    archive.unlink()


def install(
    store: RuntimeStore,
    profile: str,
    recipe: Recipe,
    *,
    source: Path | None = None,
    jobs: int = 4,
    offline: bool = False,
    with_head: bool = False,
    force: bool = False,
    channel: Channel | None = None,
    expected: str | None = None,
) -> str:
    if jobs < 1:
        raise ValueError("Build jobs must be positive")
    if source and not source.is_dir():
        raise ValueError("Use a local git repository for --source")
    if recipe.archive and not recipe.sha256:
        raise ValueError("Prebuilt runtime requires a SHA-256")
    if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.+", flag) for flag in recipe.flags):
        raise ValueError("Each --define requires KEY=VALUE")

    def populate(target: Path) -> None:
        if recipe.archive:
            unpack(recipe, target, offline)
        else:
            compile_server(
                store, recipe, target, str(source.resolve()) if source else UPSTREAM, jobs, offline
            )

    return store.provision(
        profile,
        recipe,
        toolchain(recipe),
        populate,
        before_activate=(lambda: install_clef_head(store, offline=offline)) if with_head else None,
        force=force,
        channel=channel,
        expected=expected,
    )


def install_clef_head(store: RuntimeStore, *, offline: bool) -> Path:
    """Stage an isolated Python package tree only on explicit CLI request."""
    from huggingface_hub import snapshot_download

    from drove.runtimes import CLEF_HEAD_REVISION, clef_head

    target = clef_head(store.root)
    # Called under the profile writer lock after build validation and pin checks.
    if target.is_file():
        return target
    source = snapshot_download(
        "netprojects/Clef-2-GGUF",
        revision=CLEF_HEAD_REVISION,
        allow_patterns=["pyproject.toml", "clef2_mlx/*.py"],
        local_files_only=offline,
    )
    target.parent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent.parent) as tmp:
        stage = Path(tmp)
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--target",
                str(stage / "packages"),
                *(["--offline"] if offline else []),
                "mlx[cpu]" if platform.system() == "Linux" else "mlx",
                "gguf",
                source,
            ],
            check=True,
        )
        program = stage / target.name
        program.write_text(
            "import sys, pathlib\n"
            "sys.path.insert(0, str(pathlib.Path(__file__).parent / 'packages'))\n"
            "from clef2_mlx.engine_gguf import ClefGGUF\n"
            "from clef2_mlx.server import main\n"
            "main()\n"
        )
        subprocess.run(
            [sys.executable, "-I", str(program), "--help"],
            check=True,
            timeout=60,
            stdout=subprocess.DEVNULL,
        )
        stage.rename(target.parent)
    return target
