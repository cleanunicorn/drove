"""Offline registry and CLI tests. No real GPU, model, or network required."""

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from drove.cli.main import app
from drove.config import Config
from drove.model_config import ModelConfig
from drove.runtime_build import (
    UPSTREAM,
    _cuda_compiler,
    inspect_build_tools,
    install,
    recommended,
    resolve_ref,
    toolchain,
)
from drove.runtimes import Recipe, RuntimeStore, digest, lease, resolve_binary

SERVER = b"""#!/bin/sh
# CLEF2_EMBD_OUT_BASE
case "$1" in
--version) echo 'version: test';;
--help) echo '--port --pooling --embeddings';;
--list-devices) echo '  CUDA0: test';;
*) exit 1;;
esac
"""


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "runtimes"
    monkeypatch.setenv("DROVE_RUNTIMES_DIR", str(root))
    monkeypatch.delenv("DROVE_CLEF_LLAMA_SERVER_BIN", raising=False)
    return RuntimeStore(root)


def create_server(target, body=SERVER):
    target.mkdir()
    path = target / "llama-server"
    path.write_bytes(body)
    path.chmod(0o755)


def provision(store, rev, profile="default", **kwargs):
    return store.provision(
        profile, Recipe(commit=rev * 40, clef=profile == "clef"), {}, create_server, **kwargs
    )


def archive(root, rev="a", body=SERVER):
    path = root / (rev + ".tar")
    with tarfile.open(path, "w") as tar:
        info = tarfile.TarInfo("llama-server")
        info.size = len(body)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(body))
    return Recipe(commit=rev * 40, archive=str(path), sha256=digest(path))


def cli(store, *args, fail=False):
    result = CliRunner().invoke(
        app, ["-c", str(store.root.parent / "config.toml"), "runtime", *args]
    )
    assert result.exit_code == int(fail), (result.output, result.exception)
    return result.output


def test_list_empty_store_is_read_only(store):
    assert "No managed builds installed." in cli(store, "list")
    assert not store.root.exists()


def test_list_versions_and_sources_without_probing_or_rewriting_builds(store, monkeypatch):
    cached = provision(store, "a")
    path = store.directory(cached) / "manifest.json"
    legacy = json.loads(path.read_text())
    del legacy["git_source"]
    legacy["version"] = "version: 1.2.0-dev (build 0, commit aaaaaaaaa)"
    path.write_text(json.dumps(legacy))
    previous = provision(store, "b")
    active = provision(store, "c", channel="latest")
    cli(store, "pin")
    monkeypatch.setattr("drove.runtimes.probe", lambda *args: pytest.fail("list ran a binary"))

    monkeypatch.setenv("COLUMNS", "80")
    short = cli(store, "list")
    assert all(key in short for key in (cached, previous, active))
    assert "1.2.0-dev" in short and "Git" in short and "a" * 12 in short
    assert "cached" in short and "rollback" in short and "active pinned" in short
    assert "--verbose" in short

    monkeypatch.setenv("DROVE_RUNTIME", "auto")
    detailed = cli(store, "list", "--verbose")
    assert "Global runtime" in detailed and "system llama-server" in detailed
    assert "1.2.0-dev (build 0, commit aaaaaaaaa)" in detailed
    assert "repository not recorded" in detailed and UPSTREAM not in detailed
    assert "a" * 40 in detailed and str(store.binary(cached)) in detailed
    assert "active pinned" in detailed and "latest" in detailed
    assert store.manifest(cached).platform in detailed
    assert json.loads(path.read_text()) == legacy


def test_list_keeps_original_source_when_switching_channels_on_a_cache_hit(store):
    def upstream(target):
        create_server(target)
        return UPSTREAM

    key = store.provision("default", Recipe(commit="a" * 40), {}, upstream)
    assert provision(store, "a", channel="latest") == key
    assert "upstream Git" in cli(store, "list")
    detailed = cli(store, "list", "-V")
    assert "active latest" in detailed and UPSTREAM in detailed


def test_list_archive_hides_url_credentials_and_preserves_literal_paths(store, tmp_path):
    recipe = archive(tmp_path)
    local = tmp_path / "[red]server.tar"
    Path(recipe.archive).rename(local)
    recipe.archive = str(local)
    install(store, "default", recipe, offline=True)

    recipe.archive = "https://user:password@example.org:8080/server.tar?token=secret#fragment"
    store.provision("other", recipe, {}, create_server)
    assert "archive" in cli(store, "list")
    detailed = cli(store, "list", "-V")
    assert str(local) in detailed and recipe.sha256 in detailed
    assert "https://example.org:8080/server.tar" in detailed
    assert all(value not in detailed for value in ("user:password", "token", "secret", "fragment"))


def test_reuse_rebuild_pin_and_rollback(store):
    first = provision(store, "a")
    assert provision(store, "a") == first
    second = provision(store, "a", force=True)
    assert second != first
    assert provision(store, "a") == second
    assert store.read()["default"].previous == first
    assert first in cli(store, "rollback", "default")
    assert second in cli(store, "pin", "default", second)
    assert "pinned" in cli(store, "update")
    assert "Unpin" in cli(store, "rebuild", "default", fail=True)
    with pytest.raises(ValueError, match="pinned"):
        provision(store, "b")
    cli(store, "unpin", "default")
    assert first in cli(store, "rollback")
    assert "rollback" in cli(store, "list")
    assert "OK" in cli(store, "doctor")


def test_failed_validation_and_mismatched_hash_do_not_activate(store, tmp_path):
    old = provision(store, "a")
    bad = archive(tmp_path, "b", b"#!/bin/sh\nexit 1\n")
    with pytest.raises(ValueError, match="failed"):
        install(store, "default", bad)
    bad.sha256 = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        install(store, "default", bad)
    assert store.keys() == [old]
    assert store.read()["default"].active == old
    assert not list(store.builds.glob(".stage-*"))


def test_prebuilt_upgrade_preview_and_repair(store, tmp_path):
    recipes = store.root / "recipes"
    recipes.mkdir(parents=True)
    path = recipes / "default.json"
    path.write_text(archive(tmp_path).model_dump_json())
    cli(store, "install", "--offline")
    first = store.read()["default"].active
    assert "Catalog" in cli(store, "list", "-V")
    path.write_text(archive(tmp_path, "b").model_dump_json())
    for args in [("outdated",), ("update", "default", "--dry-run")]:
        assert "install archive" in cli(store, *args)
        assert store.read()["default"].active == first
    cli(store, "update", "--offline")
    second = store.read()["default"].active
    assert second != first
    assert "current" in cli(store, "outdated")
    path.unlink()
    assert "Missing recommendation" in cli(store, "update", fail=True)
    assert store.read()["default"].active == second
    store.binary(first).write_text("corrupt")
    assert "changed files" in cli(store, "rollback", fail=True)
    assert store.read()["default"].active == second
    assert "changed files" in cli(store, "doctor", fail=True)


def test_archive_rejects_escape_and_offline_url(store, tmp_path):
    recipe = archive(tmp_path)
    with tarfile.open(recipe.archive, "w") as tar:
        tar.addfile(tarfile.TarInfo("../outside"))
    recipe.sha256 = digest(Path(recipe.archive))
    with pytest.raises(tarfile.FilterError):
        install(store, "default", recipe)
    recipe.archive = "https://invalid.invalid/server.tar"
    with pytest.raises(ValueError, match="offline"):
        install(store, "default", recipe, offline=True)
    assert not store.read()


def test_live_process_protection_across_multiple_updates(store):
    first = provision(store, "a")
    cfg = Config(runtimes_dir=store.root, runtime="managed")
    with lease(cfg, resolve_binary(cfg)) as fds:
        assert len(fds) == 1
        child = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
            pass_fds=fds,
        )
    try:
        second = provision(store, "b")
        third = provision(store, "c")
        assert resolve_binary(cfg) == str(store.binary(third))
        for key in (first, second, third):
            assert "in use" in cli(store, "remove", key, fail=True)
        assert store.collect(apply=True) == []
    finally:
        child.communicate(timeout=10)
    assert first in cli(store, "gc")
    assert store.binary(first).exists()
    assert first in cli(store, "gc", "--apply")
    assert set(store.keys()) == {second, third}


def test_resolution_and_invalid_profile(store, tmp_path, monkeypatch):
    cfg = Config(runtimes_dir=store.root)
    first = provision(store, "a")
    alt = provision(store, "b", "custom")
    clef = provision(store, "c", "clef")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert resolve_binary(cfg) == str(store.binary(first))
    assert resolve_binary(cfg, "custom") == str(store.binary(alt))
    assert resolve_binary(cfg, clef=True) == str(store.binary(clef))
    with pytest.raises(ValueError, match="Incompatible"):
        resolve_binary(cfg, "custom", clef=True)
    with pytest.raises(ValueError, match="Invalid"):
        resolve_binary(cfg, "../../file")
    with pytest.raises(ValueError, match="install missing"):
        resolve_binary(cfg, "missing")
    assert ModelConfig(runtime="custom").to_llama_args() == []
    system = tmp_path / "llama-server"
    system.write_bytes(SERVER)
    system.chmod(0o755)
    assert resolve_binary(cfg) == "llama-server"
    system.write_text("#!/bin/sh\nexit 1\n")
    assert resolve_binary(cfg) == str(store.binary(first))
    assert resolve_binary(cfg, "system") == "llama-server"
    cfg.llama_server_bin = "/custom/bin/llama-server"
    assert resolve_binary(cfg) == cfg.llama_server_bin
    monkeypatch.setenv("DROVE_CLEF_LLAMA_SERVER_BIN", "custom-clef")
    assert resolve_binary(cfg, clef=True) == "custom-clef"
    store.binary(alt).unlink()
    with pytest.raises(ValueError, match="Missing executable"):
        resolve_binary(cfg, "custom")


def test_no_stock_clef_fallback(store):
    with pytest.raises(ValueError, match="install clef"):
        resolve_binary(Config(runtimes_dir=store.root), clef=True)


def test_cli_custom_flags_and_offline(store):
    assert "CMAKE_CUDA_ARCHITECTURES=86" in cli(
        store,
        "build",
        "custom",
        "--backend",
        "cuda",
        "--define",
        "CMAKE_CUDA_ARCHITECTURES=86",
        "--dry-run",
    )
    assert "Tracking" in cli(store, "build", "clef", "--channel", "latest", fail=True)
    assert "Offline" in cli(store, "build", "--offline", "--ref", "b12345", fail=True)
    assert not store.index.exists()


def test_tag_resolution(monkeypatch):
    monkeypatch.setattr(
        "drove.runtime_build.output",
        lambda *a: (
            "a" * 40
            + " refs/tags/b99\n"
            + "b" * 40
            + " refs/tags/b100\n"
            + "c" * 40
            + " refs/tags/b100^{}"
        ),
    )
    assert resolve_ref("latest") == "c" * 40
    assert resolve_ref("b99") == "a" * 40
    with pytest.raises(ValueError):
        resolve_ref("--upload-pack=x")


@pytest.fixture
def local_source(tmp_path):
    repo = tmp_path / "local"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-q")
    (repo / "llama-server").write_bytes(SERVER)
    (repo / "llama-server").chmod(0o755)
    (repo / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.16)
project(tiny NONE)
if(GGML_CUDA)
  file(WRITE "${CMAKE_BINARY_DIR}/bin/compiler" "$ENV{CUDACXX}")
endif()
add_custom_target(llama-server COMMAND ${CMAKE_COMMAND} -E make_directory bin
 COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/llama-server bin/llama-server)
""")
    git("add", ".")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "fixture",
    )
    return repo, git("rev-parse", "HEAD")


def test_real_local_source_cache_rebuild_and_bad_patch(store, local_source, monkeypatch):
    repo, sha = local_source
    args = ("build", "custom", "--source", str(repo), "--backend", "cpu", "--offline", "--ref", sha)
    cli(store, *args)
    first = store.read()["custom"].active
    assert "local Git" in cli(store, "list")
    assert str(repo.resolve()) in cli(store, "list", "-V")
    with monkeypatch.context() as patch:
        which = shutil.which
        patch.setattr(shutil, "which", lambda cmd: None if cmd == "git" else which(cmd))
        assert first in cli(store, *args)
        assert "Install Git" in cli(store, "rebuild", "custom", "--offline", fail=True)
        assert store.read()["custom"].active == first
    cli(store, "rebuild", "custom", "--offline")
    assert store.read()["custom"].previous == first
    detailed = cli(store, "list", "-V")
    assert "Git cache" in detailed and str(store.source_cache) in detailed
    assert str(repo.resolve()) in detailed and UPSTREAM not in detailed
    assert "manual" in cli(store, "outdated")
    recipe = recommended(store, "clef", "cpu")
    recipe.commit = sha
    with pytest.raises(subprocess.CalledProcessError):
        install(store, "clef", recipe, offline=True)
    assert "clef" not in store.read()


@pytest.fixture
def cuda_env(monkeypatch):
    for name in ("CUDACXX", "CUDAToolkit_ROOT", "CUDA_PATH", "CUDA_HOME"):
        monkeypatch.delenv(name, raising=False)


def test_cuda_source_without_nvcc_on_path(store, local_source, cuda_env, tmp_path, monkeypatch):
    repo, sha = local_source
    which = shutil.which
    monkeypatch.setattr(
        shutil, "which", lambda cmd: None if cmd in ("nvcc", "nvidia-smi") else which(cmd)
    )
    nvcc = tmp_path / "cuda/bin/nvcc"
    monkeypatch.setattr("drove.runtime_build.DEFAULT_NVCC", str(nvcc))
    args = ("install", "--backend", "cuda", "--source", str(repo), "--offline", "--ref", sha)
    assert "CUDA compiler nvcc not found" in cli(store, *args, fail=True)
    assert not store.index.exists()

    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("#!/bin/sh\necho 'test CUDA compiler'\n")
    nvcc.chmod(0o755)
    assert not store.root.exists()
    cli(store, *args)
    key = store.read()["default"].active
    assert store.manifest(key).toolchain["nvcc"] == "test CUDA compiler"
    assert (store.binary(key).parent / "compiler").read_text() == str(nvcc)
    assert "CUDACXX" not in os.environ
    monkeypatch.setenv("CUDACXX", "")
    cli(store, "rebuild", "--offline")
    rebuilt = store.read()["default"].active
    assert (store.binary(rebuilt).parent / "compiler").read_text() == str(nvcc)
    assert os.environ["CUDACXX"] == ""

    # A different toolkit or compiler options can report the same version.
    other = tmp_path / "other/bin/nvcc"
    other.parent.mkdir(parents=True)
    shutil.copy(nvcc, other)
    monkeypatch.setenv("CUDA_HOME", str(other.parent.parent))
    cli(store, *args)
    switched = store.read()["default"].active
    assert (store.binary(switched).parent / "compiler").read_text() == str(other)
    monkeypatch.setenv("CUDACXX", f"{other} --use_fast_math")
    cli(store, *args)
    changed = store.read()["default"].active
    assert (store.binary(changed).parent / "compiler").read_text() == os.environ["CUDACXX"]
    assert changed in cli(store, *args)


@pytest.mark.parametrize(
    ("backend", "missing"),
    [("cuda", "nvcc"), ("rocm", "hipcc"), ("vulkan", "glslc"), ("sycl", "icpx")],
)
def test_missing_build_tools_are_reported_together(store, monkeypatch, backend, missing):
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.delenv("CMAKE_GENERATOR", raising=False)
    monkeypatch.delenv("CUDACXX", raising=False)
    message = cli(store, "install", "--backend", backend, fail=True)
    assert all(tool in message for tool in ("git", "cmake", "Ninja or Make", missing))
    assert "Errno" not in message
    assert not store.root.exists()


def test_broken_compiler_keeps_current_build(store, tmp_path, monkeypatch):
    first = provision(store, "a")
    compiler = tmp_path / "c++"
    compiler.write_text("#!/bin/sh\nexit 1\n")
    compiler.chmod(0o755)
    monkeypatch.setenv("CXX", str(compiler))
    message = cli(store, "rebuild", "--offline", fail=True)
    assert "set CXX" in " ".join(message.split())
    assert store.read()["default"].active == first
    assert "OK" in cli(store, "doctor")


def test_cuda_compiler_precedence(tmp_path, monkeypatch, cuda_env):
    on_path, toolkit, explicit = [tmp_path / name / "bin/nvcc" for name in ("path", "root", "env")]
    for nvcc in (on_path, toolkit, explicit):
        nvcc.parent.mkdir(parents=True)
        nvcc.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(on_path.parent))
    monkeypatch.setenv("CUDA_HOME", str(explicit.parent.parent))
    assert _cuda_compiler({}) == str(on_path)
    with pytest.raises(ValueError, match="CUDAToolkit_ROOT"):
        _cuda_compiler({"CUDAToolkit_ROOT": str(tmp_path / "missing")})
    assert _cuda_compiler({"CUDAToolkit_ROOT": str(toolkit.parent)}) == str(toolkit)
    monkeypatch.setenv("CUDAToolkit_ROOT", str(toolkit.parent.parent))
    assert _cuda_compiler({}) == str(toolkit)
    monkeypatch.setenv("CUDACXX", f"{explicit} --verbose")
    assert _cuda_compiler({}) == str(explicit)
    assert _cuda_compiler({"CMAKE_CUDA_COMPILER": str(toolkit)}) == str(toolkit)
    with pytest.raises(ValueError, match="CMAKE_CUDA_COMPILER"):
        _cuda_compiler({"CMAKE_CUDA_COMPILER": str(tmp_path / "missing")})
    monkeypatch.setenv("CUDACXX", "'unclosed")
    with pytest.raises(ValueError, match="CUDACXX"):
        _cuda_compiler({})


def test_cuda_build_allows_slow_probes_but_doctor_is_bounded(monkeypatch, cuda_env):
    def probe(args, *, timeout, **kwargs):
        if args[0] == "/tools/nvidia-smi" and timeout < 60:
            raise subprocess.TimeoutExpired(args, timeout)
        return "version"

    monkeypatch.setattr(shutil, "which", lambda name: f"/tools/{name}")
    monkeypatch.setattr(subprocess, "check_output", probe)
    monkeypatch.setattr("drove.runtime_build.cpu_signature", lambda: "cpu")
    assert inspect_build_tools("cuda").problems == ["nvidia-smi timed out after 5s."]
    recipe = Recipe(commit="a" * 40, backend="cuda")
    assert toolchain(recipe).versions["gpu"] == "version"


def test_compiler_launcher_checks_the_actual_compiler(tmp_path, monkeypatch):
    monkeypatch.delenv("CMAKE_GENERATOR", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("CC", "")
    monkeypatch.setenv("CXX", "ccache g++")
    for name in ("cc", "ccache", "cmake", "git", "make"):
        tool = tmp_path / name
        tool.write_text(f"#!/bin/sh\necho {name}\n")
        tool.chmod(0o755)
    issues = inspect_build_tools("cpu").problems
    assert len(issues) == 1 and "ccache g++ not found" in issues[0]
    compiler = tmp_path / "g++"
    compiler.write_text("#!/bin/sh\necho 'test compiler'\n")
    compiler.chmod(0o755)
    assert inspect_build_tools("cpu").versions["ccache g++"] == "test compiler"


def test_cuda_archive_does_not_require_compiler(store, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDACXX", str(tmp_path / "missing"))
    recipe = archive(tmp_path)
    recipe.backend = "cuda"
    key = install(store, "default", recipe, offline=True)
    assert store.manifest(key).toolchain == {}


def test_patch_applies_inside_checkout_and_survives_upgrade(store, tmp_path, monkeypatch):
    from drove.runtime_build import apply_clef_patch

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    src = store.root / "stage" / "src"
    file = src / "src/models/qwen4exp.cpp"
    file.parent.mkdir(parents=True)
    patch = tmp_path / "test.patch"
    patch.write_text(
        "--- a/src/models/qwen4exp.cpp\n+++ b/src/models/qwen4exp.cpp\n"
        "@@ -1 +1 @@\n-stock\n+CLEF2_EMBD_OUT_BASE\n"
    )
    monkeypatch.setattr("drove.runtime_build.PATCH", patch)
    recipe = recommended(store, "clef", "cpu")
    for _ in range(2):
        file.write_text("stock\n")
        apply_clef_patch(store, recipe, src)
        assert "CLEF2_EMBD_OUT_BASE" in file.read_text()
        patch.write_text("new patch")


def test_unknown_manifest_preserved_and_update_continues(store):
    first = provision(store, "a")
    provision(store, "b")
    provision(store, "c")
    provision(store, "d", "other")
    manifest = store.directory(first) / "manifest.json"
    manifest.write_text('{"schema_version": 2}')
    assert "invalid manifest" in cli(store, "list")
    detailed = cli(store, "list", "--verbose")
    assert "invalid manifest" in detailed and "other" in detailed
    assert not store.collect(apply=True)
    assert manifest.exists()
    store.index.parent.joinpath("recipes").mkdir()
    (store.root / "recipes/default.json").write_text("bad")
    assert "other: compile" in cli(store, "outdated", fail=True)


def test_device_alias_and_unpatched_archive(store, tmp_path):
    recipe = archive(
        tmp_path, body=SERVER.replace(b"CUDA0", b"MTL0").replace(b"CLEF2_EMBD_OUT_BASE", b"")
    )
    recipe.backend = "metal"
    install(store, "default", recipe)
    recipe.clef = True
    with pytest.raises(ValueError, match="embedding patch"):
        install(store, "clef", recipe)
    with pytest.raises(ValueError, match="patched"):
        resolve_binary(Config(runtimes_dir=store.root), "system", clef=True)


def test_native_cpu_changed(store, monkeypatch):
    key = store.provision("default", Recipe(commit="a" * 40), {"cpu": "original"}, create_server)
    monkeypatch.setattr("drove.runtimes.cpu_signature", lambda: "changed")
    with pytest.raises(ValueError, match="incompatible"):
        store.verify(key)
    with pytest.raises(ValueError, match="Incompatible"):
        resolve_binary(Config(runtimes_dir=store.root), "managed")


def test_pinned_install_never_publishes_head(store, monkeypatch):
    provision(store, "a", "clef")
    cli(store, "pin", "clef")
    monkeypatch.setattr("drove.runtime_build.install_clef_head", lambda *a, **kw: pytest.fail())
    assert "pinned" in cli(store, "install", "clef", "--backend", "cpu", "--with-head", fail=True)


def test_catalog_backend_cannot_silently_change(store):
    path = store.root / "recipes" / "workstation.json"
    path.parent.mkdir(parents=True)
    path.write_text(Recipe(commit="a" * 40, backend="cuda").model_dump_json())
    assert "differs" in cli(store, "install", "workstation", "--backend", "cpu", fail=True)


def test_head_failure_does_not_activate_new_backbone(store, tmp_path, monkeypatch):
    first = provision(store, "a", "clef")
    recipe = archive(tmp_path, "b")
    recipe.clef = True

    def fail_head(store, offline):
        assert offline
        raise OSError("head unavailable")

    monkeypatch.setattr("drove.runtime_build.install_clef_head", fail_head)
    with pytest.raises(OSError, match="head unavailable"):
        install(store, "clef", recipe, with_head=True, offline=True)
    assert store.read()["clef"].active == first
