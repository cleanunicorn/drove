"""Check the installed GGUF entry points, including recovery without Blood."""

import json
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import pytest

from drove import gguf, gguf_binary, go_release
from scripts.gguf import bench, build
from tests.test_gguf import _kv_uint32, write_gguf

ENV = "DROVE_GGUF_BLOOD_BIN"


def _no_python(*args, **kwargs):
    pytest.fail("unexpected Python fallback")


def test_empty_override_does_not_run_a_helper(tmp_path, monkeypatch):
    path = bench.fixtures(tmp_path, 3)[-1]
    monkeypatch.setenv(ENV, "")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("ran a helper"))
    assert gguf.read_model_metadata(path).context_length == 32768
    assert gguf.uses_sliding_window_attention(path) is True


def test_reuse_only_for_same_file_and_binary_revision(tmp_path, monkeypatch):
    path = bench.fixtures(tmp_path, 3)[-1]
    helper = tmp_path / "reader with spaces"
    helper.touch()
    monkeypatch.setenv(ENV, str(helper))
    monkeypatch.setattr(gguf, "_python_header", _no_python)
    scans = []

    def run(argv, *, stdin, **kwargs):
        assert argv == [str(helper), "/dev/fd/0"]
        assert os.path.samestat(path.stat(), os.fstat(stdin.fileno()))
        assert kwargs["timeout"] > 0
        scans.append(path)
        reply = vars(bench.read_header(path, None))
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(reply).encode())

    monkeypatch.setattr(subprocess, "run", run)
    assert gguf.uses_sliding_window_attention(path) is True
    meta = gguf.read_model_metadata(path)
    assert meta.context_length == 32768
    assert meta.expert_block_bytes == ((0, 256),)
    assert meta.ple_bytes == 256
    assert len(scans) == 1

    # A same-size replacement can preserve the timestamp.
    st = path.stat()
    other = tmp_path / "other"
    other.write_bytes(path.read_bytes().replace(b"Example", b"Changed"))
    os.utime(other, ns=(st.st_atime_ns, st.st_mtime_ns))
    other.replace(path)
    assert gguf.read_model_metadata(path).name == "Changed 🦙"
    helper.write_bytes(b"new build")
    assert gguf.uses_sliding_window_attention(path) is True
    assert len(scans) == 3


@pytest.mark.parametrize("count", [8, 9, 12])
def test_split_model_keeps_the_first_header(tmp_path, monkeypatch, count):
    shards = [
        write_gguf(
            tmp_path / f"model-{i:05}-of-{count:05}.gguf",
            [_kv_uint32("example.attention.sliding_window", 512 if i == 1 else 0)],
        )
        for i in range(1, count + 1)
    ]
    monkeypatch.setenv(ENV, str(tmp_path / "reader"))
    (tmp_path / "reader").touch()
    monkeypatch.setattr(gguf, "_python_header", _no_python)
    scans = []

    def run(argv, *, stdin, **kwargs):
        path = Path(stdin.name)
        scans.append(path)
        reply = vars(bench.read_header(path, None))
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(reply).encode())

    monkeypatch.setattr(subprocess, "run", run)
    profile = gguf.inspect_gguf_model(shards[0])
    assert profile.total_bytes == sum(p.stat().st_size for p in shards)
    assert gguf.uses_sliding_window_attention(shards[0]) is True
    if count == 8:
        # A model that fits in the cache can reuse every shard on a second lookup.
        assert gguf.inspect_gguf_model(shards[0]) == profile
    assert scans == shards


@pytest.mark.parametrize("binary", ["./reader", "absent"])
def test_invalid_helper_is_never_searched_on_path(tmp_path, monkeypatch, caplog, binary):
    path = bench.fixtures(tmp_path, 1)[0]
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reader").touch(mode=0o755)
    monkeypatch.setenv(ENV, binary if binary.startswith(".") else str(tmp_path / binary))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("ran a helper"))
    assert gguf.read_model_metadata(path).context_length == 32768
    assert ENV in caplog.text


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.TimeoutExpired("reader", 5),
        subprocess.CalledProcessError(1, "reader"),
        b"not-json",
        b"x" * (1024 * 1024 + 1),
        {"protocol": 2},
        {"protocol": True},
        {"tensor_count": 0},
        {"tensor_offset": -1},
        {"tensor_offset": 2**64},
        {"sliding_window": "false"},
        {"integers": {"general.alignment": 0}},
        {"integers": {"example.context_length": True}},
        {"strings": {"general.name": ["sensitive"]}},
    ],
    ids=[
        "timeout",
        "crash",
        "invalid",
        "oversize",
        "version",
        "invalid-version-type",
        "count",
        "negative",
        "past-end",
        "window",
        "alignment",
        "boolean",
        "strings",
    ],
)
def test_helper_failures_are_reported_and_not_cached(tmp_path, monkeypatch, caplog, failure):
    path = bench.fixtures(tmp_path, 2)[-1]
    monkeypatch.setenv(ENV, str(tmp_path))
    good = vars(bench.read_header(path, None))
    calls = []

    def run(*args, **kwargs):
        calls.append(True)
        data = failure if len(calls) == 1 else good
        if isinstance(data, Exception):
            raise data
        raw = data if isinstance(data, bytes) else json.dumps({**good, **data}).encode()
        return subprocess.CompletedProcess(args, 0, stdout=raw)

    monkeypatch.setattr(subprocess, "run", run)
    assert gguf.read_model_metadata(path).context_length == 32768
    assert "Using Python" in caplog.text
    assert "sensitive" not in caplog.text
    monkeypatch.setattr(gguf, "_python_header", _no_python)
    assert gguf.uses_sliding_window_attention(path) is True
    assert len(calls) == 2


def test_null_preserves_early_window_even_on_truncated_metadata(tmp_path, monkeypatch):
    path = write_gguf(tmp_path / "short.gguf", [_kv_uint32("a.attention.sliding_window", 128), b""])
    path.write_bytes(path.read_bytes()[:-32])
    monkeypatch.setenv(ENV, str(tmp_path))
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0, b"null")
    )
    assert gguf.read_model_metadata(path) is None
    assert gguf.uses_sliding_window_attention(path) is True


@pytest.fixture
def compiled_reader(monkeypatch):
    built = Path(__file__).resolve().parents[1] / "build/gguf-blood"
    digest = gguf_binary.gguf_source_digest(gguf_binary.SOURCE)
    if not built.is_file() or built.resolve().parent.name != digest:
        pytest.skip("run make test-blood-gguf with Blood installed")
    monkeypatch.delenv(ENV, raising=False)
    assert gguf_binary.resolve_reader() == str(built.resolve())
    return built


def test_default_reader_replaces_both_python_scans(tmp_path, monkeypatch, compiled_reader):
    monkeypatch.setenv(ENV, "")
    bench.check_readers(tmp_path, {"blood": compiled_reader})
    expected = {p: bench.reference(p) for p in bench.fixtures(tmp_path, 150_000)}
    monkeypatch.delenv(ENV)
    monkeypatch.setattr(gguf, "_python_header", _no_python)
    for path, result in expected.items():
        assert (gguf.read_model_metadata(path), gguf.uses_sliding_window_attention(path)) == result


def test_cli_shares_one_compiled_scan_by_default(tmp_path, compiled_reader):
    path = bench.fixtures(tmp_path, 3)[-1]
    readers = bench.cli_readers(tmp_path, path, bench.read_header(path, None), {})
    env = readers["python"].keywords["env"]
    assert ENV not in env
    assert bench.run_drove(env) == readers["drove"]()


@pytest.fixture
def installed(tmp_path, monkeypatch):
    source = tmp_path / "lib/drove/_gguf"
    source.mkdir(parents=True)
    (source / "package.blood").write_text("package")
    (source / "main.blood").write_text("reader")
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(gguf_binary, "SOURCE", source)
    monkeypatch.setattr(gguf_binary, "current_go_platform", lambda: ("linux", "amd64"))
    return source


@pytest.fixture
def cache_path(installed):
    digest = go_release.gguf_source_digest(installed)
    path = Path.home() / ".cache/drove/gguf" / f"linux-amd64-{digest[:24]}" / "gguf-blood"
    path.parent.mkdir(parents=True)
    return path


def _install_reader(path, model):
    reply = json.dumps(vars(bench.read_header(model, None)))
    path.write_text(f"#!/bin/sh\nprintf '%s' {shlex.quote(reply)}\n")
    path.chmod(0o755)


def test_running_process_finds_reader_installed_after_miss(tmp_path, monkeypatch, cache_path):
    model = bench.fixtures(tmp_path, 3)[-1]
    monkeypatch.setenv("PATH", "")
    assert gguf_binary.resolve_reader() is None
    _install_reader(cache_path, model)
    monkeypatch.setattr(gguf, "_python_header", _no_python)
    assert gguf.uses_sliding_window_attention(model) is True


@pytest.mark.parametrize("broken", ["#!/missing/loader\n", "#!/bin/sh\nexit 127\n"])
def test_rebuilds_an_unlaunchable_cached_reader(tmp_path, monkeypatch, cache_path, broken):
    model = bench.fixtures(tmp_path, 3)[-1]
    cache_path.write_text(broken)
    cache_path.chmod(0o755)
    (tmp_path / "blood").touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    builds = []

    def build_local(target):
        builds.append(target)
        _install_reader(target, model)

    monkeypatch.setattr(gguf_binary, "build_reader", build_local)
    monkeypatch.setattr(gguf, "_python_header", _no_python)
    assert gguf.read_model_metadata(model).context_length == 32768
    assert gguf.uses_sliding_window_attention(model) is True
    assert builds == [cache_path]


def test_bad_reader_is_skipped_until_replaced(tmp_path, monkeypatch, cache_path):
    model = bench.fixtures(tmp_path, 3)[-1]
    monkeypatch.setenv("PATH", "")
    cache_path.write_text("#!/missing/loader\n")
    cache_path.chmod(0o755)
    assert gguf.read_model_metadata(model).context_length == 32768
    assert gguf_binary.resolve_reader() is None
    _install_reader(cache_path, model)
    monkeypatch.setattr(gguf, "_python_header", _no_python)
    assert gguf.uses_sliding_window_attention(model) is True


def test_failed_build_is_throttled_then_retried(tmp_path, monkeypatch, cache_path):
    (tmp_path / "blood").touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    attempts = []
    now = 100.0
    monkeypatch.setattr(gguf_binary, "monotonic", lambda: now)

    def build_local(target):
        attempts.append(target)
        if len(attempts) == 1:
            raise subprocess.CalledProcessError(1, "blood")
        target.touch(mode=0o755)

    monkeypatch.setattr(gguf_binary, "build_reader", build_local)
    assert gguf_binary.resolve_reader() is None
    assert gguf_binary.resolve_reader() is None
    assert attempts == [cache_path]
    now += 61
    assert gguf_binary.resolve_reader() == str(cache_path)
    assert attempts == [cache_path, cache_path]


def test_unusable_rebuild_falls_back_without_looping(tmp_path, monkeypatch, cache_path):
    model = bench.fixtures(tmp_path, 3)[-1]
    (tmp_path / "blood").touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    cache_path.write_text("#!/missing/loader\n")
    cache_path.chmod(0o755)
    builds = []

    def build_local(target):
        builds.append(target)
        target.write_text("#!/also/missing/loader\n")

    monkeypatch.setattr(gguf_binary, "build_reader", build_local)
    assert gguf.read_model_metadata(model).context_length == 32768
    assert gguf.uses_sliding_window_attention(model) is True
    assert builds == [cache_path]
    assert gguf_binary.resolve_reader() is None


def test_model_error_or_explicit_override_does_not_trigger_build(tmp_path, monkeypatch, cache_path):
    model = bench.fixtures(tmp_path, 3)[-1]
    (tmp_path / "blood").touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(gguf_binary, "build_reader", lambda *_: pytest.fail("unexpected build"))
    cache_path.write_text("#!/bin/sh\nif [ $# -eq 0 ]; then exit 2; fi\nexit 1\n")
    cache_path.chmod(0o755)
    assert gguf.read_model_metadata(model).context_length == 32768
    assert gguf_binary.resolve_reader() == str(cache_path)
    monkeypatch.setenv(ENV, str(cache_path))
    cache_path.write_text("#!/missing/loader\n")
    assert gguf.uses_sliding_window_attention(model) is True
    assert gguf_binary.resolve_reader() == str(cache_path)


def test_reader_unavailable_preserves_python_and_ignores_cwd(tmp_path, monkeypatch, installed):
    monkeypatch.chdir(tmp_path)
    for path in (tmp_path / "gguf-blood", tmp_path / "build/gguf-blood"):
        path.parent.mkdir(exist_ok=True)
        path.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("ran a helper"))
    assert gguf_binary.resolve_reader() is None
    path = bench.fixtures(tmp_path, 3)[-1]
    assert gguf.read_model_metadata(path).context_length == 32768
    assert gguf.uses_sliding_window_attention(path) is True


def test_prebuilt_is_cached_and_invalidated_by_source(tmp_path, monkeypatch, installed):
    downloads = []

    def download(*, binary_name, source_digest, target, remember_misses):
        assert remember_misses
        assert binary_name == "gguf-blood"
        assert source_digest == gguf_binary.gguf_source_digest(installed)
        downloads.append(target)
        target.parent.mkdir(parents=True)
        target.touch(mode=0o755)
        return target

    monkeypatch.setattr(gguf_binary, "download_prebuilt_binary", download)
    first = gguf_binary.resolve_reader()
    assert first == str(downloads[0])
    assert gguf_binary.resolve_reader() == first
    (installed / "main.blood").write_text("new reader")
    assert gguf_binary.resolve_reader() != first
    assert len(downloads) == 2


@pytest.mark.parametrize("arch", ["amd64", "arm64"])
def test_macos_builds_locally_without_a_release_lookup(tmp_path, monkeypatch, installed, arch):
    monkeypatch.setattr(gguf_binary, "current_go_platform", lambda: ("darwin", arch))
    monkeypatch.setattr(
        gguf_binary, "download_prebuilt_binary", lambda **_: pytest.fail("unexpected download")
    )
    monkeypatch.setenv("PATH", "")
    assert gguf_binary.resolve_reader() is None
    (tmp_path / "blood").touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(gguf_binary, "build_reader", lambda target: target.touch(mode=0o755))
    digest = gguf_binary.gguf_source_digest(installed)
    target = Path.home() / ".cache/drove/gguf" / f"darwin-{arch}-{digest[:24]}" / "gguf-blood"
    target.parent.mkdir(parents=True)
    assert gguf_binary.resolve_reader() == str(target)


def test_concurrent_model_loads_share_reader_preparation(monkeypatch, installed):
    start = Barrier(2)
    duplicate = Event()
    downloads = []

    def download(*, target, **kwargs):
        downloads.append(target)
        if len(downloads) > 1:
            duplicate.set()
        # Give the second worker a chance to enter while the download is pending.
        duplicate.wait(timeout=0.1)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch(mode=0o755)
        return target

    def resolve():
        start.wait(timeout=5)
        return gguf_binary.resolve_reader()

    monkeypatch.setattr(gguf_binary, "download_prebuilt_binary", download)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(resolve) for _ in range(2)]
        assert [f.result() for f in results] == [str(downloads[0])] * 2
    assert len(downloads) == 1


def test_build_reports_missing_compiler(monkeypatch, capsys):
    monkeypatch.setattr(build, "current_go_platform", lambda: ("linux", "amd64"))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr("sys.argv", ["build"])
    with pytest.raises(SystemExit):
        build.main()
    assert "Install Blood" in capsys.readouterr().err


def test_local_build_uses_installed_sources_and_atomic_output(tmp_path, monkeypatch, installed):
    compiler = tmp_path / "blood"
    compiler.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))

    def run(argv, *, cwd, **kwargs):
        assert argv[:4] == [str(compiler), "build", "--release", "-o"]
        assert cwd == installed
        assert kwargs["timeout"] > 0
        output = Path(argv[-1])
        output.write_bytes(b"native")
        output.chmod(0o755)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)
    reader = Path(gguf_binary.resolve_reader())
    assert reader.is_relative_to(Path.home())
    assert reader.read_bytes() == b"native"


def test_make_install_reuses_only_matching_build(tmp_path, monkeypatch, installed):
    monkeypatch.setenv("PATH", "")
    staged = tmp_path / "staged"
    for digest, data in [("stale", b"wrong"), (gguf_binary.gguf_source_digest(installed), b"ok")]:
        binary = staged / digest / "gguf-blood-linux-amd64"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(data)
        binary.chmod(0o755)
    cached = Path(gguf_binary.resolve_reader(staged))
    assert cached.is_relative_to(Path.home())
    assert cached.read_bytes() == b"ok"
    assert gguf_binary.resolve_reader() == str(cached)


def test_missing_release_is_retried_after_expiry_or_version_change(monkeypatch, cache_path):
    monkeypatch.delenv(go_release.DISABLE_PREBUILT_ENV, raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(go_release, "_package_version", lambda: "0.63.0")
    calls = []

    def fetch(url, **kwargs):
        calls.append(url)
        return b'{"version":"0.63.0","sources":{}}'

    monkeypatch.setattr(go_release, "_fetch_bytes", fetch)
    assert gguf_binary.resolve_reader() is None
    assert gguf_binary.resolve_reader() is None
    assert len(calls) == 1
    marker = cache_path.parent / go_release._TIMEOUT_MARKER
    expired = marker.stat().st_mtime - go_release._TIMEOUT_RETRY_SECONDS - 1
    os.utime(marker, (expired, expired))
    assert gguf_binary.resolve_reader() is None
    assert len(calls) == 2
    monkeypatch.setattr(go_release, "_package_version", lambda: "0.64.0")
    assert gguf_binary.resolve_reader() is None
    assert len(calls) == 3
