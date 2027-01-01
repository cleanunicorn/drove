"""Tests for the Apple Silicon MLX backend, downloader, ModelStore, and HTTP worker."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from drove.backend import BACKEND_MLX, detect_backend
from drove.cli.models import _detect_capabilities
from drove.config import Config, load_config
from drove.downloader import is_mlx_repo, resolve_download
from drove.hardware import HardwareProfile
from drove.integrations import describe_model
from drove.model_config import ModelConfig, load_model_config, set_model_config_key
from drove.model_store import ModelStore
from drove.server_manager import BackendUnavailableError, ServerManager, _estimate_model_memory
from drove.workers.mlx_worker import (
    GenerationStep,
    MlxLmRuntime,
    SamplingParams,
    create_mlx_app,
    stream_generation,
)

GIB = 1024**3


def _isolated_config(tmp_path: Path, **kwargs: object) -> Config:
    load_config(tmp_path / "isolated-nonexistent.toml")
    return Config(**kwargs)  # type: ignore[arg-type]


def _make_mlx_model(models_dir: Path, name: str = "mlx-community/Qwen3-32B-4bit") -> Path:
    dest = models_dir / name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "model.safetensors").write_bytes(b"w" * 4096)
    (dest / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "max_position_embeddings": 131072})
    )
    (dest / "chat_template.jinja").write_text("{{ tools }} <think> {{ messages }}")
    (dest / "model.toml").write_text('backend = "mlx"\n')
    marker = dest / "model.mlx"
    marker.touch()
    return marker


# ── Backend detection, ModelStore, memory estimate, and integrations ─────────


def test_mlx_marker_detected_and_listed_by_store(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    marker = _make_mlx_model(models_dir)
    store = ModelStore(models_dir)

    assert detect_backend(marker, ModelConfig()) == BACKEND_MLX
    assert store.resolve("mlx-community/Qwen3-32B-4bit") == marker
    entries = store.list()
    assert [e.name for e in entries] == ["mlx-community/Qwen3-32B-4bit"]
    assert _estimate_model_memory(marker, load_model_config(marker), models_dir) == 4096


def test_mlx_describe_model_infers_context_reasoning_and_tools_but_stays_text_only(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    marker = _make_mlx_model(models_dir, "mlx-community/Qwen3-VL-8B-4bit")
    (marker.parent / "preprocessor_config.json").write_text("{}")

    spec = describe_model(
        _isolated_config(tmp_path, models_dir=models_dir),
        "mlx-community/Qwen3-VL-8B-4bit",
        marker,
    )
    assert spec is not None
    assert spec.context_window == 131072
    assert spec.known_context_window == 131072
    assert spec.reasoning is True
    assert spec.tool_call is True
    assert spec.vision is False
    assert "vision" not in _detect_capabilities(marker)

    no_tools = _make_mlx_model(models_dir, "mlx-community/plain-4bit")
    (no_tools.parent / "chat_template.jinja").write_text("{{ messages }}")
    plain_spec = describe_model(
        _isolated_config(tmp_path, models_dir=models_dir),
        "mlx-community/plain-4bit",
        no_tools,
    )
    assert plain_spec is not None and plain_spec.tool_call is False


# ── Downloader MLX resolution and execution ──────────────────────────────────


def test_resolve_and_execute_mlx_community_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    siblings = [
        SimpleNamespace(rfilename="model-00001-of-00002.safetensors", size=100),
        SimpleNamespace(rfilename="model-00002-of-00002.safetensors", size=100),
        SimpleNamespace(rfilename="config.json", size=20),
        SimpleNamespace(rfilename="tokenizer.json", size=30),
        SimpleNamespace(rfilename="README.md", size=50),
    ]
    fake_info = SimpleNamespace(siblings=siblings, tags=["mlx"], library_name="mlx")
    monkeypatch.setattr("drove.downloader.HfApi.model_info", lambda self, repo, **kw: fake_info)

    def fake_hf_download(repo_id: str, filename: str, local_dir: str, **kw: Any) -> str:
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        size = next(s.size for s in siblings if s.rfilename == filename)
        out.write_bytes(b"x" * size)
        return str(out)

    monkeypatch.setattr("drove.downloader.hf_hub_download", fake_hf_download)

    plan = resolve_download("mlx-community/Qwen3-32B-4bit", name_override="qwen-mlx")
    assert plan.is_mlx is True
    assert plan.sharded is True
    assert set(plan.files) == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    assert set(plan.extra_files) == {"config.json", "tokenizer.json"}

    models_dir = tmp_path / "models"
    primary = plan.execute(models_dir)
    assert primary == models_dir / "qwen-mlx" / "model.mlx"
    assert load_model_config(primary).backend == "mlx"
    assert ModelStore(models_dir).resolve("qwen-mlx") == primary

    with pytest.raises(ValueError, match="one quantization per repo"):
        resolve_download("mlx-community/Qwen3-32B-4bit:Q4_K_M")


def test_explicit_download_backend_selects_matching_format(monkeypatch: pytest.MonkeyPatch) -> None:
    siblings = [
        SimpleNamespace(rfilename="model.gguf", size=100),
        SimpleNamespace(rfilename="model.onnx", size=100),
        SimpleNamespace(rfilename="model.safetensors", size=100),
        SimpleNamespace(rfilename="config.json", size=10),
        SimpleNamespace(rfilename="tokenizer.json", size=10),
    ]
    info = SimpleNamespace(siblings=siblings, tags=["mlx"], library_name="mlx")
    monkeypatch.setattr("drove.downloader.HfApi.model_info", lambda self, repo, **kw: info)

    repo = "mlx-community/multi-format"
    assert resolve_download(repo, backend="llama").file_names == ["model.gguf"]
    assert resolve_download(repo, backend="asr").file_names == ["model.onnx"]
    assert resolve_download(repo, backend="mlx").file_names == ["model.safetensors"]

    info.siblings = [siblings[0]]
    with pytest.raises(ValueError, match="ONNX"):
        resolve_download(repo, backend="asr")


@pytest.mark.parametrize(
    ("pipeline_tag", "files"),
    [
        # mlx-community/whisper-large-v3-turbo: no tokenizer, speech pipeline
        ("automatic-speech-recognition", ["weights.safetensors", "config.json"]),
        # A vision-language conversion has a tokenizer but is not text-only
        (
            "image-text-to-text",
            ["model.safetensors", "config.json", "tokenizer.json", "preprocessor_config.json"],
        ),
        # Untagged, but nothing mlx-lm could load
        (None, ["weights.safetensors", "config.json"]),
    ],
)
def test_mlx_download_rejects_repos_that_are_not_text_models(
    monkeypatch: pytest.MonkeyPatch, pipeline_tag: str | None, files: list[str]
) -> None:
    siblings = [SimpleNamespace(rfilename=f, size=10) for f in files]
    info = SimpleNamespace(
        siblings=siblings, tags=["mlx"], library_name="mlx", pipeline_tag=pipeline_tag
    )
    monkeypatch.setattr("drove.downloader.HfApi.model_info", lambda self, repo, **kw: info)

    with pytest.raises(ValueError, match="text"):
        resolve_download("mlx-community/not-a-chat-model")


def test_mlx_download_backend_flag_overrides_pipeline_tag_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = ["model.safetensors", "config.json", "tokenizer_config.json"]
    siblings = [SimpleNamespace(rfilename=f, size=10) for f in files]
    info = SimpleNamespace(
        siblings=siblings, tags=["mlx"], library_name="mlx", pipeline_tag="image-text-to-text"
    )
    monkeypatch.setattr("drove.downloader.HfApi.model_info", lambda self, repo, **kw: info)

    repo = "mlx-community/gemma-3-4b-it-4bit"
    with pytest.raises(ValueError, match="--backend mlx"):
        resolve_download(repo)
    assert resolve_download(repo, backend="mlx").is_mlx

    info.siblings = [siblings[0]]
    with pytest.raises(ValueError, match="needs config.json and a tokenizer"):
        resolve_download(repo, backend="mlx")


@pytest.mark.parametrize(
    ("repo_id", "expected"),
    [
        ("mlx-community/Qwen3-32B-4bit", True),
        ("unsloth/Qwen4-35B-A3B-MLX-4bit", True),
        ("lmstudio-community/Qwen3-30B-A3B-MLX-4bit", True),
        ("org/model-mlx", True),
        ("org/mlx_model", True),
        ("org/model.mlx.4bit", True),
        ("org/htmlx-4bit", False),
        ("org/amlx-model", False),
        ("org/raw-model", False),
    ],
)
def test_is_mlx_repo_matches_standalone_mlx_name_token(repo_id: str, expected: bool) -> None:
    assert is_mlx_repo(repo_id) is expected


def test_mlx_repo_name_detected_without_hf_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    siblings = [
        SimpleNamespace(rfilename="model-00001-of-00002.safetensors", size=100),
        SimpleNamespace(rfilename="config.json", size=10),
        SimpleNamespace(rfilename="tokenizer.json", size=10),
    ]
    info = SimpleNamespace(
        siblings=siblings, tags=["safetensors", "unsloth"], library_name=None, pipeline_tag=None
    )
    monkeypatch.setattr("drove.downloader.HfApi.model_info", lambda self, repo, **kw: info)

    plan = resolve_download("unsloth/Qwen4-35B-A3B-MLX-4bit")
    assert plan.is_mlx is True
    assert plan.file_names == ["model-00001-of-00002.safetensors"]

    info.pipeline_tag = "image-text-to-text"
    with pytest.raises(ValueError, match="--backend mlx"):
        resolve_download("unsloth/Qwen4-35B-A3B-MLX-4bit")
    assert resolve_download("unsloth/Qwen4-35B-A3B-MLX-4bit", backend="mlx").is_mlx is True


def test_mlx_direct_draft_directory_counts_weight_shards(tmp_path: Path) -> None:
    target = _make_mlx_model(tmp_path, "target")
    draft = _make_mlx_model(tmp_path, "draft").parent
    (draft / "second.safetensors").write_bytes(b"draft")
    config = ModelConfig(model_draft=str(draft))
    assert _estimate_model_memory(target, config, tmp_path) == 2 * 4096 + 5


# ── ServerManager MLX command construction ───────────────────────────────────


def test_build_mlx_command_direct_and_uv_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    marker = _make_mlx_model(models_dir, "qwen-mlx")
    draft = _make_mlx_model(models_dir, "qwen-draft-mlx")
    cfg = ModelConfig(
        backend="mlx",
        ctx_size=65536,
        mlx_kv_bits=8,
        model_draft="qwen-draft-mlx",
        draft_max=6,
    )
    apple_hw = HardwareProfile("Darwin", "arm64", 128 * GIB)
    linux_hw = HardwareProfile("Linux", "x86_64", 64 * GIB)

    # 1. Direct interpreter when mlx_lm is installed
    monkeypatch.setattr("drove.server_manager._mlx_lm_available", lambda: True)
    mgr = ServerManager(_isolated_config(tmp_path, models_dir=models_dir), hardware=apple_hw)
    cache_dir = tmp_path / "pc"
    cmd, uses_pg = mgr._build_mlx_command("qwen-mlx", marker, cfg, 8123, cache_dir)
    assert uses_pg is False
    assert "-m" in cmd and "drove.workers.mlx_worker" in cmd
    assert cmd[cmd.index("--ctx-size") + 1] == "65536"
    assert cmd[cmd.index("--kv-bits") + 1] == "8"
    assert cmd[cmd.index("--draft-model-dir") + 1] == str(draft.parent)
    assert cmd[cmd.index("--num-draft-tokens") + 1] == "6"
    assert cmd[cmd.index("--prompt-cache-file") + 1] == str(cache_dir / "mlx-cache.safetensors")

    # 2. uv-managed Python 3.12 fallback on Apple Silicon when mlx_lm is not in drove's env
    monkeypatch.setattr("drove.server_manager._mlx_lm_available", lambda: False)
    monkeypatch.setattr("drove.server_manager.shutil.which", lambda binary: "/opt/homebrew/bin/uv")
    uv_cmd, uv_pg = mgr._build_mlx_command("qwen-mlx", marker, cfg, 8123, None)
    assert uv_pg is True
    assert uv_cmd[:3] == ["/opt/homebrew/bin/uv", "run", "--no-project"]
    # The fallback runs the worker as a script, which puts its directory first on
    # sys.path: a file named mlx.py there would shadow the real ``mlx`` package.
    script = Path(uv_cmd[uv_cmd.index("python") + 1])
    assert script.is_file()
    assert script.name != "mlx.py"
    assert not (script.parent / "mlx.py").exists()
    assert not (script.parent / "mlx").exists()

    # 3. Clean 503 BackendUnavailableError on non-Apple-Silicon hosts without mlx_lm
    linux_mgr = ServerManager(_isolated_config(tmp_path, models_dir=models_dir), hardware=linux_hw)
    with pytest.raises(BackendUnavailableError, match="Apple Silicon") as excinfo:
        linux_mgr._build_mlx_command("qwen-mlx", marker, cfg, 8123, None)
    assert excinfo.value.diagnosis is not None
    assert excinfo.value.diagnosis.message("qwen-mlx") == (
        "Model 'qwen-mlx' failed to start: MLX models need Apple Silicon and mlx-lm (or uv "
        "on PATH to provide it). On Apple Silicon, rerun 'make install' (its default extras "
        "include mlx); elsewhere, download a GGUF build of this model instead."
    )


def test_mlx_worker_script_runs_without_drove_imports() -> None:
    """The uv fallback runs the worker as a bare script, so it must not import drove."""
    import ast

    import drove.workers.mlx_worker as worker

    tree = ast.parse(Path(worker.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not [name for name in imported if name.split(".")[0] == "drove"]


# ── MLX FastAPI worker ───────────────────────────────────────────────────────


class FakeMlxEngine:
    def __init__(self) -> None:
        self.closed = False
        self.max_tokens_seen: list[int] = []
        self.format_threads: list[int] = []

    def format_chat(self, messages: list[dict[str, Any]]) -> list[int]:
        self.format_threads.append(threading.get_ident())
        text = "|".join(f"{m['role']}:{m.get('content', '')}" for m in messages)
        return [ord(c) for c in text]

    def encode_text(self, prompt: str) -> list[int]:
        return [ord(c) for c in prompt]

    def generate_stream(
        self,
        prompt_tokens: list[int],
        *,
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        stop: list[str] | None = None,
        cancel: threading.Event | None = None,
        cache_prompt: bool = True,
    ) -> Iterator[GenerationStep]:
        self.max_tokens_seen.append(max_tokens)
        n = len(prompt_tokens)
        yield GenerationStep("Hello", n, 1, 120.5)
        yield GenerationStep(" world!", n, 2, 125.0)
        yield GenerationStep("", n, 2, 125.0, finish_reason="stop")

    def close(self) -> None:
        self.closed = True


def _sse_payloads(text: str) -> list[str]:
    return [line.removeprefix("data: ") for line in text.splitlines() if line.startswith("data: ")]


def _client(app: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mlx")


async def test_mlx_worker_chat_non_streaming_and_streaming() -> None:
    engine = FakeMlxEngine()
    app = create_mlx_app(engine, model_name="qwen-mlx")
    async with _client(app) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model": "qwen-mlx"}

        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen-mlx",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hello world!"}
        assert body["usage"]["completion_tokens"] == 2
        assert body["timings"]["predicted_per_second"] == 125.0

        stream_resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen-mlx",
                "stream": True,
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert stream_resp.status_code == 200
        lines = _sse_payloads(stream_resp.text)
        assert lines[-1] == "[DONE]"
        chunks = [json.loads(item) for item in lines[:-1]]
        assembled = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert assembled == "Hello world!"
        assert chunks[-1]["usage"]["completion_tokens"] == 2
    # Chat templates are rendered off the event loop thread.
    assert engine.format_threads and threading.get_ident() not in engine.format_threads


async def test_mlx_worker_completions_non_streaming_and_streaming() -> None:
    app = create_mlx_app(FakeMlxEngine(), model_name="qwen-mlx")
    async with _client(app) as client:
        resp = await client.post("/v1/completions", json={"prompt": "Once"})
        assert resp.status_code == 200
        assert resp.json()["object"] == "text_completion"
        assert resp.json()["choices"][0]["text"] == "Hello world!"

        stream_resp = await client.post("/v1/completions", json={"prompt": "Once", "stream": True})
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    lines = _sse_payloads(stream_resp.text)
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(item) for item in lines[:-1]]
    assert {c["object"] for c in chunks} == {"text_completion"}
    assert "".join(c["choices"][0]["text"] for c in chunks) == "Hello world!"
    assert [c["choices"][0]["finish_reason"] for c in chunks] == [None, None, "stop"]
    assert chunks[-1]["usage"]["completion_tokens"] == 2


@pytest.mark.parametrize(
    "fields",
    [
        {"max_tokens": -1},
        {"max_tokens": 0},
        {"max_tokens": "abc"},
        {"max_tokens": 10**9},
        {"max_tokens": 1.5},
        {"max_tokens": True},
        {"max_tokens": 10**400},
        {"temperature": 10**400},
        {"top_k": 10**400},
        {"temperature": "hot"},
        {"temperature": -0.1},
        {"top_p": 1.5},
        {"top_p": "x"},
        {"top_k": 2.5},
        {"top_k": "many"},
        {"stop": 5},
    ],
)
async def test_mlx_worker_rejects_invalid_sampling_values(fields: dict[str, Any]) -> None:
    engine = FakeMlxEngine()
    app = create_mlx_app(engine, model_name="qwen-mlx")
    async with _client(app) as client:
        chat = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], **fields},
        )
        completion = await client.post("/v1/completions", json={"prompt": "Hi", **fields})
    assert chat.status_code == 400
    assert completion.status_code == 400
    assert engine.max_tokens_seen == []


async def test_mlx_worker_enforces_ctx_size() -> None:
    engine = FakeMlxEngine()
    app = create_mlx_app(engine, model_name="qwen-mlx", ctx_size=20)
    messages = [{"role": "user", "content": "Hi"}]  # "user:Hi" → 7 prompt tokens
    async with _client(app) as client:
        too_many = await client.post(
            "/v1/chat/completions", json={"messages": messages, "max_tokens": 14}
        )
        fits = await client.post(
            "/v1/chat/completions", json={"messages": messages, "max_tokens": 13}
        )
        defaulted = await client.post("/v1/chat/completions", json={"messages": messages})
        long_prompt = await client.post("/v1/completions", json={"prompt": "x" * 20})
    assert too_many.status_code == 400
    assert "context size" in too_many.json()["detail"]
    assert fits.status_code == 200
    assert defaulted.status_code == 200
    # An explicit budget is honoured; the default is clamped to the room left.
    assert engine.max_tokens_seen == [13, 13]
    assert long_prompt.status_code == 400


async def test_mlx_worker_rejects_image_and_audio_content_parts() -> None:
    engine = FakeMlxEngine()
    app = create_mlx_app(engine, model_name="qwen-mlx")
    async with _client(app) as client:
        for part in (
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        ):
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "What?"}, part]}
                    ]
                },
            )
            assert resp.status_code == 400
            assert part["type"] in resp.json()["detail"]
        text_only = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]},
        )
    assert text_only.status_code == 200
    assert engine.max_tokens_seen == [4096]


async def test_mlx_worker_answers_tool_requests_in_plain_text() -> None:
    # The worker cannot parse tool calls, so it never offers tools to the model;
    # clients that always send them (drove chat) still get a plain answer.
    engine = FakeMlxEngine()
    app = create_mlx_app(engine, model_name="qwen-mlx")
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]
    async with _client(app) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], "tools": tools},
        )
    assert resp.status_code == 200
    message = resp.json()["choices"][0]["message"]
    assert message == {"role": "assistant", "content": "Hello world!"}


def test_mlx_runtime_renders_tools_only_when_template_supports_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    class RecordingTokenizer(FakeMlx.Tokenizer):
        chat_template = ""

        def apply_chat_template(self, messages: list[dict[str, Any]], **kw: Any) -> list[int]:
            seen.append((messages, kw))
            return super().apply_chat_template(messages, **kw)

    fake = FakeMlx()
    fake.Tokenizer = RecordingTokenizer  # type: ignore[misc]
    fake.install(monkeypatch)
    runtime = MlxLmRuntime(tmp_path)
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]

    # Plain template without tool markers: tools are omitted.
    runtime.format_chat([{"role": "user", "content": "Hi"}], tools=tools)
    assert seen[-1][1] == {"tokenize": True, "add_generation_prompt": True}

    # Qwen tool template: tools + chat_template_kwargs are forwarded and JSON-string
    # tool_calls arguments are decoded into dicts for Jinja `|items` templates.
    RecordingTokenizer.chat_template = "{{ tools }} <tool_call>"
    history = [
        {"role": "user", "content": "Read a.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "1| x = 1"},
    ]
    runtime.format_chat(history, tools=tools, chat_template_kwargs={"enable_thinking": False})
    rendered_msgs, rendered_kw = seen[-1]
    assert rendered_kw == {
        "tokenize": True,
        "add_generation_prompt": True,
        "tools": tools,
        "enable_thinking": False,
    }
    assert rendered_msgs[1]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}


async def test_mlx_worker_maps_chat_template_errors_to_400() -> None:
    class RejectingEngine(FakeMlxEngine):
        def format_chat(self, messages: list[dict[str, Any]]) -> list[int]:
            raise ValueError("Chat template error: Conversation roles must alternate")

    app = create_mlx_app(RejectingEngine(), model_name="qwen-mlx")
    async with _client(app) as client:
        resp = await client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]}
        )
    assert resp.status_code == 400
    assert "roles must alternate" in resp.json()["detail"]


# ── Disconnects: generation stops and never overlaps ─────────────────────────


class SlowEngine(FakeMlxEngine):
    """Streams up to ``limit`` steps slowly, tracking overlap and cancellation."""

    def __init__(self, limit: int = 2000) -> None:
        super().__init__()
        self.limit = limit
        self.active = 0
        self.max_active = 0
        self.produced: list[int] = []
        self.cancelled = 0
        self._guard = threading.Lock()

    def generate_stream(
        self,
        prompt_tokens: list[int],
        *,
        max_tokens: int,
        temp: float,
        top_p: float,
        top_k: int,
        stop: list[str] | None = None,
        cancel: threading.Event | None = None,
        cache_prompt: bool = True,
    ) -> Iterator[GenerationStep]:
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        steps = 0
        try:
            for steps in range(1, self.limit + 1):
                if cancel is not None and cancel.is_set():
                    self.cancelled += 1
                    break
                time.sleep(0.002)
                yield GenerationStep("x", len(prompt_tokens), steps)
            yield GenerationStep("", len(prompt_tokens), steps, finish_reason="stop")
        finally:
            self.produced.append(steps)
            with self._guard:
                self.active -= 1


async def _stream_then_disconnect(app: Any, spec_version: str) -> None:
    """Drive a streaming chat over raw ASGI and drop the client after one content chunk."""
    body = json.dumps(
        {"stream": True, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4000}
    ).encode()
    sent: list[bytes] = []
    disconnected = asyncio.Event()
    request_delivered = False

    async def receive() -> dict[str, Any]:
        nonlocal request_delivered
        if not request_delivered:
            request_delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] != "http.response.body" or not message.get("body"):
            return
        sent.append(message["body"])
        if len(sent) >= 2:  # role chunk + first content chunk
            if spec_version == "2.4":
                raise OSError("client went away")
            disconnected.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("mlx", 80),
    }
    with contextlib.suppress(Exception):
        await app(scope, receive, send)
    assert len(sent) >= 2


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_mlx_worker_stops_generation_on_disconnect_and_keeps_lock(
    spec_version: str,
) -> None:
    engine = SlowEngine()
    app = create_mlx_app(engine, model_name="qwen-mlx")

    await _stream_then_disconnect(app, spec_version)
    # The request only finishes once the producer thread has left generate_stream.
    assert engine.active == 0
    assert engine.cancelled == 1
    assert engine.produced[0] < engine.limit

    # The lock is free again and the next generation never overlapped the first.
    engine.limit = 3
    async with _client(app) as client:
        resp = await client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]}
        )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "xxx"
    assert engine.max_active == 1


async def test_stream_generation_aclose_waits_for_producer() -> None:
    engine = SlowEngine()
    lock = asyncio.Lock()
    params = SamplingParams(max_tokens=100, temp=0.0, top_p=1.0, top_k=0, stop=None)
    steps = stream_generation(engine, lock, [1, 2, 3], params)
    first = await anext(steps)
    assert first.text == "x"
    await steps.aclose()
    assert engine.active == 0
    assert engine.cancelled == 1
    assert not lock.locked()


# ── MlxLmRuntime: prefix KV cache, draft model, stops, persistence ───────────


class FakeKV:
    """A KV-cache layer that tracks how many tokens it holds."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.offset = 0

    def __repr__(self) -> str:
        return f"FakeKV({self.label}, {self.offset})"


class FakeMlx:
    """Fake ``mlx_lm`` modules; ``pieces`` scripts the text of each generated token."""

    def __init__(self, pieces: list[str] | None = None, *, lag: int = 0) -> None:
        self.pieces = pieces if pieces is not None else ["ok"]
        self.lag = lag  # tokens the main cache leaves unprocessed (speculative decoding)
        self.prompts: list[list[int]] = []
        self.kwargs: list[dict[str, Any]] = []
        self.make_cache_calls: list[tuple[Any, dict[str, Any]]] = []
        self.trims: list[tuple[list[str], int]] = []
        self.saved: list[tuple[str, dict[str, str] | None]] = []
        self.closed_streams = 0
        self.sampler_args: list[dict[str, Any]] = []
        self.fail_after: int | None = None
        self.on_step: Any = None

    class Tokenizer:
        def apply_chat_template(self, messages: list[dict[str, Any]], **kw: Any) -> list[int]:
            return [item for m in messages for item in [10, len(str(m.get("content", "")))]]

        def encode(self, text: str) -> list[int]:
            return [ord(c) for c in text]

    def load(self, path: str) -> tuple[str, Any]:
        return ("draft-model" if Path(path).name == "draft" else "main-model", self.Tokenizer())

    def make_prompt_cache(self, model: str, **kw: Any) -> list[FakeKV]:
        self.make_cache_calls.append((model, kw))
        return [FakeKV(model)]

    def trim_prompt_cache(self, cache: list[FakeKV], n: int) -> int:
        self.trims.append(([c.label for c in cache], n))
        for c in cache:
            c.offset -= n
        return n

    def stream_generate(self, model: Any, tokenizer: Any, *, prompt: list[int], **kw: Any) -> Any:
        self.prompts.append(list(prompt))
        self.kwargs.append(kw)
        cache: list[FakeKV] = kw.get("prompt_cache") or []
        for c in cache:
            c.offset += len(prompt)
        try:
            for idx, piece in enumerate(self.pieces):
                if self.fail_after is not None and idx >= self.fail_after:
                    raise RuntimeError("metal out of memory")
                for pos, c in enumerate(cache):
                    c.offset += 1 if not (self.lag and pos == 0 and idx == 0) else 0
                if self.on_step is not None:
                    self.on_step(idx)
                last = idx == len(self.pieces) - 1
                yield SimpleNamespace(
                    text=piece,
                    token=100 + idx,
                    generation_tokens=idx + 1,
                    generation_tps=150.0,
                    finish_reason="stop" if last else None,
                )
        finally:
            self.closed_streams += 1

    def save_prompt_cache(
        self, path: str, cache: list[Any], metadata: dict[str, str] | None = None
    ) -> None:
        self.saved.append((path, metadata))
        Path(path).write_text(json.dumps({"metadata": metadata or {}, "layers": len(cache)}))

    def load_prompt_cache(self, path: str, return_metadata: bool = False) -> Any:
        data = json.loads(Path(path).read_text())
        cache = [FakeKV(f"restored-{i}") for i in range(data["layers"])]
        for layer in cache:  # a real cache restores its offset from the saved state
            layer.offset = len(json.loads(data["metadata"].get("drove_cached_tokens", "[]")))
        return (cache, data["metadata"]) if return_metadata else cache

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        modules = {
            "mlx_lm": SimpleNamespace(load=self.load, stream_generate=self.stream_generate),
            "mlx_lm.models.cache": SimpleNamespace(
                make_prompt_cache=self.make_prompt_cache,
                can_trim_prompt_cache=lambda cache: True,
                trim_prompt_cache=self.trim_prompt_cache,
                save_prompt_cache=self.save_prompt_cache,
                load_prompt_cache=self.load_prompt_cache,
            ),
            "mlx_lm.sample_utils": SimpleNamespace(
                make_sampler=lambda **kw: self.sampler_args.append(kw) or "sampler"
            ),
        }
        monkeypatch.setattr("drove.workers.mlx_worker.import_module", lambda name: modules[name])


def _generate(runtime: MlxLmRuntime, prompt: list[int], **kw: Any) -> list[GenerationStep]:
    return list(runtime.generate_stream(prompt, max_tokens=16, temp=0.7, top_p=1.0, top_k=0, **kw))


def test_mlx_runtime_reuses_prefix_kv_cache_and_saves_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlx(["ok"])
    fake.install(monkeypatch)
    cache_file = tmp_path / "mlx-cache.safetensors"
    runtime = MlxLmRuntime(tmp_path, prompt_cache_file=cache_file)

    # Turn 1: prompt [1, 2, 3, 4] → evaluates all 4 tokens, caches [1, 2, 3, 4, 100]
    _generate(runtime, [1, 2, 3, 4])
    assert fake.prompts[-1] == [1, 2, 3, 4]

    # Turn 2: prompt [1, 2, 3, 4, 100, 5, 6] → reuses 5 cached tokens, evaluates [5, 6]
    _generate(runtime, [1, 2, 3, 4, 100, 5, 6])
    assert fake.prompts[-1] == [5, 6]
    assert fake.trims == []
    # A plain cache: ctx_size is never turned into a rotating sliding window.
    assert all(kw == {} for _, kw in fake.make_cache_calls)

    runtime.close()
    assert len(fake.saved) == 1
    saved_path, metadata = fake.saved[0]
    assert saved_path != str(cache_file)  # written to a temp file, then renamed
    assert metadata is not None
    assert json.loads(metadata["drove_cached_tokens"]) == [1, 2, 3, 4, 100, 5, 6, 100]
    assert cache_file.is_file()
    assert [p.name for p in tmp_path.iterdir()] == [cache_file.name]

    # Fresh runtime restores the saved prompt cache and skips the prefix immediately
    restored = MlxLmRuntime(tmp_path, prompt_cache_file=cache_file)
    _generate(restored, [1, 2, 3, 4, 100, 5, 6, 100, 7])
    assert fake.prompts[-1] == [7]


@pytest.mark.parametrize("changed", ["main", "draft", "draft-dir", "kv-bits"])
def test_mlx_runtime_rejects_cache_after_model_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    fake = FakeMlx()
    fake.install(monkeypatch)
    main = _make_mlx_model(tmp_path, "main").parent
    draft = None if changed == "kv-bits" else _make_mlx_model(tmp_path, "draft").parent
    cache = tmp_path / "cache.safetensors"
    runtime = MlxLmRuntime(main, draft_model_dir=draft, prompt_cache_file=cache)
    _generate(runtime, [1, 2, 3])
    runtime.close()
    assert cache.is_file()

    if changed == "main":
        (main / "model.safetensors").write_bytes(b"r" * 4096)
    if changed == "draft":
        assert draft is not None
        (draft / "model.safetensors").write_bytes(b"r" * 4096)
    if changed == "draft-dir":
        draft = _make_mlx_model(tmp_path, "other-draft").parent

    runtime = MlxLmRuntime(
        main,
        draft_model_dir=draft,
        prompt_cache_file=cache,
        kv_bits=4 if changed == "kv-bits" else None,
    )
    _generate(runtime, [1, 2, 3, 4])
    assert fake.prompts[-1] == [1, 2, 3, 4]


def test_mlx_runtime_rejects_saved_cache_without_token_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlx()
    fake.install(monkeypatch)
    cache_file = tmp_path / "mlx-cache.safetensors"
    cache_file.write_text(json.dumps({"metadata": {}, "layers": 1}))

    runtime = MlxLmRuntime(tmp_path, prompt_cache_file=cache_file)
    assert not cache_file.exists()
    _generate(runtime, [1, 2, 3])
    assert fake.prompts[-1] == [1, 2, 3]


def test_mlx_runtime_failed_save_keeps_previous_cache_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlx()
    fake.install(monkeypatch)
    cache_file = tmp_path / "mlx-cache.safetensors"
    runtime = MlxLmRuntime(tmp_path, prompt_cache_file=cache_file)
    _generate(runtime, [1, 2, 3])
    runtime.close()
    previous = cache_file.read_text()

    def failing_save(path: str, cache: list[Any], metadata: dict[str, str] | None = None) -> None:
        Path(path).write_text("partial")
        raise OSError("disk full")

    monkeypatch.setattr(fake, "save_prompt_cache", failing_save)
    fake.install(monkeypatch)
    second = MlxLmRuntime(tmp_path, prompt_cache_file=cache_file)
    _generate(second, [1, 2, 3, 100, 4])
    second.close()
    assert cache_file.read_text() == previous
    assert [p.name for p in tmp_path.iterdir()] == [cache_file.name]


def test_mlx_runtime_trims_divergent_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlx(["a", "b"])
    fake.install(monkeypatch)
    runtime = MlxLmRuntime(tmp_path)

    _generate(runtime, [1, 2, 3, 4])  # caches [1, 2, 3, 4, 100, 101]
    _generate(runtime, [1, 2, 7, 8])  # shares only [1, 2]
    assert fake.trims == [(["main-model"], 4)]
    assert fake.prompts[-1] == [7, 8]


def test_mlx_runtime_resets_cache_after_generation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlx(["a", "b", "c"])
    fake.install(monkeypatch)
    runtime = MlxLmRuntime(tmp_path)
    _generate(runtime, [1, 2, 3])
    caches_before = len(fake.make_cache_calls)

    fake.fail_after = 1
    with pytest.raises(RuntimeError, match="out of memory"):
        _generate(runtime, [1, 2, 3, 100, 101, 102, 4])
    assert len(fake.make_cache_calls) > caches_before

    # The half-written cache is never reused: the next prompt is evaluated in full.
    fake.fail_after = None
    failed_cache = fake.kwargs[-1]["prompt_cache"]
    _generate(runtime, [1, 2, 3, 100, 101, 102, 4])
    assert fake.prompts[-1] == [1, 2, 3, 100, 101, 102, 4]
    assert fake.kwargs[-1]["prompt_cache"][0] is not failed_cache[0]
    assert fake.trims == []


def test_mlx_runtime_uses_draft_model_with_combined_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeMlx(["a", "b"], lag=1)
    fake.install(monkeypatch)
    with caplog.at_level("WARNING"):
        runtime = MlxLmRuntime(
            tmp_path, kv_bits=8, draft_model_dir=tmp_path / "draft", num_draft_tokens=6
        )
    assert "kv_bits" in caplog.text

    _generate(runtime, [1, 2, 3, 4])
    kwargs = fake.kwargs[-1]
    assert kwargs["draft_model"] == "draft-model"
    assert kwargs["num_draft_tokens"] == 6
    assert [c.label for c in kwargs["prompt_cache"]] == ["main-model", "draft-model"]
    assert "kv_bits" not in kwargs

    # The main half lagged one token behind, so the draft half was trimmed to match
    # and only the tokens both halves hold ([1, 2, 3, 4, 100]) are reused.
    assert fake.trims == [(["draft-model"], 1)]
    fake.trims.clear()
    _generate(runtime, [1, 2, 3, 4, 100, 101, 5])
    assert fake.prompts[-1] == [101, 5]
    assert fake.kwargs[-1]["draft_model"] == "draft-model"
    assert fake.trims == [(["draft-model"], 1)]  # only the post-generation alignment
    fake.trims.clear()

    # A diverging prompt trims both halves by the same amount: 8 cached tokens
    # ([1, 2, 3, 4, 100, 101, 5, 100]) share only [1, 2] with the new prompt.
    _generate(runtime, [1, 2, 9])
    assert fake.trims[:2] == [(["main-model"], 6), (["draft-model"], 6)]
    assert fake.prompts[-1] == [9]


def test_mlx_runtime_holds_back_partial_stop_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlx(["Hel", "lo <", "/st", "op> tail"])
    fake.install(monkeypatch)
    runtime = MlxLmRuntime(tmp_path)

    steps = _generate(runtime, [1, 2], stop=["</stop>"])
    texts = [s.text for s in steps if s.text]
    assert texts == ["Hel", "lo "]
    assert steps[-1].finish_reason == "stop"
    assert fake.closed_streams == 1

    # A held-back partial match that never completes is still delivered.
    fake.pieces = ["a <", "/s", "x"]
    texts = [s.text for s in _generate(runtime, [5, 6], stop=["</stop>"]) if s.text]
    assert texts == ["a ", "</sx"]


def test_mlx_runtime_cuts_at_earliest_of_several_stop_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlx(["one END two STOP three"])
    fake.install(monkeypatch)
    runtime = MlxLmRuntime(tmp_path)

    steps = _generate(runtime, [1, 2], stop=["STOP", "END"])
    assert "".join(s.text for s in steps) == "one "
    assert steps[-1].finish_reason == "stop"


def test_mlx_runtime_stops_when_cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeMlx([f"t{i}" for i in range(50)])
    fake.install(monkeypatch)
    runtime = MlxLmRuntime(tmp_path)
    cancel = threading.Event()
    fake.on_step = lambda idx: cancel.set() if idx == 2 else None

    steps = _generate(runtime, [1, 2], cancel=cancel)
    assert [s.text for s in steps if s.text] == ["t0", "t1"]
    assert fake.closed_streams == 1
    # Tokens generated before the cancel stay reusable.
    _generate(runtime, [1, 2, 100, 101, 102, 3])
    assert fake.prompts[-1] == [3]


def test_mlx_runtime_format_chat_maps_template_errors_to_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class TemplateError(Exception):
        pass

    TemplateError.__module__ = "jinja2.exceptions"

    class BrokenTokenizer:
        def apply_chat_template(self, messages: list[dict[str, Any]], **kw: Any) -> list[int]:
            raise TemplateError("Conversation roles must alternate")

    fake = FakeMlx()
    fake.Tokenizer = BrokenTokenizer  # type: ignore[assignment,misc]
    fake.install(monkeypatch)
    runtime = MlxLmRuntime(tmp_path)
    with pytest.raises(ValueError, match="roles must alternate"):
        runtime.format_chat([{"role": "user", "content": "Hi"}])


def test_mlx_runtime_drops_top_k_at_or_above_vocab_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class VocabTokenizer(FakeMlx.Tokenizer):
        vocab_size = 1000

    fake = FakeMlx()
    fake.Tokenizer = VocabTokenizer  # type: ignore[misc]
    fake.install(monkeypatch)
    runtime = MlxLmRuntime(tmp_path)
    list(runtime.generate_stream([1, 2], max_tokens=4, temp=0.7, top_p=1.0, top_k=5000))
    list(runtime.generate_stream([3, 4], max_tokens=4, temp=0.7, top_p=1.0, top_k=40))
    assert [a["top_k"] for a in fake.sampler_args] == [0, 40]


# ── Draft model backend validation ───────────────────────────────────────────


def test_prepare_start_rejects_gguf_draft_for_mlx_model(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    marker = _make_mlx_model(models_dir, "qwen-mlx")
    (models_dir / "qwen-draft.gguf").write_bytes(b"gguf")
    marker.with_name("model.toml").write_text('backend = "mlx"\nmodel_draft = "qwen-draft"\n')

    mgr = ServerManager(_isolated_config(tmp_path, models_dir=models_dir, auto_tune=False))
    with pytest.raises(ValueError, match="uses the llama backend.*needs an MLX model"):
        mgr._prepare_start("qwen-mlx")


def test_prepare_start_rejects_mlx_draft_for_gguf_model(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    _make_mlx_model(models_dir, "qwen-draft-mlx")
    (models_dir / "big.gguf").write_bytes(b"gguf")
    (models_dir / "big.toml").write_text('model_draft = "qwen-draft-mlx"\n')

    mgr = ServerManager(_isolated_config(tmp_path, models_dir=models_dir, auto_tune=False))
    with pytest.raises(ValueError, match="uses the mlx backend.*needs a GGUF model"):
        mgr._prepare_start("big")


def test_prepare_start_accepts_matching_drafts(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    marker = _make_mlx_model(models_dir, "qwen-mlx")
    draft_dir = _make_mlx_model(models_dir, "qwen-draft-mlx").parent
    (models_dir / "big.gguf").write_bytes(b"gguf")
    (models_dir / "small.gguf").write_bytes(b"gguf")
    (models_dir / "big.toml").write_text('model_draft = "small"\n')
    # A draft given as an MLX model directory, not a store name.
    marker.with_name("model.toml").write_text(f'backend = "mlx"\nmodel_draft = "{draft_dir}"\n')

    mgr = ServerManager(_isolated_config(tmp_path, models_dir=models_dir, auto_tune=False))
    assert mgr._prepare_start("qwen-mlx")[2] == BACKEND_MLX
    assert mgr._prepare_start("big")[2] == "llama"


# ── Speculative settings an MLX model cannot use ─────────────────────────────


def test_cli_setter_refuses_ngram_spec_type_on_mlx_models(tmp_path: Path) -> None:
    marker = _make_mlx_model(tmp_path / "models", "qwen-mlx")
    with pytest.raises(ValueError, match="only draft-simple speculative decoding"):
        set_model_config_key(marker, "spec_type", "ngram-simple")
    with pytest.raises(ValueError, match="only draft-simple speculative decoding"):
        set_model_config_key(marker, "spec_ngram_size_n", "4")
    assert load_model_config(marker).spec_type is None
    # Draft-model settings stay allowed, in any order.
    set_model_config_key(marker, "spec_type", "draft-simple")
    set_model_config_key(marker, "model_draft", "qwen-mlx-draft")


def test_prepare_start_warns_about_inherited_ngram_settings_on_mlx(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    models_dir = tmp_path / "models"
    _make_mlx_model(models_dir, "qwen-mlx")
    # A global n-gram default meant for GGUF models must not break MLX ones.
    (models_dir / "_global.toml").write_text('spec_type = "ngram-cache"\n')

    mgr = ServerManager(_isolated_config(tmp_path, models_dir=models_dir, auto_tune=False))
    caplog.set_level("WARNING", logger="drove.server_manager")
    assert mgr._prepare_start("qwen-mlx")[2] == BACKEND_MLX
    assert "ignoring spec_type" in caplog.text


def test_prepare_start_rejects_draft_simple_without_draft(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    (models_dir).mkdir()
    (models_dir / "big.gguf").write_bytes(b"gguf")
    (models_dir / "big.toml").write_text('spec_type = "draft-simple"\n')

    mgr = ServerManager(_isolated_config(tmp_path, models_dir=models_dir, auto_tune=False))
    with pytest.raises(ValueError, match="draft-simple needs a draft model"):
        mgr._prepare_start("big")


class _ChunkedOutputEngine(FakeMlxEngine):
    def __init__(self, output: str, chunk_size: int = 4) -> None:
        super().__init__()
        self._chunks = [output[i : i + chunk_size] for i in range(0, len(output), chunk_size)]

    def generate_stream(self, prompt_tokens: list[int], **kw: Any) -> Iterator[GenerationStep]:
        n = len(prompt_tokens)
        for idx, piece in enumerate(self._chunks, start=1):
            yield GenerationStep(piece, n, idx, 100.0)
        yield GenerationStep("", n, len(self._chunks), 100.0, finish_reason="stop")


async def test_mlx_worker_parses_thinking_and_qwen_json_and_xml_tool_calls() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_string": {"type": "string"},
                        "new_string": {"type": "string"},
                        "replace_all": {"type": "boolean"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}},
                },
            },
        },
    ]

    # 1. Qwen JSON <tool_call> + <think> streamed across 4-char token chunks
    json_out = (
        "<think>Check line 10 first.</think>"
        "Let me inspect it.<tool_call>\n"
        '{"name": "read_file", "arguments": {"path": "a.py", "start_line": 10}}\n'
        "</tool_call>"
    )
    app_json = create_mlx_app(_ChunkedOutputEngine(json_out, chunk_size=4), model_name="qwen-mlx")
    async with _client(app_json) as client:
        non_stream = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "check"}], "tools": tools},
        )
        assert non_stream.status_code == 200
        choice = non_stream.json()["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        msg = choice["message"]
        assert msg["reasoning_content"] == "Check line 10 first."
        assert msg["content"] == "Let me inspect it."
        assert len(msg["tool_calls"]) == 1
        tc = msg["tool_calls"][0]
        assert tc["function"]["name"] == "read_file"
        assert json.loads(tc["function"]["arguments"]) == {"path": "a.py", "start_line": 10}

        stream_resp = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "check"}],
                "tools": tools,
                "stream": True,
            },
        )
        chunks = [json.loads(line) for line in _sse_payloads(stream_resp.text)[:-1]]
        thought = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        streamed_tcs = [
            tc_delta for c in chunks for tc_delta in c["choices"][0]["delta"].get("tool_calls", [])
        ]
        assert thought == "Check line 10 first."
        assert content == "Let me inspect it."
        assert streamed_tcs[0]["function"]["name"] == "read_file"
        assert json.loads(streamed_tcs[0]["function"]["arguments"]) == {
            "path": "a.py",
            "start_line": 10,
        }
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

    # 2. Qwen3-Coder / Qwen4 XML <tool_call><function=...><parameter=...> preserving indentation
    xml_out = (
        "<think>Patch indented block.</think>\n"
        "<tool_call>\n"
        "<function=edit_file>\n"
        "<parameter=path>\nsrc/a.py\n</parameter>\n"
        "<parameter=old_string>\n    return 1\n</parameter>\n"
        "<parameter=new_string>\n    return 2\n</parameter>\n"
        "<parameter=replace_all>\ntrue\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    app_xml = create_mlx_app(_ChunkedOutputEngine(xml_out, chunk_size=5), model_name="qwen4-mlx")
    async with _client(app_xml) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "patch"}], "tools": tools},
        )
        assert resp.status_code == 200
        xml_choice = resp.json()["choices"][0]
        assert xml_choice["finish_reason"] == "tool_calls"
        parsed_args = json.loads(xml_choice["message"]["tool_calls"][0]["function"]["arguments"])
        assert parsed_args == {
            "path": "src/a.py",
            "old_string": "    return 1",
            "new_string": "    return 2",
            "replace_all": True,
        }

        # Without `tools` in the request, literal `<tool_call>` markup stays in content.
        literal = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "show syntax"}]},
        )
        assert literal.status_code == 200
        assert "<tool_call>" in literal.json()["choices"][0]["message"]["content"]


def test_mlx_parser_handles_single_character_chunks_and_malformed_calls():
    from drove.workers.mlx_worker import _ChatStreamParser

    parser = _ChatStreamParser(parse_tools=True, tool_schemas={}, initial_think=True)
    raw = (
        'plan</think>\r\n<tool_call>{"name":"first","arguments":{}}</tool_call>'
        '<tool_call>invalid</tool_call><tool_call>{"name":"second"}</tool_call>tail<'
    )
    deltas = [delta for char in raw for delta in parser.feed(char)] + parser.flush()
    calls = [call for delta in deltas for call in delta.get("tool_calls", [])]
    assert [call["index"] for call in calls] == [0, 1]
    assert [call["function"]["name"] for call in calls] == ["first", "second"]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "plan"
    assert "".join(d.get("content", "") for d in deltas) == "<tool_call>invalid</tool_call>tail<"


def test_mlx_parser_handles_multi_xml_null_args_empty_unclosed_and_prose_prefix():
    from drove.workers.mlx_worker import _ChatStreamParser, _extract_tool_schemas

    schemas = _extract_tool_schemas(
        [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "properties": {
                            "path": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                            "flag": {"type": ["boolean", "null"]},
                        }
                    },
                },
            }
        ]
    )
    parser = _ChatStreamParser(parse_tools=True, tool_schemas=schemas)
    raw = (
        "Prose mentioning <tool_call> tag then "
        '<tool_call>{"name":"ping","arguments":null}</tool_call>'
        "<tool_call>"
        "<function=read_file><parameter=path>123</parameter><parameter=flag>True</parameter></function>"
        "<function=read_file><parameter=path>456</parameter><parameter=flag>False</parameter></function>"
        "</tool_call>"
        "<tool_call>"
    )
    deltas = [d for ch in raw for d in parser.feed(ch)] + parser.flush()
    calls = [c for d in deltas for c in d.get("tool_calls", [])]
    assert [c["function"]["name"] for c in calls] == ["ping", "read_file", "read_file"]
    assert json.loads(calls[0]["function"]["arguments"]) == {}
    assert json.loads(calls[1]["function"]["arguments"]) == {"path": "123", "flag": True}
    assert json.loads(calls[2]["function"]["arguments"]) == {"path": "456", "flag": False}
    content = "".join(d.get("content", "") for d in deltas)
    assert "Prose mentioning <tool_call> tag then " in content
    assert content.endswith("<tool_call>")


def test_mlx_chat_template_kwargs_not_gated_on_tools_and_filters_reserved():
    from drove.workers.mlx_worker import MlxLmRuntime

    seen: list[dict[str, Any]] = []

    class FakeTokenizer:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def apply_chat_template(self, messages, **kwargs):
            seen.append(kwargs)
            return [1, 2, 3]

    rt = MlxLmRuntime.__new__(MlxLmRuntime)
    rt._tokenizer = FakeTokenizer()
    tokens = rt._apply_chat_template(
        [{"role": "user", "content": "hi"}],
        chat_template_kwargs={"enable_thinking": False, "tokenize": False, "chat_template": "evil"},
    )
    assert tokens == [1, 2, 3]
    assert seen == [{"tokenize": True, "add_generation_prompt": True, "enable_thinking": False}]


def test_mlx_runtime_cache_prompt_false_preserves_active_prefix_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlx(["ok"])
    fake.install(monkeypatch)
    runtime = MlxLmRuntime(tmp_path)

    # Turn 1 establishes the main conversation's prefix cache: [1, 2, 3, 4, 100].
    _generate(runtime, [1, 2, 3, 4])
    main_cache = runtime._cache
    assert fake.prompts[-1] == [1, 2, 3, 4]

    # One-shot side request (e.g. /title) with cache_prompt=False uses a throwaway cache.
    _generate(runtime, [99, 98, 97], cache_prompt=False)
    assert fake.prompts[-1] == [99, 98, 97]
    assert runtime._cache is main_cache
    assert fake.kwargs[-1]["prompt_cache"] is not main_cache

    # Even a failing one-shot request leaves the main prefix cache intact.
    fake.fail_after = 0
    with pytest.raises(RuntimeError, match="out of memory"):
        _generate(runtime, [88, 87], cache_prompt=False)
    fake.fail_after = None
    assert runtime._cache is main_cache

    # Turn 2 of the main conversation still reuses the full 5-token cached prefix.
    _generate(runtime, [1, 2, 3, 4, 100, 5, 6])
    assert fake.prompts[-1] == [5, 6]
    assert fake.trims == []


@pytest.mark.asyncio
async def test_mlx_http_honors_and_validates_cache_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlx(["ok"])
    fake.install(monkeypatch)
    runtime = MlxLmRuntime(tmp_path)
    app = create_mlx_app(runtime, model_name="qwen-mlx")
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Bad type is rejected with HTTP 400.
        bad = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "cache_prompt": "false"},
        )
        assert bad.status_code == 400

        # Establish cache via a normal chat turn: tokens [10, 4] -> caches [10, 4, 100].
        r1 = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "abcd"}]},
        )
        assert r1.status_code == 200
        assert fake.prompts[-1] == [10, 4]

        # Side request with cache_prompt=False must not evict the cached conversation.
        side = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "title"},
                    {"role": "user", "content": "x"},
                ],
                "cache_prompt": False,
            },
        )
        assert side.status_code == 200
        assert fake.prompts[-1] == [10, 5, 10, 1]

        # Completion with cache_prompt=False also preserves the cached prefix.
        comp = await client.post(
            "/v1/completions",
            json={"prompt": "AB", "cache_prompt": False},
        )
        assert comp.status_code == 200
        assert fake.prompts[-1] == [65, 66]

        # Next chat turn sharing prefix [10, 4] still reuses the cached prefix!
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "abcd"},
                    {"role": "user", "content": "efghij"},
                ]
            },
        )
        assert r2.status_code == 200
        assert fake.prompts[-1] == [10, 6]
