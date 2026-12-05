"""Tests for the Apple Silicon MLX backend, downloader, ModelStore, and HTTP worker."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from drove.backend import BACKEND_MLX, detect_backend
from drove.config import Config, load_config
from drove.downloader import resolve_download
from drove.hardware import HardwareProfile
from drove.integrations import describe_model
from drove.model_config import ModelConfig, load_model_config
from drove.model_store import ModelStore
from drove.server_manager import BackendUnavailableError, ServerManager, _estimate_model_memory
from drove.workers.mlx import GenerationStep, MlxLmRuntime, create_mlx_app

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


def test_mlx_describe_model_infers_context_tools_reasoning_and_vision(tmp_path: Path) -> None:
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
    assert spec.tool_call is True
    assert spec.reasoning is True
    assert spec.vision is True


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
    assert "-m" in cmd and "drove.workers.mlx" in cmd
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

    # 3. Clean 503 BackendUnavailableError on non-Apple-Silicon hosts without mlx_lm
    linux_mgr = ServerManager(_isolated_config(tmp_path, models_dir=models_dir), hardware=linux_hw)
    with pytest.raises(BackendUnavailableError, match="Apple Silicon"):
        linux_mgr._build_mlx_command("qwen-mlx", marker, cfg, 8123, None)


# ── MLX FastAPI worker & prefix KV cache runtime ─────────────────────────────


class FakeMlxEngine:
    def __init__(self) -> None:
        self.closed = False

    def format_chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> list[int]:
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
    ) -> Iterator[GenerationStep]:
        n = len(prompt_tokens)
        yield GenerationStep("Hello", n, 1, 120.5)
        yield GenerationStep(" world!", n, 2, 125.0)
        yield GenerationStep("", n, 2, 125.0, finish_reason="stop")

    def close(self) -> None:
        self.closed = True


async def test_mlx_worker_chat_non_streaming_and_streaming() -> None:
    engine = FakeMlxEngine()
    app = create_mlx_app(engine, model_name="qwen-mlx")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://mlx"
    ) as client:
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
        lines = [
            line.removeprefix("data: ")
            for line in stream_resp.text.splitlines()
            if line.startswith("data: ")
        ]
        assert lines[-1] == "[DONE]"
        chunks = [json.loads(item) for item in lines[:-1]]
        assembled = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert assembled == "Hello world!"
        assert chunks[-1]["usage"]["completion_tokens"] == 2


def test_mlx_runtime_reuses_prefix_kv_cache_and_saves_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts_seen: list[list[int]] = []
    saved_files: list[str] = []

    class FakeTokenizer:
        def apply_chat_template(self, messages: list[dict[str, Any]], **kw: Any) -> list[int]:
            return [item for m in messages for item in [10, len(str(m.get("content", "")))]]

        def encode(self, text: str) -> list[int]:
            return [ord(c) for c in text]

    def fake_stream_generate(model: Any, tokenizer: Any, *, prompt: list[int], **kw: Any) -> Any:
        prompts_seen.append(list(prompt))
        yield SimpleNamespace(
            text="ok", token=99, generation_tokens=1, generation_tps=150.0, finish_reason="stop"
        )

    fake_mlx_lm = SimpleNamespace(
        load=lambda path: ("fake-model", FakeTokenizer()),
        stream_generate=fake_stream_generate,
    )
    fake_cache = SimpleNamespace(
        make_prompt_cache=lambda model, **kw: ["kv-state"],
        can_trim_prompt_cache=lambda cache: True,
        trim_prompt_cache=lambda cache, n: n,
        save_prompt_cache=lambda path, cache: (
            Path(path).write_bytes(b"kv"),
            saved_files.append(path),
        ),
        load_prompt_cache=lambda path: ["restored-kv"],
    )
    fake_sample = SimpleNamespace(make_sampler=lambda **kw: "sampler")

    modules = {
        "mlx_lm": fake_mlx_lm,
        "mlx_lm.models.cache": fake_cache,
        "mlx_lm.sample_utils": fake_sample,
    }
    monkeypatch.setattr("drove.workers.mlx.import_module", lambda name: modules[name])

    cache_file = tmp_path / "mlx-cache.safetensors"
    runtime = MlxLmRuntime(tmp_path, ctx_size=32768, prompt_cache_file=cache_file)

    # Turn 1: prompt [1, 2, 3, 4] → evaluates all 4 tokens, caches [1, 2, 3, 4, 99]
    list(runtime.generate_stream([1, 2, 3, 4], max_tokens=16, temp=0.7, top_p=1.0, top_k=0))
    assert prompts_seen[-1] == [1, 2, 3, 4]

    # Turn 2: prompt [1, 2, 3, 4, 99, 5, 6] → reuses 5 cached prefix tokens, evaluates only [5, 6]!
    list(
        runtime.generate_stream([1, 2, 3, 4, 99, 5, 6], max_tokens=16, temp=0.7, top_p=1.0, top_k=0)
    )
    assert prompts_seen[-1] == [5, 6]

    runtime.close()
    assert saved_files == [str(cache_file)]
    assert cache_file.with_name("mlx-cache.safetensors.tokens.json").is_file()

    # Fresh runtime restores the saved prompt cache from disk and skips the prefix immediately
    restored = MlxLmRuntime(tmp_path, ctx_size=32768, prompt_cache_file=cache_file)
    list(
        restored.generate_stream(
            [1, 2, 3, 4, 99, 5, 6, 99, 7], max_tokens=16, temp=0.7, top_p=1.0, top_k=0
        )
    )
    assert prompts_seen[-1] == [7]
