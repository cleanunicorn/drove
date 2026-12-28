# Architecture

[Docs](./README.md) / Architecture

drove separates request routing, model lifecycle, and backend execution.
The CLI and TUI use the same configuration and model store as the proxy.

## Request flow

[`drove serve`](./commands/server.md) uses the Go streaming proxy by default.
It asks the Python server manager to prepare the model over a private Unix
socket, streams the request and response directly to and from the backend,
then releases the model for idle eviction. With `--proxy python`, FastAPI
and httpx handle the same flow in the manager's process.

```text
Client → Drove proxy (Go or Python)
           → ServerManager.ensure_running(model)
               → if not running: spawn backend subprocess
                   (GGUF → llama-server, .mlx → python -m drove.workers.mlx_worker,
                    ONNX speech-to-text → python -m drove.workers.asr,
                    .tts text-to-speech → uv run --python 3.12 … workers/tts_runtime/worker.py)
               → wait for backend /health
           → forward request to backend and relay response
           → reset inactivity timer
```

## Core modules

- [`go/cmd/drove-proxy/`](../go/cmd/drove-proxy/) and [`go/internal/proxy/`](../go/internal/proxy/) — default Go streaming HTTP/SSE data plane (talks to Python's private UDS control plane in [`proxy_control.py`](../src/drove/proxy_control.py); falls back to Python if Go is unavailable)
- [`proxy.py`](../src/drove/proxy.py) — FastAPI reverse proxy (fallback and `--proxy python` implementation) and control plane host
- [`server_manager.py`](../src/drove/server_manager.py) — lifecycle management for backend subprocesses
- [`backend.py`](../src/drove/backend.py) — picks the backend for a model (llama-server, MLX worker, ASR worker, or TTS worker)
- [`hardware.py`](../src/drove/hardware.py) — host RAM, CPU topology, Metal wired-memory and CUDA/ROCm VRAM detection (`nvidia-smi`, sysfs, then `llama-server --list-devices`), the Apple Silicon and Linux auto-tuning heuristics, llama-server capability probing (`--help`), and per-model GGUF/MLX recommendations (MoE cache or partial `--n-cpu-moe` offload, lazy PLE/Engram, `--fit`, KV quantization, embedded `draft-mtp`)
- [`gguf.py`](../src/drove/gguf.py) — minimal GGUF reader: sliding-window detection, model metadata (including embedded MTP layers), and routed-expert / PLE-Engram / vision-projector sizing behind per-model tuning
- [`gguf_blood.py`](../src/drove/gguf_blood.py) — default [Blood reader](./configuration.md#blood-gguf-reader) for GGUF metadata. [`gguf_binary.py`](../src/drove/gguf_binary.py) locates the [helper](../src/drove/_gguf/main.blood), which maps the same open file through `/dev/fd/0` and returns a versioned JSON header. Python validates the reply, reads the tensor table and handles fallback.
- [`launchd.py`](../src/drove/launchd.py) — the macOS launchd user-agent plist behind `make service-install`
- [`workers/mlx_worker.py`](../src/drove/workers/mlx_worker.py) — Apple Silicon MLX text worker with prefix KV reuse, disk cache persistence, and draft-model speculative decoding
- [`workers/asr.py`](../src/drove/workers/asr.py) — built-in ONNX speech-to-text worker (CoreML / CUDA / CPU)
- [`workers/tts_runtime/`](../src/drove/workers/tts_runtime/) — text-to-speech worker (`worker.py`), the Kokoro, Qwen3-TTS,
  Chatterbox, Fish, and KittenTTS 2 engines (`engines.py`), and one requirements file per engine
- [`config.py`](../src/drove/config.py) — global config loading + defaults
- [`model_config.py`](../src/drove/model_config.py) — per-model config parsing
- [`atomic_write.py`](../src/drove/atomic_write.py) — the one atomic file writer (exclusive temp file beside the target, then rename) behind chat sessions, download records and agent configs
- [`snapshots.py`](../src/drove/snapshots.py) — per-turn snapshots of the chat's working directory in a private git repository under `snapshots_dir`, behind chat `/undo` and `/diff`; the user's own repository is only read
- [`tui/`](../src/drove/tui/) — headless Python chat controller and Go frontend adapter
- [`go/chat/`](../go/chat/) — Go interactive chat frontend and startup model picker, plus the `drove observe` request browser and download quantization picker (`drove-chat observe` / `pick`)
- [`go_screens.py`](../src/drove/go_screens.py) — launches the `drove observe` and download quantization picker Go screens (with a plain numbered prompt fallback for downloads when no Go client is available)
- [`go_release.py`](../src/drove/go_release.py) — downloads and verifies SHA-256-checked prebuilt `drove-chat` and `drove-proxy` release binaries matching the installed Go source digest before falling back to local Go compilation
- [`cli/`](../src/drove/cli/) — Typer CLI, including `doctor.py` (`drove doctor`, `drove tune`) and `upgrade.py` ([`drove upgrade`](./operations.md#upgrade-drove), which skips reinstalling a current uv tool)

## Interactive chat

Interactive `drove chat` runs a Go terminal frontend backed by a Python
controller. [`go_transport.py`](../src/drove/tui/go_transport.py) locates a
standalone executable or asks [`chat_binary.py`](../src/drove/chat_binary.py)
for a cached, prebuilt release, or locally built binary from the packaged Go
sources (falling back to Go 1.25+ locally when no matching prebuilt binary is
available). It starts the client as a child process and exchanges versioned JSON
messages over a private socket pair. The client needs no listening port.

[`go_client.py`](../src/drove/tui/go_client.py) translates controller state
into display updates and routes user actions back to Python. Bubble Tea
handles terminal input and rendering. The headless [chat controller](../src/drove/tui/app.py)
owns model requests, command dispatch, tool execution, permission checks,
snapshots, and session writes, with no Textual screen or widget layer.

Headless requests (`drove chat -p`) bypass the Go frontend and require no Go
toolchain. See the [Go chat guide](./go-migration.md) for Go setup, standalone
client overrides, and recovery after a disconnect.

## Process model

- A model process is started lazily when the first request arrives.
- The backend per model depends on its file type: `.gguf` models run `llama-server`,
  `.mlx` models run the Apple Silicon MLX worker, `.onnx` speech-to-text models run the
  built-in ASR worker, and `.tts` registrations run the text-to-speech worker. An explicit
  `backend` key in the sidecar overrides the file type.
- The TTS engines need PyTorch versions capped below drove's Python 3.14, so the TTS worker
  runs under `uv run --no-project --python 3.12 --with-requirements <engine>.txt`. uv builds
  and caches one environment per engine on first start; drove's own environment is untouched.
  The worker runs in its own process group so the whole tree is stopped on idle shutdown.
- Every backend shares the same health check, idle timeout, LRU eviction and memory
  budget. Drove can persist [prompt caches](./configuration.md#prompt-cache)
  for llama-server and MLX models.
- `drove` keeps request-path behavior transparent by forwarding requests directly.
- After inactivity timeout, the backend process is terminated to release resources.
- Backend stdout is discarded; stderr is drained continuously into a bounded 256 KB tail that
  is attached to startup-failure exceptions as notes and logged on the server; it is never
  sent to clients. No backend output can block a backend.
- Startup failures reach clients as short actionable messages (404 unknown model, 500 invalid
  config or unexpected error, 503 backend unavailable or unhealthy) that name the cause and
  the next step. `startup_errors.py` matches backend stderr against known failure signatures
  (unsupported model type or architecture, rejected flag, missing dependency, out of memory,
  unreadable weights, slow start) and builds the message from fixed text; a value quoted from
  stderr must be a safe identifier or flag. The model config and backend are validated before
  any idle restart or eviction.
- Stopping sends SIGTERM, then SIGKILL after 10 s (120 s for an MLX worker, which writes its
  whole KV cache to disk while shutting down); the final wait is bounded too, so a process
  whose descendants keep a pipe open cannot hold the manager lock. A partial MLX cache file
  left by a killed save is deleted the next time the cache directory is pruned.
- The manager lock guards only the model registry and eviction decisions. A starting model is
  registered (it counts toward capacity) and marked as starting; the lock is released while it
  waits for health and restores its prompt cache. Meanwhile requests for already-loaded models
  are claimed without the lock, further requests for the starting model wait for it and then
  share it, and eviction never picks it. The idle watcher re-checks under the lock that a model
  is still unclaimed and idle before stopping it.

[Docs](./README.md) · [CLI](./cli.md) · [Configuration](./configuration.md) · [Troubleshooting](./troubleshooting.md)
