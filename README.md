<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-dark.svg">
  <img alt="drove" src="./assets/logo.svg" width="360">
</picture>

### Local models on demand.

**Stop letting idle models pin your VRAM and stop juggling ports across backends.**  
drove puts one OpenAI-compatible endpoint in front of `llama.cpp`, Apple Silicon `MLX`, ONNX speech-to-text, and local text-to-speech — waking models on the first request, keeping KV caches warm across swaps, and putting them back to sleep when idle.

<br>

![Python](https://img.shields.io/badge/python-3.14+-3776AB?logo=python&logoColor=white)
![OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-412991?logo=openai&logoColor=white)
![Backends](https://img.shields.io/badge/backends-llama.cpp%20%C2%B7%20MLX%20%C2%B7%20ONNX%20%C2%B7%20TTS-C45A3A)

[Quickstart](#quickstart--chat-with-a-local-model-in-3-commands) · [Features](#features) · [Documentation](#documentation)

</div>

## Quickstart — chat with a local model in 3 commands

On **Linux or macOS** (needs Git, Make and `curl`; Python 3.14, uv and llama.cpp are installed for you):

```bash
# 1. Install drove + llama.cpp and download a starter model (press Enter to accept the defaults)
curl -LsSf https://raw.githubusercontent.com/cleanunicorn/drove/main/install.sh | bash

# 2. Start the server (skip this if you enabled the background service in step 1)
drove serve --host 127.0.0.1

# 3. In a second terminal, start chatting
drove chat
```

That's it: the first message wakes the model (a short pause while weights load), and
it stays warm for 30 minutes. The wizard tunes the config to your GPU/CPU, downloads
**Qwen3-8B** (~5 GB, 8+ GB RAM/VRAM — or pick the ~0.5 GB **Qwen3-0.6B** for a quick
test) and sets it as your default, so `drove chat` needs no arguments.

**Same endpoint, any OpenAI client** — point it at `http://127.0.0.1:8080/v1` (use the model name from `drove models list`):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Write a haiku about lazy servers."}]}'
```

Next: [connect a coding agent](./docs/text-and-vision.md) with `drove integrate <agent>`,
run drove in the background with `make service-install` (see
[Running drove](./docs/operations.md)), or follow
[Getting started](./docs/getting-started.md) for the Python SDK and audio.

<details>
<summary><b>Install manually instead of using the wizard</b></summary>

```bash
git clone https://github.com/cleanunicorn/drove.git && cd drove
make install                 # drove + Python 3.14 in an isolated uv tool env
make install-llama           # llama-server (optional on Apple Silicon MLX / audio-only)
drove init --auto-tune       # detect GPU/CPU, write tuned defaults
drove models download -y unsloth/Qwen3-8B-GGUF:Q4_K_M --name qwen
drove config default_model qwen
drove serve --host 127.0.0.1 # then, in a second terminal: drove chat
```

- `make install` bootstraps `uv` if missing and installs `drove` into an isolated
  `uv` tool environment (your system Python is untouched), with speech-to-text and
  Apple Silicon MLX extras (`make install DROVE_EXTRAS=` for a minimal text-only install).
- `make install-llama` installs [`llama-server`](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)
  via Homebrew on macOS (or a prebuilt release) and via the matching CUDA/ROCm/Vulkan/CPU
  GitHub release on Linux into `~/.local/bin/llama-server` (override with
  `LLAMA_BACKEND=cuda|rocm|vulkan|cpu`, or `LLAMA_FORCE=1` to upgrade).
- Already have `.gguf` files? Skip the download: `drove config models_dir /path/to/models`,
  then `drove models list` shows their names.
- Omit `:QUANT` on a download to pick a quantization interactively with RAM estimates.
- From a checkout, `./install.sh` (or `make setup`) runs the same wizard;
  `--no-wizard` installs non-interactively and `--wizard-only` re-runs setup later.
- `drove doctor` checks host and backend readiness at any time, and `drove upgrade`
  updates drove to the latest `main` (see [Upgrade drove](./docs/operations.md#upgrade-drove)).

</details>

> **Security note:** `drove server` binds `0.0.0.0` (all interfaces) by default and has
> no API auth. Pass `--host 127.0.0.1` as above, or run
> `drove config listen_host 127.0.0.1` before installing the background service.

## Features

### One endpoint for text, vision, and speech

Stop juggling separate ports, flags, and scripts for each backend. Point any
OpenAI client at `http://127.0.0.1:8080/v1` and drove routes each model to the
right local backend:

| Workload | Backend | Guide |
| --- | --- | --- |
| Text & vision | `llama-server` (GGUF) or `mlx-lm` (Apple Silicon — no `llama-server` needed) | [Text and vision](./docs/text-and-vision.md) |
| Speech-to-text | Built-in ONNX worker (`/v1/audio/transcriptions`, no `llama-server` needed) | [Speech-to-text](./docs/speech-to-text.md) |
| Text-to-speech | Kokoro, Qwen3-TTS, Chatterbox, Fish, KittenTTS 2 (`/v1/audio/speech`, no `llama-server` needed) | [Text-to-speech](./docs/text-to-speech.md) |

```text
OpenAI client / curl / drove chat / coding agent
                      │
                      ▼
              drove proxy :8080
                      │  lazy-start model if idle
                      ▼
   llama-server / MLX worker / ONNX worker / TTS worker
                      │
                      ▼
        response → idle timer → sleep (KV cached)
```

### Automatic lifecycle & resource budgets

- **Reclaim idle VRAM/RAM:** backends wake on demand and shut down automatically
  after a configurable idle timeout instead of pinning memory when unused.
- **Count & memory eviction:** set `max_loaded_models` or a memory budget so
  drove evicts least-recently-used models before switching exhausts VRAM/RAM.
- **Persistent prompt cache:** save and restore KV caches across idle shutdowns
  to avoid full prompt re-processing on wake (for both `llama.cpp` and `MLX`).
- **Live reload & diagnostics:** apply supported config changes without restarting,
  check host readiness with `drove doctor`, tune model offload with `drove tune`,
  and get actionable startup error messages instead of raw log dumps.

### Built-in terminal chat (`drove chat`)

- **Interactive TUI:** searchable model picker (`drove chat` or `/model`),
  vision image attachments (`/image` or drag-and-drop), reasoning controls
  (`/effort`, `/thinking`), in-conversation search (`Ctrl+F`), and context
  compaction (`/compact`).
- **Coding-agent workflow:** file and shell tools with granular approvals, `@`
  fuzzy file mentions, `!cmd` shell passthrough, `/undo` and `/diff` backed by
  private git snapshots, per-directory sessions (`-c` / `-r`), custom slash
  commands and skills, and project `AGENTS.md` / `CLAUDE.md` context.
- **Scriptable & remote-ready:** run single tasks headlessly with
  `drove chat MODEL -p TASK` (with optional `--json` event output), or point the
  TUI at any remote OpenAI-compatible endpoint via `-e`.

### Model management

- **Direct Hugging Face downloads:** pull GGUF, MLX, ONNX, and TTS models with
  `drove models download`, featuring an interactive quantization picker, RAM
  estimates, automatic `mmproj` vision projector detection, and resumable downloads.
- **Per-model configuration:** tune context size, GPU layers, speculative decoding,
  and arbitrary `extra_args` per model in sidecar TOMLs via `drove models config`.

### Coding-agent integration & observability

- **One-command agent setup:** register your local models with **pi**,
  **opencode**, and **Kilo Code** via `drove integrate <agent>`, with automatic
  context, vision, tools, and reasoning detection.
- **Live status & request inspection:** watch loaded models with
  `drove server status -w`, and browse optional request/response logs in the
  terminal (`drove observe`) or web UI (`drove observe web`).

## Documentation

Browse the [documentation hub](./docs/README.md) or jump straight to a topic:

| I want to… | Read |
| --- | --- |
| Install drove and verify my first request | [Getting started](./docs/getting-started.md) |
| Download, name, inspect, or tune models | [Managing models](./docs/models.md) |
| Stream text, send images, or connect a coding agent | [Text and vision](./docs/text-and-vision.md) |
| Transcribe audio or generate speech | [Speech-to-text](./docs/speech-to-text.md) · [Text-to-speech](./docs/text-to-speech.md) |
| Run a background service or inspect traffic | [Running drove](./docs/operations.md) |
| Look up commands, settings, or HTTP routes | [CLI](./docs/cli.md) · [Configuration](./docs/configuration.md) · [HTTP API](./docs/api.md) |
| Understand the internals or diagnose an error | [Architecture](./docs/architecture.md) · [Troubleshooting](./docs/troubleshooting.md) |

## Development

From a checkout with `uv` installed (targets sync the dev environment automatically):

```bash
make lint
make typecheck
make test
```

See [Contributing](./docs/contributing.md) for the branch and PR workflow, and
[Release process](./docs/deploy.md) for publishing.

[Report a bug](./.github/ISSUE_TEMPLATE/bug_report.md) ·
[Request a feature](./.github/ISSUE_TEMPLATE/feature_request.md)
