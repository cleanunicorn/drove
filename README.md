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

[Install](#install) · [Quickstart](#quickstart) · [Features](#features) · [Documentation](#documentation)

</div>

## Install

**Interactive installer & setup wizard (fastest)** — one command on **Linux or macOS**
(requires Git, Make, and `curl`; no Python 3.14, [uv](https://docs.astral.sh/uv/), or
`llama.cpp` pre-install required):

```bash
curl -LsSf https://raw.githubusercontent.com/cleanunicorn/drove/main/install.sh | bash
```

Installs `drove`, then walks you through installing `llama.cpp`, hardware-tuned
config (`drove init --auto-tune`), checking readiness (`drove doctor`),
downloading a starter model, and optionally enabling the background service,
shell completions, and coding-agent integration. (From a checkout, run
`./install.sh` or `make setup`; pass `--no-wizard` for a non-interactive install,
or `--wizard-only` to re-run the wizard later.)

**Or run the steps manually** (**Step 1 of 4**):

```bash
git clone https://github.com/cleanunicorn/drove.git
cd drove
make install
make install-llama   # installs llama-server if not on PATH (optional on Apple Silicon MLX / audio)
```

When you see `[drove] installation complete` and `[drove] llama-server installed`
(or `already installed`), both the CLI and GGUF backend are ready.

- `make install` bootstraps `uv` if missing and installs Python 3.14 and `drove`
  into an isolated `uv` tool environment (leaving your system Python untouched),
  with speech-to-text and Apple Silicon MLX extras (Apple Silicon Macs get
  `mlx-lm` automatically; Linux skips it; use `make install DROVE_EXTRAS=` for a
  minimal text-only install).
- `make install-llama` installs [`llama-server`](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)
  via Homebrew on macOS (or a prebuilt release if Homebrew is absent) and via the
  latest matching CUDA/ROCm/Vulkan/CPU GitHub release on Linux into
  `~/.local/bin/llama-server` (override with `LLAMA_BACKEND=cuda|rocm|vulkan|cpu`
  or `LLAMA_FORCE=1` to upgrade).
- Later, `drove upgrade` updates drove itself to the latest `main` on GitHub,
  keeping your extras (see [Upgrade drove](./docs/operations.md#upgrade-drove)).

## Quickstart

With `make install` done, you are 1 of 4 steps in — three short steps remain to
your first reply (no manual `llama-server` flags or port juggling).

### Step 2 of 4 · Initialize and get a model

```bash
drove init --auto-tune                                             # detects GPU/CPU and writes tuned defaults
drove models download -y unsloth/Qwen3-8B-GGUF:Q4_K_M --name qwen  # ~5 GB (8+ GB RAM/VRAM)
```

Wait for `drove / Download complete` (`drove doctor` checks host and backend readiness at any time).

Want a faster <1 GB test download? Use `unsloth/Qwen3-0.6B-GGUF:Q4_K_M --name qwen` (~0.5 GB) instead.
Already have local `.gguf` models? Point drove at them with
`drove config models_dir /path/to/your/models` and check their names with
`drove models list` — no download needed.

### Step 3 of 4 · Start the server

```bash
drove serve --host 127.0.0.1
```

Wait for `Endpoint  http://127.0.0.1:8080/v1`, then leave it running and open a
second terminal for Step 4.

### Step 4 of 4 · Send your first request

The first request wakes `qwen` automatically (expect a short pause while weights
load, then the reply arrives and the model stays warm for 30 minutes).

Chat directly from the terminal:

```bash
drove chat qwen
```

Or call the OpenAI-compatible API with `curl` or any OpenAI SDK:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Write a haiku about lazy servers."}]}'
```

After your first reply, you can set `drove config default_model qwen` to skip
typing the model name, or omit `:QUANT` on future downloads to pick
quantizations interactively with RAM estimates. For the Python SDK, audio
quickstarts, and step-by-step verification, see
[Getting started](./docs/getting-started.md).

> **Keep it running in the background:** run `make service-install` to set up a
> `systemd` (Linux) or `launchd` (macOS) user service. Note that `drove server`
> binds `0.0.0.0` (all interfaces) by default — run
> `drove config listen_host 127.0.0.1` first to keep a background service
> local-only. See [Running drove](./docs/operations.md).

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
