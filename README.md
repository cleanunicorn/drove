<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-dark.svg">
  <img alt="drove" src="./assets/logo.svg" width="360">
</picture>

### Local models, batteries and harness included.

**Stop letting idle models pin your VRAM and stop juggling ports across backends.**  
drove puts one OpenAI-compatible endpoint in front of `llama.cpp`, Apple Silicon `MLX`, ONNX speech-to-text, and local text-to-speech — waking models on the first request, keeping KV caches warm across swaps, and putting them back to sleep when idle.

<br>

![Python](https://img.shields.io/badge/python-3.14+-3776AB?logo=python&logoColor=white)
![OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-412991?logo=openai&logoColor=white)
![Backends](https://img.shields.io/badge/backends-llama.cpp%20%C2%B7%20MLX%20%C2%B7%20ONNX%20%C2%B7%20TTS-C45A3A)

[Quickstart](#quickstart--chat-with-a-local-model-in-3-commands) · [Quick tips](#quick-tips) · [What's inside](#whats-inside) · [Documentation](#documentation)

</div>

## Quickstart — chat with a local model in 3 commands

On **Linux or macOS**, start with Git, Make and `curl`. Setup installs
Python 3.14 and uv, and offers to install **Go 1.25+** locally for
`drove chat`. If it can't find a working `llama-server`, **press Enter
to install it** for the starter GGUF model. Already have Drove?
[Install just llama-server](#install-llama-server).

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

Interactive `drove chat` uses the [Go chat interface](./go/chat/README.md) and
requires **Go 1.25 or newer** locally. During `make install`, drove builds the
client automatically when Go is present, or asks if you want to install Go now
(you can also run `make install-go` later). The [Go chat guide](./docs/go-migration.md)
explains upgrading, resuming sessions, and managing a standalone client.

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

### Install llama-server

GGUF text and vision models need `llama-server`. Skip this step for MLX or
audio-only setups. [Clef-2 needs a patched build](./docs/clef.md#install-the-runtime).

Run `drove doctor` and look for **llama-server** under **Backends**. If it
shows a path, run that executable with `--version` to confirm it starts.
If it's missing, run the following from the
[Drove checkout](https://github.com/cleanunicorn/drove). If you don't have
a checkout yet, first run `git clone https://github.com/cleanunicorn/drove.git && cd drove`.

```bash
make install-llama
llama-server --version
drove doctor
```

The installer uses Homebrew on macOS when available. On Linux it selects
a CUDA, ROCm, Vulkan or CPU build. If your shell can't find the installed
binary, run `export PATH="$HOME/.local/bin:$PATH"` and repeat the checks.
If you installed it elsewhere, run `drove config llama_server_bin /path/to/llama-server`.

**Ubuntu or Debian, including WSL2:** If the installer reports missing
`libgomp.so.1`, install the OpenMP runtime in the same Linux terminal.
The installer already extracted the files, so skip the download and test
the installed binary directly.

```bash
sudo apt-get update && sudo apt-get install -y libgomp1
"$HOME/.local/bin/llama-server" --version
"$HOME/.local/bin/llama-server" --list-devices
```

For CUDA, check that the device list includes your NVIDIA GPU.

Prefer a private build? With Git, CMake, a C/C++ toolchain and Make or Ninja,
run `drove runtime install` from any directory, then `drove runtime doctor`.
See [managed runtimes](./docs/runtimes.md) for GPU options and upgrades.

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

- `make install` bootstraps `uv` if missing, installs `drove` into an isolated
  `uv` tool environment (your system Python is untouched) with speech-to-text and
  Apple Silicon MLX extras (`make install DROVE_EXTRAS=` for a minimal text-only install),
  and builds the Go chat client (prompting to install Go 1.25+ if missing; run
  `make install-go` anytime).
- `make install-llama` keeps a working installation. Use `LLAMA_FORCE=1` to
  upgrade or `LLAMA_BACKEND=cuda|rocm|vulkan|cpu` to select a Linux build.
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

## Quick tips

**Download another model** — any GGUF, MLX, ONNX or TTS repo on Hugging Face (downloads resume, and vision projectors come along automatically):

```bash
drove models download unsloth/Qwen3-8B-GGUF          # no :QUANT → pick one with RAM estimates
drove models download unsloth/Qwen3-8B-GGUF:Q8_0 --name qwen-q8
drove models list                                    # names you can pass to drove chat / the API
```

**Tune a model for your hardware** — preview first, then write the settings:

```bash
drove tune qwen               # recommended context size, GPU offload and KV cache for this host
drove tune qwen --apply       # save them to the model's sidecar
drove tune qwen --profile coding --apply   # favor long prompts and reuse
drove tune --all --apply      # every downloaded model at once
```

**Increase the context size** (`ctx_size`) — for one model or for all of them:

```bash
drove models config qwen ctx_size 32768
drove models config --global ctx_size 16384
```

Startup settings apply the next time the model starts — restart `drove serve` to apply
them right away. A larger context needs more memory.

**More one-liners**

- Switch models inside a chat with `/model`; change the default with `drove config default_model <name>`.
- Keep models loaded longer: `drove config idle_timeout_seconds 3600` (`0` = never unload on idle).
- Hold several models at once: `drove config max_loaded_models 2`, or cap memory with `drove config max_memory 24GB`.
- Something wrong? `drove doctor` checks the host, backends and models.

### CLI logos

The setup wizard shows the block bison once. It also appears in new chats,
the empty Observe browser, interactive help, server startup, tuning, diagnostics,
model downloads, and `drove observe web`. Interactive `init`, `upgrade`, and
`integrate` show it too. Dry runs skip the banner.
In `drove server status --watch`, the logo animates once and stays still on
refresh. Short terminals keep the space for status data.

Only the animation changes each time. Try `DROVE_LOGO_ANIMATION=hop drove logo block`
to preview a move. Choose from `reveal`, `hop`, `nod`, `shake`, `charge`, `snort`,
and `sparkle`.

Run `drove logo` to see all eleven designs. Set `DROVE_LOGO` to a style name
to use another design, or `DROVE_LOGO=random` to rotate through all styles.
Set `DROVE_LOGO=off` to hide the banner or `DROVE_LOGO_ANIMATION=0`
to keep it still. Headless chat and
redirected command output skip startup banners. Help and logo previews still
print static artwork when redirected.

## What's inside

drove is four tools sharing one config and one model store.

### `drove serve` — the server

One OpenAI-compatible endpoint (`http://127.0.0.1:8080/v1`) in front of every local
backend. Models start on the first request that names them, stop after an idle
timeout, and are evicted least-recently-used first when you hit `max_loaded_models`
or `max_memory`. KV caches are saved across sleeps, so a woken model doesn't
re-process its prompt from scratch.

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

| Workload | Backend | Guide |
| --- | --- | --- |
| Text & vision | `llama-server` (GGUF) or `mlx-lm` (Apple Silicon — no `llama-server` needed) | [Text and vision](./docs/text-and-vision.md) |
| Managed llama.cpp | Build, upgrade and roll back CPU and GPU profiles | [Runtimes](./docs/runtimes.md) |
| Clef-2 | Score typed questions with a GGUF decision model (`/v1/systemone`) | [Clef-2](./docs/clef.md) |
| Speech-to-text | Built-in ONNX worker (`/v1/audio/transcriptions`) | [Speech-to-text](./docs/speech-to-text.md) |
| Text-to-speech | Kokoro, Qwen3-TTS, Chatterbox, Fish, KittenTTS 2 (`/v1/audio/speech`) | [Text-to-speech](./docs/text-to-speech.md) |

Supported config changes reload live, `drove server status -w` shows what's loaded,
and `make service-install` runs it as a `systemd`/`launchd` user service
([Running drove](./docs/operations.md)).

### `drove chat` — the harness

A terminal chat and coding agent for your local models (or any OpenAI-compatible
endpoint via `-e`). New to it? Follow [the harness guide](./docs/harness.md).

- **Chat:** searchable model picker (`/model`), image attachments (`/image` or
  drag-and-drop), reasoning controls (`/effort`, `/thinking`), search (`Ctrl+F`),
  model-generated session titles (`/title`), and context compaction (`/compact`).
- **Code:** file and shell tools with granular approvals, `@` file mentions, `!cmd`
  shell passthrough, `/undo` and `/diff` backed by private git snapshots, per-directory
  sessions (`-c` / `-r`), custom slash commands and skills, and project
  `AGENTS.md` / `CLAUDE.md` context.
- **Script:** `drove chat qwen -p "TASK"` runs one task headlessly (`--json` for events).

Prefer another agent? `drove integrate pi|opencode|kilo` registers your local models
with **pi**, **opencode**, or **Kilo Code**, including context, vision, tools and
reasoning capabilities.

Press **F2** in [Drove Chat](./docs/cli.md#chat-model-selection) to see context
headroom, generated tokens and generation speed. Expand a command to inspect
its timing and output. This scripted session uses the default `drove` theme.

![Drove Chat showing a failed upload test, a successful rerun, command times and the session pane](./assets/chat-tui.png)

### `drove tune` — the auto-config

Detects your GPU, VRAM, RAM and CPU topology and picks settings for you.
`drove init --auto-tune` writes host-wide defaults. `drove tune <model>` recommends
context size (`ctx_size`), GPU offload, MoE placement, KV-cache quantization
(`--kv-quant`) and speculative decoding. Add `--apply` to save those settings.
Use `--profile coding`, `chat`, or `throughput` to tune for a workload. Switch
back with `--profile auto`. Plan for another machine with `--vram 24GiB` or
`--platform macos --memory 128GiB`. Anything it doesn't cover is a
`drove models config` key away, or passed straight to `llama-server` via `extra_args`
([Managing models](./docs/models.md)).

For a GGUF model, run `drove tune qwen --bench --fix ctx_size --bench-output results.json`
to measure settings on your own hardware while preserving context length.
See [Benchmark a GGUF model](./docs/cli.md#benchmark-a-gguf-model) for
requirements, selective sweeps and how to read the report.

### `drove observe` — observability

Turn on request logging with `drove config observe true`, then browse every
request and response in the terminal (`drove observe`, filter with `-m MODEL`) or in
the browser (`drove observe web`). Pair it with `drove server status -w` for live
load state ([Running drove](./docs/operations.md)).

## Documentation

Browse the [documentation hub](./docs/README.md) or jump straight to a topic:

| I want to… | Read |
| --- | --- |
| Install drove and verify my first request | [Getting started](./docs/getting-started.md) |
| Download, name, inspect, or tune models | [Managing models](./docs/models.md) |
| Edit code with `drove chat` | [The coding harness](./docs/harness.md) |
| Stream text, send images, or connect a coding agent | [Text and vision](./docs/text-and-vision.md) |
| Transcribe audio or generate speech | [Speech-to-text](./docs/speech-to-text.md) · [Text-to-speech](./docs/text-to-speech.md) |
| Run a background service or inspect traffic | [Running drove](./docs/operations.md) |
| Look up commands, settings, or HTTP routes | [CLI](./docs/cli.md) · [Configuration](./docs/configuration.md) · [HTTP API](./docs/api.md) |
| Understand the internals or diagnose an error | [Architecture](./docs/architecture.md) · [Troubleshooting](./docs/troubleshooting.md) |

## Development

From a checkout with `uv` and Go 1.25+ installed (targets sync the dev environment automatically):

```bash
make lint
make typecheck
make test
make build-go-chat
```

See [Contributing](./docs/contributing.md) for the branch and PR workflow, and
[Release process](./docs/deploy.md) for publishing.

[Report a bug](./.github/ISSUE_TEMPLATE/bug_report.md) ·
[Request a feature](./.github/ISSUE_TEMPLATE/feature_request.md)
