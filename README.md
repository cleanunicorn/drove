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

[Quickstart](#quickstart) · [Commands](#commands) · [Full CLI reference](./docs/cli.md) · [Installation](#installation) · [Documentation](#documentation)

</div>

## Quickstart

On **Linux or macOS**, start with Git, Make and `curl`. Setup installs
Python 3.14 and uv. It offers to install **Go 1.25+** if the chat client
needs a local build. If it can't find a working `llama-server`, **press Enter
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

The wizard tunes the config to your hardware and offers **Qwen3-8B** as
`qwen` (~5 GB download, 8+ GB RAM/VRAM). For a smaller test, choose
**Qwen3-0.6B** as `qwen-tiny` (~0.5 GB). Set your download as the default
when prompted. [`drove chat`](./docs/commands/chat.md) then opens it by name.
The first message waits for the weights to load. After 30 minutes idle,
Drove unloads the model by default.

> **Local access** — [`drove serve`](./docs/commands/server.md) listens on
> `0.0.0.0` (all interfaces) by default and has no API authentication. Use
> `--host 127.0.0.1` as above or save `drove config listen_host 127.0.0.1`
> before installing a [background service](./docs/operations.md#install-a-background-user-service).

To use an OpenAI client, set its base URL to `http://127.0.0.1:8080/v1`.
Use the exact model name from [`drove models list`](./docs/commands/models.md#drove-models-list).

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Write a haiku about lazy servers."}]}'
```

See [Getting started](./docs/getting-started.md) for a step-by-step install,
a first request with the Python SDK and help verifying the server.

## Commands

The examples use the wizard's `qwen` model. Browse the
[CLI reference](./docs/cli.md) for every subcommand and global option,
or run `drove COMMAND --help` in your terminal.

### Download and inspect models

[`drove models`](./docs/commands/models.md) manages local weights and their
settings. For a GGUF [download](./docs/commands/models.md#drove-models-download),
choose a quantization interactively with memory estimates, or add `:QUANT`
to the repository name. `--name` sets the ID for chat and API calls.

```bash
drove models download unsloth/Qwen3-8B-GGUF:Q8_0 --name qwen-q8
drove models list
drove models info qwen-q8
```

[`drove models info`](./docs/commands/models.md#drove-models-info) shows
the model's capabilities, size and settings without loading it. If a
download stops, [rerun the same command](./docs/commands/models.md#download-progress-and-recovery)
to reuse completed files.

### Serve models and check status

[`drove serve`](./docs/commands/server.md) (also `drove server`) starts one
OpenAI-compatible endpoint for your local models. It loads a backend on the
first request and evicts the least recently used idle models to stay within
your [resource limits](./docs/operations.md#set-a-resource-budget).
[Prompt caching](./docs/configuration.md#prompt-cache) can speed up repeat
requests after a model wakes up.

```bash
drove serve --host 127.0.0.1
# In another terminal
drove server status --watch
```

[`drove server status`](./docs/commands/server.md#drove-server-status)
shows loaded models, active requests and idle timers. Add `-V` for memory,
token counts and speed. Ctrl+C stops the watcher.

### Chat and work on code

[`drove chat`](./docs/commands/chat.md) opens a terminal chat with the
default model or a model picker. Run it from a project directory to work
with files and shell tools. Use `/model` to switch models, `/image` to
[attach an image to a vision model](./docs/commands/chat-controls.md#images)
and `/help` to see [slash commands](./docs/commands/chat.md#chat-controls).

```bash
drove chat qwen
drove chat --continue
drove chat qwen -p "Summarize README.md"
```

`--continue` reopens the latest conversation for this directory and endpoint.
[`-p`](./docs/commands/chat.md#headless-chat) runs one task and exits. Add
`--json` for streaming events. For a guided coding task, see
[the harness guide](./docs/harness.md) and [tool approvals](./docs/commands/chat-tools.md#tool-approvals).

Press **F2** to see remaining context, token counts and generation speed
in the [side pane](./docs/commands/chat-controls.md#side-pane).

![Drove Chat showing a failed upload test, a successful rerun, command times and the session pane](./assets/chat-tui.png)

### Tune and configure a model

[`drove tune`](./docs/commands/tune.md) previews hardware recommendations.
With no model name it targets the host. With a name, `--apply` saves the
settings in a TOML file beside that model. Use `--all` to tune all installed
GGUF, Clef and MLX models. You can also
[benchmark a GGUF model](./docs/commands/tune.md#benchmark-a-gguf-model)
on your own hardware.

```bash
drove tune qwen --profile coding
drove tune qwen --profile coding --apply
drove models config qwen ctx_size 32768
drove config default_model qwen
```

Use [`drove models config`](./docs/commands/models.md#drove-models-config)
for backend parameters such as context size. Add `--global` in place of
the model name for shared defaults. Startup parameters take effect the
next time the model loads. [`drove config`](./docs/commands/config.md)
controls application settings such as the default model and idle timeout.

### Inspect requests

[`drove observe`](./docs/commands/observe.md) searches recorded traffic.
Logging is off by default. Enable it, send a request through the server,
then browse the log in the terminal or in a browser with
[`drove observe web`](./docs/commands/observe.md#drove-observe-web).

```bash
drove config observe true
drove chat qwen -p "Hello"
drove observe -m qwen
```

Logs can contain prompts and replies. `drove config observe false` stops
recording. See [retention and redaction](./docs/configuration.md#request-log-retention).

### More commands

| Command | Use it to |
| --- | --- |
| [`drove init`](./docs/commands/init.md) | Create a config file, optionally tuned to your hardware. |
| [`drove doctor`](./docs/commands/doctor.md) | Check hardware, backend installations and memory budgets. |
| [`drove runtime`](./docs/commands/runtime.md) | Install, verify, update or roll back private llama.cpp builds. |
| [`drove integrate`](./docs/commands/integrate.md) | Register models in pi, opencode or Kilo Code, or connect bb. |
| [`drove acp`](./docs/commands/acp.md) | Let an Agent Client Protocol client launch Drove's coding agent. |
| [`drove sessions export`](./docs/commands/sessions.md) | Write a saved chat to Markdown or HTML. |
| [`drove upgrade`](./docs/commands/upgrade.md) | Preview or install an update to Drove. |
| [`drove completions`](./docs/commands/completions.md) | Generate or install shell completions. |
| [`drove logo`](./docs/commands/logo.md) | Preview the terminal logos and customize the startup banner. |

## Supported workloads

| Workload | Backend | Guide |
| --- | --- | --- |
| Text & vision | `llama-server` for GGUF text and vision models. On Apple Silicon, `mlx-lm` also serves text-only models. | [Text and vision](./docs/text-and-vision.md) |
| Managed llama.cpp | Build, upgrade and roll back CPU and GPU profiles | [Runtimes](./docs/runtimes.md) |
| Clef-2 | Score typed questions with a GGUF decision model (`/v1/systemone`) | [Clef-2](./docs/clef.md) |
| Speech-to-text | Built-in ONNX worker (`/v1/audio/transcriptions`) | [Speech-to-text](./docs/speech-to-text.md) |
| Text-to-speech | Kokoro, Qwen3-TTS, Chatterbox, Fish, KittenTTS 2 (`/v1/audio/speech`) | [Text-to-speech](./docs/text-to-speech.md) |

## Installation

Interactive `drove chat` uses the [Go chat interface](./go/chat/README.md).
Tagged releases ship prebuilt binaries for Linux and macOS. Drove checks
the source digest and SHA-256 checksum before caching a download. If no
matching binary is available, Drove can compile the bundled sources locally
with **Go 1.25 or newer**. The [Go chat guide](./docs/go-migration.md)
explains prebuilt binaries, upgrading, resuming sessions, and managing a
standalone client.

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
a CUDA, ROCm, Vulkan or CPU build.

`make install-llama` tries Drove's Python first, then `python3` on your
`PATH`, then `uv` if neither interpreter is available. Extracting a release
archive requires Python's `tarfile.data_filter`, included in Python 3.12
and later. If your `python3` lacks it, run `make install` first to use
Drove's Python 3.14.

If your shell can't find the installed binary, run
`export PATH="$HOME/.local/bin:$PATH"` and repeat the checks.
If you installed it elsewhere, run `drove config llama_server_bin /path/to/llama-server`.

**Ubuntu or Debian, including WSL2** — If the installer reports missing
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
  and downloads or builds the chat client. Use `make install-go` to install or
  upgrade the compiler separately.
- `make install-llama` keeps a working installation. Use `LLAMA_FORCE=1` to
  upgrade or `LLAMA_BACKEND=cuda|rocm|vulkan|cpu` to select a Linux build.
- Already have `.gguf` files? Run `drove config models_dir /path/to/models`
  to use that directory, then `drove models list` to see their names.
- Omit `:QUANT` on a download to pick a quantization interactively with RAM estimates.
- From a checkout, `./install.sh` (or `make setup`) runs the same wizard;
  `--no-wizard` installs non-interactively and `--wizard-only` re-runs setup later.

</details>

## Documentation

The [documentation hub](./docs/README.md) lists all guides and references.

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
