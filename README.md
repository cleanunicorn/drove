<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/logo-dark.svg">
  <img alt="Drove" src="./assets/logo.svg" width="360">
</picture>

# One local API for text, vision and speech

Use Drove's built-in terminal coding agent or connect an OpenAI-compatible
client. Drove routes each request to llama.cpp, MLX or a local speech
engine based on the model name.

[Quickstart](#quickstart) · [API](#use-the-api) · [Coding agent](#chat-and-work-on-code) · [Commands](#commands) · [Installation](#installation) · [Docs](./docs/README.md)

</div>

Drove loads each model on its first request and frees memory after
**30 minutes of inactivity** by default. When another model needs room,
Drove unloads the least recently used idle model first. You can
[set a memory budget](./docs/operations.md#set-a-resource-budget) and
[reuse cached prompts](./docs/configuration.md#prompt-cache) across model swaps.

## Quickstart

On **Linux or macOS** with Git, Make and `curl`, run the installer in a
terminal or follow the [manual installation](#installation) steps.

```bash
curl -LsSf https://raw.githubusercontent.com/cleanunicorn/drove/main/install.sh | bash
```

Accept the wizard's defaults to install [`llama-server`](#install-llama-server),
tune Drove for your hardware and download **Qwen3-8B** as `qwen`. Allow
about 5 GB for the download and at least 8 GB of RAM or VRAM.

- **Smaller download** — Choose Qwen3-0.6B (`qwen-tiny`, about 0.5 GB).
- **Apple Silicon** — Choose Qwen3-8B MLX (`qwen-mlx`) for native MLX text generation.
- **Existing GGUF files** — Enter their directory at the **Models folder**
  prompt and skip the starter download.

### Start the server and chat

If your shell can't find `drove`, follow the installer's `PATH` instructions
and open a new terminal.

If you enable the [background service](./docs/operations.md#install-a-background-user-service),
choose **`127.0.0.1`** for access from this machine only. The wizard starts
the server for you.

If you skip the service, start the server in a separate terminal and
leave it running.

```bash
drove serve --host 127.0.0.1
```

> **The API has no authentication.** Without a saved setting or `--host`,
> Drove listens on all interfaces (`0.0.0.0`). To keep future runs local,
> run [`drove config listen_host 127.0.0.1`](./docs/operations.md#choose-a-bind-address).

Once the server is running, check its status and open a chat.

```bash
drove server status
drove chat
```

Seeing **Loaded models · 0** is normal. Chat selects your default model or
asks you to pick one. Send a message to load it. Type [`/help`](./docs/commands/chat.md#chat-controls)
for controls or press **Ctrl+Q** to leave chat while the server keeps running.

### Use the API

Set your client's base URL to `http://127.0.0.1:8080/v1`. If it requires an
API key, use any nonempty string, such as `drove`. If you chose another
model, replace `qwen` with its exact name from [`drove models list`](./docs/commands/models.md#drove-models-list).

```bash
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Write a haiku about lazy servers."}]}'
```

Look for the reply in `choices[0].message.content`. See the
[Python SDK example](./docs/getting-started.md#with-the-openai-python-sdk),
[streaming and image examples](./docs/text-and-vision.md) or
[troubleshooting guide](./docs/troubleshooting.md).

## Supported workloads

| Workload | Local backend | API route |
| --- | --- | --- |
| [Text and vision](./docs/text-and-vision.md) | GGUF models with llama.cpp | `/v1/chat/completions` |
| [Text on Apple Silicon](./docs/models.md#download-and-name-a-model) | MLX models with `mlx-lm` | `/v1/chat/completions` |
| [Speech-to-text](./docs/speech-to-text.md) | ONNX models such as Parakeet | `/v1/audio/transcriptions` |
| [Text-to-speech](./docs/text-to-speech.md) | Kokoro, Qwen3-TTS, Chatterbox-Nano, Fish S1-mini or KittenTTS 2 | `/v1/audio/speech` |
| [Clef-2 decisions](./docs/clef.md) | Patched `llama-server` and a classification head | `/v1/systemone` |

## Commands

See the [CLI reference](./docs/cli.md) for all subcommands and options,
or run `drove COMMAND --help`.

### Chat and work on code

Start [`drove chat`](./docs/commands/chat.md) in your project directory with a
model that supports tool calls. In plan mode the model can read and search
files but can't edit them or run shell commands.

```bash
drove chat qwen --plan
```

Ask the model to trace a failing test. When you're ready, type `/plan off`
and ask it to fix the failure. Review [tool approvals](./docs/commands/chat-tools.md#tool-approvals)
and inspect changes with `/diff`. Press **F2** to see context usage and
generation speed.

![Example Drove chat showing a failed upload test, a fix to honor Retry-After and all 18 tests passing. The side pane shows context usage and tool timings.](./assets/chat-tui.png)

Follow the [coding walkthrough](./docs/harness.md) to review and undo edits.
Use `--continue` to reopen the latest chat for this directory and endpoint.
For scripts, [`-p`](./docs/commands/chat.md#headless-chat) prints one reply
and exits. Add `--json` to stream events.

```bash
drove chat --continue
drove chat qwen -p "Summarize README.md in three bullets"
```

### Download and inspect models

Use [`drove models`](./docs/commands/models.md) to add a model from
Hugging Face. Review the download size and type **y** to confirm.
The name you give it works in both chat and API requests.

```bash
drove models download unsloth/Qwen3-0.6B-GGUF:Q4_K_M --name qwen-tiny
drove models list
drove models info qwen-tiny
```

Omit `:Q4_K_M` to compare variants by download size and estimated memory.
Rerun the same command to [resume an interrupted download](./docs/commands/models.md#download-progress-and-recovery).
Use `/model` in chat to switch to the new model.

### Tune and benchmark

Use [`drove tune`](./docs/commands/tune.md) to preview settings for your
hardware. The `coding` profile favors a single long session.

```bash
drove tune qwen --profile coding
```

Add `--apply` to save the settings beside the model's weights. They take
effect the next time it loads. Inspect them with
[`drove models config qwen`](./docs/commands/models.md#drove-models-config).

For GGUF chat models, [benchmark settings](./docs/commands/tune.md#benchmark-a-gguf-model)
on your machine with `drove tune qwen --bench`. Each trial starts its own
`llama-server`, so free up memory first. Review the results, then run
[`drove tune qwen --apply-last`](./docs/commands/tune.md#apply-a-saved-result)
to apply the last verified settings without repeating the benchmark.

### Watch the server and inspect requests

While [`drove serve`](./docs/commands/server.md) (also `drove server`) is
running, [watch active requests](./docs/commands/server.md#drove-server-status),
idle timers, memory and token rates in another terminal. **Ctrl+C** stops
the watcher.

```bash
drove server status -V --watch
```

Request logging is off by default. **Logs can contain prompts and replies.**
Run `drove config observe true` and wait for the server to reload its config
before sending a test request. Browse the result with
[`drove observe`](./docs/commands/observe.md) or
[`drove observe web`](./docs/commands/observe.md#drove-observe-web).

To stop recording, run `drove config observe false`. The server checks its
config file every five seconds. Before sending sensitive requests, look for
`observe: True → False` in the [server logs](./docs/operations.md#install-a-background-user-service).
[Existing logs](./docs/configuration.md#request-log-retention) remain on disk.

<details>
<summary>Preview server status and the request browser with sample data</summary>

The [standard report](./assets/cli-status.svg) shows which models are busy
and when idle models will unload. Add `-V` to see memory use and token rates.

![Verbose server status showing two active requests on qwen and an idle qwen-tiny model](./assets/cli-status-verbose.svg)

In `drove observe`, select a request on the left to inspect its prompt and
reply on the right.

![Drove's terminal request browser showing a chat request about HTTP 429 and the model's reply](./assets/observe-tui.svg)

</details>

### More commands

| Task | Command guides |
| --- | --- |
| Create a config, change defaults or check hardware | [`init`](./docs/commands/init.md) · [`config`](./docs/commands/config.md) · [`doctor`](./docs/commands/doctor.md) |
| Install, verify or roll back private llama.cpp builds | [`runtime`](./docs/commands/runtime.md) |
| Register models in pi, opencode or Kilo Code, or connect Drove to bb | [`integrate`](./docs/commands/integrate.md) |
| Run the coding agent over the Agent Client Protocol | [`acp`](./docs/commands/acp.md) |
| Export a saved chat to Markdown or HTML | [`sessions export`](./docs/commands/sessions.md) |
| Set up shell completions or change the startup banner | [`completions`](./docs/commands/completions.md) · [`logo`](./docs/commands/logo.md) |
| Preview or install a Drove update | [`upgrade`](./docs/commands/upgrade.md) |

## Installation

Both the wizard and `make install` set up uv and Python 3.14 as needed.
Drove checks for [prebuilt chat and proxy binaries](./docs/go-migration.md#prebuilt-binaries-and-go-requirement)
before building locally. Setup offers to install **Go 1.25+** if the chat
client needs a local build.

To install Drove and the starter GGUF model manually, run the following
on Linux or macOS. If you have a checkout, start at `make install`.
The `--yes` flag confirms the roughly 5 GB download.

```bash
git clone https://github.com/cleanunicorn/drove.git
cd drove
make install
export PATH="$HOME/.local/bin:$PATH"
make install-llama
drove init --auto-tune
drove models download unsloth/Qwen3-8B-GGUF:Q4_K_M --name qwen --yes
drove config default_model qwen
drove serve --host 127.0.0.1
```

Open another terminal and run `drove chat`. If the command is missing,
repeat the `export PATH` line in that terminal. See
[Getting started](./docs/getting-started.md) for verification steps.

<details>
<summary>Install options and existing models</summary>

- Run `./install.sh --no-wizard` for a noninteractive install or
  `./install.sh --wizard-only` to repeat setup without reinstalling Drove.
- Use `make install DROVE_EXTRAS=` to omit the speech recognition and
  Apple Silicon MLX dependencies.
- After initialization, point Drove at existing weights with
  `drove config models_dir /path/to/models`. Run `drove models list` to
  find the names to use in chat and API calls.

</details>

Drove uses [Blood for GGUF metadata](./docs/configuration.md#blood-gguf-reader)
by default. The installer looks for a matching binary and can build it locally.
Python handles these checks if the reader is unavailable.

### Install llama-server

GGUF text and vision models need `llama-server`. MLX and audio models
can run without it. To install it separately, run these commands from
the Drove checkout (`~/.local/share/drove/repo` by default for the quickstart).

```bash
make install-llama
llama-server --version
drove doctor
```

The installer uses Homebrew when available on macOS. On Linux it detects
the backend and falls back to CPU if no matching GPU archive is available.
To require a specific backend, run `make install-llama LLAMA_BACKEND=cuda`
or substitute `rocm`, `vulkan` or `cpu` for `cuda`. Add `LLAMA_FORCE=1` to
replace a working binary. For private builds and rollback, see
[managed runtimes](./docs/runtimes.md).

For archive installs, Drove looks for a matching binary on the
[latest stable llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/latest).
If the release lacks a match but provides `nightly-tag.txt`, Drove verifies
that file and checks only the build it names, even if GitHub labels it a
prerelease. Automatic selection checks both sources for the detected GPU
before falling back to CPU. The file must contain `b` followed by digits
and an optional newline, within 64 bytes.

Drove checks the pointer and all selected archives, including the CUDA
runtime, against GitHub's SHA-256 digests. A missing, malformed or mismatched
digest stops the install before Drove extracts anything, replaces an existing
install or runs the new binary. These checks rely on GitHub and the upstream
release account for integrity. They provide no independent signature verification.

`make install-llama` tries Drove's Python first, then `python3` on your
`PATH`, then `uv` if neither interpreter is available. Extracting a release
archive requires Python's `tarfile.data_filter`, included in Python 3.12
and later. If your `python3` lacks it, run `make install` first to use
Drove's Python 3.14.

<details>
<summary>Troubleshoot a missing binary or Linux runtime library</summary>

If your shell can't find `llama-server`, try `export PATH="$HOME/.local/bin:$PATH"`.
For a custom location, set `drove config llama_server_bin /path/to/llama-server`.

On Ubuntu or Debian, including WSL2, a missing `libgomp.so.1` means you need
the OpenMP runtime. Install it and check the binary the installer extracted.

```bash
sudo apt-get update && sudo apt-get install -y libgomp1
"$HOME/.local/bin/llama-server" --version
"$HOME/.local/bin/llama-server" --list-devices
```

</details>

## Documentation

[All guides](./docs/README.md) · [Managing models](./docs/models.md) · [Running Drove](./docs/operations.md) · [Configuration](./docs/configuration.md) · [HTTP API](./docs/api.md) · [Troubleshooting](./docs/troubleshooting.md)

## Development

From a checkout with uv and Go 1.25+ installed, run the project checks.
The tests use fake backends, so you can run them without downloading models.

```bash
make lint
make typecheck
make test
make build-go-chat
```

[Contributing](./docs/contributing.md) · [Architecture](./docs/architecture.md) · [Release process](./docs/deploy.md) · [Changelog](./CHANGELOG.md) · [Report a bug](./.github/ISSUE_TEMPLATE/bug_report.md) · [Request a feature](./.github/ISSUE_TEMPLATE/feature_request.md)
