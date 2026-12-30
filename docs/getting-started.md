# Getting started

[Docs](./README.md) / Getting started

Install drove, serve one text model, and verify a response. This tutorial uses
a local model named `qwen` and a proxy bound to `127.0.0.1:8080`. Model downloads
and the first load depend on your connection and hardware.

## Prerequisites

- **Linux or macOS.**
- **Git and Make** on your `PATH`, plus **curl** if uv is not already installed.
  `make install` bootstraps [uv](https://docs.astral.sh/uv/) if needed and uses
  it to install Python 3.14 and drove.
- **Go 1.25 or newer** only for building the chat client or Go proxy from
  source. Drove checks for [prebuilt binaries](./go-migration.md#prebuilt-binaries-and-go-requirement)
  first. Headless chat (`drove chat -p`) needs no terminal client.
- **`llama-server`** from [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)
  on your `PATH` for GGUF text and vision models. Run `make install-llama` in step 1.
  It uses Homebrew on macOS when available and otherwise checks the stable
  build's downloads against GitHub's SHA-256 digests. See
  [Install llama-server](../README.md#install-llama-server) for release
  selection, verification and standalone Python requirements.
- Enough disk space and RAM/VRAM for your chosen model. The example downloads an
  8B model at Q4_K_M quantization; choose a smaller model if needed.

Only serving audio? Go directly to [Speech-to-text](./speech-to-text.md) or
[Text-to-speech](./text-to-speech.md) for their dependencies and first request.

## 1. Install

For an interactive guided setup (installs drove, `llama-server`, hardware-tuned
config, `drove doctor`, a starter model, and optional background service):

```bash
curl -LsSf https://raw.githubusercontent.com/cleanunicorn/drove/main/install.sh | bash
```

This installs the [latest release](https://github.com/cleanunicorn/drove/releases/latest),
which includes prebuilt binaries, so you do not need Go. For unreleased changes,
replace `bash` with `bash -s -- --ref main`. You can also pass a tag or commit.
With `--ref`, the installer fetches that revision directly and stops before
installation if it cannot safely check it out.

Running the installer again updates its checkout in `~/.local/share/drove/repo`.
Without `--ref`, if fetching `main` fails or local changes or commits block
the update, the installer warns and installs the existing checkout as it is.
If the GitHub release lookup fails, the installer stops. Retry later or
choose a revision with `--ref`.

Or run `./install.sh` (`make setup`) from a git clone, which installs that clone
as it is. Switch to the desired revision first. The script in a clone rejects
`--ref`. A clone of `main` can be ahead of the latest release and then
[needs Go](./go-migration.md#prebuilt-binaries-and-go-requirement). To run each
step manually instead:

```bash
git clone https://github.com/cleanunicorn/drove.git
cd drove
make install
make install-llama
drove --version
```

`make install` bootstraps uv if needed, installs the CLI as a uv tool, and
downloads or builds the chat client. If the build needs a compiler, setup
offers to install Go. To install or upgrade Go separately, run
[`make install-go`](./go-migration.md#install-go-separately).

`make install` includes speech-to-text dependencies by default. Use
`make install DROVE_EXTRAS=` to omit them. The version command should print
`drove` and a version number. If your shell cannot find `drove`, follow the
installer's instructions to add the tool directory to your `PATH`, then open
a new terminal. You do not need a global
install for [development checks](./contributing.md).

## 2. Initialize local config

```bash
drove init
```

[`drove init`](./commands/init.md) writes `~/.config/drove/config.toml`
and prints a summary. For hardware-tuned defaults on Apple Silicon or Linux,
use `drove init --auto-tune` on the first run. If the file already exists,
inspect it with [`drove config`](./commands/config.md) and preview changes
with [`drove tune`](./commands/tune.md). For a custom path, use
`drove --config /path/to/config.toml init` and pass the same root option to
subsequent commands, or set `DROVE_CONFIG`.

## 3. Download a model

```bash
drove models download unsloth/Qwen3-8B-GGUF:Q4_K_M --name qwen
drove models list
```

The list should contain `qwen`. `--name` sets the local name you will use in
chat and API requests; `:Q4_K_M` selects a quantization without a picker.
Without `:QUANT`, repositories with several variants open an arrow-key picker
with sizes, local download status and advisory RAM estimates. Enter selects;
Esc or Ctrl+C cancels. Use `:QUANT` and `--yes` for unattended downloads.
[`drove models download`](./commands/models.md#drove-models-download) also
supports MLX, ONNX speech and text-to-speech repositories. For other models,
use the exact name printed by `drove models list`. See
[Managing models](./models.md) for naming, downloads and tuning.

## 4. Run the server

In one terminal:

```bash
drove serve --host 127.0.0.1
```

Leave [`drove serve`](./commands/server.md) running. In a second terminal,
check the proxy and model inventory.

```bash
curl --fail http://127.0.0.1:8080/health
curl --fail http://127.0.0.1:8080/v1/models
```

Health should report `"status":"ok"`; the model list should include an object
with `"id":"qwen"`. These checks do not load the model. A server with no loaded
models is ready to accept requests.

The example uses a loopback bind. Without `--host`, drove defaults to
`0.0.0.0`, which is reachable from other machines. See
[Running drove](./operations.md#choose-a-bind-address) before enabling LAN access.

## 5. Send your first request

In the second terminal:

```bash
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Write a haiku about inference latency."}]}'
```

The response contains generated text under `choices[0].message.content`.
The first request waits for the backend to start and load the weights. Later
requests reuse it until it goes idle or is evicted. The default idle timeout is
30 minutes. If the request fails, use [Troubleshooting](./troubleshooting.md).

For terminal chat, run [`drove chat qwen`](./commands/chat.md) and type
`/help` for [chat commands](./commands/chat.md#chat-controls).

### With the OpenAI Python SDK

Install `openai` in your client project's environment. Then run:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="drove")
response = client.chat.completions.create(
    model="qwen",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

The SDK requires a non-empty key. drove does not authenticate it. Set your
client timeout long enough for a cold model load.

## Next steps

Stop the foreground server with Ctrl+C when you are finished.

- [Text and vision](./text-and-vision.md) — streaming, images, sessions, coding agents.
- [Managing models](./models.md) — quantizations, local names, per-model settings.
- [Running drove](./operations.md) — service setup, status, request logs.
- [Configuration](./configuration.md) — timeouts, memory budget, prompt cache.

## Dependency reproducibility

`make install` uses `uv tool install`, which resolves package metadata afresh;
it does not use this checkout's `uv.lock`. Dependency floors permit newer versions.
For an install constrained to the checked-in lock, run from the repository:

```bash
uv export --frozen --no-dev --extra asr --no-emit-project --format requirements.txt --output-file /tmp/drove-constraints.txt
uv tool install --force --reinstall-package drove --python 3.14 --constraint /tmp/drove-constraints.txt '.[asr]'
```

The lock must match the checkout. Development targets use `uv run` and the
project lock. TTS engines have separate environments; see
[text-to-speech](./text-to-speech.md#engine-dependencies).

[Docs](./README.md) · [Next: Managing models →](./models.md)
