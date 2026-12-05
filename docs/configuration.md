# Configuration

[Docs](./README.md) / Configuration

Global settings control the proxy and resource limits. Model parameters control
individual backends; see [Per-model config](#per-model-config).

[Sources](#sources-and-precedence) · [Defaults](#global-settings) ·
[Reload](#reload-behavior) · [Timeouts](#speech-request-timeout) ·
[Eviction](#model-eviction) · [Prompt cache](#prompt-cache) · [Model keys](#per-model-config)

## Sources and precedence

The config path is selected by `--config PATH`, then `DROVE_CONFIG`, then
`~/.config/drove/config.toml`. Root options come before the subcommand:

```bash
drove --config /path/to/config.toml config
```

Within that file, `DROVE_*` environment variables override TOML values, which
override built-in defaults. For example, `DROVE_LISTEN_PORT=9000` overrides
`listen_port`. Nested fields accept a double underscore, such as
`DROVE_LLAMA_SERVER__N_GPU_LAYERS=0`.

```bash
drove config                              # show effective values and the selected path
drove config listen_port                  # get one value
drove config idle_timeout_seconds 3600    # save a value to the selected file
```

Saving a value writes only that key into the file; every other key keeps its
file value, and `DROVE_*` overrides and defaults are never written. A key set
in the file while a `DROVE_*` variable overrides it takes effect once the
variable is unset. `drove init` writes every setting at its built-in default,
ignoring the environment; `drove init --force` resets an existing file.

An invalid value (in the file or a `DROVE_*` variable) stops commands with a
message naming the file or variable and the key. `drove config <key> <value>`
still works on a file with a bad value, so it can fix it; a file that is not
valid TOML must be fixed by hand or reset with `drove init --force`.
`/permissions` in chat provides a readable, conversation-only editor and an explicit
Allow all switch. It can override these saved defaults for the current conversation;
`/new`, `/clear`, model switching and session loading restore the defaults. Editor
shell/write rules and Allow all are never written here. Remote reads still ask unless
Allow all is on. See [Chat controls](cli.md#chat-controls) for scopes and Apply/Cancel.

`allowed_tools` is a list, so set it in the file (or with "allow always" in
`drove chat`), not with `drove config`.

## Global settings

Paths below are relative to your home directory. These are built-in defaults,
not the example budget in the next section.

| Key | Default | Purpose |
| --- | --- | --- |
| `default_model` | unset | Preferred model for requests and chat without an explicit model; see [Default model](#default-model) |
| `models_dir` | `~/.local/share/drove/models` | Downloaded model storage |
| `sessions_dir` | `~/.local/share/drove/sessions` | Saved chat sessions |
| `listen_host` | `0.0.0.0` | Proxy bind address (all interfaces) |
| `listen_port` | `8080` | Proxy port |
| `llama_server_bin` | `llama-server` | Binary name or path |
| `llama_server_host` | `127.0.0.1` | Backend bind address |
| `startup_timeout_seconds` | `300` | Wait for backend health |
| `speech_timeout_seconds` | `600` | Read timeout for speech synthesis |
| `idle_timeout_seconds` | `1800` | Idle duration before backend shutdown (`0` = keep models loaded) |
| `max_loaded_models` | `1` | Concurrent model count (`0` = unlimited) |
| `max_memory` | `"0"` | Estimated combined model memory budget (`"0"` = unlimited) |
| `observe` | `false` | Save request/response logs |
| `observe_dir` | `~/.local/share/drove/observe` | Request log storage |
| `observe_max_age_days` | `30` | Delete observe records older than this many days (`0` = keep forever) |
| `prompt_cache` | `true` | Persist llama-server KV caches across shutdowns |
| `prompt_cache_dir` | `~/.local/share/drove/prompt-cache` | KV cache storage |
| `prompt_cache_ttl_seconds` | `3600` | Cache expiry (`0` = never) |
| `prompt_cache_timeout_seconds` | `60` | Timeout per cache save/restore |
| `allowed_tools` | `[]` | Chat tool grants saved by "Allow Always" (one directory, fetch origin, or exact shell command and working directory each; bare tool names are ignored) — see [Chat controls](cli.md#chat-controls) |
| `tui_theme` | `textual-dark` | TUI theme |
| `tui_completed_hints` | `[]` | Learned/dismissed chat tips; `/tips` resets them |
| `llama_server.n_gpu_layers` | `-1` | Default GPU layer offload |
| `llama_server.threads` | unset | Default backend thread count |

### Saved shell command grants

Choosing **a** in the chat approval dialog saves a versioned command grant in
`allowed_tools`, for example:

```toml
allowed_tools = ['{"command":"git status","dir":"/home/user/project","tool":"shell_execute","v":1}']
```

The command matches exactly after removing surrounding spaces, tabs and newlines
(the same normalization is used to execute it). The resolved chat working directory
must match exactly, with no subdirectory inheritance. Background calls use the same
grant. Bare `"shell_execute"`, missing directories, malformed tokens and empty commands
are ignored. Grants apply with local or remote model endpoints; the command's output
can be sent to that endpoint. Use the dialog to inspect and save the scope.


## Reload behavior

The proxy watches the selected TOML file and reloads supported settings when it
changes. `listen_host` and `listen_port` require a proxy restart; the logs flag
those deferred changes. Updated model arguments apply when a backend next
starts, so restart the proxy if they must apply immediately. Environment
variables belong to the running process; restart it to change its environment.

## Example config

This example sets a 24 GB model budget; the built-in budget is unlimited.

```toml
models_dir = "~/.local/share/drove/models"
listen_host = "0.0.0.0"
listen_port = 8080
llama_server_bin = "llama-server"
speech_timeout_seconds = 600
idle_timeout_seconds = 1800
max_loaded_models = 1
max_memory = "24GB"
prompt_cache = true
prompt_cache_ttl_seconds = 3600

[llama_server]
n_gpu_layers = -1
```

## Default model

Set `default_model` to a model ID shown by `drove models list`:

```toml
default_model = "org/model:Q4_K_M"
```

Or use `drove config default_model "org/model:Q4_K_M"` after `drove init`.
`DROVE_DEFAULT_MODEL` overrides the file value. The default is unset; remove
its TOML key or run `drove config default_model ""` to clear it. A blank
environment value also means unset.

An explicit API `model` or chat model argument always wins. When an API
request omits `model`, drove lazily starts the configured default, even if
another model is already loaded. If that default is missing, the request
returns an actionable 404; it does not silently select another model. With
no default, the server keeps its existing loaded-model fallback (or returns
400 when none is loaded). For defaulted JSON speech requests, drove adds the
selected `model` to the forwarded body because the speech worker requires it.
Other request bodies, including explicit model choices, stay unchanged. This
setting applies across proxy endpoints, so speech requests should explicitly
name a suitable speech model when the default is a chat model.

`drove chat` without a model argument uses the configured default before
opening the picker. This also applies to `--endpoint`: the identifier is sent
to that endpoint without requiring a local model file. Pass an explicit model
to override it. Resuming a session uses the selected model.

Changes and removal take effect for subsequent server requests after config
reload, without restarting. Models are validated when used, allowing you to
configure a default before downloading it; startup does not preload it.

## Speech request timeout

`speech_timeout_seconds` controls how long the proxy waits for a response from
`/v1/audio/speech` (default `600`, a positive number of seconds). Speech workers
buffer the complete audio before responding, so long inputs on CPU can take
more than five minutes. Increase the read timeout for longer jobs:

```bash
drove config speech_timeout_seconds 3600
```

The setting also accepts `DROVE_SPEECH_TIMEOUT_SECONDS` and applies to new
requests after config reload. Clients need their own timeout long enough to
wait for synthesis. `startup_timeout_seconds` separately controls waiting for
the worker to become healthy. Other endpoints retain their 300-second read
timeout; connection, write, and pool timeouts also remain 300 seconds.

## Model eviction

Two independent limits control when loaded models are stopped to make room
for a newly requested one (in both cases the least-recently-used idle model
is evicted first; models with in-flight requests are drained before being
stopped):

- `max_loaded_models` — how many models may be loaded at once (`0` = unlimited, default `1`).
- `max_memory` — combined memory budget for all loaded models (`"0"` = unlimited, the default).
  Accepts decimal (`"24GB"`, `"512MB"`) and binary (`"16GiB"`) units, or a plain
  number of bytes.

The memory used by a model is estimated from its on-disk file size (all shards
for sharded GGUF models, all `.onnx` files for speech-to-text models).
Text-to-speech models reserve a fixed per-engine estimate instead — 3 GiB for
Kokoro, 4 GiB for Qwen3-TTS and Chatterbox, 8 GiB for Fish, 6 GiB for KittenTTS 2 — which the
`tts_memory_mb` model key overrides. Context
(KV cache) and runtime overhead are not counted, so leave some headroom below
your real RAM/VRAM limit. A model whose estimate alone exceeds `max_memory` is
still started (after evicting everything else) rather than refused.

## Request log retention

With `observe = true`, every proxied request is saved as one JSON file under
`observe_dir`. drove deletes record files older than `observe_max_age_days`
(default `30`) once at startup and then hourly while serving, reading the
current config each time, so a reload takes effect on the next pass. Age is
the file's modification time: copying or touching a record restarts its
clock. Deletion is permanent and also removes records written by older drove
versions; set `observe_max_age_days = 0` to keep records forever (negative
values are rejected). Nothing is pruned while `observe` is `false`.

Every record is bounded and private, whatever the traffic:

- `Authorization`, `Proxy-Authorization`, `Cookie`, `Set-Cookie` and
  `X-Api-Key` header values (any case, request and response) are stored as
  `[REDACTED]`. This is not configurable; the forwarded request is unchanged.
  Credentials inside request bodies are not redacted.
- Each text body keeps at most 256 KiB, followed by
  `[TRUNCATED; original_bytes=N]`. Binary bodies — multipart uploads, audio,
  images, anything not declared as text or not valid UTF-8 — are stored as
  `[binary body omitted: N bytes, content-type: …]`, never as hex.
- A whole record is at most 1 MiB of JSON; header values are cut at 1 KiB.
- Files are created with mode `0600`.

Records are built and written in worker threads. If more than 64 are waiting
on a slow disk, new ones are dropped with a warning instead of queueing in
memory; pending writes finish before shutdown. Token usage is read from the
last 1 MiB of each response, where streaming and non-streaming backends put
their `usage` and `timings` objects. Retention bounds the age of records, not
the total disk use: a busy server keeps 30 days of traffic.

Records written before this change keep whatever credentials, sizes and file
modes they were written with until retention deletes them.

## Prompt cache

llama-server keeps a prompt (KV) cache in RAM so a follow-up request only
processes the tokens that changed. That cache dies with the process — and drove
stops the process on every idle timeout, so the first request after a model
wakes up re-processes the whole prompt.

drove carries it across sleep/wake: each slot's KV cache is written to disk
before a model is stopped and restored as soon as the model is healthy again.
This is on by default — set `prompt_cache = false` to turn it off.

```toml
prompt_cache = true                  # default: true
prompt_cache_dir = "~/.local/share/drove/prompt-cache"
prompt_cache_ttl_seconds = 3600      # discard cache files older than this; 0 = never expire
prompt_cache_timeout_seconds = 60    # max wait for a single save or restore
```

Sliding-window models (Gemma and friends) only keep the attention window, so
their saved cache is unusable unless the full SWA cache is kept. drove reads the
GGUF header at startup and passes `--swa-full` only for models that actually
declare a sliding window; everything else is started unchanged. Setting
`swa_full` in a model's config overrides the decision either way.

For those models the flag is the one real cost of the prompt cache: a full-size
SWA cache needs more memory than a windowed one (measured on `gemma-4-E4B` at
32k context: 5.8 GB → 7.0 GB resident). Set `swa_full = false` on a model to
keep the smaller cache and give up the reuse. What it buys, measured on the same
model at 2048 context with a 20-token prompt:

| | first request | after idle shutdown + wake |
|---|---|---|
| prompt cache off | 20 tokens processed | 20 tokens processed |
| prompt cache on | 20 tokens processed | 1 processed, 19 from cache |

Notes:

- Cache files are large — roughly the KV size of the cached prompt (tens of MB
  for a short conversation, hundreds for a long one), one file per busy slot per
  model. The TTL is what keeps the directory bounded; expired files are deleted
  when drove starts and before each model start.
- Restoring only helps when the next prompt shares a prefix with the cached one.
- A cache file the server refuses — because `ctx_size`, `cache_type_k/v` or the
  slot count changed since it was written — is deleted rather than retried.
- The cache is an optimization: every failure to save or restore is logged and
  otherwise ignored, and speech-to-text and text-to-speech models skip it entirely.

## Per-model config

Use `drove models config <name>` to inspect effective values and their sources.
Per-model sidecars override `_global.toml` in the models directory, which
overrides `[llama_server]` defaults (`n_gpu_layers` and `threads`) from the
global config. Unset values fall back to backend defaults.

```bash
drove models config qwen ctx_size 8192
drove models config --global ctx_size 16384
drove models config qwen --unset ctx_size
```

A sidecar is the primary model file with its extension replaced by `.toml`.
For a legacy flat file:

- model file: `~/.local/share/drove/models/<name>.gguf`
- config file: `~/.local/share/drove/models/<name>.toml`

For directory-based downloads, both files live inside the model directory.
See [Managing models](./models.md#set-runtime-parameters) for the workflow.

Example:

```toml
ctx_size = 4096
n_gpu_layers = -1
```

Only keys declared in `ModelConfig` are accepted; unknown keys are silently ignored.

Supported keys:

- Context and memory: `ctx_size`, `n_gpu_layers`, `main_gpu`, `tensor_split`, `load_mode`
- Batching: `batch_size`, `ubatch_size`, `n_parallel` (→ `--parallel`)
- Sampling defaults: `temp`, `top_p`, `top_k`
- Performance: `threads`, `threads_batch`, `flash_attn`
- Prompt cache: `cache_prompt`, `cache_reuse`, `cache_ram`, `ctx_checkpoints`,
  `context_shift`, `swa_full`
- KV quantization: `cache_type_k`, `cache_type_v`
- Rope scaling: `rope_freq_base`, `rope_freq_scale`
- Multimodal: `mmproj`
- Escape hatch: `extra_args`

### Speeding up prompt processing

llama-server caches prompts by default (`cache_prompt`) and keeps up to
`cache_ram` MiB of them in memory. The flag worth adding by hand is
`cache_reuse`: it lets the server reuse cached blocks even when the prompt
changed in the middle, which is the common case for agents and chat clients that
rewrite earlier turns.

```toml
cache_reuse = 256    # min chunk size to reuse via KV shifting; 0 (default) = off
cache_ram = 16384    # MiB of prompt cache to keep in RAM (-1 = no limit, 0 = off)
```

### Large contexts

At a large context the prompt, not the reply, is what takes time. Measured with
a 27B model on one GPU, a 28,000-token prompt took 48 seconds to evaluate and
3.7 seconds to resume from its cached state; evaluation grows with the prompt,
so the gap widens toward 256k tokens. Two things undo that reuse, and
`drove models tune` plans around both:

```bash
drove models tune qwen --ctx 256k                  # plan for this machine
drove models tune qwen --ctx 256k --memory 128GiB  # plan for a machine you do not have yet
drove models tune qwen --ctx 256k --apply          # save the settings to the model
```

- **Memory.** The weights and the KV cache must fit in the memory the GPU may
  use. The KV cache grows with the context and is sized from the model file:
  attention layers × KV heads × (key + value length) × context, at 2 bytes per
  element for `f16`. Sliding-window models are sized as drove starts them, with
  the full cache their [prompt cache](#prompt-cache) needs; with `prompt_cache`
  off they use less. The plan keeps `f16` when it fits and uses `q8_0` — about
  half the size, at some cost in speed and fidelity — only when it does not. It
  never suggests smaller weights; when nothing fits it names the largest
  context that would and saves nothing.
- **The RAM prompt cache.** When a second conversation needs the model,
  llama-server parks the first one's prompt state in RAM — but only up to
  `cache_ram` MiB, 8192 by default. A state larger than the limit is dropped,
  and the first conversation is evaluated from the start when it resumes. A
  full 256k-token state is commonly 16 GiB or more, so the plan raises
  `cache_ram` to hold two full-context conversations when memory allows, with
  half as much again for the context checkpoints stored beside each one.

Neither helps one uninterrupted conversation, which llama-server already keeps
in its slot, and neither changes tokens per second. `cache_reuse` (above) is
left to you: llama-server turns it off for architectures that cannot shift
their cache, and says so in its log. `--usable` is the share of memory the
GPU may use: `0.75`, the default, is what macOS allows on Apple Silicon unless
`iogpu.wired_limit_mb` is raised. On a machine with a separate graphics card,
pass the card's memory as `--memory` and `--usable 1`. All sizes are estimates;
llama-server logs the real ones at startup.

Then keep the model loaded, so its cache is never written out and read back:

```bash
drove config idle_timeout_seconds 0
```

The model still gives way to another one under the
[eviction limits](#model-eviction); raise `max_loaded_models` if you use more
than one. A stopped model's cache goes through the [disk prompt cache](#prompt-cache),
whose `prompt_cache_ttl_seconds` (one hour) and `prompt_cache_timeout_seconds`
(60 seconds per save or restore) were chosen for smaller caches — raise both
if a 256k cache has to survive a stop. Avoid `n_parallel` above 1 at a large
context: it divides the context between slots.

### Raw llama-server arguments

`extra_args` is passed through verbatim, after every argument drove generated —
llama-server takes the last occurrence of a flag, so these win:

```toml
extra_args = ["--no-webui", "--lora", "/models/adapter.gguf"]
```

From the CLI the value is split shell-style:

```bash
drove models config mymodel extra_args "--lora /models/adapter.gguf"
```

Drove-specific keys (never passed to llama-server): `backend` (`llama`, `asr`, or
`tts`), `asr_model`, `asr_quantization` — see [Speech-to-text](./speech-to-text.md) —
and the text-to-speech keys below.

### Text-to-speech keys

`drove models download` and `drove models add-tts` write these for you; set them
by hand or with `drove models config <name> <key> <value>` to change them.

| Key | Meaning |
|--|--|
| `tts_engine` | `kokoro`, `qwen`, `chatterbox`, `fish`, or `kitten`. |
| `tts_voice` | Default voice: a preset (`af_heart`, `Ryan`, …), an alias (`male`, `female`, `british-male`, `british-female`), a Kokoro blend (`af_heart:2,af_bella:1`), or an absolute reference WAV path. Defaults to `female`. |
| `tts_device` | `auto` (CUDA if available, else CPU), `cpu`, `cuda`, or `mps`. Defaults to `auto`. |
| `tts_model_dir` | Directory with downloaded weights, relative to the sidecar or absolute. Unset means the Hugging Face cache. |
| `tts_language` | Qwen3-TTS language, e.g. `English`. |
| `tts_max_chunk_chars` | Maximum characters synthesized per chunk (at least 150). |
| `tts_normalize` | KittenTTS 2 English text normalization. Defaults to false for multilingual text. |
| `tts_preset` | KittenTTS 2 decoding: `stable` (default) or `expressive`. |
| `tts_memory_mb` | Memory reserved against `max_memory` while the model is loaded. |

```toml
# ~/.local/share/drove/models/qwen-tts.toml
backend = "tts"
tts_engine = "qwen"
tts_model_dir = "."
tts_voice = "Ryan"
tts_language = "English"
tts_device = "cuda"
tts_memory_mb = 6144
```

These keys also work as global model defaults (`drove models config tts_device cpu`),
and per-model sidecars take precedence.

The first start of each engine installs its Python environment and may download
weights, which can take longer than the default `startup_timeout_seconds` (300).
Raise it before first use:

```bash
drove config startup_timeout_seconds 1800
```

[Docs](./README.md) · [CLI](./cli.md) · [Configuration](./configuration.md) · [Troubleshooting](./troubleshooting.md)
