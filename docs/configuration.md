# Configuration

[Docs](./README.md) / Configuration

Use [`drove config`](./commands/config.md) for proxy settings and resource
limits. Use [`drove models config`](./commands/models.md#drove-models-config)
for [per-model parameters](#per-model-config) and shared backend defaults.

[Sources](#sources-and-precedence) · [Defaults](#global-settings) ·
[Reload](#reload-behavior) · [Timeouts](#speech-request-timeout) ·
[Eviction](#model-eviction) · [Prompt cache](#prompt-cache) · [Model keys](#per-model-config) ·
[Blood GGUF reader](#blood-gguf-reader)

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
ignoring the environment; `drove init --force` resets an existing file, and
`drove init --auto-tune` writes hardware-tuned values instead.

An invalid value (in the file or a `DROVE_*` variable) stops commands with a
message naming the file or variable and the key. `drove config <key> <value>`
still works on a file with a bad value, so it can fix it; a file that is not
valid TOML must be fixed by hand or reset with `drove init --force`.

In chat, [`/permissions`](commands/chat-tools.md#edit-conversation-rules) sets
approvals for categories, individual tools and specific command or file scopes.
**Ctrl+S** applies the draft to this conversation. **Ctrl+D** also saves
**Allow all** and the category and tool settings for future chats. Rules
edited here stay in the conversation. A `/fork` inherits these choices.
`/new`, `/clear`, model switching and session loading restore the defaults.

`allowed_tools` is a list, so set it in the file (or with "allow always" in
`drove chat`), not with `drove config`.

## Blood GGUF reader

Blood reads GGUF metadata by default. One scan supplies model settings and
the sliding-window flag. Python sizes tensors and combines shards. Each
process keeps up to eight successful scans in memory and checks for changes
to the file and executable before reuse. For models with more than eight
shards, Drove caches only the primary shard's header so the sliding-window
check can reuse it. The reader does not run during token generation.

`make install` prepares the reader, reusing a matching checkout build if
available. After a direct `uv` install or upgrade, the first GGUF inspection
does this on demand. Drove looks for a cached reader in `~/.cache/drove/gguf/`
and then a matching GitHub release for Linux on x86-64 or ARM64.
It checks the source digest and archive SHA-256 before caching the executable.
After a failed lookup, Drove skips the same release check for an hour.
It still checks for a local reader at the next GGUF inspection, even in a
running server.
Releases have no macOS reader. Apple Silicon Macs can build one with `blood`,
and Intel Macs use Python.
Set `DROVE_NO_PREBUILT_BINARIES=1` to skip release downloads for all helpers.

If a matching binary is missing or cannot start, Drove can compile the
bundled source with `blood` on your PATH. It retries the scan once with
a replacement. Each process waits at least a minute between build attempts
for the same reader. An editable checkout uses its own build or the local
cache and skips release downloads. See [building the reader](./contributing.md#gguf-reader).

To confirm which reader ran, replace `qwen` with an installed GGUF model.
Look for `Read GGUF metadata with Blood` in the debug log.

```bash
DROVE_AUTO_TUNE=true DROVE_PROMPT_CACHE=true drove -v models config qwen
```

Python handles unavailable readers and unsupported metadata automatically.
If a scan fails, exceeds five seconds or returns an invalid reply, Drove
warns and retries in Python. To troubleshoot, set `DROVE_GGUF_BLOOD_BIN` to
the absolute path of a trusted reader or set it to an empty string to force
Python. Drove never rebuilds an explicit override. Unset the variable to
restore automatic selection. This is an environment-only
setting. Restart a running server to change its environment.

## Global settings

Paths below are relative to your home directory. These are built-in defaults,
not the example budget in the next section.

| Key | Default | Purpose |
| --- | --- | --- |
| `default_model` | unset | Preferred model for requests and chat without an explicit model; see [Default model](#default-model) |
| `models_dir` | `~/.local/share/drove/models` | Downloaded model storage |
| `sessions_dir` | `~/.local/share/drove/sessions` | Saved chat sessions |
| `chat_history_file` | `~/.local/share/drove/chat-history.json` | Sent chat messages recalled with ↑/↓ and Ctrl+R — see [Chat history](commands/chat-controls.md#messages-and-queues) |
| `listen_host` | `0.0.0.0` | Proxy bind address (all interfaces) |
| `listen_port` | `8080` | Proxy port |
| `runtime` | `auto` | [Runtime selection](./runtimes.md) globally or per model. Set to `auto`, `system`, `managed` or a profile name |
| `runtimes_dir` | `~/.local/share/drove/runtimes` | Private builds and cached sources |
| `llama_server_bin` | `llama-server` | Binary name or path |
| `llama_server_host` | `127.0.0.1` | Backend bind address |
| `startup_timeout_seconds` | `300` | Wait for backend health |
| `speech_timeout_seconds` | `600` | Read timeout for speech synthesis |
| `idle_timeout_seconds` | `1800` | Idle duration before backend shutdown (`0` = never unload on idle) |
| `max_loaded_models` | `1` | Concurrent model count (`0` = unlimited) |
| `max_memory` | `"0"` | Estimated combined model memory budget (`"0"` = unlimited) |
| `auto_tune` | `false` | Opt-in Apple Silicon & Linux host and per-model runtime tuning (MoE cache/offload, lazy PLE/Engram, `--fit`, KV quantization, embedded `draft-mtp`, MLX KV bits, ASR device); set by `drove init --auto-tune` or `drove tune --apply` |
| `observe` | `false` | Save request/response logs |
| `observe_dir` | `~/.local/share/drove/observe` | Request log storage |
| `observe_max_age_days` | `30` | Delete observe records older than this many days (`0` = keep forever) |
| `prompt_cache` | `true` | Persist llama-server and MLX prompt caches across shutdowns |
| `prompt_cache_dir` | `~/.local/share/drove/prompt-cache` | KV cache storage |
| `prompt_cache_ttl_seconds` | `3600` | Cache expiry (`0` = never) |
| `prompt_cache_timeout_seconds` | `60` | Timeout per cache save/restore |
| `benchmarks_dir` | `~/.local/share/drove/benchmarks` | Latest verified [benchmark result](commands/tune.md#apply-a-saved-result) per model |
| `allowed_tools` | `[]` | Chat tool grants saved by "Allow Always" (one directory, fetch origin, or exact shell command and working directory each; bare tool names are ignored) — see [Tool approvals](commands/chat-tools.md#tool-approvals) |
| `tui_theme` | `drove` | Theme for chat, pickers and the observer |
| `snapshots` | `true` | Detect shell edits across chat clients and save a pre-turn snapshot in the TUI for `/undo` and `/diff` — see [Undo file changes](commands/chat-tools.md#undo-file-changes-undo-and-diff) |
| `snapshots_dir` | `~/.local/share/drove/snapshots` | Private snapshot repositories, one per working directory |
| `check_updates` | `true` | Check GitHub for a newer drove release on `drove chat` startup (at most once every 24 hours) and prompt to run `drove upgrade` |
| `update_check_file` | `~/.local/share/drove/update-check.json` | Cached timestamp and latest release metadata for the `drove chat` update check |
| `tui_completed_hints` | `[]` | Legacy chat tips. A full list keeps tips off until `/tips`. Chat now saves usage counts in `config.toml.tips.json` beside the active config. |
| `tui_side_pane` | `false` | Show `drove chat`'s side pane (context gauge, token cost, input/output totals, active plan, tool timings, latest request, workspace) on terminals 120+ columns wide; toggle with **F2** or `/pane on\|off` |
| `tui_auto_compact` | `true` | Enable [automatic compaction and overflow recovery](commands/chat-controls.md#automatic-compaction) in terminal chat, `drove chat -p` and ACP. Set with `/autocompact on\|off`. |
| `tui_auto_compact_threshold` | `0.85` | Fraction of the model's context length (above 0, up to 1) that triggers auto-compaction; set with `/autocompact 0.8` or `/autocompact 80%`, which also turns auto-compaction on |
| `chat_coding_prompt` | `true` | Include coding guidelines in chat and ACP. Override with `--coding-prompt` or `--no-coding-prompt` in interactive or headless chat. |
| `chat_command_groups` | `{}` | Opt into [exact command groups](commands/chat-tools.md#command-groups) for a trusted directory on local endpoints. Available groups are `git`, `ruff` and `pytest`. |
| `chat_ruff_check` | `false` | After Python edits in chat or ACP, run Ruff from PATH with isolated settings. Return diagnostics to the model without applying fixes. |
| `chat_permissions` | `ask` | Start each interactive conversation with standard [tool approvals](commands/chat-tools.md#tool-approvals) or `allow-all` to skip prompts, including access to the [interactive shell](commands/chat-tools.md#interactive-shell). |
| `chat_tool_permissions` | `{}` | [Category and tool overrides](commands/chat-tools.md#edit-conversation-rules) for interactive chat. Values are `allow`, `ask` and, for `terminal` only, `once`. |
| `chat_environment_context` | `true` | Start each `drove chat` conversation with the working directory, git root, OS and date — see [Project context](commands/chat-controls.md#project-context) |
| `chat_project_context` | `{}` | Remembered answers to loading a folder's `AGENTS.md`/`CLAUDE.md` (and its chat commands and skills) in `drove chat`, keyed by git root: `"always"` or `"never"` |
| `chat_notify` | `bell` | How `drove chat` signals a long turn: `bell` (terminal bell), `system` (desktop notification via `notify-send` or `osascript`; bell when unavailable), or `off` — see [Notifications](commands/chat-controls.md#notifications-and-tips) |
| `chat_notify_after_seconds` | `30` | A turn must run at least this long before it notifies (must be > 0) |
| `tui_thinking_display` | `fold` | How chat shows thinking: `show`, `fold` (one line) or `hide`; set with `/thinking show\|fold\|hide` |
| `tui_reasoning` | `{}` | Per-model chat reasoning choices saved by `/effort` and `/thinking`, e.g. `[tui_reasoning."qwen3"]` with `effort = "high"` and `thinking = false` — see [Reasoning controls](commands/chat-controls.md#reasoning-controls) |
| `chat_model_costs` | `{}` | Optional per-model token pricing in USD per 1M tokens for `drove chat`'s token cost display (used when an endpoint does not report `usage.cost`), e.g. `[chat_model_costs."gpt-4o"]` with `input = 2.5` and `output = 10.0` |
| `llama_server.n_gpu_layers` | `-1` | Default GPU layer offload |
| `llama_server.threads` | unset | Default backend thread count |
| `llama_server.flash_attn` | unset | Default Flash Attention mode (`on`, `off`, `auto`) |
| `llama_server.cache_reuse` | unset | Default min chunk size reused via KV shifting |
| `llama_server.cache_ram` | unset | Default RAM prompt cache size in MiB |
| `llama_server.cache_type_k` | unset | Default K-cache quantization (e.g. `q8_0`) |
| `llama_server.cache_type_v` | unset | Default V-cache quantization (e.g. `q8_0`) |
| `llama_server.batch_size` | unset | Default logical prefill batch size |
| `llama_server.ubatch_size` | unset | Default physical micro-batch size |
| `llama_server.no_warmup` | unset | Skip startup warmup pass when `true` |
| `llama_server.mlock` | unset | Lock model weights in RAM when `true` |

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
  With `auto_tune = true` and neither limit set, the cap is lifted to `0` and
  `max_memory` defaults to the detected GPU/RAM weight budget; `drove doctor`
  shows the limits the server actually enforces.
- `max_memory` — combined memory budget for all loaded models (`"0"` = unlimited, the default).
  Accepts decimal (`"24GB"`, `"512MB"`) and binary (`"16GiB"`) units, or a plain
  number of bytes.

The memory used by a model is estimated from its on-disk file size (all shards
plus any active `mmproj` vision projector for GGUF models, all `.safetensors`
files for MLX models, all `.onnx` files for speech-to-text models, plus any
configured `model_draft` weights).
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

A prompt (KV) cache lets a model reuse a shared prompt prefix. By default,
Drove saves each llama-server slot's cache to disk before stopping the model
and restores it once the backend is healthy again. The MLX worker saves its
own cache to `mlx-cache.safetensors` unless the model sets `cache_prompt = false`.
Set `prompt_cache = false` to disable persistence globally.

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

Use `drove models config <name>` to inspect effective values and their sources
(`auto_tune`, `config.toml`, `_global.toml`, and `<name>.toml`).
Per-model sidecars override `_global.toml` in the models directory, which
overrides `[llama_server]` defaults in `config.toml`, which override runtime
`auto_tune` host and per-model defaults when `auto_tune = true`. Unset values
fall back to backend defaults. See
[Tune a model automatically](./models.md#tune-a-model-automatically) for how
`auto_tune` and `drove tune <name>` / `drove tune --all` derive per-model
settings.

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

- Context and memory: `ctx_size`, `n_gpu_layers`, `main_gpu`, `tensor_split`, `load_mode`, `mlock`, `no_warmup`
- Batching: `batch_size`, `ubatch_size`, `n_parallel` (→ `--parallel`)
- Sampling defaults: `temp`, `top_p`, `top_k`
- Performance: `threads`, `threads_batch`, `flash_attn`
- Speculative decoding: `model_draft` (a local drove model name or file inside `models_dir`),
  `n_gpu_layers_draft` (→ `--gpu-layers-draft`, defaults to `n_gpu_layers` when set),
  `draft_max`, `draft_min`, `draft_p_min`, `spec_type` (a single type or
  comma-separated chain of `none`, `draft-simple`, `draft-eagle3`, `draft-mtp`,
  `draft-dflash`, `draft-dspark`, `draft-dflash2`, `draft-lilicorr`,
  `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`,
  such as `draft-mtp,ngram-mod`), `spec_ngram_size_n`, `spec_ngram_size_m`.
  Every `draft-*` type except the embedded `draft-mtp` needs `model_draft`, and
  at most one of `draft-dflash`, `draft-dflash2`, `draft-dspark` and
  `draft-lilicorr` may appear in a chain. Use
  `spec_ngram_size_n` and `spec_ngram_size_m` with `ngram-simple`, `ngram-map-k`,
  or `ngram-map-k4v`. With `ngram-mod` and no draft type or `model_draft`
  (alone, or chained with other n-gram types such as `ngram-cache,ngram-mod`),
  use `spec_ngram_size_n` for lookup length and `draft_min` and `draft_max` for
  the ngram-mod draft length range (`--spec-ngram-mod-n-min`/`-max`); once a
  draft type or `model_draft` is present (e.g. `draft-mtp,ngram-mod`),
  `draft_min` and `draft_max` configure `--spec-draft-n-min` and
  `--spec-draft-n-max`. Current llama-server builds use `ctx_size` for
  speculative decoding. N-gram sizes stay with the `spec_type` they were set
  with: a model sidecar that sets a different `spec_type` than `_global.toml`
  (for example `ngram-cache` or `none` over a global `ngram-mod`) does not
  inherit the global `spec_ngram_size_n`/`spec_ngram_size_m`; set them in the
  sidecar if its type uses them. Sizes in a file that sets no `spec_type` still
  apply to whichever type a higher layer picks.
- Prompt cache: `cache_prompt`, `cache_reuse`, `cache_ram`, `ctx_checkpoints`,
  `context_shift`, `swa_full`
- KV quantization: `cache_type_k`, `cache_type_v`, `mlx_kv_bits` (MLX backend)
- Rope scaling: `rope_freq_base`, `rope_freq_scale`
- Multimodal: `mmproj` (vision projector file inside `models_dir`, relative to
  the model directory or absolute)
- MoE and memory fitting: `cpu_moe`, `n_cpu_moe`, `moe_cache_mib`,
  `moe_cache_cpu_share`, `override_tensor` (list, one `--override-tensor` each;
  `drove models config` takes several comma-separated),
  `lazy_mode` (`auto`/`on`/`off`), `fit` (`on`/`off`), `fit_target`, `fit_ctx`
- Extra GGUF shards: `ple` (list of PLE/Engram files inside `models_dir`,
  resolved like `mmproj`; comma-separated with `drove models config`)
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

### Raw llama-server arguments

`extra_args` is passed through verbatim, after every argument drove generated —
llama-server takes the last occurrence of a flag, so these win:

```toml
extra_args = ["--no-webui", "--lora", "/models/adapter.gguf"]
```

From the CLI the value is split shell-style:

```bash
drove models config mymodel extra_args -- "--lora /models/adapter.gguf"
```

Drove-specific keys (never passed to llama-server): `runtime`, `backend` (`llama`, `mlx`, [`clef`](./clef.md), `asr`, or
`tts`), `mlx_kv_bits`, `asr_model`, `asr_quantization`, `asr_device` (`auto`, `cpu`,
`coreml`, `cuda`) — see [Speech-to-text](./speech-to-text.md) — and the text-to-speech
keys below.

### Text-to-speech keys

`drove models download` and `drove models add-tts` write these for you; set them
by hand or with `drove models config <name> <key> <value>` to change them.

| Key | Meaning |
|--|--|
| `tts_engine` | `kokoro`, `qwen`, `chatterbox`, `fish`, or `kitten`. |
| `tts_voice` | Default voice: a preset (`af_heart`, `Ryan`, …), an alias (`male`, `female`, `british-male`, `british-female`), a Kokoro blend (`af_heart:2,af_bella:1`), or an absolute reference WAV path. Defaults to `female`. |
| `tts_device` | `auto` (`cuda` if available, else `mps` on Apple Silicon, else `cpu`), `cpu`, `cuda`, or `mps`. Defaults to `auto`. |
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
