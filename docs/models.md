# Managing models

[Docs](./README.md) / Managing models

Download a model, find the name clients should use, and tune its runtime
settings. Run [Getting started](./getting-started.md) first if drove is not
installed. See the [`drove models` reference](./commands/models.md) for all
subcommands, options and recovery steps.

## Download and name a model

```bash
drove models download unsloth/Qwen3-8B-GGUF:Q4_K_M --name qwen
```

A download reference is `org/repo` or `org/repo:QUANT`. Without a quantization
tag, repositories with several variants show a picker. Partial downloads
resume; rerun the same command after an interrupted transfer. Sharded weights
are kept together, and multimodal projectors are detected automatically.

For [Clef-2 decisions](./clef.md), Drove downloads the GGUF and classification
files together. Install the separate runtime before serving the model.

Drove downloads GGUF weights for `llama-server` (text and vision), native MLX
safetensors for Apple Silicon and ONNX weights for speech recognition.
Speech synthesis repositories keep their engine's own files. For text models,
choose a GGUF or MLX build. Drove cannot convert raw PyTorch checkpoints.

The MLX worker serves text only. It can handle reasoning and tool calls
when the chat template supports them. It rejects image and audio input.
Drove recognizes `mlx-community/*` and repository names with a standalone
`mlx` token. If it finds no GGUF or ONNX files, it also checks the Hugging
Face tags and library name for `mlx`. Automatic detection rejects MLX
repositories tagged for non-text tasks such as speech or vision. If the
tag is wrong, use `--backend mlx` to download a compatible text model.
The repository still needs `config.json` and a tokenizer.

```bash
# Native Apple Silicon MLX model
drove models download mlx-community/Qwen3-32B-4bit --name qwen-mlx
```

An interrupted download is not listed, offered to agents or served until it
finishes. Each download records its expected files in a hidden
`.drove-download.json` and is marked complete only after the last file lands;
a later missing or truncated file, or a split GGUF without all its shards,
hides the model again. `drove models info <name>` can explain what's missing
once the primary file exists. Before then it may report an unknown model.
Rerun the download to finish it, or delete it. Models downloaded before this
record existed are trusted as they are, except that split GGUFs still need
every shard.

`--name qwen` gives the download a stable local name. Without `--name`, the name
is derived from the repository and selected quantization, such as
`unsloth/Qwen3-8B-GGUF:Q4_K_M`. Always check the result:

```bash
drove models list
drove models info qwen
```

A local name is `name` or `org/name`. Each part starts with a letter or digit
and may contain letters, digits, `.`, `_`, `:` and `-`, so
`unsloth/Qwen3-8B-GGUF:Q4_K_M` is valid. Names with spaces, `.` or `..`
parts, backslashes, a leading `/`, or more than one `/` are rejected by every
command and by the API. Existing models whose file or directory name breaks this
rule are hidden from `drove models list`, completion and `GET /v1/models` until
you rename them on disk. Model files must also stay inside `models_dir`: a model
directory or file that is a symlink to somewhere outside it is not listed or
served. To keep models on another disk, point `models_dir` at that disk (a
symlinked `models_dir` itself is fine) rather than linking single models in.

Use the exact `NAME` from the list as the API `model` value or chat argument.
The server's `GET /v1/models` returns the same local names as `id` values.
Repository aliases can resolve to downloaded variants, but explicit local names
avoid ambiguity when you keep more than one quantization.

Downloads live under `~/.local/share/drove/models/` by default. Set `models_dir`
in the [global configuration](./configuration.md) to use another disk.

## Choosing a download variant

When a GGUF or ONNX repository has several variants, use ↑/↓ and Enter in
the Go picker or [choose by number](./commands/models.md#choosing-files) at
the plain prompt. Both show each variant's full download
size (weights plus companion files), whether it is fully or partly downloaded,
and an advisory memory estimate. Unknown metadata is shown explicitly.

The picker reserves 20% of available host RAM when estimating whether the
weights and projector fit. On Apple Silicon it first caps available RAM at the
Metal memory budget. Context size, KV cache, runtime overhead and GPU placement
affect actual requirements. The picker prefers a fitting `Q4_K_M` (or
`UD-Q4_K_M`) for GGUF or `int8` for ONNX, then the smallest known fitting
variant.
Oversized variants remain selectable. With no memory information, the picker
shows that limitation instead of claiming a fit.

**Download every variant** is separated below the individual variants and
shows the total with shared files counted once. Files found in a different
all-variants directory are labeled with that location; they are not silently
moved or reused in a new quantization directory. Press Esc in the Go picker or
type `q` at the plain prompt to cancel. The usual download/resume confirmation
follows selection.

For scripts or redirected output, pass `org/repo:QUANT` to bypass the picker.
With `--yes`, a multi-variant GGUF repository requires a tag. For ONNX,
omitting the tag requires untagged weights. If all weights have tags,
specify one such as `:int8` even for interactive use. Otherwise Drove stops
before the picker opens. TTS and single-variant repositories skip the picker.

## Inspect what is installed

| Command | Use it to… |
| --- | --- |
| `drove models list` | See names, capabilities, size, and total disk use |
| `drove models list -V` | Include storage paths and download origins |
| `drove models info qwen` | Inspect capabilities, quantization, and explicit overrides |
| `drove models info qwen -V` | Include local files and paths |
| `drove models config qwen` | See effective settings and the source of each value (`auto_tune`, `config.toml`, `_global.toml`, sidecar) |
| `drove models config qwen --all` | Include unset model parameters |
| [`drove tune qwen`](./commands/tune.md) | Preview hardware recommendations for one GGUF, Clef or MLX model |
| `drove tune --all` | Preview tuning for every installed GGUF, Clef and MLX model |

Capabilities include `text`, `vision`, `decision` (Clef-2), `stt` (speech-to-text)
and `tts` (text-to-speech). Listing or inspecting a model does not load it into
memory.

## Tune a model automatically

drove can tune models automatically in two ways—dynamically at server startup,
or by writing recommended settings into a model's sidecar TOML:

### 1. Zero-config runtime auto-tuning (`auto_tune = true`)

Enable host and per-model auto-tuning once when initializing or configuring
drove:

```bash
# On a fresh setup
drove init --auto-tune

# Or on an existing config (previews first; --apply writes config.toml)
drove tune
drove tune --apply
```

With `auto_tune = true`, drove detects your host hardware (Apple Silicon Metal
wired-memory ceiling and P-cores, or Linux NVIDIA CUDA / AMD ROCm VRAM and
physical CPU topology) and automatically tunes **every model on startup**
without modifying its sidecar file:

- **Host-wide `llama-server` defaults:** enables Flash Attention (`flash_attn = "on"`),
  KV block shifting (`cache_reuse = 256`), host-RAM prompt caching (`cache_ram`
  scaled to system RAM, and lowered for models that keep many weights there), GPU batch sizes (`batch_size = 2048`, `ubatch_size = 512`),
  `no_warmup = true`, and physical/performance-core `--threads` (with a Linux
  CPU affinity mask when topology is exposed).
- **MoE models exceeding discrete GPU VRAM:** inspects the GGUF tensor table to
  measure exact routed expert weights (`*_exps*`), shared/attention layers, and
  any active vision projector (`mmproj`). When `llama-server` supports
  `--moe-cache-mib`, drove keeps attention and shared layers on the GPU
  (`n_gpu_layers = -1`), offloads routed experts to host RAM (`cpu_moe = true`),
  sizes a shared LRU expert cache (`moe_cache_mib`) using per-device VRAM, and
  splits cache-miss compute on `<=12 GiB` cards (`moe_cache_cpu_share = 0.5`).
  On `llama-server` builds without `--moe-cache-mib`, drove uses `--n-cpu-moe`
  to keep as many MoE layers in VRAM as fit and offload only the overflowing
  layers (falling back to `cpu_moe = true` when no expert layer fits, or
  `fit = "on"` when non-expert layers alone exceed VRAM).
- **Large PLE / Engram lookup tables (e.g. Qwen4):** when `per_layer_token_embd`
  tensors (embedded or via `ple`) total `>=4 GiB` or push total weights past 70%
  of host RAM, drove enables `load_mode = "mmap"` and `lazy_mode = "on"` (when
  supported by `llama-server`) so n-gram rows stream from SSD on demand instead
  of filling RAM, and keeps the lookup table out of scarce discrete GPU VRAM via
  `override_tensor = ["per_layer_token_embd=CPU"]` whenever `--fit` is not active.
- **Oversized models and tight GPU/Metal memory:** when weights exceed discrete
  VRAM or the Apple Silicon Metal wired-memory ceiling, drove enables
  `fit = "on"` (clearing the built-in `n_gpu_layers = -1` default so
  `llama-server` can auto-fit layers and context) and quantizes KV caches to
  `q8_0` (`cache_type_k` and `cache_type_v`) on `<=12 GiB` GPUs or tight Apple
  Silicon memory (`>85%` of the Metal ceiling). If `flash_attn` is explicitly
  `off`, drove leaves `cache_type_v` unquantized so `llama-server` starts cleanly.
- **Embedded Multi-Token Prediction (MTP):** when a GGUF embeds NextN / MTP
  prediction layers (`<arch>.nextn_predict_layers >= 1`, such as Qwen4 or
  Qwen3.8), `llama-server` supports `draft-mtp`, memory leaves comfortable
  headroom (`<=70%` of GPU/Metal memory, or `<=60%` of host RAM on CPU-only
  hosts), and no speculative decoding option is already configured, drove sets
  `spec_type = "draft-mtp"` automatically.
- **Apple Silicon MLX and speech-to-text:** quantizes MLX KV caches to 8-bit
  (`mlx_kv_bits = 8` → `--kv-bits 8`) when `.safetensors` weights exceed 75% of
  the Metal wired budget, and selects `coreml` on Apple Silicon or `cuda` on
  NVIDIA GPUs for speech-to-text when `asr_device` is unset.

Check what drove resolved for any model—including live `auto_tune` values—with:

```bash
drove models config qwen
```

### 2. Preview or persist per-model sidecars (`drove tune`)

Use `drove tune <model>` to inspect the exact per-model tuning plan before
serving, simulate another machine, or persist model-specific settings into the
model's sidecar TOML (useful if you keep `auto_tune = false` or want a saved
starting point to customize):

```bash
# Preview or save sidecar settings for one model
drove tune qwen4
drove tune qwen4 --apply

# Preview or save sidecar settings across every installed GGUF and MLX model
drove tune --all
drove tune --all --apply

# Force 8-bit KV cache quantization (q8_0 on GGUF, 8-bit on MLX)
drove tune qwen4 --kv-quant --apply

# Plan a sidecar for a different target host
drove tune qwen4 --vram 24GiB
drove tune qwen4 --platform macos --memory 128GiB

# Benchmark candidate parameters empirically while keeping ctx_size fixed
drove tune qwen4 --bench --fix ctx_size=65536 --apply

# Apply the last benchmark if you ran it without --apply
drove tune qwen4 --apply-last
```

For GGUF and Apple Silicon MLX models, the plan includes `ctx_size` when the
model declares a training limit and has room for a KV cache. Drove subtracts
resident weights and any GPU expert cache from 90% of VRAM or the Metal wired
limit (80% of RAM on CPU). It estimates the cache cost per token from the
attention dimensions and cache precision. When dimensions are missing, it
assumes 4096 elements per key and value in each layer.

On multi-GPU hosts, Drove matches `--device` names to the selected runtime's
device list. With `--split-mode none` or `row`, it budgets against the main
GPU because that card holds the KV cache. For explicit layer splits, the
first GPU to fill limits the context.

With a separate `model_draft`, Drove budgets for both models' weights and
KV caches. A CPU-only draft on a discrete GPU host uses its own RAM budget.
MLX disables KV quantization during speculative decoding, so both caches
are sized at full precision. If the draft cannot be sized or the device
selection cannot be resolved, Drove skips the fixed context recommendation.

Drove uses the training limit when it fits. Otherwise, it rounds down to a
multiple of 1024 tokens and skips the recommendation if fewer than 1024 fit.
On GGUF this is the total context shared across slots. On MLX it limits each
request.

A manually set `ctx_size` in the sidecar or `_global.toml`, including `0`, takes
precedence. Drove also respects GGUF `-c` and `--ctx-size` in `extra_args`
and leaves context sizing to llama-server with `fit = "on"`. To let the tuner
choose a size again after a manual override, run
`drove models config qwen4 --unset ctx_size` before tuning.

`drove tune <model> --apply` writes **only** model-specific settings into the
sidecar and leaves host defaults like `threads` in `config.toml`. It writes
`cache_ram` only when the model's weights need so much host RAM that the host
default would not fit.
It skips rewriting a sidecar that already matches every recommendation
and preserves unrelated sidecar keys (such as
`mmproj`, sampling, or existing speculative decoding choices), `[download]`
metadata, and host-wide choices in `config.toml [llama_server]`,
`_global.toml`, or `extra_args`. Conflicting stale keys in the sidecar (such as
`n_gpu_layers` or `override_tensor` when `fit = "on"` is applied, or
`n_cpu_moe` / `moe_cache_mib` when MoE placement changes) are cleared
automatically.

### Workload profiles

Use a profile with one model or `--all`. Preview first to see the settings
supported by your runtime and the memory available for each model.

```bash
drove tune qwen4 --profile coding
drove tune qwen4 --profile coding --apply
drove tune --all --profile throughput
drove tune qwen4 --profile auto --apply
```

| Profile | GGUF context and concurrency | Target batch / micro-batch |
| --- | --- | --- |
| `auto` | Use the estimated context. Keep one slot for windows up to 8192 tokens and otherwise leave parallelism to the server. | Host defaults on GPU, up to 1024 / 256 on CPU |
| `coding` | Give one slot the estimated context. Reuse unchanged sections from 128 tokens and keep up to 32 checkpoints. | 2048 / 512 |
| `chat` | Use one slot and cap the estimated context at 16384 tokens. | 512 / 128 |
| `throughput` | Use up to four GPU slots or two CPU slots, allowing 4096 tokens per slot when possible. | 4096 / 1024 |

The batch targets are starting points. Drove limits the micro-batch under
memory pressure and uses physical or performance cores for `threads_batch`.
When llama-server fits layers automatically, Drove can set `fit_target`
to reserve GPU memory and `fit_ctx` to specify a minimum context. The
minimum is bounded by the training limit. Slot counts and checkpoints
also depend on the context available.

For unequal GPUs, Drove uses the selected runtime's device order and total
VRAM to set `tensor_split` when placement is automatic and fitting is off.
For CPU-resident weights, it can use `mlock` or `load_mode = "mmap+mlock"`
if the runtime supports it, the weights fit the OS lock limit and there is
ample free RAM. Simulated hardware skips locking and device splits.

MLX uses the estimated context for `auto` and `coding`, with per-request caps
of 16384 tokens for `chat` and 8192 for `throughput`. GGUF scheduling flags
do not apply to MLX. Clef keeps its full-batch placement plan.

When Drove writes workload settings, the sidecar's `[drove_tune]` section
records the profile and generated values. Later runs reuse that profile
and can refresh those values. To pin one, use
`drove models config qwen4 n_parallel 2` or change the top-level value in
the sidecar. Manual overrides take precedence over the workload profile.
Switching to `--profile auto` removes profile-specific settings that no
longer apply. Profiles leave sampling parameters unchanged.

## Set runtime parameters

Set an override for one model. Use `--` to end option parsing before a
negative number or a raw flag.

```bash
drove models config qwen ctx_size 8192
drove models config qwen n_gpu_layers -- -1
```

Set a default shared by all models, then remove an individual override to
inherit it:

```bash
drove models config --global ctx_size 16384
drove models config qwen --unset ctx_size
drove models config qwen
```

### Speculative decoding

On high-memory machines (such as a 128 GB Mac Studio), pair a large target model
with a small draft model from the same family—or enable model-free n-gram prompt
lookup—to multiply generation throughput:

```bash
# Draft-model speculative decoding (works with both llama-server and MLX)
drove models download unsloth/Qwen3-0.6B-GGUF:Q4_K_M --name qwen-draft
drove models config qwen model_draft qwen-draft
drove models config qwen draft_max 16

# Model-free n-gram lookup (ideal for code edits and agent loops)
drove models config qwen spec_type ngram-simple

# Embedded Multi-Token Prediction (e.g. Qwen4), optionally chained with n-gram
drove models config qwen4 spec_type draft-mtp,ngram-mod
drove models config qwen4 draft_max 2
```

The draft must use the same format as its model: a GGUF draft for a
llama-server model, an MLX draft for an MLX model. A mismatched draft fails the
request before any loaded model is evicted. So does a `spec_type` that drafts
with a separate model (`draft-simple`, `draft-eagle3`, `draft-dflash`,
`draft-dflash2`, `draft-dspark`, `draft-lilicorr`) without a `model_draft`, and
a chain of more than one of `draft-dflash`, `draft-dflash2`, `draft-dspark` and
`draft-lilicorr`. Only `draft-mtp` drafts with layers inside the main model.

Every speculative mode except `draft-simple` (`draft-mtp`, `draft-eagle3`, the
DFlash family, `ngram-*`, chains that include them, `spec_ngram_size_n`,
`spec_ngram_size_m`) is llama-server only: MLX models support only
`draft-simple` with `model_draft`. drove refuses to set those
keys on an MLX model, and an MLX model that inherits them from `_global.toml`
ignores them with a warning in the server log.

Effective values are resolved in this order, highest priority first:

1. Raw passthrough flags in `extra_args` (from the sidecar, else `_global.toml`).
2. The model's sidecar TOML file.
3. `_global.toml` in the models directory.
4. `[llama_server]` defaults in `config.toml`.
5. Runtime `auto_tune` defaults and per-model recommendations (when `auto_tune = true`).
6. The backend's own defaults for unset parameters.

A sidecar sits beside the primary model file with its extension changed to
`.toml`; for example, `model.gguf` uses `model.toml`. Downloaded models live in
directories, while legacy flat `qwen.gguf` files use a sibling `qwen.toml`.
Prefer the CLI so you do not need to locate the primary file yourself. Changes to startup arguments
apply the next time the backend starts; a running process keeps its current
arguments. Stop and restart the proxy to apply them immediately.

Only declared model keys are recognized; unknown TOML keys are ignored.
For a llama-server flag drove does not expose, use `extra_args`:

```bash
drove models config qwen extra_args -- "--no-webui"
```

See [Configuration](./configuration.md#per-model-config) for the supported keys
and [resource limits](./configuration.md#model-eviction) for memory budgeting.

## Speech models

- [Speech-to-text](./speech-to-text.md) uses ONNX exports and the `asr` extra.
- [Text-to-speech](./text-to-speech.md) detects supported engines on download,
  or registers them with `drove models add-tts` for first-use downloads.

They share the proxy's idle timeout and eviction limits with text models.

## Delete a model

```bash
drove models delete qwen
```

The command asks for confirmation before removing local model files and their
configuration. `--yes` skips the prompt. Do not delete a model while it is
serving requests; stop the proxy first. After changing your inventory, rerun
`drove integrate <agent>` if you use a coding agent.

[Docs](./README.md) · [Text and vision](./text-and-vision.md) · [Configuration](./configuration.md)
