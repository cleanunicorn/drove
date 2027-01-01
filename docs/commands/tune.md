# `drove tune`

[Docs](../README.md) / [CLI reference](../cli.md) / Tune

Preview settings for the current host or an installed model. The plan shows
the current value, recommendation and reason for each change. **Add
`--apply` to save the plan.** Use [`drove doctor`](./doctor.md) to check
the detected hardware first.

[Host defaults](#host-defaults) · [Model settings](#model-settings) ·
[Hardware overrides](#plan-for-another-machine) · [Benchmarks](#benchmark-a-gguf-model)

```text
drove tune [OPTIONS] [MODEL]
drove tune --all [OPTIONS]
```

| Invocation | What Drove plans | What `--apply` writes |
| --- | --- | --- |
| `drove tune` | Host defaults for Linux or Apple Silicon | The selected `config.toml` |
| `drove tune MODEL` | Settings for one local model | The model's sidecar, a TOML file alongside its weights |
| `drove tune --all` | A separate plan for each GGUF, Clef and MLX model, skipping speech models | Each affected model's sidecar |

The `--profile`, `--fix` and `--bench` options each require a `MODEL` or `--all`.
Replace `qwen` with a name from [`drove models list`](./models.md#drove-models-list).

```bash
drove tune
drove tune --apply
drove tune qwen --profile coding
drove tune qwen --profile coding --apply
drove models config qwen
drove tune --all --profile throughput
```

## Host defaults

With no `MODEL` or `--all`, the plan enables `auto_tune`, sets
`[llama_server]` defaults such as threads and batch sizes, and recommends
how many models to keep loaded. If several models can share a weight
budget, Drove sets `max_loaded_models = 0` and uses `max_memory` to limit
residency. Otherwise it restores the single-model defaults
(`max_loaded_models = 1`, `max_memory = "0"`), replacing any earlier budget.
See [resource limits](../operations.md#set-a-resource-budget).

- `--keep-loaded` adds `idle_timeout_seconds = 0` to the host plan. Models
  can still be evicted to meet resource limits. This option requires host
  mode. Omitting it leaves the timeout unchanged.
- `--kv-quant` requests 8-bit key and value caches. In host mode it sets
  `llama_server.cache_type_k` and `llama_server.cache_type_v` to `q8_0`.
  You can also use it with a model or `--all`.

The host command writes settings one key at a time. Use the root
[`--config PATH`](./config.md) option before `tune` to select a different
file. If a write fails, check the list of keys already applied, fix the
error and rerun the command.

## Model settings

Choose a single `MODEL` or `--all`. In batch mode Drove continues past
individual model errors and exits with an error at the end if any failed.
Successful writes remain in place.

GGUF and MLX plans start with a `Model tuning plan` header. It shows the
model's local name, architecture, size, target hardware, workload and sidecar
path. Clef plans start with `Clef · NAME`. If you pass a
[repository alias](../models.md#download-and-name-a-model) such as `org/repo`,
Drove names the downloaded variant it selected, for example `org/repo:Q4_K_M`.

- **GGUF** — Drove checks architecture, shards, vision projectors (`mmproj`),
  lookup tables (`ple`), draft models and the selected `llama-server`'s
  capabilities. It estimates a context size when one is unset and can
  recommend GPU placement, cache settings and speculative decoding.
  With `--kv-quant`, it skips V-cache quantization if Flash Attention is off.
- **MLX** — Drove uses weight size, context metadata and the Apple Silicon
  memory budget. `--kv-quant` requests `mlx_kv_bits = 8`. A separate draft
  model disables MLX cache quantization.
- **Clef** — Drove checks free memory visible to the patched backbone and
  recommends fitting GPU layers at launch or running on CPU. It preserves
  the full-batch context. The `--profile`, `--fix` and `--kv-quant` options do not
  affect [Clef placement](../clef.md#tune-gpu-and-cpu-placement).

| Model option | How to use it |
| --- | --- |
| `--profile NAME` | Choose `coding` for one long session, `chat` for shorter exchanges, `throughput` for concurrent requests or `auto` for the general plan. Defaults to the saved [workload profile](../models.md#workload-profiles) or `auto`. |
| `-F`, `--fix KEY[=VALUE]` | Hold a server parameter constant while tuning or benchmarking. `--fix ctx_size` keeps the current setting, even if unset. `--fix ctx_size=32768` supplies a value and saves it with `--apply`. Repeat the flag or list bare keys together, e.g. `-F ctx_size,flash_attn`. |

### What changes in the sidecar

Model plans show host defaults for context. Applying a model plan leaves
`config.toml` and `_global.toml` alone. Host defaults marked as requiring
`auto_tune` take effect only when it is enabled. The sidecar records the
workload and settings Drove can refresh on a later run. Check rows marked
`unset (cleared)` before applying. Switching back to `--profile auto` can
remove previously generated profile settings.

Drove accounts for explicit `[llama_server]`, `_global.toml` and `extra_args`
settings. For example, an active host `cpu_moe`, `n_cpu_moe` or
`override_tensor` setting can prevent automatic GPU fitting. Drove keeps
existing non-MTP speculative decoding choices, but can clear a sidecar
`spec_type = "draft-mtp"` that conflicts with a host draft model or n-gram
setting. A fixed value conflicting with a recognized raw GGUF flag in
`extra_args` produces an error.

Inspect the result with `drove models config qwen`. Model arguments take
effect at the [next backend start](../configuration.md#reload-behavior).
See [automatic tuning](../models.md#tune-a-model-automatically) for the
memory estimates and how Drove chooses individual settings.

## Plan for another machine

The default target is the current host. `--memory` and `--vram` simulate
hardware for the plan. They do not limit how much memory a running server
can use. Adding `--apply` still writes to the selected local files.

```bash
drove tune qwen --vram 24GiB
drove tune --platform macos --memory 128GiB --perf-cores 12
```

| Option | Target |
| --- | --- |
| `--platform OS` (default `auto`) | Use `auto` for detection, `macos` for Apple Silicon or `linux` for Linux. An explicit platform takes precedence. |
| `--memory SIZE` | Positive system or unified RAM size. Keeps the current platform on supported hosts. |
| `--vram SIZE` | Discrete GPU memory for Linux. Implies Linux in `auto` mode. Use `0` for CPU only. |
| `--wired-limit-mb MB` | Simulated macOS `iogpu.wired_limit_mb`, with `0` for the default ceiling. Implies macOS in `auto` mode unless `--vram` selects Linux. No system setting changes. |
| `--perf-cores N` | Override the detected physical or performance core count used to plan threads. Minimum `1`. |

Size arguments accept bytes, decimal units such as `24GB` or binary units
such as `24GiB`.

## Benchmark a GGUF model

Choose an installed GGUF chat model or use `--all` to benchmark eligible
models sequentially. Drove skips Clef, MLX and audio models. Each trial
starts its own `llama-server` on this machine. Even a preview can use
substantial CPU, RAM and GPU memory. Check for other GPU jobs first.

Benchmarks use the host's actual hardware. Omit `--memory`, `--vram`,
`--wired-limit-mb` and any `--platform` that selects a different OS.
If you mix simulation and benchmarking, Drove checks sizes, fixed parameters
and benchmark groups before suggesting separate commands. Both commands keep
valid `--fix` values and omit `--apply` and `--bench-output`. A `--platform`
that matches this host can stay in both. Use `--keep-loaded` only with a
[host plan](#host-defaults).

```bash
# Preview a plan for 48 GB of RAM with a fixed context
drove tune qwen --memory 48GB --fix ctx_size=98000

# Measure that context size on this machine
drove tune qwen --bench --fix ctx_size=98000

# Test only thread and batch settings at the current context size
drove tune qwen --bench-vars threads,batch --fix ctx_size

# Test every applicable group, waiting up to five minutes for idle eviction
drove tune qwen --bench --bench-wait 300 --fix ctx_size --bench-output results.json

# Run a new benchmark with a specific context size, then save the verified plan
drove tune qwen --bench --fix ctx_size=32768 --bench-reps 5 --apply

# Ran without --apply? Write the last verified result without measuring again
drove tune qwen --apply-last
```

| Option | Effect |
| --- | --- |
| `--bench` | Enable measurement. Setting any option below also enables it, except `--bench-wait 0` alone. |
| `--bench-wait SECONDS` (default `0`) | Wait before each model for the configured proxy to have no loaded models and no active requests. Use `0` to skip the check. |
| `--bench-vars GROUPS` | Comma-separated groups or `all` (default). Drove tests them in order — `moe` (expert placement), `load` (weight loading), `kv` (cache and Flash Attention, including asymmetric `q8_0`/`q4_0`), `batch`, `threads`, `moe_cache` (GPU expert cache), `spec` (speculative decoding). |
| `--bench-prompt N` | Target input tokens, default `512`, minimum `32`. |
| `--bench-gen N` | Maximum output tokens, default `64`, minimum `16`. |
| `--bench-reps N` | Requests per trial, minimum `1`. By default Drove sends three when they are quick next to loading the model, otherwise one. Verification uses at least three. |
| `--bench-timeout SECONDS` | Time limit for each server invocation including startup and requests, default `600`, minimum `30`. |
| `--bench-output PATH` | Write a JSON report, replacing any existing file at that path. With `--all`, reports are grouped in a `models` array. Works without `--apply`. Drove also [saves verified results](#apply-a-saved-result) on its own. |
| `--apply-last` | Write the [saved result](#apply-a-saved-result) of `MODEL`, or of every model with `--all`. Starts no trials. |
| `--apply-full` | Like `--apply-last`, but use the last run that tested every group, even if a partial run came later. |

The wait option relies on normal idle eviction and cannot detect independent
servers. With idle eviction disabled, release loaded models first. A timeout
stops that model's benchmark.

### How trials work

The baseline includes the tuning profile, fixed values and serving settings
for companion models, GPU placement, context and caches. Drove passes
recognized tuning overrides from `extra_args` and omits arbitrary arguments
such as credentials and listener settings. Each group starts with the
previous winner. Identical server commands reuse results during the search.

Each trial reloads the model, so loading dominates the run time for large
models. To save launches, Drove tries thread counts, polling, batch sizes,
MoE cache sizes and CPU shares outward from the current value. It leaves a
direction once the result drops by more than 1.5%. An unlucky measurement
can end a direction early, so each trial takes the median of several requests
when they cost little next to loading. Raise `--bench-reps` for steadier
results.

Drove also stops a trial when a request runs clearly longer than the best
trial's slowest one. The limit adds 25% and the measured request overhead, at
least one second, so close contenders finish. Thread count trials always
finish because Drove uses their separate prompt and generation rates. On
hosts with one NVIDIA GPU, cache sizes that need more VRAM than the last
trial left free are skipped. Verification always runs in full.

After each trial Drove stops the server and waits for it to exit, so the next
one starts with free memory. It kills a server that ignores the stop request
for five seconds. If the process is still there 60 seconds later, the whole
command ends with an error, including `--all`, because the remaining results
would be unreliable. Models that already finished keep their saved results.

To shorten a run further, limit it to the groups you need with `--bench-vars`
and store large models on a fast drive. With `load_mode = "dio"`, every trial
reads the weights from disk again.

Memory, fixed parameters and runtime capabilities limit the candidates.
For example, repacking is tested on CPU, quantized V cache requires
Flash Attention (so `q8_0`/`q4_0` is skipped when Flash Attention is off),
and `spec` tests supported `draft-mtp`, `ngram-mod`, `ngram-cache` and
`draft_p_min` values without replacing an explicit `model_draft`. With
partial expert offload, the MoE cache group can compare
that placement with all experts on CPU plus a GPU cache. Use
`--fix n_cpu_moe` to preserve partial placement.

Each trial starts `llama-server` on a temporary localhost port and waits for
`/health`. The server must support `/props` for per-slot context and
`/apply-template` and `/tokenize` to size the rendered prompt. Drove reserves
room for generation and includes coding guidelines and tool schemas when
they fit. Try `--bench-prompt 3072` for a longer prompt with tools.
Requests use `temperature=0` and `cache_prompt=false`, and each repetition in a
trial uses a distinct coding prompt so stateful n-gram tables (`ngram-mod`,
`ngram-cache`) cannot replay an earlier completion. Only requests without
tools use `ignore_eos=true` because tool grammars may require an end token.
Trials that run out of memory or generate fewer than 16 tokens are rejected.

### Apply a saved result

Drove saves every verified benchmark, with or without `--apply`, and keeps
the latest one per model in [`benchmarks_dir`](../configuration.md)
(`~/.local/share/drove/benchmarks/MODEL.json` by default). If it cannot save
the file, it warns and continues. A run without `--apply` that found changes
ends with the command that applies them.

```bash
drove tune qwen --apply-last
drove tune --all --apply-last
```

`--apply-last` writes the sidecar straight away, as `--bench --apply` would
have, including cleared settings and the workload profile. It reuses the
`--profile`, `--fix`, `--kv-quant` and `--perf-cores` values of the saved run
and rejects those options, `--bench` options and hardware overrides.
`--apply` is implied. With `--all`, Drove skips models without a saved result
and applies every other one, including results from earlier runs.

Drove refuses a saved result and prints the command to rerun it when any of
these changed since the benchmark:

- the names or content of the model, projector, lookup table or draft files
- the selected `llama-server` executable
- the CPU, GPU or memory
- the model's effective settings, from any configuration file or
  recognized flags in `extra_args`

Settings that already have the winning value do not count as changes.

Moving `models_dir` to another disk keeps saved results valid. Other
`extra_args` are neither saved nor compared because they can contain
credentials. Files are compared by size and by samples of their content.

A run limited with `--bench-vars` becomes the latest result but keeps the last
full one. Choose between them before applying: `--apply-last` writes the
partial result and `--apply-full` the full one. Once the partial settings are
written, the full result no longer matches until you restore the previous
settings.

### Read the results

Before the first trial of each model, Drove prints a `Model benchmark`
header. It shows the model's local name, architecture, size, hardware,
workload, `llama-server` executable, the groups to test and any `--fix`
values. The progress lines that follow belong to that model, which matters
with `--all`. The tuning plan and an `Empirical benchmark` summary follow the
last trial. The summary lists your `--fix` keys as `Pinned (--fix)`. Settings
held constant because `config.toml`, `_global.toml` or `extra_args` set them
appear as `Fixed by config`.

Drove combines prompt processing (PP) and text generation (TG) rates from
`/v1/chat/completions` into an effective throughput score. For example,
`auto` estimates time for 2,048 input tokens and 256 output tokens.
Verification restarts the baseline and any changed configuration and takes
the median rates over at least three fresh requests each. Drove keeps the
baseline unless the combined change improves the score by more than 1.5%.

The JSON trial fields `prompt_n` and `predicted_n` show actual token counts.
`completed_groups` lists groups that measured a baseline and at least one
usable alternative. A trial with `stopped_early` set to true lost to the
best trial before a request finished and has no rates. Otherwise `samples`
lists the prompt and generation rates of each request. Partial runs can
still verify. If no group completed or final measurements failed, `verified`
is false and Drove exits with an error without writing settings for that
model. A verified plan can still have zero speedup. With `--apply`, the
baseline recommendations can then be saved even if no tested alternative
won.

If `llama-server` fails to start during verification, `verification_failure`
contains a reason and a suggested next step. The terminal shows each
distinct cause once. The JSON report lists baseline errors in
`sweep_failures`, keyed by the same group names as `completed_groups`
(for example, `load` and `threads`).

If the baseline starts but the tuned settings fail, Drove reports that
distinction and leaves your settings unchanged. If the server rejects both
the model architecture and the projector, update the runtime first. Even
text-only use requires a build that supports the model architecture.

For an unsupported projector type, update the [llama.cpp runtime](../runtimes.md)
to a build that supports the model's vision projector. If the managed
`default` profile already supports it but `auto` picks an older system binary,
run `drove models config MODEL runtime managed` to switch just that model.

For text-only use, `drove models config MODEL --unset mmproj` removes the
per-model setting and keeps the projector file. If the setting comes from
`_global.toml` or `extra_args`, change it there. The recovery command printed
by the benchmark preserves `--config`, `DROVE_CONFIG` and `DROVE_MODELS_DIR`
overrides so it targets the same model store.
