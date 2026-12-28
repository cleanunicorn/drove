# `drove models`

[Docs](../README.md) / [CLI reference](../cli.md) / Models

Manage the local model files and their settings. These commands work without
a running server. The default store is `~/.local/share/drove/models/`. Check
`drove config models_dir` if a model appears to be missing.

[List](#drove-models-list) · [Download](#drove-models-download) ·
[Register speech synthesis](#drove-models-add-tts) · [Inspect](#drove-models-info) ·
[Configure](#drove-models-config) · [Delete](#drove-models-delete)

## `drove models list`

```text
drove models list [-V]
```

Scan the store once and print each model's name, capability and size, plus
total disk use. Use the exact name in API requests and other commands.
The capability column shows `text`, `vision`, `decision` (Clef-2), `stt`
(speech recognition) or `tts` (speech synthesis). Listing needs no Go
toolchain and leaves models unloaded.

`-V`, `--verbose` adds the store path, whether each model has its own config,
and the source repository and downloaded files when available.

```bash
drove models list -V
drove models info qwen
```

Incomplete downloads appear in a separate hint. Once a primary file exists,
`info` can identify missing or damaged files. If the transfer stopped before
any weights arrived, `info` can report an unknown model. Repeat the download
to finish it or use `delete` to discard it.
See [model names and storage](../models.md#download-and-name-a-model) for
which files Drove can discover.

## `drove models download`

```text
drove models download ORG/REPO[:QUANT] [OPTIONS]
```

Resolve a Hugging Face repository, choose weights and save them under
`models_dir`. Drove collects split weights, the vision projector when
available, and required support files. It records the download and inferred
settings in a TOML file beside the model. Choose a repository in a supported
format. Drove cannot convert raw checkpoints.

```bash
drove models download unsloth/Qwen3-8B-GGUF
drove models download unsloth/Qwen3-8B-GGUF:Q4_K_M --name qwen -y
drove models download mlx-community/Qwen3-32B-4bit --name qwen-mlx
drove models download istupakov/parakeet-tdt-0.6b-v3-onnx:int8 --name parakeet
drove models download hexgrad/Kokoro-82M --name kokoro
```

| Option | Effect |
| --- | --- |
| `-n`, `--name NAME` | Choose a local name such as `qwen`. The default is the repository ID with the quantization tag when selected. Give different variants distinct names. |
| `-y`, `--yes` | Skip the picker and confirmation. Supply `:QUANT` for a GGUF repository with multiple quantizations. For ONNX, omitting the tag selects untagged weights. |
| `-V`, `--verbose` | Show every planned file, its size and its local transfer state. |
| `--backend BACKEND` | Override detection with `llama`, `mlx`, `clef`, `asr` or `tts`. Useful for an untagged MLX repository or a [Clef-2 mirror](../clef.md#download-and-serve). |
| `--tts-engine ENGINE` | Select a [speech engine](#drove-models-add-tts) for a compatible repository Drove doesn't recognize. Use alone or with `--backend tts`. |
| `--repair-config` | Retry saving download metadata and fill in missing inferred ASR and projector settings, keeping existing overrides for those keys. |

### Choosing files

Omit `:QUANT` on a multi-variant GGUF or ONNX download to compare sizes,
local status and estimated memory needs. Use **↑/↓** and **Enter** to select
one or **Download every variant**. **Esc** or **Ctrl+C** in the picker
cancels the selection and exits successfully without downloading files.
If the Go picker is unavailable, type a number at the plain prompt or press
**Enter** for the recommendation. Type `q`, `quit` or `cancel` to cancel.
If the Go picker starts and then fails, the command exits with status 1.
Retry with an explicit tag to skip the picker.

If an ONNX repository has only tagged weights, specify a tag such as `:int8`.
Otherwise the download fails before the picker opens.

For unattended downloads, specify a tag such as `:Q4_K_M` or `:int8` and
pass `--yes`. MLX and TTS repositories accept no quantization tag.
See [Choosing a download variant](../models.md#choosing-a-download-variant)
for how the picker estimates memory use.

The plan shows the destination, file count, total size, completed files and
estimated bytes left. Type **y** to confirm or press **Enter** to decline.
On completion, check the local name, directory, disk usage and any inferred
settings. Try `drove chat qwen` for a chat model with a running server, or
follow the [speech-to-text](../speech-to-text.md) or
[text-to-speech](../text-to-speech.md) guide for audio requests.

### Download progress and recovery

Progress covers the whole download and names the active file. Drove skips
complete files, marks transfers with a saved offset as resumed and retries
short files that may need a fresh transfer. Speed and time remaining use
newly transferred bytes and appear once samples are available. Redirecting
output gives plain progress lines. If progress stalls, see
[download timeouts and retries](../troubleshooting.md#a-model-download-pauses-or-retries).

- **Interrupted transfer.** **Ctrl+C** during download exits with status 130.
  A transfer error names the failed file and exits with status 1. Run the
  printed retry command. Drove keeps finished files and reuses partial data
  where Hugging Face supports it. A changed file may require a new transfer.
- **Damaged file.** Drove can skip a corrupt file if it has the expected
  size. Move the damaged file out of the model directory before repeating
  the download. Keep the other weights and configuration in place.
- **Repeat the same selection.** The retry command carries over the config
  path, selected tag, custom name and explicit TTS engine. For an all-variants
  download, select **Download every variant** again. If you supplied
  `--backend`, add it back whenever the printed command omits it, including
  with `--repair-config`. Automatic detection can select different weights.
- **Configuration failed after transfer.** Use the printed command with
  `--repair-config` and then inspect `drove models config NAME`. A normal
  repeat of a complete GGUF text download only shows the existing summary.

## `drove models add-tts`

```text
drove models add-tts NAME [--engine ENGINE] [--voice VOICE] [--device DEVICE]
```

Register a speech engine now and let it fetch weights into the Hugging Face
cache on first use. Choose a new local name without `/` or `:`. Drove creates
a directory with a `model.tts` marker and `model.toml` settings. To store
weights in the model directory ahead of time, use
[`download`](#drove-models-download).

| Option | Values and defaults |
| --- | --- |
| `--engine` (default `kokoro`) | Choose `kokoro`, `qwen`, `chatterbox`, `fish` or `kitten`. |
| `--voice` | Voice name, alias or absolute reference WAV path supported by the engine. Inherits `tts_voice`, falling back to `female`. |
| `--device` | `auto`, `cpu`, `cuda` or `mps`. Inherits `tts_device`, falling back to `auto`. |

```bash
drove models add-tts kokoro-british --engine kokoro --voice british-male
drove models add-tts qwen-cpu --engine qwen --device cpu
drove models config kokoro-british tts_voice af_bella
```

Use the registered name as `model` in `POST /v1/audio/speech`. See
[registration and lifecycle](../text-to-speech.md#registration-and-lifecycle)
for engine downloads, dependencies and first startup.

## `drove models info`

```text
drove models info NAME [-V]
```

Inspect one model's capabilities, disk usage, file count and explicit
overrides. For downloads, the report also shows the repository and recorded
quantization. `-V`, `--verbose` adds the primary file path, config path and
downloaded file inventory. Use `config` to include inherited settings.

```bash
drove models info qwen -V
drove models config qwen
```

## `drove models config`

```text
drove models config NAME [KEY [VALUE]] [--all]
drove models config NAME --unset KEY
drove models config --global [KEY [VALUE]] [--all]
drove models config --global --unset KEY
```

Read or edit the TOML file beside one model (its *sidecar*). Use `-g`,
`--global` to edit the shared model defaults in `models_dir/_global.toml`.
Use [`drove config`](./config.md) for application settings such as
`default_model` and `listen_port`.

| Arguments | Result |
| --- | --- |
| No key | Show effective settings and their sources. Add `--all` to include unset parameters and discover valid keys. |
| `KEY` | Print just the override stored in the selected file. A missing override prints `(not set)` even if the setting is inherited. An unknown key is an error. |
| `KEY VALUE` | Validate and save the value. Place `--` before a value beginning with a dash, including negative numbers and raw flags. |
| `--unset KEY` | Remove the override so the next applicable setting takes effect. Without a model name, this removes a shared default. |

When showing effective GGUF settings, auto-tuning reads model metadata and
prompt caching checks for sliding-window attention. The default
[Blood reader](../configuration.md#blood-gguf-reader) shares the primary
shard's scan between both checks, even for large split models.

For example, set a shared context size, try a larger one for `qwen`, then
restore inheritance.

```bash
drove models config --global ctx_size 16384
drove models config qwen ctx_size 32768
drove models config qwen ctx_size
drove models config qwen --unset ctx_size
drove models config qwen
```

You can omit `--global` when the first argument is a recognized key and no
installed model has that name. Use the explicit form in scripts.

```bash
drove models config qwen n_gpu_layers -- -1
drove models config qwen extra_args -- "--no-webui"
```

Model overrides take precedence over shared defaults. Raw `extra_args` can
override generated llama-server flags. Startup settings take effect the next
time the backend starts. See [model parameters](../configuration.md#per-model-config)
for accepted values and [`drove tune`](./tune.md) for hardware recommendations.

## `drove models delete`

```text
drove models delete NAME [-y]
```

Remove a complete or partial model and its configuration. Drove lists the
files and sidecars, their count and the estimated space reclaimed. For a
directory, **everything in the directory** is included. Symlinks are removed
without deleting their targets. Open files and hard links may delay or reduce
the space reclaimed.

```bash
drove models delete qwen
```

Drove checks the configured server and warns about loaded models and active
requests when known. If the check fails, the status is unknown and offline
deletion still works. **Deletion leaves a running backend active.** Stop the
proxy first if the model is in use. Press **Enter** to decline or type **y**
to delete the listed files. `-y`, `--yes` skips both the status check and the
prompt and deletes immediately.
