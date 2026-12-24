# CLI reference

[Docs](./README.md) / CLI reference

Use `drove <command> --help` for the complete option list. Root options precede
the command; subcommand options follow it.

[Commands](#core-commands) · [Tuning](#hardware-diagnostics-and-tuning) · [Chat](#chat-model-selection) · [Go chat](#go-chat-frontend) · [Config](#config-management) · [Models](#models-management) ·
[Agents](#coding-agent-integration) · [Completions](#shell-completions) · [Output](#output)

## Core commands

| Command | Purpose | Useful options |
| --- | --- | --- |
| `drove init` | Write the config file with defaults | `-f, --force` overwrites, `--auto-tune` writes detected hardware defaults |
| `drove logo [STYLE]` | Preview the [CLI logos](../README.md#cli-logos) | Omit `STYLE` for the gallery or use `block` for the animated bison |
| `drove runtime` | [Manage private llama.cpp builds](./runtimes.md) | `install`, `build`, `list`, `doctor`, `outdated`, `update`, `rebuild`, `rollback`, `pin`, `unpin`, `gc`, `remove` |
| `drove doctor` | Inspect hardware, GPU/Metal limits, backends, and effective budgets | — |
| `drove tune [MODEL]` | Recommend or apply host-wide or per-model tuning | `--all`, `--profile`, `--bench`, `--bench-vars`, `--fix`, `--apply`, `--kv-quant`, `--keep-loaded`, `--vram`, `--memory`, `--platform`, `--wired-limit-mb`, `--perf-cores` |
| `drove serve` / `drove server` | Start the proxy | `--host`, `--port`, [`--proxy go`](./proposals/2026-12-20-go-proxy.md) (default) or `--proxy python` |
| `drove server status` | Inspect the running proxy | `-w, --watch [N]`, `-V, --verbose` |
| `drove acp` | Run the [ACP agent](#acp-agent) on stdio | `--accept-edits`, `--dangerously-skip-permissions` |
| `drove integrate bb` | Register the ACP agent in bb | `--dry-run`, `--remove` |
| `drove chat [MODEL]` | Open terminal chat, or run one task headlessly | `-p, --print TASK` and `--json` ([headless](#headless-chat)), `-c, --continue`, `-r, --resume [ID]`, `-s, --system`, `-e, --endpoint`, `-k, --api-key`, `--accept-edits`, `--plan`, `--coding-prompt`, `--dangerously-skip-permissions` (runs every tool call unasked; sandboxes only, see below) |
| `drove config [KEY] [VALUE]` | Show, get, or set global settings | Dotted keys, e.g. `llama_server.n_gpu_layers` |
| `drove models list` | List installed models | `-V, --verbose` |
| `drove models download REF` | Download `org/repo[:QUANT]` | `-n, --name`, `-y, --yes`, `--tts-engine`, `--repair-config`, `-V, --verbose` |
| `drove models add-tts NAME` | Register a TTS engine | `--engine`, `--voice`, `--device` |
| `drove models info NAME` | Inspect a model | `-V, --verbose` |
| `drove models config [NAME] [KEY] [VALUE]` | Show or edit model parameters | `-g, --global`, `--unset KEY`, `--all` |
| `drove models delete NAME` | Remove local model files and config | `-y, --yes` |
| `drove integrate AGENT [MODEL…]` | Configure pi, opencode, or Kilo Code | `-d, --default`, `-n, --dry-run`, `--remove` |
| `drove sessions export ID` | Export a saved chat to Markdown or HTML | `-o, --output`, `-f, --format md\|html`, `-m, --model`, `--force` |
| `drove sessions audit [ID]` | [Show where the time of saved chats went](#session-audit) | `-n, --last N` (default 10), `-m, --model`, `--json` |
| `drove observe` | Browse request logs in a TUI | `-m, --model` |
| `drove upgrade` | Update the installed drove tool to the latest `main` ([details](./operations.md#upgrade-drove)) | `--ref`, `--repo`, `--extras`, `-f, --force`, `-n, --dry-run` |
| `drove observe web` | Serve the request log web UI | `--host`, `--port` (default `127.0.0.1:8877`) |
| `drove completions generate [SHELL]` | Print a completion script | Shell: bash, zsh, fish, powershell |
| `drove completions install [SHELL]` | Install shell completions | Shell auto-detected if omitted |

Global options: `-c, --config PATH`, `-v, --verbose` (debug logging),
`--version`, and `--help`. For example:

```bash
drove --config /path/to/config.toml server status -V
```

`-v` is a root option, so it goes before the command: `drove -v chat MODEL`. While a
full-screen interface runs (`drove chat`, its model picker, `drove observe`, and the
quantization picker in `drove models download`), Python log records are kept off
the terminal so they never draw over the screen. When `drove observe` or the
download picker falls back to its Python (Textual) screen, you can still watch
them by running `textual console` in another terminal and launching with
`TEXTUAL=devtools`. Without a connected console these records are discarded. Every other command,
including `drove server`, logs to stderr as before.

For walkthroughs, see [Managing models](./models.md),
[Text and vision](./text-and-vision.md), and [Running drove](./operations.md).

## Hardware diagnostics and tuning

`drove doctor` inspects the current machine (RAM, physical/performance and
efficiency CPU cores, Apple Silicon Metal wired-memory ceiling or Linux
NVIDIA CUDA / AMD ROCm VRAM), checks installed backends (`llama-server`,
`mlx-lm`, `onnx-asr` execution providers, `uv`, `go` for `drove chat`, `ffmpeg`),
and prints the active configuration including auto-tuned eviction limits and macOS
`iogpu.wired_limit_mb` recommendations.

`drove tune` operates in three modes:

- **Host-wide tuning (`drove tune`):** previews recommended `config.toml`
  settings for Apple Silicon or Linux (`auto_tune = true`, `max_loaded_models`,
  `max_memory`, and `[llama_server]` defaults). Add `--apply` to write them to
  the selected `config.toml`. If no multi-model weight budget fits the detected
  hardware, `--apply` restores single-model residency (`max_loaded_models = 1`,
  `max_memory = "0"`).
- **Single-model tuning (`drove tune MODEL`):** inspects a downloaded GGUF
  model's architecture, shards, `mmproj` vision projector, `ple` files, and
  `llama-server --help` capabilities (or an Apple Silicon MLX model's weight
  size and context metadata) and previews model-specific recommendations
  including `ctx_size` for models without a configured context, alongside host
  `auto_tune` defaults. Add `--apply` to write only the model-specific keys into
  the model's sidecar TOML.
- **[Clef tuning](./clef.md#tune-gpu-and-cpu-placement):** checks the selected
  backbone for available GPU memory and configures automatic layer placement
  or CPU execution. The context and full-batch embedding settings stay intact.
- **Batch model tuning (`drove tune --all`):** previews or applies (`--apply`)
  per-model sidecar tuning across every installed GGUF, Clef and MLX model, skipping
  speech-to-text and text-to-speech models. Cannot be combined with a `MODEL`
  argument or `--keep-loaded`.

```bash
drove doctor
drove tune --apply                          # tune host-wide config.toml and enable auto_tune
drove tune qwen4                            # preview per-model plan for one model
drove tune qwen4 --profile coding --apply   # prioritize one long coding session
drove tune --all --profile throughput       # preview concurrent serving
drove tune qwen4 --kv-quant --apply         # persist per-model sidecar with 8-bit KV cache
drove tune --all --apply                    # persist sidecar tuning for all GGUF, Clef and MLX models
drove tune qwen4 --bench --fix ctx_size=65536 --apply  # benchmark variables while keeping ctx_size fixed
drove tune qwen4 --vram 24GiB               # simulate a 24 GiB Linux GPU workstation
drove tune --platform macos --memory 128GiB # simulate a 128 GiB Apple Silicon Mac
```

| `tune` option | Meaning |
| --- | --- |
| `--profile` | Choose `coding`, `chat`, `throughput`, or `auto` with a model or `--all`. Defaults to the saved [workload profile](./models.md#workload-profiles) or `auto`. |
| `--all` | Run per-model tuning across all installed GGUF, Clef and MLX models. |
| `--apply` | Write recommended settings to `config.toml` (host mode) or model sidecar TOML(s) (`MODEL` or `--all`). |
| `--kv-quant` | Recommend 8-bit KV cache quantization (`cache_type_k`/`cache_type_v = "q8_0"` on GGUF when Flash Attention allows V quantization; `mlx_kv_bits = 8` on MLX). |
| `-F, --fix KEY[=VALUE]` | Keep parameter(s) fixed during per-model tuning and benchmarking (e.g. `--fix ctx_size` or `--fix ctx_size=65536`; repeatable). |
| `--bench` | Empirically benchmark GGUF model parameters directly on `llama-server` using a harness-shaped prompt to find faster, VRAM-safe settings. |
| `--bench-wait SECONDS` | Wait up to this long before each benchmark for the configured Drove server to have no loaded models or active requests. Default `0` skips the check. |
| `--bench-vars GROUPS` | Comma-separated variable groups to sweep (`moe`, `load`, `kv`, `batch`, `threads`, `moe_cache`, or `all`; default `all`). |
| `--bench-prompt N` / `--bench-gen N` / `--bench-reps N` | Target prompt tokens (default `512`), maximum output tokens (default `64`), and repetitions per trial (default `1`, at least `3` for verification). |
| `--bench-timeout SECONDS` | Timeout per benchmark subprocess invocation in seconds (default `600`, minimum `30`). |
| `--bench-output PATH` | Write structured JSON benchmark results to `PATH`. |
| `--keep-loaded` | Host mode only: set `idle_timeout_seconds = 0` so loaded models stay warm until evicted. |
| `--memory SIZE` | Simulate system or unified RAM (e.g. `64GiB`, `128GiB`). |
| `--vram SIZE` | Simulate discrete Linux GPU VRAM (e.g. `12GiB`, `24GiB`, `48GiB`). |
| `--platform auto\|macos\|linux` | Target OS profile (`auto` uses the current host; `--vram` implies `linux`, `--wired-limit-mb` implies `macos`). |
| `--wired-limit-mb MB` | Simulate macOS `iogpu.wired_limit_mb` (`0` = default ~75% Metal ceiling). |
| `--perf-cores N` | Override detected physical/performance core count for `threads`. |

The preview distinguishes host defaults from per-model recommendations.
Only per-model recommendations are saved. Drove respects settings in
`config.toml [llama_server]`, `_global.toml`, or `extra_args`. It keeps a
non-MTP speculative decoding choice already in the sidecar, but clears a
sidecar `spec_type = "draft-mtp"` that conflicts with a host-wide draft model
or n-gram setting, and it does not write `fit = "on"` while a host-wide
`cpu_moe`, `n_cpu_moe`, or `override_tensor` is set. See
[Tune a model automatically](./models.md#tune-a-model-automatically) for the
underlying MoE, PLE/Engram, MTP, `--fit`, and MLX heuristics.

### Benchmark a GGUF model

Drove benchmarks GGUF models on `llama-server` with the serving configuration
for companion models, GPU placement, context and cache settings. It passes
recognized tuning overrides from `extra_args` and excludes arbitrary arguments
such as credentials and listener settings. Trials that run out of memory are
rejected. Run `drove models list` and replace
`qwen4` below with the name of an installed GGUF model.

```bash
# Quick preview of the CPU and batch settings at the current context size
drove tune qwen4 --bench-vars threads,batch --fix ctx_size

# Try all applicable groups, with up to 5 minutes for idle eviction
drove tune qwen4 --bench --bench-wait 300 --fix ctx_size --bench-output results.json

# Save the verified recommendation from a new run at a specific context size
drove tune qwen4 --bench --fix ctx_size=32768 --bench-reps 3 --apply
```

Check for other GPU jobs before starting. The wait option relies on Drove's
normal idle eviction and cannot detect independent servers. With idle eviction
disabled, release loaded models first. A timeout stops that benchmark.
Use `--all` in place of a model to benchmark GGUF models sequentially.
The JSON report lists sweeps that measured a baseline and at least one
successful alternative in `completed_groups`. If every requested sweep fails
or is skipped, or end-to-end verification fails, `verified` is false and the
command exits with an error without writing settings for that model.
A partial run can still verify improvements from completed groups. Repeat
`--fix` to hold more settings constant. Without `--apply`, the run previews
changes and leaves model settings untouched.

The baseline includes the tuning profile and fixed values. Each sweep starts
from the previous winner. Memory estimates, fixed parameters and runtime
capabilities can limit the candidates. For example, repacking is tested on CPU
and quantized V cache requires Flash Attention. Check the JSON trials to see
which combinations actually ran.

With partial expert offload, the MoE cache sweep compares the existing
placement with full CPU expert offload plus GPU caching when memory allows.
Use `--fix n_cpu_moe` to preserve partial placement. The report explains when
that constraint prevents a cache comparison.

Each trial starts `llama-server` on an ephemeral localhost port and waits for
`/health`. Drove reads the per-slot context from `/props` and measures the
rendered prompt with `/apply-template` and `/tokenize`. The server must support
these endpoints. Drove reserves room for generation and includes the coding
guidelines and tool schemas when they fit the input target. Use
`--bench-prompt 3072` to try a longer prompt with tools. Requests use
`temperature=0` and `cache_prompt=false`. Only requests without tools use
`ignore_eos=true`, since tool grammars may require an end token. Trials with
fewer than 16 generated tokens are rejected. The JSON trials include the
actual input and output token counts in `prompt_n` and `predicted_n`.

Drove scores each configuration using both prompt processing and generation
rates from `/v1/chat/completions`. The `auto` profile estimates time for
2,048 input tokens and 256 output tokens. Identical commands share results
during the sweeps. Final verification restarts the baseline and any changed
configuration, taking the median rates over at least three new requests each.
Drove keeps the baseline unless the combined change improves the score by
more than 1.5%.

## Go chat frontend

New to `drove chat`? Start with [the coding harness guide](./harness.md).

Interactive `drove chat` uses Go on Linux and macOS and requires **Go 1.25 or
newer** locally. During `make install`, drove checks for Go 1.25+, offers to
install it if missing (or run `make install-go`), and builds the frontend.
Direct uv installs and `drove upgrade` build it on the first interactive launch
when needed. The first build may download Go dependencies. Subsequent runs
reuse the cached executable under `~/.cache/drove/chat/`.

An absolute `DROVE_CHAT_BIN` selects a trusted standalone client and takes
precedence over `~/.local/bin/drove-chat` and the bundled build.

Interactive chat needs a TTY on both stdin and stdout.
[Headless chat](#headless-chat) (`-p`) skips the Go frontend and requires no Go
toolchain.

Go renders the model picker and chat. The Python controller handles model
requests, tool execution, grants, and session files. A disconnected client ends
the interactive run without replaying a turn. Reopen a saved chat with
`drove chat --continue` in the same directory at the same endpoint. See the
[Go chat guide](./go-migration.md) for Go installation, upgrade steps, and
managing a standalone client.

In `drove chat`, press **Ctrl+P** to search commands, browse messages
and workspace paths, inspect checkpoints or open live inference stats.
Click **Expand** on a code block to scroll, toggle wrapping and copy its
original source. The palette also includes timers and a stopwatch.

See the [Go frontend guide](../go/chat/README.md) for a local build,
keyboard controls and troubleshooting.

## Chat model selection

`drove chat` opens a searchable model picker when neither a model argument nor
a configured `default_model` is available.
Type part of a model name to filter, use the arrow keys to move, and press Enter
to choose. Esc or Ctrl+C cancels. A loaded chat model is selected initially when
one is available; otherwise the first model by name is selected. Even a single
model is shown so its details can be inspected before starting.

For drove servers, each row shows loaded state, size on disk, and inferred text,
vision, tools or reasoning capabilities. Speech-to-text and text-to-speech models
are excluded, including backend overrides. Models whose sidecar configuration
cannot be read are not offered. The server's `/v1/models` response retains its
standard fields and every model ID, and adds a `drove` object with `chat`,
`loaded`, `size_bytes`, `capabilities`, and `context_length` for this purpose.

Older drove servers and third-party OpenAI-compatible endpoints may not report
this metadata. Their model entries remain selectable with unknown labels; drove
cannot verify chat capability from a model name alone. Explicit model arguments
remain supported, including `drove chat MODEL --endpoint URL --api-key KEY`.
When stdin or stdout is not a terminal, bypass the picker by passing `MODEL`
or configuring `default_model`.

Inside chat, the header always shows the active model; choose **model** or type
`/model` to switch models without restarting the app. Selecting another model with
**Enter** switches in-place and continues the current conversation, relocating its
session file atomically; press **Ctrl+N** in the picker to save the current chat and
start a fresh conversation on the selected model instead. Cancel or select the active
model with Enter to leave the chat unchanged. Switching waits for the current reply;
queued messages go to the newly selected model, or back to the composer with
**Ctrl+N**. A failed catalog fetch or session save
leaves the active model unchanged.

Use `/sessions` to search and resume saved conversations across all models for the
current endpoint (filter by name, message preview, model name, directory, or date;
press **Ctrl+R** to rename and **Ctrl+X** to delete a saved conversation). Deleting
removes the file for good, so the first Ctrl+X names the conversation in the hint row
and a second Ctrl+X on the same row deletes it; Esc, moving to another row, or changing
the filter cancels the deletion request. Opening Rename also cancels it. The conversation
title comes right after the date, and the Model column omits the provider path (the filter
still matches it). Resuming a
conversation from another model switches the active model automatically. The
picker opens on conversations started in the current directory, plus older ones
saved before drove recorded directories; press **Ctrl+T** to show all directories,
with a directory column. You can browse, rename and delete while a reply runs;
opening another conversation needs the reply to finish or stop first.

Each new conversation records the directory `drove chat` was started in.
`drove chat --continue` (`-c`) reopens the latest conversation started in the
current directory at the current endpoint, with whatever model it used, even when
a conversation in another directory is newer. `drove chat MODEL --continue` only
considers that model's conversations. `--continue` cannot be combined with
`--resume` or `--system`. The chat's `-c` is `--continue`; the root `-c` before
`chat` is still `--config`: `drove -c config.toml chat -c`.

After a reply, run `/title` to have the active model name the open conversation.
It makes one extra request with a short text excerpt and no tools. Press **Esc**
to cancel; queued messages are then sent. If the response is interrupted, the current title stays in place.
A successful request replaces the title in the picker, `/info`
and exports without adding a chat turn. Run `/title` again to regenerate it, or
use `/rename NAME` to set it yourself. Clear the name in the picker's rename box
to restore the first message as the title.

`/fork` saves the conversation and continues in a
copy, named after it with " (fork)": the same model, endpoint and directory, while
the original stays as it was in `/sessions`. Forking needs at least one message and
no reply in progress; queued messages follow the copy.

`/export [md|html] [PATH]` writes the open conversation, including system prompt,
thinking, tool calls and tool results, to Markdown (default) or a self-contained HTML
page with no scripts or external resources. Without `PATH` it writes
`<title-slug>-<id>.md` (or `.html`) in the chat's directory; a relative `PATH` is
inside that directory, and a `.html` suffix selects HTML. `drove sessions export ID`
does the same from the shell for any saved conversation (an id prefix is enough;
`/info` shows the id; `--model` picks between the same id under two models).
Exports never replace an existing file: the chat asks for another path, and the CLI
needs `--force`. Export files are created readable only by you.

`drove chat MODEL` uses that model. Without `MODEL`, it uses `default_model`
from configuration, or opens the existing model picker when no default is set.
The same order applies with `--endpoint`; an explicit model overrides the
configured identifier for remote APIs too. `--resume` (`-r`) without an argument
looks up the latest session for the selected model and endpoint. Pass a session
id (or a unique prefix of one) — `drove chat --resume ID` — to reopen that exact
conversation with its saved model, bypassing `default_model` and the model
picker; passing `MODEL` alongside `ID` narrows ambiguous matches to that model.
When you exit an interactive `drove chat` whose active session is saved on disk,
drove prints the command to reopen that session (including `--config`,
`--endpoint`, `--host`, or `--port` when specified, without echoing API keys or
URL credentials). Endpoint identity includes the scheme, host,
port and base path. The CLI accepts endpoint URLs with or without the final `/v1`;
trailing slashes and explicit default ports are normalized in session identity.
International domain names and encoded paths follow the HTTP client's URL rules.
Endpoint URLs with a query string or fragment are rejected before model lookup:
they cannot be used as the prefix for chat routes. URL credentials and the
`--api-key` value are not added to session metadata. Sessions at another endpoint are
not offered or automatically resumed, even when its model ID is the same.

Older sessions without an endpoint remain available through `/sessions`, labeled
**Unassigned (legacy)**. Selecting one asks before assigning it to the current
endpoint, where future messages will send its conversation history. Cancel leaves
the file and current conversation unchanged. Assignment is saved before the
conversation is loaded; a failed save leaves the current conversation in place.
`--resume` skips unassigned sessions. Start without `--resume` and use `/sessions`
to assign one explicitly.

Resuming preserves the saved system prompt, including for subsequent `/new` and
`/clear` conversations. `--resume --system` is rejected; omit `--resume` to start
with a different prompt. Loading another conversation clears temporary tool
approvals; persistent grants in `allowed_tools` remain available.

Session files that cannot be read are skipped with a warning and
left on disk, so a repaired file shows up again.

```bash
drove config default_model "org/model:Q4_K_M"
drove chat
drove config default_model ""  # restore picker / server loaded-model fallback
```

See [Default model](configuration.md#default-model) for server behavior and
`DROVE_DEFAULT_MODEL` precedence.

In `drove chat`, user text, thinking, and errors are shown literally: bracketed
text such as `a[i]` is not treated as styling. Assistant replies render Markdown,
while Rich-style tags remain literal. Tool confirmations show the tool
name and exact arguments as plain text. Scroll within the confirmation to review
long arguments; the permission buttons stay available below it.

## Project context

A new `drove chat` conversation starts with one system message. It holds, in order:

1. the `--system` text, if given;
2. an environment block: working directory, git root, OS and date (turn it off
   with `chat_environment_context = false`);
3. built-in coding guidelines, unless disabled with `--no-coding-prompt` or
   `chat_coding_prompt = false`;
4. your own instructions from `AGENTS.md` beside the config file
   (`~/.config/drove/AGENTS.md` by default), always loaded when present;
5. the project's instruction files, only if you agree;
6. a `# Skills` list, one line per skill (see [Custom commands and
   skills](#custom-commands-and-skills)).

Project instruction files are looked up from the git root (or the working
directory, outside a repository) down to the working directory: `AGENTS.md` in
each directory, or `CLAUDE.md` where a directory has none. Only regular UTF-8
files that resolve inside the root count, and all instruction text together is
cut at 64 KiB with an `… [instructions truncated]` notice.

When such files exist, or the project has its own commands or skills, an inline
question above the composer names them and estimates their size in tokens. **y** loads them, **n** or **Esc** skips them,
**a** always loads them in this folder, and **x** never does. **a** and **x** are
saved in `chat_project_context`, keyed by the git root, so the question is not
asked there again; remove the entry to be asked again. A message sent while the
question is open stays in the composer until you answer. The answer holds for
the rest of the run, including `/new`, `/clear` and starting a new chat from the
model picker.

The files come from the repository, so treat them like any other untrusted
input: load them only for folders you trust. An **always** answer also covers
later changes to those files. With `--endpoint` or a remote `--host`, the loaded
text and the environment block (including your working directory path) are
sent to that server.

Resumed and loaded conversations keep the system message they were saved with;
nothing is asked until `/new`. `/info` lists the instructions in use, whether the
project's were skipped or not yet asked about, and whether the environment block
is on, and how many custom commands and skills are in use.

## Custom commands and skills

**Custom commands** reuse a prompt. Each Markdown file in `commands/` beside the
config file (`~/.config/drove/commands/` by default) becomes `/name`, where the
name is the file stem: lowercase letters, digits, `-` and `_` (other files are
ignored). `/name args` sends the file's text with every `$ARGUMENTS` replaced by
`args`; without the placeholder, non-empty arguments are appended after a blank
line. Optional front matter supplies the description shown in autocomplete and
`/help`, and is not sent:

```markdown
---
description: Fix a GitHub issue
---
Fix issue #$ARGUMENTS: reproduce it with a failing test, then fix it.
```

Typing `/` lists built-in and custom commands and skills. Up/Down choose one and
**Enter** (or a click) runs it at once. A command that needs an argument
(`/rename`, or a custom command whose text uses `$ARGUMENTS`) is filled in instead
so you can type it, and `/clear`, `/new` and `/undo` are filled in so a second
Enter confirms them; typed in full, any of these runs as typed. **Tab** fills in
any command so you can add arguments. Each row shows the command once, with the part
you typed underlined, its arguments in italics, and a dimmed description. Rows stay
on one line, ending a description that doesn't fit with `…`; the highlighted command
shows its whole description, continuing in the description column. While the list
is open the guidance row names its keys instead of showing a tip.

`/fix-issue 42` then sends `Fix issue #42: reproduce it …`. The file is read
again each time you use the command (up to 64 KiB), so edits apply without
restarting the chat.

**Skills** are directories holding a `SKILL.md` in the
[Agent Skills](https://agentskills.io) format: front matter with a `name` (same
rule as command names) and a `description`, then the instructions. Put them in
`skills/<name>/SKILL.md` beside the config file. Skills without both fields are
ignored. The system message lists each skill in one line (name, description and
the path to its `SKILL.md`), so a skill costs no context until the model reads
it with `read_file`. On a local endpoint, reading a listed skill's directory
never asks for approval. `/skills` lists them, and `/<skill> [args]` asks the
model to use one.

The project can add its own: commands in `.drove/commands/`, skills in
`.agents/skills/` and `.drove/skills/` at the git root (or the working directory
outside a repository). They come from the repository, so they are offered only
when you load the project instructions (the same question and remembered choice
as above), and files that resolve outside the root are ignored.

When names clash, built-in commands always win; then your own commands and
skills win over the project's, so a repository cannot take a name you use; and
from the same place, a command wins over a skill. `/help` lists
the custom commands and names any entry ignored because its name was taken.
Commands and skills are discovered when the chat starts; restart it to pick up
new files.

## Chat controls

Chat keeps the toolbar and composer to one row each, with a single line separating
input from the conversation. Messages use a narrow role marker and minimal padding.
The **Info** button (or `/info`) opens model, endpoint, session, timing and context
details on demand, grouped under **Model**, **Conversation**, **Context** and **Last
reply** in a dialog sized to its content. Token counts appear only when the endpoint reports usage; unknown
counts are labeled **Not reported**. Reply speed shows tokens/s from backend timings
(prompt and generation when both are reported) or completion token usage, falling back to
received chunks/s when neither is reported.
The activity row appears only while replying, running a tool, stopping, or managing
queued messages; while the model writes a tool call it names that tool, and while a
tool runs it names the tool and its elapsed seconds. A reply moves through **Waiting
for the first token…** (or **Cold start: loading the model…** when the endpoint's
model list reported the model as not loaded; chat asks only when that model has not
answered in the last minute), **Thinking…** and **Replying…**, with
the seconds since you sent it. After a tool returns, the row shows that it is
waiting for the model again. The spinner advances every 100 ms throughout the
wait, even when the row adds `· no data Ns` after 5 seconds without data.
During **Thinking…** and **Replying…**, it advances only as data arrives.
The endpoint does not report a percentage for model loading or reply generation.
The context meter shows the fraction of the context window used.

Scroll up in a chat and the view stays where you put it. The activity row shows
**↓ Bottom**, which changes to **↓ new output** when more text arrives below.
Click the button or press **Ctrl+End** to jump to the end and follow new output
again. Scrolling back to the end yourself also resumes following. On narrow
terminals the status shortens to fit beside the button.

Warnings shown as brief notifications (a session or approval that could not be
saved, for example) are also kept under **Warnings this run** in Info, so they can
be read after the notification fades.

After each reply, the header shows context usage beside the auto-compaction
threshold, for example `ctx 76% / 80%`. Hover it for exact token counts. The
warning colour appears within five percentage points of the threshold. With
auto-compaction off, the warning starts at 95% of the full window.
The meter and auto-compaction start with `context_length` from `/v1/models`.
When drove reports the running model's window with a reply, both use that
limit immediately. Selecting the active model again in `/model` refreshes
the catalog value without clearing the conversation or token counts.
If the size is unknown, the header shows the raw count, such as `ctx 3.2k`.
If the reply reported no token usage, the meter is hidden.
It resets on `/new`, `/clear`, a model switch, and a stopped or failed reply,
and returns with the next reply.
After a [compaction](#compacting-the-context) or a session resume, the meter, the side
pane and Info show an estimate marked with `~`, such as `~3.2k / 64k tokens`, until the
next reply reports real counts. A resume starts from the context use saved with the
session; sessions saved before this, or after a model switch or `/undo`, have none
and show no meter until the next reply.

On terminals at least 120 columns wide, **F2**, the **F2 pane** button or `/pane`
toggles the side pane. The pane replaces the header meter and keeps the composer
focused. Click any section heading (**Context**, **Last request**, **Plan**,
**Tools**, **Session**, or **Workspace**) to collapse or expand that section
without leaving the composer, or toggle sections from
**Ctrl+P → Side pane sections**. Plan items wrap cleanly inside the pane, and
`/plan` (or the pane's **Full plan · /plan** link) opens the complete plan in a
wide scrollable dialog. `/pane on` and `/pane off` set the saved preference (`tui_side_pane`)
at any width. In a narrower split, **F2** opens temporary statistics. **Esc** or
**F2** closes them without changing your layout or draft.

The pane puts **Generated** and **Last speed** together below the conversation
title and working directory. **Last speed** covers the most recent chat request.
When the pane is hidden, the title strip shows both readings if there's room.
The gauge spans the model's full window. Filled blocks show current usage
and a vertical tick marks the auto-compaction threshold. The number below
shows how many tokens remain
until that point, or how much space is left in the window if auto-compaction
is off. `/context` shows the exact threshold, what the
latest compaction archived and the active summary. [Compaction checks](#compacting-the-context)
run after replies and tool batches. Pending tool output can advance a check.

**Generated** adds the reported completion tokens of each chat request, including
tool calls. It excludes tool output, title requests and summaries. The total
survives compaction, model changes, resume and undo. A fork counts from the fork
point. A leading `≥` means some requests lacked usage or the session predates
these counters. Info shows how many requests reported a count.

**Last request** shows the last request's outcome, end time and
output count, plus the time to the first token of the entire turn. **Workspace**
shows snapshot and permission settings. When a turn runs a write or shell tool
with snapshots enabled, Drove counts changes since the pre-turn snapshot in
the background. The count can include changes made by other processes. If a
follow-up is ready to send or a new turn starts before the count is ready,
Drove leaves the count off the earlier summary.

One compact tip teaches a single action at a time. Sending, inserting a newline,
using commands, opening Info, or stopping a reply retires the corresponding tip.
The **×** button dismisses a tip without changing your draft. Progress is saved in
the active configuration and remembered across conversations and launches; with
no configuration path, it is remembered for the current run. Once the relevant tips
are complete, the guidance row disappears and the conversation gains that space.
Tips wait while a tool approval or project-instructions question is open: that
question's buttons name its keys, and Esc answers it instead of stopping the reply.
Use `/tips` to restart guidance, `/tips off` to hide all tips, and `/help` (or
**F1**) for the full command and shortcut reference. Narrow terminals keep **`info`**
and **`+new`** visible alongside the header model label; `/model` and `/sessions`
remain available when their **`model`** and **`sessions`** buttons are hidden. When
the header cannot fit `drove · provider/model`, it drops the `drove ·` prefix and the
provider path first, so the model name and quantization stay readable.

Several commands also answer to a shorter or more familiar name. `/help` lists each
command's aliases, and typing an alias in the composer suggests the command it
stands for. An enabled custom command or skill with the same name takes precedence
over an alias.

| Alias | Command |
| --- | --- |
| `/resume`, `/history` | `/sessions` |
| `/h`, `/?` | `/help` |
| `/m`, `/models` | `/model` |
| `/status` | `/info` |
| `/perms` | `/permissions` |
| `/reset` | `/clear` |
| `/think` | `/thinking` |
| `/name` | `/rename` |
| `/branch` | `/fork` |
| `/img`, `/attach` | `/image` |
| `/rewind` | `/undo` |
| `/changes` | `/diff` |

Keyboard focus is marked without relying on colour, so it stays visible with
`NO_COLOR` set: a focused message shows its role heading in reverse video, and
focused buttons are bold and underlined. Text in the accent, success, warning and
error colours uses the theme's higher-contrast text variants: on the light theme the
accent text measures about 3.3:1 against the background, up from 1.5:1. A stopped
reply's heading puts the state first (`● Stopped · model`), so truncating a long model
name never hides it.

### Reasoning controls

For models that accept `reasoning_effort`, set `DROVE_ADAPTIVE_REASONING` to a
comma-separated list of exact model names before starting chat. For example,
`DROVE_ADAPTIVE_REASONING=qwen3 drove chat qwen3` opts in just that model.
After a successful read-only batch, Drove requests low effort on the next
response. A tool failure or recovery checkpoint requests high effort.
Explicit effort and disabled thinking take precedence. This experimental
setting is off by default. It sets an effort hint, not a hard token limit.

Reasoning models can be steered per model, from the next request on:

| Command | Effect |
| --- | --- |
| `/effort low\|medium\|high` | Sends `reasoning_effort` with each request |
| `/effort off` | Sends no effort (the default) |
| `/thinking off` | Sends `chat_template_kwargs: {"enable_thinking": false}` |
| `/thinking on` | Sends nothing; the model decides (the default) |
| `/thinking show\|fold\|hide` | Shows thinking in full, folded to one line, or hidden |

`/effort` or `/thinking` without an argument shows the current choice. A chosen
effort or `thinking off` appears next to the model in the header (for example
`drove · qwen3 · effort high`) and in Info. While thinking is off, a stored
effort is kept but not sent: llama-server hands any effort other than `none` to
the chat template, which could turn thinking back on. With the defaults the
request body is exactly what it was before these commands existed.

Effort and thinking are remembered per model name in `tui_reasoning`, and the
display mode globally in `tui_thinking_display`, both in the active
configuration; without a configuration path they apply for the current run.
Switching models or resuming another model's conversation applies that model's
choices. Hidden thinking is only hidden: it is still saved with the session and
appears again with `/thinking fold` or `/thinking show`. Folded thinking expands
when you click its title or press Enter on it.

What each backend does with these fields:

- **llama-server** documents `reasoning_effort` (`none` disables reasoning; other
  values are passed to the chat template) and per-request `chat_template_kwargs`.
  `enable_thinking` only works when the model's template reads it (Qwen3-style
  templates do); other templates ignore it and keep thinking. Thinking is shown
  when llama-server returns it as `reasoning_content`.
- **MLX models** forward `chat_template_kwargs` (such as `enable_thinking`) to
  templates that accept them and parse `<think>` blocks into `reasoning_content`;
  `reasoning_effort` is ignored.
- **Remote OpenAI-compatible endpoints** accept `reasoning_effort` for reasoning
  models; strict APIs may reject `chat_template_kwargs`, so leave thinking on there.

In `drove chat`, **Esc stops the current reply** and returns focus to the input.
The partial text and thinking stay visible, are saved to the session, and show a
**Stopped** marker when resumed. Esc while idle does not quit; use **Ctrl+C** or
**Ctrl+Q** to quit. Esc closes slash-command and file suggestions; while a reply
streams, that first Esc only closes them and the next one stops the reply. A shell
command the model is running is killed along with everything it started, and the
model is told it was stopped, with the output it printed so far. Esc also kills the
background tasks the current turn started, except one that the model is waiting for with
`check_background_task`: that only ends the wait. That task and those from earlier turns,
such as a development server, keep running, and a notice says so: press **Esc twice
quickly** (within a second), during a reply or while idle, to kill every background task.

A reply that runs longer than `chat_notify_after_seconds` (default 30) signals
when it finishes or fails, so you can switch windows while a local model works. A
tool approval that starts waiting after that point signals too. A reply you stop
yourself with Esc stays silent. `chat_notify` chooses the signal: `bell` (default)
rings the terminal bell, `system` sends a desktop notification with `notify-send` on
Linux or `osascript` on macOS (falling back to the bell when the tool is missing or
fails), and `off` disables it:

```bash
drove config chat_notify system
drove config chat_notify_after_seconds 60
```

The composer remembers what you send. **↑** on the composer's first line (or in an
empty composer) shows the previous sent message and **↓** on its last line goes
forward; going past the newest message brings back the draft you were typing. In a
multi-line message, ↑ and ↓ move the cursor and only switch messages on the first or
last line. Editing a recalled message makes it your new draft. **Ctrl+R** opens a
search over sent messages, newest first: type to filter, ↑/↓ to choose, **Enter** to
put the message in the composer (replacing its text), **Esc** to cancel. Messages
sent with a `//` escape are remembered as typed; slash commands are not remembered.
History is shared by every model and kept across launches in `chat_history_file`
(default `~/.local/share/drove/chat-history.json`, newest 500 messages, consecutive
repeats stored once); a missing or unreadable file starts an empty history.

Messages entered during generation appear as **queued** items. Tab to a queued
message's **× cancel queued** button to remove it before it is sent. Normal
replies send the queue in order. Stopping a reply or encountering an error pauses
queued messages; **▸ resume queued** sends them in order. New input joins a paused
queue without restarting it. Pending messages are not saved until sent.
**↑** in an empty composer takes the last queued message back into the composer to
edit or resend.

Each tool call appears in the reply as soon as the model names it, with its name
and shortened arguments, marked **preparing** with a character count while the model
is still writing its arguments, **pending** until it is approved, and **running**
with elapsed seconds while it executes. `shell_execute` streams the last few lines of
its output into the entry as it runs; the model receives the full output up to the
tool output limit below. Commands run line-buffered (Python through
`PYTHONUNBUFFERED`, C programs through coreutils `stdbuf` where it is installed, so
not on macOS), which streams most output without a terminal; programs with their own
buffering may still print only when they exit. Several calls in one reply run in the
order the model wrote them, except neighbouring read-only calls (`read_file`,
`list_files`, `search_files` and `explore_codebase`) that need no approval: those run
at the same time under one **N in parallel** row, which counts the finished and running
calls. A small bar on each call compares its run time with the longest in the group;
terminals below about 50 columns leave the bars out. Press Enter on the group row, or
click it, to fold its calls. Groups stay visible when a session is resumed. The finished row keeps its outcome and duration.
The execution clock starts after approval. A denied or skipped call has no time.
A background launch keeps counting after the call returns, even once the reply is
done: its row shows **running** with elapsed seconds, then the command's exit status
and full duration. `check_background_task` reports the same time to the model. The
same goes for a command that moved to the background after 60 seconds. The
outcome and duration are saved with the conversation and count toward its tool time;
quitting records commands still running as stopped. If drove was killed first, or an
older version saved the launch, a resumed row shows only when the command started.

On terminals below 80 columns, expand the entry to see its local start time. The same timing display applies to your
`!` and `!!` commands. Private commands stay out of saved history.

**Alt+←** and **Alt+→** move between failed commands. Press **Enter** to inspect
the focused entry. Saved model tool calls retain their outcome and timing on
resume. Older recordings without clocks keep their original result. At the end
of a live turn, a summary shows its full duration including waits and approvals.

Entries stay folded to their one-line title by default. Press **Ctrl+O** to show
the full output of every tool entry in the transcript, and again to fold them all;
the choice lasts for the rest of the run, so new calls and sessions loaded with
`/sessions` open the same way; it is not saved between launches. To open just one
entry, Tab to its title and press Enter, or click the title (which moves focus to it). Expanded, a finished entry
shows its arguments and the result, capped at 20 KiB. A truncation notice marks
where content was omitted. A running `shell_execute` shows its
raw output from the start as it arrives, under **Output so far**, up to the same
limit; past it, the last few lines appear below so progress stays visible. The
model's result, which adds the `STDOUT:`/`STDERR:` sections and return code,
replaces that output when the command ends. Ctrl+O keeps focus and your draft where
they were; a transcript following the reply stays at the bottom, and one you
scrolled up stays put. Output flows in the transcript as literal text, so the
transcript's own scrolling and mouse selection cover it.

Tool confirmations dock inline directly above the composer so the conversation
transcript stays visible and scrollable while you decide. Shortcuts are **y**
(allow once), **n** or **Esc** (deny once), **s** (allow this scope for the
session), **a** (save this scope), and **g** (allow all tools for this chat).
`write_file` and `edit_file` approvals and completed entries include a unified diff preview
against any existing regular UTF-8 file inside the working directory alongside
the exact literal arguments; paths outside the working directory or traversing
symlinks show only the proposed content without probing disk.
Esc on an inline approval denies the call rather than stopping the whole turn.

Use `/permissions` (also listed by `/help` and autocomplete) to inspect and stage
permissions before a tool asks. Select a rule to edit it, or choose **New rule**;
choose a readable tool name, enter the scope, then **Save rule**. **Remove** deletes
the selected rule from the draft. **Apply** installs the draft; **Cancel** or **Esc**
leaves the active permissions unchanged. Save or clear a pending scope before Apply.
The editor is available at any time, including while a reply runs. A tool call that
would ask for approval waits until the editor closes, then follows the new rules.

Rules identify their tool, scope and lifetime. Read and write scopes are directories
and their descendants, with `~` and relative paths resolved against the working
directory. Shell scopes match the exact command after trimming surrounding
whitespace, in this chat's working directory, including background calls and any
timeout; there are no prefix or glob matches. Fetch scopes name one HTTP(S) origin
(scheme, host, port), with a separate option for private/internal addresses.
Remote reads still ask on every call, even with a directory rule; the editor marks
these rules inactive. Local reads inside the working directory and background-task
status checks already need no approval.

**Allow all** explicitly permits every chat tool without approval, including shell
commands, writes, remote reads and private-address fetches and redirects. **Allow All
Tools for This Chat (g)** in a confirmation also approves the pending call. Its
active state stays visible in the chat status bar. To restore prompts, turn off
**Allow all** in `/permissions` and select **Apply**. Argument validation, output
caps, timeouts, DNS pinning and URL validation still apply. Changes in the editor
affect subsequent tool calls.

Allow all and other conversation settings, such as shell/write rules in the editor,
last only for the current conversation. `/new`, `/clear`, switching model, or
loading a saved conversation restores your saved defaults. They are never saved to config or
conversation files. Saved config rules appear as **saved defaults**; removing or
changing one in this editor overrides it for this conversation only, and a new
conversation restores the saved default.
Later **Allow for session** or **Allow always** approvals (directory, origin or exact
shell command) join the active rules; **Allow always** also updates the saved config.
The rule editor keeps file write approvals in the current conversation only.

What asks for approval by default (before editor overrides or Allow all):

- `read_file`, `list_files`, `search_files` and `explore_codebase` run without asking inside the
  directory `drove chat` was started in and inside the directory of each skill
  listed to the model, and ask for anything outside them. Paths are
  resolved first, so `..`, `~` and symlinks that lead out ask too; a recursive search or
  listing never follows a symlink out of the approved directories. When the chat
  talks to a server that is not this machine (`--endpoint`, or `--host` other than
  `localhost`/a loopback address), every read asks, once per call.
- `shell_execute` asks unless the exact command has a session or saved grant for the
  resolved command directory (`workdir` defaults to the chat directory). The dialog shows the command and directory covered by
  **s**/**a**. Surrounding spaces, tabs and newlines are removed before approval
  and execution; all remaining characters must match, including shell operators.
  Background calls follow the same rule; timeout and background settings do not
  change the command scope. A grant never covers another directory or a subdirectory.
  A simple `cd sub && make` is run, shown and granted as `make` in `sub`; a grant saved
  for the `cd` spelling still covers it.
- `write_file` and `edit_file` ask on every call by default. The inline prompt offers allow once, deny once or
  allow all tools for this chat.
- `fetch_url` asks once per origin: scheme, host and port, so `https://example.com`
  does not cover `http://example.com` or `https://example.com:8443`. It fetches only
  `http`/`https` URLs, follows up to five redirects (a redirect to another origin asks
  again), and refuses hosts that are or resolve to a loopback, private, link-local or
  otherwise internal address (IPv6 forms that embed an IPv4 address, such as NAT64
  `64:ff9b::/96` or 6to4, count as that IPv4 address, and local-use NAT64 `64:ff9b:1::/48`
  always counts as internal) unless you approve that origin in a dialog that says so.
  Site-specific NAT64 prefixes are not recognised.

**s** and **a** grant only the scope the dialog names: a directory and everything
below it, for that one read tool (the file's directory for `read_file`), or one exact
origin for `fetch_url`, or one exact command in one working directory for
`shell_execute`. **a** saves the grant in `allowed_tools`; bare tool names there
are ignored. Shell grants apply with both local and remote endpoints, so the output
of an approved command may be sent to a remote model. An approved command can still
behave differently if files or programs it uses change (for example, `make test`).

For trusted projects, you can grant groups of exact commands in your Drove
config. Use the resolved working directory as the key. These grants apply
only to local endpoints in that exact directory.

```toml
[chat_command_groups]
"/home/me/project" = ["git", "ruff"]
```

- `git` allows `git status` with or without `--short`, plus `git diff` alone
  or with one of `--stat`, `--check`, `--cached`, or `--staged`.
- `ruff` allows `ruff check` and `ruff format --check`, optionally followed by `.`.
- `pytest` separately enables `pytest` and `python -m pytest`, with or without
  `-q`. Only enable this for trusted code. Tests run with your permissions.

Other arguments and shell operators still require approval. Git and Ruff
can use project configuration, including external commands or fixes.

**`--accept-edits` auto-approves workspace file edits on a local endpoint.** With it,
`write_file` and `edit_file` calls whose resolved target stays inside the working
directory run without asking, while writes outside the working directory, shell
commands, remote endpoints and URL fetches continue to prompt as usual. Use `/plan on`
(or `--plan`) to enter read-only planning mode, where `write_file`, `edit_file`,
`shell_execute` and stopping background tasks are blocked while `read_file`, `search_files`, `list_files`,
`explore_codebase` and `todo_write` remain available; `/plan` opens the full current
plan and `/plan off` returns to normal tool permissions.

**`chat_permissions = "allow-all"` makes Allow all the default.** Set it once to start
every interactive conversation, including after `/new`, a model switch or loading a
session, without approval prompts:

```bash
drove config chat_permissions allow-all   # `ask` restores the prompts
```

The model can then do everything described for `--dangerously-skip-permissions` below,
in every directory you open and on remote endpoints too. Unlike the flag, `/permissions`
can turn it off for the open conversation, and plan mode still blocks edits and shell
commands. `drove chat -p` and `drove acp` ignore the setting and still need the flag.

**`--dangerously-skip-permissions` skips every approval prompt above.** With it, the
model can run shell commands, write or overwrite files, read outside the working
directory and fetch HTTP(S) URLs, internal addresses included, without asking.
Execution checks still apply: recursive reads stay within the approved scope,
invalid paths and URLs still fail, and tool output is still capped. With
`--endpoint` or a remote `--host`, whatever those tools read or print is sent to that
server. Use it only in a disposable sandbox (a container, a VM or a scratch
directory). It lasts for that run only: it still holds after `/new`, a model switch or
loading a session, it saves nothing to `allowed_tools`, and the chat header shows
**⚠ permissions off** (shortened to **UNSAFE** in narrow terminals) for as long as
it is on. Start `drove chat` without the flag to be asked again.

Tool results are capped at 20 KiB. Long shell output keeps the beginning and
end of each stream so the model can see final errors. Truncated shell results
include a private temporary log path for the interleaved output. Logs can
contain secrets. Remove them when finished. Output beyond 64 MiB per command
is omitted from the log and the path is labelled partial. Reading a log
outside the workspace requires the usual read approval.

`read_file` returns up to 200 numbered lines by default and accepts inclusive,
1-based `start_line` and `end_line` ranges. It reports the file's line count
even for empty files and reads that reach the end. A trailing `+` marks a
lower bound when the scan reaches 100,000 additional lines. Omit the line
numbers and count footer from `edit_file` replacements.
If a file changes after the last read or edit in the session, read it again
before retrying a refused edit. Both edit tools check Python, JSON and TOML
syntax. When the model tries to finish, Drove checks edited files again.
It sends at most one follow-up per turn, prioritizing syntax errors. If edits
have no subsequent recognized check, it asks the model to run a focused check
or explain what remains unverified. If the last check covering those edits failed or
was inconclusive, it asks the model to diagnose it or report what is unresolved.
A check started in the background counts when the model reads its result with
`check_background_task`, and only if no edits were detected after it started. A pass does
not make up for another check that failed in the meantime. Until its result is read, the
follow-up names the task. Checks started with `--watch` never end, so they do not count.
Checks in a turn without detected edits send no reminder.
This reminder does not grant permission to execute commands.
If the model tries to finish without having looked at a command that moved to the background,
it is first asked, once per turn, to wait for that command, stop it or say what is unfinished.
`drove chat -p` also asks when the model only saw it still running, because the run stops it.
The follow-up above can still come after that.

With snapshots enabled, the TUI, ACP and headless chat also compare file
metadata before and after foreground shell commands to detect edits. This uses
the snapshot file selection rules and creates no extra undo commits. A command that moved
to the background is compared again when the model reads its result in the same turn.
Changes made after that turn, or by other background jobs, can go undetected. Test command
recognition is heuristic, so custom checks may still trigger a reminder.

Set `chat_ruff_check = true` to include Ruff diagnostics for Python when Ruff is on PATH. `search_files`
supports regex matches with surrounding lines and respects Git ignore rules.
For batches of files, Drove can use ripgrep (`rg`) to find candidates. Python
handles unsupported patterns and formats the matches.

Shell commands run with `bash -c`, or `/bin/sh -c` where bash is not installed. In bash,
`echo` prints escapes such as `\t` as written; `echo -e` and `printf` interpret them.
Their timeouts are 1–600 seconds (default 30). A command runs in its own session, and
anything still running in it when the command ends is killed. A command that times out or
is stopped first gets SIGTERM and up to two seconds to clean up, so that a client such as
`docker run --rm` can stop its container. A daemon that left the session, and whose parent
has exited, is not reached. A command that times out reports the process that
was still running, how long ago it last printed something, and the output so far. In the
command line of that process, values of environment variables that look like secrets are
replaced by the names of the variables. The output is not filtered.

Use `"background": true` for long-running jobs, which get 1–3600 seconds (default 600). At
most four background tasks run at once. A foreground command with a timeout above 60 seconds
moves to the background if it is still running after 60 seconds: the model gets a task ID
and the latest output, and the timeout stays the same. In the terminal chat, the approval
prompt says so next to the timeout. When all four slots are in use, the command stays in
the foreground instead.

`check_background_task` shows a running task's latest output, and with `"wait": 300` it
returns as soon as the task ends or after that many seconds (up to 600). With `"stop": true`
it ends a task that the same chat started, without asking you. The newest 64 results stay
available to it for an hour. Esc kills the tasks the current turn started, except one the
model is waiting for. Pressing Esc twice quickly and quitting the chat kill every running
background task, and `drove chat -p` kills those of its own run when it ends.
`check_background_task` then reports a task as `stopped`, with the output it printed so far.
Stopping kills a running foreground shell command too, and its entry shows **stopped**.
Any other tool that has already started cannot be undone: stopping shows a waiting
status, retains its actual result, and prevents any remaining calls or follow-up model
request. New turns, session changes, and an explicit quit wait until that tool finishes. Closing the client
stream does not guarantee that a remote backend immediately stops computation.

Use `/save` to save a partial reply without stopping it. `/new`, `/clear`, `/fork`,
and opening a conversation from `/sessions` require the current reply (and any running
tool) to finish or stop. Queued messages left behind by a new or opened conversation
return to the composer.

To send text beginning with `/`, add an extra leading slash: `//tmp/example`
sends `/tmp/example`, and `//new implementation plan` sends `/new implementation
plan` as a message. Unknown commands and invalid command arguments leave your
draft in the composer and show how to correct it. Commands other than `/theme`,
`/tips`, `/pane`, `/plan`, `/compact`, `/autocompact`, `/effort`, `/thinking`, `/undo`, `/diff`, `/rename`, `/export` and
`/image` take no arguments; `/new implementation plan` is rejected without changing
the conversation.

### Undo file changes: /undo and /diff

Before each message you send, `drove chat` snapshots the files in its working
directory, so you can take back what the model's `write_file`, `edit_file` and
`shell_execute` calls changed:

- `/undo` restores the files to how they were before your last message, rewinds
  the conversation to before that message, and puts the message back in the
  composer to edit or resend (with its images, but without any shared `!` command
  output). Files changed or deleted since are restored; files
  created since are removed. Run it again to go back another turn, or use
  `/undo N` to rewind the last N messages at once. It is refused while a reply
  or tool is running; queued follow-ups are kept.
- `/diff` shows what changed in the working directory since your last message;
  `/diff all` shows everything since the conversation's first snapshot.
- `/info` shows whether snapshots are on.

Snapshots are commits in a private git repository under `snapshots_dir`
(default `~/.local/share/drove/snapshots`), one per working directory. drove
never touches your own repository: its HEAD, index, branches and stash stay as
they were. Inside a git repository, your `.gitignore` rules apply; elsewhere,
any `.gitignore` files in the directory do. Files over 1 MB, regenerable
folders (`node_modules`, `.venv`, `venv`, `__pycache__`, `.mypy_cache`,
`.pytest_cache`, `.ruff_cache`), nested repositories and anything ignored are not
snapshotted, and `/undo` never writes or deletes them. Snapshots are skipped in
directories with more than 50,000 files.

Snapshots are **off** when the chat starts in your home directory or the
filesystem root, when git is not installed, or with `snapshots = false` in the
config; `/undo` then only rewinds the conversation and says why files were not
changed. Snapshot ids are stored in the session, so `/undo` keeps working after
`--resume` or `/sessions` in the same directory; conversations saved before this
feature (or in another directory) rewind the conversation only.

What `/undo` cannot reverse: anything outside the working directory (including
files a shell command wrote elsewhere), skipped files (ignored, large or
regenerable), network effects (requests sent, `git push`, deployments, package
uploads), changes to your git repository's history or index made by commands
such as `git commit`, ignore rules outside the directory (a parent `.gitignore`
or `.git/info/exclude` changed during the turn), and running processes. The snapshot store is never pruned
automatically; delete `snapshots_dir` to reclaim space.

### File mentions and shell commands

Type `@` at the start of the draft or after a space to pick a file from the
working directory. The list narrows as you type (file-name matches first, then
path matches, then scattered letters); **↑/↓** move, **Tab** or **Enter** insert
the highlighted file's relative path in place of `@query`, and **Esc** closes
the list. Only the path is inserted, not the file's content: the model opens it
with `read_file` when it needs it, which keeps the context small. Inside a git
repository the list follows git (tracked files plus untracked ones that
`.gitignore` does not exclude); elsewhere it walks the directory, skipping hidden
entries and dependency, cache and build directories (`node_modules`, `venv`,
`__pycache__`, `build`, `dist`, `target`). It offers at most 5,000 files.

Start a message with `!` to run the rest as a shell command, such as
`!git status` or `!make test`. It runs at once, without an approval prompt, with
**your** permissions: `bash -c` in the chat's working directory, or `/bin/sh -c`
where bash is not installed (the shell tool's runner, not your login shell, so your
aliases and zsh or fish syntax are unavailable), with stdin read from `/dev/null`. The transcript shows the command
and its output as it arrives, with colors and other terminal escape sequences
removed; **Esc** stops it and kills everything it started.
It is stopped after 600 seconds. The command line, its exit status and its
output (stdout and stderr interleaved, capped at 19 KiB per command and 20 KiB
together) are added in front of your **next message**, not sent on their own;
the status row counts outputs waiting to go. Failed and timed-out commands are
shared too; a command you stop with Esc is not. `/new`, `/clear`, a new-chat
model switch and loading another conversation discard outputs not yet sent.

- `!!cmd` runs the command and only shows its output: nothing is sent to the
  model, so messages you send meanwhile do not wait for it. While a reply runs
  beside it, Esc stops the reply first and the command next.
- `\!` sends a literal leading `!`: `\!important` sends `!important`.
- Commands cannot start while a reply is generating, and one runs at a time.
  Messages you send while a `!cmd` runs are queued until it finishes, so they
  carry its output; stopping the command pauses them, like stopping a reply.
  `/new`, `/clear`, `/undo`, a new-chat model switch and opening another
  conversation wait for any running command.

Shared output becomes part of the conversation: it is saved in the session (a
resumed conversation shows it in that message) and sent to the chat endpoint,
which may be a remote server. Use `!!` for output you do not want to leave your
machine.

### Images

Attach an image with `/image PATH` (quote paths with spaces, or pass several), or
paste or drop the image file onto the composer: terminals paste dropped files as
paths, and a paste naming only existing image files attaches them instead of
inserting text. Each attachment appears as a one-row chip above the composer;
click it, or focus it with Tab and press Delete, to remove it, and use
`/image clear` to remove them all. `/image` alone lists attachments. The next
message you send carries them as OpenAI `image_url` content parts; an image can
be sent without text.

PNG, JPEG, GIF and WebP files up to 10 MB are accepted, recognised by their
content rather than their name. Missing files, other formats and larger files
are rejected with the reason. Pasting image data from the clipboard is not
supported; save it to a file first.

When the endpoint's model list shows the active model without the `vision`
capability, chat does not send images to it: attaching shows a note, and
sending keeps your draft and the image chips in the composer with a note naming
the model. Switch to a vision model with `/model`, or remove the images with
`/image clear` and send the text. A queued message with images is checked again
when its turn comes; if the model lacks vision by then, the queue pauses with a
note instead of sending it. When capabilities are unknown (the model list is
unreachable, the model is not listed, or no capabilities are reported), images
are sent without a note.

Saved sessions keep images as files in a `<session-id>.assets/` directory beside
the session file, never as base64 inside it. Resuming shows each image as
`[image: name.png]` and sends it again with the conversation. Switching models
moves the images with the session, and deleting a session deletes them.

## Tool progress and recovery

During a user turn, Drove remembers file reads across automatic compaction and
shell commands. Each read still checks permissions and runs again. Drove keeps
the full result in the session. Prompts and summaries can shorten a large
repeat only when an earlier read of the same path, line range and numbering
mode returned the same text and is still visible. If that copy disappears,
the next matching read supplies the text again.

Eight unchanged reads in the last 20 tool calls trigger a reminder. At 12,
the model gets a recovery checkpoint with recent file ranges and the window
resets. Each model response can trigger at most one checkpoint, even when it
requests many reads. A successful file edit or write, or 20 calls without
duplicate reads, resets the stall count even within that response.
The third stalled response pauses the turn. Chat holds any queued messages
until you select **▸ resume queued**. The next turn starts with a fresh window.

Saved messages include local `progress` data, which is never sent to a model.
[Session audit](#session-audit) describes the times and costs in it. In
tool-using turns, assistant messages also hold call, duplicate and recovery
counts, which are cumulative within the turn, and the batch size of each
response. The latest recognized check can be
`not_run`, `unverified`, `passed`, `failed` or `inconclusive`. Drove reports
timeouts, pipelines and compound shell commands as `inconclusive` because
the final status may come from a different command. Commands joined only by
`&&` count as `passed` when they all succeed and `inconclusive` otherwise.
Run the check on its own to record its exit status. A passing check alone does not establish that the
user's task succeeded.

To examine historical sessions from the source checkout, run
`uv run python scripts/replay_progress.py path/to/session.json`. The script
reads archived outputs and reports the first checkpoint without executing
commands. Results are matched within each assistant response. Replay counts
missing or ambiguous results and calls without run metadata under `missing`.
This includes older sessions where different compactions archived the same
call ID without an output fingerprint. Use full-output traces for comparisons
because older sessions may contain abbreviated results. Replay cannot predict
how a live model will respond.

### When the model stops during a reply

If the model's process dies before a reply is complete, usually because the system ran
out of memory, or if the connection drops, chat removes the partial reply, says so in a
note, and sends the same messages again. The server starts the model again for that
request. No tool that the partial reply asked for has run. If the server itself is
restarting, chat tries to reach it for up to a minute. Esc stops the wait.

This happens once per request, and only if the conversation had no other such failure in
the last 10 minutes. A model that keeps running out of memory therefore ends in an error; see
[When a model runs out of memory](./operations.md#when-a-model-runs-out-of-memory).
Summaries and `explore_codebase` subagents are sent again in the same way and count toward
the same limit. Generated titles are not. An error from a server that is up, or a timeout,
does not lead to a resend.

[Headless chat](#headless-chat) and the [ACP agent](#acp-agent) do the same. An ACP client
cannot remove text it has already received, so there the note says that the reply starts
over.

## Session audit

`drove sessions audit` shows where the time of your latest saved chats went. Pass a
session id (or a unique prefix) for the full report of one chat:

```bash
drove sessions audit                      # the 10 latest sessions
drove sessions audit 20261209-101500
drove sessions audit --last 50 --json     # exact values, one object per session
```

The report splits the time you waited into parts that add up:

| Part | What it is |
| --- | --- |
| Generation, prompt processing | As timed by llama-server |
| Waiting | From sending a request to the start of the reply, without prompt processing: a busy slot, loading the model, restoring its prompt cache |
| Requests without a breakdown | Whole requests to anything but `llama-server`, such as MLX models and remote endpoints, or that were stopped before it reported its times |
| Approvals | From showing a permission question to your answer |
| Tools | Tool calls, including the model requests that `explore_codebase` makes. Calls that ran at the same time count once |
| Sleeps in shell commands | `sleep N` written out in a foreground command, up to the time that command took. A sleep inside a loop counts once |
| Commands killed at their timeout | Foreground commands, without their sleeps |
| Other | The rest of each turn: summaries during it, failed requests, file snapshots |

Summaries made between turns, such as by `/compact`, are in none of the parts.

It also counts prompt tokens processed and reused from the cache, and how each turn
ended: `answered`, `stopped` (by you), `error` with its kind (such as `backend_died`,
`overflow`, `connection`, `timeout`, `http_503` or `max_tokens`), `paused` after repeated
unchanged reads, `empty`, or `unfinished` when drove was killed or is still working on it.

The command only reads sessions and never prints their messages. Sessions saved by older
versions lack some of these values: the report then says `not recorded` (`null` in JSON)
instead of guessing, and `≥` marks a lower bound.

The values are saved in the session file as `progress` and `tool_runs`:

- **Assistant messages, `progress`:** `request_ms`; `prompt_tokens` and
  `completion_tokens` when the endpoint reports usage; and from llama-server,
  `prompt_n` (tokens processed), `cache_n` (tokens reused), `prompt_ms`,
  `predicted_n`, `predicted_ms` and `wait_ms`.
- **Assistant messages, `tool_runs`:** `start`, `end` and `duration_ms` of each call, and
  `approval_ms` if it asked for permission, which `duration_ms` leaves out. A command that
  runs in the background has `launch_ms`, the time the chat waited for the call itself.
- **User messages, `progress`:** `outcome`, `error` and `turn_ms` of the turn they started.

## Compacting the context

The whole conversation is sent with every request, so a long chat, and tool output
in particular, eventually fills the model's context. Two commands shrink it without
starting over:

- **`/compact`** asks the current model to summarise the whole conversation, then
  sends that summary in place of it, appended to the system prompt; the conversation
  carries on from the summary. Only the system prompt is sent verbatim. A note in the transcript says
  how many messages were compacted and, when the last reply reported token usage, an
  estimate of the tokens saved (that usage scaled by the share of the request text
  removed; until the next reply reports real counts, the meter shows the remaining
  use as a `~` estimate). Compacting again replaces the summary with a new one
  that covers it. The summary keeps refusals and blocks that trying again cannot
  change, quoted under a **Blocked** heading.

  A model on this computer is asked at the end of the conversation itself, with the same
  tools and reasoning settings, because the server then only has to process the request
  for the summary and not the whole conversation again. It cannot run a tool there. The
  reply is limited to about 7,000 tokens. With `llama-server`, up to 4,000 of them can be
  reasoning. If less than
  about 5,000 tokens are free, the context length is unknown, or that request fails, is
  cut off or answers with a tool call, chat sends a separate request instead. That one,
  which other endpoints always get, has no tool definitions and clips long tool output
  and arguments, so it fits even when the context is nearly full.
- **`/compact tools`** keeps every message but replaces the output of all except the
  two most recent tool results with a short placeholder. The reasoning before the last
  replaced result is no longer sent either. It makes no model request,
  and it also helps inside a single long turn.

Nothing is lost on disk: the saved session keeps every compacted message, in order,
under `compactions`, and the conversation picker still shows its original title and
message count. The transcript keeps showing the earlier messages until the
conversation is reloaded, when a note marks where the summary begins. While a summary
is being written the activity row shows **Compacting…**; new messages queue, and Esc
stops it and leaves the conversation unchanged. `/compact` requires the current
reply to finish or stop. A failed or empty summary leaves the conversation unchanged
and pauses queued messages.

By default, at 80% context use, chat tries to replace older bulky tool results
with short descriptions. It keeps the latest six results intact and archives
the originals in the session. Tool calls before the newest replaced result are then
sent with long arguments cut short and, to a model on this computer, without their
reasoning; the session and the transcript keep them whole. A local model has to process the prompt again after this,
so chat only does it when it frees at least 15% of the context. If that is not
possible, or the estimated context would still reach 85%, chat requests a summary
at 85% instead. A lower custom summary threshold also moves
the first masking attempt down to that threshold. `/autocompact off` disables it, `/autocompact on` turns it back on,
`/autocompact 0.8` or `/autocompact 80%` turns it on at that threshold (as does
`/autocompact on 75%`), and `/autocompact` with no arguments shows the current setting.
The choice is saved to `tui_auto_compact` (default `true`) and
`tui_auto_compact_threshold` (default `0.85`) in [Configuration](configuration.md), so it
applies to every later chat session and to `drove chat -p` (unless a
`DROVE_TUI_AUTO_COMPACT` or `DROVE_TUI_AUTO_COMPACT_THRESHOLD` environment variable
overrides it); to change it outside a chat, run `drove config tui_auto_compact false`. It is
checked during and after replies.

- **During a reply**, after each round of tool calls: when the last reported usage plus
  an estimate of the new tool output (about four characters per token) reaches that
  fraction of the model's context length, chat summarises everything except the latest
  tool call and its results, then continues the reply. Your message for this turn is
  repeated after the summary, so the model keeps the task in view, and the latest tool
  results stay verbatim. It is skipped when the summary would replace less than a quarter
  of the conversation's text. If the summary fails or comes back empty, the reply carries
  on uncompacted and auto-compaction stays off until the reply ends. Esc during the
  summary stops the reply.
- **After a reply** that still exceeds the threshold after masking, chat runs `/compact`
  before sending any queued message.
- **When the endpoint rejects a request as longer than the context**, chat summarises
  everything up to your message for this turn, including the latest tool results, and
  sends the request once more. If that cannot help (nothing to summarise, a failed
  summary, or the resend is rejected too), the reply fails with the endpoint's error.

The threshold checks need an endpoint that reports both token usage and the context
length; otherwise they do nothing. The same setting applies to
[headless chat](#headless-chat), which compacts during its run in the same way.

A model on this computer keeps getting its reasoning from earlier turns until older tool
output is replaced or the conversation is summarised. Removing it as soon as you send a
new message would save some context, but the server would have to process the previous
turn again before it could answer. Other endpoints get the reasoning of the current turn
only.

This depends on the model's chat template. Some, such as those of Qwen3 and Qwen3.5, leave
out all reasoning before your newest message. With these models the server processes the
last turn again, for a new message and for a summary.

`/undo` reaches messages a summary replaced: undoing one undoes the compactions made
since it, newest first, so the conversation and its saved session return to how they
were just before that message, with files restored as usual.

## Headless chat

`drove chat -p TASK` runs one task with the chat's tools and no interface, for
scripts, git hooks and CI. The final assistant reply is printed on stdout; progress
(each tool call and its outcome), denials and errors go to stderr, so
`drove chat MODEL -p "say hi" > reply.txt` captures only the reply.

```bash
drove chat MODEL -p "Summarize README.md in three bullets"
git diff | drove chat MODEL -p -            # read the task from stdin
drove chat MODEL -r -p "Now write the tests" # continue the latest session
drove chat MODEL -p "List the TODOs" --json | jq -c 'select(.type == "result")'
```

- **Model:** pass `MODEL` or set `default_model`. Headless mode never opens the
  model picker or the TUI.
- **Task:** `-p -` reads the whole of stdin as the task; stdin is read only then.
- **Sessions:** every run is saved as a normal chat session, so `/sessions` in the
  TUI shows it. `-r -p TASK` sends TASK as the next message of the latest session for
  that model and endpoint (the same session `drove chat MODEL -r` would open),
  `-r ID -p TASK` continues the saved session matching `ID` (or a unique prefix) with
  its saved model, and `-c -p TASK` continues the latest session started in this directory.
  `-s` sets the system prompt of a new session, as in the TUI.
- **Permissions:** nobody can answer an approval prompt, so a tool call that would
  ask (see [Chat controls](#chat-controls)) is denied: the model receives a denial
  result and can carry on, and stderr says `drove: denied TOOL ...`. A call runs only
  if it needs no approval (for example, reads in the working directory with a local
  endpoint), a saved `allowed_tools` grant covers it, or
  `--dangerously-skip-permissions` is set. That means, without the flag:
  `write_file` and `edit_file` require `--accept-edits` and a local endpoint
  for writes inside the workspace. Other writes are denied. `shell_execute` runs
  only commands saved with **a** for the exact command and working directory, and
  every read is denied with a remote endpoint. A `fetch_url` redirect to an origin
  without a grant is refused the same way.
- **`--json`:** stdout carries one JSON object per line, flushed as it happens, and
  nothing else. The first event is `{"type": "session", "schema": 1, ...}` with
  `session_id`, `model`, `endpoint`, `cwd`, `resumed` and `skip_permissions`. Then
  come `text` and `thinking` events (`delta`), `tool_start` (`id`, `name`,
  `arguments`), `tool_end` (`id`, `name`, `status`: `done`, `failed` or `denied`),
  `compaction` (`messages`: how many messages a summary replaced; see
  [auto-compaction](#compacting-the-context), which `-p` follows too), `resend`
  (`reason`, and `discard`: whether the `text` and `thinking` events of the current
  model request are void; see
  [When the model stops during a reply](#when-the-model-stops-during-a-reply)), and `usage`
  (token counts per model request, when the endpoint reports them). The
  last event is always `result`: `status` (`success`, `error` or `interrupted`),
  `reply`, `session_id`, total `usage`, `error` and `exit_code`. `schema` changes only
  when an existing field changes meaning; new event types and fields may be added.
  Denials and errors are also written to stderr.
- **Logging:** httpx request lines are kept off stderr unless `drove -v` is set.

Background commands belong to one run. Before it returns, `drove chat -p` stops those it
started that are still running and waits until they are gone, however the run ends;
stderr says how many there were. Commands of other runs are left alone, even when both
continue the same session.

Exit codes: `0` the task finished (even if some tool calls were denied), `1` the run
failed (including a pause for repeated unchanged reads, reported as JSON status `error`), `2` it
could not start (no model, an empty task, `--json` without `-p`, `-r` or `-c` with no
saved session, or invalid options), `130` interrupted with Ctrl+C, `143` or `129` ended by
SIGTERM or SIGHUP, which work the same way. A tool that has already
started cannot be undone: Ctrl+C kills a running shell command and any background tasks,
waits for any other tool to finish (stderr says so), keeps its real result, and runs no
further calls or model requests. An interrupted or failed
run still saves what it has, with every tool call given a result, so `-r` can
continue it.

### Coding benchmark

From a source checkout with a running local server, run
`uv run python scripts/bench_chat.py MODEL`. Each task starts with a fresh
temporary directory. The two built-in checks compare Python syntax trees
without executing generated code. Each JSON line reports the outcome, tool
calls and endpoint-reported token usage. A failed check exits nonzero.

`--case NAME` selects other cases and can be given more than once. `--repeat N`
runs each case N times. With `--seed S`, the first round uses seed S and each
later round one more. To compare two versions of drove, check the older one out next
to this one and run the script of the newer checkout with both. The lines do not say
which version they are from, so save them to separate files. The older version must be
v0.55.0 or later. Versions without `drove sessions audit` do not report processed and
reused tokens, so those costs are `null` for them:

```bash
git worktree add ../drove-before v0.55.3
uv run --project ../drove-before python scripts/bench_chat.py MODEL \
  --case slow-build --case timeout --repeat 5 --seed 41 --cache-state warm > before.jsonl
uv run python scripts/bench_chat.py MODEL \
  --case slow-build --case timeout --repeat 5 --seed 41 --cache-state warm > after.jsonl
uv run python scripts/bench_chat.py --summarize before.jsonl
uv run python scripts/bench_chat.py --summarize after.jsonl
```

| Cases | Commands |
| --- | --- |
| `inclusive-limit`, `rename-helper` (default) | No shell |
| `short-fix`, `slow-build`, `timeout`, `large-log`, `log-tail`, `alternating-failures`, `long-progress` | Simulated, nothing is executed |
| `slow-failure`, `server-probe`, `two-jobs` | Really run, need `--allow-shell` |

The last three show how the model handles slow commands:

- `slow-failure`: a build that takes 75 seconds, then fails on a setting the
  model has to fix.
- `server-probe`: a server that never exits, which the model has to start and
  request a page from.
- `two-jobs`: two independent jobs of 40 seconds each, which can run at once.

With `--allow-shell`, these cases run every command the model writes, as you and
without asking. They start in a temporary directory, but nothing keeps a command
inside it. Each run may take 15 minutes. Afterwards the runner stops the
background jobs. On Linux it also kills processes that the model detached, and
reports their number as `left_running`.

Each line reports these costs:

| Field | Meaning |
| --- | --- |
| `outcome`, `passed` | How the run ended, and whether the task was solved |
| `wall_ms` | Real time |
| `elapsed_ms` | Real time plus the waits of simulated commands (`simulated_wait_ms`) |
| `requests`, `usage` | Model requests and their tokens. `processed_tokens` and `reused_tokens` split the prompts by what the server had cached |
| `sleep_ms` | Time in `sleep N` commands in the foreground. A sleep inside a loop counts once, so compare `tool_ms` too |
| `detached_launches` | Commands using `nohup`, `setsid` or `&` |
| `timeout_kills` | Commands killed at their time limit |
| `waited_checks` | Checks of a background job in which the model asked to wait |
| `quick_polls` | Checks that returned within a second while the job still ran. Each costs a model request |
| `repeat_polls` | Checks of a job already reported as ended |
| `job_end_to_request_ms` | For each background job that ended, the time until the next model request |
| `verified_ms`, `calls_after_verification` | When the work was first correct, and tool calls made after that |

`--summarize` groups lines by model, cache label and case. Its median and slowest
times cover solved runs. Its costs per solve include the failed runs, and are
`null` without a solve or when a request did not report its tokens. The cache
label is only a note of the state you observed. The runner does not warm or reset
the server.

For SWE-bench Lite, supply `--instances cases.jsonl --snapshots DIR`.
Each line needs `instance_id` and `problem_statement`. Put clean source trees
at the corresponding base commits in `DIR/INSTANCE_ID`, without symlinks.
The runner copies each tree, allows local file edits and produces UTF-8
unified diffs in `model_patch`. Use the SWE-bench evaluator to score those
predictions. Generating a patch alone does not establish a pass.
The default per-task timeout is 300 seconds, or 900 for the cases that run real
commands. Set `--timeout SECONDS` for slower models. SWE-bench tasks have no shell.
Set `--context-length TOKENS` to match a fixed server context window. Automatic
compaction is enabled. Results list compaction events and include usage
reported for summary requests.

To score predictions, use complete SWE-bench Lite instance records including
the test patch and grading fields. The scorer uses Docker and the official
SWE-bench harness. Run it on a machine prepared for executing untrusted code.

```bash
uv run python scripts/bench_chat.py MODEL --instances cases.jsonl --snapshots DIR > predictions.jsonl
uv run --script scripts/score_chat.py cases.jsonl predictions.jsonl evaluation
```

Use a new output directory for each run. `evaluation/scores.json` pairs test
outcomes with usage and call counts. Empty patches, infrastructure errors and
failed tests are reported separately. Any unsolved task exits nonzero.

## Chat presentation and copying

Assistant replies render Markdown headings, lists and highlighted code blocks while
streaming and when a saved session is resumed. User messages, reasoning, errors and
system notes remain literal text. Links are displayed without opening a browser.
Expanded tool calls highlight `edit_file`/`write_file` diffs (green `+` and red `-`
markers, code colored by the file's language), numbered `read_file` results and the
`$ command` of shell calls; other tool output stays literal.

Tab to a message, then press **Ctrl+Y** to copy its original text (including Markdown
source), or **Ctrl+B** to choose a code block with the arrow keys and Enter. The code
picker copies the current block without its fences, preserving code whitespace;
Esc closes the picker. These keys apply only while a message is focused. Return to
the input with Tab, or click anywhere outside a button or dialog, to continue typing.
Clicking a message never moves focus off the input, so mouse text selection and
scrolling leave your draft ready to type into. Releasing a non-empty mouse selection
in any read-only view — the transcript, inline tool-approval prompts and diffs, `/diff`
and `info` dialogs, and welcome or status text, including drags that extend past the
transcript — automatically copies the selected rendered text without a notification.
Double- and triple-click selections also copy the highlighted read-only text. Plain
clicks and selections inside editable inputs (the composer and search or form fields)
do not automatically copy, so selecting draft text to replace it preserves your
clipboard.

**Ctrl+F** opens a one-row find bar above the activity row. Typing searches the
conversation case-insensitively — your messages, replies, reasoning, notes and errors,
and each tool call's name, arguments, diff and result — and jumps to the newest match.
Each matching part (a message's text, its reasoning, or one tool call) counts once,
and the counter shows `i/n` in conversation order, or **no matches**. **Enter** or
**F3** moves to the next older match and **Shift+Enter** or **Shift+F3** to the next
newer one, wrapping at either end; Shift+Enter needs a terminal that reports it, so
Shift+F3 is the portable choice. The view scrolls to the match and tints its message;
folded reasoning or tool output containing the match is unfolded and stays open. **Esc**
closes the bar and returns focus to the input with your draft intact — while a reply
is streaming, that first Esc only closes find, and the next one stops the reply. Esc
closes an open bar even after a click or Tab has moved focus back to the input.
Ctrl+F again keeps the last query, selected so typing replaces it.

**Alt+↑** and **Alt+↓** scroll the previous or next message you sent to the top of
the view, relative to what is currently shown; Alt+↓ past your last message returns
to the newest content. They work from the input without moving focus, so plain ↑/↓
still move the cursor in a multi-line draft.

Copying sends an OSC52 clipboard request to the terminal (serving SSH and browser
terminals) and also writes to the first available native clipboard utility (`pbcopy`
on macOS; `wl-copy`, `xclip`, `xsel`, or `clip.exe` on Linux), so local terminals and
multiplexers that ignore OSC52 writes still update the system clipboard. For explicit
copy actions, the confirmation means the copy was dispatched, not that a remote
terminal clipboard was verified.

Connection errors suggest `drove server status` and `drove serve`. Proxy errors show
the returned message and an appropriate next step instead of a raw JSON response.
When the endpoint reports `timings` (such as `llama-server` or the MLX worker) or
completion token usage, the side pane and Info show generation speed in **tok/s**.
Info also shows reported prompt processing speed for replies without tool calls.
After a tool call, the final request's prompt is mostly cached. If generation
speed is unavailable, **chunks/s received** counts streamed text and reasoning
events per second for that request only, excluding tool waits.

`/theme` opens a theme list beside the chat. Use ↑/↓ to preview a theme, Enter
to save it or Esc to restore the previous one. `/theme NAME` applies immediately.
The default `drove` theme uses a dark slate background with mint token totals,
blue generation speed and amber context warnings. If you have a saved theme,
use `/theme drove` to switch to the default. The saved theme also applies to
the model and download pickers and the observer. If Drove cannot save the
setting, it warns you and keeps the theme for the current session.

## Config management

```bash
drove config
drove config idle_timeout_seconds
drove config idle_timeout_seconds 3600
drove config llama_server.n_gpu_layers -1
```

Setting a value writes only that key to the config file; `DROVE_*` overrides
are never saved. It also works when the file holds an invalid value, so it can
repair one; a file with broken TOML syntax is refused unchanged. See [Sources and precedence](configuration.md#sources-and-precedence).

Boolean settings accept `true`/`false`, `yes`/`no`, `on`/`off`, and `1`/`0`,
ignoring case and surrounding whitespace. Other values are rejected without
changing the file.

## Models management

```bash
drove models --help
drove models list
drove models download <repo>
drove models delete <name>
drove models info <name>
drove models config <name>
```

The `CAPABILITY` column in `drove models list` shows model capabilities:
`vision` (multimodal projection), `stt` (speech-to-text), and `tts` (text-to-speech).

The command collects visible models and incomplete downloads in a single
scan. Listing models requires no Go toolchain.

### Download progress and recovery

Printed retry, resume, and repair inspection commands preserve the effective
`--config` path so recovery uses the same model directory.

Downloads show one overall byte progress display with the active file, transfer
speed and estimated time remaining. Existing complete files are **skipped**;
a transport-reported saved offset is **resumed**. A short final file is marked
**retrying**, because it may need downloading again. Speed counts newly transferred
bytes, excluding existing files and resume offsets. Rate and ETA remain unknown
until transfer samples are available. Redirected output uses bounded plain lines
instead of animated progress bars.

Ctrl+C exits with status 130 and prints a quoted resume command that preserves the
selected quantization, custom name and explicit TTS engine. For an ONNX all-variants
or GGUF all-variants selection, it asks you to choose all variants again (`--yes`
selects only the default ONNX variant and asks for `:QUANT` on a multi-quant GGUF
repository). Transfer errors identify
the failed file and exit with status 1. Completed files and Hugging Face's partial
cache are kept: repeat the printed command to skip complete files and reuse cached
partial data where supported. A changed remote file or transport may still require
retransmission. Configuration errors are reported separately from transfer errors.
Their printed retry includes `--repair-config`: it reuses complete payloads, retries
download metadata, and fills missing inferred settings without replacing customized
values. Ordinary already-complete downloads remain read-only. You can inspect the
result with `drove models config <name>`.

The completion report shows the model name, location, actual directory size,
automatic projector/ASR/TTS settings and a next command. Text models suggest
`drove chat <name>`; speech models suggest inspecting their settings and starting
`drove serve` for audio API requests. An already-complete model shows the same useful
summary without downloading again.

For multi-variant downloads, use ↑/↓ and Enter to select a quantization, or
Esc/Ctrl+C to cancel. The picker shows sizes, local status and advisory RAM
estimates. `:QUANT` bypasses it for scripts; `--yes` alone stops with a request for
`:QUANT` when a GGUF repository has several quantizations. Repositories without GGUF
or ONNX weights are refused (drove does not convert models). See
[Choosing a download variant](./models.md#choosing-a-download-variant) for the
memory estimate and download-all behavior.

Before deleting a model, drove lists the files and sidecar configuration it will
remove, their count, and estimated reclaimed space. It checks the configured
server and warns if the model is loaded, including active requests when known.
An unreachable or invalid status response is shown as unknown; offline deletion
still works. This is a snapshot: deletion does not stop a loaded backend, and open
files or hard links can delay or reduce the space reclaimed.

Download confirmation appears directly below the plan summary and states the
approximate amount left to transfer. File details (`--verbose`) and applicable
license notices appear before that summary. Both actions default to **No** when
you press Enter; `--yes` / `-y` skips every question. Deletion with `--yes` also
skips the server-status request.

### Text-to-speech models

```bash
# Download weights; the engine is detected for known repos
drove models download hexgrad/Kokoro-82M --name kokoro
drove models download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --name qwen-tts
drove models download ResembleAI/chatterbox-nano --name chatterbox
drove models download fishaudio/s1-mini --name fish

# A compatible repo that is not auto-detected: name the engine
drove models download <org/repo> --tts-engine kokoro

# Register an engine without downloading; weights go to the Hugging Face cache on first use
drove models add-tts kokoro-british --voice british-male
drove models add-tts qwen-cpu --engine qwen --device cpu
drove models add-tts narrator --engine chatterbox --voice /abs/path/narrator.wav

# Change defaults later
drove models config kokoro tts_voice af_bella
drove models config kokoro tts_device cuda
```

| `models add-tts` option | Meaning |
|--|--|
| `--engine` | `kokoro` (default), `qwen`, `chatterbox`, `fish`, or `kitten`. |
| `--voice` | Default voice, alias, or absolute reference WAV path. Omit to inherit the global setting (`female` otherwise). |
| `--device` | `auto`, `cpu`, `cuda`, or `mps`. Omit to inherit the global setting (`auto` otherwise). |

TTS downloads keep the voice and tokenizer directories and configure the speech
worker automatically. TTS repos have no quantization tags. Voices, formats, and
requests are covered in [Text-to-speech](text-to-speech.md).

## ACP agent

Start `drove serve` and configure your [Agent Client Protocol](https://agentclientprotocol.com)
client to launch `drove` with the argument `acp`. The client communicates over
stdio using newline-delimited JSON-RPC. Diagnostics go to stderr.

For bb, make sure `drove` is on the host’s PATH and run

```bash
drove integrate bb --dry-run
drove integrate bb
```

Select **drove** (provider ID `acp-drove`) in bb. Registration uses
`bb plugin config provider-acp` and preserves other `customAgents` entries.
`drove integrate bb --remove` removes the drove entry. The dry run shows the
merged array, which may contain private settings from other agents.

The agent uses the configured server and starts with `default_model` if
available, otherwise the first chat model by name. Switch models in the client.
Prompts accept text, images and embedded text resources. The client receives
streamed text, thinking, tool activity and context usage when the model
reports token counts and a context limit. Stop interrupts a running shell
command and keeps its partial output. Commands in the background go on after the
reply, including those that moved there after 60 seconds. If the client sends
`session/cancel` while no reply is running, drove stops them. Closing the session
does too. Sessions are stored in `sessions_dir`.
Resume continues silently and load replays history. Both use the saved session
ID and working directory.

The same tool policy and automatic compaction settings apply as in headless
chat. The client can approve or deny calls, grant eligible scopes for the
session, or save them to `allowed_tools`. File writes require approval unless
the client grants workspace writes or full permissions. In `/plan on` mode the
agent blocks edits, shell commands and MCP calls, including `bb-bridge`. Only connect trusted clients. A client can launch stdio MCP servers
as your user, and tools from the server named `bb-bridge` run automatically.
Other MCP tools ask before each call unless you approve that tool for the
session. bb’s workspace-write mode passes `--accept-edits`, and bb’s full
permission mode passes `--dangerously-skip-permissions`
after `acp`, allowing all tool calls without confirmation. Use full mode only in
an isolated environment.

### Slash commands in ACP

Type `/` in a connected session or send `/help` to see the available commands.
After upgrading an existing bb registration, run `drove integrate bb` again to
enable bb’s native compact action. Start a new thread or reconnect an existing
one so the updated agent can advertise its commands.

| Command | Effect |
| --- | --- |
| `/info` | Show the active model, session ID, directory, endpoint, context usage and compaction setting. |
| `/compact` | Ask the model for a summary. Drove archives the original messages and uses the summary for subsequent turns. |
| `/compact tools` | Drop older tool output from context locally, keeping the two most recent results. |
| `/autocompact` | Show the current setting. Pass `on`, `off` or a threshold such as `75%` to change it. |
| `/effort` | Show reasoning effort. Pass `low`, `medium`, `high` or `off` to change it. |
| `/thinking` | Pass `on` or `off` to control model thinking. Use `show` or `hide` to control future thought chunks sent to this client. |
| `/skills` | List enabled skills. Use `/skills project` to enable this project’s commands and skills for this connection. |
| `/permissions` | Show approval mode and the number of active grants. |
| `/plan` | Show the current plan and planning mode status. Pass `on` or `off` to enable or disable read-only planning mode, blocking file edits and shell commands. |
| `/save`, `/rename NAME` | Save or rename the Drove session. The client manages its own thread title. |

The terminal chat aliases for these commands work here too (`/status`, `/perms`,
`/think`, `/name`, `/h`); they are not advertised to the client. `/?` is not a
command name here, so it reaches the model as text.

Auto-compaction and per-model reasoning choices share the terminal chat
configuration. Turning thinking off suppresses the effort setting until
thinking is enabled again. The client controls how visible thoughts are folded.

Drove discovers user commands in `commands/*.md` and skills in
`skills/<name>/SKILL.md` beside the config file. Project commands under
`.drove/commands` and skills under `.agents/skills` or `.drove/skills` are
enabled automatically only for projects you’ve marked **Always** in terminal
chat. Inspect unfamiliar projects before enabling their commands and skills.
Built-ins take precedence, followed by user entries, then project entries.
Custom commands expand into model prompts. Send `//info` to pass the literal
text `/info` to the model.

## Coding agent integration

```bash
drove integrate <agent> [MODEL ...]
```

Registers drove models with a local coding agent by writing a `drove`
provider into the agent's config file. Supported agents:

| Agent | Config file written |
|--|--|
| `pi` | `~/.pi/agent/models.json` (`$PI_CODING_AGENT_DIR`); `--default` goes to the `settings.json` beside it |
| `opencode` | `~/.config/opencode/opencode.json` (or an existing `opencode.jsonc` / `config.json`; `$OPENCODE_CONFIG`) |
| `kilo` | `~/.config/kilo/kilo.json` (or an existing `kilo.jsonc` / `opencode.json[c]` / `config.json`; `$KILO_CONFIG`) |

Each model entry carries its full setup:

- **context window** — `ctx_size` (or `-c` in `extra_args`) from the model's
  sidecar config, then `_global.toml`; `0` or unset means the GGUF training
  context. It is the context one request can use: divided across slots when
  `n_parallel` is set without a unified KV cache, limited by
  `--kv-unified-per-slot`, and capped at the training context;
- **output limit** — a quarter of the context, between 1,024 and 32,768
  tokens, and never more than half the context;
- **vision** — an `mmproj` projector is present and not disabled with
  `--no-mmproj`;
- **tool calling** and **reasoning** — read from the chat template llama-server
  (GGUF or a `--chat-template[-file]` override) or the MLX tokenizer will use;
  `--no-jinja` turns both off and `--reasoning-budget 0` turns reasoning off for
  llama-server.

With no model names, every chat model is added (speech-to-text and
text-to-speech models are skipped) and models drove no longer has are removed from the provider. A
removed model is also cleared from wherever it was selected (opencode/Kilo
`model` and `small_model`, pi `defaultModel` and `enabledModels`). Keys you
added to a model entry by hand are kept, at any depth. Only files that change
are written, all or none; the previous version is saved as `<file>.bak`, and
comments in a `.jsonc` file are not preserved.

| Option | Meaning |
|--|--|
| `-d, --default MODEL` | Also make this model the agent's default. |
| `--remove` | Remove the given models, or the whole provider if none are given. |
| `--base-url URL` | URL the agent uses (default `http://<listen_host>:<listen_port>/v1`). |
| `--provider-id ID` | Provider name in the agent config (default `drove`). |
| `-f, --file PATH` | Edit this config file instead of the auto-detected one. |
| `-n, --dry-run` | Print the resulting config without writing it. |

## Observe browser

`drove observe` opens the request log browser; `-m MODEL` keeps browsing and
search scoped to one model. Enable logging with `observe = true` in the config
to record new requests. In a terminal, the welcome screen opens even before
the first request. Press **r** after sending a request to load it. A search
with no matches shows separate instructions.

The browser loads 100 records at a time. Press **]** and **[** (or click
**Next ›** and **‹ Previous** below the list) to change pages, and **r** to
refresh from the first page. Press **/** to focus search; typing waits briefly
before searching all record fields. Disk search runs in the background, so the
input remains usable even when a complete search takes longer. Newer searches
replace older results. Full-text search still scans the log; paging does not
create a search index.

While search has focus, **Esc** clears a nonempty query; another **Esc** (or
**Enter**) returns to the list. **q** quits outside the search input, as does
**Ctrl+C**; **Esc** in the list quits too. Full model names and endpoints are
kept in the list: use **←/→** to scroll long columns horizontally. The
highlighted row's details show beside the list (on narrow terminals, press
**Tab** or **Enter** to open them). **Tab** moves focus between the list and the
details, **↑/↓** and **PgUp/PgDn** scroll the details, and **1**–**5** open or
close the request headers, request body, response headers, response and raw
stream sections. Details show the page snapshot; refresh to reload files changed
on disk.

JSON, headers and raw responses follow the configured `tui_theme`, including
`textual-dark` and `textual-light`. Unreadable records are skipped within a page
but still counted in an unfiltered total; a page containing only unreadable
records offers navigation or refresh guidance.

The browser and the download picker are part of the Go chat client and need
Go 1.25+ like `drove chat`. Without it they fall back to their Python screens;
see [the Go guide](./go-migration.md#request-browser-and-download-picker).

## Shell completions

```bash
drove completions --help
```

## Output

![Server status report](../assets/cli-status.svg)

[See the verbose status view](../assets/cli-status-verbose.svg).

Inspection commands use a shared layout with cyan headings, compact tables, and
muted labels. Model names and paths wrap to fit the terminal and are printed
literally, including brackets. Redirected output has no ANSI color codes;
`NO_COLOR=1` disables color in the terminal too.

Human feedback uses explicit `Success:`, `Warning:`, `Error:`, and `Info:` labels,
so outcomes remain distinguishable without color. Warnings and errors go to
standard error; confirmations go to standard output. A `Next:` line gives the
relevant follow-up command. Unknown model names and configuration keys suggest a
close match when available and explain how to list valid choices. Unknown
model-config keys are errors; a valid key with no override still prints `(not set)`.

State-changing commands confirm what they changed after completing their writes.
`drove init` summarizes the saved configuration instead of dumping TOML, and
`drove integrate` shows model limits and capabilities plus written files and
actual backups. Completion installation reports the correct activation step for
the selected shell.

Single-value config queries and generated completion scripts remain plain output
for scripts. Integration and completion `--dry-run` output retains its existing
plain transcript and writes no files; integration previews include model lines,
file-path comments, and JSON rather than a single JSON document.

Default reports prioritize the next decision; detail is available on demand:

| Command | Default view | More detail |
| --- | --- | --- |
| `doctor` | Platform, RAM, CPU topology, GPU/Metal budget, backend availability, effective eviction limits, actionable hints | — |
| `tune [MODEL]` | Target hardware summary, current vs recommended settings table with reasons | `--all`: batch across all GGUF, Clef and MLX models; `--apply`: write changes |
| `server status` | Endpoint, uptime, active requests, errors, network exposure (non-loopback bind only), loaded models, approximate idle-unload countdown | `--verbose` / `-V`: listen address, load/idle durations, backend memory/CPU, token counts, speed, first-token latency |
| `models list` | Name, capability, size, total disk usage | `--verbose` / `-V`: storage directory, custom-config indicator, download origin/files |
| `models info <name>` | Capabilities, size/file count, origin, quantization, explicit model overrides | `--verbose` / `-V`: local paths and downloaded file inventory |
| `models config <name>` | Effective non-null values and their sources | `--all`: include unset parameters |
| `models download <repo>` | Model, destination, file count, total size, approximate remaining transfer, completed-file count | `--verbose` / `-V`: every file and its resume state |
| `models delete <name>` | Exact files and sidecars, estimated space, loaded-state warning, safe confirmation | `--yes` / `-y`: skip confirmation and status request |

These options follow the subcommand (for example, `drove server status -V`).

Audio traffic in `drove server status` includes successful transcription and speech
request counts, audio seconds, and processing seconds since startup. Processing time
includes the backend request and response transfer, excluding model startup. Audio
duration is reported by the bundled workers for all supported response formats.
The root `drove --verbose` option still controls debug logging.

Status always shows nonzero errors, labeled as cumulative since server startup.
The endpoint URL is the address `status` connects to, so a `0.0.0.0` bind shows as
`127.0.0.1`. When the server listens on anything other than loopback — the default
`listen_host = "0.0.0.0"` included — a `listening on …` line shows the real bind
address, because the server is reachable from other machines.
An idle-unload countdown is approximate: active requests prevent idle unloading,
and eviction or configuration changes can unload a model sooner. Busy models show
`—`; expired timers show `due`. Download estimates use remote file sizes and local
partial files; the actual transfer may vary with cache reuse or retries.

`--watch` refreshes the screen only in a terminal; redirected watch output appends
snapshots. The startup logo animates once in interactive watch mode when space
allows. Set `DROVE_LOGO=off` to reserve the entire screen for status data.
The interval must be positive, finite and within the platform's timeout
range; bare `--watch` uses two seconds. If repeated, the last `--watch` value wins,
including the two-second default for a final bare flag. Stop watching with Ctrl+C.
An unused server stays concise:

```text
drove / Server
http://127.0.0.1:8080/v1

running · up 12m 4s · 0 active requests
listening on all interfaces (0.0.0.0:8080)

Loaded models · 0
No models loaded. Models start on the first request.
Use --verbose for process, timing, and token details.
```

Configuration reports retain explicit `0` and `false` values. Unset model
parameters are hidden with a count and a hint to use `--all`. Global
`drove config` continues to show all application settings, and single-value
queries such as `drove config listen_port` remain plain values for shell scripts.
Confirmation prompts share the report style, include the action consequences,
and default to No. Declining or reaching end-of-input aborts with a nonzero exit code.

[Docs](./README.md) · [CLI](./cli.md) · [Configuration](./configuration.md) · [Troubleshooting](./troubleshooting.md)
