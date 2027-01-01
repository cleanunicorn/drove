# CLI reference

[Docs](./README.md) / CLI reference

Choose a command for its arguments, options, examples and effects, or
[search all CLI help on one page](./cli-help.md). New to Drove?
[Install it and send a first request](./getting-started.md).

[Setup](#setup-and-configuration) · [Models](#models-and-tuning) ·
[Server](#server-and-request-logs) · [Chat](#chat-and-agents) ·
[Runtimes](#managed-runtimes) · [Shell](#shell-and-appearance) ·
[Global options](#global-options) · [Output](#output)

## Setup and configuration

| Command | What it does |
| --- | --- |
| [`drove init`](./commands/init.md) | Create a configuration file with built-in or hardware-tuned defaults. |
| [`drove config`](./commands/config.md) | Show effective settings, read one key or [save a value in the selected file](./commands/config.md#how-drove-saves-the-file). |
| [`drove doctor`](./commands/doctor.md) | Check hardware, backends, memory limits, the chat client and build tools. Identify outdated or unusable standalone server proxies. |
| [`drove upgrade`](./commands/upgrade.md) | Preview or install a release or revision, see what changed and check the server proxy before restarting a running user service. |

## Models and tuning

[`drove models`](./commands/models.md) manages the local model store.
Use model names from `list` in chat and API requests.
For `drove tune`, [`--memory` and `--vram`](./commands/tune.md#plan-for-another-machine)
simulate hardware for planning. [`--bench`](./commands/tune.md#benchmark-a-gguf-model)
requires a GGUF `MODEL` or `--all` and uses this machine's hardware.

| Command | What it does |
| --- | --- |
| [`drove models list`](./commands/models.md#drove-models-list) | List installed models, capabilities, disk usage and incomplete downloads. |
| [`drove models download`](./commands/models.md#drove-models-download) | [Choose a variant](./commands/models.md#choosing-files), name it locally and download or resume its files from Hugging Face. |
| [`drove models add-tts`](./commands/models.md#drove-models-add-tts) | Register a speech synthesis engine, voice and device for first use. |
| [`drove models info`](./commands/models.md#drove-models-info) | Inspect one model's source, files, capabilities and overrides. |
| [`drove models config`](./commands/models.md#drove-models-config) | Trace, change or remove per-model and shared backend settings. |
| [`drove models delete`](./commands/models.md#drove-models-delete) | Review the files and estimated space, then remove a local model. |
| [`drove tune`](./commands/tune.md) | Preview or apply settings for the host, one model or all eligible models. Use [`--bench`](./commands/tune.md#benchmark-a-gguf-model) to measure GGUF performance and [`--apply-last`](./commands/tune.md#apply-a-saved-result) to apply the saved result. |

## Server and request logs

| Command | What it does |
| --- | --- |
| [`drove server`](./commands/server.md) or [`drove serve`](./commands/server.md#drove-serve) | Start the OpenAI-compatible Go proxy. Use `--host 127.0.0.1` for local access. |
| [`drove server status`](./commands/server.md#drove-server-status) | Check or watch loaded models, traffic, errors and idle timers. `drove serve status` also works. |
| [`drove server unload`](./commands/server.md#drove-server-unload) | Unload one model or all loaded models from memory without stopping the server. `drove serve unload` also works. |
| [`drove observe`](./commands/observe.md) | Search saved requests and responses in the terminal across readable flat and namespaced model directories. Enable recording with `drove config observe true`. |
| [`drove observe web`](./commands/observe.md#drove-observe-web) | Browse the same records and open request details for all models or one exact model name. |

## Chat and agents

Use [`drove sessions`](./commands/sessions.md) to work with saved chats.
Chat and ACP [connect directly to loopback endpoints](./commands/chat.md#endpoint-connections)
and honor environment proxy settings for remote endpoints.

| Command | What it does |
| --- | --- |
| [`drove chat`](./commands/chat.md) | Start or resume a terminal conversation or [run a single task with `-p`](./commands/chat.md#headless-chat). |
| [`drove sessions export`](./commands/sessions.md#drove-sessions-export) | Write a saved chat, including compacted turns, to Markdown or HTML. |
| [`drove integrate`](./commands/integrate.md) | [Follow a guided setup](./commands/integrate.md#guided-setup), or directly register models in pi, opencode or Kilo Code with [private config backups](./commands/integrate.md#files-drove-changes), or [register the ACP agent in bb](./commands/integrate.md#drove-integrate-bb). |
| [`drove acp`](./commands/acp.md) | Run Drove as an Agent Client Protocol agent over standard input and output. |

<a name="interactive-shell"></a>

Inside chat, see [slash commands](./commands/chat.md#chat-controls),
[keyboard controls and settings](./commands/chat-controls.md),
[project instruction prompts](./commands/chat-controls.md#project-context),
[automatic compaction and overflow recovery](./commands/chat-controls.md#automatic-compaction),
[rewinding turns](./commands/chat-tools.md#undo-file-changes-undo-and-diff),
[tool approvals](./commands/chat-tools.md#tool-approvals),
[tool help and output](./commands/chat-tools.md#inspect-tool-output) and
[`/permissions`](./commands/chat-tools.md#edit-conversation-rules).
Press **Ctrl+]** to switch between chat and the
[interactive shell](./commands/chat-tools.md#interactive-shell) while programs run.
ACP clients have a [separate command list](./commands/acp.md#slash-commands-in-acp).
Interactive chat, headless chat, ACP and the
[coding benchmark](./commands/chat.md#coding-benchmark) all use
[previews and selective retrieval](./commands/chat-tools.md#what-the-model-receives)
for large tool results. Qwen4 Q4 file previews start near the first hit in
that file from the latest search.
The benchmark includes a separate six-task validation suite for comparing
preview settings, prompt length and recovery after a failed check.
See [file ranges and check results](./commands/chat-tools.md#file-reads-and-verification)
and [which tools are available in plan mode](./commands/chat-tools.md#plan-mode-and-automatic-approvals).
See [search guidance, pauses for repeated calls and stream failure recovery](./commands/chat-tools.md#tool-progress-and-recovery).

## Managed runtimes

[`drove runtime`](./commands/runtime.md) manages private llama.cpp builds.
A profile selects the build to use the next time a model starts.

| Command | What it does |
| --- | --- |
| [`drove runtime install`](./commands/runtime.md#drove-runtime-install) or [`drove runtime build`](./commands/runtime.md#drove-runtime-build) | Compile or install a verified build and activate it for a profile. |
| [`drove runtime list`](./commands/runtime.md#drove-runtime-list) | Find installed versions, build IDs, sources and rollback targets. Use `-V` for full source and binary paths. |
| [`drove runtime doctor`](./commands/runtime.md#drove-runtime-doctor) | Check installed binaries, file integrity and device visibility. |
| [`drove runtime outdated`](./commands/runtime.md#drove-runtime-outdated) | Check for updates without installing them. |
| [`drove runtime update`](./commands/runtime.md#drove-runtime-update) | Update eligible profiles according to their channels. |
| [`drove runtime rebuild`](./commands/runtime.md#drove-runtime-rebuild) | Recompile a profile's active source recipe. |
| [`drove runtime rollback`](./commands/runtime.md#drove-runtime-rollback) | Swap the active and previous builds. |
| [`drove runtime pin`](./commands/runtime.md#drove-runtime-pin) | Hold a profile at the current or a specified build. |
| [`drove runtime unpin`](./commands/runtime.md#drove-runtime-unpin) | Let the profile follow its update channel again. |
| [`drove runtime gc`](./commands/runtime.md#drove-runtime-gc) | Preview or delete unused builds across profiles. |
| [`drove runtime remove`](./commands/runtime.md#drove-runtime-remove) | Delete one unused build by ID. |

## Shell and appearance

| Command | What it does |
| --- | --- |
| [`drove completions shells`](./commands/completions.md#drove-completions-shells) | List supported shells and identify the detected shell. |
| [`drove completions generate`](./commands/completions.md#drove-completions-generate) | Print a shell completion script to stdout. |
| [`drove completions install`](./commands/completions.md#drove-completions-install) | Preview or install completions and configure shell startup. |
| [`drove logo`](./commands/logo.md) | Preview the gallery or one design and learn how to change or hide the banner. |

## Global options

```text
drove [GLOBAL OPTIONS] COMMAND [OPTIONS] [ARGUMENTS]
drove [GLOBAL OPTIONS] COMMAND [OPTIONS] SUBCOMMAND [OPTIONS] [ARGUMENTS]
```

Brackets mark optional parts. Replace uppercase placeholders with your own
values. Root options precede the command. Put a parent command's options
before the subcommand and the subcommand's own options after it.

```bash
drove --config ./test.toml server status -V
drove observe -m qwen web --port 9090
drove models download --help
```

Running `models`, `runtime`, `sessions` or `completions` without a
subcommand shows the group's help. Bare `drove server` starts the proxy
and bare `drove observe` opens the request browser. Use `--help` to
inspect either one without starting it.

| Option | Effect |
| --- | --- |
| `-c`, `--config PATH` | Choose a TOML file ahead of `DROVE_CONFIG` and `~/.config/drove/config.toml`. After `chat`, `-c` means continue a session. |
| `-v`, `--verbose` | Enable debug logging. Commands such as `server status` use uppercase `-V` for a detailed report. |
| `--version` | Print the installed Drove version and exit. |
| `--help` | Show available commands and flags. Append it to a command or subcommand to narrow the help. |
| `--show-completion` | Print the CLI framework's completion script for the detected shell. |
| `--install-completion` | Install that script. For an explicit shell or dry run, see [`drove completions`](./commands/completions.md). |

## Output

- Human-readable reports wrap long names and paths. Redirecting output drops
  color by default. Set `NO_COLOR=1` to disable terminal colors.
- Confirmations go to stdout. Warnings, errors and Python logs go to stderr.
  Full-screen interfaces suppress Python logs to keep the display readable.
- For scripts, `drove config KEY` prints a single value and
  [`drove chat -p TASK --json`](./commands/chat.md#json-events) emits one
  JSON event per line. Use [`GET /status`](./api.md) for server metrics.
- Model downloads and deletions ask for confirmation by default. Declining
  or reaching end of input aborts with a nonzero exit code. Check each
  command's guide before skipping prompts or overwriting files.

[Docs](./README.md) · [Configuration](./configuration.md) · [Troubleshooting](./troubleshooting.md)
