# drove documentation

Run text, vision, and speech models behind one OpenAI-compatible endpoint.
drove starts each backend when a request needs it and releases resources after
it goes idle.

**New here?** [Install drove and send your first request](./getting-started.md).
**Looking for a command?** [Find every command and subcommand](./cli.md).
**Something failed?** [Find a fix in troubleshooting](./troubleshooting.md).

## Choose a task

| Goal | Guide | What you will do |
| --- | --- | --- |
| Serve a first model | [Getting started](./getting-started.md) | Install, download a named model, start the proxy, verify a response |
| Manage local models | [Managing models](./models.md) | Choose quantizations, inspect names, set defaults, remove models |
| Chat or send images | [Text and vision](./text-and-vision.md) | Use an SDK, stream text, send images, connect coding agents |
| Code with an agent | [The coding harness](./harness.md) | Open a project in `drove chat`, approve edits and commands, review and undo changes |
| Set up the Go chat client | [Drove Chat in Go](./go-migration.md) | Set up Go 1.25+, resume saved chats, update a standalone client |
| Manage llama.cpp | [Runtimes](./runtimes.md) | Build, verify, upgrade and roll back private CPU or GPU profiles |
| Score decisions | [Clef-2](./clef.md) | Serve a GGUF backbone and joint classification head |
| Transcribe audio | [Speech-to-text](./speech-to-text.md) | Install ASR support, download ONNX weights, upload audio |
| Generate speech | [Text-to-speech](./text-to-speech.md) | Pick an engine and voice, synthesize audio, configure voice cloning |
| Keep drove running | [Running drove](./operations.md) | Set the bind address, install a user service, watch status and request logs |
| Resolve an error | [Troubleshooting](./troubleshooting.md) | Check names, dependencies, startup failures, timeouts, and config |

## Command guides

| Task | Commands |
| --- | --- |
| Set up and maintain Drove | [`init`](./commands/init.md) · [`config`](./commands/config.md) · [`doctor`](./commands/doctor.md) · [`upgrade`](./commands/upgrade.md) |
| Manage models and backends | [`models`](./commands/models.md) · [`tune`](./commands/tune.md) · [`runtime`](./commands/runtime.md) |
| Serve models and inspect requests | [`server` / `serve`](./commands/server.md) · [`server status`](./commands/server.md#drove-server-status) · [`observe`](./commands/observe.md) |
| Chat and export conversations | [`chat`](./commands/chat.md) · [Slash commands](./commands/chat.md#chat-controls) · [`sessions export`](./commands/sessions.md) |
| Connect coding agents | [`integrate`](./commands/integrate.md) · [`acp`](./commands/acp.md) |
| Customize the terminal | [`completions`](./commands/completions.md) · [`logo`](./commands/logo.md) |

## Look up a detail

| Reference | Covers |
| --- | --- |
| [CLI reference](./cli.md) | All commands and subcommands, global options and output conventions |
| [Configuration](./configuration.md) | Global defaults, precedence, timeouts, resource limits, model parameters |
| [HTTP API](./api.md) | Base URL, model IDs, routes, request formats, errors |

## Understand and contribute

- [Architecture](./architecture.md) — request flow, modules, subprocess lifecycle.
- [Contributing](./contributing.md) — development checks and the pull request workflow.
- [Release process](./deploy.md) — Conventional Commits, release automation, maintainer checklist.
- [Design proposals](./proposals/README.md) — proposed changes, separate from current behavior.
- [Changelog](../CHANGELOG.md) — released changes and pending updates.

## About these docs

These Markdown files are the canonical documentation and can be read directly
on GitHub or in a checkout. The hosted site at `drove.dev/docs` is planned.
Examples use `127.0.0.1:8080` for clients. New text examples use explicit local
names such as `qwen`; use the exact name from `drove models list` for your own
models.

[Project overview](../README.md) · [Start the tutorial →](./getting-started.md)
