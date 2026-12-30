# `drove doctor`

[Docs](../README.md) / [CLI reference](../cli.md) / Doctor

Check which hardware, backends and settings Drove sees on **this machine**.
You can run the check before downloading a model or starting the proxy.
It prints recommendations without applying them.

```text
drove [--config PATH] doctor
```

```bash
drove doctor
drove --config ./config.toml doctor
```

The command takes no arguments or options beyond `--help`. To diagnose a
service, use the same account, configuration file and environment as the
service. For live requests and loaded models, use
[`drove server status`](./server.md#drove-server-status).

## Read the report

| Section | What to check |
| --- | --- |
| Hardware | OS and architecture, total RAM, CPU core counts, GPU memory and the recommended weight budget when available. |
| Backends | The selected `llama-server` path, llama.cpp build tools, MLX availability, ONNX speech recognition providers, `uv` for speech synthesis and MLX, the local server proxy and chat client, the Go compiler, and `ffmpeg` for audio codecs. |
| Active configuration | The selected file or built-in defaults, `auto_tune`, effective `max_loaded_models` and `max_memory`, idle timeout and prompt caching. |

On **Linux**, Drove checks `nvidia-smi`, AMD device information in sysfs,
then `llama-server --list-devices` until it finds a GPU. If you expected a
GPU but see CPU mode, check the driver warnings and run the reported
`llama-server` binary with `--list-devices`.

On **Apple Silicon**, the Metal budget depends on unified memory and
`iogpu.wired_limit_mb`. On larger Macs the report may suggest a higher
wired-memory ceiling. You can preview its effect with
[`drove tune --wired-limit-mb`](./tune.md#plan-for-another-machine).

Under **Backends**, **llama.cpp build** checks the tools needed to
[compile a managed runtime](../runtimes.md#first-install) for the detected
hardware. Missing build tools do not prevent using a prebuilt server.
Doctor waits up to five seconds per tool. Source builds allow up to a
minute per tool, so a slow driver can still pass the build check.

Limits marked `(auto-tuned)` come from hardware detection. With `auto_tune`
enabled, Drove can use a weight budget when neither limit is explicitly set.
See [model eviction](../configuration.md#model-eviction) for how the limits
interact.

## Follow up on warnings

Missing optional components can still yield a successful exit. Check the
rows for the workload you plan to run.

- **GGUF** — If the binary is missing, [install llama-server](../../README.md#install-llama-server)
  or use [`drove runtime doctor`](./runtime.md#drove-runtime-doctor) to verify
  managed builds. A path alone does not establish that the binary starts.
- **Server** — **Server proxy** checks the
  [same locations as `drove server`](./server.md), without downloading or
  building. If none is found, the server tries both when it starts. An invalid
  `DROVE_PROXY_BIN` stops the server. Drove runs a standalone proxy with
  `--source-digest`. If it cannot run, the check times out or Drove cannot
  read the bundled sources, the row shows `unavailable`. Check file permissions
  or reinstall Drove if the sources are unreadable. A runnable copy built
  from other sources gets a
  [warning to update it](../go-migration.md#updating-standalone-binaries).
- **Interactive chat** — **Chat client** checks `DROVE_CHAT_BIN`, then
  `~/.local/bin/drove-chat`, then the cache for the installed sources.
  An invalid override blocks launch. The check never downloads, builds or
  runs a client. If none is installed, chat can download a
  [matching release](../go-migration.md#prebuilt-binaries-and-go-requirement).
  **Go compiler** reports whether Go 1.25+ is available for a source build.
- **Audio** — Check the [speech-to-text](../speech-to-text.md) or
  [text-to-speech](../text-to-speech.md) requirements for your engine.
- **Unexpected settings** — Inspect [`drove config`](./config.md) and check
  [environment overrides](../configuration.md#sources-and-precedence)
  before applying a [tuning plan](./tune.md).
