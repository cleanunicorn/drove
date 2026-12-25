# Running drove

[Docs](./README.md) / Running drove

Choose how to run the proxy, manage its resource budget, and inspect requests.
For installation and a first response, start with [Getting started](./getting-started.md).

## Choose a bind address

For clients on the same machine:

```bash
drove serve --host 127.0.0.1 --port 8080
```

To persist this choice for later runs and a user service:

```bash
drove config listen_host 127.0.0.1
```

The default `listen_host` is `0.0.0.0`, which listens on all interfaces. drove
does not authenticate API requests. For LAN access, use a trusted network and
set clients to the server's reachable address, such as
`http://192.168.1.20:8080/v1`. `0.0.0.0` is a bind address, not a client URL.
Use an authenticated reverse proxy if you need an access boundary.

`drove serve` and `drove server` start the same proxy. Stop a foreground server
with Ctrl+C. CLI `--host` and `--port` override the configured bind for that run.

## Set a resource budget

```bash
drove config idle_timeout_seconds 3600
drove config max_loaded_models 2
drove config max_memory 24GB
```

By default, one model stays loaded at a time, the idle timeout is 1,800 seconds,
and the memory budget is unlimited (`idle_timeout_seconds = 0` keeps loaded
models warm indefinitely until evicted). Hardware auto-tuning is opt-in: run
`drove init --auto-tune` on a new install, or `drove tune --apply` on an existing
one, to write a tuned profile and set `auto_tune = true`. With it enabled, drove
tunes Apple Silicon and Linux hosts:

- **Apple Silicon:** lifts `max_loaded_models` to `0`, sizes `max_memory` within
  the Metal wired-memory ceiling, enables Metal Flash Attention, KV shifting
  (`cache_reuse = 256`), RAM prompt caching (`cache_ram`), and P-core `--threads`.
- **Linux (NVIDIA CUDA, AMD ROCm, or high-RAM CPU):** sizes `max_memory` to ~90%
  of discrete GPU VRAM (`>=16 GiB`) or ~80% of host RAM (`>=32 GiB` CPU-only),
  scales `cache_ram` to host CPU RAM, enables Flash Attention and `cache_reuse`,
  and sizes the CPU thread pool to physical cores. When Linux exposes CPU
  topology, drove also sets a llama-server affinity mask using one available
  logical CPU per physical core, preferring P-cores on Intel hybrid systems.
  GPUs are found with `nvidia-smi`, then AMD sysfs, then
  `llama-server --list-devices`, so a CUDA card is still sized correctly when
  `nvidia-smi` fails (for example after a driver update, until a reboot). If
  `nvidia-smi` fails and no GPU is found at all, auto-tuning keeps one model
  loaded at a time instead of sizing the budget to host RAM.

Inspect hardware capabilities, GPU/Metal memory limits, driver health, and
recommended settings at any time:

```bash
drove doctor
drove tune                    # preview recommended config for this Mac or Linux host
drove tune --vram 24GiB       # plan for a Linux GPU workstation
drove tune --platform macos --memory 128GiB  # plan for a 128 GB Mac Studio
drove tune --keep-loaded --kv-quant --apply
drove tune <model> --apply    # tune a specific GGUF/MLX model's sidecar (MoE cache, lazy PLE/Engram, MTP, fit)
drove tune --all --apply      # tune sidecars across all installed GGUF and MLX models
```

See [Tune a model automatically](./models.md#tune-a-model-automatically) for how
runtime `auto_tune` and `drove tune` size per-model settings.

On a 128 GB Mac Studio, macOS caps Metal wired memory at ~75% (96 GiB) by
default; `drove doctor` prints the `sudo sysctl iogpu.wired_limit_mb=...`
command to unlock ~90% (~115 GiB) when serving massive models or 256k contexts.
Both count and memory limits can evict models; `0` disables the corresponding
limit. The memory budget is an estimate based on weights (plus any speculative
draft model, or a per-engine TTS reservation), so allow for KV cache and runtime
overhead. A single oversized model can still start. See
[Model eviction](./configuration.md#model-eviction) for the exact behavior.

## Install a background user service

On Linux (`systemd`) and macOS (`launchd`), run these targets from a repository
checkout:

```bash
make service-install
make service-status
make service-logs
```

`service-install` runs `make install`, then writes and starts
`~/.config/systemd/user/drove.service` on Linux or
`~/Library/LaunchAgents/dev.drove.server.plist` on macOS. Set your persistent
config before installing the service.

| Task | Target |
| --- | --- |
| Start or stop | `make service-start` / `make service-stop` |
| Restart after a change | `make service-restart` |
| Follow logs | `make service-logs` |
| Stop, disable, and remove the unit | `make service-uninstall` |

On Linux, enable boot-without-login lingering with
`loginctl enable-linger "$USER"`. On macOS, the `launchd` user agent starts at
login and logs to `~/Library/Logs/drove/server.log`.

### When a model runs out of memory

If Linux runs out of RAM, it usually kills `llama-server`, the largest process.
The unit sets `OOMPolicy=continue`, so only that model stops: drove keeps running
and loads the model again on the next request. Services installed before this
setting was added restart drove as well. Rerun `make service-install`, or run
`systemctl --user edit drove.service`, add these lines, and restart the service:

```ini
[Service]
OOMPolicy=continue
```

To confirm the cause, run `journalctl -k | grep -i "out of memory"`. To prevent
it, lower `cache_ram` or `ctx_size`, or use a smaller quantization.

## Upgrade drove

Interactive chat runs on Go and requires Go 1.25+ locally. The
[Go chat guide](./go-migration.md) covers Go installation, saved sessions,
and updating older standalone clients.

Update the installed CLI to the latest `main` on GitHub, keeping its extras,
Python version, and extra `--with` packages:

```bash
drove upgrade
drove upgrade --force           # reinstall even if already up to date
drove upgrade --ref v0.28.0     # a specific tag, branch, or commit
drove upgrade --repo ~/src/drove  # reinstall from a local checkout instead
drove upgrade --dry-run         # print the uv command without running it
```

Plain `drove upgrade` exits successfully without reinstalling if the installed
Git commit matches the remote default branch. Use `--force` to reinstall.
Explicit `--ref`, `--repo`, or `--extras` options also skip the check.

`make install` and `drove upgrade --repo PATH` record the Git commit when
the checkout is clean before and after installation. The check uses that
saved commit even if you later change or remove the checkout. Older installs
and builds with local changes may have no recorded commit. In that case,
the next plain upgrade installs from GitHub to establish the revision.

If an update is available or the check is inconclusive, drove runs
`uv tool install --force --upgrade` and shows uv's progress. This replaces a
checkout install with the GitHub version. An editable install is left alone
unless you pass `--force` or `--repo`. The command works even when `config.toml`
is broken.

After a successful install, `drove upgrade` restarts the
[background user service](#install-a-background-user-service) on Linux or macOS
if it is running. This can interrupt active requests. Stopped services stay
stopped. If the new executable fails its `--version` check, drove warns you
and skips the restart. If the service manager reports an error, drove prints
a command to retry. If you started the server manually, restart it yourself
to use the new version.

## Watch server status

```bash
drove server status
drove server status --watch
drove server status -w 5
drove server status --verbose
```

The default report shows the client endpoint, uptime, active requests,
cumulative errors, and loaded models with approximate idle-unload countdowns.
`--verbose` adds process memory/CPU, token counts, throughput, and first-token
latency. Audio usage includes transcription/speech counts and durations.
Ctrl+C stops watching without stopping the server.

![Server status report](../assets/cli-status.svg)

For scripts, `GET /health` checks proxy availability and `GET /status` returns
runtime metrics. Neither request loads a model. See [HTTP API](./api.md).

## Inspect request logs

Request logging is off by default. Enable it to capture request/response pairs:

```bash
drove config observe true
drove observe
drove observe -m qwen
drove observe web
```

The web browser UI listens at `http://127.0.0.1:8877` by default; use
`drove observe web --port 9090` to change it. Logs are stored under
`~/.local/share/drove/observe/` unless `observe_dir` is set. They contain
request and response content (credential headers redacted, bodies capped,
binary payloads omitted); enable logging when you want that content saved.
Records older than 30 days are deleted automatically — see
[request log retention](configuration.md#request-log-retention).
Disable future logging with `drove config observe false`.

In the web UI, **MD** previews `content` and `reasoning_content` as sanitized
Markdown; **RAW** restores the exact logged text. Headings, lists, code blocks,
tables, and safe links work without a CDN or external network access. Images,
embedded content, styling, and unsafe links are omitted from previews. If a
preview dependency cannot load, the raw text stays visible.

The web browser shows the number loaded and the API's total (for example,
`100 of 4,213 requests`), with separate loading, empty, and retry states for
searches and request details. A failed **Load more** keeps the rows already
loaded. New searches and selections take precedence over older responses.

Use Tab to enter the request list, then Up/Down (or Home/End) to move focus and
Enter/Space to open a request. Tab moves into the details; section headings,
JSON disclosure controls, Markdown toggles, Retry, and Load more are keyboard
operable. The panes stack on narrow screens. Dates accompany older requests,
and the detail header shows the full recorded timestamp without changing its
stored timezone semantics.

Selecting a request adds `#record=<id>` to the URL. Copy that URL to revisit the
request, including one outside the first loaded page; refresh and browser
Back/Forward preserve the selection. Searching does not clear an open request.
A missing or invalid link shows a recoverable message.

![Request log browser](../assets/observe-tui.svg)

## Apply configuration changes

The proxy watches its TOML config file. Resource limits, observation settings,
and supported timeout changes reload without restarting the proxy. Listen
address and port require a restart; the server logs
which changes were deferred. Per-model arguments apply on the next backend
start. See [Configuration](./configuration.md#reload-behavior) for details.

[Docs](./README.md) · [Configuration](./configuration.md) · [Troubleshooting](./troubleshooting.md)
