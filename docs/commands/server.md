# `drove server`

[Docs](../README.md) / [CLI reference](../cli.md) / Server

Run the OpenAI-compatible proxy or [check a running server](#drove-server-status).
`drove serve` is an alias for `drove server`, including `drove serve status`.

## `drove serve`

```text
drove server [--host HOST] [--port PORT] [--proxy go|python]
```

Start the server in the foreground. For local access, bind to loopback.

```bash
drove serve --host 127.0.0.1
```

Use `http://127.0.0.1:8080/v1` as the client base URL. Leave the server
running and try [`drove chat`](./chat.md) in another terminal. Ctrl+C in
the server terminal shuts down the proxy and its workers. To run it in the
background, see [Install a user service](../operations.md#install-a-background-user-service).

| Option | Effect for this run |
| --- | --- |
| `--host HOST` | Override `listen_host`. The default `0.0.0.0` listens on **all interfaces** and the API has **no authentication**. |
| `--port PORT` | Override `listen_port` (default `8080`). Use the same port for clients and status checks. |
| `--proxy go` or `--proxy python` | Select the Go streaming proxy or the Python FastAPI/Uvicorn implementation. This overrides `DROVE_PROXY_IMPL`. |

Drove prefers Go. It looks for `~/.local/bin/drove-proxy`, then a cached
build, then a [matching prebuilt release](../go-migration.md#prebuilt-binaries-and-go-requirement).
If that check times out, Drove skips it for an hour.
It can build the bundled sources with Go 1.25+. Set `DROVE_PROXY_BIN`
to an absolute executable path to take precedence over both. If the default
Go proxy is unavailable, Drove warns and falls back to Python. Explicitly
selecting Go requires a working binary. An invalid `DROVE_PROXY_BIN` stops
Go startup even when the selection was implicit.

Both proxies use the [Blood GGUF reader](../configuration.md#blood-gguf-reader)
by default for metadata checks at model load. If the reader was unavailable
at first, a running server can pick it up on the next GGUF inspection.
Set reader overrides in the server environment before startup.

At startup Drove creates the model directory if needed and reports the
endpoint, selected config and proxy. The first request for a model starts
its backend. An empty loaded-model list is normal before that request.
[Resource limits](../configuration.md#model-eviction) and the idle timer
determine when Drove unloads models. See [request flow](../architecture.md#request-flow)
for how the proxy and server manager work together.

Both proxy implementations connect directly to the workers Drove starts.
Forwarded requests, health checks and prompt-cache operations bypass
environment proxies.

To change the default bind address persistently, run
[`drove config listen_host 127.0.0.1`](./config.md) and restart the server.
If the config file exists at startup, Drove watches it for
[supported changes](../configuration.md#reload-behavior).

## `drove server status`

```text
drove server status [--host HOST] [--port PORT] [--watch [SECONDS]] [--verbose]
```

Query `GET /status` once by default. This check leaves models asleep.

```bash
drove server status
drove server status -w
drove server status --host 127.0.0.1 --port 8080 -w 5 -V
```

| Option | Effect |
| --- | --- |
| `--host HOST`, `--port PORT` | Select the server to query. Put these **after** `status`. Defaults come from the config, with `0.0.0.0` mapped to `127.0.0.1` for the connection. |
| `-w`, `--watch [SECONDS]` | Refresh every two seconds or at the interval you supply. Ctrl+C stops the watcher and leaves the server running. |
| `-V`, `--verbose` | Add the listen address, load and idle times, process memory and CPU, token counts, generation speed and time to first token. [View the detailed report](../../assets/cli-status-verbose.svg). |

The report shows the client URL, uptime, active requests, cumulative errors
and loaded models. A separate line warns when the real listen address allows
connections from other machines.

![Server status report](../../assets/cli-status.svg)

- **Idle unload in** is approximate. `—` means the model is busy, the timer
  is disabled or the limit is unknown. `due` means the timer has expired.
  Eviction or config changes can unload a model sooner.
- **Transcription and speech** totals appear after successful audio
  requests. They include request counts, audio duration and processing time
  since startup. Processing includes the backend request and response
  transfer and excludes startup time.
- **Watch mode** redraws the terminal, or appends snapshots when redirected.
  Use a positive, finite interval within the platform timeout limit. The last
  `--watch` wins, including a final bare flag. A connection failure exits a
  single check with status 1. Watch mode retries on the next refresh.

For JSON metrics use [the HTTP API](../api.md). To inspect individual
requests, enable [`drove observe`](./observe.md).
