# `drove observe`

[Docs](../README.md) / [CLI reference](../cli.md) / Observe

Browse recorded API requests and responses in the terminal or
[on the web](#drove-observe-web). Both interfaces read the local log directory.
For live model activity and aggregate metrics, use
[`drove server status`](./server.md#drove-server-status).

```text
drove observe [--model MODEL]
drove observe [--model MODEL] web [--host HOST] [--port PORT]
```

Both browsers show records for `org` and `org/model-a` together, even when
`org/` also contains unrelated JSON files. Use `-m MODEL` or `--model MODEL`
to browse and search one exact model. For example, `--model org` selects
only the records directly in `org/`. Use `--model org/model-a` for the
nested model.

When browsing all models, both browsers skip subdirectories they cannot
read or that disappear during a scan. Invalid records in readable directories
are skipped but still count toward the total and page size unless you search.
Search counts only matches.

## Record requests

Logging is off by default. With a [config file](./init.md) in place,
enable logging for the [server](./server.md), then send a request through it.

```bash
drove config observe true
drove chat qwen -p "Give me a one-line greeting."
drove observe -m qwen
```

The server reloads `observe` if it was watching that file. The browsers
can read existing records even when the server is stopped. Opening a browser
doesn't enable logging. Run `drove config observe false` to stop recording
and leave the existing files in place.

Records live under `observe_dir` (default `~/.local/share/drove/observe/`).
Drove redacts common credential headers, caps text bodies and omits binary
payloads. **Prompts, replies and secrets in bodies can still be saved.**
With logging enabled, Drove prunes records older than 30 days by default.
See [request log retention](../configuration.md#request-log-retention)
for limits and retention settings.

## Terminal browser

Run `drove observe` to browse all models. If the browser opens before the
first request, send one and press **r**.

![Request log browser](../../assets/observe-tui.svg)

| Key | Action |
| --- | --- |
| **↑** / **↓**, **PgUp** / **PgDn** | Select a request or scroll the focused details. |
| **←** / **→** | Scroll long columns horizontally in the list. |
| **Tab**, **Enter** | Tab switches panes. Enter opens the selected request, including in narrow terminals. |
| **1**–**5** | Toggle request headers, request body, response headers, response body and raw stream. |
| **[** / **]**, **r** | Go to the previous or next page of 100 records, or refresh from the first page. |
| **/**, **Esc**, **Enter** | Focus search. Esc clears a query, then returns to the list. Enter returns with the filter applied. |
| **q**, **Ctrl+C** | Quit. While typing a search use Ctrl+C. Esc in the list also quits. |

Search scans the log in the background across record fields, including
headers and bodies. New searches supersede older ones. Details reflect
the page snapshot, so refresh to pick up changed files.

The terminal browser uses `tui_theme` and runs in the Go chat client
(`drove-chat`). Use [`drove observe web`](#drove-observe-web) when running
without an interactive terminal or Go client.
See [request browser and download picker](../go-migration.md#request-browser-and-download-picker).

## `drove observe web`

Start a separate foreground web server and open the printed URL in a browser.
Use Ctrl+C to stop the web server. The log directory must already exist.

```bash
drove observe web
drove observe --model org/model-a web --port 9090
```

The default URL is `http://127.0.0.1:8877`. Pass `--host` and `--port`
**after** `web` to change its bind address. Put the model filter **before**
`web`. The web UI has no authentication. Keep the loopback address for
private logs.

Search the records, use **Load more** for older entries and select a request
to inspect it. **MD** shows a sanitized Markdown preview and **RAW** returns
to the logged text. The `#record=` link in the address bar reopens the same
entry while its file exists. See [web controls](../operations.md#inspect-request-logs)
for keyboard navigation and previews.
