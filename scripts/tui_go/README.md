# Chat terminal benchmark

[Results and decision](../../docs/proposals/2026-12-19-tui-benchmark.md) · [Go inventory experiment](../../go/README.md)

From the repository root on Linux or macOS with uv and Go 1.25 or newer,
build the isolated Go module once. Run the comparisons on a quiet machine.
Each run creates a temporary home and a local HTTP server. No model or
running Drove instance is required.

```sh
mkdir -p build
go -C scripts/tui_go build -o "$PWD/build/bench-go" .
go -C scripts/tui_go test ./...
uv run python scripts/bench_tui.py --repeats 1 > build/warm.json
uv run python scripts/bench_tui.py > build/short.json
uv run python scripts/bench_tui.py --turns 30 --seconds 9.6 --repeats 3 > build/long.json
```

The runner writes progress to stderr and JSON to stdout. Use
`--apps drove textual` to run just the Python clients. Use `--rate` for
deltas per second. Increasing it with the same duration also lengthens the
reply. The runner rounds up to whole 16-delta blocks plus a closing marker.
The Go module is separate from both the app and its optional inventory helper.

To compare the two integrated clients, select `drove` and `native`. Both
run the same CLI and Python agent. The harness explicitly selects each
frontend, so the CLI default and `DROVE_CHAT_UI` do not affect the results.
Use `--native PATH` to test another build of the Go frontend.

```sh
mkdir -p build
go -C go/chat build -o "$PWD/build/drove-chat" .
uv run python scripts/bench_tui.py --apps drove native > build/integrated.json
```

## What runs

- **drove** launches `drove chat bench --ui python` to measure the
  integrated Textual frontend. Both integrated clients use `--resume` for
  saved sessions and disable snapshots, notifications and update checks.
- **native** launches `drove chat bench --ui go` and measures the combined
  CPU and RSS of the Python controller and Go renderer. The run fails if
  the requested renderer never starts.
- **textual** runs [a minimal Python chat](../tui_textual.py) with Textual
  Markdown widgets, Markdown streaming, a scroll container and single-line
  input. It helps estimate how much of the difference survives a reduction
  in features.
- **go** runs [Bubble Tea](main.go) with a Bubbles viewport, single-line
  text input and Glamour Markdown. It caches rendered history, combines
  pending chunks at up to 60 updates/s and re-renders the entire active
  Markdown reply on each update. Both smaller clients omit the agent,
  tools, persistence and much of the production UI.

## What the numbers mean

The [harness](../bench_tui.py) launches fresh processes in rotating order
on a 100 × 32 pseudo-terminal. The loopback server checks the model, stream
flag, user/assistant history and typed prompt before sending identical SSE
data. The reply mixes prose, bold text and fenced Python. Each run includes
ten idle keystrokes, then sixteen follow-up keystrokes spread over the reply.

- `startup_ms` runs from launch to receipt of the prompt glyph and, on
  resume, the last history marker. `jump_ms` times Ctrl+End after wheeling
  up to a marker four turns earlier. It measures one jump, without measuring
  sustained scrolling or resize performance.
- `idle_ms` and `busy_ms` time individual key writes to the first appearance
  of each unique character in the PTY output. Terminal echo must be off.
  `keys_before_end` counts busy keys observed before the last delta was sent.
- `first_ms` includes the time from Enter to the first reply marker.
  `setup_ms` covers Enter to the first server send. `stream_ms` starts at
  each marked server write and ends at the first matching output, sampling
  every fourth delta and the last one. `last_ms` is the final marker lag.
  These timings exclude the terminal emulator, network to a remote user,
  physical display, model inference and any work after the marker.
- `stream_cpu_ms` counts child user and system CPU from Enter through
  150 ms after the final output and draft are seen. `stream_bytes` covers
  the same window. `peak_rss_mib` samples the child across the whole run
  about every 40 ms. The harness and a terminal emulator are excluded.

The summary uses medians of per-run values. Key and stream medians and
nearest-rank p95s pool individual observed samples across runs. Check
`observed` against `total` for missed markers. Multiple markers can appear
in the same redraw. Neither marker count nor terminal bytes measure FPS.
