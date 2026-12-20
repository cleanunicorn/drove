# Chat terminal performance

[Design proposals](./README.md) · [Epic #301](https://github.com/cleanunicorn/drove/issues/301) · [Reproduce the benchmark](../../scripts/tui_go/README.md) · [Raw samples](./2026-12-19-tui-benchmark.json)

## Integrated Go client

Interactive `drove chat` now defaults to the [Go frontend](../../go/chat/README.md).
The benchmark pins `drove` to `--ui python` and `native` to `--ui go` so
the results remain comparable across changes to the CLI default.

The original comparison below used a standalone prototype. The subsequent
test ran both clients through the actual CLI and agent loop. The Go figures
include the Python controller and the child renderer. The client reparses
the growing reply and caches independently renderable Markdown blocks,
including completed Python fences.

| Reply | UI | Resume (ms) | Idle key (ms) | Key p95 during reply (ms) | Output median / p95 (ms) | CPU (s) | RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.4 s | Python | 859 | 2.9 | 56.1 | 21.4 / 61.7 | 1.44 | 130 |
| 2.4 s | Go | 486 | 8.6 | 17.2 | 23.5 / 24.6 | 0.47 | 104 |
| 9.6 s | Python | 866 | 2.9 | 75.2 | 31.5 / 72.3 | 5.65 | 153 |
| 9.6 s | Go | 485 | 11.0 | 16.7 | 23.9 / 25.6 | 2.01 | 105 |

The integrated client reduced high typing latencies during streaming
and used less CPU in both cases. Textual had quicker idle key echo and
slightly lower median output lag on the short reply. Startup still includes
Python imports, configuration and session loading.

[Integrated samples](./2026-12-19-go-chat.json) cover four runs per row on
the same Linux machine, a 30-turn conversation and 60 deltas/s. Both clients
received every sampled marker. All 256 follow-up keys echoed before the last
delta. CPU covers the reply window. RSS is the sum of sampled process
resident sizes, which can count shared pages twice. These are local,
synthetic measurements with a warm file cache. The test did not time
inference, terminal painting or full tool workflows. Small samples and
concurrent work on the host limit precision.

```sh
make build-go-chat
uv run python scripts/bench_tui.py --apps drove native --turns 30 --repeats 4 > build/short.json
uv run python scripts/bench_tui.py --apps drove native --turns 30 --repeats 4 --seconds 9.6 > build/long.json
```

## Where Go helped in the original prototype

On this Linux host the Go prototype reached the end of a 30-turn conversation
in 50 ms, compared with 857 ms for Drove Chat. During a short Markdown reply,
the 95th percentile for key echo was 61 ms in Drove and 17 ms in Go.
Ordinary idle typing was already fast in Drove. Its median key echo
after resume was 2.9 ms, compared with 5.1 ms in Go.

The gap in typical streamed output was much smaller. The median time from
a marked chunk leaving the local server to the terminal receiving the marker
was 24 ms in Drove and 21 ms in Go. Comparing Enter to the first reply alone
would exaggerate the rendering advantage. Request setup accounted for
77 ms in Drove and 1.5 ms in Go, before the server sent any reply.

## Short replies

Each cell is in milliseconds. Startup, jump and first reply are medians
across six launches per client and history size. Key and output columns
show the median / p95 across individual observations. A turn is a user
message and a Markdown response with Python code.

| History | Client | Startup | Ctrl+End | First reply | Idle key | Key during reply | Streamed output |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty | Drove | 540 | — | 101 | 3.0 / 26.4 | 20.0 / 63.4 | 23.8 / 61.7 |
| Empty | Textual control | 231 | — | 108 | 2.7 / 3.2 | 16.9 / 42.1 | 19.8 / 32.7 |
| Empty | Go prototype | 34 | — | 6 | 4.9 / 16.6 | 13.2 / 17.4 | 20.0 / 34.6 |
| 30 turns | Drove | 857 | 33.9 | 103 | 2.9 / 3.5 | 21.6 / 60.9 | 24.2 / 65.7 |
| 30 turns | Textual control | 530 | 5.8 | 119 | 7.4 / 13.2 | 21.4 / 60.6 | 22.9 / 62.7 |
| 30 turns | Go prototype | 50 | 8.9 | 6 | 5.1 / 17.0 | 13.2 / 17.2 | 21.0 / 37.5 |

The simplified Textual client opened faster than Drove and returned to the
bottom faster than Go. It showed much the same typing lag as Drove during
the resumed reply. Feature scope explains part of the difference. Rendering
strategy and event scheduling also differ between clients.

## Longer replies

We held the history at 30 turns and the server at 60 deltas/s, then
increased the reply from 9 to 36 Markdown sections. Go continued to echo
keys with less delay at p95. Its median output lag rose above Drove's,
and it used 27% more CPU time on the long reply. The Go prototype
[re-renders the active reply](../../scripts/tui_go/main.go) on each update.
It only caches completed messages.

| Reply | Client | Key p95 (ms) | Output median / p95 (ms) | CPU (s) | PTY output (KiB) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2.4 s | Drove | 60.9 | 24.2 / 65.7 | 1.49 | 578 | 130 |
| 2.4 s | Textual control | 60.6 | 22.9 / 62.7 | 1.45 | 578 | 110 |
| 2.4 s | Go prototype | 17.2 | 21.0 / 37.5 | 0.63 | 230 | 56 |
| 9.6 s | Drove | 67.5 | 28.1 / 66.4 | 5.65 | 1,888 | 154 |
| 9.6 s | Textual control | 61.3 | 28.2 / 72.7 | 5.60 | 1,970 | 121 |
| 9.6 s | Go prototype | 23.2 | 34.6 / 51.2 | 7.16 | 904 | 55 |

## How to interpret this

This was a local test on an AMD Ryzen 9 3900X running Linux x86-64 at
Drove revision `69df780`. It used Python 3.14.4, Textual 8.2.8, Go 1.27.5,
Bubble Tea 1.3.11 and Glamour 0.10.0. All clients ran beforehand to warm
file caches. Each app received 1,209 or 4,852 bytes of Markdown over
loopback HTTP and rendered into a 100 × 32 pseudo-terminal. The long
scenario used three launches per client. Across 45 measured launches
the harness observed all 2,637 sampled output markers. All 720 keystrokes
sent during streaming echoed before the last delta was sent.
In separate untimed runs, replaying ANSI output in a terminal emulator
confirmed visible history, the scroll and return, prompt text, the final
code example and the draft.

The measurements stop at the PTY. Terminal painting, remote latency,
inference, sustained scrolling and macOS remain unmeasured. There are only
48 key samples per client in the long comparison. A steady 60-delta/s
stream can also line up with the Go client's 60 Hz refresh schedule.
The two small clients lack Drove's full composer, tool calls, agent loop
and session management. These results compare specific implementations
and cannot predict the cost of a complete Go port.

## Original recommendation

The original recommendation was to keep the Go client opt-in while
verifying terminal emulators and macOS behavior. The next performance
test should replay recorded tool calls, output and approvals with
realistic event timings.

There is also a smaller Python experiment worth pursuing. On resume,
[Drove mounts every message](../../src/drove/tui/app.py) before the
[transcript filters offscreen placements](../../src/drove/tui/widgets.py).
Try mounting the newest messages first and loading older ones on demand.
Check that search, focus, scroll position and selection still work across
the entire conversation.
