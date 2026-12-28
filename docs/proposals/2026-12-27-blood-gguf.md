# Blood GGUF reader

[Design proposals](./README.md) · [Benchmark](../../scripts/gguf/bench.py) · [Raw samples](./2026-12-27-blood-gguf.json)

The [Blood reader](../../src/drove/_gguf/main.blood) cut the median time
to display Qwen4's configuration by 42% on Linux. Large tokenizer tables
account for most of the savings. On a tiny header, Python finished before
either native helper could start. Drove now uses
[Blood by default](../configuration.md#blood-gguf-reader).

## Integrated reader

In the initial opt-in trial, `drove -v models config` ran against two installed models
with their sidecars, auto-tuning and prompt caching enabled. Each command
started a new process. The test alternated which reader ran first, compared
stdout byte for byte and required one successful Blood scan per native run.
These are median times for 20 warm runs per reader on Linux x86-64.

| Model | Python | Blood |
| --- | ---: | ---: |
| Granite 4.0 Micro | 501 ms | 395 ms |
| Qwen4 35B A3B | 694 ms | 403 ms |

With the Python scans disabled, all 13 local GGUF files matched the Python
results for metadata, sliding-window detection and shard totals. Tuning
previews and `integrate pi --dry-run` also matched for both models. Granite
served identical replies through both the Go and Python proxies with
streaming on and off.
This tests correctness during model loading. It does not measure token speed.

## What changed in the experiment

With auto-tuning and prompt caching enabled, [model configuration](../../src/drove/cli/models.py)
reads the model metadata and checks for sliding-window attention. The
[Python fallback](../../src/drove/gguf.py) can walk a large vocabulary twice
if the window key is absent or comes after the vocabulary.

The three candidates collect both answers in one pass. Each skips token
strings by length, keeps selected text and positive integer settings, and
locates the tensor table. The Python candidate also unpacks string lengths
in a local loop. Blood and [Go](../../scripts/gguf/reader.go) each run as a
fresh process with a read-only memory map. Python applies the same
architecture selection and tensor sizing rules to all three results.

## Prototype measurements

Median milliseconds per file, including helper startup, JSON transfer and
tensor sizing. The synthetic vocabulary has 150,000 strings. Both local
models use Q4_K_M weights.

| Metadata and sliding-window check | Original Python | Single-pass Python | Go | Blood |
| --- | ---: | ---: | ---: | ---: |
| Tiny header | 0.09 | 0.09 | 1.86 | 0.83 |
| No window key | 93.85 | 14.30 | 3.90 | 2.15 |
| Window key before vocabulary | 47.67 | 14.38 | 3.71 | 1.91 |
| Window key after vocabulary | 94.17 | 14.25 | 3.57 | 1.96 |
| Granite 4.0 Micro | 129.03 | 18.91 | 4.82 | 2.45 |
| Qwen4 35B A3B | 321.13 | 48.04 | 6.73 | 4.04 |

The original [CLI benchmark](../../scripts/gguf/cli.py) ran all four readers
through a test adapter, starting a new process for each command. Times include
imports, hardware and runtime probes, tuning and output. The table shows
median / p95 milliseconds.

| `drove models config` | Original Python | Single-pass Python | Go | Blood |
| --- | ---: | ---: | ---: | ---: |
| Granite 4.0 Micro | 514 / 604 | 400 / 462 | 393 / 439 | 389 / 447 |
| Qwen4 35B A3B | 711 / 835 | 442 / 508 | 410 / 486 | 400 / 445 |

Blood saved another 42 ms over optimized Python on Qwen4. The smaller
differences between Go and Blood fall within the run-to-run variation of
the whole command. A useful next test would compare batches of models on
Apple Silicon and Linux, including the cost of starting a helper for small
shards and projectors.

These are warm filesystem measurements on one Linux x86-64 machine with
an AMD Ryzen 9 3900X, Python 3.14.4, Go 1.27.5, Blood 0.0.25 and Clang 21.
The benchmark rotates the starting reader after a warmup and records 24
samples per cell in this run. The p95 is the second slowest sample.
The measurements exclude compilation, model loading and inference.

## Reproduce from a checkout

Use the [development setup](../contributing.md#set-up-a-checkout) and
[Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25)
with its platform compiler prerequisites. Run from the repository root.
The default is 20 repetitions. Both commands work without downloaded models.

```sh
mkdir -p build
uv run --locked python -m scripts.gguf.bench --repeats 24 > build/gguf.json
uv run --locked python -m scripts.gguf.bench --cli --repeats 24 > build/gguf-cli.json
```

Append paths to local GGUF files to include them in the first command.
With `--cli`, supplied files replace the default synthetic no-window case.
The benchmark runs the Drove entry point directly with the Python fallback
(`drove`) and a fresh Blood build (`blood`). The single-pass Python and Go
prototypes use the test adapter.
Each file is measured separately. The CLI uses a temporary home and copies
only the header and tensor table into a sparse file of the same size, with
auto-tuning and prompt caching enabled. It ignores user sidecars and
disables update checks. Use complete files that will stay unchanged during
the run.

The harness builds both helpers in a temporary directory, checks malformed
inputs and compares the parsed metadata and sliding-window flag against
Drove. It also checks each timed result, including byte-for-byte CLI stdout
in command mode. A mismatch or failed process stops the run. Progress goes
to stderr. The JSON report on stdout includes file names and timings, so
check the names before sharing.

To run the Blood reader independently, build it once from the checkout.

```sh
make build-blood-gguf
build/gguf-blood /path/to/model.gguf
```

It prints one JSON object with the selected strings, integer settings,
sliding-window flag, tensor count and byte offset of the tensor table.
The strings can include a model's chat template. An unsupported or truncated
metadata section produces `null`. File access errors exit with a nonzero status.
