# Experimental model inventory

The inventory helper is an optional developer build for one read-only
operation in [issue #301](https://github.com/cleanunicorn/drove/issues/301).
`drove models list` uses Python by default. Installing or updating the
[Go chat frontend](../docs/go-migration.md) leaves this choice unchanged.

From the checkout on Linux or macOS with Go 1.25 or newer and uv installed,

```bash
mkdir -p build
go -C go test ./...
go -C go build -o "$PWD/build/drove-helper" ./cmd/drove-helper
DROVE_TEST_GO_HELPER="$PWD/build/drove-helper" uv run pytest tests/test_inventory_parity.py
```

The parity tests compare the binary directly with `ModelStore.inventory()`
on temporary trees. They need no weights, network service or GPU. An unset
`DROVE_TEST_GO_HELPER` skips the binary tests. An invalid path fails them.

## Protocol

Run `drove-helper inventory` once per listing. Write a UTF-8 JSON request of
at most 64 KiB to stdin and close it. The root must be absolute.

```json
{"version":1,"root":"/example/models"}
```

Exit zero gives one ordered JSON snapshot on stdout. Primary paths are
relative to the supplied root. A missing store gives two empty lists.

```json
{"version":1,"entries":[{"name":"org/demo","primary":"org/demo/model.gguf","total_bytes":4}],"incomplete":["partial"]}
```

Discard all output on a nonzero exit. Unsupported inputs include metadata
larger than 8 MiB per file, primary paths that cannot be represented in UTF-8,
and ambiguous manifest versions. Always update the shared fixtures when
changing Python inventory rules or the Go implementation.

## Compare with Python

Only run a helper you trust. Use an absolute executable path and scope the
settings to one command. With neither variable set, the CLI runs Python
without looking for the helper.

```bash
DROVE_GO_HELPER="$PWD/build/drove-helper" DROVE_INVENTORY_IMPL=compare uv run drove models list
```

Compare mode runs each reader once and always displays the Python result.
Only differences and failures produce a warning on stderr. A difference
reports the affected lists and counts, omitting filenames and paths.
A download in progress can change the directory between scans. Verify any
difference on a stable copy before treating it as a bug.

## Use Go for one listing

After building the helper, run the following from the same directory.

```bash
DROVE_GO_HELPER="$PWD/build/drove-helper" DROVE_INVENTORY_IMPL=go uv run drove models list --verbose
```

The Python CLI checks the reply before using it. A missing helper, nonzero
exit, invalid snapshot, reply over 8 MiB or exchange lasting over 10 seconds
causes a short warning and a fresh Python scan. No partial result is displayed.
The CLI still uses Python for capability detection, formatting and download
details. Neither mode changes completion, serving, chat or model mutations.

The inline settings expire after the command. If you exported the variables,
return to Python immediately with `unset DROVE_INVENTORY_IMPL DROVE_GO_HELPER`
or override the mode for one command with
`DROVE_INVENTORY_IMPL=python uv run drove models list`. No service restart,
cache cleanup or reinstall is needed.

To exercise the helper, rollback and error handling alongside the direct
comparisons, run

```bash
DROVE_TEST_GO_HELPER="$PWD/build/drove-helper" uv run pytest tests/test_inventory_parity.py tests/test_cli_inventory.py
```

## Reproduce the benchmark

From a checkout containing the history of the original Python CLI, build
the helper above and extract the original sources into a fresh directory.

```bash
original="$(mktemp -d)"
git archive 3206bf9c998efb842c075fc932983a732342e157 src | tar -xf - -C "$original"
uv run --locked python scripts/bench_inventory.py \
  --original-src "$original/src" --helper "$PWD/build/drove-helper" \
  --repeats 30 > build/inventory.json
```

The [benchmark](../scripts/bench_inventory.py) compares the original two scans,
one Python scan and one Go scan on temporary stores with 0, 10 and 1,000
model directories. Each contains one four-byte GGUF placeholder. The command
starts a fresh CLI for every timed listing and rotates the order of the three
implementations. Output must agree byte for byte and stderr must be empty,
so a fallback fails the benchmark. The first run is recorded separately.
Repeated runs share the OS file cache.

The scan-only timings exclude Python imports and rendering but include
launching the helper, exchanging JSON and validating the response. A separate
invocation estimates peak combined RSS by sampling the CLI and children.
Sampling may miss a short-lived child or count shared pages more than once.
The JSON includes raw samples, medians, nearest-rank p95, environment and
helper size. Use `--sizes 0 10 --repeats 1` for a quick smoke test.

A manual run of the [Inventory workflow](../.github/workflows/inventory.yml)
also saves the JSON as a separate artifact per platform. Pull requests run
the correctness tests and skip the timed benchmark.

## Experimental server status client

The same `drove-helper` binary includes a standalone read-only client for
`GET /status` (`drove-helper status`), which works with both the default Go
streaming proxy and the Python proxy without changing the `/status` contract.
`drove server status` still uses Python by default.

The Go helper sources are bundled with the Python package and built
automatically on first use (cached under `~/.cache/drove/helper/`) when Go
1.25+ is installed; `make install` pre-builds the cached helper as well. To
install a standalone copy into `~/.local/bin/drove-helper`, run
`make install-go-helper`.

Run a standalone build directly (skipping Python startup entirely):

```bash
make build-go-helper
"$PWD/build/drove-helper" status --verbose
"$PWD/build/drove-helper" status --watch 2
```

Flags match `drove server status`: `--config`/`-c`, `--host`, `--port`,
`--verbose`/`-V`, and `--watch`/`-w [seconds]`. Configuration follows the
same precedence (`--host`/`--port` > `DROVE_LISTEN_HOST`/`DROVE_LISTEN_PORT` >
TOML file > defaults), rewriting `0.0.0.0` to `127.0.0.1`. In interactive TTY
`--watch` mode, the Go client renders the Drove logo banner (respecting
`DROVE_LOGO`, `DROVE_LOGO_ANIMATION`, and terminal height so verbose reports
stay visible); non-TTY output matches Python byte for byte.

### Opt-in CLI dispatch and rollback

To compare or opt into Go through `drove server status`, set
`DROVE_STATUS_IMPL`. Drove resolves the binary in order: `DROVE_GO_HELPER`
(explicit absolute executable path), `~/.local/bin/drove-helper`, or the
auto-built cached helper under `~/.cache/drove/helper/`:

```bash
# Compare one-shot output with Python (always renders Python; warns on mismatch)
DROVE_STATUS_IMPL=compare uv run drove server status

# Delegate `drove server status` to the bundled Go helper
DROVE_STATUS_IMPL=go uv run drove server status --verbose
```

`compare` mode supports one-shot invocations only (`--watch` warns and runs
Python). In one-shot `go` mode, an unavailable or invalid helper, timeout
(>10s), oversized reply (>4 MiB), or unexpected exit/output discards the
helper reply, emits a short warning on stderr, and falls back to Python.

Return to Python immediately with `unset DROVE_STATUS_IMPL DROVE_GO_HELPER`
or `DROVE_STATUS_IMPL=python`. No server restart or reinstall is required.

To run the cross-language loopback parity and CLI fallback tests:

```bash
DROVE_TEST_GO_HELPER="$PWD/build/drove-helper" uv run pytest tests/test_status_parity.py tests/test_cli_status_go.py
```
