# Experimental model inventory

[Issue #301](https://github.com/cleanunicorn/drove/issues/301) starts with
one read-only operation. The helper is an optional developer build. The
Python package, installer and server have no Go dependency.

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
