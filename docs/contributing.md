# Contributing

[Docs](./README.md) / Contributing

Use short-lived branches and pull requests targeting `main`. Read
[Release process](./deploy.md) for PR titles, changelog entries and releases, and
[Architecture](./architecture.md) for the code layout.

## Set up a checkout

Install [uv](https://docs.astral.sh/uv/) and **Go 1.25+** (or run
`make install-go`), then:

```bash
git clone https://github.com/cleanunicorn/drove.git
cd drove
git switch -c docs/your-change
```

Use a branch prefix matching the work: `feat/`, `fix/`, `docs/`, `refactor/`,
`perf/`, or `chore/`. The make targets sync the project environment and download
Python 3.14 if needed. `make install` installs a global CLI and is optional for
development. Tests fake backend processes, so they need no model downloads,
GPU, llama-server, or speech engine setup.

## GGUF reader

The [Blood reader](./configuration.md#blood-gguf-reader) lives in
[`src/drove/_gguf/`](../src/drove/_gguf/). To build and test it, put
[Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25)
and Clang on your PATH. Run the following from the repository root.

```bash
make test-blood-gguf
```

This builds the native binary, checks the Blood source and tests the default
CLI against Python using synthetic models. Use `make build-blood-gguf` for
just the build. Both targets expose the result at `build/gguf-blood`.
`uv run drove` automatically uses a matching build. Without a local compiler
or matching build, the rest of the test suite runs with the Python fallback.

## Make and verify a change

Keep each PR focused and add an entry under `## [Unreleased]` in
[CHANGELOG.md](../CHANGELOG.md), including documentation-only changes. Use the
appropriate Keep-a-Changelog group, such as `### Changed`, with a past-tense
bullet describing the user-visible impact.

```bash
make lint
make typecheck
make test
make cov        # optional, report-only coverage
```

`make test` runs the suite in parallel, one worker per CPU core.

For Python formatting, run `make fmt` before lint. Use the make targets rather
than invoking their underlying tools directly. The sanctioned exception for
a focused test is `uv run pytest tests/test_proxy.py` (or a test node within it).

For documentation changes, also check relative links, heading anchors, and
example commands against the CLI. Put each topic's full instructions in its
guide or reference, and link to them from onboarding. Keep current behavior
separate from [design proposals](./proposals/README.md).

When changing the CLI, update the [command index](./cli.md) and the
matching guide in [`docs/commands/`](./commands/). Group subcommands under
their parent command and include examples, defaults and any file changes.
Link new command families from the [README](../README.md#commands) and
[docs hub](./README.md#command-guides). Remove obsolete entries when renaming
or deleting commands.

Run `make docs-update` to regenerate the [CLI help page](./cli-help.md)
from Typer and check the handwritten guides. Only the help page is rewritten.
Use `make docs-check` for a read-only check. It also runs as part of `make test`.

### Document command defaults

Put each literal default in the matching command section. The checks compare
the following Markdown forms with the CLI.

- For options, use `` `--jobs N` (default `4`) ``. Use `on` or `off` for
  paired switches, such as `` `--offline` (default `off`) ``. Ordinary flags
  that are off unless supplied need no label.
- For positional arguments, use `` `PROFILE` defaults to `default` ``.
- For `observe web`, the default URL gives both `--host` and `--port`.
  Keep the form `` The default URL is `http://HOST:PORT` ``.

An example with an explicit value doesn't establish a default. Review
examples and behavior separately, including settings the handler resolves
from configuration, the environment or hardware detection.

## Open a pull request

Give every commit a Conventional Commits subject, push the branch, and open a
PR against `main`. Include what changed, why, and the checks you ran. Every PR
title must be a valid Conventional Commits string, for example:

```text
docs: clarify model naming in the quickstart
fix(proxy): handle a failed backend connection
```

The commits, not the PR title, decide the release. `docs:` does not trigger one.
`feat:` triggers a minor release; `fix:` and `perf:` trigger patches.
Breaking-change commit subjects or footers trigger a major release. See [Release process](./deploy.md) before choosing a type.

The PR Title, Check, and Install CI checks must pass. Check runs
`uv lock --check`, `make lint`, `make typecheck`, and `make test`, plus the
`go-chat` job (`gofmt`, `go vet`, `go test -race`, `make build-go-chat`, and
the PTY and parity tests that need the chat binary); run them locally first. Releases wait for
the same check on `main`. Maintainers merge PRs with a merge
commit, keeping the branch's commits. Never push directly to `main`, edit the project
version, or create release tags by hand.

[Docs](./README.md) · [Architecture](./architecture.md) · [Release process](./deploy.md)
