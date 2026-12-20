# Drove Chat in Go

[Docs](./README.md) · [Chat controls](../go/chat/README.md#controls) · [Migration epic](https://github.com/cleanunicorn/drove/issues/301)

Interactive `drove chat` and its startup model picker use Go exclusively on
Linux and macOS. The `drove observe` request browser and the quantization
picker in `drove models download` use Go by default, with the Python screens
as a fallback. The legacy Python (Textual) chat frontend has been removed.
**Your existing saved conversations and configuration continue to work without
changes.** You do not need to convert files, download models again, or restart
the server.

## Go requirement

Interactive `drove chat` requires **Go 1.25 or newer** locally to compile the
bundled Go terminal client from source.

- During `make install`, drove checks for Go 1.25+. If Go is missing or older,
  `make install` asks whether to install it now (via Homebrew on macOS when
  available, or an official SHA-256-verified archive from `go.dev` installed
  under `~/.local/share/drove/go` with symlinks in `~/.local/bin`) and then
  builds the chat client.
- To install or upgrade Go separately at any time, run `make install-go` (use
  `GO_FORCE=1` to upgrade an existing Go 1.25+ install) or install from
  [go.dev/dl](https://go.dev/dl/).
- For non-interactive installs, pass `DROVE_INSTALL_GO=1` to install Go
  automatically or `DROVE_INSTALL_GO=0` to skip it.
- [Headless chat](./cli.md#headless-chat) (`drove chat -p`), `drove serve`,
  `drove observe`, and `drove models download` do not require Go. Without it,
  `drove observe` and the download picker show their Python screens.

## Upgrade an existing installation

1. Let active tools and queued messages finish. Save any unsent draft
   elsewhere and quit with **Ctrl+Q**. Drafts and pending messages are
   temporary.
2. Use your usual [upgrade method](./operations.md#upgrade-drove).
   `drove upgrade` tracks GitHub's default branch. To stay on a particular
   checkout, run `drove upgrade --repo "$PWD"` or `make install` from its
   root. If you installed a standalone client earlier,
   [check for overrides](#updating-a-standalone-client) before launching chat.
3. Return to the directory where you started your conversation and run:

   ```sh
   drove chat --continue
   ```

   This opens the latest saved session for that directory and endpoint,
   using its original model. To choose another conversation, start
   `drove chat` and use `/sessions`.

The Python package includes the matching Go sources. With Go 1.25 or newer
available, `make install` builds the client during setup. Direct uv installs
and `drove upgrade` build it on the first interactive launch if needed. That
first build may download Go modules. Subsequent launches reuse
`~/.cache/drove/chat/` until the platform or bundled sources change.

## Verify the setup

Run `drove doctor` and check **Go (drove chat)** under **Backends**. Inside
`drove chat`, press **Ctrl+P** to open the command palette and **Esc** to
close it. See the [Go controls](../go/chat/README.md#controls) for shortcuts,
approvals, and the expanded code viewer.

If no client binary exists and Go 1.25+ is missing or the build fails,
`drove chat` exits with instructions to run `make install-go`. An invalid
`DROVE_CHAT_BIN` override, incompatible client, or disconnect stops the
launch or session without replaying work. Check saved messages and workspace
changes before resending an interrupted request.

## Updating a standalone client

If you installed a standalone Go build earlier, upgrading Drove can leave
that copy in use. Drove checks these locations in order:

1. `DROVE_CHAT_BIN`, which must be an absolute path to a trusted executable.
   An empty value is invalid. Use `unset DROVE_CHAT_BIN` to clear it.
2. An executable at `~/.local/bin/drove-chat`.
3. The cached or newly built client from the installed package.

For automatic updates, clear the override and remove any standalone copy at
`~/.local/bin/drove-chat`. To maintain a standalone copy, run
`make install-go-chat` from the checkout matching the installed Python
package. The client displays conversation contents and handles tool approval
prompts, so use only a build you trust.

## What moved and why

Go handles terminal input and rendering. In the [Linux streaming benchmark](./proposals/2026-12-19-tui-benchmark.md#integrated-go-client),
95th-percentile key latency during a 9.6-second simulated reply fell from
75.2 ms to 16.7 ms.

The [Python controller](./architecture.md#interactive-chat) still owns model
requests, tools, permission checks, snapshots, and session storage.
[Headless chat](./cli.md#headless-chat), the server and `drove observe web`
need no Go client.

## Request browser and download picker

`drove observe` and the quantization picker in `drove models download` run as
`drove-chat observe` and `drove-chat pick`, from the same client build as chat.
The Go browser reads the observe log directly from disk, read-only, using the
same order, paging and search rules as the Python reader. Python still builds
the picker's options, sizes and recommendation, and downloads the chosen files.

Each screen has its own switch, read on every launch:

| Variable | Values | Default |
| --- | --- | --- |
| `DROVE_OBSERVE_IMPL` | `auto`, `go`, `python` | `auto` |
| `DROVE_PICKER_IMPL` | `auto`, `go`, `python` | `auto` |

- `auto` uses Go in a terminal. If the client cannot be built or started, or a
  standalone `drove-chat` predates these screens, drove prints a warning and
  opens the Python screen instead. Without a terminal it uses Python silently.
- `go` never falls back: a missing or outdated client is an error.
- `python` always uses the Textual screen. Use it to switch back if the Go
  screen misbehaves. Nothing is converted, so there is nothing to undo.

If the Go screen fails after it has opened, drove reports the error rather
than opening a second screen.

The [model inventory experiment](../go/README.md) is independent.
`drove models list` still uses Python by default. With a trusted helper
configured, `DROVE_INVENTORY_IMPL=compare` checks both readers and shows
the Python result. `DROVE_INVENTORY_IMPL=go` tries Go and falls back to
Python if the read fails. Run `unset DROVE_INVENTORY_IMPL DROVE_GO_HELPER`
to restore the default.
