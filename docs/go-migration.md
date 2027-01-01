# Drove Chat in Go

[Docs](./README.md) · [Chat controls](../go/chat/README.md#controls) · [Migration epic](https://github.com/cleanunicorn/drove/issues/301)

Interactive `drove chat`, its startup model picker, the `drove observe` request
browser, and the quantization picker in `drove models download` all use the Go
client (`drove-chat`) on Linux and macOS. The legacy Python (Textual) screens
and `textual` dependency have been removed. When no Go client is available,
`drove models download` falls back to a plain numbered prompt and
`drove observe web` remains available in any browser.
**Your existing saved conversations and configuration continue to work without
changes.** You do not need to convert files, download models again, or restart
the server.

## Prebuilt binaries and Go requirement

Tagged releases attach prebuilt `drove-chat` and `drove-proxy` archives for
Linux and macOS (`amd64` and `arm64`) along with `drove-binaries-manifest.json`
and `SHA256SUMS.txt`. On first launch, Drove tries to download the matching
release archive, verifies both its SHA-256 checksum and that its bundled Go
source digest matches your installed version, and caches it under
`~/.cache/drove/`.

If a matching prebuilt binary is unavailable (for example, offline, on a
commit whose Go sources differ from the latest release, or with
`DROVE_NO_PREBUILT_BINARIES=1`), Drove falls back to compiling the bundled Go
sources locally with **Go 1.25 or newer**:

- If the release check times out, Drove skips it for an hour, so later starts do
  not wait again. The server keeps checking if Go is missing, because it cannot
  start without `drove-proxy`. To retry sooner, delete `.release-timeout` from the version's
  folder in `~/.cache/drove/chat/` or `~/.cache/drove/proxy/`.
- If the chat client needs a local build, `make install` checks for Go 1.25+.
  If Go is missing or older,
  `make install` asks whether to install it now (via Homebrew on macOS when
  available, or an official SHA-256-verified archive from `go.dev` installed
  under `~/.local/share/drove/go` with symlinks in `~/.local/bin`) and then
  builds the chat client.
- For non-interactive installs, pass `DROVE_INSTALL_GO=1` to install Go
  automatically or `DROVE_INSTALL_GO=0` to skip it.
- `drove serve` needs `drove-proxy`, from a release or a local build.
- [Headless chat](./commands/chat.md#headless-chat) (`drove chat -p`),
  `drove observe web`, and `drove models download` do not require a local Go
  compiler.

### Install Go separately

Run `make install-go` from the checkout or install Go from
[go.dev/dl](https://go.dev/dl/). If Go 1.25+ is already available, the
installer leaves it in place. Use `make install-go GO_FORCE=1` to upgrade it.

`make install-go` tries Drove's Python first, then `python3` on your `PATH`,
then `uv` if neither interpreter is available. Only archive installs require
Python's `tarfile.data_filter`, included in Python 3.12 and later. If the
filter is missing, the installer stops before downloading from go.dev.
Run `make install` first to use Drove's Python 3.14.

## Upgrade an existing installation

1. Let active tools and queued messages finish. Save any unsent draft
   elsewhere and quit with **Ctrl+Q**. Drafts and pending messages are
   temporary.
2. Use your usual [upgrade method](./operations.md#upgrade-drove).
   `drove upgrade` installs the latest GitHub release. To stay on a particular
   checkout, run `drove upgrade --repo "$PWD"` or `make install` from its
   root. If you installed a standalone client earlier,
   [check for overrides](#updating-standalone-binaries) before launching chat.
3. Return to the directory where you started your conversation and run:

   ```sh
   drove chat --continue
   ```

   This opens the latest saved session for that directory and endpoint,
   using its original model. To choose another conversation, start
   `drove chat` and use `/sessions`.

The Python package includes the matching Go sources. `make install` prepares
the client during setup. Direct uv installs and `drove upgrade` download or
build it on the first interactive launch if needed. That
first build may download Go modules. Subsequent launches reuse
`~/.cache/drove/chat/` until the platform or bundled sources change.

## Verify the setup

Run [`drove doctor`](./commands/doctor.md#follow-up-on-warnings) and check
**Chat client** under **Backends**. **Go compiler** only matters for source builds. Inside
`drove chat`, press **Ctrl+P** to open the command palette and **Esc** to
close it. See the [Go controls](../go/chat/README.md#controls) for shortcuts,
approvals, and the expanded code viewer.

If no client binary exists and Go 1.25+ is missing or the build fails,
`drove chat` exits with instructions to run `make install-go`. An invalid
`DROVE_CHAT_BIN` override, incompatible client, or disconnect stops the
launch or session without replaying work. Check saved messages and workspace
changes before resending an interrupted request.

## Updating standalone binaries

If you installed a standalone Go build earlier, upgrading Drove can leave
that copy in use. Drove checks these locations in order:

1. `DROVE_CHAT_BIN`, which must be an absolute path to a trusted executable.
   An empty value is invalid. Use `unset DROVE_CHAT_BIN` to clear it.
2. An executable at `~/.local/bin/drove-chat`.
3. The matching cached client, a verified release download or a local build.

For automatic updates, clear the override and remove any standalone copy at
`~/.local/bin/drove-chat`. To maintain a standalone copy, run
`make install-go-chat` from the checkout matching the installed Python
package. The client displays conversation contents and handles tool approval
prompts, so use only a build you trust.

The server looks for `drove-proxy` the same way, using `DROVE_PROXY_BIN` and
`~/.local/bin/drove-proxy`. It checks the standalone copy with `--source-digest`.
Different sources or an older build that rejects this flag produce a warning.
If the check fails for another reason or takes longer than five seconds,
the server cannot start and `drove upgrade` leaves a running service alone.
Remove that copy or run `make install-go-proxy` from a matching checkout.

## What moved and why

Go handles terminal input and rendering. In the [Linux streaming benchmark](./proposals/2026-12-19-tui-benchmark.md#integrated-go-client),
95th-percentile key latency during a 9.6-second simulated reply fell from
75.2 ms to 16.7 ms.

The [Python controller](./architecture.md#interactive-chat) still owns model
requests, tools, permission checks, snapshots, and session storage.
[Headless chat](./commands/chat.md#headless-chat), the server and `drove observe web`
need no Go chat client.

## Request browser and download picker

`drove observe` and the quantization picker in `drove models download` run as
`drove-chat observe` and `drove-chat pick`, from the same client build as chat.
The Go browser reads the observe log directly from disk, read-only, using the
same order, paging and search rules as the Python reader. Python still builds
the picker's options, sizes and recommendation, and downloads the chosen files.

- `drove observe` requires an interactive terminal and `drove-chat`. Use
  `drove observe web` when running without a terminal or Go client.
- `drove models download` falls back to a plain numbered terminal prompt if
  `drove-chat` cannot be downloaded or built. If the Go picker fails after it
  has opened, drove reports the error rather than opening a second prompt.
- The [guided `drove integrate`](./commands/integrate.md#guided-setup) uses
  `drove-chat pick` and `drove-chat checklist`, with the same fallback.
