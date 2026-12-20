# Moving Drove Chat to Go

[Docs](./README.md) · [Chat controls](../go/chat/README.md#controls) · [Migration epic](https://github.com/cleanunicorn/drove/issues/301)

Interactive `drove chat` and its startup model picker now use Go by default
on Linux and macOS. **Your saved conversations and configuration work in
both interfaces.** You can switch between Go and Python (Textual) without
converting files, downloading models again or restarting the server.

## Upgrade an existing installation

1. Let active tools and queued messages finish. Save any unsent draft
   elsewhere and quit with **Ctrl+Q**. Drafts and pending messages are
   temporary.
2. Use your usual [upgrade method](./operations.md#upgrade-drove).
   `drove upgrade` tracks GitHub's default branch. To stay on a particular
   checkout, run `drove upgrade --repo "$PWD"` or `make install` from its
   root. If you tried the preview client, [check for overrides](#updating-a-standalone-client)
   before launching chat.
3. Return to the directory where you started your conversation and run
   the following in an interactive terminal. If you used `--endpoint`,
   pass the same endpoint again.

   ```sh
   drove chat --continue
   ```

   This opens the latest saved session for that directory and endpoint,
   using its original model. To choose another conversation, start
   `drove chat` and use `/sessions`.

The Python package includes the matching Go sources. With Go 1.25 or
newer available, `make install` normally builds the client during setup.
Direct uv installs and `drove upgrade` build it on the first interactive
launch if needed. That build may download Go modules. Subsequent launches
reuse `~/.cache/drove/chat/` until the platform or bundled sources change.

## Verify the switch

Press **Ctrl+P** in the Go composer to open the command palette and
**Esc** to close it. Try **Conversation outline** in a resumed chat or
**Live inference dashboard** during a reply. To require Go for one launch,
run `drove chat --ui go` or `drove chat --ui go --continue`.
See the [Go controls](../go/chat/README.md#controls)
for shortcuts, approvals and the expanded code viewer. Terminal wrapping,
syntax colors and key handling can differ from Textual.

With the default settings, if no client is available and the build fails,
Drove warns and opens Python. Explicit `--ui go` or `DROVE_CHAT_UI=go`
turns that warning into an error. An invalid override, incompatible client
or disconnect also stops the launch or session. Drove never retries a
started turn in another interface. Check saved messages and workspace
changes before resending an interrupted request.

## Switch back to Python

To reopen the same saved conversation in Textual, quit and run this in the
same directory with the same endpoint.

```sh
drove chat --ui python --continue
```

Omit `--continue` for a new conversation. To keep using Python and skip
the Go build, set `export DROVE_CHAT_UI=python` in your shell profile.
The `--ui` flag overrides that setting for one run. Remove the export and
run `unset DROVE_CHAT_UI` to restore the default with automatic fallback.

## Updating a standalone client

If you installed an early Go build, upgrading Drove can leave that copy
in use. When Go is selected, Drove checks these locations in order.

1. `DROVE_CHAT_BIN`, which must be an absolute path to a trusted executable.
   An empty value is invalid. Use `unset DROVE_CHAT_BIN` to clear it.
2. An executable at `~/.local/bin/drove-chat`.
3. The cached or newly built client from the installed package.

For automatic updates, clear the override and move any standalone copy
out of the second location. To maintain a standalone copy, run
`make install-go-chat` from the checkout matching the installed Python
package. If you set a custom path, update that executable or clear the
override too. The client displays conversation contents and handles tool
approval prompts, so use only a build you trust.

## What moved and why

Go handles terminal input and rendering. In the [Linux streaming benchmark](./proposals/2026-12-19-tui-benchmark.md#integrated-go-client),
95th-percentile key latency during a 9.6-second simulated reply fell from
75.2 ms to 16.7 ms. Textual echoed idle keystrokes faster. The benchmark
excluded model inference and first-time compilation.

The [Python controller](./architecture.md#interactive-chat) still owns model
requests, tools, permission checks, snapshots and session storage.
[Headless chat](./cli.md#headless-chat), the server, the observer and the
download picker need no Go client.

The [model inventory experiment](../go/README.md) is independent.
`drove models list` still uses Python by default. With a trusted helper
configured, `DROVE_INVENTORY_IMPL=compare` checks both readers and shows
the Python result. `DROVE_INVENTORY_IMPL=go` tries Go and falls back to
Python if the read fails. Run `unset DROVE_INVENTORY_IMPL DROVE_GO_HELPER`
to restore the default. Each [future port](./proposals/2026-12-19-go-inventory.md#boundaries-for-future-ports)
has its own benchmark, compatibility checks and rollback decision.
