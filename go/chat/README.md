# Go chat frontend

[CLI reference](../../docs/cli.md#go-chat-frontend) · [Chat controls](../../docs/cli.md#chat-controls) · [Migration epic](https://github.com/cleanunicorn/drove/issues/301)

The optional Go frontend takes over the terminal for `drove chat` and its
startup model picker. Python and Textual remain the default. This build is
independent of the [inventory helper](../README.md).

## Try it without installing

From the repository root on Linux or macOS with Go 1.25 or newer and uv,
start with an interactive terminal and a reachable model endpoint.

```sh
make build-go-chat
DROVE_CHAT_BIN="$PWD/build/drove-chat" uv run drove chat --ui go
```

Append a model name to skip the picker, or use `--continue` to reopen the
last saved conversation for this directory. The standard endpoint, system
prompt and tool policy options apply. Both stdin and stdout must be TTYs.
For scripts, use [headless chat](../../docs/cli.md#headless-chat).

## Install and switch

```sh
make install-go-chat
uv run drove chat --ui go
```

The install target builds the binary and copies it to
`~/.local/bin/drove-chat`. Set `DROVE_CHAT_UI=go` in your shell to use it
for subsequent interactive chats. An absolute `DROVE_CHAT_BIN` overrides
the installed binary. Choose only a build you trust. It receives the
conversation and handles approval decisions. The private protocol now uses
version 2 to acknowledge submissions and pastes. After updating the Python
CLI, rerun `make install-go-chat` from the same checkout or rebuild the
binary selected by `DROVE_CHAT_BIN`.

To return to Python, quit with **Ctrl+Q** and run the following in the same
directory. Both frontends use the same session files.

```sh
unset DROVE_CHAT_UI DROVE_CHAT_BIN
uv run drove chat --ui python --continue
```

Omit `--continue` for a new conversation. An explicit `--ui` overrides
`DROVE_CHAT_UI`. You can leave the binary installed.

## Controls

| Task | Keyboard |
| --- | --- |
| Compose | **Enter** sends or queues. **Shift+Enter**, **Alt+Enter** or **Ctrl+J** inserts a newline. **Tab** completes a command or file mention. |
| Recall | **↑** and **↓** at the first and last lines recall messages. **↑** in an empty composer takes back the latest queued message. **Ctrl+R** searches history. |
| Navigate | **PgUp/PgDn** scroll. **Ctrl+End** follows output. **Alt+↑/↓** jumps between your messages. **Alt+←/→** selects a failed command. |
| Find and copy | **Ctrl+F** opens search. **Tab** moves focus. On a focused message **Ctrl+Y** copies text and **Ctrl+B** copies code. |
| Inspect | **F1** shows help. **F2** toggles the side pane at 120 columns or wider and opens stats on smaller terminals. **Ctrl+O** toggles tool output. |
| Change model | Type `/model` and filter. **Enter** continues the conversation. **Ctrl+N** starts a fresh one. |
| Manage sessions | Type `/sessions` and filter. **Ctrl+T** switches directory scope. **Ctrl+R** renames. **Ctrl+X** twice deletes the selected conversation. |
| Change theme | Type `/theme` and use **↑/↓** to preview. **Enter** saves and **Esc** restores the original. |
| Stop or quit | **Esc** closes suggestions or a prompt first, then stops the reply. **Ctrl+Q** quits. |

In an approval prompt, scroll to review the full arguments or diff.
**y** allows once and **n** or **Esc** denies. Where offered, **s** grants
the displayed scope for this session and **a** saves it. **g** allows
all tools for this chat, including file changes, commands and private
URL fetches. Bracketed paste cannot grant approval.
If a request arrives while you're typing or a draft is restored during
an approval prompt, you can keep typing in the composer.
**Tab** moves focus to the request before grant shortcuts become active.
**Esc** still denies it. You can also click a choice.

If you press **Enter** immediately after a paste, Go waits for the clipboard
or file check before sending. If an attachment fails, check your draft and
press **Enter** again when ready. **Esc** and **Ctrl+Q** remain available
during image lookups.

### Permissions editor

The Go `/permissions` dialog uses a keyboard editor. Press **n** to add,
**↑/↓** and **Enter** to edit or **x** to remove a rule. During editing,
**Tab/Shift+Tab** cycles through tools. Type the directory, exact shell
command or HTTP(S) origin. For a fetch rule **Ctrl+T** toggles private
addresses. **Enter** saves the rule to the draft and **Esc** cancels the
edit. Outside an edit, **a** toggles Allow all, **Ctrl+S** applies the
draft to the current conversation and **Esc** discards it. Python validates
the submitted rules together before changing the policy.

## Runtime and recovery

The Python CLI starts the client and passes it one end of a private socket
pair. Bubble Tea handles input, scrolling and screen updates. Go renders
Markdown using Glamour. Wrapping, highlights and keyboard sequences can
differ from Textual. Python handles the endpoint, model requests, command
dispatch, tools, grants, snapshots, history and session persistence.
The Python controller still imports Textual for shared state and dialog
definitions. It starts no Textual screen or renderer when using Go.
The Go client needs no listening port. Launch it through `drove chat`.

An unavailable or incompatible client produces a CLI error. Rebuild it or
switch to Python. If the terminal disconnects, the controller shuts down
the turn and does not replay pending work in a different UI. Check saved
history and file changes before retrying. Quitting while a completed reply
is being saved waits for its workspace snapshot and session write. Unsent
drafts and queued messages are transient.

[Integrated terminal measurements](../../docs/proposals/2026-12-19-tui-benchmark.md#integrated-go-client)
include the Python controller in the timing, CPU and memory figures.

## Test locally

The Go unit tests run in this nested module. The PTY tests start the
compiled frontend with the Python controller, temporary sessions and a
loopback model fixture. They need no downloaded models.

```sh
go -C go/chat test -race ./...
go -C go/chat vet ./...
make build-go-chat
DROVE_CHAT_BIN="$PWD/build/drove-chat" uv run pytest tests/test_go_chat_*.py tests/test_go_dialogs.py tests/test_go_transport.py
```
