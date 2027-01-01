# Go chat frontend

[Go chat guide](../../docs/go-migration.md) · [CLI reference](../../docs/commands/chat.md#go-chat-frontend) · [Chat controls](../../docs/commands/chat.md#chat-controls) · [Migration epic](https://github.com/cleanunicorn/drove/issues/301)

The Go frontend powers interactive `drove chat` and its startup model picker on
Linux and macOS. Only source builds require **Go 1.25 or newer**. The same binary
also provides the `drove observe` request browser (`drove-chat observe`) and
the pickers for downloads and the guided `drove integrate` (`drove-chat pick`
and `drove-chat checklist`); see
[the Go guide](../../docs/go-migration.md#request-browser-and-download-picker).

## Start chat

```sh
drove chat
```

Append a model name to skip the picker, or use `--continue` to reopen the
last saved conversation for this directory. The standard endpoint, system
prompt and tool policy options apply. Both stdin and stdout must be TTYs.
For scripts, [headless chat](../../docs/commands/chat.md#headless-chat) skips the Go
frontend and never requires or builds the client.

## Build and install

`make install` tries a [matching prebuilt client](../../docs/go-migration.md#prebuilt-binaries-and-go-requirement)
before compiling the sources included in the Python package. If a local build
needs Go, setup offers to install it. You can also install or upgrade Go with
`make install-go`. Direct uv installs and upgrades prepare the client on the first
interactive launch if needed. The first build may download Go dependencies.
The executable is cached under `~/.cache/drove/chat/` by platform and source
revision.

If no client is available and Go 1.25+ is missing or the build fails,
`drove chat` exits with instructions
to run `make install-go` (or install from https://go.dev/dl/).

To test a specific build from a checkout without installing it, run

```sh
make build-go-chat
DROVE_CHAT_BIN="$PWD/build/drove-chat" uv run drove chat
```

An absolute `DROVE_CHAT_BIN` overrides all other builds. A standalone client
at `~/.local/bin/drove-chat` takes precedence over the bundled build. You can
install or refresh this standalone copy with `make install-go-chat`. Keep it
in sync with the Python controller after upgrades. Only use a trusted
executable because it receives the conversation and handles tool approvals.

## Controls

| Task | Keyboard |
| --- | --- |
| Command palette | **Ctrl+P** opens or closes the palette. Type to filter, move with **↑/↓**, choose with **Enter**, and go back with **Esc**. |
| Compose | **Enter** sends or queues. **Shift+Enter**, **Alt+Enter** or **Ctrl+J** inserts a newline ([if Shift+Enter sends instead](../../docs/commands/chat-controls.md#shiftenter-sends-the-message)). **Tab** completes a command or file mention. |
| Recall | **↑** and **↓** at the first and last lines recall messages. **↑** in an empty composer takes back the latest queued message. **Ctrl+R** searches history. |
| Navigate | **PgUp/PgDn** scroll. **Ctrl+End** follows output. **Alt+↑/↓** jumps between your messages. **Alt+←/→** selects a failed command. |
| Find and copy | **Ctrl+F** opens search. **Tab** moves focus. On a focused message **Ctrl+Y** copies text and **Ctrl+B** opens the code picker. |
| Inspect | **F1** shows help. **F2** toggles the side pane at 120 columns or wider and opens stats on smaller terminals. Click a tool row or **[?]** to see its [purpose, arguments and output](../../docs/commands/chat-tools.md#inspect-tool-output). **Ctrl+O** toggles all tool rows, and `/blocks` expands or collapses all existing and new tool, shell, batch and thinking blocks. **Ctrl+]** switches to Bash and back. |
| Change model | Type `/model` and filter. **Enter** continues the conversation. **Ctrl+N** starts a fresh one. |
| Manage sessions | Type `/sessions` and filter. **Ctrl+T** switches directory scope. **Ctrl+R** renames. **Ctrl+X** twice deletes the selected conversation. |
| Change theme | Type `/theme` and use **↑/↓** to preview. **Enter** saves and **Esc** restores the original. |
| Stop or quit | **Esc** closes suggestions or a prompt first, then stops the reply. **Ctrl+Q** quits. |

In an approval prompt, scroll to review the full command or diff.
**y** allows once or until the shell closes with **Ask once per shell**.
**n** or **Esc** denies. Where offered, **s** grants
the displayed scope for this session and **a** saves it. For the
[interactive shell](../../docs/commands/chat-tools.md#interactive-shell), **s** lasts until
that shell closes. **g** enables **Allow all** for this chat, including
interactive Bash and private URL fetches, subject to your category and
tool settings. Bracketed paste cannot grant approval.
If a request arrives while you're typing, a draft is restored during
an approval prompt, or you press **Ctrl+P** during approval, keystrokes
stay in the composer.
**Tab** moves focus to the request before grant shortcuts become active.
**Esc** still denies it. You can also click a choice.

If you press **Enter** immediately after a paste, Go waits for the clipboard
or file check before sending. If an attachment fails, check your draft and
press **Enter** again when ready. **Esc** and **Ctrl+Q** remain available
during image lookups.

### Command palette

Press **Ctrl+P** while composing or while a reply streams. The palette
searches local actions, slash commands, aliases and available skills.
Entries marked **Edit** prepare a command in an empty composer for review.
Press **Enter** in the composer to run it. Closing the palette with **Esc**
keeps your draft and leaves the reply running.

- **Conversation outline** jumps to a prompt, reply, tool or error.
  **Message actions** can copy source text, prepare an edit as a new
  message or bookmark an entry. Search the outline for `bookmark` to
  find starred entries. Bookmarks clear when the transcript resets.
- **Workspace explorer** browses folders from the same file list as
  `@`. Type to search the current folder and its descendants. Choosing
  a file inserts its path at the cursor. No file contents are attached.
- **Checkpoints** offers `/diff` and `/diff all`. Once queued and active
  turns finish, select a prompt to prepare `/undo N`. Check the command
  before pressing **Enter**. It rewinds the chat and can restore files
  when the selected prompt has an available snapshot. If you change
  conversations or start another turn, select a fresh checkpoint.
- **Live inference dashboard** samples stream events per second. Events
  include reasoning, reply text and tool arguments. Streams shorter than
  a second show an event count without a rate. The last request shows
  reported usage, speed, first-token latency and cost when available.
- **Model parameters** lets you set temperature or top P for chat
  requests to the current model. Choose a preset or type a value.
  **Use model default** removes an override. These overrides clear on
  exit. The existing `/effort` and `/thinking` settings persist, and
  the thinking display preference applies across models.
- **Start countdown timer** accepts a preset or a duration such as
  `30s`, `5m` or `1h15m`. **Start stopwatch** measures elapsed time.
  Reopen the palette to pause, resume or clear either clock.
- **Side pane sections** collapses or expands individual side pane sections
  (**Context**, **Last request**, **Plan**, **Tools**, **Session**, **Workspace**)
  from the keyboard. You can also click any section heading in the side pane, or
  click **Full plan · /plan** (or run `/plan`) to view the full plan in a wide dialog.
- **Compact layout** hides extra guidance and separators. Drag the
  side pane's left border to resize it. Layout and clocks last until
  you exit the Go client.

### Code blocks

Click **Copy** or **Expand** on a block header. From the keyboard,
open **Code blocks** in the palette to use the focused message or
find the latest message with code. For multiple blocks, use **↑/↓**
to choose, **Enter** to copy or **v** to expand.

In the full-screen viewer, **↑/↓** and **PgUp/PgDn** scroll, **←/→**
pan horizontally, **w** toggles wrapping and **n** toggles line numbers.
**c** or **Ctrl+Y** copies the original source. **Esc** returns to the
previous view. Opening a block during a reply captures the code so far.
Reopen it to see later changes.

### Permissions editor

The Go `/permissions` dialog lists Allow all, the categories and your rules.
**↑/↓** selects a line and **←/→** changes it. **Enter** opens a category's
tools or edits a rule. Press **n** to add a rule and **x** to remove one or
reset a setting. You can also click. While editing a rule,
**Tab/Shift+Tab** cycles through tools. Type the directory, exact shell
command or HTTP(S) origin. For a fetch rule **Ctrl+T** toggles private
addresses. **Enter** saves the rule to the draft and **Esc** cancels the
edit. Outside an edit, **a** toggles Allow all, **Ctrl+S** applies the
draft to the current conversation and **Esc** discards it. **Ctrl+D** applies
the draft and saves **Allow all** and the category and tool settings as
defaults. Rules stay with the conversation and its forks. Python validates
the whole draft before changing the policy.

## Runtime and recovery

The Python CLI starts the client and passes it one end of a private socket
pair. Bubble Tea handles input, scrolling and screen updates. Go renders
Markdown using Glamour. Python handles the endpoint, model requests, command
dispatch, tools, grants, snapshots, history and session persistence.
The Go client needs no listening port. Launch it through `drove chat`.

The client acknowledges visible tips and reports local actions such as opening
the palette by feature name over the same socket. Python tracks the three uses
needed to retire each tip. With older standalone clients, Python skips tips
for actions those clients cannot report. Run `make install-go-chat` to refresh
a standalone build.

An invalid override or incompatible client produces a CLI error. Rebuild
the client with `make install-go-chat` or clear `DROVE_CHAT_BIN`. If the
terminal disconnects, the controller ends the turn without replaying work.
Check saved history and file changes before retrying. Quitting while a
completed reply is being saved waits for its workspace snapshot and session
write. Unsent drafts and queued messages are transient.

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
DROVE_CHAT_BIN="$PWD/build/drove-chat" uv run pytest tests/test_go_screens*.py tests/test_go_observe_parity.py
```

`drove-chat observe-page` reads one JSON request on stdin and prints one page
of observe records, with no terminal. The parity tests run it and the Python
reader on the same temporary trees; update both readers together.
