# Chat controls and context

[Docs](../README.md) / [CLI reference](../cli.md) / [`drove chat`](./chat.md) / Controls

Press **F1** to see all [slash commands](./chat.md#chat-controls) and
shortcuts. **Ctrl+P** opens the [command palette](../../go/chat/README.md#command-palette),
where you can search actions, bookmark messages, browse files, inspect
checkpoints and view streaming statistics. Entries labeled **Edit** prepare
a draft for review. Press **Esc** to close the palette.

[Messages](#messages-and-queues) · [Images](#images) · [Search and copy](#chat-presentation-and-copying) ·
[Status](#side-pane) · [Reasoning](#reasoning-controls) · [Project context](#project-context) ·
[Commands and skills](#custom-commands-and-skills) · [Compaction](#compacting-the-context) ·
[Tools and permissions](./chat-tools.md)

## Messages and queues

| Key | Action in the composer |
| --- | --- |
| **Enter** | Send a message, or queue it while the model is replying. |
| **Shift+Enter**, **Alt+Enter**, **Ctrl+J** | Insert a newline. See [Shift+Enter](#shiftenter-sends-the-message) if it sends the message instead. |
| **Tab** | Complete a command or [file mention](./chat-tools.md#file-mentions-and-shell-commands). Otherwise move focus. |
| **↑**, **↓** | Recall previous and next messages at the first and last lines. Moving past the newest message restores your draft. |
| **Ctrl+R** | Search sent messages, newest first. Filter by typing, use **↑/↓** to choose, **Enter** to replace your draft, **Esc** to cancel. |
| **Ctrl+Z**, **Ctrl+Y** | Undo and redo edits to your draft. [`/undo`](./chat-tools.md#undo-file-changes-undo-and-diff) rewinds sent turns. |
| **Esc** | Close suggestions, decline an approval or stop a reply, depending on focus. |
| **Ctrl+]** | Switch between chat and [interactive Bash](./chat-tools.md#interactive-shell). Close any open prompt first. Programs keep running while you chat. |
| **Ctrl+Q** | Quit. **Ctrl+C** also quits from the composer. |

The input history file (`chat_history_file`, normally
`~/.local/share/drove/chat-history.json`) holds the last 500 sent messages
across models. Consecutive duplicates appear once. History includes `//`
escapes and `!` and `!!` commands as typed. Slash commands are excluded.
A missing or unreadable file starts an empty history.

Queued messages go out in order. **↑** in an empty composer takes the last
queued message back for editing. Choose **× cancel queued** to remove a
message. A stop or error pauses the queue. New input joins the queue until
you select **Resume queued**. Drafts and pending messages are temporary.
Starting a conversation with `/new` or `/clear`, or opening one through
`/sessions`, returns queued messages to the composer. With `/fork`, they
stay queued in the new copy.

### Shift+Enter sends the message

Chat asks the terminal to report Shift+Enter separately from Enter, using the
Kitty keyboard protocol or xterm's `modifyOtherKeys`. Drove turns this off
while you use the interactive shell and when you quit. Terminals that support
neither send an ordinary Enter. Use one of these instead:

- Press **Ctrl+J**, which works in every terminal. **Alt+Enter** also works
  unless the terminal uses it, as Windows Terminal does for full screen.
- Map Shift+Enter to a line feed (`\n`) in the terminal's settings. Chat inserts
  a newline for that character. In Windows Terminal, add this to `actions` in
  `settings.json`. It applies to every program in the terminal:

  ```json
  { "command": { "action": "sendInput", "input": "\n" }, "keys": "shift+enter" }
  ```

In tmux, add `set -s extended-keys on` to `tmux.conf`. The outer terminal must
support extended keys too.

### Stop a reply

Close any open menu or suggestion first, then press **Esc**. Drove saves the
partial reply and reasoning with a **Stopped** marker. A running foreground
shell command stops with its process group, retaining partial output. This
also stops background tasks launched by this turn, except a command the
model is waiting for. In that case the wait ends and the job continues.
Press **Esc twice within one second** to stop all background jobs, including
those from earlier turns. Other active tools can finish before chat stops.
See [background commands](./chat-tools.md#background-commands).
Run `/continue` to resume the model after pressing **Esc**, after a cancelled
or failed request, or after reopening a saved conversation.

### Notifications and tips

Replies longer than `chat_notify_after_seconds` (default 30) signal when
they finish, fail or start waiting for tool approval or the
[interactive shell](./chat-tools.md#interactive-shell). Stopping a reply
stays silent. `chat_notify` supports `bell` (default), `off` and `system`.
The last uses `notify-send` on Linux or `osascript` on macOS, with a bell
if the utility fails or is missing.

```bash
drove config chat_notify system
drove config chat_notify_after_seconds 60
```

Chat shows one tip on the welcome screen or below the message box. Each round
shows the available tips once in random order. The tip changes when you send a
message, run a command, click **×**, or wait 30 seconds. Dialogs, approvals and
autocomplete take priority. Compact layout hides tips.

After you use a feature **three times**, its tip leaves the rotation, even if a
different tip was showing. Reading or skipping a tip leaves its count unchanged.
For settings, only a change to the current value counts.
Use `/tips off` to hide all tips and `/tips` to reset the counts and start over.
Chat remembers progress across conversations and launches in `config.toml.tips.json`
beside your configuration file. A custom config gets its own `.tips.json` suffix.
Chats sharing a config check for updates when choosing their next tip.
Without a config path, progress lasts for the current run. If you finished or
disabled all the tips in an older version, use `/tips` to see the new ones.

## Images

Attach a file with `/image PATH`, paste or drop its path, or pass multiple
paths together. Quote paths containing spaces. For example, send this
command and then type a question about the two images.

```text
/image "before edit.png" after.png
```

- `/image` lists pending attachments. Click an attachment or focus it with
  **Tab** and press **Delete** to remove it. `/image clear` removes all.
- Drove checks file contents for PNG, JPEG, GIF or WebP and accepts files
  up to 10 MiB each. Save clipboard images to files before attaching them.
  When you press Enter after a paste, Drove waits for the file checks. If
  an attachment fails, review your draft before sending it again.
- The next message sends each image as an OpenAI `image_url` content part.
  Text is optional. If the endpoint lists the model without `vision`, chat
  keeps the draft or pauses the queue. Choose another model with `/model`
  or clear the attachments. Unknown capabilities allow sending.

Saved sessions keep images as files in a `<session-id>.assets/` directory beside
the session file, never as base64 inside it. Resuming shows each image as
`[image: name.png]` and sends it again with the conversation. Switching models
moves the images with the session, and deleting a session deletes them.

## Chat presentation and copying

Assistant replies render Markdown. User text, reasoning, errors and system
notes stay literal. Links are displayed without opening a browser. Expanded
[tool calls](./chat-tools.md#inspect-tool-output) explain the tool, label
the arguments and highlight recognized code and structured output. Use
`/blocks` (or `/blocks expand` / `/blocks collapse`) to expand or collapse all
existing and new tool, shell, parallel-batch and thinking blocks for the run.

- **PgUp/PgDn** scroll through the transcript. **Alt+↑/↓** jumps between
  messages you sent. Scrolling up pauses following. **Ctrl+End** or the
  **↓ Bottom** button follows new output again. This button reads
  **↓ new output** when more text has arrived below the visible area.
- **Ctrl+F** searches the transcript case-insensitively, including visible
  or folded reasoning, tool help, argument labels and values, output IDs,
  diffs and results. Matches count
  by message, thinking block or tool call. **Enter** or **F3** moves to an
  older match and **Shift+F3** or **Ctrl+J** to a newer one. A matching
  folded entry expands. **Esc** closes search. **Ctrl+F** reuses the query.
- Use **Tab** to focus a message. **Ctrl+Y** copies its original Markdown
  or, for a tool, its unformatted body.
  **Ctrl+B** opens the code picker. Choose a block with **↑/↓**, press
  **Enter** to copy without the fences or **v** to expand it. In the
  [code viewer](../../go/chat/README.md#code-blocks), use **w** to wrap,
  **n** for line numbers, **c** to copy and **Esc** to return.
- Selecting read-only text with the mouse automatically copies the rendered
  selection, including double and triple clicks. Selecting draft text leaves
  the clipboard alone. Drove sends an OSC52 clipboard request and tries the
  first available native utility (`pbcopy` on macOS, `wl-copy`, `xclip`,
  `xsel` or `clip.exe` on Linux). A dispatched copy can still be ignored by
  a remote terminal.

`/theme` opens a theme list beside the chat. Use ↑/↓ to preview a theme, Enter
to save it or Esc to restore the previous one. `/theme NAME` applies immediately.
The default `drove` theme uses a dark slate background with mint token totals,
blue generation speed and amber context warnings. If you have a saved theme,
use `/theme drove` to switch to the default. The saved theme also applies to
the model and download pickers and the observer. If Drove cannot save the
setting, it warns you and keeps the theme for the current session.

## Side pane

Use `/info` for the active model, session, usage, timing and warnings from
this run. The activity row reports the current phase and elapsed time. It
can show a cold start when a catalog check reports the model as unloaded.
Drove checks on first use and after a minute without a reply from that
model. A **no data** notice indicates a gap in streaming. The endpoint
supplies no percentage for model loading or reply generation.

When space permits, the header shows usage and the auto-compaction
threshold, for example `ctx 76% / 80%`. Hover for token counts. The warning
color appears within five percentage points of the threshold or at 95% if
auto-compaction is off. Drove takes `context_length` from `/v1/models`,
then uses the running model's window if a reply supplies one. Selecting
the active `/model` again refreshes the catalog value.

An unknown window size leaves the raw usage count. Without usage, no meter
appears. A new chat, model switch or stopped or failed reply resets it.
After [compaction](#compacting-the-context) or resume, a leading `~` marks
estimated usage until the next report. Sessions without saved usage wait
for the next reply.

On terminals at least 120 columns wide, **F2**, the **F2 pane** button or `/pane`
toggles the side pane. The pane replaces the header meter and keeps the composer
focused. Click any section heading (**Context**, **Last request**, **Plan**,
**Tools**, **Session**, or **Workspace**) to collapse or expand that section
without leaving the composer, or toggle sections from
**Ctrl+P → Side pane sections**. Plan items wrap cleanly inside the pane, and
`/plan` (or the pane's **Full plan · /plan** link) opens the complete plan in a
wide scrollable dialog. `/pane on` and `/pane off` set the saved preference (`tui_side_pane`)
at any width. In a narrower split, **F2** opens temporary statistics. **Esc** or
**F2** closes them without changing your layout or draft.

The pane puts **Generated** and **Last speed** together below the conversation
title and working directory. **Last speed** covers the most recent chat request.
When the pane is hidden, the title strip shows both readings if there's room.
The gauge spans the model's full window. Filled blocks show current usage
and a vertical tick marks the auto-compaction threshold. The number below
shows how many tokens remain
until that point, or how much space is left in the window if auto-compaction
is off. `/context` shows the exact threshold, what the
latest compaction archived and the active summary. [Compaction checks](#compacting-the-context)
run after replies and tool batches. Pending tool output can advance a check.

**Generated** adds the reported completion tokens of each chat request, including
tool calls. It excludes tool output, title requests and summaries. The total
survives compaction, model changes, resume and undo. A fork counts from the fork
point. A leading `≥` means some requests lacked usage or the session predates
these counters. Info shows how many requests reported a count.

**Last request** shows the last request's outcome, end time and
output count, plus the time to the first token of the entire turn. **Workspace**
shows snapshot and permission settings. When a turn runs a write or shell tool
with snapshots enabled, Drove counts changes since the pre-turn snapshot in
the background. The count can include changes made by other processes. If a
follow-up is ready to send or a new turn starts before the count is ready,
Drove leaves the count off the earlier summary.

When available, backend timings or completion counts supply **tok/s**.
Otherwise **chunks/s received** counts streamed text and reasoning events
per second for that request, excluding tool waits. **Ctrl+P → Live inference
dashboard** shows event rates including tool arguments.

## Reasoning controls

Use `/effort` or `/thinking` without an argument to inspect the setting.
Changes apply from the next request. The header and `/info` show selected
effort or disabled thinking.

| Command | Effect |
| --- | --- |
| `/effort low\|medium\|high` | Send `reasoning_effort` with each request while thinking is on. |
| `/effort off` | Clear the effort preference (default). |
| `/thinking off` | Send `chat_template_kwargs: {"enable_thinking": false}` and suppress the saved effort. |
| `/thinking on` | Let the model decide (default) and restore any saved effort. |
| `/thinking show\|fold\|hide` | Display reasoning in full, folded to one line (default) or hidden. |

Drove saves effort and thinking by model name in `tui_reasoning`. The
display choice applies to every model through `tui_thinking_display`.
Click a folded heading or press Enter on it to expand. Hidden reasoning is
still saved and can appear in exports. **Ctrl+P → Model parameters** also
offers temperature and top P overrides for the active model. Those clear on
exit.

The model's template must support these settings. `llama-server` passes
effort and `chat_template_kwargs` to the template. Templates that ignore
`enable_thinking` can keep thinking. MLX forwards supported template
arguments, ignores `reasoning_effort` and parses `<think>` blocks into
`reasoning_content`. If another API rejects `chat_template_kwargs`, leave
thinking on.

For experimental adaptive effort, set `DROVE_ADAPTIVE_REASONING` to a
comma-separated list of exact model IDs that accept `reasoning_effort`.
For example, `DROVE_ADAPTIVE_REASONING=qwen drove chat qwen` requests low
effort after a successful read-only batch and high effort after a tool
failure or recovery checkpoint. This is a hint. Explicit effort and
disabled thinking take precedence. Adaptive effort is off by default.

## Project context

For new conversations Drove assembles a system message in this order.

1. Your `--system` text, if supplied.
2. The working directory, Git root, OS and date, unless
   `chat_environment_context = false`.
3. Built-in coding guidelines, unless disabled with `--no-coding-prompt`
   or `chat_coding_prompt = false`.
4. Personal instructions from `AGENTS.md` beside the config file
   (`~/.config/drove/AGENTS.md` by default), if present.
5. Project instructions you approve.
6. A [skills list](#custom-commands-and-skills) with one line per skill.

Drove walks from the Git root down to the working directory. Outside Git
it checks just the working directory. Each directory can contribute an
`AGENTS.md`, or `CLAUDE.md` if `AGENTS.md` is absent. Project instructions
must come from regular UTF-8 files that resolve within the root. The combined
instruction budget is 65,536 characters. A truncation notice marks omitted
content.

When project instructions, commands or skills exist, an inline question
lists them and estimates their token cost. Typing goes into your draft,
even at startup. Press **Tab** to review the choices before using a letter
key, or click a choice directly. **Esc** skips without saving a preference.

After **Tab**, press **y** to load or **n** to skip for this run. The choice
lasts through `/new`, `/clear` and new chats from the model picker. Press
**a** to always load or **x** to always skip in this project. Drove remembers
those choices in `chat_project_context` by project root. Remove the entry
to be asked again.

Only load projects you trust. **Always** covers future changes to those
files and applies to headless runs. The environment and instructions go to
the model, including on remote servers. A resumed conversation retains its
saved system message. `/info` shows which instructions are in use.

## Custom commands and skills

A file named `commands/fix-issue.md` beside the config file creates a
`/fix-issue` command. The optional front matter supplies the description
for `/help` and autocomplete. The body becomes a prompt when invoked.

```markdown
---
description: Fix a GitHub issue
---
Reproduce issue #$ARGUMENTS with a failing test, then fix it.
```

`/fix-issue 42` sends “Reproduce issue #42 with a failing test, then fix it.”
Drove replaces every `$ARGUMENTS` or appends the arguments after a blank
line if the placeholder is absent. Each invocation rereads up to 64 KiB,
so edits take effect immediately.

For a reusable skill, put an [Agent Skills](https://agentskills.io) file in
`skills/<name>/SKILL.md` beside the config file. Both `name` and `description`
are required in the front matter. The system prompt lists the name,
description and file path. `/skills` lists available skills. `/<skill> [args]`
asks the model to read the instructions with `read_file` and follow them.
Local endpoints can read listed skill directories without prompting.

Names use 1–64 lowercase letters, digits, hyphens or underscores, starting
with a letter or digit. Projects can add `.drove/commands/`, `.agents/skills/`
and `.drove/skills/` at the root. Their files must resolve inside that root
and require the project consent described above. Built-ins take precedence,
then personal entries, then project entries. At the same level commands
win over skills. `/help` reports name conflicts. Restart chat to discover
new files.

## Compacting the context

Long conversations and tool output can fill the model's context window.
[Previews of large tool results](./chat-tools.md#what-the-model-receives)
apply before compaction and also when automatic compaction is off.
`/context` shows the threshold and active summary. Choose one of two ways
to reduce what goes into the next request.

- `/compact` asks the model for a summary. It keeps the system prompt and
  appends the summary in place of previous turns, including any earlier
  summary. The summary request omits tool definitions and clips long tool
  arguments and outputs, retaining the end for diagnostics. A transcript
  note reports the number of messages compacted and estimates tokens saved
  when usage was reported.
- `/compact tools` keeps the two latest tool results intact. It replaces
  older results with placeholders when that shortens them, skipping results
  already masked and [checklist updates already sent as one line](./chat-tools.md#what-the-model-receives).
  It keeps the other messages and makes no model request.

Before replacing history, Drove waits for the server to confirm that the
summary finished. It rejects a partial summary if the stream ends early,
reports an error or contains a tool call.

Drove archives replaced content in the session's `compactions` records.
The picker retains the original title and message count. Earlier messages
remain on screen until reload. Wait for any reply to finish or stop before
running `/compact`. While the summary runs, new messages queue. **Esc**
cancels compaction. A failed or empty summary leaves the conversation
unchanged and pauses the queue. [`/undo`](./chat-tools.md#undo-file-changes-undo-and-diff)
also reverses summaries and restores tool results shortened since the turn
being undone. Earlier compactions stay in effect.

### Automatic compaction

`/autocompact` shows the current setting. Use `off` or `on` to disable or
enable it. `/autocompact 0.8`, `/autocompact 80%` and `/autocompact on 80%`
all enable compaction at 80%. Use a fraction greater than zero and at most
one, or an equivalent percentage. Drove saves `tui_auto_compact` (default
`true`) and `tui_auto_compact_threshold` (default `0.85`) in the active
[configuration](../configuration.md). `DROVE_TUI_AUTO_COMPACT` and
`DROVE_TUI_AUTO_COMPACT_THRESHOLD` override the saved values. Outside chat,
use `drove config tui_auto_compact false` to disable the feature.

Threshold checks need token usage and the model's context length. Drove
first tries to shorten large older tool results locally at 70% usage or at
your threshold if lower. It keeps the six latest results intact. Below
the summary threshold, it waits until shortening would free at least
15% of the window to preserve the prompt cache. At the threshold, any
reduction that brings usage below the limit is enough. Otherwise, Drove
requests a summary.

- **During a reply**, after a batch of tool calls, pending output or its preview counts
  toward usage at about four characters per token. A summary preserves the
  current user message, latest tool call and its results. Drove skips
  summaries that would replace less than a quarter of the conversation
  text. If a summary fails, Drove pauses threshold checks until the next
  turn or a successful overflow recovery. Pressing **Esc** during a summary
  stops the reply without changing the history.
- **After a reply**, Drove checks again before sending any queued message.
- **If the server reports a context overflow**, Drove tries to summarize
  the conversation including the latest tool results. It recognizes JSON
  errors and plain-text messages in HTTP error responses and streamed
  errors, even without usage counts. If the summary fails, ends early or
  comes back empty, Drove tries `/compact tools` locally. The saved session
  keeps the original results.

After either recovery succeeds, Drove keeps your current message, discards
the unfinished draft and retries the model request once. Completed tools
do not run again as part of the retry. If neither method can compact the
history or the retry still exceeds the limit, Drove reports the error.

[Headless chat](./chat.md#headless-chat) and [ACP](./acp.md#slash-commands-in-acp)
use the same overflow recovery. Clients that receive streamed updates may
already have displayed part of the interrupted draft.
