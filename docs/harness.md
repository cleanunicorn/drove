# The coding harness

[Docs](./README.md) / The coding harness

`drove chat` is a terminal coding agent. The model can read your project, edit
files and run commands, and it asks you before doing anything risky. This guide
takes you through one task from start to finish. See the
[`drove chat` reference](./commands/chat.md) for all options and slash commands.

## Before you start

Finish [Getting started](./getting-started.md) first. Check that you have the following.

- A running server (`drove serve` or the background service).
- A [chat client](./go-migration.md#verify-the-setup). Drove can download one
  or build it locally with Go 1.25 or newer.
- A model that supports tool calls. The model picker labels these **tools**.
- Git, if you want `/undo` to restore files.

To use another OpenAI-compatible endpoint, add `--endpoint URL --api-key KEY`.
Your messages, project files the model reads and command output are then sent to
that server.

## Your first task

### 1. Open your project

The directory you start in is the working directory. It decides which files the
model can read without asking and what `/undo` covers, so start in the project:

```bash
cd ~/code/my-project
drove chat
```

If the project has an `AGENTS.md` or `CLAUDE.md`, its own commands or skills, chat
asks whether to load them. Press **Tab** to review the choices, then **y**
to load them this time or **n** to skip them. **a** and **x** remember always
or never for this folder. You can also click a choice or press **Esc** to skip.
Load instructions only from projects you trust.

Look for a tip on the welcome screen and below the message box as you work.
Each tip stays in rotation until you use that feature three times. Click **×**
to skip one, use `/tips off` to hide them all, or `/tips` to start over.

### 2. Plan first (optional)

For anything bigger than a small fix, block changes while the model investigates:

```text
/plan on
```

Then describe the task. Type `@` to pick a file to point the model at:

```text
Uploads over 10 MB fail with a 500. Start from @src/upload.py, find the cause
and propose a fix with a test.
```

In plan mode the model can read and search but cannot edit files or run shell
commands. `/plan` shows the full plan. When you are happy with it, run
`/plan off` and tell the model to go ahead.

### 3. Approve what it does

When a tool needs permission, a question appears above the message box.
Scroll to review the command, path, URL or diff. The available keys depend
on the tool and your settings.

| Key | Effect |
| --- | --- |
| **y** | Allow this call, or the whole shell with **Ask once per shell** |
| **n** or **Esc** | Deny this call. The model carries on without it |
| **s** | Allow this scope until the conversation ends, or until the interactive shell closes |
| **a** | Allow this scope and save it for later conversations |
| **g** | Turn on Allow all for this conversation |

The question names the scope. For a shell command it is that exact command in that
exact directory, so saving `make test` does not allow `make deploy`. Ordinary
command rules never grant access to the interactive shell.

If a command needs your input, ask for a **terminal handoff**. Check the command
before you approve it. Chat pauses while you use the terminal. Enter a password
only at a trusted program's password prompt. Press **Ctrl+]** to return to
chat. The model gets the exit status or learns that the command is still
running. Your keystrokes and handoff output stay out of the conversation.
If the model reuses that shell for a later command, it gets that command's output.

You can also open the [interactive shell](./commands/chat-tools.md#interactive-shell) yourself
with `/shell` or **Ctrl+]**. Press **Ctrl+]** to switch back and forth. Programs
keep running, and the shell keeps its directory and variables between visits.
Close it with `/shell close` when done.

### 4. Watch, steer or stop

Each tool call is one folded row with its outcome and duration. Click the row
or its **[?]** marker for an explanation, labeled arguments and highlighted
output. **Ctrl+O** opens or closes all tool rows, and `/blocks` (or
`/blocks expand` / `/blocks collapse`) expands or collapses all existing and
new tool, shell, batch and thinking blocks.

After a long build you can ask, “Find the first failure in the last result
and show me the lines around it.” The model gets a [preview of large
results](./commands/chat-tools.md#what-the-model-receives) and can search the
captured text without running the build again.

- **Send another message** while the model works and it waits in a queue.
- **Esc** stops the reply and commands it started. If the model is waiting for a
  background command, Esc ends the wait and leaves that command running. Run
  `/continue` to resume after stopping, a failed request, or reopening a chat.
- **Esc twice quickly** stops all background commands, including ones from earlier turns.

### 5. Check the result

After a code change, look for an [unresolved checks notice](./commands/chat-tools.md#file-reads-and-verification)
below the reply. A passing lint check leaves failed tests visible. If Drove
edited the code again, the notice counts results from before that edit.

```text
/diff
!make test
```

`/diff` shows what changed since your last message. `!` runs a command yourself,
without an approval prompt, and shares its output with the model in your next
message. Use `!!` instead to keep the output to yourself. Colors are removed from
command output.

### 6. Keep it or undo it

`/undo` restores the files to how they were before your last message and puts that
message back in the message box, so you can reword it and try again. `/undo 3`
goes back three messages.

It covers files in the working directory only. It cannot reverse a `git push`, a
commit, changes to ignored files or files over 1 MB, or anything outside the
project. See [what `/undo` cannot reverse](./commands/chat-tools.md#undo-file-changes-undo-and-diff).

### 7. Come back later

Conversations are saved as you go. From the same directory:

```bash
drove chat --continue
```

Inside chat, `/sessions` finds older conversations and `/new` starts a fresh one.
Start fresh for an unrelated task: a shorter conversation leaves the model more
room and is faster to process.

## What the model can do

These are the built-in tools and what happens by default with a local server:

| Tool | What it does | Asks first? |
| --- | --- | --- |
| `read_file` | Reads part or all of a file | Only outside the working directory |
| `read_tool_output` | Searches or selects lines from a large result already in this conversation | Never |
| `list_files` | Lists a directory | Only outside the working directory |
| `search_files` | Finds files by name or content | Only outside the working directory |
| `explore_codebase` | Answers a broad question using a separate read-only agent, returning a summary | Only outside the working directory |
| `edit_file` | Replaces text in a file | Every time |
| `write_file` | Creates or replaces a file | Every time |
| `shell_execute` | Runs a shell command, optionally in the background | Unless you allowed that exact command in that directory. Interactive shell access asks separately by default. |
| `check_background_task` | Reads the latest output or waits up to 10 minutes for the command to end | Never |
| `fetch_url` | Downloads a web page | Once per site until you allow it; private addresses get a separate warning |
| `todo_write` | Updates the plan shown in the side pane | Never |

Directories of your listed skills can also be read without asking. With a remote
endpoint, **every file read** asks by default because the content leaves your
machine. The model can ask for more of a captured result without another prompt.

## Choose how much to allow

| Setting | Edits in the project | Ordinary shell commands | Use it when |
| --- | --- | --- | --- |
| `/plan on` or `--plan` | Blocked | Blocked | You want analysis or a plan |
| Default | Ask | Ask | You are working in a project normally |
| `--accept-edits` | Allowed (local endpoint only) | Ask | You will review with `/diff` |
| **g**, or **Allow all** in `/permissions` | Allowed | Allowed | You trust this conversation's work |
| `--dangerously-skip-permissions` | Allowed | Allowed | You are in a disposable container or VM |

**Allow all** and `--dangerously-skip-permissions` include interactive Bash.
Both can let the model run commands as you that `/undo` cannot reverse.
To keep approving each shell request, start chat without the flag and set
**Interactive shell** to **Ask every time** in
[`/permissions`](./commands/chat-tools.md#edit-conversation-rules).

Press **Ctrl+S** to apply your changes to the open conversation. A `/fork`
inherits its rules and settings. **Ctrl+D** also saves **Allow all** and the
category and tool settings as defaults for future chats.

To allow a few routine commands in a trusted project instead, use
[command groups](./commands/chat-tools.md#command-groups).

## Teach it your project

- **Instructions:** put build commands, conventions and things to avoid in
  `AGENTS.md` at the project root. Personal instructions for every project go in
  `~/.config/drove/AGENTS.md`.
- **Commands:** save a prompt you repeat as
  `~/.config/drove/commands/fix-issue.md`, then run it with `/fix-issue 42`.
  `$ARGUMENTS` in the file becomes `42`.
- **Skills:** put longer instructions in
  `~/.config/drove/skills/<name>/SKILL.md`. The model sees a one-line description
  and reads the rest only when it needs it.

Projects can include their own in `.drove/commands/` and `.agents/skills/`.
Instructions apply to new conversations; restart chat to pick up new commands and
skills. See [Project context](./commands/chat-controls.md#project-context) and
[Custom commands and skills](./commands/chat-controls.md#custom-commands-and-skills).

## Long conversations

The header shows how full the model's context is. Drove shortens old tool output
and summarizes the conversation automatically as it fills up, when the endpoint
reports token usage and the context length. To do it yourself:

- `/compact` replaces the conversation with a summary;
- `/compact tools` drops only older tool output.

The saved conversation keeps everything. See
[Compacting the context](./commands/chat-controls.md#compacting-the-context).

## Run it without the interface

`-p` runs one task and prints only the final reply on stdout:

```bash
drove chat qwen -p "Summarize README.md in three bullets"
git diff | drove chat qwen -p -
drove chat qwen --accept-edits -p "Add type hints to src/upload.py"
```

Headless chat hides tools that cannot get approval and denies any call
that would ask for it.
Allow edits with `--accept-edits`, and save the shell commands it needs with **a**
in an interactive chat first. Add `--json` for machine-readable events. See
[Headless chat](./commands/chat.md#headless-chat) for exit codes and event formats.

To use the harness from an editor or another app, see
[ACP agent](./commands/acp.md).

## Quick reference

| Type or press | To |
| --- | --- |
| `/help` or **F1** | List every command and shortcut |
| **Ctrl+P** | Search commands, messages and files |
| `@` | Insert a file path |
| `!cmd` / `!!cmd` | Run a command, sharing its output or not |
| **Ctrl+]** or `/shell` | Open the interactive shell. **Ctrl+]** returns to chat and leaves programs running |
| `/shell close` | End the interactive shell session |
| `/model` | Switch models and keep the conversation |
| `/plan on` / `/plan off` | Block or allow changes |
| `/permissions` | Review what is allowed |
| `/diff` / `/undo` | See or reverse file changes |
| `/compact` | Free up context |
| `/sessions` / `/new` | Resume or start a conversation |
| `/continue` | Continue after **Esc**, a failed/cancelled request, or resuming a session |
| `/blocks [expand\|collapse]` | Expand or collapse all existing and new chat blocks |
| **F2** | Show context, speed, plan and tools |
| **Ctrl+O** | Unfold or fold all tool output |
| **Esc** | Stop the reply |
| **Ctrl+Q** | Quit |

## When something goes wrong

- **The model describes changes but never makes them.** Check that plan mode is
  off and that the model supports tools.
- **`/undo` did not restore files.** `/info` shows whether snapshots are on. They
  are off in your home directory and when git is not installed.
- **A command hangs or fails waiting for input.** Ordinary commands have no
  terminal input. Ask for a [handoff](./commands/chat-tools.md#interactive-shell) or use `/shell`.
- **A long command is killed.** Ordinary foreground commands default to 30 seconds
  and background commands to 10 minutes. Ask for a longer timeout, up to 10 minutes
  in the foreground or an hour in the background.

For server and model problems, see [Troubleshooting](./troubleshooting.md).

[← Getting started](./getting-started.md) · [CLI reference →](./cli.md)
