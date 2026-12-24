# The coding harness

[Docs](./README.md) / The coding harness

`drove chat` is a terminal coding agent. The model can read your project, edit
files and run commands, and it asks you before doing anything risky. This guide
takes you through one task from start to finish. The [CLI reference](./cli.md)
has every option.

## Before you start

Finish [Getting started](./getting-started.md) first. You need:

- a running server (`drove serve`, or the background service);
- Go 1.25 or newer for the chat interface ([setup](./go-migration.md));
- a model that supports tool calls. The model picker labels these **tools**.
- git, if you want `/undo` to restore files.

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
asks whether to load them. Press **y** to load them this time or **n** to skip
them; **a** and **x** remember always or never for this folder. Load them only
from projects you trust.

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

When a tool needs permission, a question appears above the message box, showing
the exact command or a diff of the edit:

| Key | Effect |
| --- | --- |
| **y** | Allow this call |
| **n** or **Esc** | Deny this call; the model carries on without it |
| **s** | Allow this scope until the conversation ends |
| **a** | Allow this scope and save it for later conversations |
| **g** | Allow every tool in this conversation |

The question names the scope. For a shell command it is that exact command in that
exact directory, so saving `make test` does not allow `make deploy`. File edits
offer only **y**, **n** and **g**.

### 4. Watch, steer or stop

Each tool call is one folded row with its outcome and duration. Click a row to
open it, or press **Ctrl+O** to unfold them all.

- **Send another message** while the model works and it waits in a queue.
- **Esc** stops the reply and any command it is running. Work already done stays.
- **Esc twice quickly** also stops background commands from earlier turns, such as
  a development server, and one the model is waiting for.

### 5. Check the result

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
project. See [what `/undo` cannot reverse](./cli.md#undo-file-changes-undo-and-diff).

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
| `list_files` | Lists a directory | Only outside the working directory |
| `search_files` | Finds files by name or content | Only outside the working directory |
| `explore_codebase` | Answers a broad question using a separate read-only agent, returning a summary | Only outside the working directory |
| `edit_file` | Replaces text in a file | Every time |
| `write_file` | Creates or replaces a file | Every time |
| `shell_execute` | Runs a shell command, optionally in the background | Unless you allowed that exact command in that directory |
| `check_background_task` | Reads a background command's status and output, waits for it to end, or stops it | Never |
| `fetch_url` | Downloads a web page | Once per site until you allow it; private addresses get a separate warning |
| `todo_write` | Updates the plan shown in the side pane | Never |

Directories of your listed skills can also be read without asking. With a remote
endpoint, **every** read asks, because the content leaves your machine.

## Choose how much to allow

| Setting | Edits in the project | Shell commands | Use it when |
| --- | --- | --- | --- |
| `/plan on` or `--plan` | Blocked | Blocked | You want analysis or a plan |
| Default | Ask | Ask | You are working in a project normally |
| `--accept-edits` | Allowed (local endpoint only) | Ask | You will review with `/diff` |
| **g**, or **Allow all** in `/permissions` | Allowed | Allowed | You trust this conversation's work |
| `--dangerously-skip-permissions` | Allowed | Allowed | You are in a disposable container or VM |

`/permissions` shows and edits the rules for the open conversation. The last two
rows let the model run any command as you, including ones `/undo` cannot reverse.
To allow a few routine commands in a trusted project instead, use
[command groups](./cli.md#chat-controls).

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
skills. See [Project context](./cli.md#project-context) and
[Custom commands and skills](./cli.md#custom-commands-and-skills).

## Long conversations

The header shows how full the model's context is. Drove shortens old tool output
and summarizes the conversation automatically as it fills up, when the endpoint
reports token usage and the context length. To do it yourself:

- `/compact` replaces the conversation with a summary;
- `/compact tools` drops only older tool output.

The saved conversation keeps everything. See
[Compacting the context](./cli.md#compacting-the-context).

If chats feel slow, `drove sessions audit` shows whether the time went into generation,
prompt processing, loading the model, approvals or commands. See
[Session audit](./cli.md#session-audit).

## Run it without the interface

`-p` runs one task and prints only the final reply on stdout:

```bash
drove chat qwen -p "Summarize README.md in three bullets"
git diff | drove chat qwen -p -
drove chat qwen --accept-edits -p "Add type hints to src/upload.py"
```

Nobody is there to answer questions, so any call that would ask is **denied**.
Allow edits with `--accept-edits`, and save the shell commands it needs with **a**
in an interactive chat first. Add `--json` for machine-readable events. See
[Headless chat](./cli.md#headless-chat) for exit codes and event formats.

To use the harness from an editor or another app, see
[ACP agent](./cli.md#acp-agent).

## Quick reference

| Type or press | To |
| --- | --- |
| `/help` or **F1** | List every command and shortcut |
| **Ctrl+P** | Search commands, messages and files |
| `@` | Insert a file path |
| `!cmd` / `!!cmd` | Run a command, sharing its output or not |
| `/model` | Switch models and keep the conversation |
| `/plan on` / `/plan off` | Block or allow changes |
| `/permissions` | Review what is allowed |
| `/diff` / `/undo` | See or reverse file changes |
| `/compact` | Free up context |
| `/sessions` / `/new` | Resume or start a conversation |
| **F2** | Show context, speed, plan and tools |
| **Ctrl+O** | Unfold or fold all tool output |
| **Esc** | Stop the reply |
| **Ctrl+Q** | Quit |

## When something goes wrong

- **The model describes changes but never makes them.** Check that plan mode is
  off and that the model supports tools.
- **`/undo` did not restore files.** `/info` shows whether snapshots are on. They
  are off in your home directory and when git is not installed.
- **A command hangs or fails waiting for input.** Commands cannot read from the
  terminal. Use a non-interactive flag such as `--yes`.
- **A long command is killed.** The model's commands stop after 30 seconds unless
  it asks for longer, up to 600. Tell it to use a longer timeout, or to run the
  command in the background, where the limit is 10 minutes and can be raised to an hour.
- **A command moves to the background.** After 60 seconds the model gets control back
  while the command goes on under its own timeout. It can wait for the result or do
  something else.

- **The reply disappears and starts over.** The model stopped, usually because the
  computer ran out of memory, so chat restarted it and asked again. If it happens again
  within 10 minutes, chat shows the error instead. See
  [When a model runs out of memory](./operations.md#when-a-model-runs-out-of-memory).

For server and model problems, see [Troubleshooting](./troubleshooting.md).

[← Getting started](./getting-started.md) · [CLI reference →](./cli.md)
