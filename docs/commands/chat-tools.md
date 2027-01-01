# Chat tools and permissions

[Docs](../README.md) / [CLI reference](../cli.md) / [`drove chat`](./chat.md) / Tools

Open chat in the directory where you want the model to work. A model with
tool support can read files, make edits, run commands, fetch URLs and keep
a plan. Tools run with your user account. Their results go to the model,
including when you use a remote endpoint.

[Approvals](#tool-approvals) · [Plan mode](#plan-mode-and-automatic-approvals) ·
[Tool output](#inspect-tool-output) · [Background jobs](#background-commands) ·
[Diff and undo](#undo-file-changes-undo-and-diff) · [File mentions and shell commands](#file-mentions-and-shell-commands) ·
[Interactive Bash](#interactive-shell) · [Recovery](#tool-progress-and-recovery)

## Tool approvals

Review the command, path or URL in the prompt above the composer. Scroll
to see the full request. On a short terminal, the prompt opens at the command
or diff. Scroll up for the directory and what a grant covers. A `┆` marks each
further line of a command or argument. Rows that continue a long line are
indented. A `↳` there means that nothing is left out at the break. Without it,
the line has one more space there. Drove spells out characters that can hide,
move or reorder text and labels long gaps, for example `⟨U+202E⟩`,
`⟨900 × U+2800⟩` and `⟨500 spaces⟩`.

For `write_file` and `edit_file`, the prompt shows the full unified diff
against a regular UTF-8 file of up to 256 KiB in the workspace. If Drove
cannot preview the original, you see the proposed changes only. This
includes paths outside the workspace or through symlinks. Completed tool
entries show the arguments and up to 120 lines of the diff.

If a prompt arrives while you're typing, the composer can keep focus. Press
**Tab** to review the request before using the approval keys. Drove ignores
approval keys in bracketed paste. **Esc** denies the request even when the
composer has focus.

| Key when offered | Effect |
| --- | --- |
| **y** | Allow this call. With **Ask once per shell**, approve the shell until it closes. |
| **n**, **Esc** | Deny this call. The model receives a denial and can carry on. |
| **s** | Allow the displayed scope for this session. For [interactive Bash](#interactive-shell), allow requests until that shell closes. |
| **a** | Allow this scope and save it in `allowed_tools` for future sessions. |
| **g** | Approve the call and turn on **Allow all** for this conversation. |

These are the defaults before you change [permissions](#edit-conversation-rules).

| Tool | When it asks and what a grant covers |
| --- | --- |
| `read_file`, `list_files`, `search_files`, `explore_codebase` | Local reads under the working directory or a listed skill's directory need no approval. Other local reads ask for that tool in the resolved directory and its descendants. `read_file` grants cover the parent directory. Remote reads ask every time, even with a directory grant. |
| `write_file`, `edit_file` | Ask on each call. The prompt offers **y**, **n** and **g**. Use `/permissions` for temporary directory rules. |
| `shell_execute` | Ask for the exact command and resolved working directory unless already approved. A grant covers foreground and background runs with any timeout in that same directory. |
| [Interactive shell](#interactive-shell) | Ask for each handoff or reuse request. Ordinary command grants never cover this shell. |
| `fetch_url` | Ask for an HTTP(S) origin, including scheme, host and port. Up to five redirects are followed. A different origin needs its own approval. Private addresses need explicit approval. |
| `check_background_task`, `todo_write` | Checking a job and updating the conversation's plan need no approval. |
| [`read_tool_output`](#what-the-model-receives) | Selecting text from a captured result in this conversation needs no further approval, including on remote endpoints. |

Drove resolves `~`, relative paths and symlinks before checking scope.
Recursive reads stay within approved directories. An endpoint is local
when its host is `localhost` or a loopback IP. The `--endpoint` flag by
itself does not make an endpoint remote.

For shell commands, `workdir` defaults to the chat directory. Drove trims
surrounding spaces, tabs and newlines before approval and execution. All
remaining characters, including shell operators, must match. A simple
`cd sub && make` runs and appears for approval as `make` in `sub`. A grant
saved with the `cd` spelling still covers it. Grants apply on both local and
remote endpoints. Even an approved command like `make test` can run new
code when the project changes.

A fetch grant for `https://example.com` excludes `http://example.com` and
`https://example.com:8443`. Drove checks both literal and resolved addresses
for loopback, private, link-local and other internal destinations. This
includes recognized embedded IPv4 forms such as 6to4 and NAT64 `64:ff9b::/96`.
Local-use NAT64 `64:ff9b:1::/48` counts as internal. Drove does not recognize
site-specific NAT64 prefixes.

### Edit conversation rules

Open `/permissions` to see what each tool can do. A call that needs approval
waits until you close the editor and then uses the updated rules. A matching
grant takes priority, followed by the tool setting, its category and finally
**Allow all**. Directory grants for reads are inactive on remote endpoints.

- Use **↑/↓** to select a row and **←/→** to change it. Press **Enter** on
  **Read files** or **Edit files** to change individual tools. **a** toggles
  **Allow all**. **x** resets a setting or removes a rule.
- **Allow** skips prompts. For reads this includes other directories and
  remote endpoints. For web pages it includes private addresses.
- **Ask every time** requests approval even with **Allow all** or for local
  workspace reads, unless a matching grant already permits the call.
  For **Shell commands** it also covers the interactive shell. For **Read
  file** it also covers **Search files**, which can show lines of a file.
  For **Read file**, **List files** or **Search files** it covers **Explore
  codebase**. Change those settings themselves to choose otherwise. Approving
  `explore_codebase` for a directory then keeps its reads inside it.
- **Ask once per shell** grants access until that interactive shell closes.
- Press **n** to add a rule or **Enter** on a rule to edit it. Use **Tab**
  or **Shift+Tab** to choose a tool. Type a directory, exact command in the
  chat directory, or HTTP(S) origin. For `fetch_url`, **Ctrl+T** toggles
  private addresses. **Enter** saves the rule to the draft. **Esc** cancels
  the edit.
- **Ctrl+S** applies the draft to this conversation. **Ctrl+D** also saves
  **Allow all** and the category and tool settings as defaults for future
  chats. **Esc** outside an edit discards the draft.

Rules edited here last for this chat and its forks. To persist a grant in
`allowed_tools`, use **a** in an approval prompt when offered. Drove ignores
bare tool names in that list. A `/fork` inherits active rules and settings.
`/new`, `/clear`, changing models and loading a session restore the defaults.

For example, to keep prompts for web requests and approve Bash once per
shell while allowing other tools, put these settings in your
[config file](../configuration.md#global-settings).

```toml
chat_permissions = "allow-all"

[chat_tool_permissions]
fetch_url = "ask"
terminal = "once"
```

Use `read_files` or `edit_files` for a file category, or name one of its
tools from the table above. The other keys are `shell_execute` for ordinary
commands, `terminal` for interactive Bash and `fetch_url` for web requests.
With `shell_execute = "ask"`, `terminal` asks too unless you set it.
The values are `allow` and `ask`. Only `terminal` also accepts `once`. Omit
a key to inherit its category or **Allow all**.

### Command groups

For trusted projects, you can grant groups of exact commands in your Drove
config. Use the resolved working directory as the key. These grants apply
only to local endpoints in that exact directory.

```toml
[chat_command_groups]
"/home/me/project" = ["git", "ruff"]
```

- `git` allows `git status` with or without `--short`, plus `git diff` alone
  or with one of `--stat`, `--check`, `--cached`, or `--staged`.
- `ruff` allows `ruff check` and `ruff format --check`, optionally followed by `.`.
- `pytest` separately enables `pytest` and `python -m pytest`, with or without
  `-q`. Only enable this for trusted code. Tests run with your permissions.

Other arguments and shell operators still require approval. Git and Ruff
can use project configuration, including external commands or fixes.

## Plan mode and automatic approvals

- **`--plan`** or `/plan on` blocks `write_file`, `edit_file` and
  `shell_execute` even when ordinary approvals are disabled. Drove omits
  their definitions from requests and rejects attempts to call them. The model can
  still read and search files and update the plan. `/plan` shows the full
  plan. `/plan off` restores normal permissions. Commands you type yourself
  with `!` or `!!` still run immediately.
- **`--accept-edits`** approves `write_file` and `edit_file` when the endpoint
  is local and the resolved destination stays inside the workspace. **Ask
  every time** overrides this flag. Other writes, shell commands and fetches
  keep their usual rules.
- **Allow all** permits shell commands, including [interactive Bash](#interactive-shell),
  writes, reads on remote endpoints and private-address fetches and redirects
  without approval unless a more specific setting requires it. Use
  `/permissions` to turn it off and **Ctrl+S** to apply. With
  `chat_permissions = "allow-all"`, every interactive chat starts this way,
  including in other directories and on remote endpoints. Restore the
  default with `drove config chat_permissions ask`. [Headless chat](./chat.md#headless-chat)
  and [`drove acp`](./acp.md) ignore both chat permission settings.
- **`--dangerously-skip-permissions`** skips every tool approval regardless
  of `/permissions`, even after a model switch, `/new` or session load. The
  model can use interactive Bash, read and overwrite files outside the project
  and reach internal HTTP(S) endpoints. Only use this in a disposable
  sandbox. The header shows **permissions off** or **UNSAFE**. Start a new
  process without the flag to restore prompts. The flag saves no grants.

Argument checks, tool output limits, timeouts and plan mode still apply.

## Inspect tool output

A tool row appears as the model writes its arguments. It moves from
**preparing** to **pending** for approval and **running** during execution.
The clock starts after approval. Denied and skipped calls have no execution
time. A turn's total duration includes waits and approvals. Drove records
outcomes and timings in saved chats. Older sessions can lack timing data.
Folded file reads show the number of lines returned or a truncation notice.
Searches of a saved result show the number of excerpts.

- Click a row or its **[?]** marker, or focus it with **Tab** and press
  **Enter**. The first line explains what the tool does. The marker may be
  hidden on narrow screens. **Ctrl+O** expands or folds all tool rows for
  the current run, and `/blocks` (or `/blocks expand` / `/blocks collapse`)
  expands or collapses all existing and new tool, shell, batch and thinking
  blocks. **Alt+←/→** moves between failed commands.
- Expanded calls show labeled arguments, with grouped lists and line breaks
  preserved in values. A simple shell call shows the command after `$`.
  Incomplete or malformed arguments stay literal. On color terminals, Drove
  highlights recognized code, search matches, diffs, JSON and shell output
  such as the exit status. Other text stays plain.
- Calls run in order except adjacent read-only tools that need no approval.
  Those can run in parallel under a group row. Expand or fold the group
  with **Enter**. The grouping survives a session resume. When the whole
  group has finished and any call took a second or longer, the time each call
  took moves to a column on the left so you can compare them. Quicker groups
  and narrow terminals keep it at the end of the row.
- `shell_execute` streams recent lines while running. Expand it for output
  from the start. Drove sets `PYTHONUNBUFFERED=1` and uses `stdbuf` when
  available. Some programs still buffer output until exit. When a command finishes,
  the row shows the captured result, with stdout, stderr and the
  return code. Background jobs keep counting until completion, even after
  a reply. Quitting records unfinished commands as stopped.

### What the model receives

After a successful `todo_write`, the model gets the completion count when
the full checklist is already in its tool call. The terminal and saved
session retain the captured list. Errors still reach the model.

Drove normally sends results of up to 4,096 characters directly. For longer results,
the model gets a preview with 512 characters from each end, the size and
an `output_id`. Expand the row to see the captured text and the same ID.
This works even with automatic compaction off.

For Qwen4 Q4, a long numbered `read_file` without a requested range can show
up to 1,024 characters of complete lines around the first hit in that file
from the latest `search_files` call. Drove checks the path, source line
number and text against the captured read. Relative, absolute and `~`
spellings of the same path match. A missing or changed hit, a
truncated capture or an intervening edit or shell call restores the usual
split preview. This uses only results from the current turn. It adds no
file access and keeps the same `output_id` for the full capture. If the file
continues past the captured lines, the preview also keeps the next `start_line`.

Drove recognizes model names such as `qwen4-q4` and
`dealignai/Qwen4-35B-A3B-Q4_K_M.gguf`. To override detection, set
`DROVE_FOCUSED_READ_MODELS` to an exact, comma-separated list of endpoint
model names. For example, run `DROVE_FOCUSED_READ_MODELS=local drove chat local`
for a custom alias or `DROVE_FOCUSED_READ_MODELS= drove chat qwen4-q4`
to disable focused previews.

The model can use `read_tool_output` to select just what it needs. For
example, after a long build, ask it to find `FAILED` in the previous output
and show the surrounding lines. It can search with `query` (up to 512
characters of literal, case-sensitive text on one line), then use
`start_line` and `end_line` to read an inclusive range. Lines count from
1 in the captured result, including headers. A match in a long line returns
nearby text. To read further, the model can specify a 1-based
`start_column` on the first selected line. Each reply fits within 4,096
characters and gives continuation coordinates if more is available.

An ID refers only to tool results in this conversation, including its
archives after compaction and resume. After `/undo`, the model can no longer
retrieve a result that belonged only to the discarded turns. Looking up an
ID never reruns a tool or opens a file. Treat any captured text as shareable with the endpoint,
since the model can ask for more of it without a new approval.

The capture limit remains 20 KiB per result. Long shell output keeps the
beginning and end of each stream. A lookup can only search the retained
text. Truncated shell results include a private temporary log path for
the interleaved output. Logs can contain secrets. Remove them when finished.
Output beyond 64 MiB per command
is omitted from the log and the path is labelled partial. Reading a log
outside the workspace requires the usual read approval.

### File reads and verification

`read_file` returns up to 200 numbered lines by default and accepts inclusive,
1-based `start_line` and `end_line` ranges. Continuation hints give the
next `start_line`. Older calls using zero-based `offset` and a line count
(`limit`) still work. It reports the file's line count
even for empty files and reads that reach the end. A trailing `+` marks a
lower bound when the scan reaches 100,000 additional lines. Omit the line
numbers and count footer from `edit_file` replacements.
If a file changes after the last read or edit in the session, read it again
before retrying a refused edit. If the file was deleted, use `read_file` to
confirm it is missing before recreating it with `write_file`. If it reappears,
read its new contents first. Creation refuses to follow a dangling symlink.
Use the intended target path directly to create a missing target.

Both edit tools check Python, JSON and TOML syntax. When the model tries to
finish, Drove checks edited files again.
It sends at most one follow-up per turn, prioritizing syntax errors. If edits
have no subsequent recognized check, it asks the model to run a focused check
or explain what remains unverified. After edits, Drove warns about unresolved
checks even if another check passed. For example, a passing `ruff check .`
leaves a failed `pytest -q` unresolved. A new edit makes earlier results stale.

A check clears when it passes in the same directory:

- Spacing, comments and output redirections don't matter. A passing `pytest -q`
  clears an inconclusive `pytest -q 2>&1 | tail -20`.
- It can pass as part of commands joined only by `&&`, such as
  `ruff check . && pytest -q`, unless a later command there may change files.
- Setup that runs before the check, such as `. .venv/bin/activate` or
  `export CI=1`, has to match. Interactive shell reuse is tracked separately.
- A pass while `git stash` has set your edits aside doesn't count.
- A wider `pytest` run also clears earlier runs of part of it. It can be the full
  suite, one folder or one file. Both must start pytest the same way
  (`uv run pytest` is not `pytest`). The wider run can use `-x` and output
  options such as `-q`. The earlier one can also use `-k`, `-s` and `--maxfail`.
  It stays unresolved if the wider run might skip its tests, for example
  because of `testpaths`, `--ignore` or a nested pytest configuration.
- A check in a loop, or after an `if`, `case` or `||` that may change the
  directory or environment, can't be matched. It stays unresolved for that turn.

The reminder lists up to five unresolved checks for the model, failures first,
and where to rerun them when that isn't the working directory. It cuts long
commands short and writes multi-line commands as JSON strings.
The terminal shows how many checks failed or were inconclusive after the
reply, without the commands.

Checks in a turn without detected edits send no reminder. Drove skips the
shell reminder when shell access is unavailable. A reminder grants no
permissions and never reruns a command itself.

With snapshots enabled, the TUI, ACP and headless chat also compare file
metadata before and after foreground shell commands to detect edits. This uses
the snapshot file selection rules and creates no extra undo commits. Changes
made later by background jobs can go undetected. Test command recognition is
heuristic, so custom checks may still trigger a reminder.

Set `chat_ruff_check = true` to include Ruff diagnostics for Python when Ruff is on PATH. `search_files`
supports regex matches with surrounding lines and respects Git ignore rules.
For batches of files, Drove can use ripgrep (`rg`) to find candidates. Python
handles unsupported patterns and formats the matches.

To try function ranges, start chat with `DROVE_PYTHON_RANGES=1 drove chat`.
For a search hit on a Python function definition, Drove adds a suggested
`read_file` range from the definition through its last line. This experiment
is off by default. It parses only matching, readable `.py` and `.pyi` search
inputs within the existing 1 MiB search limit. An unparseable file keeps
its ordinary matches. Reading the range still requires the usual permission.

## Background commands

Ordinary foreground shell commands time out after 30 seconds by default (range 1–600 seconds).
With `"background": true`, the default is 600 seconds (range 1–3600 seconds).
Each command runs in its own process group. Drove kills remaining processes in
that group when the command ends, times out or is stopped. Up to four background
commands run at once. If all slots are busy, a launch can be retried once one frees up.

`check_background_task` takes the task ID and returns immediately by default.
Only the conversation that launched the job can request its output. A fork
retains the launch record and its final status, while the original conversation
keeps access to the live output.
With `"wait": 300`, it returns when the command ends or after 300 seconds, whichever
comes first. A wait accepts 0–600 seconds and never extends the command timeout.
A running task shows up to 2,000 characters of recent output. A completed task shows
whether the command succeeded and its return code. Drove retains up to 16 results for ten minutes.
Press **Esc** twice quickly or quit the terminal chat to stop all background jobs.
A stopped task reports `stopped` with the output it printed so far.
Stopping kills a running foreground shell command too, and its entry shows **stopped**.

Other tools that have already started can finish. Drove waits for their
actual results before quitting or changing sessions and skips remaining
calls and follow-up requests. Closing the client stream cannot guarantee
that a remote backend immediately stops computing.

## Undo file changes `/undo` and `/diff`

Before each message you send, interactive chat tries to snapshot the working
directory. `/info` shows whether snapshots are enabled. Open **Ctrl+P →
Checkpoints** to review changes or prepare a rewind.

- `/diff` shows file changes since your last message. `/diff all` compares
  the workspace to the conversation's first snapshot.
- `/undo` rewinds one turn, or use `/undo N` to rewind N turns at once. The
  earliest rewound prompt returns to the composer with its images, excluding
  any shared `!` output. Wait for active tools or replies to finish first.
  Queued follow-ups are kept. Drove restores tool results shortened during
  the rewound turns, including after you resume the session. Older sessions
  that lack a record of when results were shortened may keep placeholders.
- With a matching snapshot, `/undo` also restores changed or deleted files
  and removes new ones. **This includes changes by you or other processes**
  since the snapshot. Review `/diff` first.

Snapshots are commits in a private Git repository per working directory
under `snapshots_dir` (`~/.local/share/drove/snapshots` by default). Creating
a snapshot leaves your own Git history, index, branches and stash alone.
Drove skips nested repositories, ignored files, files over 1 MB and common
dependency or cache directories (`node_modules`, `.venv`, `venv`,
`__pycache__`, `.mypy_cache`, `.pytest_cache`, `.ruff_cache`). Git ignore rules
also apply outside a repository. `/undo` leaves excluded files alone.

Snapshots are disabled in your home directory or the filesystem root,
without Git or with `snapshots = false`. If more than 50,000 eligible files
remain, Drove skips the entire snapshot. When no matching snapshot exists,
`/undo` rewinds only the conversation and explains why. Saved snapshot IDs
work after `--resume` or `/sessions` in the same directory.

Undo cannot reverse effects outside the workspace, network requests,
pushes, deployments, changes to Git history or the index, external ignore
rules or running processes. Snapshots are kept until you remove them.
Deleting `snapshots_dir` reclaims space and discards file recovery history.

## File mentions and shell commands

Type `@` at the start of a draft or after whitespace. Filter the list, move
with **↑/↓**, then use **Tab** or **Enter** to insert the relative file
path. **Esc** cancels. The model can read the file later with `read_file`.
Inside Git, candidates are tracked files and untracked files allowed by
ignore rules. Elsewhere Drove skips hidden entries and common dependency,
cache and build directories. The list considers at most 5,000 files.

| Input | Effect |
| --- | --- |
| `!git status` | Run now and include the command, exit status and output with your next message. |
| `!!git status` | Run now and show output locally. Neither command nor output goes into the conversation. |
| `\!important` | Send `!important` as ordinary message text. |

**Both command forms execute immediately as your user, without approval.**
They run `/bin/sh -c` in the chat directory with stdin from `/dev/null`
and a 600-second timeout. Login-shell aliases may be unavailable. Drove
removes terminal escapes and streams interleaved stdout and stderr. Both
command lines enter local input history, so keep secrets out of them.

Drove runs one such command at a time and requires any current reply to
finish or stop first. Messages sent during `!cmd` queue until it finishes.
The next message carries output even for failures and timeouts, capped at
19 KiB per command and 20 KiB total. This becomes part of the saved session
and goes to the endpoint. **Esc** stops the command, discards its pending
output and pauses the queue. Opening or starting another conversation
also discards unsent shell output.

A `!!cmd` does not hold up messages. If a reply is running alongside it,
**Esc** stops the reply first and the command next. Wait for commands to
finish before `/new`, `/clear`, `/undo` or switching conversations.

## Interactive shell

In interactive `drove chat` on Linux or macOS, press **Ctrl+]** or type
`/shell` to open Bash in the chat's working directory. It starts without
profile or rc files. Bash keeps no command history, so **Up** recalls nothing.

**Ctrl+]** switches between Bash and chat even while a program runs or the
model replies. Close any open chat prompt first. Programs keep running in
the shell. When you return, Drove replays up to 256 KiB of missed output
and full-screen programs repaint. Output that your background jobs print
while the model runs a reuse command is not replayed. If a request needs your
approval or this shell while you're in Bash, Drove can ring the bell according
to `chat_notify`. Shell programs never receive **Ctrl+]**. In Vim, use `g]`
or `:tag` instead.

To end the session, type `exit` and press **Ctrl+]** when prompted, or use
`/shell close` in chat. Quitting, changing conversations, forking or undoing
closes the shell and stops its jobs. Restoring a chat cannot reopen the shell.

By default, the model asks every time it wants to use this shell. **y**
allows one call, **s** allows requests until the shell closes and **n** or
**Esc** denies the request. With **Ask once per shell**, **y** approves
the whole shell. Ordinary command rules never apply here.

**Allow all now includes interactive Bash.** To keep a prompt for each
request, start chat without `--dangerously-skip-permissions` and choose
**Interactive shell → Ask every time** in [`/permissions`](#edit-conversation-rules).
Press **Ctrl+D** to keep that choice for future chats.

The model can request two modes of `shell_execute` in this shell.

- **Handoff** (`"terminal": "handoff"`) pauses chat and runs the command with
  you at the terminal. Press **Ctrl+]** to return. The model receives the
  exit status or learns that the command is still running. In that case,
  tell it when the command finishes. If a handoff starts automatically
  while you type, Drove ignores input until you pause and discards any
  bracketed paste that began during that interval.
  If a command replaces Bash with `exec`, you can keep interacting with that
  program until it exits. When the shell or its replacement exits, press
  **Ctrl+]** at the return prompt. The next handoff starts a new shell.
- **Reuse** (`"terminal": "reuse"`) runs a follow-up command in the same Bash
  session without interactive input. **Its output goes to the model**, which
  may be remote. Drove asks the model to reuse the shell only when it needs
  that directory, shell variables or cached `sudo` credentials. Stopping a
  reuse command or hitting its timeout closes the shell.

The model cannot use a shell with a running program or a partially typed
command. Finish it yourself first. If Drove still says that the shell is busy
at an empty prompt, press **Enter** there. This can happen after **Tab**
completion, after you move the cursor in a line or use an **Alt** key, after you
erase text that you typed while a command was running, and after any key in vi mode
or in the Bash 3.2 that macOS includes.
Both modes use the shell's current directory. For an existing shell, the approval
shows that directory locally. Both modes reject `workdir` and `"background": true`.
When Bash or its replacement exits, Drove stops jobs in that terminal session,
including jobs started with `&`. A program that starts a separate session can
outlive it.
Ordinary tool calls, `!` and `!!` still start separate shells.
Interactive shell access is unavailable in headless chat, ACP and older Go
clients. In plan mode you can return to an open shell but cannot start one.
The model cannot use the shell in plan mode.

**Enter passwords only at a trusted program's password prompt.** Drove excludes
private terminal input and output from chat, model requests and command logs.
The model's original command remains in the conversation. Programs, terminal
scrollback, files and workspace snapshots can retain sensitive data. Later
commands can read shell variables or run `sudo` without another password
while its credentials are cached. To expire
cached [sudo credentials](https://www.sudo.ws/docs/man/sudo.man/), run `sudo -k`
at the shell prompt before returning to chat. Close the shell if you no longer
want the model to request access to its state.

## Tool progress and recovery

Drove waits for the response stream to finish before running its tool calls.
If the server reports an error, a chunk is malformed or the stream ends
early, Drove discards those pending calls. A final `[DONE]` marker cannot
override an earlier error. See [context overflow recovery](./chat-controls.md#automatic-compaction)
for when Drove retries a request.

After two consecutive `search_files` calls with no matches, Drove suggests
searching for the exact identifier in the request or listing files and
reading a small range, such as lines 1–24. It warns against rewriting a
file from a preview. The hint appears once per streak and at most once per
model response. Drove keeps the original results and never broadens the
search on its own. The usual read limit and approvals still apply.

The repetition guard can block a call before it runs, for example after two
failures with the same arguments. If three consecutive model responses each
request only calls blocked by that guard, Drove pauses the turn. A response
with even one other call resets that count. Ordinary tool errors, approval
denials and busy background slots do not themselves count as guard blocks.
The pause is an incomplete run. Send a new message to continue with a fresh
guard. The terminal holds queued messages until you select **▸ resume queued**.

During a user turn, Drove remembers file reads across automatic compaction and
shell commands. Each read still checks permissions and runs again. Drove keeps
the captured result in the session. When an earlier read of the same path,
line range, numbering mode and preview focus returned the same text and is still visible,
prompts and summaries can replace a repeat with a short reference. If that
copy disappears, the next matching read supplies the text or its preview again.

Eight unchanged reads in the last 20 tool calls trigger a reminder. Calls
blocked by the repetition guard don't count toward the 20. At 12,
the model gets a recovery checkpoint with recent file ranges and the window
resets. Each model response can trigger at most one checkpoint, even when it
requests many reads. A successful file edit or write, or 20 calls without
duplicate reads, resets the stall count even within that response.
The third stalled response pauses the turn. Chat holds any queued messages
until you select **▸ resume queued**. The next turn starts with a fresh window.
An `explore_codebase` subagent can't be resumed, so either pause makes it
summarize what it found instead. If it has nothing to report, the call fails.

Saved assistant messages keep local `progress` data out of model requests.
When the endpoint reports usage, final answers and tool calls both retain
prompt and completion token counts. For llama-server, chat also saves reported
prompt and generation times in milliseconds, generated tokens and the split
between processed and cached prompt tokens when available. `request_ms` measures
elapsed time for the reply, including any context overflow recovery.

In tool-using turns, call, duplicate, recovery and `blocked_calls` counts are
cumulative within the turn. Only repetition guard rejections increment
`blocked_calls`. Batch size is per response. The turn's `verification` starts at
`not_run` and becomes `unverified` after a detected edit. After a check,
`failed` takes precedence over `inconclusive`, then `passed`. The final
response records any `unresolved_checks` with tool call `id`, `outcome` and
`stale` (the edit has changed since that check). A command that runs several
checks adds an entry for each, all with the same `id`. Drove reports
timeouts, pipelines and compound shell commands as `inconclusive` because
the final status may come from a different command. Commands joined only by
`&&` count as `passed` when they all succeed and `inconclusive` otherwise.
An inconclusive result never replaces an earlier `failed` one.
Run the check on its own to record its exit status. To save its output, use
`pytest > log 2>&1`: some systems' `sh` runs `pytest &> log` in the background,
so that counts as `inconclusive`. If the check never starts, for example because
the command, module or test file doesn't exist, the status stays unchanged.
A passing check alone does not establish that the user's task succeeded.

To examine historical sessions from the source checkout, run
`uv run python scripts/replay_progress.py path/to/session.json`. The script
reads archived outputs and reports the first checkpoint without executing
commands. Results are matched within each assistant response. Replay counts
missing or ambiguous results and calls without run metadata under `missing`.
This includes older sessions where different compactions archived the same
call ID without an output fingerprint. Use full-output traces for comparisons
because older sessions may contain abbreviated results. Replay reads relative
paths from the session's original directory, so counts can differ if you
resumed the session elsewhere. Replay cannot predict how a live model will respond.
