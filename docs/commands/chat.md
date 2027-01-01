# `drove chat`

[Docs](../README.md) / [CLI reference](../cli.md) / Chat

Start a conversation in the terminal or run a single task from a script. Chat
connects to a [running Drove server](./server.md) or an OpenAI-compatible API.
Start in your project directory so that file tools, project instructions and
session lookup use the right workspace. For a first coding task, follow the
[harness walkthrough](../harness.md).

```text
drove chat [MODEL] [OPTIONS]
drove chat [MODEL] -p TASK [--json] [OPTIONS]
```

```bash
drove chat                               # use the default model or open the picker
drove chat qwen --plan                   # let the model investigate before editing
drove chat --continue                    # return to this directory's last session
drove chat qwen -p "Summarize README.md" # print a reply and exit
```

When chat asks whether to load [project instructions](./chat-controls.md#project-context),
typing stays in your draft. Press **Tab** to review the choices, click
a choice directly, or press **Esc** to skip without saving a preference.
This also applies after `/new`, `/clear` or **Ctrl+N** in the model picker.

[Options](#options) · [Models](#chat-model-selection) · [Sessions](#saved-conversations) ·
[Slash commands](#chat-controls) · [Keyboard and settings](./chat-controls.md) ·
[Tools and permissions](./chat-tools.md) · [Headless chat](#headless-chat) ·
[Go setup](#go-chat-frontend)

## Options

| Argument or option | Effect |
| --- | --- |
| `MODEL` | Select a model by its exact ID. For local models, use a chat model from [`drove models list`](./models.md#drove-models-list). |
| `--host HOST`, `--port PORT` | Override `listen_host` and `listen_port` for this connection. The default configuration connects to `http://127.0.0.1:8080`. |
| `-e, --endpoint URL` | Use an HTTP(S) base URL, with or without a final `/v1`. Takes precedence over `--host` and `--port`. |
| `-k, --api-key KEY` | Supply a bearer token if the endpoint requires one. |
| `-s, --system TEXT` | Begin a new session's system message with this text. [Project context](./chat-controls.md#project-context) can add further instructions. |
| `--coding-prompt`, `--no-coding-prompt` | Include or omit the built-in coding guidelines for new conversations. Defaults to `chat_coding_prompt` (on). |
| `-c, --continue` | Continue the latest session for this directory and endpoint. Giving `MODEL` restricts the search to that model. |
| `-r, --resume [ID]` | Open a session by ID or unique prefix. Omit the ID to resume the selected model's latest session across directories. |
| `--plan` | Start in planning mode. Hides and blocks model edit and shell tools, even with other approvals. Use `/plan off` in chat to allow implementation. |
| `--accept-edits` | On a local endpoint, approve `write_file` and `edit_file` within the workspace automatically. Other [tool rules](./chat-tools.md#tool-approvals) still apply. |
| `--dangerously-skip-permissions` | Skip all tool prompts, including [interactive shell](./chat-tools.md#interactive-shell) access, file writes and private network requests. Overrides `/permissions` for this run. Use only in a disposable sandbox. |
| `-p, --print TASK` | Run one task without a terminal or a model picker. Use `-p -` to read the task from stdin. |
| `--json` | With `-p`, emit [one JSON event per line](#json-events) on stdout. |
| `--help` | Show the command's usage and options, then exit. |

## Endpoint connections

Interactive chat and `-p` connect directly to `localhost` and loopback IPs,
including when you use `--endpoint`. These are the same endpoints that
[tool approvals](./chat-tools.md#tool-approvals) treat as local. Remote
endpoints honor `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY`.
These rules apply to model discovery, replies, titles and summaries.

Use only endpoints you trust. Your messages, system prompt, enabled project
instructions, attachments and tool results go to the server. Tools run on
your machine. Remote endpoints require approval for each file read by default.

Expand a [tool row](./chat-tools.md#inspect-tool-output) to see what the tool
does, its arguments and its captured result. For large results the model gets
a [preview and can select matching text](./chat-tools.md#what-the-model-receives).
Qwen4 Q4 previews long file reads around a matching search hit. The same
behavior applies in headless chat.

## Chat model selection

For a new chat, an explicit `MODEL` wins over [the configured default](../configuration.md#default-model),
even with `--endpoint`. Without either, interactive chat opens the model
picker. Type to filter, use **↑/↓** to move, press **Enter** to choose, or
**Esc** to cancel. The picker highlights a loaded model if possible and
otherwise the first model by name. Even a single match appears for inspection.

Drove queries [`/v1/models`](../api.md#model-ids-and-lifecycle) for model IDs
and optional `drove` metadata with loaded state, disk size, context length
and capabilities. When this metadata is present, the picker requires
`chat: true`, excluding speech models and
entries with unreadable sidecars. Older or third-party endpoints can omit
the metadata. Their models remain selectable with unknown capabilities.

```bash
drove config default_model qwen
drove chat
drove config default_model ""   # restore the picker for new chats
```

`DROVE_DEFAULT_MODEL` overrides the value in the config file. See
[Default model](../configuration.md#default-model) for API request behavior.

When a reply finishes, use `/model` to change models. **Enter** continues the
current conversation, moving its session and images to the selected model.
Queued messages follow it. Choosing the active model refreshes its context
limit. **Ctrl+N** saves the current chat and starts a fresh one on the
selected model, returning queued messages to the composer. If the catalog
lookup or save fails, the active model stays the same.

## Saved conversations

Drove saves replies under `sessions_dir` (`~/.local/share/drove/sessions` by
default). `/info` shows the session ID. On exit, chat prints a command to
reopen the active saved conversation, including any explicit config and
endpoint settings. Supply your API key again if needed.

| To reopen | Command |
| --- | --- |
| This directory's most recent chat, across models | `drove chat -c` |
| This directory's most recent chat with `qwen` | `drove chat qwen -c` |
| The most recent chat with `qwen` from any directory | `drove chat qwen -r` |
| A particular conversation, using its saved model | `drove chat -r ID` |
| A conversation whose ID also matches another model | `drove chat qwen -r ID` |

`-c` and `-r ID` look up the saved model before applying `default_model`.
A bare `-r` selects a model first. Put the model before `-r` so it won't be
parsed as an ID. For compatibility, if the ID lookup fails without an
explicit model, Drove also tries the value as a model name. The root `-c`
selects a config file, as in `drove -c config.toml chat -c`.

Use only one of `--continue`, `--resume` and `--system`. A resumed chat
keeps its saved system message. `/new` and `/clear` reuse the original
system prompt with the current project context. Loading a conversation
clears temporary approvals. Saved `allowed_tools` grants still apply.

Session lookup is scoped to the endpoint's scheme, host, port and base path.
Drove normalizes trailing slashes, the `/v1` suffix and default ports and
rejects query strings and fragments. Session metadata and the printed resume
command omit URL credentials and API keys. Running `-r` from a different
directory still runs tools in the directory where you started this process.

### Browse, name and export

- `/sessions` searches across models at the current endpoint by title,
  message preview, model, directory or date. It starts with the current
  directory and older sessions without one. **Ctrl+T** toggles all directories.
  **Enter** opens the selected conversation and switches models if needed.
  Unreadable files are skipped and left on disk. A legacy session with no
  endpoint needs your confirmation before Drove assigns it to this server
  and sends its history in future messages. `--resume` skips those sessions.
- **Ctrl+R** in the picker renames a session. Clear the name to restore the
  first message as its title. **Ctrl+X** twice permanently deletes the
  selected session and its attachments. To delete the current session, open
  another one first. Move to another row or cancel to abandon the deletion.
- `/title` asks the model to name the current conversation using a short
  excerpt and no tools. This makes an extra request without adding a chat
  turn. **Esc** cancels generation. `/rename NAME` sets a title directly.
- `/fork` saves the original and continues in a copy with the same model,
  endpoint and directory. The copy keeps the active [permission rules](./chat-tools.md#edit-conversation-rules)
  and tool settings, including **Allow all**. Forking closes the interactive
  shell and requires at least one message. Wait for any
  reply or tool to finish before forking, starting a new conversation or
  opening another one. `/save` can save a partial reply while it streams.
- `/export` writes the current history to `<title-slug>-<id>.md` in the
  working directory. `/export html` selects self-contained HTML. A supplied
  path ending in `.htm` or `.html` also selects HTML unless you specify a
  format. Files are private to your user and existing files are left intact.
  Review exports before sharing. They can include the system prompt, hidden
  reasoning and tool results. To include archived messages and tool output
  after compaction, use [`drove sessions export`](./sessions.md).

## Chat controls

Type `/` to browse commands or use **Ctrl+P** for the [command palette](../../go/chat/README.md#command-palette).
**Tab** completes a command so you can add arguments. **Enter** runs it.
Commands needing more input and partially typed `/new`, `/clear` and `/undo`
fill the composer for review first. Use `//` to send a literal leading slash.
For example, `//tmp/example` sends `/tmp/example` to the model.
Custom commands and skills can override aliases. Built-in command names
always take precedence.

| Conversation | Aliases | Action |
| --- | --- | --- |
| `/model` | `/m`, `/models` | [Change models](#chat-model-selection) or open a fresh conversation. |
| `/sessions` | `/resume`, `/history` | [Browse saved chats](#browse-name-and-export). |
| `/new`, `/clear` | `/reset` for `/clear` | Start a new session on the active model. Earlier saved chats stay available. |
| `/continue` | | Continue the model after pressing **Esc**, a cancelled or failed request, or resuming a session. |
| `/save` | | Save the session now. |
| `/rename NAME` | `/name` | Set a conversation title. |
| `/title` | | Generate a title with the active model. |
| `/fork` | `/branch` | Continue in a copy. |
| `/export [md\|html] [PATH]` | | Export the current history. |
| `/image [PATH …\|clear]` | `/img`, `/attach` | [List, attach or clear images](./chat-controls.md#images) for the next message. |

| Workspace | Aliases | Action |
| --- | --- | --- |
| `/plan [on\|off]` | | Inspect the plan or toggle read-only planning for the model. |
| `/permissions` | `/perms` | Set [tool approvals](./chat-tools.md#edit-conversation-rules) for this conversation or save defaults for new ones. |
| `/skills` | | List [skills](./chat-controls.md#custom-commands-and-skills). Use `/<skill> [args]` to invoke one. |
| `/diff [all]` | `/changes` | Inspect changes since the last message or the first snapshot. |
| `/undo [N]` | `/rewind` | Rewind one or more turns, reverse their [compactions](./chat-controls.md#compacting-the-context) and [restore snapshotted files](./chat-tools.md#undo-file-changes-undo-and-diff) when possible. |
| `/shell [close]` | | Open, resume or close an [interactive Bash shell](./chat-tools.md#interactive-shell). **Ctrl+]** switches between Bash and chat. |

| Controls | Aliases | Action |
| --- | --- | --- |
| `/help` | `/h`, `/?` | Show commands and keyboard shortcuts. **F1** also opens help. |
| `/info` | `/status` | Inspect the model, endpoint, session, usage and last reply. |
| `/pane [on\|off]` | | Toggle or set the [side pane](./chat-controls.md#side-pane) preference. |
| `/context` | | Inspect context usage, threshold and active summary. |
| `/compact [tools]` | | [Summarize the chat or trim tool results](./chat-controls.md#compacting-the-context). |
| `/autocompact [on\|off\|THRESHOLD]` | | Show or set [automatic compaction and overflow recovery](./chat-controls.md#automatic-compaction). `/autocompact 80%` enables it at 80%. |
| `/effort [low\|medium\|high\|off]` | | Check or set [reasoning effort](./chat-controls.md#reasoning-controls) for the active model. |
| `/thinking [on\|off\|show\|fold\|hide]` | `/think` | Control model thinking or its display. |
| `/blocks [expand\|collapse]` | | Expand or collapse all tool, shell, batch and thinking blocks (existing and new). |
| `/theme [NAME]` | | Preview a [theme](./chat-controls.md#chat-presentation-and-copying) or apply it directly. |
| `/tips [off]` | | Reset guidance or hide it. |

Use `@` to mention a file, `!cmd` to share shell output with the model or
`!!cmd` to keep it local. See [file mentions and shell commands](./chat-tools.md#file-mentions-and-shell-commands)
for what gets saved. **Esc** dismisses a prompt or stops a reply. **Ctrl+Q** quits.

## Headless chat

Use `-p` for scripts, Git hooks or CI. Pass a model, configure a default or
resume a session with `-c` or `-r ID`. A bare `-r` still needs a model or
default. A nonempty task is required. `-p -` reads all of stdin and refuses
an interactive terminal.

```bash
drove chat qwen -p "Summarize README.md" > reply.txt
printf '%s\n' 'List the files in this directory.' | drove chat qwen -p -
drove chat qwen -r -p "Which files contain tests?"
drove chat qwen --plan -p "Review the code" --json | jq -c 'select(.type == "result")'
```

The final successful reply goes to stdout. Progress, errors and denials go
to stderr. Tool progress shows a short target such as a path or command.
The model uses the same [result previews](./chat-tools.md#what-the-model-receives)
as in interactive chat. Drove [discards pending tool calls](./chat-tools.md#tool-progress-and-recovery)
if the response stream fails. `drove -v chat …` enables debug logging. Drove saves the session
even after a failed or interrupted turn when possible. Resume it from a
script or open it in `/sessions`. Headless chat uses the same [automatic
compaction](./chat-controls.md#automatic-compaction) and loads project
instructions only for projects previously marked **Always**.

**Tools that need a prompt are denied.** The model receives a denial and
can continue. Local workspace reads need no approval. Other calls need
[appropriate grants](./chat-tools.md#tool-approvals), such as an exact saved
shell command, a trusted command group or an approved URL origin. Remote
file reads are denied by default. `--accept-edits` allows local workspace
writes. Headless chat ignores `chat_permissions` and `chat_tool_permissions`. The
`--dangerously-skip-permissions` flag applies for this run. Interactive Bash
is unavailable. Plan mode still blocks shell and write tools.

Drove omits tools that cannot get approval. For example, without grants or
automatic approvals, a local run advertises reads, searches, exploration,
captured output and the checklist. A saved shell grant also exposes shell
execution and background status. An origin grant exposes URL fetching.
Each call still has to match its grant. Remote runs normally omit filesystem
reads and edits. When a run finishes or pauses after edits, unresolved check
counts go to stderr, leaving the final reply on stdout unchanged.

### JSON events

With `--json`, stdout carries a stream of JSON objects, one per line. Each
has a `type`. Denials and errors also go to stderr. Startup errors can
occur before any events, so always check the exit code.

| Event | Contents |
| --- | --- |
| `session` | First event, with `schema` (currently `1`), `session_id`, `model`, `endpoint`, `cwd`, `resumed`, `skip_permissions`. |
| `text`, `thinking` | A streamed `delta`. |
| `tool_start` | Tool `id`, `name` and `arguments`. |
| `tool_end` | Tool `id`, `name` and `status` (`done`, `failed`, `denied` or `interrupted`). Plan mode reports blocked calls as `failed`. Tool output stays in session history. |
| `compaction` | `messages` counts items summarized or masked. |
| `usage` | Token counts for a request, when reported by the endpoint. |
| `result` | Final `status` (`success`, `error` or `interrupted`), `reply`, `session_id`, total `usage`, [`verification` and `unresolved_checks`](./chat-tools.md#tool-progress-and-recovery), `error` and `exit_code`. |

New event types and fields can appear without a schema change. A change to
the meaning of an existing field increments the schema version.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Task finished. Tool denials or unresolved checks alone do not fail a run. |
| `1` | Run failed, for example because the server rejected an unknown model name or [repeated unchanged reads or blocked calls](./chat-tools.md#tool-progress-and-recovery) paused the turn. |
| `2` | Could not start due to invalid options, an empty task, no matching session, or no model supplied and no default configured. |
| `130`, `143`, `129` | Interrupted by Ctrl+C, SIGTERM or SIGHUP, respectively. |

On interruption Drove stops a running shell command, waits for any other
active tool to finish and skips further calls. At exit it stops this run's
background jobs and waits up to five seconds for cleanup. Another run's
jobs stay active even if it resumed the same session.

### Coding benchmark

From a source checkout with a running local server, run
`uv run python scripts/bench_chat.py MODEL`. Each task starts with a fresh
temporary directory. The model can [search large results](./chat-tools.md#what-the-model-receives)
with `read_tool_output`. The two built-in checks compare Python syntax trees
without executing generated code. Each JSON line reports the outcome, tool
calls and endpoint-reported token usage. A failed check exits nonzero.
A paused run, a token limit, an endpoint refusal, a truncated text stream
or an empty final reply produces an error and no SWE-bench patch, even if an earlier
edit matched the expected result.

Add `--harness` to include a read-only localization task and a long-file
edit. The plan task checks for the expected filename and function name,
unchanged syntax trees and no failed tool calls. It does not grade the
quality of the proposed plan. Compare [Python function ranges](./chat-tools.md#file-reads-and-verification)
with the default, or use `--short-reads` to suggest 24-line reads without
enforcing a new limit. Keep the model, settings and time budget fixed.
To compare Qwen4 Q4 with its standard split preview, set
`DROVE_FOCUSED_READ_MODELS=` for the control run. Reports record the
effective setting as `focused_reads`.

```bash
uv run python scripts/bench_chat.py MODEL --harness > baseline.jsonl
DROVE_PYTHON_RANGES=1 uv run python scripts/bench_chat.py MODEL --harness > ranges.jsonl
uv run python scripts/bench_chat.py MODEL --harness --short-reads > short.jsonl
uv run python scripts/report_chat.py baseline.jsonl
```

Use `--validation` for six separate tasks with hidden acceptance examples.
Two tasks require edits in both files. Two put similar names in different
modules and check that the unrelated module stays unchanged. One requires
a read-only diagnosis with the exact before and after comparisons. The
last requires reproducing a failed check, repairing the code and passing
the same check after the last edit. Failed tool calls don't fail the
diagnosis, unlike the `--harness` plan task. They still count in `tool_failures`.

The edit tasks restrict changes to a return expression. Drove compares
the rest of the syntax tree and interprets a bounded subset of integer and
boolean expressions against example inputs. Unsupported expressions fail
even if they would work in Python. Drove never imports generated modules.
For recovery, it intercepts only `pytest -q test_backoff.py` in the fixture
directory and reports the result of the visible example. If the edit
goes beyond a supported return expression, or changes other code or files,
the check says it could not run instead of reporting a wrong value. That
doesn't count as reproducing the failure.
No subprocess runs that command. The first failure counts in `tool_failures` even on
successful recoveries. The final grade also checks hidden cases.

To compare previews, start each batch with an empty prompt cache. Run the
same round twice with the same model, server settings and timeout. For
example, with a local server advertising `qwen4-q4` on port 8080, run
these commands with a fresh server or cleared slot for each variant.

```bash
DROVE_FOCUSED_READ_MODELS= uv run python scripts/bench_chat.py qwen4-q4 --validation --round 1 --context-length 8192 --timeout 150 > split-1.jsonl
DROVE_FOCUSED_READ_MODELS=qwen4-q4 uv run python scripts/bench_chat.py qwen4-q4 --validation --round 1 --context-length 8192 --timeout 150 > focused-1.jsonl
```

Use rounds 2 and 3 with distinct filenames, reversing the variant order
in round 2. `--round` rotates which task starts the batch and defaults to
1. It does not reset the server or repeat tasks. Test `--short-prompt`
separately while keeping the preview setting fixed. This benchmark-only
option shortens guidance on finding files, retrieving output and editing.
It preserves the read-before-edit, error recovery, verification and safety
instructions. Neither `--validation` nor `--harness` accepts snapshots.

Run the report separately on each variant, passing multiple files for
repetitions with the same settings. It rejects mixed model names, prompt and retrieval
options, configured context lengths or timeouts. Keep server-side settings
and task lists consistent yourself. It counts every attempt, including
timeouts and errors. Seconds per solve divides total agent time by solved
tasks. Median and p95 cover all attempts. Setup and final grading time are excluded.
For built-in edit tasks the runner also compares syntax trees after successful
writes. The report shows the median time to the first matching edit among
attempts that reached one, and how many of those attempts ultimately failed.
Both fields are `null` when no matching edit was observed.
Zero solves give `null` seconds per solve. The report includes model calls
(including retries and summaries), tool failures, file reads and reads
specifying both range endpoints. The `blocked_calls` subset of tool failures
counts repeat calls the guard stopped before execution. Backend totals for processed, cached and
generated tokens and prompt and generation times require the corresponding
timing field on every request. Missing totals are `null`.
When the backend reports `cache_n` in the first request's timings, the row
records it as `initial_cached_tokens`. Zero marks a cold start and a positive
count marks a warm start. Reports break down
these results in `by_cache`. Tasks missing that field go into `unknown`
when other tasks have it. The model stays loaded in either case.

For SWE-bench Lite, supply `--instances cases.jsonl --snapshots DIR`.
Each line needs `instance_id` and `problem_statement`. Put clean source trees
at the corresponding base commits in `DIR/INSTANCE_ID`, without symlinks.
The runner copies each tree, allows local file edits and produces UTF-8
unified diffs in `model_patch`. Use the SWE-bench evaluator to score those
predictions. Generating a patch alone does not establish a pass.
The default per-task timeout is 300 seconds. Set `--timeout SECONDS` for
slower models. Shell calls receive no approval.
Set `--context-length TOKENS` to match a fixed server context window.
[Automatic compaction](./chat-controls.md#automatic-compaction) can request
a summary without tools when the context overflows. Results list compaction
events and include usage reported for summary requests.

To score predictions, use complete SWE-bench Lite instance records including
the test patch and grading fields. The scorer uses Docker and the official
SWE-bench harness. Run it on a machine prepared for executing untrusted code.

```bash
uv run python scripts/bench_chat.py MODEL --instances cases.jsonl --snapshots DIR > predictions.jsonl
uv run --script scripts/score_chat.py cases.jsonl predictions.jsonl evaluation
```

Use a new output directory for each run. `evaluation/scores.json` pairs test
outcomes with usage and call counts. Empty patches, infrastructure errors,
timeouts and failed tests are reported separately. Any unsolved task exits
nonzero. Run `uv run python scripts/report_chat.py evaluation/scores.json`
on graded results. Raw predictions have no pass verdict.

## Go chat frontend

Interactive chat needs a terminal on stdin and stdout. On Linux and macOS,
Drove first checks for a SHA-256-verified prebuilt release binary matching the
installed Go sources and otherwise builds the bundled client locally with
Go 1.25 or newer. `make install` offers to install Go if needed. Subsequent
launches reuse `~/.cache/drove/chat/`. An absolute path in `DROVE_CHAT_BIN`
takes precedence over `~/.local/bin/drove-chat`, then the cached/prebuilt or
bundled client. Only use a trusted binary. [Headless mode](#headless-chat)
requires no Go client.

Go renders the picker and chat. Python handles model requests, tools,
permissions and session files. A disconnect ends the run without replaying
the interrupted turn. Check saved messages and file changes before retrying.
See [Go setup and upgrades](../go-migration.md) and [frontend controls](../../go/chat/README.md#controls).
