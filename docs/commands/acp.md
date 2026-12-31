# `drove acp`

[Docs](../README.md) / [CLI reference](../cli.md) / ACP

Run Drove’s coding agent inside an [Agent Client Protocol](https://agentclientprotocol.com)
client. The client starts the process, sends prompts and handles approvals.
For a terminal interface, use [`drove chat`](./chat.md).

```text
drove acp [--plan] [--accept-edits] [--dangerously-skip-permissions]
```

## Connect a client

Start [the server](./server.md) with at least one chat model available.
ACP uses [chat's connection rules](./chat.md#endpoint-connections) for model
discovery and replies, connecting directly to loopback endpoints.

```bash
drove serve --host 127.0.0.1
```

In the client, set the executable to `drove` and the argument list to
`["acp"]`. For a separate configuration, use
`["--config", "/path/to/config.toml", "acp"]`. Drove reads and writes
newline-delimited JSON-RPC on standard input and output. Diagnostics go to
stderr. Running it directly in a shell waits for protocol messages.

For **bb**, run [`drove integrate bb`](./integrate.md#drove-integrate-bb)
in a second terminal and select **drove** (provider ID `acp-drove`).
After upgrading an older registration, repeat registration and reconnect
the thread to enable bb’s native compact action.

## Approvals and planning

By default, Drove applies its [tool policy](./chat-tools.md#tool-approvals)
and asks the client to approve or deny calls that require permission.
Eligible grants can last for the session or be saved in `allowed_tools`.

| Flag | Effect |
| --- | --- |
| `--plan` | Start in read-only planning mode. Hide and block file writes, edits, shell commands and MCP tool calls, even with other approvals. Use `/plan off` to leave this mode. |
| `--accept-edits` | With a local endpoint, automatically approve `write_file` and `edit_file` inside the working directory. Other tools keep their normal checks. bb uses this flag for workspace writes. |
| `--dangerously-skip-permissions` | Skip approval prompts for every tool. bb uses this for full permissions. Reserve it for an isolated environment. |

**Only connect trusted clients.** The client can launch stdio MCP servers
as your user. Outside planning mode, tools from the server named `bb-bridge`
run automatically. Other MCP tools normally require permission each time,
unless approved for the session.

## Models and sessions

A new session starts with `default_model` if it appears in the server's
chat model list, otherwise the first available chat model in name order.
Switch models in the client. Prompts can include text, images and embedded
text resources. Drove streams replies, thinking and tool activity, plus
context usage when token counts and the context limit are available.

The client receives the captured tool output in the tool update. For large
results the model receives a [preview and an output ID](./chat-tools.md#what-the-model-receives).
Qwen4 Q4 uses the same search-based file previews as chat. Set
`DROVE_FOCUSED_READ_MODELS` in the ACP server environment to override model selection.
It can query the saved text with `read_tool_output`, including in plan mode.
The model sees a short acknowledgement for checklist updates. The client
keeps the full result. After edits, a final message chunk reports any
[unresolved checks](./chat-tools.md#file-reads-and-verification). A failed
check remains unresolved when a different check passes. The optional
`DROVE_PYTHON_RANGES=1` search hints also work in ACP.

Sessions live under `sessions_dir`. To reopen one, the client supplies its
full session ID and original working directory. The saved model must still
be available on the configured endpoint. `session/resume` continues silently
and `session/load` replays history. See [`drove sessions export`](./sessions.md)
to read a saved session outside the client.

**Verify the directory and endpoint before resuming an older session.** Drove
checks each against the saved session only if it recorded that value. If the
session lacks an endpoint, ACP can send prior messages to the configured
endpoint without asking for confirmation.

Drove [discards pending tool calls](./chat-tools.md#tool-progress-and-recovery)
if the response stream fails. It sends a pause message and ends the turn
after three consecutive responses containing only blocked repeat calls.
Send another prompt to continue. Stopping a running shell command preserves
partial output. Background jobs can run between replies. `session/cancel`
stops that session's jobs even while idle, as does closing the session.

## Slash commands in ACP

Type `/` in the client or send `/help` to list the commands available in
that session.

| Command | Effect |
| --- | --- |
| `/help` | List built-ins, enabled commands and skills. |
| `/info` | Show the active model, session ID, directory, endpoint, context usage, planning mode and compaction setting. |
| `/compact` | Ask the model for a summary. Drove archives the original messages only after the summary finishes. An interrupted summary leaves the conversation unchanged. |
| `/compact tools` | Drop older tool output from context locally, keeping the two most recent results. |
| `/autocompact` | Show the current setting. Pass `on`, `off` or a threshold such as `75%` to change it. |
| `/effort` | Show reasoning effort. Pass `low`, `medium`, `high` or `off` to change it. |
| `/thinking` | Pass `on` or `off` to control model thinking. Use `show` or `hide` to control future thought chunks sent to this client. |
| `/skills` | List enabled skills. Use `/skills project` to enable project commands and skills for this session. Before the first turn this also loads project instructions. |
| `/permissions` | Show the approval mode and the number of active grants when approvals are enabled. |
| `/plan` | Show the current plan and planning mode. Pass `on` or `off` to toggle read-only planning. |
| `/save` | Save the session to disk. |
| `/rename NAME` | Rename the saved session. The client manages its own thread title. |

The aliases `/status`, `/perms`, `/think`, `/name` and `/h` also work.
`/?` reaches the model as text. Use a second slash to send a literal command,
for example `//info`.

ACP shares the terminal's [automatic compaction](./chat-controls.md#automatic-compaction)
settings. If an overflow summary fails, Drove tries to shorten older tool
results before retrying. An unresolved context overflow returns the
`max_tokens` stop reason. ACP also returns `max_tokens` when the model
reaches its output limit. That stop alone does not trigger a retry.

Per-model reasoning settings also apply in both clients. Turning thinking
off suppresses the effort setting until thinking is enabled again. The
client controls how visible thoughts are folded.

Drove discovers user commands in `commands/*.md` and skills in
`skills/<name>/SKILL.md` beside the config file. Project commands under
`.drove/commands` and skills under `.agents/skills` or `.drove/skills` are
enabled automatically only for projects you’ve marked **Always** in terminal
chat. Review the commands, skills and project instructions before enabling
them. Before the first turn, `/skills project` adds instructions from
`AGENTS.md` (or `CLAUDE.md` in directories without `AGENTS.md`) to the system
message. Once the conversation has started, the system message stays unchanged.

Built-ins take precedence, followed by user entries, then project entries.
See [custom commands and skills](./chat-controls.md#custom-commands-and-skills).
