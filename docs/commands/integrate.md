# `drove integrate`

[Docs](../README.md) / [CLI reference](../cli.md) / Integrate

Connect a coding agent to Drove. For pi, opencode or Kilo Code, register
local models as an OpenAI-compatible provider. For [bb](#drove-integrate-bb),
register Drove itself as an ACP agent.

```text
drove integrate [AGENT] [MODEL ...] [OPTIONS]
```

## Guided setup

Run `drove integrate` without an agent in a terminal to be guided through
the setup:

1. **Agents.** Choose one or several. Each one shows whether it is installed
   and how many Drove models it already has. Agents you leave unchecked are
   not changed. bb is listed when it is installed.
2. **Update or remove**, only when a chosen agent is already connected.
   Removing affects only the connected ones.
3. **Models**, with context size and capabilities. Every chosen agent gets
   the same models. All start checked for new agents. Otherwise the models
   already registered start checked, and unchecking one removes it. bb skips
   this step and the next.
4. **Default model** for every chosen agent, or keep each agent's current one.
5. **Review** of the models, server URL, files and backups. Apply the changes
   or print the resulting config without writing.

Use **↑/↓** and **Enter**. In the agent and model lists, **Space** checks an
item and **a** checks all or none. With no agent checked, **Enter** chooses
the highlighted one. **Esc** returns to the previous step and **q** cancels.
Nothing is written until you apply the changes in the review. Config files for
all chosen agents are then written together: if one fails, Drove rolls back
the others. bb is registered after them.

Options still work and are not asked again. For example, `drove integrate
--remove` asks only for the agents and a review, and `drove integrate --dry-run`
prints the result instead of the review. bb is offered only without
`--default`, `--base-url`, `--provider-id` and `--file`. With `--file`, choose
one agent.

If the Go client is unavailable, Drove asks the same questions as numbered
prompts. Without a terminal, name the agent: `drove integrate opencode`.

## pi, opencode and Kilo Code

Use `pi`, `opencode` or `kilo` as `AGENT`. Preview the changes, apply them,
then restart the agent. Have [`drove serve`](./server.md) running when you
send the first prompt. Registration reads local model metadata and works
while the server is stopped.

```bash
drove integrate opencode --dry-run
drove integrate opencode
drove integrate pi qwen --default qwen
drove integrate kilo qwen --base-url http://127.0.0.1:9090/v1
```

- **With model names**, add or refresh the named models. Use names from
  [`drove models list`](./models.md#drove-models-list).
- **Without names**, synchronize every chat model and remove stale entries
  from this provider. Drove skips speech and Clef decision models. Repeat
  after adding, reconfiguring or deleting models.
- **With `--remove`**, delete the named entries or the entire provider if you
  omit model names. For example, `drove integrate pi qwen --remove` clears
  only `qwen`. This leaves the local model files untouched.

Every registration updates the base URL for **all models in this provider**,
even when you name just one model. Repeat `--base-url` on later registrations
to keep a custom URL. Use a separate `--provider-id` for a second endpoint.

| Option | Effect |
| --- | --- |
| `-n`, `--dry-run` | Preview model details, paths and proposed JSON without writing. The transcript can contain private settings from other providers. |
| `-d`, `--default MODEL` | Set the agent's default to a model included in this sync. Cannot be combined with `--remove`. |
| `--remove` | Remove entries and clear affected model selections. |
| `--base-url URL` | Override the configured server URL, including `/v1`. Wildcard binds default to `127.0.0.1` for the client. |
| `--provider-id ID` (default `drove`) | Choose the provider key in the agent config. Use the same key when removing it. |
| `-f`, `--file PATH` | Choose the agent's config file. The root `--config` option selects Drove's own TOML file. |

### Files Drove changes

| Agent | Default location | Override |
| --- | --- | --- |
| `pi` | `~/.pi/agent/models.json` and the adjacent `settings.json` for model selections | `PI_CODING_AGENT_DIR` |
| `opencode` | `~/.config/opencode/opencode.json`, then existing `opencode.jsonc` or `config.json` | `OPENCODE_CONFIG` |
| `kilo` | `~/.config/kilo/kilo.json`, then existing `kilo.jsonc`, `opencode.json`, `opencode.jsonc` or `config.json` | `KILO_CONFIG` |

opencode and Kilo Code use `XDG_CONFIG_HOME` when set. Drove preserves other
providers and custom keys in retained model entries. Removing a model also
clears references to it in `model` and `small_model` for opencode and Kilo
Code, or `defaultModel` and `enabledModels` for pi.

Drove writes only changed files and lists the config and backup paths.
Before updating an existing config, Drove saves its exact bytes as
`<file>.bak`. The backup is private (mode `0600`) from creation, even for
a shared config. Drove atomically replaces any previous backup, including
a symlink, without writing through the link.

Drove keeps the config's permissions. If the config is a symlink, Drove
updates its target and saves the backup beside the link. If a write fails,
Drove attempts to roll back all changes. **JSONC comments are lost** when
a file is rewritten. Restart the agent to read the updated configuration.

### How Drove infers capabilities

- **Context** comes from the model's settings, shared defaults or training
  metadata, with a fallback of 4,096 tokens. On GGUF, `-c` in `extra_args`
  takes precedence over `ctx_size`, and zero uses the training context.
  Without a unified KV cache, Drove divides the context across explicit
  parallel slots (`n_parallel`). It applies `--kv-unified-per-slot` and
  the training limit.
- **Output** starts at a quarter of the context, bounded to 1,024–32,768
  tokens and capped at half the context.
- **Vision** requires a detected or configured GGUF projector (`mmproj`).
  `--no-mmproj` disables it. The MLX worker is text-only.
- **Tools and reasoning** are inferred from the chat template, including
  llama-server template overrides and the MLX tokenizer template. For
  llama-server, `--no-jinja` disables both and `--reasoning-budget 0`
  disables reasoning.

## `drove integrate bb`

Make sure `bb` and `drove` are on the host's PATH. Preview and register the
agent, then choose **drove** (provider ID `acp-drove`) in bb.

```bash
drove integrate bb --dry-run
drove integrate bb
```

Drove uses `bb plugin config provider-acp` to update only the `drove` entry
in `customAgents`. The entry launches [`drove acp`](./acp.md) and advertises
manual compaction and permission modes. Reconnect or start a new thread
after updating the registration.

bb accepts only `-n` / `--dry-run` and `--remove`. The preview prints the
merged array, which may contain private settings from other agents. Use
`drove integrate bb --remove` to remove just this entry.
