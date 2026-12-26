# `drove sessions`

[Docs](../README.md) / [CLI reference](../cli.md) / Sessions

Export a saved conversation without starting the server or loading a model.
To continue a conversation, use [`drove chat --resume`](./chat.md#saved-conversations).

## `drove sessions export`

```text
drove sessions export ID [--model MODEL] [--output PATH] [--format md|html] [--force]
```

In chat, use `/save` to save the current session and `/info` to find its ID.
Replace the example ID with yours.

```bash
drove sessions export 20261209-101500
drove sessions export 20261209-101500 -m qwen -o chat.html
```

Drove looks in `sessions_dir` (default `~/.local/share/drove/sessions`)
across working directories. An exact ID wins. Otherwise a prefix must
match just one session. If several match, supply a longer ID or filter by model.

| Option | Effect |
| --- | --- |
| `-m`, `--model MODEL` | Only search sessions saved under this model name. |
| `-o`, `--output PATH` | Write to a file in an existing directory. By default, create `<title-slug>-<id>.<format>` in the current directory. |
| `-f`, `--format FORMAT` | Select `md` (also `markdown`) or `html` explicitly. Otherwise `.html` and `.htm` select self-contained HTML and other paths use Markdown. |
| `--force` | Replace an existing output file. Without this flag, Drove refuses to overwrite it. |

The export includes session metadata, messages, recorded thinking, tool arguments
and results. Attached images appear as text placeholders. Drove restores archived
turns and tool output from before compaction. The in-chat `/export` command
captures the current conversation as it appears after compaction.

Review the file before sharing it. System prompts, local paths and tool output
may contain private information. The saved session itself stays unchanged.
