# `drove config`

[Docs](../README.md) / [CLI reference](../cli.md) / Config

Inspect the settings Drove uses or save one application setting. For the
full list of keys, types and defaults, see [Configuration](../configuration.md#global-settings).

```text
drove [--config PATH] config [KEY [VALUE]]
```

| Form | Result |
| --- | --- |
| `drove config` | Show the selected file and effective settings, including defaults and environment overrides. |
| `drove config KEY` | Print a single value to stdout for a shell script. Use dotted names such as `llama_server.n_gpu_layers` for nested defaults. |
| `drove config KEY VALUE` | Validate the change and rewrite the selected TOML file. The file must already exist. Create it with [`drove init`](./init.md). |

```bash
drove config listen_port
drove config listen_host 127.0.0.1
drove config default_model qwen
drove config llama_server.n_gpu_layers -- -1
```

Use `--` before a value beginning with a dash so the CLI treats it as an
argument. Quote paths containing spaces. Boolean keys accept `true`/`false`,
`on`/`off`, `yes`/`no` and `1`/`0`, ignoring case. Edit lists and tables such
as `allowed_tools` directly in TOML. To clear the default model, run
`drove config default_model ""`.

For example, to keep two models loaded for up to an hour of inactivity
with a combined weight budget of 24 GB, set both
[eviction limits](../configuration.md#model-eviction) and the idle timeout.

```bash
drove config max_loaded_models 2
drove config max_memory 24GB
drove config idle_timeout_seconds 3600
```

Setting `idle_timeout_seconds` to `0` disables idle unloading. The server
can still evict a model to make room for another.

## Which settings change?

Drove uses `--config PATH`, then `DROVE_CONFIG`, then
`~/.config/drove/config.toml`. For each setting, the environment takes priority
over the file, followed by built-in defaults. A write preserves the other file
values and leaves environment overrides out of the file. Rewriting TOML loses
comments and custom formatting.

For example, `DROVE_LISTEN_PORT=9000 drove config listen_port` prints `9000`
for that invocation. If the variable is exported, it keeps overriding any port
you save until you unset it.

- Use [`drove models config qwen`](./models.md#drove-models-config) to inspect
  the settings that apply to one model and where they came from.
  `drove models config --global` controls shared model defaults. A model's
  own overrides take precedence.
- The server can reload settings such as the idle timeout while running.
  Restart it to change the bind address or port. Backend arguments apply on the
  next model start. See [Reload behavior](../configuration.md#reload-behavior).
- An unknown key or invalid change exits with an error. You can replace a bad
  value if the resulting file validates. Fix broken TOML syntax by hand or use
  `drove init --force` to reset the entire file.

## How Drove saves the file

On Linux, Drove normally writes a temporary file and replaces `config.toml`
only after the write succeeds. It updates the existing file in place if
replacement could change its access controls, extended attributes or hard
links. It also writes in place on macOS and when it cannot check the file's
attributes or the parent directory's default access control list (ACL).
An interrupted in-place write can leave a partial file.
