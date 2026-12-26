# `drove init`

[Docs](../README.md) / [CLI reference](../cli.md) / Init

Create a TOML configuration file. Use this once during manual setup or when
creating a separate configuration. The [installer](../getting-started.md)
can do this for you.

```text
drove [--config PATH] init [--auto-tune | --no-auto-tune] [--force]
```

```bash
drove init --auto-tune
drove config listen_host 127.0.0.1
drove config
```

Drove creates any missing parent directories and prints the config path,
models directory, listen address and idle timeout. It leaves model downloads
and server startup to [`drove models`](./models.md) and
[`drove serve`](./server.md).

| Option | Effect |
| --- | --- |
| `--auto-tune` (default `off`) | Detect the host. On Apple Silicon and Linux, enable runtime auto-tuning and save hardware-specific backend defaults and a memory budget when available. |
| `--no-auto-tune` | Write built-in defaults, including a limit of one loaded model and a 30-minute idle timeout. |
| `-f`, `--force` | [Rewrite the entire file](./config.md#how-drove-saves-the-file) without a confirmation prompt. Back up any settings you want to keep first. |

If the file already exists, `init` exits with status 1 unless you pass
`--force`. To keep existing settings, use [`drove config`](./config.md)
to change a key, or preview host recommendations with [`drove tune`](./tune.md)
before applying them.

## Choose a config file

The root `--config PATH` option takes priority over `DROVE_CONFIG`.
The default is `~/.config/drove/config.toml`. Environment overrides for
individual settings take effect when the file is loaded. `init` leaves them
out of the generated file.

```bash
drove --config ./test.toml init
drove --config ./test.toml config listen_port 9090
drove --config ./test.toml serve --host 127.0.0.1
```

Use the same path for subsequent commands, including clients such as
`drove chat`. The built-in listen address is `0.0.0.0` and the API has no
authentication. See [Choose a bind address](../operations.md#choose-a-bind-address).
