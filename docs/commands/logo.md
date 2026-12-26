# `drove logo`

[Docs](../README.md) / [CLI reference](../cli.md) / Logo

Preview the terminal artwork without changing your configuration. Run
`drove logo` to print the gallery or `drove logo STYLE` to preview one design.

```bash
drove logo
drove logo mini
DROVE_LOGO_ANIMATION=hop drove logo block
```

Use a lowercase style name from the gallery. The choices are `block`,
`classic`, `outline`, `pixel`, `stampede`, `crest`, `wire`, `shade`, `ranch`,
`terminal` and `mini`.

## Set the startup banner

| Environment variable | Effect |
| --- | --- |
| `DROVE_LOGO` | Select a style, use `random` to vary the design, or `off` to hide the banner. The default is `block`. |
| `DROVE_LOGO_ANIMATION` | For `block`, choose `reveal`, `hop`, `nod`, `shake`, `charge`, `snort` or `sparkle`. The default picks a move at random. Other designs use `reveal`. Set `0`, `false` or `off` to disable motion. |

For example, `export DROVE_LOGO=mini` changes the banner for subsequent
commands in your shell. Add the export to your shell startup file to keep it.

The banner appears in interactive help, new chats and commands such as
[`drove doctor`](./doctor.md). [`drove server status --watch`](./server.md#drove-server-status)
animates it once when space permits. Headless chat and redirected reports skip
startup banners. Explicit previews still work with `DROVE_LOGO=off`, and
redirecting a preview prints static artwork.

The setup wizard calls `drove logo --startup` internally to show the
configured banner once in a terminal.
