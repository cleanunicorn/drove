# Working on Drove

Follow the [contribution guide](docs/contributing.md) for setup, checks and
changelog entries.

## Keep command documentation in sync

Whenever you add, change, rename or remove a command or subcommand, update
its documentation in the same change. This includes behavior changes that
leave `--help` unchanged.

1. Compare the implementation and `uv run drove <command> <subcommand> --help`
   with the guide in `docs/commands/<command>.md`. Update the purpose, syntax,
   examples, defaults, output, prompts and side effects that changed.
2. Update the [CLI index](docs/cli.md). Give each subcommand a heading such
   as `` ## `drove models list` `` and link directly to it. Link new top-level
   guides from [README.md](README.md#commands) and the [docs hub](docs/README.md#command-guides).
   Remove stale links and examples after renames or removals.
3. Run `make docs-update` to refresh [CLI help](docs/cli-help.md) and check
   the guides. Review the diff and fix any gaps. Run `make docs-check` for
   the same checks without rewriting files.

The checks compare literal defaults in each command section with Typer.
Use the [default formats](docs/contributing.md#document-command-defaults)
so a changed value fails the check even after regenerating help. Update
the guide yourself and rerun `make docs-check`. Verify examples, side effects
and defaults chosen by configuration or command handlers manually.
