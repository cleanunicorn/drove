# `drove upgrade`

[Docs](../README.md) / [CLI reference](../cli.md) / Upgrade

Update the installed Drove CLI using `uv`. The usual target is the latest
commit on `main`. You can also install a specific revision or a local checkout.
The command works even with a broken `config.toml`.

**Let active requests finish first.** A successful upgrade can restart a
running [background user service](../operations.md#install-a-background-user-service).

```bash
drove upgrade --dry-run
drove upgrade
drove --version
```

## Options

```text
drove upgrade [--repo URL_OR_PATH] [--ref REF] [--extras LIST] [--force] [--dry-run]
```

| Option | Effect |
| --- | --- |
| `--repo URL_OR_PATH` | Install from a Git URL or an existing checkout directory. By default, Drove reuses the recorded Git repository or falls back to `https://github.com/cleanunicorn/drove.git`. |
| `--ref REF` | Select a Git branch, tag or commit for this installation. The default is the repository's current default branch. A previous `--ref` does not pin future upgrades. |
| `--extras LIST` | Replace the installed extras with a comma-separated list such as `asr,mlx`. Pass `--extras ''` for none. |
| `-f`, `--force` | Reinstall even when current. Also allows replacement of an editable development install. |
| `-n`, `--dry-run` | Print the proposed `uv` command. Skip the remote revision check, installation and service restart. |

```bash
drove upgrade --ref v0.59.0          # install a release tag
drove upgrade --repo ~/src/drove     # install the local working tree
drove upgrade --repo . --ref HEAD    # install the committed revision from this checkout
drove upgrade --extras '' --dry-run  # preview a minimal install
```

## How Drove selects an update

Drove requires `uv` and reads its tool receipt to preserve the installed
extras, Python version, `--with` packages and `--with-editable` paths. Without
a usable receipt, Drove installs a new uv tool with Python 3.14 and the
`asr,mlx` extras by default. Check which `drove` is on `PATH` if you also
have a pip or pipx installation.

Git sources require `git`. A plain upgrade compares the recorded installation
commit with the repository's default branch. A match exits successfully
without reinstalling. If the commits differ or the check is inconclusive,
Drove runs `uv tool install --force --upgrade` and shows its progress.
Passing `--repo`, `--ref`, `--extras` or `--force` skips the comparison.

- **Local checkout** — A plain upgrade that reinstalls switches to GitHub.
  Use `--repo PATH` each time to keep installing the local tree, including
  uncommitted changes. Adding `--ref` selects a committed revision via Git.
  Both `make install` and `drove upgrade --repo PATH` record the revision
  when the checkout stays clean and unchanged during installation. A later
  comparison uses that record even if the checkout moves or changes.
- **Editable install** — Update the checkout directly to stay in development
  mode. Drove refuses to replace it unless you provide `--force` or `--repo`.

## After installation

Drove runs the new executable with `--version`. If it verifies a newer release,
Drove shows the [changelog](../../CHANGELOG.md) entries since your previous
version, newest first. For example, upgrading from 0.62.0 to 0.62.2 shows
the notes for 0.62.2 and 0.62.1. Drove reads the notes from the installed
package without a separate download. Links to files in the repository appear
as plain labels. Drove skips unreleased changes, same-version reinstalls and
downgrades. Missing notes do not interrupt the upgrade.

After verification, Drove requests a restart of a running user service on
Linux or macOS, even if you close a pager while reading the changelog.
Stopped services stay stopped. Restart a manually launched server yourself.

An installation failure exits with an error. A failed version check or
service restart produces a warning after installation. If verification
fails, Drove skips the restart. Check `"$(uv tool dir)/drove/bin/drove" --version`
before restarting. For a service manager error, follow the printed retry
command. Check [`drove server status`](./server.md#drove-server-status)
after the restart.

The first GGUF inspection after an upgrade can download or build a matching
[Blood reader](../configuration.md#blood-gguf-reader).
The next interactive chat downloads or builds a matching client if needed. See
[updating a standalone client](../go-migration.md#updating-a-standalone-client)
if you installed one separately. To update managed llama.cpp builds, use
[`drove runtime update`](./runtime.md#drove-runtime-update).
