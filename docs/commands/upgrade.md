# `drove upgrade`

[Docs](../README.md) / [CLI reference](../cli.md) / Upgrade

Update the installed Drove CLI using `uv`. The usual target is the
[latest release](https://github.com/cleanunicorn/drove/releases/latest), which
includes prebuilt binaries, so you do not need Go. You can also install a specific revision or a local checkout.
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
| `--ref REF` | Select a Git branch, tag or commit for this installation. The default is the latest release. A previous `--ref` does not pin future upgrades. |
| `--extras LIST` | Replace the installed extras with a comma-separated list such as `asr,mlx`. Pass `--extras ''` for none. |
| `-f`, `--force` | Reinstall even when current. Also allows replacement of an editable development install. |
| `-n`, `--dry-run` | Print the proposed `uv` command. Still looks up the latest release, but skips the installed-revision check, installation and service restart. |

```bash
drove upgrade --ref v0.59.0          # install a release tag
drove upgrade --ref main             # install unreleased changes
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

Git sources require `git`. A plain upgrade asks GitHub for the latest published
release. If the lookup fails or the release has no tag, Drove exits without
changing anything. A repository without GitHub releases uses its default
branch, as does `--repo URL` without `--ref`.

Drove then compares the recorded installation commit with that release. A match,
or a newer installed version, exits successfully without reinstalling. An
install from `main` with the same version number but different commits moves to
the release. If the commits differ or the check is inconclusive, Drove runs
`uv tool install --force --upgrade` and shows its progress.
Passing `--repo`, `--ref`, `--extras` or `--force` skips the comparison.

Code from `main` may not match any release's prebuilt binaries. You then need
[Go 1.25+](../go-migration.md#prebuilt-binaries-and-go-requirement) to build them.

- **Local checkout** — A plain upgrade that reinstalls switches to the GitHub release.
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

Before restarting a running service, Drove uses the newly installed version
to prepare [its proxy](./server.md). The check ignores a `DROVE_PROXY_BIN`
override in your shell and may take a few minutes on a slow connection.
If Drove cannot locate the installed interpreter or the check fails, times
out or stops unexpectedly, the previous server keeps running. Check
[`drove doctor`](./doctor.md), fix the problem and use the restart command
in the warning. Older releases that shipped without a proxy helper can
restart without this step.

The next interactive chat downloads or builds a matching client if needed. See
[updating standalone binaries](../go-migration.md#updating-standalone-binaries)
if you installed a client or proxy separately. To update managed llama.cpp builds, use
[`drove runtime update`](./runtime.md#drove-runtime-update).
