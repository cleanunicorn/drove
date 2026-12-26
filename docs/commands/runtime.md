# `drove runtime`

[Docs](../README.md) / [CLI reference](../cli.md) / Runtime

Install and manage private builds of llama.cpp. A *profile* such as
`default` or `clef` selects an active build and remembers one previous build
for rollback. A *build ID* identifies a particular installation, even when
several builds use the same Git commit. Use `drove runtime list` to find both.

[Install](#drove-runtime-install) · [Build](#drove-runtime-build) ·
[List](#drove-runtime-list) · [Doctor](#drove-runtime-doctor) ·
[Outdated](#drove-runtime-outdated) · [Update](#drove-runtime-update) ·
[Rebuild](#drove-runtime-rebuild) · [Rollback](#drove-runtime-rollback) ·
[Pin](#drove-runtime-pin) · [Unpin](#drove-runtime-unpin) ·
[Garbage collection](#drove-runtime-gc) · [Remove](#drove-runtime-remove)

Run these commands as the user who runs Drove. Builds live in
`~/.local/share/drove/runtimes/` by default, configurable via `runtimes_dir`
or `DROVE_RUNTIMES_DIR`. Installing a runtime leaves running models alone.
The next backend launch uses the [runtime selection rules](../runtimes.md#which-binary-runs).
In `auto` mode, a working system llama-server can still take priority.

## `drove runtime install`

```text
drove runtime install [PROFILE] [OPTIONS]
```

Compile llama-server from source or install a verified archive.
`PROFILE` defaults to `default`. Use `clef` for the patched [Clef-2 runtime](../clef.md#install-the-runtime),
or choose a name for another build. Names start with a letter or digit and
can contain letters, digits, dots, underscores and hyphens up to 96 characters.
The selectors `auto`, `system` and `managed` are reserved.

```bash
drove runtime install --backend cpu --dry-run
drove runtime install default --backend cpu --jobs 4
drove runtime doctor
drove models config qwen runtime managed
```

The last line requires the managed default on the next launch of `qwen`.
See [first install](../runtimes.md#first-install) for compilers and
backend-specific prerequisites. Only install trusted sources, recipes and
archives. Build scripts and installed programs run as your user.

Source builds check for the selected backend's compilers and build tools
before fetching source. Run [`drove doctor`](./doctor.md) to check the tools
for the detected hardware first. Resolving a tag, `latest` or `nightly`
requires Git before these checks can run. Before the first managed install,
Drove can use the system server to detect GPUs.

Drove reuses a verified build when the profile, recipe, platform and
toolchain match. Otherwise, it stages a new build, records its source and
file hashes, checks the executable and verifies device visibility for GPU builds.
A failed installation leaves the previous selection in place. A successful
one prints the active build ID.

| Option | Effect |
| --- | --- |
| `--backend BACKEND` | Select `cpu`, `cuda`, `rocm`, `metal`, `vulkan` or `sycl`. The built-in source recipe uses hardware detection by default. |
| `--ref REF` | Choose a one-time revision by full lowercase Git SHA, a build tag such as `b13185`, `latest` or `nightly`. |
| `--define KEY=VALUE` | Supply a CMake setting. Repeat for additional settings. |
| `--recipe PATH` | Read a trusted [JSON recipe](../runtimes.md#local-catalog-and-prebuilt-packages) with a pinned commit. Omit `--backend`, `--ref` and `--define`. Archives also require a SHA-256 digest. |
| `--channel CHANNEL` | Choose how [updates](#drove-runtime-update) find the next recipe. Defaults to `recommended`, or `manual` with `--ref`, `--define` or `--recipe`. |
| `--with-head` (default `off`) | For Clef only, use uv to install the pinned Python classification code and its dependencies in a private directory. Otherwise provide `clef2` on PATH if the managed head is absent. |

### Shared build options

| Option | Accepted by | Effect |
| --- | --- | --- |
| `--source DIR` | `install`, `build`, `outdated`, `update`, `rebuild` | Resolve Git refs and fetch missing commits from a local llama.cpp repository. Only committed changes are used. Defaults to upstream. |
| `--offline` (default `off`) | Same commands | Use cached objects or a local source and skip network downloads. Supply `--source` to look up tags or HEAD offline. Custom build scripts must also support offline operation. |
| `--jobs N` (default `4`) | `install`, `build`, `update`, `rebuild` | Run up to `N` parallel compile jobs. The minimum is 1. |
| `--dry-run` (default `off`) | `install`, `build`, `update`, `rebuild` | Show the plan without installing or activating a build. Install and build also print the recipe JSON. Resolving refs can still contact Git. |

To turn these options off explicitly, use `--no-with-head`, `--no-offline`
or `--no-dry-run`.

## `drove runtime build`

```text
drove runtime build [PROFILE] [OPTIONS]
```

Alias for [`install`](#drove-runtime-install), including its defaults, archive
support and cache reuse. Use [`rebuild`](#drove-runtime-rebuild) to force a
fresh compile. For example, on a CUDA device with compute capability 8.6,
create a named profile and select it for one model.

```bash
drove runtime build workstation --backend cuda --define CMAKE_CUDA_ARCHITECTURES=86
drove models config qwen runtime workstation
```

## `drove runtime list`

```bash
drove runtime list
drove runtime list --verbose
```

Show the runtime store and each managed build's profile, ID, llama.cpp
version, source type, backend, abbreviated commit and status. The active
build shows its update channel or `pinned`. The previous build is marked
`rollback`. Other installed builds show as `cached`. An active build is
the profile's selection for the next launch. In `auto` mode, a system
llama-server can still [take priority](../runtimes.md#which-binary-runs).

Use `--verbose` or `-V` for the global runtime setting and each build's full
version, commit, platform, source and llama-server path. The report also
shows the channel behind a pin, the local catalog path, the archive
checksum and the Clef patch when applicable.

- New source builds record the upstream URL or local Git checkout used to
  fetch the commit. If the commit was already cached, the source is Drove's
  Git cache. Older builds can show `repository not recorded`. Reusing an
  installed build preserves its original record.
- Archives show their local path or download URL. The report omits URL
  credentials, query strings and fragments.

Listing reads local records without running the binaries or contacting
upstream. Run [`drove runtime doctor`](#drove-runtime-doctor) to verify the
files or investigate an invalid manifest.

## `drove runtime doctor`

Verify installed builds, including cached versions and any missing active or
rollback targets. Drove checks platform compatibility, file hashes,
llama-server's version and help, GPU visibility when applicable, and the
patch for Clef. A failed check exits with status 1. An empty store is valid.
Use [`drove doctor`](./doctor.md) to inspect the whole host.

## `drove runtime outdated`

```text
drove runtime outdated [PROFILE] [--source DIR] [--offline]
```

Preview available updates for one profile or all installed profiles. This
performs the same checks as `update --dry-run` and leaves the store unchanged.
Git lookups may use the network. A pending update prints its backend, action
and old and new commits. An available update alone is a successful check.
See [shared build options](#shared-build-options) for offline lookups.

## `drove runtime update`

```text
drove runtime update [PROFILE] [--dry-run] [--source DIR] [--offline] [--jobs N]
```

Update one profile, or **all eligible profiles** when you omit the name.
Drove skips pinned and manual profiles and leaves unchanged recipes alone.
Each profile updates independently. If one fails, others can still update
and the command exits with status 1. See [shared build options](#shared-build-options)
to preview updates or limit parallel compilation.

```bash
drove runtime outdated
drove runtime update default --dry-run
drove runtime update default
```

The channel chosen at installation controls what counts as an update.

| Channel | Update behavior |
| --- | --- |
| `recommended` | Follow the local `recipes/PROFILE.json` catalog or the recipe bundled with Drove. To customize a recommendation, edit the local catalog. |
| `manual` | Keep this recipe until you explicitly run `install` or `build` again. |
| `latest` | Follow the highest numbered upstream `bNNNN` build tag. |
| `nightly` | Follow the source repository's Git HEAD. |

If `update` reports `current` on `recommended` and you want the newest
upstream tag, switch channels with `install`. For example, to keep CUDA
on the default profile, preview the change, then activate it.

```bash
drove runtime install default --backend cuda --channel latest --dry-run
drove runtime install default --backend cuda --channel latest
```

For subsequent tags, run `drove runtime update default`. For a one-time
selection, use [`install --ref`](#drove-runtime-install) instead.

Tracking `latest` or `nightly` requires ordinary, unpatched source builds.
Omit `--ref` and `--recipe` when selecting either channel. Only an explicit
runtime command updates builds. [`drove upgrade`](./upgrade.md) updates the
application separately.

## `drove runtime rebuild`

```text
drove runtime rebuild [PROFILE] [--jobs N] [--offline] [--source DIR] [--dry-run]
```

Recompile the active source recipe even when a cached build matches.
`PROFILE` defaults to `default`. Use this after a compiler or hardware change.
Manual profiles can be rebuilt. Pinned profiles must be unpinned first,
and archives have no source recipe to rebuild. Supply `--source` again if
a required commit is available only in a local fork. See
[shared build options](#shared-build-options) for job limits and offline builds.

```bash
drove runtime rebuild default --offline
```

## `drove runtime rollback`

```text
drove runtime rollback [PROFILE]
```

Verify the previous build, swap it with the active build and print the new
active ID. `PROFILE` defaults to `default`. The profile must be unpinned
and have a rollback target. A second rollback swaps back. For Clef only the
backbone changes. Pin the result to prevent the next update from replacing it.

```bash
drove runtime rollback default
drove runtime pin default
```

## `drove runtime pin`

```text
drove runtime pin [PROFILE] [BUILD_ID]
```

Freeze a profile's current build. `PROFILE` defaults to `default`. To switch
to a different installed build first, pass the profile name followed by a build
ID from `drove runtime list`. Drove checks that the build belongs to this
profile and verifies it before activation. A pin blocks updates, reinstalls,
rebuilds and rollback.

## `drove runtime unpin`

```text
drove runtime unpin [PROFILE]
```

Remove the pin and print the unchanged active ID. `PROFILE` defaults to `default`.
The profile keeps its channel, so a manual profile still skips updates.

```bash
drove runtime unpin default
drove runtime outdated default
```

## `drove runtime gc`

```text
drove runtime gc [--apply]
```

Preview unused builds across all profiles. Pass `--apply` (default `off`) to delete
eligible builds immediately or `--no-apply` to request a preview explicitly.
Both cleanup commands protect active builds, rollback
targets and builds in use, and leave the source, patch and Python head caches
alone. Drove skips invalid manifests during cleanup.

```bash
drove runtime gc
drove runtime gc --apply
```

## `drove runtime remove`

```text
drove runtime remove BUILD_ID
```

Delete one unused build immediately. Copy its full ID from the `BUILD`
column of `drove runtime list`. Use `drove runtime gc` to check which IDs
are eligible. The command fails if the ID is unknown or protected.
