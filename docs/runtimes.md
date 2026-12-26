# Managed llama.cpp runtimes

[Docs](./README.md) / Managed llama.cpp runtimes

Drove can build its own llama-server when the system has none, or keep a
specialized build for one model. It ships pinned build recipes and the
[Clef-2](./clef.md) patch. The first install fetches source and compiles locally.
Serving never downloads, compiles or updates a runtime. See the
[`drove runtime` reference](./commands/runtime.md) for all subcommands, build
options and profile defaults.

## First install

Run these commands as the account that runs Drove. You'll need Git, CMake,
a C/C++ toolchain and Make or Ninja. Ninja is preferred when installed.
Run `drove doctor` and look for **llama.cpp build** under **Backends** to
check the tools for the detected hardware. On CUDA hosts, this also checks
whether `nvidia-smi` can report compute capability when installed.
Source installs, updates and rebuilds check the selected backend before
fetching source and compiling. Prebuilt servers need no compiler. Use
`drove runtime doctor` to verify already installed builds.

```bash
drove runtime install default --backend cpu --jobs 4
drove runtime list
drove runtime doctor
```

This creates the `default` profile. `build` is an alias for `install`. Omit
`--backend` to use hardware detection. If the matching development tools are
missing, install them or explicitly select CPU. A failed GPU build leaves the
current profile intact. It never silently switches to CPU.

| Backend | Additional requirements |
| --- | --- |
| `cuda` | NVIDIA driver, CUDA toolkit with nvcc |
| `rocm` | ROCm and hipcc |
| `metal` | macOS with Metal and Apple development tools |
| `vulkan` | Vulkan SDK with glslc and a GPU driver |
| `sycl` | Intel oneAPI environment with icpx |
| `cpu` | No GPU toolkit |

CUDA builds need the compiler even when the NVIDIA driver can run a
prebuilt server. Drove honors an explicit `--define CMAKE_CUDA_COMPILER=...`,
`CUDACXX` or `CUDAToolkit_ROOT`. Otherwise it looks for `nvcc` on `PATH`,
then under `CUDA_PATH` and `CUDA_HOME`, then at `/usr/local/cuda/bin/nvcc`.
To select a specific toolkit for one install, set `CUDACXX` to the compiler's
full path.

```bash
CUDACXX=/usr/local/cuda/bin/nvcc drove runtime install default --backend cuda --channel latest
```

For example, build a second profile for a CUDA device with compute capability 8.6
and select it for one model. Use your device's architecture.

```bash
drove runtime build workstation --backend cuda --define CMAKE_CUDA_ARCHITECTURES=86
drove models config qwen runtime workstation
```

Repeat `--define KEY=VALUE` for custom CMake settings. Use `--ref` with a
full Git commit, a build tag such as `b13185`, `latest` or `nightly` for a
one-time selection. For a trusted local fork pass `--source /path/to/llama.cpp`
and a committed revision. Uncommitted files are ignored. `--offline` uses
cached objects or a local Git repository. Supply a local source for offline
tag lookups. Custom build scripts must themselves support offline builds.

## Which binary runs?

A model's `runtime` setting takes precedence over the global setting.
Use `drove config runtime managed` to require managed builds globally.

| Selector | Behavior |
| --- | --- |
| `auto` (default) | Ordinary GGUF models use an explicitly configured `llama_server_bin`, then a working llama-server on PATH, then managed `default`. Clef uses its explicit environment override, then managed `clef`, then an explicitly configured custom binary. |
| `system` | Use `llama_server_bin`. For Clef set `DROVE_CLEF_LLAMA_SERVER_BIN` or configure a custom patched binary. |
| `managed` | Require the managed `default` or `clef` profile for that backend. |
| Other profile name | Require that exact managed profile and matching capability. |

The PATH check tests CLI availability. It cannot guarantee model compatibility.
Select a profile explicitly for model-specific requirements. MLX, ASR and TTS
use separate workers.

## Updates and recovery

Use [`drove runtime list -V`](./commands/runtime.md#drove-runtime-list) to
check each build's version, source and executable path. The active profile's
channel determines what `update` will install. If you want the newest upstream
build tag, [switch to the `latest` channel](./commands/runtime.md#drove-runtime-update).

```bash
drove runtime outdated
drove runtime update default --dry-run
drove runtime update default
drove runtime rollback default
drove runtime pin default
drove runtime unpin default
drove runtime rebuild default --offline
drove runtime gc
```

- `recommended` follows the recipe supplied by Drove or your local catalog.
  Upgrading Drove alone leaves installed builds unchanged. Run `update`
  without a name to check all eligible profiles.
- Custom flags, a one-time ref or `--recipe` default to `manual`. Reinstall
  explicitly to change the recipe. A pin also blocks reinstall and rebuild.
  `pin PROFILE BUILD_ID` verifies and selects an older build before pinning.
- For ordinary source builds, `--channel latest` tracks the highest numeric
  upstream build tag and `--channel nightly` tracks Git HEAD. Updates require
  an explicit command. These channels are unavailable for patched builds and
  archives. Review upstream changes before updating.
- Install reuses verified matching builds. Rebuild forces a fresh compile of
  the active source recipe, useful after CPU, compiler or GPU changes. Pass
  `--source` again if the commit is missing from the cache. Use `--dry-run`
  to inspect a plan without compiling. Ref lookup can still access Git.
- Staging, file hashes, CLI probes and GPU enumeration precede activation.
  A failed build leaves the prior selection in place. Existing processes keep
  their build until unloaded. Rollback swaps the active and previous builds
  for subsequent launches. Pin after rollback to hold that version.
- `gc` previews unused builds. `gc --apply` deletes them and `remove BUILD_ID`
  targets one. Both preserve live, active and previous builds. Source, patch
  and Python head caches are retained. Run `runtime doctor` to verify files
  and devices. Reinstall a damaged profile or roll back to a healthy build.

## Local catalog and prebuilt packages

The default store is `~/.local/share/drove/runtimes`. Override it with
`runtimes_dir` or `DROVE_RUNTIMES_DIR`. Use a private, machine-local directory
with file locking and atomic renames. Only install trusted code. Git sources,
CMake options, archives and Python packages can execute code as your user.

To maintain recommendations independently of a Drove release, place a JSON
recipe in `recipes/PROFILE.json` inside the store. Start with the JSON from
`drove runtime build PROFILE --dry-run`. For example, a CPU source recipe is

```json
{
  "commit": "62e9a6c5690a52758c4c0e0ae2512b3f5ddb6d1c",
  "backend": "cpu",
  "flags": ["GGML_NATIVE=OFF"]
}
```

For a prebuilt package, add `archive` (absolute local path or HTTPS URL)
and `sha256` (64 lowercase hex characters from a trusted source). Package
the executable `llama-server` and its matching shared libraries at the tar
root, with relocatable library paths. For Clef specify `"clef": true` and
include the patched binary or library. Clef source recipes also require
the patch digest from the Clef dry run. Verify actual model output before
deploying. A checksum and CLI probe cannot validate numerical behavior.

Use `drove runtime install PROFILE --recipe /path/to/recipe.json` for a
one-off install. Drove does not operate a remote binary distribution service.
