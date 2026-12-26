# `drove completions`

[Docs](../README.md) / [CLI reference](../cli.md) / Completions

Enable Tab completion for Drove commands, flags and supported arguments.
Use `install` for automatic setup, or `generate` to manage the script yourself.

```bash
drove completions shells
drove completions install zsh --dry-run
drove completions install zsh
```

## `drove completions shells`

List `bash`, `zsh`, `fish` and `powershell`. The `(detected)` marker comes
from `$SHELL`, which can differ from the current shell. Pass a shell name
explicitly in that case.

## `drove completions generate`

```text
drove completions generate [SHELL]
```

Print the completion script to stdout without changing shell startup files.
If you omit `SHELL`, Drove reports a detected shell on stderr and falls back
to Zsh if detection fails.

```bash
drove completions generate bash > ./drove.bash
source ./drove.bash
```

This example enables completions in the current Bash session.

## `drove completions install`

```text
drove completions install [SHELL] [--dry-run]
```

Omit `SHELL` to use the detected shell. If detection fails, installation
stops and asks for a shell name. `--dry-run` shows the destination and
missing activation lines without writing any files.

Installation creates missing directories, replaces the generated script and
appends missing activation lines to the startup file. Restart the shell or
reload the indicated file after installation.

| Shell | Script | Activation |
| --- | --- | --- |
| `bash` | `~/.bash_completions/drove` | `source ~/.bashrc` |
| `zsh` | `~/.zfunc/_drove` | `source ~/.zshrc` loads the updated `fpath` and initializes completion. |
| `fish` | `~/.config/fish/completions/drove.fish` | Fish loads it automatically. |
| `powershell` | `~/.config/powershell/drove.ps1` | `. ~/.config/powershell/Microsoft.PowerShell_profile.ps1` |

To undo installation, remove the generated script and the lines Drove added
under `# drove shell completions`. Keep any shared Zsh setup your other
completions rely on.
