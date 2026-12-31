"""Which checks a shell command runs, and whether one passing run settles an earlier one.

Reading shell this way is approximate, so doubt keeps a check unresolved. Keeping one
that passed costs another run. Clearing one that did not hides a broken test.
"""

import configparser
import json
import os
import re
import shlex
import tomllib
from dataclasses import dataclass, replace
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from drove.tool_policy import (
    join_tool_path,
    normalize_command,
    resolve_path,
    split_leading_cd,
)

_CHECK = re.compile(
    r"(?:uv run |poetry run |npx |bunx |python[0-9.]* -m )?"
    r"(?:pytest|unittest|ruff check|mypy|pyright|flake8|vitest|jest|tsc|eslint"
    r"|go test|cargo (?:test|check)|make (?:test|check|lint)"
    r"|(?:npm|pnpm|yarn) (?:run )?(?:test|lint|build)|git diff --check"
    r"|python[0-9.]* [^\s]*test[^\s]*)(?=[\s<>&)]|$)"
)
#: A module, program or test path that a launcher or pytest could not find.
_MISSING = re.compile(
    r"^(?:\S*python\S*: No module named|error: Failed to spawn:|Command not found:"
    r"|ERROR: file or directory not found:) (\S+)",
    re.MULTILINE,
)
#: How much of one command a reminder repeats to the model.
_LABEL_CHARS = 160


def _quoted(text: str) -> str:
    """Keep *text* exact on one line, escaped as in the model's own JSON if it must be."""
    return text if text.isprintable() else json.dumps(text)


@dataclass(frozen=True)
class Check:
    """One check and where it runs, however the script around it was written."""

    command: str
    directory: Path | None
    interactive: bool
    #: Commands before it that change its shell, such as activating a venv.
    setup: tuple[str, ...] = ()
    #: Where to rerun it, when that is not simply the working directory. With *setup*,
    #: this is where the setup starts.
    place: str = ""

    def label(self) -> str:
        command = _quoted(" && ".join((*self.setup, self.command)))
        if len(command) > _LABEL_CHARS:
            command = command[:_LABEL_CHARS] + "…"
        return command + self.place

    def did_not_run(self, output: str) -> bool:
        """Whether *output* says that something this check needs to start does not exist."""
        if self.directory and not self.directory.is_dir() and re.search(r"\bcd: ", output):
            return True
        problem = rf"{re.escape(self.command.split()[0])}: .*not found$|[Ss]yntax error"
        if re.search(rf"^\S*sh: (?:-c: )?(?:(?:line )?\d+: )?(?:{problem})", output, re.MULTILINE):
            return True
        words = self.command.split()
        return any(match[1].strip("`'") in words for match in _MISSING.finditer(output))


@dataclass(frozen=True)
class CheckScript:
    """The checks in a shell call, and how far to trust its exit status.

    ``direct`` is the check's own status. A ``chain`` joined only by ``&&`` proves its
    checks passed when it succeeds, but a failure may come from another command.
    ``compound`` proves nothing.
    """

    text: str
    kind: Literal["direct", "chain", "compound"]
    checks: tuple[Check, ...]
    #: Checks followed by a command that may change files, such as a formatter.
    outdated: frozenset[Check]
    #: Checks that ran while ``git stash`` had set the edits aside.
    without_edits: frozenset[Check]
    #: Whether edits are still set aside afterwards.
    stashed: bool


# --- Splitting a script into commands ---

_QUOTES = r"""'[^']*'|"(?:\\.|[^"\\])*\""""
_COMMENT = r"(?<![^\s;&|])\#[^\n]*"
_HEREDOC = re.compile(
    r"((?<!<)<<(?!<)-?[ \t]*\\?(['\"]?)([\w.-]+)\2[^\n]*\n).*?^\t*\3$", re.DOTALL | re.MULTILINE
)
_CONTINUATION = re.compile(rf"(\\[^\n]|{_QUOTES}|{_COMMENT})|\\\n", re.DOTALL)
_TOKEN = re.compile(
    rf"""\\.|{_QUOTES}|`[^`]*`
    |(?P<comment>{_COMMENT})
    |(?P<open>[$<>]?\()
    |(?P<close>\))
    |[<>]+[&|]?                                # redirections such as 2>&1
    |(?P<operator>&&|\|\||\|&|[;&|\n])         # sh reads the & of &> as one of these
    |(?P<unbalanced>['"`])
    """,
    re.DOTALL | re.VERBOSE,
)
#: Words that can come before a command, and how they open or close a conditional block.
_KEYWORDS = {"then": 1, "do": 1, "fi": -1, "done": -1, "elif": -1} | dict.fromkeys(
    ("{", "}", "!", "if", "while", "until", "else", "time"), 0
)
_FUNCTION = re.compile(r"[\w-]+\s*\(\)\s*(?:\{\s*)?")


@dataclass(frozen=True)
class _Command:
    text: str
    #: Subshells that start just before this command and end just after it.
    opens: int = 0
    closes: int = 0
    #: Whether it runs only if the one before it failed.
    fallback: bool = False
    #: The operator after it.
    then: str = ""


def _shell_commands(script: str) -> tuple[list[_Command], set[str]] | None:
    """Split *script* into its commands and the operators between them.

    Quoted text, comments, here-document bodies, substitutions and redirections are not
    operators. Returns None for unbalanced quotes.
    """
    script = _CONTINUATION.sub(lambda m: m[1] or "", _HEREDOC.sub(r"\1", script))
    commands: list[_Command] = []
    operators: set[str] = set()
    between: list[str] = []
    start = opens = subshells = substitutions = 0

    def add(text: str, closes: int = 0) -> None:
        nonlocal opens
        text = text.strip()
        if text and commands:
            # A line break after another operator only continues the command.
            operators.update([op for op in between if op != "\n"] or between)
        if text or opens or closes:
            commands.append(_Command(text, opens, closes, fallback="||" in between))
            opens = 0
        if text:
            between.clear()

    for token in _TOKEN.finditer(script):
        if token["unbalanced"]:
            return None
        before = script[start : token.start()]
        if token["open"]:
            if token["open"] != "(" or substitutions or before.strip() not in {"", *_KEYWORDS}:
                substitutions += 1
                continue
            add(before)
            subshells += 1
            opens += 1
        elif token["close"]:
            if substitutions:
                substitutions -= 1
                continue
            if not subshells:  # A case pattern.
                continue
            subshells -= 1
            add(before, closes=1)
        elif substitutions:
            continue
        elif token["operator"]:
            add(before)
            if commands and not between:
                commands[-1] = replace(commands[-1], then=token["operator"])
            between.append(token["operator"])
        elif not token["comment"] or before.strip():
            continue
        start = token.end()
    add(script[start:])
    # The status of `check;` is the check's own. That of `check &` is not.
    operators.update(op for op in between if op not in ";\n")
    return commands, operators


# --- Identifying the checks among those commands ---

#: Commands that change the shell they run in, so what follows runs differently.
_SHELL_SETUP = frozenset(
    "cd pushd popd . source export unset eval declare typeset readonly ulimit umask"
    " conda mamba micromamba nvm fnm pyenv module deactivate".split()
)
_SETS_UP = re.compile(rf"(?:^|\s)(?:{'|'.join(map(re.escape, _SHELL_SETUP))}|\w+=\S*)(?=\s|$)")
_QUOTED = re.compile(rf"\\.|{_QUOTES}", re.DOTALL)
#: What can vary between two runs of one check: spacing, comments and where output goes.
_INCIDENTAL = re.compile(
    rf"""(?P<kept>\\.|{_QUOTES})
    |(?:\s|{_COMMENT}
        |(?:(?<!\S)\d+)?>>?[&|]?\s*(?:\\.|{_QUOTES}|\$\([^()]*\)|[^\s<>;&|()'"\\])+
    )+
    """,
    re.DOTALL | re.VERBOSE,
)
_FIXES = re.compile(r"\s--fix(?=[\s=]|$)")
_NO_FILE = re.compile(rf"\d?>&\d|\d?>>?\s*/dev/null|{_COMMENT}")
#: Commands after a check that leave the files it tested alone.
_READS_ONLY = re.compile(
    r"(?:cd|echo|printf|true|:|exit|cat|head|tail|wc|grep|rg|ls|pwd"
    r"|git (?:--version|status|diff|log|show|add|commit|push)"
    r"|go (?:vet|build)|gofmt -l|cargo (?:clippy|build|fmt(?=\s.*--check))"
    r"|(?:npm|pnpm|yarn) (?:run )?type-?check|(?:uv run |npx |python[0-9.]* -m )?"
    r"(?:pylint|(?:ruff format|black|prettier)(?=\s.*--(?:check|diff))))(?=\s|$)"
)
_STASH = re.compile(r"git stash(?:\s+(\w+))?(?=\s|$)")


def _same_check(command: str) -> str:
    return _INCIDENTAL.sub(lambda match: match["kept"] or " ", command).strip()


def _place(directory: Path | None, interactive: bool, cwd: Path) -> str:
    where = _quoted(str(directory))
    if len(where) > _LABEL_CHARS:
        where = "…" + where[-_LABEL_CHARS:]
    if interactive:
        return f" (interactive shell in {where})" if directory else " (interactive shell)"
    return f" (in {where})" if directory is not None and directory != cwd.resolve() else ""


@dataclass(frozen=True)
class _Shell:
    """What is known about the shell at one point of a script."""

    #: The current directory, the one before it, and the one ``setup`` starts from.
    here: Path | None
    previous: Path | None
    base: Path | None
    setup: tuple[str, ...] = ()
    #: False after a change that may not have happened, such as one in an ``if``.
    known: bool = True

    def after(self, command: str) -> _Shell:
        """The shell after *command*, one of ``_SHELL_SETUP`` or an assignment."""
        target = self.previous if command == "cd -" else None
        if self.here is not None and (moved := split_leading_cd(f"{command} && :")):
            # Like the shell, apply ".." to the path as written, before any symlink.
            target = Path(os.path.normpath(join_tool_path(moved[0], self.here)))
        if target is None:
            return replace(self, setup=(*self.setup, command))
        if self.setup:
            return replace(self, here=target, previous=self.here, setup=(*self.setup, command))
        return replace(self, here=target, previous=self.here, base=target)


def _assigned(bare: str) -> list[str]:
    """The variables a command sets for the rest of the script, as in ``A=1 B=$(ls)``."""
    names = [re.match(r"(\w+)=", word) for word in bare.split()]
    # Before a command, an assignment does not outlast it.
    lasts = all(names) or "(" in bare or "`" in bare
    return [name[1] for name in names if name] if names and names[0] and lasts else []


def _may_edit(command: str, is_check: bool) -> bool:
    if is_check or _FIXES.search(command):
        return _FIXES.search(command) is not None
    bare = _NO_FILE.sub("", _QUOTED.sub("", command)).strip()
    return bool(bare) and (_READS_ONLY.match(bare) is None or re.search(r"[>(`]", bare) is not None)


def _find_checks(
    script: str,
    commands: list[_Command],
    start: Path | None,
    interactive: bool,
    cwd: Path,
    stashed: bool,
) -> tuple[tuple[Check, ...], frozenset[Check], frozenset[Check], bool]:
    shell = job = first = _Shell(start, None, start)
    outer: list[tuple[_Shell, _Shell]] = []
    before = "\n"
    last_run: dict[Check, int] = {}
    last_edit = -1
    without_edits: set[Check] = set()
    block = functions = 0
    in_case = False
    # A variable matters if it is exported, or if a check or what sets it up reads it.
    used = "\n".join(
        c.text for c in commands if _CHECK.match(c.text) or _SETS_UP.search(_QUOTED.sub("", c.text))
    )

    def changes_shell(bare: str) -> bool:
        if (words := bare.split()) and words[0] in _SHELL_SETUP:
            return True
        return any(
            name in os.environ
            or re.search(rf"\$\{{?{name}\b|\b(?:export|declare|typeset)\b.*\b{name}\b", used)
            for name in _assigned(bare)
        )

    for index, command in enumerate(commands):
        if before in {";", "\n", "&"}:
            job = shell
        outer.extend([(shell, job)] * command.opens)
        entered = shell
        text = command.text
        if function := _FUNCTION.match(text):
            functions += 1
            block += 1
            text = text[function.end() :]
        while (word := re.match(r"\S*", text)) and word[0] in _KEYWORDS:
            block += _KEYWORDS[word[0]]
            if word[0] == "}" and functions:
                functions -= 1
                block -= 1
            block = max(0, block)
            text = text[word.end() :].lstrip()
        bare = _QUOTED.sub("", text)
        is_check = _CHECK.match(command.text) is not None
        in_case = in_case or text.startswith("case ")
        if in_case and not is_check and _SETS_UP.search(bare):
            # The branches are not told apart, so any of them may have changed the shell.
            shell = first = replace(shell, known=False)
            outer = [(first, first)] * len(outer)
        if is_check:
            if shell.known and not block and "<<" not in bare:
                base = shell.base and shell.base.resolve()
                check = Check(
                    _same_check(text),
                    shell.here and shell.here.resolve(),
                    interactive,
                    shell.setup,
                    _place(base, interactive, cwd),
                )
            else:
                # Only the same script is known to run the same check.
                check = Check(script, start, interactive, place=_place(start, interactive, cwd))
            last_run[check] = index
            (without_edits.add if stashed else without_edits.discard)(check)
        elif changes_shell(bare):
            certain = not block and not command.fallback
            shell = shell.after(_same_check(text)) if certain else replace(shell, known=False)
        elif (stash := _STASH.match(bare)) and stash[1] in {None, "push", "save"}:
            stashed = True
        elif stash and stash[1] in {"pop", "apply", "drop", "clear", "branch"}:
            stashed = False
        if _may_edit(text, is_check):
            if bare.startswith("rm "):
                # Deleting a script that just passed does not undo its result.
                removed = {word for word in bare.split()[1:] if not word.startswith("-")}
                for check, run in last_run.items():
                    if run >= last_edit and removed <= set(check.command.split()):
                        last_run[check] = index
            last_edit = index
        for _ in range(command.closes):
            shell, job = outer.pop()
            entered = shell
        # What runs in the background or in a pipe has its own shell, so changes end there.
        kept = shell
        if command.then in {"&", "|", "|&"} and re.match(r"(?:\}|fi|done)(?!\S)", command.text):
            kept = first
        elif command.then == "&":
            kept = job
        elif {before, command.then} & {"|", "|&"}:
            kept = entered
        if shell != kept:
            shell = replace(shell, known=False)
        before = command.then
    outdated = frozenset(check for check, run in last_run.items() if run < last_edit)
    return tuple(last_run), outdated, frozenset(without_edits), stashed


def read_check_script(call: dict[str, str], cwd: Path, *, stashed: bool) -> CheckScript | None:
    """Read a foreground shell call. ``checks`` is empty when it runs none."""
    if call["name"] != "shell_execute":
        return None
    try:
        args = json.loads(call["arguments"])
    except ValueError:
        return None
    # A handoff returns the initial command's status even if the user then edits files.
    if not isinstance(args, dict) or args.get("background") or args.get("terminal") == "handoff":
        return None
    script = args.get("command")
    workdir = args.get("workdir") or "."
    if not isinstance(script, str) or not isinstance(workdir, str):
        return None
    script = normalize_command(script)
    parsed = _shell_commands(script)
    if parsed is None:
        return None
    commands, operators = parsed
    interactive = args.get("terminal") == "reuse"
    try:
        # A live terminal can report an unavailable cwd. Never resolve its
        # placeholder against Drove's own directory and clear an unrelated failure.
        start = None if interactive and not cwd.is_absolute() else resolve_path(workdir, cwd)
        found = _find_checks(script, commands, start, interactive, cwd, stashed)
    except OSError, RuntimeError, ValueError:
        found = _find_checks(script, commands, None, interactive, cwd, stashed)
    kind: Literal["direct", "chain", "compound"] = (
        "direct" if not operators else "chain" if operators == {"&&"} else "compound"
    )
    return CheckScript(script, kind, *found)


# --- Wider pytest runs ---

_PYTEST = re.compile(r"((?:uv run |poetry run |python[0-9.]* -m )?pytest)(?:\s+(.*))?", re.DOTALL)
#: Options that change neither which tests run nor their results.
_PYTEST_OUTPUT = re.compile(
    r"-[qvlx]+|-r\w+|--(?:verbose|quiet|exitfirst|showlocals|no-header|no-summary"
    r"|disable-warnings|tb=\w+|color=\w+|durations=\d+)"
)
#: Options the earlier run may have too. In the later one -s could be why a test that
#: reads stdin passes, and the others hide failures.
_PYTEST_EARLIER = re.compile(r"-[qvlxs]+|--(?:capture=no|maxfail=\d+|no-cov)")
#: Settings that make a run without a path or -k skip tests, and those with a value.
_ADDOPTS_SKIP = re.compile(
    r"-[a-z]*k|--(?:ignore|ignore-glob|lf|last-failed|sw|stepwise|co|collect-only|pyargs)(?:=|$)"
)
_ADDOPTS_VALUE = frozenset(
    "-m -n -p -W -o -c --dist --import-mode --junitxml --html"
    " --cov --cov-report --cov-config".split()
)
#: Where pytest looks for its settings, in order, and the table that holds them.
_PYTEST_CONFIGS = {
    "pytest.toml": "pytest",
    ".pytest.toml": "pytest",
    "pytest.ini": "pytest",
    ".pytest.ini": "pytest",
    "pyproject.toml": "tool.pytest",
    "tox.ini": "pytest",
    "setup.cfg": "tool:pytest",
}
_PYTEST_SKIPPED = ("*.egg", ".*", "_darcs", "build", "CVS", "dist", "node_modules", "venv")
#: Hooks in a conftest.py that can treat tests differently when they are named or matched by -k.
_CONFTEST_SKIPS = re.compile(
    r"collect_ignore|pytest_ignore_collect|config\.args|invocation_params|sys\.argv"
    r"|file_or_dir|option\.keyword|['\"](?:-k|keyword)['\"]"
)


@dataclass(frozen=True)
class _PytestRun:
    launcher: str
    paths: list[PurePosixPath]
    #: Whether ``-k`` or a ``::`` name picked some of the tests in those paths.
    filtered: bool


def _pytest_run(command: str, *options: re.Pattern[str]) -> _PytestRun | None:
    """What a pytest command selects. None if it has other options than *options*."""
    match = _PYTEST.fullmatch(command)
    if match is None:
        return None
    try:
        words = iter(shlex.split(match[2] or ""))
    except ValueError:
        return None
    paths: list[PurePosixPath] = []
    filtered = False
    for word in words:
        if word in {"-k", "--tb"}:
            filtered |= word == "-k"
            next(words, None)
        elif not any(option.fullmatch(word) for option in options):
            name, _, test = word.partition("::")
            path = PurePosixPath(name)
            if re.match(r"[-/~]", word) or re.search(r"[$`*?{]", word) or ".." in path.parts:
                return None
            paths.append(path)
            filtered |= bool(test)
    return _PytestRun(match[1], paths, filtered)


def _pytest_settings(folder: Path) -> dict[str, Any] | None:
    """The settings pytest reads in *folder*, or None if it would look further up."""
    for name, section in _PYTEST_CONFIGS.items():
        try:
            text = (folder / name).read_text()
        except FileNotFoundError, NotADirectoryError:
            continue
        settings: dict[str, Any]
        if name.endswith(".toml"):
            settings = tomllib.loads(text)
            for key in section.split("."):
                settings = settings.get(key, {})
            settings = settings | settings.get("ini_options", {})
        else:
            parser = configparser.RawConfigParser(strict=False, allow_no_value=True)
            parser.read_string(text)
            settings = dict(parser[section]) if parser.has_section(section) else {}
        if settings or "pytest" in name:
            return settings
    return None


def _setting(settings: dict[str, Any], name: str, default: tuple[str, ...] = ()) -> list[str]:
    value = settings.get(name)
    if value is None:
        return list(default)
    return shlex.split(value) if isinstance(value, str) else [str(item) for item in value]


def _plain_run_collects(directory: Path, paths: list[PurePosixPath]) -> bool:
    """Whether a pytest run of all of *directory* includes what naming *paths* there ran."""
    above = [directory, *directory.parents]
    below = {directory / part for path in paths for part in (path, *path.parents)} - {directory}
    if any(folder.is_dir() and _pytest_settings(folder) is not None for folder in below):
        return False  # Naming a path below here used these other settings.
    found = ((folder, _pytest_settings(folder)) for folder in above)
    root, settings = next(((f, s) for f, s in found if s is not None), (directory, {}))
    previous = ""
    for word in _setting(settings, "addopts"):
        if _ADDOPTS_SKIP.match(word):
            return False
        is_path = word and not word.startswith("-") and previous not in _ADDOPTS_VALUE
        if is_path and (directory / word.partition("::")[0]).exists():
            return False
        previous = word
    conftests = {folder / "conftest.py" for folder in (*above, *below)}
    conftests.update(directory.glob("*/conftest.py"), directory.glob("*/*/conftest.py"))
    for conftest in conftests:
        if conftest.is_file() and _CONFTEST_SKIPS.search(conftest.read_text(errors="replace")):
            return False
    # pytest reads testpaths only when it starts in the directory of its settings.
    roots = _setting(settings, "testpaths") if root == directory else []
    files = _setting(settings, "python_files", ("test_*.py", "*_test.py"))
    skipped = _setting(settings, "norecursedirs", _PYTEST_SKIPPED)
    if any("/" in pattern for pattern in (*files, *skipped)):
        return False
    for path in paths:
        target = directory / path
        folders = path.parts
        if not target.is_dir():
            folders = path.parts[:-1]
            if not (target.is_file() and any(fnmatch(path.name, pattern) for pattern in files)):
                return False
        if any(fnmatch(folder, pattern) for folder in folders for pattern in skipped):
            return False
        if roots and not any(path.full_match(PurePosixPath(root) / "**") for root in roots):
            return False
    return True


def wider_run_covers(passed: Check, earlier: Check) -> bool:
    """Whether *passed* is a pytest run that includes every test of *earlier*.

    It can be a run without arguments, or of one directory or file.
    """
    if passed.directory is None or replace(passed, command="") != replace(earlier, command=""):
        return False
    full = _pytest_run(passed.command, _PYTEST_OUTPUT)
    part = _pytest_run(earlier.command, _PYTEST_OUTPUT, _PYTEST_EARLIER)
    if full is None or part is None or full.launcher != part.launcher or full.filtered:
        return False
    if full.paths == part.paths and not part.filtered:
        return True
    if len(full.paths) > 1 or (full.paths and not part.paths):
        return False
    try:
        scope = full.paths[0] if full.paths else PurePosixPath()
        if (passed.directory / scope).is_file():
            if set(part.paths) != {scope}:
                return False
            scope = scope.parent
        paths = [path.relative_to(scope) for path in part.paths]
        return _plain_run_collects(passed.directory / scope, paths)
    except OSError, ValueError, configparser.Error, AttributeError, TypeError:
        return False  # pytest itself rejects settings that cannot be read.
