"""Keep the handwritten command guides and generated help aligned with the public CLI."""

import re

import click
import pytest
from typer.core import TyperGroup, TyperOption
from typer.main import get_command

from drove.cli import app
from scripts.cli_docs import DOCS, HELP_PAGE, guide_link, public_commands, render_help

COMMANDS = dict(public_commands(get_command(app)))
INDEX = (DOCS / "cli.md").read_text(encoding="utf-8")


def test_cli_help_is_current() -> None:
    assert "](./cli-help.md)" in INDEX
    assert HELP_PAGE.read_text(encoding="utf-8") == render_help(), (
        "Review the affected command guides and run make docs-update to refresh docs/cli-help.md"
    )


def _section(guide: str, path: tuple[str, ...]) -> str:
    level = "#" if len(path) == 1 else "##"
    heading = f"{level} `drove {' '.join(path)}`"
    assert heading in guide.splitlines(), f"Add {heading} to {path[0]}.md"
    body = guide.split(heading + "\n", 1)[1]
    section = body.split(f"\n## `drove {path[0]} ", 1)[0]
    assert section.strip(), f"Describe the command under {heading} in {path[0]}.md"
    return section


def _cli_defaults(command: click.Command) -> dict[str, str]:
    """Use public parameter names and literal defaults without running callbacks."""
    defaults = {}
    for param in command.params:
        value = param.default
        if param.required or getattr(param, "hidden", False):
            continue
        if isinstance(value, bool):
            # Ordinary switches are off unless supplied. Paired switches can default either way.
            if not value and not param.secondary_opts:
                continue
            value = "on" if value else "off"
        elif not isinstance(value, (str, int, float)) or value == "":
            # None and the empty shell name delegate the choice to the handler.
            continue
        if isinstance(param, TyperOption):
            name = next((opt for opt in param.opts if opt.startswith("--")), param.opts[0])
        else:
            name = param.metavar or param.opts[0].upper()
        defaults[name] = str(value)
    return defaults


def _guide_defaults(section: str) -> dict[str, str]:
    """Read labeled defaults only. Examples and lists of choices are not declarations."""
    pairs = re.findall(r"`(-[\w-]+)(?: [^`\n]+)?`\s+\(default `([^`\n]+)`\)", section)
    pairs.extend(re.findall(r"`([A-Z][A-Z_0-9]*)`\s+defaults to\s+`([^`\n]+)`", section))
    for host, port in re.findall(r"default URL is\s+`http://([^`\n]+):(\d+)`", section):
        pairs.extend([("--host", host), ("--port", port)])
    assert len(pairs) == len(dict(pairs)), "Document each parameter's default once per command"
    return dict(pairs)


@pytest.mark.parametrize("path", COMMANDS, ids=lambda path: " ".join(("drove", *path)))
def test_command_guide(path: tuple[str, ...]) -> None:
    title = " ".join(("drove", *path))
    command = COMMANDS[path]
    link = guide_link(path)
    page = DOCS / link.split("#")[0]
    guide = page.read_text(encoding="utf-8")
    section = _section(guide, path) if path else guide
    if path:
        assert f"[`{title}`]({link})" in INDEX, f"Link {title} to {link} in docs/cli.md"
    if len(path) == 1:
        for directory in (DOCS.parent, DOCS):
            readme = directory / "README.md"
            target = page.relative_to(directory).as_posix()
            assert f"](./{target})" in readme.read_text(encoding="utf-8"), (
                f"Link {target} from {readme}"
            )

    # The build alias links to install for its complete option list.
    if path == ("runtime", "build"):
        assert "](#drove-runtime-install)" in section
        section = _section(guide, ("runtime", "install"))

    documented = _guide_defaults(section)
    if "](#shared-build-options)" in section:
        shared = _section(guide, ("runtime", "install")).partition("### Shared build options\n")[2]
        assert shared, "Restore the shared build options in runtime.md"
        for flag, value in _guide_defaults(shared).items():
            if any(flag in param.opts for param in command.params):
                assert flag not in documented, f"{title} already inherits {flag} from the table"
                documented[flag] = value
    assert documented == _cli_defaults(command), f"Update defaults for {title} in {page.name}"

    flags = {"--help"}
    for param in command.params:
        if isinstance(param, TyperOption) and not param.hidden:
            for flag in param.opts + param.secondary_opts:
                flags.add(flag)
                # Negative forms such as --no-offline can share one explanation.
                scope = guide if flag in param.secondary_opts else section
                assert re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", scope), (
                    f"Document {title} {flag} in {page.name}"
                )

    # Check option rows in reverse too. Examples and prose can refer to other commands.
    for column in re.findall(r"^\| (`-[^|]+) \|", section, re.MULTILINE):
        for flag in re.findall(r"(?<![\w-])--?[\w-]+", column):
            assert flag in flags, f"Remove or update {title} {flag} in {page.name}"


def test_index_and_guides_list_current_commands() -> None:
    root = COMMANDS[()]
    assert isinstance(root, TyperGroup)
    # The first column can link multiple commands, including a hidden alias like serve.
    for column in re.findall(r"^\| ([^|]+) \|", INDEX, re.MULTILINE):
        for label in re.findall(r"\[`drove ([^`]+)`\]\(", column):
            assert tuple(label.split()) in COMMANDS or label in root.commands, (
                f"Remove or update drove {label} in docs/cli.md"
            )
    for page in (DOCS / "commands").glob("*.md"):
        guide = page.read_text(encoding="utf-8")
        for label in re.findall(r"^#{1,2} `drove ([^`]+)`$", guide, re.MULTILINE):
            path = tuple(label.split())
            # A leaf command can have a section for an argument, e.g. drove integrate bb.
            if len(path) > 1 and not isinstance(root.commands.get(path[0]), TyperGroup):
                continue
            assert path in COMMANDS or label in root.commands, (
                f"Remove or update drove {label} in {page.name}"
            )
