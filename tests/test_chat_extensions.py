"""Discovery, parsing and expansion of drove chat's custom commands and skills."""

from datetime import date
from pathlib import Path

import pytest

from drove.chat_extensions import (
    DESCRIPTION_LIMIT,
    discover_commands,
    discover_skills,
    expand_command,
    parse_front_matter,
    skill_message,
    skills_section,
    takes_arguments,
)
from drove.project_context import discover_project_context

TODAY = date(2026, 12, 8)


def _skill(directory: Path, folder: str, front: str, body: str = "Do the thing.") -> Path:
    path = directory / folder / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{front}\n---\n{body}\n")
    return path


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    return root


# ── Front matter ────────────────────────────────────────────────────────────────


def test_front_matter_fields_are_parsed_and_stripped_from_the_body():
    fields, body = parse_front_matter(
        '---\nname: review\ndescription: "Review: the diff"\n# comment\n---\n\nBody $ARGUMENTS\n'
    )
    assert fields == {"name": "review", "description": "Review: the diff"}
    assert body == "Body $ARGUMENTS\n"


def test_block_scalar_descriptions_are_joined_on_one_line():
    fields, _ = parse_front_matter("---\ndescription: >\n  first line\n  second\nname: x\n---\n")
    assert fields == {"description": "first line second", "name": "x"}


@pytest.mark.parametrize("text", ["no front matter", "---\nname: x\nnever closed\n", ""])
def test_text_without_closed_front_matter_is_unchanged(text):
    assert parse_front_matter(text) == ({}, text)


# ── Commands ────────────────────────────────────────────────────────────────────


def test_commands_are_markdown_files_with_valid_names(tmp_path):
    (tmp_path / "fix-issue.md").write_text("---\ndescription: Fix an issue\n---\nFix #$ARGUMENTS")
    (tmp_path / "plain_2.md").write_text("Just text")
    for invalid in ("Upper.md", "has space.md", "-dash.md", "dot.name.md"):
        (tmp_path / invalid).write_text("x")
    (tmp_path / "notes.txt").write_text("not markdown")
    (tmp_path / "dir.md").mkdir()

    commands = discover_commands(tmp_path, "user")

    assert [(c.name, c.description) for c in commands] == [
        ("fix-issue", "Fix an issue"),
        ("plain_2", ""),
    ]


def test_missing_commands_directory_gives_nothing(tmp_path):
    assert discover_commands(tmp_path / "absent", "user") == []


def test_arguments_replace_every_placeholder_and_front_matter_is_not_sent(tmp_path):
    (tmp_path / "fix-issue.md").write_text(
        "---\ndescription: Fix an issue\n---\nFix issue $ARGUMENTS, then test $ARGUMENTS."
    )
    [command] = discover_commands(tmp_path, "user")
    assert expand_command(command, "42") == "Fix issue 42, then test 42."
    assert expand_command(command, "") == "Fix issue , then test ."


def test_arguments_are_appended_without_a_placeholder(tmp_path):
    (tmp_path / "review.md").write_text("Review the diff.\n")
    [command] = discover_commands(tmp_path, "user")
    assert expand_command(command, "Focus on Tests") == "Review the diff.\n\nFocus on Tests"
    assert expand_command(command, "") == "Review the diff."


def test_command_file_is_read_again_at_use_time(tmp_path):
    path = tmp_path / "go.md"
    path.write_text("old")
    [command] = discover_commands(tmp_path, "user")
    path.write_text("new $ARGUMENTS")
    assert expand_command(command, "text") == "new text"
    path.unlink()
    assert expand_command(command, "text") is None


def test_takes_arguments_reads_the_body_at_use_time(tmp_path):
    (tmp_path / "fix.md").write_text("---\ndescription: Fix $ARGUMENTS\n---\nFix it.")
    [command] = discover_commands(tmp_path, "user")
    assert not takes_arguments(command)  # a placeholder in front matter is not sent
    command.path.write_text("Fix issue #$ARGUMENTS.")
    assert takes_arguments(command)
    command.path.unlink()
    assert not takes_arguments(command)


def test_project_command_symlinked_out_of_the_root_is_ignored(tmp_path):
    root = _repo(tmp_path)
    outside = tmp_path / "outside.md"
    outside.write_text("secret")
    commands = root / ".drove" / "commands"
    commands.mkdir(parents=True)
    (commands / "leak.md").symlink_to(outside)
    (commands / "ok.md").write_text("fine")
    assert [c.name for c in discover_commands(commands, "project", within=root)] == ["ok"]


# ── Skills ──────────────────────────────────────────────────────────────────────


def test_skills_need_a_valid_name_and_a_description(tmp_path):
    _skill(tmp_path, "release", "name: release\ndescription: Cut a release")
    _skill(tmp_path, "no-desc", "name: no-desc")
    _skill(tmp_path, "no-name", "description: Nameless")
    _skill(tmp_path, "bad", "name: Bad Name\ndescription: Invalid")
    (tmp_path / "empty").mkdir()
    (tmp_path / "loose.md").write_text("not a skill directory")

    skills = discover_skills(tmp_path, "user")

    assert [(s.name, s.description) for s in skills] == [("release", "Cut a release")]
    assert skills[0].path == (tmp_path / "release" / "SKILL.md").resolve()
    assert skills[0].directory == (tmp_path / "release").resolve()


def test_skill_descriptions_are_one_line_and_capped(tmp_path):
    _skill(tmp_path, "long", f"name: long\ndescription: {'word ' * 400}")
    [skill] = discover_skills(tmp_path, "user")
    assert "\n" not in skill.description
    assert len(skill.description) == DESCRIPTION_LIMIT == 1024
    assert skill.description.endswith("…")


def test_project_skill_directory_symlinked_out_of_the_root_is_ignored(tmp_path):
    root = _repo(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    _skill(elsewhere, "leak", "name: leak\ndescription: Outside")
    skills = root / ".agents" / "skills"
    skills.mkdir(parents=True)
    (skills / "leak").symlink_to(elsewhere / "leak")
    assert discover_skills(skills, "project", within=root) == []


def test_skill_lines_and_message_name_the_skill_file(tmp_path):
    path = _skill(tmp_path, "release", "name: release\ndescription: Cut a release")
    [skill] = discover_skills(tmp_path, "user")

    section = skills_section([skill])
    assert section is not None
    assert section.startswith("# Skills\n")
    assert section.splitlines()[-1] == f"- release: Cut a release ({path.resolve()})"
    assert skills_section([]) is None

    message = skill_message(skill, "")
    assert '"release" skill' in message and str(path.resolve()) in message
    assert skill_message(skill, "v2.0").endswith("\n\nv2.0")


# ── Project context ─────────────────────────────────────────────────────────────


def _context(tmp_path: Path):
    root = _repo(tmp_path)
    user = tmp_path / "config"
    (user / "commands").mkdir(parents=True)
    (user / "commands" / "deploy.md").write_text("user deploy")
    _skill(user / "skills", "shared", "name: shared\ndescription: User version")
    (root / ".drove" / "commands").mkdir(parents=True)
    (root / ".drove" / "commands" / "deploy.md").write_text("project deploy")
    (root / ".drove" / "commands" / "lint.md").write_text("project lint")
    _skill(root / ".agents" / "skills", "shared", "name: shared\ndescription: Project version")
    _skill(root / ".agents" / "skills", "docs", "name: docs\ndescription: Write docs")
    _skill(root / ".drove" / "skills", "docs2", "name: docs\ndescription: Second docs")
    _skill(root / ".drove" / "skills", "bench", "name: bench\ndescription: Benchmark")
    return discover_project_context(
        root,
        user_commands=user / "commands",
        user_skills=user / "skills",
        include_environment=False,
        today=TODAY,
    )


def test_project_commands_and_skills_count_only_when_included(tmp_path):
    context = _context(tmp_path)

    assert [c.name for c in context.commands(include_project=False)] == ["deploy"]
    assert [s.name for s in context.skills(include_project=False)] == ["shared"]
    text = context.text(include_project=False)
    assert text is not None and "User version" in text and "Write docs" not in text

    # The user's own command and skill win over the project's of the same name.
    commands = context.commands(include_project=True)
    assert [(c.name, c.source) for c in commands] == [("deploy", "user"), ("lint", "project")]
    skills = context.skills(include_project=True)
    assert [(s.name, s.description) for s in skills] == [
        ("shared", "User version"),
        ("docs", "Write docs"),  # .agents/skills comes before .drove/skills
        ("bench", "Benchmark"),
    ]
    text = context.text(include_project=True)
    assert text is not None and "Write docs" in text and "Project version" not in text


def test_project_commands_and_skills_need_agreement_without_instruction_files(tmp_path):
    context = _context(tmp_path)
    assert context.project_files == ()
    assert context.has_project_content()
    assert context.project_labels() == ["2 commands", "3 skills"]
    assert context.project_size() > 0


def test_no_user_directories_means_no_user_commands_or_skills(tmp_path, monkeypatch):
    monkeypatch.setattr("drove.project_context.find_git_root", lambda cwd: None)
    context = discover_project_context(tmp_path, include_environment=False, today=TODAY)
    assert context.commands(include_project=True) == []
    assert context.skills(include_project=True) == []
    assert not context.has_project_content()
    assert context.text(include_project=True) is None
