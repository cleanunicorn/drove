"""Discovery and composition of drove chat's project context."""

from datetime import date
from pathlib import Path

import pytest

from drove.project_context import (
    INSTRUCTIONS_LIMIT,
    TRUNCATED_NOTICE,
    compose_system_prompt,
    discover_project_context,
    estimate_tokens,
    find_git_root,
)

TODAY = date(2026, 12, 8)


def _repo(tmp_path: Path, *, git_file: bool = False) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    if git_file:
        (root / ".git").write_text("gitdir: /elsewhere/.git/worktrees/repo\n")
    else:
        (root / ".git").mkdir()
    return root


def test_git_root_found_from_a_worktree_git_file(tmp_path):
    root = _repo(tmp_path, git_file=True)
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    assert find_git_root(nested) == root


def test_files_are_collected_from_git_root_down_to_cwd(tmp_path):
    root = _repo(tmp_path)
    sub = root / "pkg"
    deeper = sub / "mod"
    deeper.mkdir(parents=True)
    (root / "AGENTS.md").write_text("root rules")
    (sub / "CLAUDE.md").write_text("pkg rules")
    (deeper / "AGENTS.md").write_text("mod rules")
    (deeper / "CLAUDE.md").write_text("ignored: AGENTS.md wins")

    context = discover_project_context(deeper, today=TODAY)

    assert context.root == root.resolve()
    assert context.project_labels() == ["AGENTS.md", "pkg/CLAUDE.md", "pkg/mod/AGENTS.md"]
    text = context.text(include_project=True)
    assert text is not None
    assert text.index("root rules") < text.index("pkg rules") < text.index("mod rules")
    assert "ignored" not in text


def test_outside_a_repository_only_the_working_directory_counts(tmp_path, monkeypatch):
    # The temp directory may itself sit inside a repository; pretend it does not.
    monkeypatch.setattr("drove.project_context.find_git_root", lambda cwd: None)
    (tmp_path / "AGENTS.md").write_text("parent rules")
    cwd = tmp_path / "work"
    cwd.mkdir()
    (cwd / "AGENTS.md").write_text("work rules")

    context = discover_project_context(cwd, today=TODAY)

    assert context.git_root is None
    assert context.project_labels() == ["AGENTS.md"]
    assert "parent rules" not in (context.text(include_project=True) or "")


def test_symlink_out_of_the_root_and_unreadable_files_are_skipped(tmp_path):
    root = _repo(tmp_path)
    secret = tmp_path / "secret.md"
    secret.write_text("outside")
    (root / "AGENTS.md").symlink_to(secret)
    sub = root / "sub"
    sub.mkdir()
    (sub / "AGENTS.md").write_bytes(b"\xff\xfe not utf-8")
    empty = sub / "deeper"
    empty.mkdir()
    (empty / "AGENTS.md").write_text("   \n")

    assert discover_project_context(empty, today=TODAY).project_files == ()


def test_instruction_text_is_capped_in_total(tmp_path):
    root = _repo(tmp_path)
    sub = root / "sub"
    sub.mkdir()
    (root / "AGENTS.md").write_text("a" * (INSTRUCTIONS_LIMIT + 10))
    (sub / "AGENTS.md").write_text("never reached")

    context = discover_project_context(sub, today=TODAY)

    assert len(context.project_files) == 1
    first = context.project_files[0]
    assert first.truncated
    assert first.text.endswith(TRUNCATED_NOTICE)
    assert len(first.text) == INSTRUCTIONS_LIMIT + len(TRUNCATED_NOTICE)


def test_environment_block_and_user_file_are_independent_of_project_files(tmp_path):
    root = _repo(tmp_path)
    (root / "AGENTS.md").write_text("project rules")
    user = tmp_path / "config" / "AGENTS.md"
    user.parent.mkdir()
    user.write_text("my own rules")

    context = discover_project_context(root, user_instructions=user, today=TODAY)
    base = context.text(include_project=False)

    assert base is not None
    assert f"- Working directory: {root.resolve()}" in base
    assert f"- Git root: {root.resolve()}" in base
    assert "- Date: 2026-12-08" in base
    assert "my own rules" in base
    assert "project rules" not in base
    assert "project rules" in (context.text(include_project=True) or "")


def test_environment_can_be_turned_off(tmp_path):
    context = discover_project_context(tmp_path, include_environment=False, today=TODAY)
    assert context.environment is None
    assert context.text(include_project=True) is None


@pytest.mark.parametrize("choice", ["always", "never"])
def test_remembered_choice_is_looked_up_by_root(tmp_path, choice):
    root = _repo(tmp_path)
    sub = root / "sub"
    sub.mkdir()
    context = discover_project_context(sub, remembered={str(root.resolve()): choice})
    assert context.remembered == choice
    assert discover_project_context(sub, remembered={str(sub): choice}).remembered is None


def test_compose_system_prompt_joins_user_text_and_context():
    assert compose_system_prompt(None, None) is None
    assert compose_system_prompt("be brief", None) == "be brief"
    assert compose_system_prompt(None, "ctx") == "ctx"
    assert compose_system_prompt("be brief", "ctx") == "be brief\n\nctx"


def test_estimate_tokens_rounds_up():
    assert estimate_tokens(0) == 0
    assert estimate_tokens(1) == 1
    assert estimate_tokens(8) == 2


def test_coding_guidelines_appear_after_environment_and_before_instructions(tmp_path):
    root = _repo(tmp_path)
    (root / "AGENTS.md").write_text("repo rule")
    ctx = discover_project_context(root, include_coding_prompt=True, today=TODAY)
    text = ctx.text(include_project=True)
    assert text is not None
    assert "# Coding guidelines" in text
    assert "edit_file" in text and "read_file" in text
    assert "batch independent read-only calls" in text
    assert "workdir" in text and "cd <path> &&" in text
    assert text.index("# Environment") < text.index("# Coding guidelines") < text.index("repo rule")
