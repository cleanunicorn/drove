"""Tests for the chat tool approval policy and the shared output cap (no TUI needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from drove.tool_policy import (
    TOOL_OUTPUT_LIMIT,
    TRUNCATION_NOTICE,
    Grant,
    PolicyContext,
    canonical_origin,
    cap_output,
    cap_tool_messages,
    decide,
    is_blocked_address,
    is_local_endpoint,
    parse_grant,
    read_roots,
)
from drove.tools import ToolFailure

READ_TOOLS = ["read_file", "list_files", "search_files"]


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Path]:
    """A working directory, a sibling outside it, and a symlink that escapes it."""
    cwd = tmp_path / "work"
    outside = tmp_path / "elsewhere"
    (cwd / "sub").mkdir(parents=True)
    outside.mkdir()
    (cwd / "a.txt").write_text("inside")
    (cwd / "sub" / "b.txt").write_text("nested")
    (outside / "secret.txt").write_text("secret")
    (cwd / "escape").symlink_to(outside)
    (cwd / "escape.txt").symlink_to(outside / "secret.txt")
    # A sibling whose name shares the cwd prefix must not count as inside.
    (tmp_path / "work-other").mkdir()
    return {"cwd": cwd.resolve(), "outside": outside.resolve(), "root": tmp_path.resolve()}


def context(cwd: Path, *, remote: bool = False, grants: frozenset[Grant] = frozenset()):
    return PolicyContext(cwd=cwd, remote_endpoint=remote, grants=grants)


def target_args(name: str, path: str) -> str:
    return json.dumps(
        {"path": path, "content_query": "x"} if name == "search_files" else {"path": path}
    )


# ── Output cap ──────────────────────────────────────────────────────────────────


def test_short_output_is_unchanged() -> None:
    assert cap_output("hello") == "hello"


@pytest.mark.parametrize("char", ["a", "é", "€", "😀"])
def test_cap_is_measured_in_utf8_bytes_including_the_notice(char: str) -> None:
    capped = cap_output(char * (TOOL_OUTPUT_LIMIT + 1))

    assert len(capped.encode("utf-8")) <= TOOL_OUTPUT_LIMIT
    start, end = capped.split(TRUNCATION_NOTICE + "\n")
    assert len(start) / (len(start) + len(end)) == pytest.approx(0.6, abs=0.001)
    body = start + end
    assert set(body) == {char}  # no broken multibyte character at the cut
    assert len(body.encode()) > TOOL_OUTPUT_LIMIT - len(TRUNCATION_NOTICE.encode()) - 8


def test_text_exactly_at_the_limit_is_kept_whole() -> None:
    text = "a" * TOOL_OUTPUT_LIMIT
    assert cap_output(text) == text


def test_cap_is_idempotent_and_keeps_the_failure_type() -> None:
    once = cap_output(ToolFailure("Error: " + "x" * 100_000))

    assert isinstance(once, ToolFailure)
    assert cap_output(once) == once
    assert isinstance(cap_output(once), ToolFailure)


def test_cap_tool_messages_caps_only_tool_content() -> None:
    big = "z" * (TOOL_OUTPUT_LIMIT * 2)
    messages = [
        {"role": "user", "content": big},
        {"role": "assistant", "content": big},
        {"role": "tool", "tool_call_id": "c1", "content": big},
    ]

    capped = cap_tool_messages(messages)

    assert capped[0]["content"] == big and capped[1]["content"] == big
    assert len(capped[2]["content"].encode()) <= TOOL_OUTPUT_LIMIT
    assert capped[2]["tool_call_id"] == "c1"
    assert messages[2]["content"] == big  # the input is not mutated


# ── Read approval (AC2) ─────────────────────────────────────────────────────────


INSIDE_TARGETS = [
    *[("read_file", path) for path in ["a.txt", "sub/b.txt", "{cwd}/a.txt", "./sub/../a.txt"]],
    *[(name, path) for name in ["list_files", "search_files"] for path in [".", "sub", "{cwd}"]],
]


@pytest.mark.parametrize(("name", "path"), INSIDE_TARGETS)
def test_reads_inside_the_working_directory_need_no_prompt(tree, name: str, path: str) -> None:
    path = path.format(cwd=tree["cwd"])

    decision = decide(name, target_args(name, path), context(tree["cwd"]))

    assert not decision.prompt


@pytest.mark.parametrize("name", READ_TOOLS)
@pytest.mark.parametrize("which", ["absolute", "dotdot", "symlink", "prefix-sibling"])
def test_reads_outside_the_working_directory_ask(tree, name: str, which: str) -> None:
    file_target = name == "read_file"
    path = {
        "absolute": str(tree["outside"] / "secret.txt") if file_target else str(tree["outside"]),
        "dotdot": "../elsewhere/secret.txt" if file_target else "../elsewhere",
        "symlink": "escape.txt" if file_target else "escape",
        "prefix-sibling": str(tree["root"] / "work-other"),
    }[which]

    decision = decide(name, target_args(name, path), context(tree["cwd"]))

    assert decision.prompt
    assert decision.scoped_choices
    assert decision.grant is not None and decision.grant.tool == name
    expected = tree["root"] / "work-other" if which == "prefix-sibling" else tree["outside"]
    assert decision.grant.directory == str(expected)
    assert "outside the working directory" in decision.reason


@pytest.mark.parametrize("name", READ_TOOLS)
def test_every_read_asks_with_a_remote_endpoint_even_with_a_grant(tree, name: str) -> None:
    grants = frozenset({Grant(name, directory=str(tree["cwd"]))})
    ctx = context(tree["cwd"], remote=True, grants=grants)
    path = "a.txt" if name == "read_file" else "."

    decision = decide(name, target_args(name, path), ctx)

    assert decision.prompt
    assert not decision.scoped_choices  # remote reads are per call
    assert "not local" in decision.reason


def test_home_directory_shorthand_is_expanded(tree, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tree["outside"]))

    decision = decide("read_file", json.dumps({"path": "~/secret.txt"}), context(tree["cwd"]))

    assert decision.prompt
    assert decision.grant == Grant("read_file", directory=str(tree["outside"]))


# ── Scoped grants (AC3) ─────────────────────────────────────────────────────────


def test_directory_grant_covers_children_but_not_siblings_or_other_tools(tree) -> None:
    (tree["outside"] / "deep").mkdir()
    grants = frozenset({Grant("read_file", directory=str(tree["outside"]))})
    ctx = context(tree["cwd"], grants=grants)

    def asks(name: str, path: Path) -> bool:
        return decide(name, target_args(name, str(path)), ctx).prompt

    assert not asks("read_file", tree["outside"] / "secret.txt")
    assert not asks("read_file", tree["outside"] / "deep" / "x.txt")
    assert asks("read_file", tree["root"] / "work-other" / "x.txt")
    assert asks("list_files", tree["outside"])  # a read_file grant never lists
    assert asks("search_files", tree["outside"])


def test_origin_grant_is_exact_on_scheme_host_and_port(tree) -> None:
    grants = frozenset({Grant("fetch_url", origin="https://example.com:443")})
    ctx = context(tree["cwd"], grants=grants)

    def asks(url: str) -> bool:
        return decide("fetch_url", json.dumps({"url": url}), ctx).prompt

    assert not asks("https://example.com/page")
    assert not asks("https://EXAMPLE.com./other")
    assert not asks("https://example.com:443/explicit-default-port")
    assert asks("http://example.com/")  # another scheme
    assert asks("https://example.com:8443/")  # another port
    assert asks("http://example.com:443/")
    assert asks("https://bücher.example/")
    assert asks("https://evil.example.com/")
    assert asks("https://example.com.evil.net/")
    assert asks("https://other.org/")
    bucher = frozenset({Grant("fetch_url", origin="https://xn--bcher-kva.example:443")})
    assert not decide(
        "fetch_url",
        json.dumps({"url": "https://BÜCHER.example/"}),
        context(tree["cwd"], grants=bucher),
    ).prompt


@pytest.mark.parametrize(
    ("url", "origin"),
    [
        ("https://example.com", "https://example.com:443"),
        ("http://example.com/x", "http://example.com:80"),
        ("http://example.com:80/x", "http://example.com:80"),
        ("https://Example.COM.:8443/", "https://example.com:8443"),
        ("http://[::1]:8080/", "http://[::1]:8080"),
        ("http://[0:0::1]/", "http://[::1]:80"),
    ],
)
def test_canonical_origin_spells_out_the_effective_port(url: str, origin: str) -> None:
    parsed = canonical_origin(url)
    assert parsed is not None and parsed[0] == origin


def test_fetch_prompt_offers_an_origin_scope_and_flags_literal_internal_addresses(tree) -> None:
    ctx = context(tree["cwd"])

    public = decide("fetch_url", json.dumps({"url": "https://example.com/x"}), ctx)
    internal = decide("fetch_url", json.dumps({"url": "http://169.254.169.254/latest"}), ctx)

    assert public.prompt and public.scoped_choices
    assert public.grant == Grant("fetch_url", origin="https://example.com:443")
    assert internal.prompt and internal.grant == Grant(
        "fetch_url", origin="http://169.254.169.254:80", internal=True
    )
    assert "internal" in internal.reason


def test_a_public_origin_grant_does_not_cover_internal_access(tree) -> None:
    grants = frozenset({Grant("fetch_url", origin="http://10.0.0.5:80")})
    ctx = context(tree["cwd"], grants=grants)

    assert decide("fetch_url", json.dumps({"url": "http://10.0.0.5/"}), ctx).prompt
    internal = frozenset({Grant("fetch_url", origin="http://10.0.0.5:80", internal=True)})
    ctx = context(tree["cwd"], grants=internal)
    assert not decide("fetch_url", json.dumps({"url": "http://10.0.0.5/"}), ctx).prompt
    assert decide("fetch_url", json.dumps({"url": "http://10.0.0.5:8080/"}), ctx).prompt
    assert decide("fetch_url", json.dumps({"url": "https://10.0.0.5/"}), ctx).prompt


@pytest.mark.parametrize(
    "token",
    [
        # Host-only grants (an earlier shape) would cover every scheme and port.
        '{"host":"example.com","tool":"fetch_url","v":1}',
        '{"host":"example.com","origin":"https://example.com:443","tool":"fetch_url","v":1}',
        # Origins must be canonical, with an explicit port.
        '{"origin":"https://example.com","tool":"fetch_url","v":1}',
        '{"origin":"https://EXAMPLE.com:443","tool":"fetch_url","v":1}',
        '{"origin":"https://example.com:443/path","tool":"fetch_url","v":1}',
        '{"origin":"ftp://example.com:21","tool":"fetch_url","v":1}',
    ],
)
def test_non_canonical_or_host_only_fetch_grants_are_ignored(token: str) -> None:
    assert parse_grant(token) is None


def test_write_always_asks_per_call(tree) -> None:
    name = "write_file"
    every_grant = frozenset(
        {Grant(name, directory=str(tree["cwd"])), Grant(name, origin="https://example.com:443")}
    )
    args = json.dumps({"command": "ls", "path": "a.txt", "content": "x"})

    decision = decide(name, args, context(tree["cwd"], grants=every_grant))

    assert decision.prompt
    assert not decision.scoped_choices


@pytest.mark.parametrize(
    "token",
    ["shell_execute", "write_file", "fetch_url", "read_file", "", "{}", "[1]", '{"v": 2}'],
)
def test_bare_names_and_unknown_tokens_are_not_grants(token: str) -> None:
    assert parse_grant(token) is None


def test_grant_tokens_round_trip_canonically() -> None:
    for grant in [
        Grant("read_file", directory='/srv/data, with "quotes"'),
        Grant("fetch_url", origin="http://[::1]:8080", internal=True),
        Grant("fetch_url", origin="https://example.com:443"),
    ]:
        token = grant.token()
        assert json.loads(token)["v"] == 1
        assert parse_grant(token) == grant
        assert Grant(**vars(grant)).token() == token


def test_check_background_task_and_unknown_tools_need_no_prompt(tree) -> None:
    ctx = context(tree["cwd"])
    assert not decide("check_background_task", '{"task_id": "x"}', ctx).prompt
    assert not decide("no_such_tool", "{}", ctx).prompt


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", '{"path": 5}'])
def test_malformed_read_arguments_skip_the_prompt_because_execution_rejects_them(
    tree, arguments: str
) -> None:
    assert not decide("read_file", arguments, context(tree["cwd"])).prompt


# ── Execution roots and endpoint locality ───────────────────────────────────────


def test_read_roots_combine_cwd_grants_and_the_approved_call(tree) -> None:
    saved = Grant("list_files", directory=str(tree["outside"]))
    other_tool = Grant("read_file", directory="/somewhere")
    ctx = context(tree["cwd"], grants=frozenset({saved, other_tool}))
    approved = Grant("list_files", directory="/approved/now")

    assert read_roots("list_files", ctx, approved) == (
        tree["cwd"],
        tree["outside"],
        Path("/approved/now"),
    )
    remote = context(tree["cwd"], remote=True, grants=frozenset({saved}))
    assert read_roots("list_files", remote, approved) == (Path("/approved/now"),)
    assert read_roots("list_files", remote, None) == ()


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://localhost:8080", True),
        ("http://127.0.0.1:8080", True),
        ("http://127.5.5.5", True),
        ("http://[::1]:8080", True),
        ("https://LOCALHOST/v1", True),
        ("http://0.0.0.0:8080", False),
        ("http://192.168.1.10:8080", False),
        ("https://api.example.com", False),
        ("http://localhost.example.com", False),
        ("not a url", False),
    ],
)
def test_only_loopback_endpoints_are_local(url: str, local: bool) -> None:
    assert is_local_endpoint(url) is local


@pytest.mark.parametrize(
    ("address", "blocked"),
    [
        ("127.0.0.1", True),
        ("10.1.2.3", True),
        ("172.16.0.1", True),
        ("192.168.0.1", True),
        ("169.254.169.254", True),
        ("100.64.0.1", True),
        ("0.0.0.0", True),
        ("224.0.0.1", True),
        ("::1", True),
        ("::", True),
        ("fe80::1", True),
        ("fe80::1%eth0", True),
        ("fc00::1", True),
        ("fd12:3456::1", True),
        ("::ffff:10.0.0.1", True),
        ("::ffff:127.0.0.1", True),
        ("93.184.216.34", False),
        ("2606:4700:4700::1111", False),
        ("::ffff:93.184.216.34", False),
        # IPv6 forms that embed an IPv4 address are judged by that address.
        ("64:ff9b::a00:1", True),  # NAT64 of 10.0.0.1
        ("64:ff9b::a9fe:a9fe", True),  # NAT64 of 169.254.169.254
        ("64:ff9b::7f00:1", True),  # NAT64 of 127.0.0.1
        ("64:ff9b::5db8:d822", False),  # NAT64 of 93.184.216.34
        # Local-use NAT64 (64:ff9b:1::/48) has no single layout: always internal.
        ("64:ff9b:1::c0a8:1", True),
        ("64:ff9b:1::5db8:d822", True),
        ("64:ff9b:1:a00:0:100:5db8:d822", True),  # /48 layout of 10.0.0.1, public-looking tail
        ("2002:a00:1::", True),  # 6to4 of 10.0.0.1
        ("2002:5db8:d822::1", False),  # 6to4 of 93.184.216.34
        ("::a00:1", True),  # IPv4-compatible 10.0.0.1
        ("::5db8:d822", False),
        ("2001:0:4136:e378:8000:63bf:f5ff:fffe", True),  # Teredo, client 10.0.0.1
        ("2001:0:4136:e378:8000:63bf:a247:29dd", False),  # Teredo, public client
    ],
)
def test_internal_addresses_are_blocked(address: str, blocked: bool) -> None:
    assert is_blocked_address(address) is blocked


@pytest.mark.parametrize(
    ("url", "port"),
    [
        ("https://example.com/a", 443),
        ("http://example.com", 80),
        ("https://example.com:8443", 8443),
    ],
)
def test_url_port_matches_the_origin_port(url: str, port: int) -> None:
    import httpx

    from drove.tool_policy import canonical_origin, url_port

    assert url_port(httpx.URL(url)) == port
    origin = canonical_origin(url)
    assert origin is not None and origin[0].endswith(f":{port}")


@pytest.mark.parametrize("error", [OSError(40, "Too many levels of symbolic links"), RuntimeError])
@pytest.mark.parametrize("name", ["read_file", "list_files", "search_files"])
def test_unresolvable_read_path_asks_without_a_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, name: str
) -> None:
    """A path that cannot be resolved is never assumed inside cwd: it asks, per call."""
    import drove.tool_policy as tool_policy

    def unresolvable(value: str, cwd: Path) -> Path:
        raise error

    monkeypatch.setattr(tool_policy, "resolve_path", unresolvable)
    decision = decide(name, json.dumps({"path": "loop"}), context(tmp_path.resolve()))

    assert decision.prompt
    assert decision.grant is None and not decision.scoped_choices
    assert decision.reason == "Could not resolve 'loop'."


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("background", [False, True])
def test_shell_grants_match_only_command_and_exact_cwd(tree, remote, background):
    cwd = tree["cwd"]
    grant = Grant("shell_execute", directory=str(cwd), command="git status")
    ctx = context(cwd, remote=remote, grants=frozenset({grant}))
    for command in ["git status", " \tgit status\n"]:
        assert not decide(
            "shell_execute", json.dumps({"command": command, "background": background}), ctx
        ).prompt
    for command in [
        "ls",
        "git status; rm -rf ~",
        "git status $(id)",
        "git status && x",
        "git status\nx",
        "git status #",
        "git status\r",
        "git status\u00a0",
    ]:
        decision = decide("shell_execute", json.dumps({"command": command}), ctx)
        assert decision.prompt and decision.scoped_choices
        assert ("not local" in decision.reason) == remote
    for other in [cwd / "sub", tree["outside"]]:
        assert decide(
            "shell_execute", '{"command":"git status"}', context(other, grants=ctx.grants)
        ).prompt
    missing_command = Grant("shell_execute", directory=str(cwd))
    assert decide(
        "shell_execute",
        '{"command":"git status"}',
        context(cwd, grants=frozenset({missing_command})),
    ).prompt


@pytest.mark.parametrize(
    "arguments",
    [
        "{invalid",
        "[]",
        "{}",
        '{"command": null}',
        '{"command": 7}',
        '{"command":""}',
        '{"command":" \t\n"}',
        json.dumps({"command": "\ud800"}),
        json.dumps({"command": "x\x00y"}),
    ],
)
def test_invalid_shell_calls_still_ask_without_scoped_choices(tree, arguments):
    decision = decide("shell_execute", arguments, context(tree["cwd"]))
    assert decision.prompt and not decision.scoped_choices and decision.grant is None


def test_shell_command_grant_round_trip(tree):
    grant = Grant("shell_execute", directory=str(tree["cwd"]), command="git status")
    decision = decide("shell_execute", '{"command":"git status"}', context(tree["cwd"]))
    assert decision.prompt and decision.scoped_choices and decision.grant == grant
    assert parse_grant(grant.token()) == grant


@pytest.mark.parametrize(
    "updates",
    [
        {"command": None},
        {"command": 3},
        {"command": ""},
        {"command": " \t\n"},
        {"command": " ls"},
        {"command": "x\x00y"},
        {"command": "\ud800"},
        {"dir": None},
        {"dir": "relative"},
        {"dir": "/tmp/.."},
        {"dir": "/tmp/"},
        {"dir": "/tmp/./x"},
        {"dir": "/tmp\x00"},
        {"origin": "https://example.com:443"},
        {"internal": False},
        {"host": "example.com"},
        {"v": True},
        {"v": 1.0},
        {"v": 2},
    ],
)
def test_malformed_shell_grants_are_ignored(updates):
    token = {"v": 1, "tool": "shell_execute", "dir": "/tmp", "command": "ls"}
    assert parse_grant(json.dumps(token | updates)) is None


def test_shell_grants_require_both_command_and_directory():
    for field in ["command", "dir"]:
        token = {"v": 1, "tool": "shell_execute", "dir": "/tmp", "command": "ls"}
        del token[field]
        assert parse_grant(json.dumps(token)) is None


@pytest.mark.parametrize("command", ["echo \u202e", "echo \u200b", "echo \u2028", "echo x\necho y"])
def test_shell_scope_and_token_escape_invisible_characters(command):
    grant = Grant("shell_execute", directory="/tmp/\u202e", command=command)
    scope = grant.describe()
    assert scope == f"shell_execute exactly {json.dumps(command)} in {json.dumps(grant.directory)}"
    assert scope.isascii()
    assert grant.token().isascii()
    assert parse_grant(grant.token()) == grant


# ── Skill directories ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", READ_TOOLS)
def test_reads_in_a_listed_skill_directory_need_no_prompt(tree, name: str) -> None:
    skill = tree["outside"] / "release"
    (skill / "scripts").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: release\n---\n")
    ctx = PolicyContext(cwd=tree["cwd"], remote_endpoint=False, skill_roots=(skill,))

    for path in (skill / "SKILL.md", skill / "scripts", skill):
        decision = decide(name, target_args(name, str(path)), ctx)
        assert not decision.prompt, path
    # Its parent and siblings stay outside the scope.
    assert decide(name, target_args(name, str(tree["outside"] / "secret.txt")), ctx).prompt
    assert read_roots(name, ctx, None) == (tree["cwd"], skill)


def test_skill_directories_still_ask_with_a_remote_endpoint(tree) -> None:
    skill = tree["outside"] / "release"
    skill.mkdir()
    (skill / "SKILL.md").write_text("x")
    ctx = PolicyContext(cwd=tree["cwd"], remote_endpoint=True, skill_roots=(skill,))
    assert decide("read_file", target_args("read_file", str(skill / "SKILL.md")), ctx).prompt
    assert read_roots("read_file", ctx, None) == ()


def test_a_symlink_out_of_a_skill_directory_asks(tree) -> None:
    skill = tree["outside"] / "release"
    skill.mkdir()
    secret = tree["root"] / "private.txt"
    secret.write_text("private")
    (skill / "link.txt").symlink_to(secret)
    ctx = PolicyContext(cwd=tree["cwd"], remote_endpoint=False, skill_roots=(skill,))
    assert decide("read_file", target_args("read_file", str(skill / "link.txt")), ctx).prompt


def test_shell_workdir_scopes_grants_to_resolved_directory(tree) -> None:
    cwd = tree["cwd"]
    sub = cwd / "sub"
    root_grant = Grant("shell_execute", directory=str(cwd), command="pytest")
    sub_grant = Grant("shell_execute", directory=str(sub), command="pytest")
    ctx_root = context(cwd, grants=frozenset({root_grant}))
    ctx_sub = context(cwd, grants=frozenset({sub_grant}))

    # Root grant does not cover running pytest in sub via workdir.
    dec = decide("shell_execute", json.dumps({"command": "pytest", "workdir": "sub"}), ctx_root)
    assert dec.prompt and dec.grant == sub_grant
    # Sub grant covers workdir="sub", but not root cwd or symlink escape.
    assert not decide(
        "shell_execute", json.dumps({"command": "pytest", "workdir": "sub"}), ctx_sub
    ).prompt
    assert decide("shell_execute", json.dumps({"command": "pytest"}), ctx_sub).prompt
    esc = decide("shell_execute", json.dumps({"command": "pytest", "workdir": "escape"}), ctx_sub)
    assert esc.prompt and esc.grant == Grant(
        "shell_execute", directory=str(tree["outside"]), command="pytest"
    )


@pytest.mark.parametrize("tool", ["write_file", "edit_file"])
def test_accept_edits_allows_workspace_writes_on_local_endpoint_only(tree, tool: str) -> None:
    cwd = tree["cwd"]
    local_ctx = PolicyContext(cwd=cwd, remote_endpoint=False, accept_edits=True)
    remote_ctx = PolicyContext(cwd=cwd, remote_endpoint=True, accept_edits=True)

    in_args = json.dumps(
        {"path": "sub/file.py", "content": "x", "old_string": "a", "new_string": "b"}
    )
    dec = decide(tool, in_args, local_ctx)
    assert not dec.prompt
    assert dec.grant == Grant(tool, directory=str(cwd))

    # Outside workspace or symlink escape still prompts.
    out_args = json.dumps({"path": str(tree["outside"] / "x.py")})
    assert decide(tool, out_args, local_ctx).prompt
    escape_args = json.dumps({"path": "escape/x.py"})
    assert decide(tool, escape_args, local_ctx).prompt

    # Shell commands and remote endpoints still prompt.
    assert decide("shell_execute", json.dumps({"command": "ls"}), local_ctx).prompt
    assert decide(tool, in_args, remote_ctx).prompt


def test_explore_codebase_follows_read_policy(tree) -> None:
    cwd = tree["cwd"]
    local_ctx = PolicyContext(cwd=cwd, remote_endpoint=False)
    remote_ctx = PolicyContext(cwd=cwd, remote_endpoint=True)

    assert not decide(
        "explore_codebase", json.dumps({"question": "Where is main?"}), local_ctx
    ).prompt
    assert not decide(
        "explore_codebase", json.dumps({"question": "Check sub", "path": "sub"}), local_ctx
    ).prompt
    outside_dec = decide(
        "explore_codebase",
        json.dumps({"question": "Check outside", "path": str(tree["outside"])}),
        local_ctx,
    )
    assert outside_dec.prompt
    assert outside_dec.grant == Grant("explore_codebase", directory=str(tree["outside"]))
    assert decide("explore_codebase", json.dumps({"question": "Where is main?"}), remote_ctx).prompt


def test_command_groups_are_exact_local_and_scoped(tree):
    from drove.tool_policy import command_grants

    cwd = tree["cwd"]
    groups = ["git", "ruff"]
    grants = command_grants(cwd, groups, False)
    ctx = context(cwd, grants=grants)
    for command in ("git diff --stat", "git status", "ruff check ."):
        assert not decide("shell_execute", json.dumps({"command": command}), ctx).prompt
    for command in ("pytest", "git status; echo boom", "ruff check --fix", "git diff --output=x"):
        assert decide("shell_execute", json.dumps({"command": command}), ctx).prompt
    assert decide("shell_execute", '{"command":"git status","workdir":".."}', ctx).prompt
    assert not command_grants(cwd, groups, True)
    assert command_grants(cwd, ["pytest"], False)


def test_explore_codebase_on_single_file_scopes_grant_to_that_file(tree) -> None:
    target = tree["outside"] / "secret.txt"
    target.write_text("secret")
    ctx = PolicyContext(cwd=tree["cwd"], remote_endpoint=False)
    dec = decide("explore_codebase", json.dumps({"path": str(target), "question": "q"}), ctx)
    assert dec.prompt and dec.grant == Grant("explore_codebase", directory=str(target.resolve()))
    roots = read_roots("explore_codebase", ctx, dec.grant)
    assert target.resolve() in roots
    assert tree["outside"].resolve() not in roots


def test_permissions_modal_renders_explore_codebase_grant(tree) -> None:
    from drove.permissions import PermissionsModal

    grant = Grant("explore_codebase", directory=str(tree["outside"]))
    modal = PermissionsModal(frozenset({grant}), False, tree["cwd"], False)
    row = modal._row(grant)
    assert "Explore codebase" in row


def test_grant_saved_for_a_cd_command_covers_its_normalized_form(tree) -> None:
    from drove.tools import normalize_cd_workdir

    cwd = tree["cwd"]
    grant = Grant("shell_execute", directory=str(cwd), command="cd sub && pytest")
    ctx = context(cwd, grants=frozenset({grant}))

    def prompts(**args: str) -> bool:
        arguments = normalize_cd_workdir("shell_execute", json.dumps(args))
        return decide("shell_execute", arguments, ctx).prompt

    assert not prompts(command="cd sub && pytest")
    assert not prompts(command="pytest", workdir="sub")
    assert prompts(command="pytest")
    assert prompts(command="cd sub && pytest -x")
    assert prompts(command="cd .. && pytest")
    # The grant is bound to its own directory, not to wherever "sub" exists.
    other = context(tree["root"], grants=frozenset({grant}))
    assert decide("shell_execute", '{"command":"pytest","workdir":"sub"}', other).prompt
