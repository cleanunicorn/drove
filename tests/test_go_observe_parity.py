"""The Go request browser reads observe records exactly like observe.py.

Set DROVE_CHAT_BIN to a built drove-chat (``make build-go-chat``). Each case
runs ``drove-chat observe-page`` and the Python page readers on one tree.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from drove.observe import (
    ObserveRecord,
    _record_to_dict,
    list_records_page,
    save_record,
    search_records_page,
)
from tests.observe_helpers import legacy_record

BINARY = os.environ.get("DROVE_CHAT_BIN")
pytestmark = pytest.mark.skipif(not BINARY, reason="no Go chat binary")


def _go_page(
    root: Path, *, model: str = "", query: str = "", offset: int = 0, limit: int = 100
) -> dict[str, Any]:
    assert BINARY
    request = {
        "Version": 1,
        "Dir": str(root),
        "Model": model,
        "Query": query,
        "Offset": offset,
        "Limit": limit,
    }
    result = subprocess.run(
        [BINARY, "observe-page"],
        input=json.dumps(request).encode(),
        capture_output=True,
        timeout=30,
        check=True,
    )
    return json.loads(result.stdout)


def _python_page(
    root: Path, *, model: str = "", query: str = "", offset: int = 0, limit: int = 100
) -> dict[str, Any]:
    if query:
        page, total = search_records_page(root, query, model or None, offset, limit)
    else:
        page, total = list_records_page(root, model or None, offset, limit)
    records = []
    for path, record in page:
        data = _record_to_dict(record)
        for name in ("request_headers", "response_headers"):
            data[name] = [list(item) for item in record.__dict__[name].items()]
        records.append({"path": str(path), "record": data})
    return {"version": 1, "total": total, "records": records}


def _record(model: str | None, n: int, **fields: Any) -> ObserveRecord:
    values: dict[str, Any] = {
        "id": f"20260408-12{n:04d}-{n:08x}",
        "timestamp": f"2026-04-08T12:{n // 60 % 60:02d}:{n % 60:02d}",
        "model": model,
        "endpoint": "v1/chat/completions",
        "method": "POST",
        "request_headers": {"content-type": "application/json", "x-trace": f"t{n}"},
        "request_body": json.dumps({"messages": [{"role": "user", "content": f"hi {n}"}]}),
        "response_status": 200,
        "response_headers": {"content-type": "text/event-stream"},
        "response_body": json.dumps({"choices": [{"message": {"content": f"reply {n}"}}]}),
        "response_body_raw": f'data: {{"n": {n}}}\n\ndata: [DONE]\n\n',
        "tokens_prompt": 10 + n,
        "tokens_completion": 2 * n,
        "tokens_per_second": 12.5 + n / 3,
        "ttft_seconds": 0.0001 * n if n else None,
        "duration_seconds": 1.0 + n / 7,
    }
    return ObserveRecord(**(values | fields))


def _tree(root: Path) -> Path:
    save_record(root, _record("flat", 0))
    save_record(root, _record("org/repo:Q4_K_M", 1, response_body='Ünïcode ✓ 漢字 "quoted"'))
    save_record(root, _record("org/other", 2, response_status=503, tokens_per_second=None))
    save_record(root, _record(None, 3, request_body=None))
    for n in range(4, 9):
        save_record(root, _record("org/repo:Q4_K_M", n, request_headers={"B": "1", "a": "2"}))
    save_record(root, _record("org", 9))
    save_record(root, _record("other/model.json", 10))
    (root / "other" / "stray.json").write_text("[]")
    (root / "org" / "invalid.json").write_text(json.dumps(legacy_record(response_status=None)))
    legacy = root / "flat" / "20250101-000000-deadbeef.json"
    legacy.write_text(json.dumps(legacy_record()))
    (root / "flat" / "20990101-000000-corrupt.json").write_text("{not json")
    (root / "flat" / "20980101-000000-missing.json").write_text(json.dumps({"id": "x"}))
    (root / "flat" / "20970101-000000-trailing.json").write_text(
        json.dumps(legacy_record()) + " GARBAGE"
    )
    (root / "flat" / "notes.txt").write_text("ignored")
    (root / ".hidden").mkdir()
    return root


CASES = [
    {},
    {"offset": 3, "limit": 4},
    {"offset": 50},
    {"model": "org"},
    {"model": "org/repo:Q4_K_M"},
    {"model": "flat", "limit": 2},
    {"model": "../flat"},
    {"model": "missing"},
    {"query": "reply 5"},
    {"query": "ÜNÏCODE"},
    {"query": '"x-trace": "t2"'},
    {"query": "503"},
    {"query": "12.5"},
    {"query": "0.0003"},
    {"query": "2.0"},
    {"query": "deadbeef"},
    {"query": "repo", "offset": 2, "limit": 3},
    {"query": "nothing matches this"},
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: json.dumps(c, ensure_ascii=False))
def test_pages_match_python(tmp_path: Path, case: dict[str, Any]) -> None:
    root = _tree(tmp_path / "observe")
    assert _go_page(root, **case) == _python_page(root, **case)


def test_missing_and_empty_directories(tmp_path: Path) -> None:
    for root in (tmp_path / "missing", tmp_path):
        assert _go_page(root) == _python_page(root) == {"version": 1, "total": 0, "records": []}


def test_unreadable_nested_record_still_takes_a_slot(tmp_path: Path) -> None:
    flat = save_record(tmp_path, _record("org", 1))
    private = save_record(tmp_path, _record("org/private", 2))
    private.chmod(0)
    if os.access(private, os.R_OK):
        pytest.skip("user can read mode 000 files")

    for query, total in [("", 2), ("reply", 1)]:
        page = _go_page(tmp_path, query=query)
        assert page == _python_page(tmp_path, query=query)
        assert page["total"] == total
        assert [row["path"] for row in page["records"]] == [str(flat)]


def test_symlinks_out_of_the_tree_are_ignored(tmp_path: Path) -> None:
    root = _tree(tmp_path / "observe")
    outside = tmp_path / "outside"
    escaped = save_record(outside, _record("leak", 11))
    (root / "flat" / escaped.name).symlink_to(escaped)
    (root / "linked").symlink_to(outside / "leak")
    (root / "org" / "linked").symlink_to(outside / "leak")
    inside = save_record(root, _record("inside", 12))
    (root / "flat" / "20990101-000000-alias.json").symlink_to(inside)
    # Dangling outside symlinks (absolute and relative) must also be excluded by both readers.
    (root / "flat" / "20990101-000001-dangling.json").symlink_to(outside / "missing.json")
    (root / "flat" / "20990101-000002-rel-dangling.json").symlink_to(
        os.path.relpath(outside / "missing-rel.json", root / "flat")
    )
    assert _go_page(root) == _python_page(root)
    assert _go_page(root, query="leak") == _python_page(root, query="leak")


def test_reads_never_write(tmp_path: Path) -> None:
    root = _tree(tmp_path / "observe")
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    _go_page(root)
    _go_page(root, query="reply")
    assert {p: p.stat().st_mtime_ns for p in root.rglob("*")} == before
