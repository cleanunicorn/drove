"""Surgical multi-stage text editing helpers for ``edit_file``."""

import difflib
import re
from typing import Any

_LINE_NUM_PREFIX_RE = re.compile(r"^\s*\d+\|\s?(.*)$")


class _Refused(Exception):
    """A tool call refused before running (validation, permission, or scope failure)."""


def parse_edit_specs(args: dict[str, Any]) -> list[tuple[str, str, bool]]:
    """Extract ``(old_string, new_string, replace_all)`` tuples from ``edit_file`` args."""
    raw_edits = args.get("edits")
    if raw_edits is not None:
        if not isinstance(raw_edits, list) or not raw_edits:
            raise _Refused(
                "Error: edits must be a non-empty list of {old_string, new_string} objects"
            )
        specs: list[tuple[str, str, bool]] = []
        for item in raw_edits:
            if not isinstance(item, dict):
                raise _Refused("Error: each entry in edits must be an object")
            old = item.get("old_string")
            new = item.get("new_string")
            rep = item.get("replace_all", False)
            if not isinstance(old, str) or not isinstance(new, str) or not isinstance(rep, bool):
                raise _Refused(
                    "Error: each edit needs string old_string/new_string and bool replace_all"
                )
            if not old:
                raise _Refused("Error: old_string in edits must not be empty")
            specs.append((old, new, rep))
        return specs

    old = args.get("old_string")
    new = args.get("new_string")
    rep = args.get("replace_all", False)
    if not isinstance(old, str) or not isinstance(new, str):
        raise _Refused("Error: edit_file requires old_string and new_string (or an edits list)")
    if not isinstance(rep, bool):
        raise _Refused("Error: replace_all must be a boolean")
    if not old:
        raise _Refused("Error: old_string must not be empty; use write_file to create a new file")
    return [(old, new, rep)]


def _leading_spaces(line: str) -> int:
    expanded = line.expandtabs(4)
    return len(expanded) - len(expanded.lstrip(" "))


def _block_uses_tabs(lines: list[str]) -> bool:
    indented = [ln for ln in lines if ln.strip() and ln[:1] in {" ", "\t"}]
    return bool(indented) and all(ln.startswith("\t") for ln in indented)


def _dedent_block(lines: list[str]) -> tuple[int, list[str]]:
    indents = [_leading_spaces(ln) for ln in lines if ln.strip()]
    base = min(indents) if indents else 0
    out: list[str] = []
    for ln in lines:
        if not ln.strip():
            out.append("")
        else:
            expanded = ln.expandtabs(4).rstrip(" \t\r\n")
            out.append(expanded[base:])
    return base, out


def _reindent_lines(lines: list[str], delta: int, *, use_tabs: bool = False) -> list[str]:
    if delta == 0 and not use_tabs:
        return lines
    adjusted: list[str] = []
    for ln in lines:
        if not ln.strip():
            adjusted.append("")
            continue
        if use_tabs:
            target_cols = max(0, _leading_spaces(ln) + delta)
            tabs, rem = divmod(target_cols, 4)
            adjusted.append(("\t" * tabs) + (" " * rem) + ln.lstrip(" \t"))
        elif delta > 0:
            if ln.startswith("\t"):
                target_cols = _leading_spaces(ln) + delta
                adjusted.append((" " * target_cols) + ln.lstrip(" \t"))
            else:
                adjusted.append((" " * delta) + ln)
        elif ln.startswith("\t"):
            target_cols = max(0, _leading_spaces(ln) + delta)
            adjusted.append((" " * target_cols) + ln.lstrip(" \t"))
        else:
            remove = min(-delta, len(ln) - len(ln.lstrip(" ")))
            adjusted.append(ln[remove:])
    return adjusted


def _ambiguous_error(display_path: str, line_numbers: list[int]) -> _Refused:
    shown = ", ".join(str(n) for n in line_numbers[:10])
    more = f" (+{len(line_numbers) - 10} more)" if len(line_numbers) > 10 else ""
    return _Refused(
        f"Error: old_string matched {len(line_numbers)} locations in {display_path} "
        f"(lines {shown}{more}). Include more surrounding lines to make it unique, "
        "or set replace_all=true."
    )


def _closest_snippet(file_lines: list[str], old_lines: list[str]) -> str:
    if not file_lines:
        return "(file is empty)"
    target = [ln.strip() for ln in old_lines if ln.strip()]
    if not target:
        end = min(len(file_lines), 10)
        body = "\n".join(f"{i + 1}| {file_lines[i].rstrip('\r\n')}" for i in range(end))
        return f"First lines (1-{end}):\n{body}"

    win_len = max(1, min(len(old_lines), len(file_lines)))
    file_stripped = [ln.strip() for ln in file_lines]
    # Narrow candidates on large files via exact stripped-line hits before SequenceMatcher.
    anchors = {ln for ln in target if len(ln) >= 4}
    candidates: list[int] = []
    if len(file_lines) > 400 and anchors:
        for idx, stripped in enumerate(file_stripped):
            if stripped in anchors:
                start = max(0, idx - win_len)
                stop = min(len(file_lines) - win_len + 1, idx + 2)
                candidates.extend(range(start, stop))
        candidates = sorted(set(candidates))
    if not candidates:
        step = max(1, (len(file_lines) - win_len + 1) // 400)
        candidates = list(range(0, max(1, len(file_lines) - win_len + 1), step))

    best_idx = 0
    best_score = -1.0
    needle = "\n".join(ln.strip() for ln in old_lines)
    for start in candidates:
        chunk = "\n".join(file_stripped[start : start + win_len])
        score = difflib.SequenceMatcher(None, needle, chunk).ratio()
        if score > best_score:
            best_score = score
            best_idx = start

    lo = max(0, best_idx - 2)
    hi = min(len(file_lines), best_idx + win_len + 2)
    body = "\n".join(f"{i + 1}| {file_lines[i].rstrip('\r\n')}" for i in range(lo, hi))
    return f"Closest section (lines {lo + 1}-{hi}):\n{body}"


def _strip_copied_line_numbers(text: str, old: str, new: str) -> tuple[str, str]:
    """Strip ``LINE| `` prefixes if the model copied numbered ``read_file`` lines into ``old``."""
    if old in text:
        return old, new
    old_lines = old.splitlines(keepends=True)
    non_empty_old = [ln for ln in old_lines if ln.strip()]
    if not non_empty_old or not all(_LINE_NUM_PREFIX_RE.match(ln) for ln in non_empty_old):
        return old, new
    # Never strip if the underlying file itself actually uses 'N| ' prefixes.
    sample_file = [ln for ln in text.splitlines()[:20] if ln.strip()]
    if sample_file and all(_LINE_NUM_PREFIX_RE.match(ln) for ln in sample_file):
        return old, new

    def strip_lines(raw: str) -> str:
        out: list[str] = []
        for ln in raw.splitlines(keepends=True):
            ending = "\r\n" if ln.endswith("\r\n") else ("\n" if ln.endswith("\n") else "")
            m = _LINE_NUM_PREFIX_RE.match(ln.rstrip("\r\n"))
            out.append((m.group(1) if m else ln.rstrip("\r\n")) + ending)
        return "".join(out)

    cleaned_old = strip_lines(old)
    new_lines = new.splitlines(keepends=True)
    non_empty_new = [ln for ln in new_lines if ln.strip()]
    cleaned_new = (
        strip_lines(new)
        if non_empty_new and all(_LINE_NUM_PREFIX_RE.match(ln) for ln in non_empty_new)
        else new
    )
    return cleaned_old, cleaned_new


def _apply_one_edit(text: str, old: str, new: str, replace_all: bool, display_path: str) -> str:
    old, new = _strip_copied_line_numbers(text, old, new)
    if old == new:
        raise _Refused(f"Error: old_string and new_string are identical in {display_path}")

    # Stage 1: Exact substring match.
    positions: list[int] = []
    pos = 0
    while (found := text.find(old, pos)) != -1:
        positions.append(found)
        pos = found + len(old)
    if positions:
        if len(positions) > 1 and not replace_all:
            lines = [text.count("\n", 0, p) + 1 for p in positions]
            raise _ambiguous_error(display_path, lines)
        return text.replace(old, new) if replace_all else text.replace(old, new, 1)

    crlf_count = text.count("\r\n")
    lf_only = text.count("\n") - crlf_count
    eol = "\r\n" if crlf_count > lf_only else "\n"

    file_lines = text.splitlines(keepends=True)
    old_norm = old.replace("\r\n", "\n")
    old_ended_nl = old_norm.endswith("\n")
    if old_ended_nl:
        old_norm = old_norm[:-1]
    old_lines = old_norm.split("\n")
    if new == "" and old_ended_nl:
        new_lines: list[str] = []
    else:
        new_norm = new.replace("\r\n", "\n")
        if new_norm.endswith("\n") and not old_ended_nl:
            pass
        elif new_norm.endswith("\n"):
            new_norm = new_norm[:-1]
        new_lines = new_norm.split("\n")
    win = len(old_lines)

    if win <= len(file_lines):
        # Stage 2: Line-ending and trailing-whitespace normalized match.
        old_rstripped = [ln.rstrip(" \t") for ln in old_lines]
        file_rstripped = [ln.rstrip(" \t\r\n") for ln in file_lines]
        stage2_hits: list[int] = []
        idx = 0
        while idx <= len(file_lines) - win:
            if file_rstripped[idx : idx + win] == old_rstripped:
                stage2_hits.append(idx)
                idx += win if replace_all else 1
            else:
                idx += 1
        if stage2_hits:
            if len(stage2_hits) > 1 and not replace_all:
                raise _ambiguous_error(display_path, [i + 1 for i in stage2_hits])
            result_lines = list(file_lines)
            for start in reversed(stage2_hits):
                tail_has_eol = result_lines[start + win - 1].endswith(("\n", "\r"))
                rep_block = [
                    ln + (eol if (k < len(new_lines) - 1 or tail_has_eol) else "")
                    for k, ln in enumerate(new_lines)
                ]
                result_lines[start : start + win] = rep_block
            return "".join(result_lines)

        # Stage 3: Indentation-shifted block match (relative block structure preserved).
        if any(ln.strip() for ln in old_lines):
            old_base, old_dedented = _dedent_block(old_lines)
            stage3_hits: list[tuple[int, int]] = []
            idx = 0
            while idx <= len(file_lines) - win:
                win_base, win_dedented = _dedent_block(file_lines[idx : idx + win])
                if win_dedented == old_dedented:
                    stage3_hits.append((idx, win_base - old_base))
                    idx += win if replace_all else 1
                else:
                    idx += 1
            if stage3_hits:
                if len(stage3_hits) > 1 and not replace_all:
                    raise _ambiguous_error(display_path, [i + 1 for i, _ in stage3_hits])
                result_lines = list(file_lines)
                for start, delta in reversed(stage3_hits):
                    matched_block = result_lines[start : start + win]
                    tail_has_eol = matched_block[-1].endswith(("\n", "\r"))
                    shifted = _reindent_lines(
                        new_lines, delta, use_tabs=_block_uses_tabs(matched_block)
                    )
                    rep_block = [
                        ln + (eol if (k < len(shifted) - 1 or tail_has_eol) else "")
                        for k, ln in enumerate(shifted)
                    ]
                    result_lines[start : start + win] = rep_block
                return "".join(result_lines)

        # Stage 4: Unique trimmed-line anchor match (requires >=2 non-empty lines).
        if sum(1 for ln in old_lines if ln.strip()) >= 2:
            old_trimmed = [ln.strip() for ln in old_lines]
            file_trimmed = [ln.strip() for ln in file_lines]
            stage4_hits = [
                i
                for i in range(len(file_lines) - win + 1)
                if file_trimmed[i : i + win] == old_trimmed
            ]
            if len(stage4_hits) > 1:
                raise _ambiguous_error(display_path, [i + 1 for i in stage4_hits])
            if len(stage4_hits) == 1:
                start = stage4_hits[0]
                matched_block = file_lines[start : start + win]
                first_non_empty = next((k for k, ln in enumerate(old_lines) if ln.strip()), 0)
                delta = _leading_spaces(matched_block[first_non_empty]) - _leading_spaces(
                    old_lines[first_non_empty]
                )
                tail_has_eol = matched_block[-1].endswith(("\n", "\r"))
                shifted = _reindent_lines(
                    new_lines, delta, use_tabs=_block_uses_tabs(matched_block)
                )
                rep_block = [
                    ln + (eol if (k < len(shifted) - 1 or tail_has_eol) else "")
                    for k, ln in enumerate(shifted)
                ]
                result_lines = list(file_lines)
                result_lines[start : start + win] = rep_block
                return "".join(result_lines)

    hint = _closest_snippet(file_lines, old_lines)
    raise _Refused(f"Error: old_string not found in {display_path}. {hint}")


def apply_edits_to_text(text: str, specs: list[tuple[str, str, bool]], display_path: str) -> str:
    """Apply one or more ``(old_string, new_string, replace_all)`` edits to *text*."""
    current = text
    for old, new, replace_all in specs:
        current = _apply_one_edit(current, old, new, replace_all, display_path)
    return current


def _format_edit_diff(
    original: str, updated: str, display_path: str, max_lines: int = 80
) -> tuple[str, str]:
    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{display_path}",
            tofile=f"b/{display_path}",
            n=3,
        )
    )
    added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
    stat = f"+{added} -{removed}"
    shown = [ln if ln.endswith("\n") else ln + "\n" for ln in diff_lines[:max_lines]]
    if len(diff_lines) > max_lines:
        shown.append(f"… (+{len(diff_lines) - max_lines} more diff lines)\n")
    return stat, "".join(shown).rstrip("\n")
