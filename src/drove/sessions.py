"""Chat session persistence."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import re
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path, PurePath
from typing import Any
from uuid import uuid4

import httpx

from drove.atomic_write import write_bytes_atomic, write_text_atomic
from drove.chat_images import (
    ASSET_NAME_RE,
    MAX_IMAGE_BYTES,
    content_text,
    referenced_assets,
    sniff_image,
)
from drove.compaction import RESTATED, CompactionKind
from drove.model_store import is_within, validate_model_name
from drove.project_context import compose_system_prompt
from drove.tool_policy import cap_tool_messages
from drove.tools import BackgroundRun

logger = logging.getLogger(__name__)

_SLUG_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
# Generated ids are timestamps with optional suffixes; anything else could
# name a path outside the model's session directory.
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

# Every role drove has ever saved; chat replay renders user/assistant and
# turns the role into a CSS class, so any other string would crash it.
_MESSAGE_ROLES = frozenset({"system", "user", "assistant", "tool"})
_COMPACTION_KINDS = frozenset({"summary", "tools"})

# A session name replaces the derived title in the picker, /info and exports.
MAX_SESSION_NAME = 120
_MAX_CWD = 4096
_FORK_SUFFIX = " (fork)"
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")

Warn = Callable[[str], None]


def session_endpoint(base_url: str) -> str:
    """Use the client's URL rules, preserving deployment paths and omitting credentials."""
    try:
        url = httpx.URL(base_url)
    except httpx.InvalidURL as exc:
        raise ValueError("Chat endpoint must be a valid HTTP or HTTPS URL.") from exc
    if url.scheme not in {"http", "https"} or not url.host:
        raise ValueError("Chat endpoint must be an HTTP or HTTPS URL with a host.")
    # Routes are appended to the base URL. Even an empty ? or # would place
    # those routes in a query/fragment rather than in the request path.
    if "?" in base_url or "#" in base_url:
        raise ValueError("Chat endpoint must not contain a query string or fragment.")
    # Keep the raw path: decoding it would conflate /a%2Fb with /a/b.
    return str(url.copy_with(username=None, password=None, raw_path=url.raw_path.rstrip(b"/")))


def format_cost(cost: float) -> str:
    """Format a USD cost compactly: more precision for sub-cent amounts."""
    if cost == 0:
        return "$0.00"
    if cost < 0.0001:
        return "<$0.0001"
    if cost < 0.01:
        return f"${cost:.4f}"
    if cost < 0.1:
        return f"${cost:.3f}"
    return f"${cost:.2f}"


def compute_usage_cost(
    usage: Mapping[str, Any], rates: Mapping[str, Any] | None = None
) -> float | None:
    """Return USD cost for one request: endpoint-reported ``usage.cost``, else per-1M *rates*."""
    raw_cost = usage.get("cost")
    if (
        isinstance(raw_cost, int | float)
        and not isinstance(raw_cost, bool)
        and math.isfinite(raw_cost)
        and raw_cost >= 0
    ):
        return float(raw_cost)
    if not rates or ("input" not in rates and "output" not in rates):
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if type(prompt) is not int or prompt < 0 or type(completion) is not int or completion < 0:
        return None
    in_rate = rates.get("input", 0.0)
    out_rate = rates.get("output", 0.0)
    for rate in (in_rate, out_rate):
        if (
            isinstance(rate, bool)
            or not isinstance(rate, int | float)
            or not math.isfinite(rate)
            or rate < 0
        ):
            return None
    return float(prompt * in_rate + completion * out_rate) / 1_000_000.0


@dataclass
class GenerationStats:
    """Cumulative chat usage. A missing usage report makes totals a lower bound."""

    tokens: int = 0
    reported: int = 0
    requests: int = 0
    legacy: bool = False
    since_fork: bool = False
    prompt_tokens: int = 0
    prompt_reported: int = 0
    cost_usd: float = 0.0
    cost_reported: int = 0

    def record(
        self,
        completion: int | None,
        prompt: int | None = None,
        *,
        cost: float | None = None,
    ) -> None:
        self.requests += 1
        if type(completion) is int and completion >= 0:
            self.tokens += completion
            self.reported += 1
        if type(prompt) is int and prompt >= 0:
            self.prompt_tokens += prompt
            self.prompt_reported += 1
        if (
            cost is not None
            and not isinstance(cost, bool)
            and isinstance(cost, int | float)
            and math.isfinite(cost)
            and cost >= 0
        ):
            self.cost_usd += float(cost)
            self.cost_reported += 1

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.tokens

    @property
    def display(self) -> str:
        if not self.reported:
            return "Not reported" if self.requests or self.legacy else "0 tok"
        prefix = "≥ " if self.legacy or self.reported < self.requests else ""
        return f"{prefix}{self.tokens:,} tok"

    @property
    def prompt_display(self) -> str:
        if not self.prompt_reported:
            return "Not reported" if self.requests or self.legacy else "0 tok"
        prefix = "≥ " if self.legacy or self.prompt_reported < self.requests else ""
        return f"{prefix}{self.prompt_tokens:,} tok"

    @property
    def total_display(self) -> str:
        if not self.reported and not self.prompt_reported:
            return "Not reported" if self.requests or self.legacy else "0 tok"
        partial = (
            self.legacy or self.reported < self.requests or self.prompt_reported < self.requests
        )
        prefix = "≥ " if partial else ""
        return f"{prefix}{self.total_tokens:,} tok"

    @property
    def cost_display(self) -> str | None:
        if not self.cost_reported:
            return None
        prefix = "≥ " if self.legacy or self.cost_reported < self.requests else ""
        return f"{prefix}{format_cost(self.cost_usd)}"

    @classmethod
    def load(cls, data: Any, *, history: bool) -> GenerationStats:
        if isinstance(data, dict):
            tokens = _optional_count(data, "tokens")
            reported = _optional_count(data, "reported")
            requests = _optional_count(data, "requests")
            if (
                tokens is not None
                and reported is not None
                and requests is not None
                and reported <= requests
            ):
                prompt_tokens = _optional_count(data, "prompt_tokens") or 0
                prompt_reported = _optional_count(data, "prompt_reported") or 0
                if prompt_reported == 0 or prompt_reported > requests:
                    prompt_tokens = prompt_reported = 0
                cost_usd = _optional_float(data, "cost_usd") or 0.0
                cost_reported = _optional_count(data, "cost_reported") or 0
                if cost_reported == 0 or cost_reported > requests:
                    cost_usd = 0.0
                    cost_reported = 0
                return cls(
                    tokens,
                    reported,
                    requests,
                    data.get("legacy") is True,
                    data.get("since_fork") is True,
                    prompt_tokens,
                    prompt_reported,
                    cost_usd,
                    cost_reported,
                )
        return cls(legacy=history)


@dataclass(frozen=True)
class PlanItem:
    """One item from the model's latest ``todo_write`` plan."""

    content: str
    status: str  # "pending" | "in_progress" | "completed"


@dataclass(frozen=True)
class ToolStats:
    """Aggregated tool call counts and execution durations for a session."""

    calls: int = 0
    failed: int = 0
    timed: int = 0
    total_ms: int = 0
    last_ms: int | None = None

    @property
    def avg_ms(self) -> float | None:
        return self.total_ms / self.timed if self.timed > 0 else None


_VALID_TODO_STATUSES = frozenset({"pending", "in_progress", "completed"})


def settle_background_run(
    messages: Iterable[dict[str, Any]], task_id: str, ended: BackgroundRun
) -> bool:
    """Record how background command *task_id* ended; True if *messages* launched it.

    A launch is saved as ``running`` without a duration, since the command outlives the
    call. This fills in the command's own end, duration and outcome, once.
    """
    settled = False
    for message in messages:
        runs = message.get("tool_runs")
        for run in runs if isinstance(runs, list) else ():
            task = run.get("background") if isinstance(run, dict) else None
            if not isinstance(task, dict) or task.get("id") != task_id or "status" in task:
                continue
            end = datetime.fromisoformat(run["start"]) + timedelta(seconds=ended.seconds)
            run["end"] = end.isoformat(timespec="seconds")
            run["duration_ms"] = round(ended.seconds * 1000)
            run["state"] = ended.state
            task["status"] = ended.status
            if ended.returncode is not None:
                task["returncode"] = ended.returncode
            settled = True
    return settled


def session_tool_stats(session: Session) -> ToolStats:
    """Aggregate tool call counts and timings across *session* (including archived turns)."""
    calls = failed = timed = total_ms = 0
    last_ms: int | None = None
    for msg in session._all_messages():
        if msg.get("role") != "assistant":
            continue
        runs = msg.get("tool_runs")
        if isinstance(runs, list):
            for run in runs:
                if not isinstance(run, dict):
                    continue
                calls += 1
                if run.get("state") == "failed":
                    failed += 1
                duration = run.get("duration_ms")
                if type(duration) is int and 0 <= duration < 10**15:
                    timed += 1
                    total_ms += duration
                    last_ms = duration
        elif isinstance(tool_calls := msg.get("tool_calls"), list):
            calls += len(tool_calls)
    return ToolStats(calls=calls, failed=failed, timed=timed, total_ms=total_ms, last_ms=last_ms)


def session_plan(session: Session) -> list[PlanItem]:
    """Return the active ``todo_write`` plan for *session*, or an empty list."""
    # "tools" compaction archives only the original tool-result messages while keeping
    # the assistant tool_calls in live history; index those originals so stubbed results
    # still resolve to their accepted status.
    archived_tool_results: dict[str, str] = {}
    for record in session.compactions:
        if record.get("kind") != "tools":
            continue
        for msg in record.get("messages", ()):
            if msg.get("role") == "tool":
                call_id = msg.get("tool_call_id")
                content = msg.get("content")
                if isinstance(call_id, str) and isinstance(content, str):
                    archived_tool_results[call_id] = content

    plan: list[PlanItem] = []
    pending: dict[str, str] = {}
    for msg in session._all_messages():
        role = msg.get("role")
        if role == "assistant":
            tool_calls = msg.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function")
                if not isinstance(fn, dict) or fn.get("name") != "todo_write":
                    continue
                call_id = call.get("id")
                args = fn.get("arguments")
                if isinstance(call_id, str) and isinstance(args, str):
                    pending[call_id] = args
        elif role == "tool":
            call_id = msg.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                continue
            raw_args = pending.pop(call_id)
            content = msg.get("content")
            if not isinstance(content, str) or not content.startswith(
                ("Todo list updated", "Todo list cleared")
            ):
                archived = archived_tool_results.get(call_id)
                if not isinstance(archived, str) or not archived.startswith(
                    ("Todo list updated", "Todo list cleared")
                ):
                    continue
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict) or not isinstance(parsed.get("todos"), list):
                continue
            items: list[PlanItem] = []
            for item in parsed["todos"]:
                if not isinstance(item, dict):
                    continue
                text = item.get("content")
                status = item.get("status")
                if (
                    isinstance(text, str)
                    and text.strip()
                    and isinstance(status, str)
                    and status in _VALID_TODO_STATUSES
                ):
                    items.append(PlanItem(content=text.strip(), status=status))
            plan = items
    return plan


class Session:
    def __init__(
        self,
        model: str,
        session_id: str,
        messages: list[dict[str, Any]],
        system_prompt: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        endpoint: str | None = None,
        compactions: list[dict[str, Any]] | None = None,
        *,
        cwd: str | None = None,
        name: str | None = None,
        context_tokens: int | None = None,
    ) -> None:
        self.model = model
        self.id = session_id
        self.messages = messages
        # One record per /compact: {"kind", "at", "messages"[, "summary"]}, oldest first.
        # "messages" holds the originals the compaction removed from (or stubbed in) the
        # live history, so the full conversation stays on disk.
        self.compactions = compactions if compactions is not None else []
        self.system_prompt = system_prompt
        self.endpoint = session_endpoint(endpoint) if endpoint is not None else None
        # Directory the chat was started in: used to match and display, never as a tool root.
        self.cwd = validate_session_cwd(cwd) if cwd is not None else None
        self.name = validate_session_name(name) or None if name is not None else None
        #: Tokens in context through the latest assistant message, as last reported (or
        #: estimated after a compaction); a resumed chat shows it until its next reply.
        self.context_tokens = context_tokens
        self.generation = GenerationStats()
        #: Image bytes by asset name: attached this run, or already read from disk.
        self.assets: dict[str, bytes] = {}
        now = datetime.now().isoformat(timespec="seconds")
        self.created_at = created_at or now
        self.updated_at = updated_at or now

    def record_compaction(
        self,
        kind: CompactionKind,
        archived: list[dict[str, Any]],
        summary: str | None,
        *,
        masked_arg_ids: tuple[str, ...] = (),
        masked_thinking_ids: tuple[str, ...] = (),
    ) -> None:
        self.compactions.append(
            {
                "kind": kind,
                "at": datetime.now().isoformat(timespec="seconds"),
                "messages": archived,
                **({"summary": summary} if summary is not None else {}),
                **({"masked_args": list(masked_arg_ids)} if masked_arg_ids else {}),
                **({"masked_thinking": list(masked_thinking_ids)} if masked_thinking_ids else {}),
            }
        )

    def _all_messages(self) -> Iterator[dict[str, Any]]:
        """Archived then live messages: compactions archive the oldest turns first.

        A user message carried past a mid-turn summary (``restated``) is a copy of an
        archived one and is skipped, so titles and counts see each message once.
        """
        for record in self.compactions:
            yield from (m for m in record["messages"] if not m.get(RESTATED))
        yield from (m for m in self.messages if not m.get(RESTATED))

    @property
    def title(self) -> str:
        """The session's name, or its first user message, truncated."""
        if self.name:
            return self.name
        return self.derived_title

    @property
    def derived_title(self) -> str:
        """First user message, truncated, as a human-readable title.

        Image-only messages fall back to their ``[image: name]`` placeholders.
        """
        for m in self._all_messages():
            if m["role"] == "user":
                content = m["content"]
                typed = m.get("typed")
                raw = (
                    typed
                    if isinstance(typed, str) and typed
                    else (content_text(content, images=False) or content_text(content))
                )
                text = raw.replace("\n", " ").strip()
                return text[:60] + ("…" if len(text) > 60 else "")
        return "(empty)"

    def user_messages(self) -> Iterator[dict[str, Any]]:
        """Original prompts in order, even after a summary archives their snapshots."""
        return (m for m in self._all_messages() if m["role"] == "user")

    @property
    def message_count(self) -> int:
        return sum(1 for _ in self.user_messages())

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "model": self.model,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "system_prompt": self.system_prompt,
            "endpoint": self.endpoint,
        }
        # Optional metadata is written only when set, so other sessions keep their format.
        if self.cwd is not None:
            data["cwd"] = self.cwd
        if self.name is not None:
            data["name"] = self.name
        if self.context_tokens is not None:
            data["context_tokens"] = self.context_tokens
        if self.generation.requests or self.generation.since_fork:
            data["generation"] = asdict(self.generation)
        # Tool results are capped here too, so a saved session never holds a larger one.
        data["messages"] = cap_tool_messages(self.messages)
        # Written only once a compaction happens, so other session files keep their bytes.
        if self.compactions:
            data["compactions"] = [
                {**record, "messages": cap_tool_messages(record["messages"])}
                for record in self.compactions
            ]
        return data


def validate_session_name(name: str) -> str:
    """Return *name* trimmed; reject control characters and over-long names.

    An empty result means "no name": the derived title is shown instead.
    """
    name = name.strip()
    if _CONTROL_RE.search(name):
        raise ValueError("Session names cannot contain control characters or line breaks.")
    if len(name) > MAX_SESSION_NAME:
        raise ValueError(f"Session names are limited to {MAX_SESSION_NAME} characters.")
    return name


def validate_session_cwd(cwd: str) -> str:
    """Accept an absolute directory path without control characters."""
    if not cwd or len(cwd) > _MAX_CWD or _CONTROL_RE.search(cwd) or not PurePath(cwd).is_absolute():
        raise ValueError("'cwd' must be an absolute path")
    try:
        cwd.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("'cwd' must be valid UTF-8") from None
    return cwd


def _storable_cwd(cwd: str | Path | None) -> str | None:
    """The directory to record, or None when its name cannot be stored (e.g. a tab in it)."""
    if cwd is None:
        return None
    try:
        return validate_session_cwd(str(cwd))
    except ValueError:
        return None


def _new_session_id() -> str:
    # Microseconds keep ids in chronological order; the random suffix keeps two
    # chats started at the same instant (e.g. in two windows) in separate files.
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{uuid4().hex[:8]}"


def new_session(
    model: str,
    system_prompt: str | None = None,
    *,
    endpoint: str | None = None,
    context: str | None = None,
    cwd: str | Path | None = None,
) -> Session:
    """Start an empty session whose one system message is *system_prompt* then *context*.

    ``Session.system_prompt`` keeps only the user's own text, so a later ``/new``
    in another folder composes that folder's context instead of this one's.
    """
    messages: list[dict[str, Any]] = []
    content = compose_system_prompt(system_prompt, context)
    if content:
        messages.append({"role": "system", "content": content})
    return Session(
        model=model,
        session_id=_new_session_id(),
        messages=messages,
        system_prompt=system_prompt,
        endpoint=endpoint,
        cwd=_storable_cwd(cwd),
    )


def fork_name(title: str) -> str:
    """Name for a copy of a conversation titled *title*, kept within the name limit."""
    base = title.strip()
    if _CONTROL_RE.search(base):
        base = _CONTROL_RE.sub(" ", base).strip()
    base = base[: MAX_SESSION_NAME - len(_FORK_SUFFIX)].rstrip()
    return f"{base}{_FORK_SUFFIX}" if base else _FORK_SUFFIX.strip()


def fork_session(session: Session, sessions_dir: Path | None = None) -> Session:
    """Return an independent copy of *session* under a new id.

    The copy keeps the model, endpoint, directory, system prompt and compaction
    archive; its messages are deep-copied so continuing one never changes the other.
    With *sessions_dir*, the images its messages reference are loaded so the copy's
    first save stores them beside it; an unreadable one stays a reference that is
    sent as unavailable, as it would be in the original.
    """
    fork = Session(
        model=session.model,
        session_id=_new_session_id(),
        messages=copy.deepcopy(session.messages),
        system_prompt=session.system_prompt,
        endpoint=session.endpoint,
        compactions=copy.deepcopy(session.compactions),
        cwd=session.cwd,
        name=fork_name(session.title),
        context_tokens=session.context_tokens,
    )
    fork.generation.since_fork = True
    if sessions_dir is not None:
        for asset in referenced_assets(fork.messages):
            try:
                fork.assets[asset] = read_asset(sessions_dir, session, asset)
            except OSError, ValueError:
                continue
    return fork


def _session_dir(sessions_dir: Path, model: str) -> Path:
    """Return the directory holding *model*'s sessions, always inside *sessions_dir*.

    Valid model names keep their readable ``org/name`` layout.  Any other label
    (remote endpoints may name models anything) maps to one flat ``_``-prefixed
    directory with a digest suffix, which no valid name can collide with.
    """
    try:
        directory = sessions_dir / validate_model_name(model)
    except ValueError:
        directory = None
    if directory is None or not is_within(sessions_dir, directory):
        safe = _SLUG_UNSAFE_RE.sub("_", model).strip("._")[:64] or "model"
        digest = hashlib.sha256(model.encode()).hexdigest()[:12]
        directory = sessions_dir / f"_{safe}-{digest}"
        if not is_within(sessions_dir, directory):
            raise ValueError(f"Session directory for '{model}' is outside {sessions_dir}.")
    return directory


def _validate_session_id(session_id: str) -> str:
    if not _SESSION_ID_RE.fullmatch(session_id) or ".." in session_id:
        raise ValueError(f"Invalid session id {session_id!r}.")
    return session_id


def _session_path(sessions_dir: Path, model: str, session_id: str) -> Path:
    directory = _session_dir(sessions_dir, model)
    path = directory / f"{_validate_session_id(session_id)}.json"
    if not is_within(directory, path):
        raise ValueError(f"Session file {path} is outside {directory}.")
    return path


def session_path(sessions_dir: Path, session: Session) -> Path:
    """The file *session* is saved in."""
    return _session_path(sessions_dir, session.model, session.id)


def _assets_dir(sessions_dir: Path, model: str, session_id: str) -> Path:
    """``<session-id>.assets`` beside the session file: its image attachments."""
    path = _session_path(sessions_dir, model, session_id)
    return path.with_name(f"{session_id}.assets")


def _asset_path(sessions_dir: Path, session: Session, asset: str) -> Path:
    if not ASSET_NAME_RE.fullmatch(asset):
        raise ValueError(f"Invalid image asset name {asset!r}.")
    directory = _assets_dir(sessions_dir, session.model, session.id)
    path = directory / asset
    if directory.is_symlink() or path.is_symlink() or not is_within(sessions_dir, path):
        raise ValueError(f"Image asset {path} is outside {sessions_dir}.")
    return path


def read_asset(sessions_dir: Path, session: Session, asset: str) -> bytes:
    """Return one saved image's bytes, verified against its content-addressed name."""
    if (cached := session.assets.get(asset)) is not None:
        return cached
    path = _asset_path(sessions_dir, session, asset)
    with path.open("rb") as file:
        data = file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image asset {asset} is larger than the image limit.")
    if hashlib.sha256(data).hexdigest() != asset.split(".", 1)[0] or (
        sniff_image(data) != asset.rsplit(".", 1)[1]
    ):
        raise ValueError(f"Image asset {asset} does not match its name.")
    session.assets[asset] = data
    return data


def _save_assets(sessions_dir: Path, session: Session) -> None:
    """Write every referenced image this run holds that is not on disk yet."""
    for asset in referenced_assets(session.messages):
        path = _asset_path(sessions_dir, session, asset)
        if path.exists() or (data := session.assets.get(asset)) is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(path, data)


def _remove_assets(sessions_dir: Path, model: str, session_id: str) -> None:
    directory = _assets_dir(sessions_dir, model, session_id)
    if directory.is_symlink() or not is_within(sessions_dir, directory):
        return
    shutil.rmtree(directory, ignore_errors=True)


def save_session(sessions_dir: Path, session: Session, *, touch: bool = True) -> None:
    """Write *session* atomically: readers see the old file or the new one, never a mix.

    Image attachments are written first, beside the session, so a saved session
    never references an image that was held in memory but not yet stored.
    *touch* stamps ``updated_at``; metadata-only edits such as a rename pass False.
    """
    path = _session_path(sessions_dir, session.model, session.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    _save_assets(sessions_dir, session)
    if touch:
        session.updated_at = datetime.now().isoformat(timespec="seconds")
    text = json.dumps(session.to_dict(), indent=2, ensure_ascii=False)
    write_text_atomic(path, text)


def _optional_count(data: dict[str, Any], key: str) -> int | None:
    """A non-negative integer under *key*, or None; a hint, so a bad value is dropped."""
    value = data.get(key)
    return value if type(value) is int and value >= 0 else None


def _optional_float(data: dict[str, Any], key: str) -> float | None:
    """A finite non-negative number under *key*, or None; a bad value is dropped."""
    value = data.get(key)
    if (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    ):
        return float(value)
    return None


def _optional_str(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"'{key}' must be a string")
    return value


def _check_message(message: Any) -> None:
    """Reject a message the chat TUI could not replay (see ``ChatApp._replay_history``)."""
    role = message.get("role") if isinstance(message, dict) else None
    if not isinstance(role, str) or role not in _MESSAGE_ROLES:
        raise ValueError(f"each message needs a 'role' from {sorted(_MESSAGE_ROLES)}")
    content = message.get("content")
    if role == "user" and isinstance(content, list):
        _check_parts(content)
    elif role == "user" and not isinstance(content, str):
        raise ValueError("user messages need text or content-part 'content'")
    else:
        _optional_str(message, "content")
    if role == "tool" and not isinstance(message.get("tool_call_id"), str):
        raise ValueError("tool messages need a string 'tool_call_id'")
    _optional_str(message, "thinking")
    _optional_str(message, "model")
    _optional_str(message, "summary")
    _optional_str(message, "typed")
    tool_calls = message.get("tool_calls", [])
    if not isinstance(tool_calls, list):
        raise ValueError("'tool_calls' must be a list")
    for call in tool_calls:
        function = call.get("function", {}) if isinstance(call, dict) else None
        if not isinstance(function, dict):
            raise ValueError("each tool call must be an object with an object 'function'")
        _optional_str(call, "id")
        # Replay defaults a missing name/arguments to "" but renders a present one
        # as text, so an explicit null is as unusable as a number here.
        for key in ("name", "arguments"):
            if key in function and not isinstance(function[key], str):
                raise ValueError(f"tool call '{key}' must be a string")


def _check_compaction(record: Any) -> None:
    if not isinstance(record, dict) or record.get("kind") not in _COMPACTION_KINDS:
        raise ValueError(f"each compaction needs a 'kind' from {sorted(_COMPACTION_KINDS)}")
    _optional_str(record, "at")
    _optional_str(record, "summary")
    messages = record.get("messages")
    if not isinstance(messages, list):
        raise ValueError("each compaction needs a 'messages' list")
    for message in messages:
        _check_message(message)
    for key in ("masked_args", "masked_thinking"):
        raw = record.get(key)
        if raw is not None and (
            not isinstance(raw, list) or not all(isinstance(x, str) for x in raw)
        ):
            raise ValueError(f"compaction '{key}' must be a list of strings")


def _check_parts(parts: list[Any]) -> None:
    """Accept only text parts and content-addressed image references (never inline data)."""
    if not parts:
        raise ValueError("user content parts must not be empty")
    for part in parts:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text" and isinstance(part.get("text"), str):
            continue
        if (
            kind == "image"
            and isinstance(part.get("asset"), str)
            and ASSET_NAME_RE.fullmatch(part["asset"])
            and isinstance(part.get("name"), str)
        ):
            continue
        raise ValueError("user content parts must be text or saved image references")


def load_session(path: Path) -> Session:
    """Load one session file; raise ``ValueError`` or ``OSError`` if it is unusable."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    model, session_id, messages = data.get("model"), data.get("id"), data.get("messages")
    if not isinstance(model, str) or not isinstance(session_id, str):
        raise ValueError("'model' and 'id' must be strings")
    _validate_session_id(session_id)
    if not isinstance(messages, list):
        raise ValueError("'messages' must be a list")
    for message in messages:
        _check_message(message)
    # Sessions saved before compaction existed have no "compactions" key.
    compactions = data.get("compactions", [])
    if not isinstance(compactions, list):
        raise ValueError("'compactions' must be a list")
    for record in compactions:
        _check_compaction(record)
    session = Session(
        model=model,
        session_id=session_id,
        messages=messages,
        system_prompt=_optional_str(data, "system_prompt"),
        created_at=_optional_str(data, "created_at"),
        updated_at=_optional_str(data, "updated_at"),
        endpoint=_optional_str(data, "endpoint"),
        compactions=compactions,
        cwd=_optional_str(data, "cwd"),
        name=_optional_str(data, "name"),
        context_tokens=_optional_count(data, "context_tokens"),
    )
    session.generation = GenerationStats.load(
        data.get("generation"),
        history=bool(compactions) or any(m["role"] == "assistant" for m in messages),
    )
    return session


def _iter_sessions(
    sessions_dir: Path,
    model: str,
    warn: Warn | None,
    endpoint: str | None = None,
    include_legacy: bool = False,
) -> Iterator[Session]:
    """Yield a model's readable sessions newest first, skipping unusable files."""
    d = _session_dir(sessions_dir, model)
    if not d.exists():
        return
    endpoint = session_endpoint(endpoint) if endpoint is not None else None
    for path in sorted(d.glob("*.json"), reverse=True):
        try:
            session = load_session(path)
            if session.model != model:
                raise ValueError("session model does not match its directory")
            if endpoint is None or session.endpoint == endpoint:
                yield session
            elif include_legacy and session.endpoint is None:
                yield session
        except (OSError, ValueError) as e:
            (warn or logger.warning)(f"Skipping unreadable session file {path}: {e}")


def list_sessions(
    sessions_dir: Path,
    model: str,
    *,
    endpoint: str | None = None,
    include_legacy: bool = False,
    warn: Warn | None = None,
) -> list[Session]:
    """Return a model's sessions, optionally scoped to an endpoint, newest first.

    Unassigned legacy sessions are opt-in when filtering by endpoint. Omitting
    endpoint retains unfiltered access for storage inspection and migration.
    """
    return list(_iter_sessions(sessions_dir, model, warn, endpoint, include_legacy))


def latest_session(
    sessions_dir: Path, model: str, *, endpoint: str | None = None, warn: Warn | None = None
) -> Session | None:
    """Return the newest readable session for *model*, or None; *warn* as in list_sessions."""
    return next(_iter_sessions(sessions_dir, model, warn, endpoint), None)


def list_all_sessions(
    sessions_dir: Path,
    *,
    endpoint: str | None = None,
    include_legacy: bool = False,
    warn: Warn | None = None,
) -> list[Session]:
    """Return readable sessions across all models inside *sessions_dir*, newest first.

    Verifies that every file stays within *sessions_dir* (skipping symlinks) and
    resides at the exact canonical path for its declared ``model`` and ``id``.
    """
    if not sessions_dir.exists():
        return []
    normalized_endpoint = session_endpoint(endpoint) if endpoint is not None else None
    found: list[Session] = []
    for path in sessions_dir.rglob("*.json"):
        if path.is_symlink() or not is_within(sessions_dir, path):
            continue
        try:
            # Skip any symlinked ancestor directory inside sessions_dir as well.
            rel = path.relative_to(sessions_dir)
            cur = sessions_dir
            if any((cur := cur / part).is_symlink() for part in rel.parts[:-1]):
                continue
            session = load_session(path)
            expected = _session_path(sessions_dir, session.model, session.id)
            if path.resolve() != expected.resolve():
                raise ValueError("session model or id does not match its file path")
            if normalized_endpoint is None or session.endpoint == normalized_endpoint:
                found.append(session)
            elif include_legacy and session.endpoint is None:
                found.append(session)
        except (OSError, ValueError) as exc:
            (warn or logger.warning)(f"Skipping unreadable session file {path}: {exc}")
    found.sort(key=lambda s: (s.updated_at, s.id), reverse=True)
    return found


def latest_session_in_directory(
    sessions_dir: Path,
    cwd: str | Path,
    *,
    endpoint: str,
    model: str | None = None,
    warn: Warn | None = None,
) -> Session | None:
    """Return the newest session started in *cwd* at *endpoint*, of any model (or *model*).

    Sessions without a recorded directory or endpoint are never chosen.
    """
    directory = str(cwd)
    for session in list_all_sessions(sessions_dir, endpoint=endpoint, warn=warn):
        if session.cwd == directory and (model is None or session.model == model):
            return session
    return None


class SessionLookupError(LookupError):
    """Raised when a session reference matches zero or multiple saved sessions."""

    def __init__(self, message: str, *, ambiguous: bool = False) -> None:
        super().__init__(message)
        self.ambiguous = ambiguous


def find_session(
    sessions_dir: Path,
    ref: str,
    *,
    model: str | None = None,
    endpoint: str | None = None,
    warn: Warn | None = None,
) -> Session:
    """Return the one readable session (of *model*, if given) whose id equals or starts with *ref*.

    When *endpoint* is provided, only sessions assigned to that endpoint are considered.
    Raises ``SessionLookupError`` (a ``LookupError``) when no session or more than one matches.
    """
    ref = ref.strip()
    if not ref:
        raise SessionLookupError("Pass a session id.")
    sessions = [
        s
        for s in list_all_sessions(sessions_dir, endpoint=endpoint, warn=warn)
        if model is None or s.model == model
    ]
    matches = [s for s in sessions if s.id == ref] or [s for s in sessions if s.id.startswith(ref)]
    if not matches:
        owner = f" for model '{model}'" if model else ""
        scope = " at this endpoint" if endpoint is not None else ""
        raise SessionLookupError(f"No saved session matches '{ref}'{owner}{scope}.")
    if len(matches) > 1:
        listed = ", ".join(f"{s.id} ({s.model})" for s in matches[:5])
        raise SessionLookupError(f"'{ref}' matches more than one session: {listed}", ambiguous=True)
    return matches[0]


def session_exists(sessions_dir: Path, session: Session) -> bool:
    """Return True when *session*'s file is stored on disk inside *sessions_dir*."""
    try:
        path = _session_path(sessions_dir, session.model, session.id)
        rel = path.relative_to(sessions_dir)
        cur = sessions_dir
        if any((cur := cur / part).is_symlink() for part in rel.parts[:-1]):
            return False
        return not path.is_symlink() and is_within(sessions_dir, path) and path.is_file()
    except OSError, ValueError:
        return False


def relocate_session(
    sessions_dir: Path,
    session: Session,
    new_model: str,
    *,
    save_fn: Callable[[Path, Session], None] | None = None,
) -> None:
    """Move *session* to *new_model* atomically when switching models mid-conversation.

    If *session* already exists on disk or carries non-system messages, writes the
    session under *new_model* first and removes any old file under the prior model
    only after the write succeeds. Rolls back ``session.model`` on failure.
    """
    old_model = session.model
    if old_model == new_model:
        return
    old_path = _session_path(sessions_dir, old_model, session.id)
    had_old_file = old_path.exists()
    has_turns = any(m.get("role") != "system" for m in session.messages)
    writer = save_fn or save_session
    if had_old_file:
        # Hold the images in memory so the save under the new model writes them there.
        for asset in referenced_assets(session.messages):
            try:
                read_asset(sessions_dir, session, asset)
            except OSError, ValueError:
                pass
    stamped: list[dict[str, Any]] = []
    for msg in session.messages:
        if msg.get("role") == "assistant" and "model" not in msg:
            msg["model"] = old_model
            stamped.append(msg)
    # The counts in the window were measured with the old model's tokenizer.
    previous_context, session.context_tokens = session.context_tokens, None
    session.model = new_model
    if not had_old_file and not has_turns:
        return
    had_new_assets = _assets_dir(sessions_dir, new_model, session.id).exists()
    try:
        writer(sessions_dir, session)
    except BaseException:
        if not had_new_assets:
            _remove_assets(sessions_dir, new_model, session.id)
        session.model = old_model
        session.context_tokens = previous_context
        for msg in stamped:
            msg.pop("model", None)
        raise
    new_path = _session_path(sessions_dir, new_model, session.id)
    if had_old_file and old_path != new_path:
        try:
            old_path.unlink(missing_ok=True)
        except OSError:
            pass
        else:
            _remove_assets(sessions_dir, old_model, session.id)


def delete_session(sessions_dir: Path, session: Session) -> bool:
    """Remove *session*'s file and images inside *sessions_dir*; return True if deleted."""
    path = _session_path(sessions_dir, session.model, session.id)
    if path.is_symlink() or not is_within(sessions_dir, path) or not path.is_file():
        return False
    path.unlink()
    _remove_assets(sessions_dir, session.model, session.id)
    return True
