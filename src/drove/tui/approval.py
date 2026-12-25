"""Inline approval, project context, and update prompt state descriptors."""

from __future__ import annotations

from drove.update_check import UpdateInfo

# Tool approval choices that grant beyond one call, and every choice that allows it.
_SCOPED_CHOICES = frozenset({"allow-session", "allow-always"})
_ALLOW_CHOICES = _SCOPED_CHOICES | {"allow-once"}


class InlineToolApproval:
    """State for an inline tool approval prompt rendered by the Go client."""

    def __init__(
        self,
        tool_name: str,
        arguments: str,
        *,
        reason: str = "",
        destination: str = "",
        scope: str = "",
        per_call: bool = False,
        terminal: bool = False,
        diff: tuple[str, str] | None = None,
    ) -> None:
        self._tool_name = tool_name
        self._arguments = arguments
        self._reason = reason
        self._destination = destination
        self._scope = scope
        self._per_call = per_call
        self._terminal = terminal
        self._diff = diff


class ProjectContextPrompt:
    """Inline question: send this folder's instruction files (AGENTS.md…) to the model?"""

    def __init__(self, labels: list[str], tokens: int) -> None:
        self._labels = labels
        self._tokens = tokens


class UpdatePrompt:
    """Inline startup prompt: exit chat and run ``drove upgrade``?"""

    def __init__(self, info: UpdateInfo) -> None:
        self._info = info
