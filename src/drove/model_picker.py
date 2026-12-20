"""Model picker state and labels shared by startup selection and in-chat /model."""

from __future__ import annotations

from rich.filesize import decimal

from drove.chat_models import ChatModel


def model_label(model: ChatModel, *, active: bool = False) -> str:
    loaded = "loaded" if model.loaded else "not loaded"
    if model.loaded is None:
        loaded = "load state unknown"
    size = decimal(model.size_bytes) if model.size_bytes is not None else "size unknown"
    capabilities = ", ".join(model.capabilities) if model.capabilities else "capabilities unknown"
    active_tag = " · ● active" if active else ""
    ctx = f" · {model.context_length:,} ctx" if model.context_length else ""
    return f"{model.id}{active_tag}\n  {loaded} · {size} · {capabilities}{ctx}"


class ModelPicker:
    """State descriptor for the Go model selection dialog."""

    def __init__(self, models: list[ChatModel], current: str | None = None) -> None:
        self._models = models
        self._current = current
        self._preferred = current or next((m.id for m in models if m.loaded), None)
        self._switching = current is not None
        self.start_new: bool = False
