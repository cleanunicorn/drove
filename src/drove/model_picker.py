"""A searchable, themed model picker shared by startup and chat."""

from __future__ import annotations

from rich.filesize import decimal
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Label, OptionList
from textual.widgets.option_list import Option

from drove.chat_models import ChatModel
from drove.config import DEFAULT_TUI_THEME
from drove.theme import DROVE_THEME


def model_label(model: ChatModel, *, active: bool = False) -> Text:
    loaded = "loaded" if model.loaded else "not loaded"
    if model.loaded is None:
        loaded = "load state unknown"
    size = decimal(model.size_bytes) if model.size_bytes is not None else "size unknown"
    capabilities = ", ".join(model.capabilities) if model.capabilities else "capabilities unknown"
    active_tag = " · ● active" if active else ""
    ctx = f" · {model.context_length:,} ctx" if model.context_length else ""
    return Text(f"{model.id}{active_tag}\n  {loaded} · {size} · {capabilities}{ctx}")


class ModelPicker(ModalScreen[str | None]):
    DEFAULT_CSS = """
    ModelPicker { align: center middle; }
    ModelPicker #model-dialog {
        width: 92%; max-width: 150; height: 80%; max-height: 88%;
        border: round $accent; background: $surface; padding: 0 1;
    }
    ModelPicker #model-title { text-style: bold; color: $accent; }
    ModelPicker #model-search {
        border: none; border-bottom: solid $panel; background: $surface; padding: 0; height: 2;
    }
    ModelPicker #model-options { height: 1fr; border: none; background: $surface; }
    ModelPicker #model-hint { color: $text-muted; text-wrap: nowrap; text-overflow: ellipsis; }
    """
    BINDINGS = [
        Binding("escape,ctrl+c", "cancel", "Cancel", priority=True),
        Binding("up", "previous", "Previous", priority=True),
        Binding("down", "next", "Next", priority=True),
        Binding("enter", "choose", "Choose", priority=True),
        Binding("ctrl+n", "choose_new", "New chat", priority=True, show=False),
    ]

    def __init__(self, models: list[ChatModel], current: str | None = None) -> None:
        super().__init__()
        self._models = models
        self._current = current
        self._visible: list[ChatModel] = []
        self._preferred = current or next((m.id for m in models if m.loaded), None)
        self._switching = current is not None
        self.start_new: bool = False

    def compose(self) -> ComposeResult:
        with Vertical(id="model-dialog"):
            title = (
                "Switch model — continues this conversation"
                if self._switching
                else "Choose a model"
            )
            yield Label(title, id="model-title")
            yield Input(placeholder="Filter models…", id="model-search")
            yield OptionList(id="model-options")
            yield Label(self._hint_text(has_matches=True), id="model-hint")

    def _hint_text(self, *, has_matches: bool) -> str:
        if not has_matches:
            return "No matching models · Esc/Ctrl+C cancel"
        if self._switching:
            return "↑/↓ choose · Enter switch · Ctrl+N switch in new chat · Esc cancel"
        return "↑/↓ choose · Enter select · Esc/Ctrl+C cancel"

    def on_mount(self) -> None:
        self._filter("")
        self.query_one(Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        self._filter(event.value)

    def _filter(self, query: str) -> None:
        options = self.query_one(OptionList)
        highlighted = options.highlighted
        selected = self._preferred
        if highlighted is not None and highlighted < len(self._visible):
            selected = self._visible[highlighted].id
        self._visible = [m for m in self._models if query.casefold() in m.id.casefold()]
        options.clear_options()
        options.add_options(
            Option(model_label(m, active=m.id == self._current)) for m in self._visible
        )
        if self._visible:
            options.highlighted = next(
                (i for i, model in enumerate(self._visible) if model.id == selected), 0
            )
        self.query_one("#model-hint", Label).update(
            self._hint_text(has_matches=bool(self._visible))
        )

    def action_previous(self) -> None:
        self.query_one(OptionList).action_cursor_up()

    def action_next(self) -> None:
        self.query_one(OptionList).action_cursor_down()

    def action_choose(self) -> None:
        index = self.query_one(OptionList).highlighted
        if index is not None and 0 <= index < len(self._visible):
            self.start_new = False
            self.dismiss(self._visible[index].id)

    def action_choose_new(self) -> None:
        if not self._switching:
            self.action_choose()
            return
        index = self.query_one(OptionList).highlighted
        if index is not None and 0 <= index < len(self._visible):
            self.start_new = True
            self.dismiss(self._visible[index].id)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.action_choose()

    def action_cancel(self) -> None:
        self.dismiss(None)


class ModelPickerApp(App[str | None]):
    def __init__(self, models: list[ChatModel], theme: str = DEFAULT_TUI_THEME) -> None:
        super().__init__()
        self._models = models
        self.register_theme(DROVE_THEME)
        self.theme = theme

    def on_mount(self) -> None:
        self.push_screen(ModelPicker(self._models), self.exit)
