"""Model picker state, labels, and Go dialog protocol."""

from drove.chat_models import ChatModel
from drove.model_picker import ModelPicker, model_label
from drove.tui.go_dialogs import DialogAdapter


def _answer(value: str = "", *values: str) -> dict[str, object]:
    return {"ID": "1", "Kind": "answer", "Value": value, "Values": list(values)}


async def test_loaded_model_is_preferred_default_and_selectable() -> None:
    picker = ModelPicker([ChatModel("a"), ChatModel("b", loaded=True), ChatModel("c")])
    adapter = DialogAdapter(picker, "1")
    data = adapter.data
    assert data["Kind"] == "model"
    assert data["Title"] == "Choose a model"
    assert data["Value"] == ""
    assert [row["Selected"] for row in data["Rows"]] == [False, True, False]
    assert await adapter.handle(_answer("c")) == (True, "c")
    assert picker.start_new is False


async def test_unknown_model_id_is_rejected_and_valid_selection_succeeds() -> None:
    picker = ModelPicker([ChatModel("Alpha"), ChatModel("beta")])
    adapter = DialogAdapter(picker, "1")
    assert await adapter.handle(_answer("zzz")) == (False, None)
    assert await adapter.handle(_answer("beta")) == (True, "beta")


async def test_single_row_is_visible_and_can_cancel() -> None:
    picker = ModelPicker([ChatModel("only")])
    adapter = DialogAdapter(picker, "1")
    assert [row["ID"] for row in adapter.data["Rows"]] == ["only"]
    assert await adapter.handle(_answer("")) == (True, None)
    assert await adapter.handle(_answer("only")) == (False, None)


async def test_current_model_preselection_and_start_new() -> None:
    models = [ChatModel(f"model-{i}", loaded=(i == 1)) for i in range(40)]
    picker = ModelPicker(models, current="model-30")
    adapter = DialogAdapter(picker, "1")
    data = adapter.data
    assert "Switch model" in data["Title"]
    assert data["Value"] == "model-30"
    assert len(data["Rows"]) == 40
    assert data["Rows"][30]["Selected"] is True
    assert "· ● active" in data["Rows"][30]["Label"]
    assert data["Rows"][1]["Selected"] is False
    assert await adapter.handle(_answer("model-5", "new")) == (True, "model-5")
    assert picker.start_new is True


def test_labels_render_literal_names_and_unknown_values() -> None:
    label = model_label(ChatModel("[red]literal[/red]"))
    assert isinstance(label, str)
    assert label.startswith("[red]literal[/red]")
    assert "size unknown" in label
    assert "load state unknown" in label
    assert "capabilities unknown" in label
    rich = model_label(
        ChatModel("a", 1000, True, ("text", "vision"), context_length=8192),
        active=True,
    )
    assert "· ● active" in rich
    assert "1.0 kB" in rich and "loaded" in rich and "vision" in rich and "8,192 ctx" in rich
    assert "not loaded" in model_label(ChatModel("b", loaded=False))
