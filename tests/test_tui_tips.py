"""Interactive tips count user actions independently of display and rotation."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

from drove.tui import GoChat
from drove.tui.tips import CLIENT_TIPS, TIPS, USES_TO_RETIRE, Tips
from tests.chat_helpers import answer, idle, open_dialog, shutdown_chat, submit, toasts


def make_chat(tmp_path, *, persist=True):
    chat = GoChat(
        "http://localhost:8080",
        "m",
        tmp_path / "sessions",
        tmp_path / "config.toml" if persist else None,
    )
    chat.client_tips = True
    return chat


async def show(chat):
    frame = chat.frame()
    await chat.handle({"Kind": "tip-shown", "Value": frame["TipID"]})
    return frame["Hint"]


def only(*keys):
    return Tips(uses={k: USES_TO_RETIRE for k in TIPS if k not in keys})


def test_each_feature_gets_one_turn_per_round_and_retires_on_its_third_use(monkeypatch):
    # Force the random choice to an edge to exercise wraparound deterministically.
    monkeypatch.setattr("drove.tui.tips.random.choice", lambda choices: choices[-1])
    tips = Tips()
    for _ in range(2):
        shown = []
        for i in range(len(TIPS)):
            tips.advance()
            shown.append(tips.choose(i, snapshots=True, shell=True, client_tips=True))
            tips.shown(tips.offer_id, i)
        assert set(shown) == set(TIPS)
        assert len(set(shown)) == len(TIPS)
        assert shown[0] == list(TIPS)[-1]
        assert tips.record(*TIPS)
    assert all(n == 2 for n in tips.uses.values())
    assert tips.record(*TIPS)
    assert not tips.record(*TIPS)
    assert set(tips.uses.values()) == {3}
    assert tips.choose(999, snapshots=True, shell=True, client_tips=True) is None


async def test_hidden_tip_waits_for_display_before_rotating(tmp_path):
    chat = make_chat(tmp_path, persist=False)
    tips = chat._tips = only("send", "newline")
    first = await show(chat)
    old_id = tips.offer_id
    tips.advance()
    hidden = chat.frame()
    assert hidden["Hint"] != first
    await chat.handle({"Kind": "tip-shown", "Value": old_id})
    assert not tips.deadline and len(tips.seen) == 1
    tips.choose(1e12, snapshots=False, shell=False, client_tips=True)
    assert tips.offer_id == hidden["TipID"]
    assert await show(chat) == hidden["Hint"]
    expires = tips.deadline
    assert expires and len(tips.seen) == 2
    assert await show(chat) == hidden["Hint"]
    assert tips.deadline == expires and len(tips.seen) == 2


async def test_older_client_only_gets_tips_it_can_retire(tmp_path):
    chat = make_chat(tmp_path, persist=False)
    chat.client_tips = False
    chat._tips = only("newline", "palette")
    frame = chat.frame()
    assert not frame["TrackTips"] and not frame["TipID"]
    assert frame["Hint"] == TIPS["newline"] and chat._tips.deadline
    for _ in range(3):
        await chat.handle({"Kind": "newline"})
    assert not chat.frame()["Hint"]


async def test_frames_do_not_rotate_or_learn_and_skip_is_temporary(tmp_path):
    chat = make_chat(tmp_path, persist=False)
    chat._tips = only("send", "newline", "tools", "shell", "diff")
    before = chat._tips.uses.copy()
    rounds = []
    for _ in range(3):
        for _ in range(3):
            hint = await show(chat)
            assert all(chat.frame()["Hint"] == hint for _ in range(10))
            if rounds:
                assert hint != rounds[-1]
            rounds.append(hint)
            await chat.handle({"Kind": "dismiss"})
        assert set(rounds[-3:]) == {TIPS["send"], TIPS["newline"], TIPS["tools"]}
    assert chat._tips.uses == before
    assert not chat.items and not chat.events


async def test_idle_rotation_and_last_tip_skip(tmp_path, monkeypatch):
    chat = make_chat(tmp_path, persist=False)
    chat._tips = only("newline")
    assert await show(chat) == TIPS["newline"]
    await chat.handle({"Kind": "dismiss"})
    assert not chat.frame()["Hint"]
    chat._tips.deadline = 1
    monkeypatch.setattr("drove.tui.app.PULSE_INTERVAL_SECONDS", 0.001)
    timer = asyncio.create_task(chat.tick())
    try:
        await asyncio.wait_for(chat.changed.wait(), 1)
        assert chat.frame()["Hint"] == TIPS["newline"]
        for _ in range(2):
            await chat.handle({"Kind": "newline"})
            assert chat.frame()["Hint"] == TIPS["newline"]
        await chat.handle({"Kind": "newline"})
        assert not chat.frame()["Hint"]
    finally:
        chat.exit()
        await timer


async def test_usage_and_rotation_survive_relaunch_without_changing_config(tmp_path):
    cfg = tmp_path / "config.toml"
    original = '# Keep comments too\nlisten_port = 7001\ntui_completed_hints = ["newline"]\n'
    cfg.write_text(original)
    path = tmp_path / "config.toml.tips.json"
    shown = []
    for count in range(1, 4):
        chat = make_chat(tmp_path)
        shown.append(await show(chat))
        await chat.handle({"Kind": "newline"})
        assert chat._tips.uses == {"newline": count}
        await shutdown_chat(chat)
    assert len(set(shown)) == 3
    assert cfg.read_text() == original
    assert json.loads(path.read_text())["uses"] == {"newline": 3}
    restored = make_chat(tmp_path)
    for _ in TIPS:
        assert await show(restored) != TIPS["newline"]
        await restored.handle({"Kind": "dismiss"})


async def test_two_chats_keep_each_others_counts_and_opt_out(tmp_path):
    a, b = make_chat(tmp_path), make_chat(tmp_path)
    await show(a)
    await show(b)
    for chat in [a, b, a]:
        await chat.handle({"Kind": "newline"})
    await b.handle({"Kind": "tools"})
    assert make_chat(tmp_path)._tips.uses == {"newline": 3, "tools": 1}
    await submit(b, "/tips off")
    await shutdown_chat(a)
    assert make_chat(tmp_path).frame()["Hint"] == ""


async def test_open_chats_share_visible_round_and_skip_retired_features(tmp_path, monkeypatch):
    monkeypatch.setattr("drove.tui.tips.random.choice", lambda choices: choices[0])
    path = tmp_path / "config.toml.tips.json"
    only("send", "newline", "tools", "help").save(path)
    a, b = make_chat(tmp_path), make_chat(tmp_path)
    assert await show(a) == TIPS["send"]
    assert await show(b) == TIPS["newline"]
    for _ in range(3):
        await b.handle({"Kind": "tools"})
    await a.handle({"Kind": "dismiss"})
    assert await show(a) == TIPS["help"]
    await shutdown_chat(a)
    await shutdown_chat(b)
    saved = Tips.load(path)
    assert saved.seen == ["send", "newline", "help"]
    assert saved.uses["tools"] == 3


async def test_tip_off_in_another_chat_stops_rotation_at_next_draw(tmp_path):
    a, b = make_chat(tmp_path), make_chat(tmp_path)
    assert await show(a)
    await submit(b, "/tips off")
    await a.handle({"Kind": "dismiss"})
    assert not a.frame()["Hint"]
    assert not a.frame()["TrackTips"]


async def test_delayed_display_preserves_another_chats_progress(tmp_path, monkeypatch):
    monkeypatch.setattr("drove.tui.tips.random.choice", lambda choices: choices[0])
    path = tmp_path / "config.toml.tips.json"
    only("send", "newline", "tools").save(path)
    a, b = make_chat(tmp_path), make_chat(tmp_path)
    pending = a.frame()
    assert await show(b) == pending["Hint"] == TIPS["send"]
    await b.handle({"Kind": "dismiss"})
    assert await show(b) == TIPS["newline"]
    await a.handle({"Kind": "tip-shown", "Value": pending["TipID"]})
    assert Tips.load(path).seen == ["send", "newline"]
    await a.handle({"Kind": "dismiss"})
    assert await show(a) == TIPS["tools"]
    await b.handle({"Kind": "dismiss"})
    assert await show(b) == TIPS["send"]
    assert Tips.load(path).seen == ["send"]


async def test_late_skip_cannot_hide_a_new_tip(tmp_path):
    chat = make_chat(tmp_path, persist=False)
    chat._tips = only("send", "newline")
    first = await show(chat)
    skip = {"Kind": "dismiss", "ID": chat.frame()["TipID"]}
    await chat.handle(skip)
    second = await show(chat)
    assert second != first
    await chat.handle(skip)
    assert chat.frame()["Hint"] == second


def test_simultaneous_saves_keep_all_counts(tmp_path):
    path = tmp_path / "tips.json"
    gate = Barrier(6, timeout=5)

    def use(feature):
        tips = Tips.load(path)
        tips.record(feature)
        gate.wait()
        tips.save(path, used=(feature,))

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(use, ["send", "newline"] * 3))
    assert Tips.load(path).uses == {"send": 3, "newline": 3}


async def test_legacy_off_restart_and_explicit_opt_out(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('tui_completed_hints = ["send","newline","commands","details","stop"]\n')
    chat = make_chat(tmp_path)
    assert not chat.frame()["Hint"]
    assert (await submit(chat, "/tips"))["Hint"]
    await chat.handle({"Kind": "newline"})
    assert make_chat(tmp_path)._tips.uses == {"newline": 1}
    assert not (await submit(chat, "/tips off"))["TrackTips"]
    restored = make_chat(tmp_path)
    await restored.handle({"Kind": "newline"})
    assert not restored.frame()["Hint"]
    assert (await submit(restored, "/tips"))["Hint"]
    assert make_chat(tmp_path)._tips.uses == {}


async def test_only_accepted_actions_count_and_aliases_count_once(tmp_path):
    chat = make_chat(tmp_path, persist=False)
    for bad in ["", " /bad ", "/plan wrong", "!"]:
        await submit(chat, bad)
    await chat.handle({"Kind": "stop"})
    await chat.handle({"Kind": "history"})
    await chat.handle({"Kind": "tip-use", "Value": "send"})
    assert not chat._tips.uses
    await submit(chat, "/h")
    assert chat._tips.uses == {"commands": 1, "help": 1}
    await chat.handle({"Kind": "command", "Value": "/help"})
    await idle(chat)
    assert chat._tips.uses == {"commands": 1, "help": 2}
    dialog = await open_dialog(chat, "/status", "details")
    assert not chat.frame()["Hint"]
    await answer(chat, dialog, "")
    assert chat._tips.uses["details"] == 1
    for _ in range(2):
        await chat.handle({"Kind": "tools", "Value": "expand"})
    assert chat._tips.uses["tools"] == 1
    assert "send" not in chat._tips.uses


async def test_prompt_queue_and_local_actions_count_even_when_another_tip_is_shown(tmp_path):
    chat = make_chat(tmp_path, persist=False)
    first = await show(chat)
    chat.is_generating = True
    await chat.handle({"Kind": "submit", "Value": "//new"})
    assert chat.frame()["Hint"] != first
    assert chat._tips.uses == {"literal": 1, "queue": 1, "send": 1}
    await chat.handle({"Kind": "takeback"})
    await chat.handle({"Kind": "takeback"})
    assert chat._tips.uses["takeback"] == 1
    chat.is_generating = False
    for feature in CLIENT_TIPS:
        for _ in range(4):
            await chat.handle({"Kind": "tip-use", "Value": feature})
        assert chat._tips.uses[feature] == 3
    assert not chat.frame()["TrackTips"]


async def test_paused_queue_actions_only_count_when_there_is_a_message(tmp_path, monkeypatch):
    chat = make_chat(tmp_path, persist=False)

    async def stream(messages):
        yield {"kind": "content", "chunk": "ok"}

    monkeypatch.setattr(chat, "_stream_chat", stream)
    chat._enqueue("keep")
    chat._enqueue("drop")
    chat._queue_paused = True
    discard = {"Kind": "cancel-queue", "ID": str(chat._queue[-1].id)}
    for _ in range(2):
        await chat.handle(discard)
        await chat.handle({"Kind": "resume"})
        await idle(chat)
    assert chat._tips.uses == {"cancel-queue": 1, "resume": 1}


async def test_malformed_progress_and_save_failure_keep_chat_usable(tmp_path, monkeypatch):
    path = tmp_path / "config.toml.tips.json"
    path.write_text("invalid json")
    chat = make_chat(tmp_path)
    assert chat.frame()["Hint"]

    def fail(*args):
        raise OSError("read-only")

    monkeypatch.setattr("drove.tui.tips.write_text_atomic", fail)
    for _ in range(3):
        await chat.handle({"Kind": "newline"})
    assert chat._tips.uses == {"newline": 3}
    assert len([s for s in toasts(chat.frame()) if "could not be saved" in s]) == 1


async def test_shell_tip_counts_completed_handoffs_only(tmp_path):
    chat = make_chat(tmp_path, persist=False)
    chat.shell.supported = True
    with patch.object(chat.shell, "_handoff", side_effect=TimeoutError):
        frame = await submit(chat, "/shell")
    assert any("handoff failed" in text for text in toasts(frame))
    assert "shell" not in chat._tips.uses
    with patch.object(chat.shell, "_handoff", return_value=0):
        await submit(chat, "/shell")
    await submit(chat, "/shell close")
    assert chat._tips.uses["shell"] == 1


async def test_settings_tips_count_changes_only(tmp_path):
    chat = make_chat(tmp_path, persist=False)
    for command in [
        "/theme drove",
        "/effort off",
        "/thinking on",
        "/thinking fold",
        "/autocompact on",
        "/autocompact 85%",
    ]:
        await submit(chat, command)
    assert chat._tips.uses == {"commands": 3}

    for command in [
        "/theme textual-light",
        "/effort high",
        "/thinking off",
        "/thinking show",
        "/autocompact off",
        "/autocompact 80%",
    ]:
        await submit(chat, command)
        await submit(chat, command)
    assert chat._tips.uses == {
        "commands": 3,
        "theme": 1,
        "effort": 1,
        "thinking": 2,
        "autocompact": 2,
    }


async def test_settings_tips_compare_against_loaded_preferences(tmp_path):
    (tmp_path / "config.toml").write_text(
        'tui_thinking_display = "hide"\ntui_auto_compact_threshold = 0.8\n'
        '[tui_reasoning.m]\neffort = "high"\nthinking = false\n'
    )
    chat = make_chat(tmp_path)
    for command in ["/effort high", "/thinking hide", "/thinking off", "/autocompact 80%"]:
        await submit(chat, command)
    assert chat._tips.uses == {"commands": 3}

    for command in ["/effort off", "/thinking on", "/thinking fold", "/autocompact 85%"]:
        await submit(chat, command)
    assert chat._tips.uses == {"commands": 3, "effort": 1, "thinking": 2, "autocompact": 1}
