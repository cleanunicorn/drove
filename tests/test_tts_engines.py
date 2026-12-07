"""drove.workers.tts_runtime.engines contracts without ML dependencies.

The engines themselves need heavyweight runtime packages that only exist in
the TTS worker's uv environment; these tests exercise the pure logic (chunk
splitting, OOM recovery, voice resolution, reference clips, engine factory)
with fakes in their place.
"""

from __future__ import annotations

import sys
import types
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from drove.workers.tts_runtime import engines

# --- torch stub for OOM-recovery tests --------------------------------------


class _FakeOutOfMemoryError(RuntimeError):
    pass


@pytest.fixture
def torch_stub(monkeypatch: pytest.MonkeyPatch):
    """Install a fake torch exposing cuda/mps OOM types and cache clearing."""
    calls: list[str] = []
    cuda_mod = types.SimpleNamespace(
        OutOfMemoryError=_FakeOutOfMemoryError,
        empty_cache=lambda: calls.append("cuda.empty_cache"),
    )
    mps_mod = types.SimpleNamespace(empty_cache=lambda: calls.append("mps.empty_cache"))
    fake = types.SimpleNamespace(cuda=cuda_mod, mps=mps_mod)
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(
        engines, "import_module", lambda name: fake if name == "torch" else import_module(name)
    )
    return SimpleNamespace(module=fake, calls=calls)


class _ChunkEngine:
    """Minimal engine stand-in for _synthesize."""

    def __init__(self, chunk_limit: int) -> None:
        self.chunk_limit = chunk_limit


# --- _hard_split / _units / _pack / split_sentences --------------------------


def test_hard_split_breaks_oversized_words() -> None:
    pieces = engines._hard_split("abcdefghij klm", 4)
    # the oversized word is chopped at the limit; the short one stays whole
    assert pieces == ["abcd", "efgh", "ij", "klm"]


def test_hard_split_respects_limit_and_preserves_text() -> None:
    text = "word " * 500
    pieces = engines._hard_split(text, 100)
    assert all(len(p) <= 100 for p in pieces)
    assert " ".join(pieces).split() == text.split()


def test_hard_split_cjk_without_spaces() -> None:
    text = "字" * 400  # no whitespace at all
    pieces = engines._hard_split(text, 100)
    assert all(len(p) <= 100 for p in pieces)
    assert "".join(pieces) == text


def test_units_prefers_sentence_boundaries() -> None:
    text = "First sentence. Second sentence! Third one?"
    units = engines._units(text, 1000)
    assert units == ["First sentence.", "Second sentence!", "Third one?"]


def test_units_falls_back_to_clause_split() -> None:
    long_clause = ", ".join(f"clause number {i}" for i in range(60))
    sentence = f"Intro, {long_clause}."
    assert len(sentence) > 200
    units = engines._units(sentence, 200)
    assert len(units) > 1
    assert all(len(u) <= 200 for u in units)
    assert units[:2] == ["Intro,", "clause number 0,"]  # split at clause commas
    assert " ".join(units).split() == sentence.split()  # every word survives, in order


def test_pack_joins_greedily() -> None:
    groups = engines._pack(["aaa", "bbb", "ccc"], 7)
    assert groups == ["aaa bbb", "ccc"]
    assert engines._pack([], 10) == []


def test_split_sentences_returns_short_text_whole() -> None:
    assert engines.split_sentences("Hello there.", 1000) == ["Hello there."]


def test_split_sentences_respects_limit_and_keeps_all_words() -> None:
    for text in ("word " * 1000, "字" * 4096, "Hello. " * 600, "a, b; c — d. " * 500):
        chunks = engines.split_sentences(text, 400)
        assert chunks
        assert all(len(chunk) <= 400 for chunk in chunks)
        assert "".join("".join(chunks).split()) == "".join(text.split())


# --- _synthesize OOM recovery -------------------------------------------------


def test_synthesize_passes_through_without_oom(torch_stub) -> None:
    engine = _ChunkEngine(800)
    seen: list[str] = []

    def synth(group: str):
        seen.append(group)
        yield f"audio:{group}"

    out = list(engines._synthesize(engine, "one two three.", synth))
    assert out == ["audio:one two three."]
    assert seen == ["one two three."]
    assert engine.chunk_limit == 800


def test_synthesize_halves_chunk_limit_on_cuda_oom_and_retries(torch_stub) -> None:
    engine = _ChunkEngine(800)
    attempts: list[str] = []

    def synth(group: str):
        attempts.append(group)
        if len(attempts) == 1:
            raise _FakeOutOfMemoryError("CUDA out of memory")
        yield f"audio:{group}"

    # ~1000 chars of sentences: two groups at 800, so text is still pending
    # behind the group that fails
    text = " ".join(f"Sentence number {i} of the paragraph." for i in range(30))
    out = list(engines._synthesize(engine, text, synth))
    assert engine.chunk_limit == 400
    assert torch_stub.calls == ["cuda.empty_cache"]
    assert len(attempts[0]) > 400  # the first group was sized for the old limit
    # everything after the failure (the failed group *and* the rest of the
    # paragraph) is re-split to the smaller limit and synthesized exactly once
    retried = attempts[1:]
    assert len(retried) > 1
    assert all(len(a) <= 400 for a in retried)
    assert " ".join(retried).split() == text.split()
    assert out == [f"audio:{a}" for a in retried]


def test_synthesize_handles_mps_oom(torch_stub) -> None:
    engine = _ChunkEngine(600)
    attempts: list[int] = []

    def synth(group: str):
        attempts.append(len(group))
        if len(attempts) == 1:
            raise RuntimeError("MPS backend out of memory")
        yield group

    list(engines._synthesize(engine, "x " * 400, synth))
    assert engine.chunk_limit == 300
    assert "mps.empty_cache" in torch_stub.calls


def test_synthesize_propagates_non_oom_runtime_error(torch_stub) -> None:
    engine = _ChunkEngine(800)

    def synth(group: str):
        raise RuntimeError("something else entirely")
        yield ""  # pragma: no cover

    with pytest.raises(RuntimeError, match="something else"):
        list(engines._synthesize(engine, "text.", synth))
    assert engine.chunk_limit == 800  # untouched


def test_synthesize_propagates_oom_at_chunk_floor(torch_stub) -> None:
    engine = _ChunkEngine(engines.CHUNK_FLOOR)

    def synth(group: str):
        raise _FakeOutOfMemoryError("CUDA out of memory")
        yield ""  # pragma: no cover

    with pytest.raises(_FakeOutOfMemoryError):
        list(engines._synthesize(engine, "text.", synth))
    assert engine.chunk_limit == engines.CHUNK_FLOOR


# --- _hushed ------------------------------------------------------------------


def test_hushed_swallows_output_on_success(capsys) -> None:
    assert engines._hushed(print, "chatter") is None
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_hushed_replays_output_on_failure(capsys) -> None:
    def boom() -> None:
        print("problem detail", file=sys.stderr)
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        engines._hushed(boom)
    captured = capsys.readouterr()
    assert "problem detail" in captured.err


# --- _quiet --------------------------------------------------------------------


def test_quiet_does_not_raise_without_optional_packages() -> None:
    engines._quiet()  # loguru/transformers absent in dev env: ImportError path


# --- engine_available ------------------------------------------------------------


def test_engine_available_kokoro_always_true() -> None:
    assert engines.engine_available("kokoro") is True


def test_engine_available_detects_missing_optional_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> None:
        return None if name in engines.ENGINE_IMPORTS.values() else object()

    monkeypatch.setattr("importlib.util.find_spec", missing)
    for name in ("qwen", "chatterbox", "fish", "kitten"):
        assert engines.engine_available(name) is False
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    assert engines.engine_available("fish") is True


# --- Kokoro voice resolution -----------------------------------------------------


def _fake_kokoro_module(monkeypatch: pytest.MonkeyPatch, torch_mod):
    """Stub the kokoro import; route 'torch' through the shared fake module."""
    monkeypatch.setattr(engines, "_quiet", lambda: None)
    built: list[dict] = []

    def kp(**kw):
        built.append(kw)
        pipe = SimpleNamespace(**kw)
        pipe.load_single_voice = lambda name: f"voice:{name}"
        return pipe

    class FakeKModel:
        def __init__(self, repo_id, config, model):
            self.configured = (repo_id, config, model)

        def to(self, device):
            return self

        def eval(self):
            return self

    module = SimpleNamespace(KPipeline=kp, KModel=FakeKModel)

    def fake_import(name: str):
        if name == "torch":
            return torch_mod
        return module

    monkeypatch.setattr(engines, "import_module", fake_import)
    return SimpleNamespace(built=built, module=module)


def test_kokoro_plain_voice_is_passed_through_without_model_dir(monkeypatch, torch_stub) -> None:
    fake = _fake_kokoro_module(monkeypatch, torch_stub.module)
    engine = engines.KokoroEngine("af_heart", 1.0, "cpu")
    assert engine.voice == "af_heart"
    assert fake.built[0]["lang_code"] == "a"  # voice prefix picks the language
    assert "model" not in fake.built[0]  # no local model dir -> repo default


def test_kokoro_alias_resolves_to_blend(monkeypatch, torch_stub) -> None:
    fake = _fake_kokoro_module(monkeypatch, torch_stub.module)
    # 'british-male' -> 'bm_george:2,bm_fable:1': a weighted blend, so torch
    # stack/sum/tensor are used. Tiny stand-ins prove the blend path ran.
    t = torch_stub.module

    class FakePacks:
        dtype = "float32"

        def __init__(self, packs):
            self.packs = packs

        def dim(self):
            return 2

        def __mul__(self, other):
            return self

    class FakeWeights:
        def __truediv__(self, other):
            return self

        def reshape(self, *shape):
            return self

    t.stack = lambda packs: FakePacks(list(packs))
    t.tensor = lambda weights, dtype=None: FakeWeights()
    t.sum = lambda packs, w=None, dim=0: "blended"
    engine = engines.KokoroEngine("british-male", 1.0, "cpu")
    assert engine.voice == "blended"
    assert fake.built[0]["lang_code"] == "b"


def test_kokoro_load_voice_requires_downloaded_pack(
    monkeypatch, tmp_path: Path, torch_stub
) -> None:
    _fake_kokoro_module(monkeypatch, torch_stub.module)
    (tmp_path / "kokoro-v1_0.pth").touch()  # constructor requires a checkpoint
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "af_heart.pt").touch()  # the constructor loads the requested voice
    engine = engines.KokoroEngine("af_heart", 1.0, "cpu", model_dir=tmp_path)
    assert engine.voice == f"voice:{voices / 'af_heart.pt'}"  # loaded from the pack
    with pytest.raises(ValueError, match="absent from the downloaded model"):
        engine._load_voice("zz_missing")


def test_kokoro_checkpoint_selection_errors_on_ambiguous_dir(
    monkeypatch, tmp_path: Path, torch_stub
) -> None:
    _fake_kokoro_module(monkeypatch, torch_stub.module)
    (tmp_path / "a.pth").touch()
    (tmp_path / "b.pth").touch()
    with pytest.raises(ValueError, match="Expected a Kokoro"):
        engines.KokoroEngine("af_heart", 1.0, "cpu", model_dir=tmp_path)


def test_kokoro_checkpoint_single_candidate_is_used(
    monkeypatch, tmp_path: Path, torch_stub
) -> None:
    fake = _fake_kokoro_module(monkeypatch, torch_stub.module)
    (tmp_path / "only.pth").touch()
    (tmp_path / "config.json").write_text("{}")
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "af_heart.pt").touch()
    engines.KokoroEngine("af_heart", 1.0, "cpu", model_dir=tmp_path)
    assert fake.built[0]["model"].configured == (
        "hexgrad/Kokoro-82M",
        str(tmp_path / "config.json"),
        str(tmp_path / "only.pth"),
    )


# --- ClonedVoiceMixin.reference_clip ----------------------------------------------


def test_reference_clip_rejects_non_wav_voice() -> None:
    mixin = engines.ClonedVoiceMixin()
    with pytest.raises(SystemExit, match="needs a voice"):
        mixin.reference_clip("/etc/passwd", "cpu")
    with pytest.raises(SystemExit, match="needs a voice"):
        mixin.reference_clip("missing.wav", "cpu")


def test_reference_clip_builds_cache_clip_from_kokoro(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    fake_sf = SimpleNamespace(write=lambda clip, audio, sr: Path(clip).write_bytes(b"RIFF"))
    fake_np = SimpleNamespace(concatenate=lambda arrs: b"audio-bytes")
    monkeypatch.setattr(
        engines, "import_module", lambda name: {"soundfile": fake_sf, "numpy": fake_np}[name]
    )

    class FakeKokoro:
        sr = 24000

        def __init__(self, voice, speed, device):
            self.voice = voice

        def paragraph(self, text):
            yield b"chunk"

    monkeypatch.setattr(engines, "KokoroEngine", FakeKokoro)
    mixin = engines.ClonedVoiceMixin()
    clip = mixin.reference_clip("female", "cpu")
    assert clip == tmp_path / ".cache" / "drove" / "tts" / "reference-female.wav"
    assert clip.read_bytes() == b"RIFF"
    # second call reuses the cached clip
    assert mixin.reference_clip("female", "cpu") == clip


# --- QwenEngine guardrails --------------------------------------------------------


def test_qwen_unknown_speaker_exits(monkeypatch) -> None:
    monkeypatch.setattr(engines, "_quiet", lambda: None)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/sox")
    monkeypatch.setattr(
        engines, "import_module", lambda name: SimpleNamespace(Qwen3TTSModel=object)
    )
    with pytest.raises(SystemExit, match="unknown qwen speaker"):
        engines.QwenEngine("NotASpeaker", 1.0, "cpu")


def test_qwen_missing_sox_exits(monkeypatch) -> None:
    monkeypatch.setattr(engines, "_quiet", lambda: None)
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(SystemExit, match="sox"):
        engines.QwenEngine("Ryan", 1.0, "cpu")


def test_qwen_alias_maps_to_speaker(monkeypatch) -> None:
    monkeypatch.setattr(engines, "_quiet", lambda: None)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/sox")
    captured: dict = {}

    class FakeModel:
        @staticmethod
        def from_pretrained(repo, device_map, dtype):
            captured["repo"] = repo
            model = SimpleNamespace()
            model.generate_custom_voice = lambda **kw: ([object()], 24000)
            return model

    fake_torch = SimpleNamespace(bfloat16="bf16")
    monkeypatch.setattr(
        engines,
        "import_module",
        lambda name: fake_torch if name == "torch" else SimpleNamespace(Qwen3TTSModel=FakeModel),
    )
    engine = engines.QwenEngine("female", 1.0, "cpu", language="German")
    assert engine.voice == "Vivian"  # QWEN_ALIASES
    assert engine.language == "German"
    assert engine.sr == 24000


# --- KittenEngine validation --------------------------------------------------------


def _kitten_factory(monkeypatch, voices=("Bella", "Bruno")):
    model = SimpleNamespace(
        sample_rate=24000, available_voices=list(voices), generate=lambda *a, **k: None
    )
    factory_calls: list = []

    def factory(repo, device):
        factory_calls.append((repo, device))
        return model

    monkeypatch.setattr(engines, "_quiet", lambda: None)
    monkeypatch.setattr(engines, "import_module", lambda name: SimpleNamespace(KittenTTS=factory))
    return model, factory_calls


def test_kitten_unknown_builtin_voice_raises(monkeypatch, tmp_path: Path) -> None:
    _kitten_factory(monkeypatch)
    with pytest.raises(ValueError, match="Unknown KittenTTS built-in voice"):
        engines.KittenEngine("Nobody", 1.0, "cpu", model_dir=tmp_path)


def test_kitten_reference_wav_requires_existing_file(monkeypatch, tmp_path: Path) -> None:
    _kitten_factory(monkeypatch)
    with pytest.raises(ValueError, match="reference WAV does not exist"):
        engines.KittenEngine(str(tmp_path / "gone.wav"), 1.0, "cpu", model_dir=tmp_path)


def test_kitten_reference_wav_requires_transcript(monkeypatch, tmp_path: Path) -> None:
    _kitten_factory(monkeypatch)
    wav = tmp_path / "voice.wav"
    wav.touch()
    with pytest.raises(ValueError, match="companion .txt transcript"):
        engines.KittenEngine(str(wav), 1.0, "cpu", model_dir=tmp_path)
    wav.with_suffix(".txt").write_text("   ")
    with pytest.raises(ValueError, match="companion .txt transcript"):
        engines.KittenEngine(str(wav), 1.0, "cpu", model_dir=tmp_path)


def test_kitten_reference_wav_loads_and_passes_options(monkeypatch, tmp_path: Path) -> None:
    model, factory_calls = _kitten_factory(monkeypatch)
    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"RIFF")
    wav.with_suffix(".txt").write_text("reference words")
    engine = engines.KittenEngine(str(wav), 1.0, "cpu", model_dir=tmp_path)
    assert engine.reference == str(wav.resolve())
    assert engine.reference_text == "reference words"
    assert factory_calls == [(str(tmp_path), "cpu")]
    chunks = list(engine.paragraph("hello"))
    assert chunks == [None]  # generate stub returns None


# --- build_engine ------------------------------------------------------------------


def test_build_engine_defaults_voice_to_male(monkeypatch, tmp_path: Path) -> None:
    seen: dict = {}

    class FakeKitten:
        def __init__(self, voice, speed, device, language=None, model_dir=None):
            seen.update(voice=voice, speed=speed, device=device, language=language)
            self.chunk_limit = 400

    monkeypatch.setattr(engines, "KittenEngine", FakeKitten)
    engine = engines.build_engine("kitten", None, 1.2, "cpu", language="en")
    assert seen == {"voice": "male", "speed": 1.2, "device": "cpu", "language": "en"}
    assert engine.chunk_limit == 400


def test_build_engine_applies_chunk_floor(monkeypatch) -> None:
    class FakeKitten:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(engines, "KittenEngine", FakeKitten)
    engine = engines.build_engine("kitten", "male", 1.0, "cpu", max_chunk_chars=10)
    assert engine.chunk_limit == engines.CHUNK_FLOOR
    engine2 = engines.build_engine("kitten", "male", 1.0, "cpu", max_chunk_chars=None)
    assert not hasattr(engine2, "chunk_limit")  # no cap requested: engine default untouched


# --- _hard_split edge cases ----------------------------------------------------


def test_hard_split_flushes_current_before_oversized_word() -> None:
    # 'ab' fills current; the 5-char word exceeds the limit, so current is
    # flushed before the word is chopped into limit-sized pieces.
    pieces = engines._hard_split("ab abcde", 3)
    assert pieces == ["ab", "abc", "de"]


def test_hard_split_skips_empty_word_after_chopping() -> None:
    # word length exactly a multiple of the limit: after the last chop the
    # remainder is empty and must not become an empty piece.
    pieces = engines._hard_split("abcdef", 3)
    assert pieces == ["abc", "def"]


# --- _quiet with the optional logging packages present --------------------------


def test_quiet_disables_noisy_loggers(monkeypatch: pytest.MonkeyPatch) -> None:
    disabled: list[str] = []
    logger = SimpleNamespace(disable=disabled.append)
    verbosity: list[str] = []

    def fake_import(name: str):
        if name == "loguru":
            return SimpleNamespace(logger=logger)
        if name == "transformers.utils.logging":
            return SimpleNamespace(set_verbosity_error=lambda: verbosity.append("error"))
        raise ImportError(name)

    monkeypatch.setattr(engines, "import_module", fake_import)
    engines._quiet()
    assert disabled == ["kokoro", "misaki", "fish_speech"]
    assert verbosity == ["error"]


# --- KokoroEngine.paragraph -------------------------------------------------------


def test_kokoro_paragraph_converts_tensors(monkeypatch, torch_stub) -> None:
    _fake_kokoro_module(monkeypatch, torch_stub.module)
    engine = engines.KokoroEngine("af_heart", 1.0, "cpu")

    class FakeAudio:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return "array"

    class Pipe:
        def __init__(self):
            self.load_single_voice = lambda name: name

        def __call__(self, text, voice, speed):
            return [(None, None, FakeAudio())]

    engine.pipeline = Pipe()
    assert list(engine.paragraph("hello")) == ["array"]


# --- QwenEngine guardrails and paragraph -------------------------------------------


def test_qwen_missing_package_exits(monkeypatch) -> None:
    monkeypatch.setattr(engines, "_quiet", lambda: None)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/sox")

    def fake_import(name: str):
        raise ImportError(name)

    monkeypatch.setattr(engines, "import_module", fake_import)
    with pytest.raises(SystemExit, match="qwen engine not installed"):
        engines.QwenEngine("Ryan", 1.0, "cpu")


def test_qwen_paragraph_uses_synthesize(monkeypatch, torch_stub) -> None:
    monkeypatch.setattr(engines, "_quiet", lambda: None)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/sox")

    class FakeModel:
        @staticmethod
        def from_pretrained(repo, device_map, dtype):
            model = SimpleNamespace()
            model.generate_custom_voice = lambda **kw: ([object()], 24000)
            return model

    fake_torch = SimpleNamespace(bfloat16="bf16")
    monkeypatch.setattr(
        engines,
        "import_module",
        lambda name: fake_torch if name == "torch" else SimpleNamespace(Qwen3TTSModel=FakeModel),
    )
    engine = engines.QwenEngine("male", 1.0, "cpu")
    engine.model.generate_custom_voice = lambda **kw: (["wav-bytes"], 24000)
    assert list(engine.paragraph("Hello.")) == ["wav-bytes"]


# --- ClonedVoiceMixin: explicit wav path ----------------------------------------------


def test_reference_clip_accepts_existing_wav(tmp_path: Path) -> None:
    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"RIFF")
    mixin = engines.ClonedVoiceMixin()
    assert mixin.reference_clip(str(wav), "cpu") == wav


# --- ChatterboxEngine ------------------------------------------------------------------


def test_chatterbox_missing_package_exits(monkeypatch) -> None:
    monkeypatch.setattr(engines, "_quiet", lambda: None)

    def fake_import(name: str):
        raise ImportError(name)

    monkeypatch.setattr(engines, "import_module", fake_import)
    with pytest.raises(SystemExit, match="chatterbox engine not installed"):
        engines.ChatterboxEngine("male", 1.0, "cpu")


def test_chatterbox_paragraph_uses_synthesize(monkeypatch, torch_stub) -> None:
    engine = engines.ChatterboxEngine.__new__(engines.ChatterboxEngine)
    engine.chunk_limit = 400
    engine.clip = "/fake/clip.wav"

    class FakeWave:
        def squeeze(self, dim):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return "array"

    class FakeModel:
        sr = 24000

        def generate(self, text, audio_prompt_path):
            assert audio_prompt_path == "/fake/clip.wav"
            return FakeWave()

    engine.model = FakeModel()
    monkeypatch.setattr(
        engines,
        "import_module",
        lambda name: torch_stub.module if name == "torch" else object(),
    )
    assert list(engine.paragraph("hello")) == ["array"]


# --- FishEngine --------------------------------------------------------------------------


def test_fish_missing_package_exits(monkeypatch) -> None:
    monkeypatch.setattr(engines, "_quiet", lambda: None)

    def fake_import(name: str):
        raise ImportError(name)

    monkeypatch.setattr(engines, "import_module", fake_import)
    with pytest.raises(SystemExit, match="fish engine not installed"):
        engines.FishEngine("male", 1.0, "cpu")


def test_fish_paragraph_collects_segments(monkeypatch, torch_stub) -> None:
    engine = engines.FishEngine.__new__(engines.FishEngine)
    engine.chunk_limit = 600
    engine.reference = "ref"

    requests: list = []

    class Segment:
        code = "segment"
        audio = (0, "seg-audio")

    class Final:
        code = "final"
        audio = (0, "final-audio")

    class Engine:
        def inference(self, request):
            requests.append(request)
            return [Segment(), Final()]

    engine.engine = Engine()
    schema = SimpleNamespace(
        ServeTTSRequest=lambda **kw: SimpleNamespace(**kw),
    )
    monkeypatch.setattr(
        engines,
        "import_module",
        lambda name: torch_stub.module if name == "torch" else schema,
    )
    assert list(engine.paragraph("hello")) == ["seg-audio"]
    assert requests[0].use_memory_cache == "on"
    assert requests[0].seed == 42


def test_fish_paragraph_raises_on_error_result(monkeypatch, torch_stub) -> None:
    engine = engines.FishEngine.__new__(engines.FishEngine)
    engine.chunk_limit = 600
    engine.reference = "ref"

    class Segment:
        code = "segment"
        audio = (0, "seg-audio")

    class Error:
        code = "error"
        error = RuntimeError("inference failed")
        audio = None

    class Engine:
        def inference(self, request):
            # the engine reports failure as a result, not by raising
            return [Segment(), Error()]

    engine.engine = Engine()
    schema = SimpleNamespace(ServeTTSRequest=lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        engines,
        "import_module",
        lambda name: torch_stub.module if name == "torch" else schema,
    )
    with pytest.raises(RuntimeError, match="inference failed"):
        list(engine.paragraph("hello"))


def test_fish_paragraph_falls_back_to_final_audio(monkeypatch, torch_stub) -> None:
    engine = engines.FishEngine.__new__(engines.FishEngine)
    engine.chunk_limit = 600
    engine.reference = "ref"

    class Final:
        code = "final"
        audio = (0, "only-final")

    class Engine:
        def inference(self, request):
            return [Final()]

    engine.engine = Engine()
    schema = SimpleNamespace(ServeTTSRequest=lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        engines,
        "import_module",
        lambda name: torch_stub.module if name == "torch" else schema,
    )
    assert list(engine.paragraph("hello")) == ["only-final"]
