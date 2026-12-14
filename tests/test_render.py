import pytest

torch = pytest.importorskip("torch")

from chatterbox_narrator.cache import LineCache, line_key, line_seed  # noqa: E402
from chatterbox_narrator.narrate import GAP, render  # noqa: E402
from chatterbox_narrator.script import parse_text  # noqa: E402


class FakeModel:
    """Stands in for ChatterboxTTS: returns noise whose shape depends on the text."""

    sr = 100

    def __init__(self):
        self.calls = []

    def generate(self, text, exaggeration, cfg_weight, temperature):
        self.calls.append(text)
        return torch.rand(1, 10 * len(text))


def run(script, cache, model=None, seed=42, voice=""):
    model = model or FakeModel()
    audio, sr = render(parse_text(script), lambda: model, seed=seed, voice_digest=voice, device="cpu",
                       cache=cache, log=lambda *a, **k: None)
    return audio, model


def test_output_length_is_speech_plus_gaps_plus_pauses():
    audio, _ = run("abc\n[pause 2]\nde", LineCache(None))
    sr = FakeModel.sr
    assert audio.shape == (1, 30 + int(GAP * sr) + 2 * sr + 20 + int(GAP * sr))


def test_same_seed_same_audio_without_cache():
    a, _ = run("hello\nworld", LineCache(None))
    b, _ = run("hello\nworld", LineCache(None))
    assert torch.equal(a, b)


def test_rerun_only_renders_changed_lines(tmp_path):
    cache = LineCache(tmp_path)
    first, m1 = run("one\ntwo\nthree", cache)
    assert m1.calls == ["one", "two", "three"]

    again, m2 = run("one\ntwo\nthree", cache)
    assert m2.calls == [] and torch.equal(first, again)

    # Inserting a line and changing another's mood re-renders only those two.
    _, m3 = run("one\nNEW\n[dramatic] two\n[normal] three", cache)
    assert m3.calls == ["NEW", "two"]


def test_cache_is_keyed_by_voice_and_seed(tmp_path):
    cache = LineCache(tmp_path)
    run("line", cache, voice="v1")
    _, m = run("line", cache, voice="v2")
    assert m.calls == ["line"]
    _, m = run("line", cache, voice="v2", seed=7)
    assert m.calls == ["line"]


def test_corrupt_cache_entry_is_rerendered(tmp_path):
    cache = LineCache(tmp_path)
    run("line", cache)
    for f in tmp_path.glob("*.pt"):
        f.write_bytes(b"garbage")
    _, m = run("line", cache)
    assert m.calls == ["line"]


def test_line_seed_depends_on_text_not_position():
    assert line_seed(42, "a") == line_seed(42, "a")
    assert line_seed(42, "a") != line_seed(42, "b")
    assert line_seed(42, "a") != line_seed(43, "a")
    assert 0 <= line_seed(2**31 - 1, "x") < 2**31


def test_line_key_ignores_mood_dict_order():
    assert line_key("t", {"a": 1, "b": 2}, 1, "", "cpu", "x") == line_key("t", {"b": 2, "a": 1}, 1, "", "cpu", "x")
    assert line_key("t", {"a": 1}, 1, "", "cpu", "x") != line_key("t", {"a": 1}, 1, "", "cuda", "x")


def test_fully_cached_run_never_loads_the_model(tmp_path):
    cache = LineCache(tmp_path)
    run("one\n[pause 1]\ntwo", cache)

    def no_model():
        raise AssertionError("model should not be loaded")
    audio, sr = render(parse_text("one\n[pause 1]\ntwo"), no_model, seed=42, voice_digest="",
                       device="cpu", cache=cache, log=lambda *a, **k: None)
    assert sr == FakeModel.sr and audio.shape[1] == 30 + 30 + 2 * int(GAP * sr) + sr


def test_pauses_before_first_line_use_the_right_rate(tmp_path):
    audio, _ = run("[pause 1]\nab", LineCache(None))
    assert audio.shape[1] == FakeModel.sr + 20 + int(GAP * FakeModel.sr)
