import pytest

from chatterbox_narrator.script import BLANK_PAUSE, MOODS, Pause, Say, ScriptError, parse_text


def says(segs):
    return [s for s in segs if isinstance(s, Say)]


def test_moods_carry_over_until_changed():
    segs = parse_text("[calm] One.\nTwo.\n[dramatic] Three.")
    assert [s.text for s in says(segs)] == ["One.", "Two.", "Three."]
    assert says(segs)[1].mood["exaggeration"] == MOODS["calm"][0]
    assert says(segs)[2].mood["exaggeration"] == MOODS["dramatic"][0]


def test_untagged_first_line_is_normal():
    (s,) = parse_text("Hello.")
    assert s.mood == {"exaggeration": 0.5, "cfg": 0.5, "temperature": 0.8}


def test_pauses_blank_lines_and_comments():
    segs = parse_text("# note\n[pause 1.5]\n\n[pause] then words\n[PAUSE 0]")
    assert segs == [Pause(1.5, 2), Pause(BLANK_PAUSE, 3), Pause(1.0, 4), Say("then words", {"exaggeration": 0.5, "cfg": 0.5, "temperature": 0.8}, 4), Pause(0.0, 5)]
    assert segs[3].line == 4


def test_custom_settings_override_only_what_is_given():
    segs = says(parse_text("[dramatic] a\n[cfg=0.2] b\nc"))
    assert segs[1].mood == {"exaggeration": 0.8, "cfg": 0.2, "temperature": 0.8}
    assert segs[2].mood == segs[1].mood


def test_moods_are_copied_not_shared():
    a, b = says(parse_text("[cfg=0.1] a\n[temperature=0.5] b"))
    assert a.mood["temperature"] == 0.8 and b.mood["cfg"] == 0.1


@pytest.mark.parametrize("script, line, fragment", [
    ("ok\n[angry] no", 2, "unknown tag"),
    ("[pause soon]", 1, "pause length must be a number"),
    ("[pause 1 2]", 1, "use [pause N]"),
    ("[pause 99]", 1, "pause must be"),
    ("[pause1.5]", 1, "unknown tag"),
    ("[volume=2] x", 1, "unknown setting 'volume'"),
    ("[cfg=abc] x", 1, "cfg must be a number"),
    ("[cfg=1.7] x", 1, "cfg must be between"),
    ("[temperature=0] x", 1, "temperature must be between"),
])
def test_errors_name_the_line(script, line, fragment):
    with pytest.raises(ScriptError) as e:
        parse_text(script)
    assert e.value.line == line
    assert fragment in str(e.value)
    assert str(e.value).startswith(f"line {line}:")


def test_examples_parse():
    from pathlib import Path

    for f in Path(__file__).parents[1].joinpath("examples").glob("*.txt"):
        assert says(parse_text(f.read_text())), f.name
