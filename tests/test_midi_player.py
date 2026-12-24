import pytest

pytest.importorskip("music21")
from music21 import chord, note, stream  # noqa: E402

import midi_player  # noqa: E402
import preprocess  # noqa: E402


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("C4", ["C4"]),
        ("F#5", ["F#5"]),
        ("B-3", ["B-3"]),
        ("C4.E4.G4", ["C4", "E4", "G4"]),
        ("D3.F3.A3", ["D3", "F3", "A3"]),
    ],
)
def test_build_element(token, expected):
    element = midi_player.build_element(token)

    assert [str(p) for p in element.pitches] == expected


def test_note_and_chord_tokens_round_trip(tmp_path):
    score = stream.Score()
    part = stream.Part()
    part.append(note.Note("C4"))
    part.append(chord.Chord(["D3", "F3", "A3"]))
    score.append(part)
    midi_path = tmp_path / "in.mid"
    score.write("midi", fp=str(midi_path))

    tokens = preprocess.extract_notes(midi_path)
    rebuilt = [midi_player.build_element(token) for token in tokens]

    assert [str(element.pitches[0]) for element in rebuilt] == ["C4", "D3"]
    assert [str(p) for p in rebuilt[1].pitches] == ["D3", "F3", "A3"]


def test_render_notes_skips_invalid_tokens(capsys):
    music, skipped = midi_player.render_notes(["C4", "not-a-pitch", "E4"])

    assert skipped == 1
    assert len(music.notes) == 2
    assert "Skipping invalid event" in capsys.readouterr().out


def test_render_notes_places_events_sequentially():
    music, skipped = midi_player.render_notes(["C4", "E4"], duration=0.5)

    assert skipped == 0
    assert [str(n.pitch) for n in music.notes] == ["C4", "E4"]
    assert [n.offset for n in music.notes] == [0.0, 0.5]
