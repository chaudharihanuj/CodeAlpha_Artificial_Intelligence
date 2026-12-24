import pytest

pytest.importorskip("music21")
from music21 import chord, note, stream  # noqa: E402

import preprocess  # noqa: E402


def _write_midi(path):
    score = stream.Score()
    part = stream.Part()
    part.append(note.Note("C4"))
    part.append(note.Note("B-3"))
    part.append(chord.Chord(["D3", "F3", "A3"]))
    score.append(part)
    score.write("midi", fp=str(path))


def test_extract_notes_preserves_octaves(tmp_path):
    midi_path = tmp_path / "sample.mid"
    _write_midi(midi_path)

    tokens = preprocess.extract_notes(midi_path)

    assert tokens == ["C4", "B-3", "D3.F3.A3"]


def test_extract_notes_reads_uppercase_extension(tmp_path):
    midi_path = tmp_path / "sample.MID"
    _write_midi(midi_path)

    assert preprocess.extract_notes(midi_path) == ["C4", "B-3", "D3.F3.A3"]


def test_find_midi_files_is_recursive_and_case_insensitive(tmp_path):
    (tmp_path / "a.mid").write_bytes(b"x")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "b.MIDI").write_bytes(b"x")
    (tmp_path / "c.txt").write_bytes(b"x")

    found = preprocess.find_midi_files(tmp_path)

    assert [p.name for p in found] == ["a.mid", "b.MIDI"]


def test_extract_notes_returns_empty_list_for_bad_file(tmp_path, capsys):
    bad = tmp_path / "broken.mid"
    bad.write_bytes(b"not a midi file")

    assert preprocess.extract_notes(bad) == []
    assert "Could not process" in capsys.readouterr().out
