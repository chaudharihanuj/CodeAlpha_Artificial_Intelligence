from pathlib import Path

import paths


def test_all_paths_are_inside_the_repo_root():
    root = Path(__file__).resolve().parents[1]

    assert paths.ROOT == root
    assert paths.DATA_DIR == root / "data"
    assert paths.MODEL_DIR == root / "models"
    assert paths.OUTPUT_DIR == root / "output"


def test_artifact_paths_point_at_expected_files():
    root = Path(__file__).resolve().parents[1]

    assert paths.NOTES_FILE == root / "data" / "notes.pkl"
    assert paths.MODEL_FILE == root / "models" / "music_model.keras"
    assert paths.VOCAB_FILE == root / "models" / "vocabulary.pkl"
    assert paths.GENERATED_NOTES_FILE == root / "output" / "generated_notes.pkl"
    assert paths.GENERATED_MIDI_FILE == root / "output" / "generated_music.mid"
