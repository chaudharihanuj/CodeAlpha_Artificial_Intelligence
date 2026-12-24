"""Canonical filesystem locations for the music-generation pipeline.

Every path is anchored to the repository root (the directory that contains this
file) so the scripts behave identically no matter which directory they are
invoked from. Previously each script derived the root from
``Path(__file__).resolve().parents[1]``, which only works when the scripts live
in a subdirectory such as ``src/``; at the repository root it resolved to the
user's home directory and the pipeline could not find its own artifacts.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"

NOTES_FILE = DATA_DIR / "notes.pkl"
MODEL_FILE = MODEL_DIR / "music_model.keras"
VOCAB_FILE = MODEL_DIR / "vocabulary.pkl"
GENERATED_NOTES_FILE = OUTPUT_DIR / "generated_notes.pkl"
GENERATED_MIDI_FILE = OUTPUT_DIR / "generated_music.mid"
