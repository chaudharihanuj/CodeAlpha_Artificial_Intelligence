"""Extract note and chord tokens from MIDI files into ``notes.pkl``."""

import argparse
import pickle
from pathlib import Path

from music21 import chord, converter, note

from paths import DATA_DIR, NOTES_FILE

MIDI_SUFFIXES = {".mid", ".midi"}


def find_midi_files(data_dir):
    """Return every ``.mid``/``.midi`` file under *data_dir*.

    The search is recursive and case-insensitive, so datasets that use ``.MID``
    or nest files in subfolders are still picked up.
    """
    return sorted(
        path
        for path in Path(data_dir).rglob("*")
        if path.is_file() and path.suffix.lower() in MIDI_SUFFIXES
    )


def extract_notes(midi_file):
    """Extract note and chord tokens from a single MIDI file.

    Notes are stored as pitch names (``"C4"``, ``"B-3"``). Chords are stored as
    dot-joined pitch names (``"C4.E4.G4"``) so that octave and voicing survive
    the round trip through :mod:`midi_player`.
    """
    try:
        midi = converter.parse(str(midi_file))
    except Exception as error:  # music21 raises many parser-specific exceptions
        print(f"Could not process {midi_file}: {error}")
        return []

    tokens = []
    # flatten() collects notes from every instrument/part, not just the first.
    for element in midi.flatten().notes:
        if isinstance(element, note.Note):
            tokens.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            tokens.append(".".join(str(p) for p in element.pitches))

    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=NOTES_FILE)
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)

    midi_files = find_midi_files(args.data_dir)
    if not midi_files:
        print(f"No .mid/.midi files found in {args.data_dir}.")
        return

    all_notes = []
    for midi_file in midi_files:
        extracted = extract_notes(midi_file)
        all_notes.extend(extracted)
        print(f"Processed {midi_file}: {len(extracted)} events")

    if not all_notes:
        print("No notes found. Add MIDI files inside the data folder.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        pickle.dump(all_notes, file)

    print(f"Extracted {len(all_notes)} musical events.")
    print(f"Saved notes to {args.output}")


if __name__ == "__main__":
    main()
