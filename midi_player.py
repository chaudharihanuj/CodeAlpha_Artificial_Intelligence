"""Render generated note tokens to a MIDI file."""

import argparse
import pickle
from pathlib import Path

from music21 import chord, note, pitch, stream
from music21 import tempo as tempo_module

from paths import GENERATED_MIDI_FILE, GENERATED_NOTES_FILE


def build_element(token):
    """Convert a token produced by :mod:`preprocess` into a music21 element.

    Chord tokens are dot-joined pitch names (``"C4.E4.G4"``); every other token
    is a single pitch name (``"C4"``).
    """
    if "." in token:
        pitches = [pitch.Pitch(value) for value in token.split(".")]
        return chord.Chord(pitches)
    return note.Note(token)


def render_notes(generated_notes, tempo=100, duration=0.5):
    """Build a music21 stream from tokens, skipping unparseable ones.

    Returns the stream and the number of tokens that were skipped.
    """
    music = stream.Stream()
    music.append(tempo_module.MetronomeMark(number=tempo))

    offset = 0.0
    skipped = 0
    for token in generated_notes:
        try:
            element = build_element(str(token))
            element.offset = offset
            element.duration.quarterLength = duration
            music.append(element)
            offset += duration
        except Exception as error:  # music21 raises a wide range of parse errors
            skipped += 1
            print(f"Skipping invalid event {token}: {error}")

    return music, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=GENERATED_NOTES_FILE)
    parser.add_argument("--output", type=Path, default=GENERATED_MIDI_FILE)
    parser.add_argument("--tempo", type=int, default=100)
    parser.add_argument("--duration", type=float, default=0.5)
    args = parser.parse_args()

    if not args.input.exists():
        print("Generate music first by running generate_music.py.")
        return

    with args.input.open("rb") as file:
        generated_notes = pickle.load(file)

    music, skipped = render_notes(
        generated_notes, tempo=args.tempo, duration=args.duration
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    music.write("midi", fp=str(args.output))

    print(f"MIDI file saved to: {args.output}")
    if skipped:
        print(f"Skipped {skipped} invalid event(s).")
    print("Open the MIDI file in a compatible music player.")


if __name__ == "__main__":
    main()
