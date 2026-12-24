"""Generate new music with a trained LSTM model."""

import argparse
import pickle
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

from paths import (
    GENERATED_NOTES_FILE,
    MODEL_FILE,
    NOTES_FILE,
    VOCAB_FILE,
)


def sample_index(probabilities, temperature, rng):
    """Pick the next token index, optionally with temperature sampling.

    ``temperature <= 0`` is greedy (argmax). Higher temperatures flatten the
    distribution and produce more varied, less repetitive output.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)

    if temperature <= 0:
        return int(np.argmax(probabilities))

    logits = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
    logits -= logits.max()
    weights = np.exp(logits)
    probabilities = weights / weights.sum()
    return int(rng.choice(len(probabilities), p=probabilities))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_FILE)
    parser.add_argument("--vocabulary", type=Path, default=VOCAB_FILE)
    parser.add_argument("--data", type=Path, default=NOTES_FILE)
    parser.add_argument("--output", type=Path, default=GENERATED_NOTES_FILE)
    parser.add_argument("--sequence-length", type=int, default=100)
    parser.add_argument("--length", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    required_files = [args.model, args.vocabulary, args.data]
    if not all(path.exists() for path in required_files):
        print("Train the model first by running train.py.")
        return

    model = load_model(str(args.model))

    with args.vocabulary.open("rb") as file:
        vocabulary = pickle.load(file)
    with args.data.open("rb") as file:
        notes = pickle.load(file)

    if not vocabulary:
        print("Vocabulary is empty. Retrain the model.")
        return

    note_to_int = {value: i for i, value in enumerate(vocabulary)}

    # A vocabulary that does not cover the data means the artifacts are out of
    # sync; fail loudly instead of raising a bare KeyError below.
    unknown = [token for token in notes if token not in note_to_int]
    if unknown:
        print(
            f"{len(unknown)} note(s) in {args.data} are missing from the "
            "vocabulary. Re-run preprocess.py and train.py on matching data."
        )
        return

    if len(notes) < args.sequence_length:
        print("Not enough notes to create a starting sequence.")
        return

    rng = np.random.default_rng(args.seed)
    start = int(rng.integers(0, len(notes) - args.sequence_length + 1))
    pattern = [note_to_int[n] for n in notes[start:start + args.sequence_length]]

    generated = []
    for _ in range(args.length):
        x = np.array(pattern, dtype=np.float32)
        x = x.reshape(1, args.sequence_length, 1)
        x /= max(len(vocabulary) - 1, 1)

        prediction = model.predict(x, verbose=0)[0]
        index = sample_index(prediction, args.temperature, rng)

        generated.append(vocabulary[index])
        pattern.append(index)
        pattern = pattern[1:]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        pickle.dump(generated, file)

    print(f"Generated {len(generated)} musical events.")
    print(f"Saved to: {args.output}")
    print("Run midi_player.py to create the MIDI file.")


if __name__ == "__main__":
    main()
