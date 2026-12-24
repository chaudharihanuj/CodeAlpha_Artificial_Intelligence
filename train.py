"""Train the LSTM music-generation model on preprocessed notes."""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks
from tensorflow.keras.utils import to_categorical

# Make the repository root importable so sibling modules (``model``) resolve
# regardless of the current working directory or how the script is invoked
# (``python train.py``, ``python /abs/path/train.py``, or ``python -m``).
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import create_model  # noqa: E402
from paths import MODEL_DIR, MODEL_FILE, NOTES_FILE, VOCAB_FILE  # noqa: E402


def build_sequences(notes, sequence_length):
    """Turn a token sequence into ``(vocabulary, X, y)`` training arrays.

    ``X`` holds ``sequence_length`` token indices reshaped to
    ``(samples, sequence_length, 1)`` and scaled to roughly ``[0, 1]``; ``y`` is
    the one-hot encoded next token. The same scaling is applied at inference
    time in :mod:`generate_music`.
    """
    vocabulary = sorted(set(notes))
    note_to_int = {value: i for i, value in enumerate(vocabulary)}

    network_input = []
    network_output = []
    for i in range(len(notes) - sequence_length):
        sequence = notes[i:i + sequence_length]
        target = notes[i + sequence_length]
        network_input.append([note_to_int[n] for n in sequence])
        network_output.append(note_to_int[target])

    X = np.array(network_input, dtype=np.float32)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    X /= max(len(vocabulary) - 1, 1)

    y = to_categorical(network_output, num_classes=len(vocabulary))
    return vocabulary, X, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=NOTES_FILE)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--sequence-length", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.data.exists():
        print("Run preprocess.py first.")
        return

    with args.data.open("rb") as file:
        notes = pickle.load(file)

    if len(notes) <= args.sequence_length:
        print("Not enough notes. Add more MIDI training data.")
        return

    tf.keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)

    vocabulary, X, y = build_sequences(notes, args.sequence_length)
    print(f"Vocabulary: {len(vocabulary)} tokens; training samples: {len(X)}")

    args.model_dir.mkdir(parents=True, exist_ok=True)
    model_file = args.model_dir / MODEL_FILE.name
    vocab_file = args.model_dir / VOCAB_FILE.name

    model = create_model(args.sequence_length, len(vocabulary))

    # Fall back to training loss when the dataset is too small to hold out a
    # validation split.
    validation_split = args.val_split if len(X) >= 10 else 0.0
    monitor = "val_loss" if validation_split else "loss"

    model.fit(
        X, y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=validation_split,
        callbacks=[
            callbacks.EarlyStopping(
                monitor=monitor, patience=5, restore_best_weights=True
            ),
            callbacks.ModelCheckpoint(
                str(model_file), monitor=monitor, save_best_only=True
            ),
        ],
        verbose=1,
    )

    # restore_best_weights means this is the best epoch's model even if the
    # final epoch was worse.
    model.save(str(model_file))

    with vocab_file.open("wb") as file:
        pickle.dump(vocabulary, file)

    print("Training completed!")
    print(f"Model saved to: {model_file}")
    print(f"Vocabulary saved to: {vocab_file}")


if __name__ == "__main__":
    main()
