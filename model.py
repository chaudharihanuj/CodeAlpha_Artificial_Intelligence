"""LSTM architecture for the music-generation model."""

from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential


def create_model(sequence_length, vocabulary_size):
    """Create and compile an LSTM that predicts the next music token.

    Args:
        sequence_length: Number of tokens in each input window.
        vocabulary_size: Number of distinct tokens (softmax output size).
    """
    model = Sequential([
        Input(shape=(sequence_length, 1)),
        LSTM(256, return_sequences=True),
        Dropout(0.3),
        LSTM(128),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(vocabulary_size, activation="softmax"),
    ])

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    return model
