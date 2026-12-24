import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tensorflow")

import train  # noqa: E402


def test_build_sequences_shapes_and_values():
    notes = ["C4", "E4", "G4", "C4", "E4", "G4", "C4", "E4"]

    vocabulary, X, y = train.build_sequences(notes, sequence_length=3)

    assert vocabulary == ["C4", "E4", "G4"]
    assert X.shape == (5, 3, 1)
    assert y.shape == (5, 3)
    # First window is C4,E4,G4 (indices 0,1,2) scaled by vocab_size - 1 = 2.
    assert X[0, :, 0].tolist() == [0.0, 0.5, 1.0]
    # Its target is the following C4.
    assert int(y[0].argmax()) == 0


def test_build_sequences_covers_every_window():
    notes = [str(i) for i in range(10)]

    _, X, y = train.build_sequences(notes, sequence_length=2)

    assert X.shape[0] == 8
    assert y.shape[0] == 8


def test_input_is_scaled_to_unit_range():
    notes = [str(i) for i in range(10)]

    _, X, _ = train.build_sequences(notes, sequence_length=2)

    assert float(X.max()) <= 1.0
    assert float(X.min()) >= 0.0
