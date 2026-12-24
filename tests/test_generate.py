import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tensorflow")

import generate_music  # noqa: E402


def test_zero_temperature_is_greedy():
    probabilities = np.array([0.1, 0.7, 0.2])

    index = generate_music.sample_index(
        probabilities, temperature=0.0, rng=np.random.default_rng(0)
    )

    assert index == 1


def test_sampling_is_reproducible_with_a_seed():
    probabilities = np.array([0.2, 0.3, 0.5])

    first = generate_music.sample_index(
        probabilities, 1.0, np.random.default_rng(7)
    )
    second = generate_music.sample_index(
        probabilities, 1.0, np.random.default_rng(7)
    )

    assert first == second


def test_higher_temperature_increases_variety():
    probabilities = np.array([0.9, 0.05, 0.05])

    cold_rng = np.random.default_rng(0)
    cold = {
        generate_music.sample_index(probabilities, 0.2, cold_rng)
        for _ in range(200)
    }
    warm_rng = np.random.default_rng(0)
    warm = {
        generate_music.sample_index(probabilities, 5.0, warm_rng)
        for _ in range(200)
    }

    assert cold == {0}
    assert len(warm) > 1
