import numpy as np
import pytest

from ldpc.synthetic_data import simulate_bsc


def test_channel_endpoints_and_input_preservation():
    bits = np.array([1, 0, 1, 0])
    rng = np.random.default_rng(42)
    np.testing.assert_array_equal(simulate_bsc(bits, 0, rng), [1, 0, 1, 0])
    np.testing.assert_array_equal(simulate_bsc(bits, 1, rng), [0, 1, 0, 1])
    np.testing.assert_array_equal(bits, [1, 0, 1, 0])


def test_seeded_noise_is_repeatable_and_close_to_requested_rate():
    bits = np.zeros(10000, dtype=int)
    first = simulate_bsc(bits, 0.1, np.random.default_rng(42))
    second = simulate_bsc(bits, 0.1, np.random.default_rng(42))
    np.testing.assert_array_equal(first, second)
    assert np.mean(first != bits) == pytest.approx(0.1, abs=0.02)


@pytest.mark.parametrize("probability", [-0.1, 1.1, np.nan])
def test_invalid_error_probability(probability):
    with pytest.raises(ValueError):
        simulate_bsc(np.array([1]), probability, np.random.default_rng(42))
