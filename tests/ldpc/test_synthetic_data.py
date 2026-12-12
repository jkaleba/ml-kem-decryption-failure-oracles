import numpy as np
import pytest

from ldpc.parity_check import is_valid_codeword
from ldpc.synthetic_data import (
    generator_matrix,
    make_regular_matrix,
    sample_codeword,
    simulate_bsc,
)


@pytest.mark.parametrize("length", [32, 64, 128, 256])
def test_regular_codes_are_reproducible_and_generate_valid_words(length):
    rng = np.random.default_rng(42)
    H = make_regular_matrix(length, rng)
    np.testing.assert_array_equal(H, make_regular_matrix(length, np.random.default_rng(42)))
    np.testing.assert_array_equal(H.sum(axis=0), 3)
    np.testing.assert_array_equal(H.sum(axis=1), 6)
    G = generator_matrix(H)
    assert G.shape[0] >= length // 2
    np.testing.assert_array_equal((G @ H.T) % 2, 0)
    words = [sample_codeword(G, rng) for _ in range(5)]
    assert all(is_valid_codeword(H, word) for word in words)
    assert any(np.any(word) for word in words)


def test_generator_handles_dependent_rows_and_free_first_column():
    H = np.array([[0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0]])
    original = H.copy()
    G = generator_matrix(H)
    np.testing.assert_array_equal(H, original)
    np.testing.assert_array_equal(G, [[1, 0, 0, 0], [0, 1, 1, 1]])


def test_unconstrained_and_fully_constrained_codes():
    np.testing.assert_array_equal(generator_matrix(np.zeros((1, 3))), np.eye(3))
    G = generator_matrix(np.eye(3))
    assert G.shape == (0, 3)
    np.testing.assert_array_equal(sample_codeword(G, np.random.default_rng(42)), [0, 0, 0])


@pytest.mark.parametrize("length", [0, -8, 33, 32.0])
def test_invalid_regular_code_length(length):
    with pytest.raises(ValueError):
        make_regular_matrix(length, np.random.default_rng(42))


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
