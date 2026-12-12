from itertools import product

import numpy as np
import pytest

from ldpc.belief_propagation import BeliefPropagation


def exact_marginals(H, prior):
    """Enumerate all words independently of the LDPC encoder and decoder."""
    words = np.array(list(product([0, 1], repeat=len(prior))))
    valid = words[np.all((words @ H.T) % 2 == 0, axis=1)]
    weights = np.prod(np.where(valid, prior, 1 - prior), axis=1)
    return np.average(valid, axis=0, weights=weights)


@pytest.mark.parametrize("matrix", [
    [[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]],
    [[1, 1, 0, 0, 0], [0, 1, 1, 1, 0], [0, 0, 0, 1, 1]],
    [[1, 0, 0], [1, 1, 0]],
    [[0, 0]],
])
def test_marginals_match_enumeration_on_forests(matrix):
    H = np.array(matrix)
    decoder = BeliefPropagation(H)
    rng = np.random.default_rng(42)
    for _ in range(10):
        prior = rng.uniform(0.01, 0.99, H.shape[1])
        result = decoder.infer(prior)
        assert result.converged
        np.testing.assert_allclose(result.probabilities.sum(axis=1), 1)
        np.testing.assert_allclose(
            result.probabilities[:, 1], exact_marginals(H, prior), atol=1e-12
        )


def test_even_parity_can_inform_a_bit_with_no_prior_evidence():
    decoder = BeliefPropagation([[1, 1, 1]])
    result = decoder.infer([0.5, 0.8, 0.3])
    assert result.probabilities[0, 1] == pytest.approx(0.8 * 0.7 + 0.2 * 0.3)
    np.testing.assert_allclose(result.probabilities[1:, 1], [0.8, 0.3])


@pytest.mark.parametrize("received, probability", [
    ([1, 1, 1], 0.0),
    ([0, 0, 0], 1.0),
    ([1, 0, 1], 0.1),
])
def test_repetition_code(received, probability):
    decoder = BeliefPropagation([[1, 1, 0], [0, 1, 1]])
    result = decoder.decode(received, probability)
    np.testing.assert_array_equal(result.decoded_bits, [1, 1, 1])
    assert result.unsatisfied_checks == 0
    assert np.isfinite(result.probabilities).all()
    assert result.execution_time_ms >= 0


def test_uniform_observations_do_not_create_confidence():
    result = BeliefPropagation([[1, 1, 1], [0, 1, 1]]).decode([1, 1, 0], 0.5)
    np.testing.assert_array_equal(result.probabilities, 0.5)
    np.testing.assert_array_equal(result.decoded_bits, 0)


@pytest.mark.parametrize("prior", [[0.5], [0, 1.2], [-0.1, 1], [np.nan, 0], [[0, 1]]])
def test_invalid_probabilities(prior):
    with pytest.raises(ValueError):
        BeliefPropagation([[1, 1]]).infer(prior)


@pytest.mark.parametrize("probability", [-0.1, 1.01, np.nan])
def test_invalid_channel(probability):
    with pytest.raises(ValueError):
        BeliefPropagation([[1, 1]]).decode([0, 1], probability)
