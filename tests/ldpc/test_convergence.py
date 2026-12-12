import numpy as np
import pytest

from ldpc.belief_propagation import BeliefPropagation


def test_cycle_corrects_one_error_and_records_initial_and_final_decisions():
    decoder = BeliefPropagation([
        [1, 1, 0, 1, 0, 0],
        [0, 1, 1, 0, 1, 0],
        [1, 0, 1, 0, 0, 1],
    ])
    received = [0, 0, 1, 0, 0, 0]
    result = decoder.decode(received, 0.05)
    assert result.converged
    assert 1 < result.iterations < 50
    assert result.decision_history.shape == (result.iterations + 1, 6)
    np.testing.assert_array_equal(result.decision_history[0], received)
    np.testing.assert_array_equal(result.decision_history[-1], result.decoded_bits)
    np.testing.assert_array_equal(result.decoded_bits, 0)


def test_iteration_limit_stops_oscillating_messages():
    decoder = BeliefPropagation([[1, 1], [1, 1]])
    result = decoder.decode([0, 1], 0.1, max_iterations=6)
    assert not result.converged
    assert result.iterations == 6
    assert result.unsatisfied_checks == 2


def test_valid_hard_decision_does_not_stop_probability_updates():
    decoder = BeliefPropagation([[1, 1, 0], [0, 1, 1]])
    early = decoder.decode([0, 0, 0], 0.1, max_iterations=1)
    final = decoder.decode([0, 0, 0], 0.1)
    assert early.unsatisfied_checks == 0
    assert not early.converged
    assert final.converged
    assert final.probabilities[0, 0] > early.probabilities[0, 0]


def test_stable_marginals_can_have_inconsistent_hard_decisions():
    result = BeliefPropagation([[1, 1, 1]]).infer([0.6, 0.6, 0.6])
    assert result.converged
    assert result.unsatisfied_checks == 1


@pytest.mark.parametrize("options", [
    {"max_iterations": 0}, {"max_iterations": 1.5}, {"max_iterations": True},
    {"tolerance": -1}, {"tolerance": np.inf}, {"tolerance": np.nan},
])
def test_invalid_stopping_rules(options):
    with pytest.raises(ValueError):
        BeliefPropagation([[1, 1]]).infer([0.1, 0.9], **options)
