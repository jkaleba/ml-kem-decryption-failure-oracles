from dataclasses import replace

import numpy as np
import pytest

from ldpc.metrics import run_experiment


def test_clean_frames_have_no_errors():
    result = run_experiment(32, 0, 10, trials=8)
    assert result.ber_before == result.ber_after == result.frame_error_rate == 0
    assert result.convergence_rate == result.valid_codeword_rate == 1
    assert 0 < result.mean_iterations < 10
    assert result.mean_execution_time_ms >= 0
    assert result.mean_remaining_errors == (0,) * 11


def test_seed_replays_everything_except_timing():
    first = run_experiment(64, 0.05, 20, trials=25, seed=13)
    second = run_experiment(64, 0.05, 20, trials=25, seed=13)
    assert replace(first, mean_execution_time_ms=second.mean_execution_time_ms) == second
    assert 0 < first.ber_before < 0.1
    assert first.ber_after < first.ber_before
    assert first.ber_after <= first.frame_error_rate
    assert first.mean_remaining_errors[0] == pytest.approx(first.ber_before * 64)
    assert first.mean_remaining_errors[-1] == pytest.approx(first.ber_after * 64)


def test_iteration_budgets_share_the_same_trials():
    short = run_experiment(32, 0.1, 5, trials=10)
    long = run_experiment(32, 0.1, 20, trials=10)
    assert short.ber_before == long.ber_before
    assert short.mean_remaining_errors == long.mean_remaining_errors[:6]
    assert short.convergence_rate <= long.convergence_rate


def test_uninformative_channel_has_stable_but_incorrect_decisions():
    result = run_experiment(32, 0.5, 10, trials=20)
    assert result.convergence_rate == result.valid_codeword_rate == 1
    assert result.mean_iterations == 1
    assert result.frame_error_rate > 0.9
    assert result.ber_after == pytest.approx(0.5, abs=0.1)
    np.testing.assert_array_equal(result.mean_remaining_errors, result.ber_after * 32)


@pytest.mark.parametrize("kwargs", [
    {"trials": 0}, {"trials": 1.5}, {"max_iterations": 0}, {"error_probability": -0.5}
])
def test_invalid_experiment_parameters(kwargs):
    parameters = dict(length=32, error_probability=0.1, max_iterations=5)
    with pytest.raises(ValueError):
        run_experiment(**(parameters | kwargs))
