import csv
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from matplotlib.image import imread
from scipy.stats import entropy

from examples.discrete_benchmark import main
from ldpc.discrete_bp import DiscreteBP, marginal_modes
from ldpc.discrete_experiment import ACCURACIES, VARIABLES, binary_likelihood, run_trial
from ldpc.factor_graph import FactorGraph


@pytest.mark.parametrize("rho", ACCURACIES)
@pytest.mark.parametrize("predicate", [[0, 1, 0], [1, 0, 0]])
def test_lemma_one_information_from_posterior_entropy(predicate, rho):
    # §3.1, Lemma 1. Check both a balanced and a biased event.
    prior = np.array([0.2, 0.5, 0.3])
    q = prior @ predicate
    r = (1 - rho) + (2 * rho - 1) * q
    conditional = 0
    for bit, probability in enumerate([1 - r, r]):
        likelihood = binary_likelihood([predicate], [bit], rho)
        assert prior @ likelihood == pytest.approx(probability)
        graph = FactorGraph([prior])
        graph.add_factor([0], likelihood)
        posterior = DiscreteBP(graph).infer().marginals[0]
        conditional += probability * entropy(posterior, base=2)
    information = entropy(prior, base=2) - conditional
    assert information == pytest.approx(
        entropy([r, 1 - r], base=2) - entropy([rho, 1 - rho], base=2)
    )


def test_multibit_likelihood_normalizes_over_observations_including_correlated_bits():
    predicates = [[1, 1, 0], [1, 1, 0], [0, 1, 0]]
    likelihoods = [binary_likelihood(predicates, y, 0.8) for y in product([0, 1], repeat=3)]
    np.testing.assert_allclose(np.sum(likelihoods, axis=0), 1)
    np.testing.assert_allclose(likelihoods[-1], [0.8**2 * 0.2, 0.8**3, 0.2**3])


def test_ties_use_the_same_state_despite_roundoff():
    probabilities = np.array([[0, 0.5, 0.5], [0, 0.5 - 1e-16, 0.5 + 1e-16]])
    np.testing.assert_array_equal(marginal_modes(probabilities), [1, 1])


def test_replay_matched_noise_and_exact_initial_groups():
    first = run_trial(28, batches=2)
    second = run_trial(28, batches=2)
    assert len(first) == len(ACCURACIES) * 4
    for row, replay in zip(first, second):
        assert replace(row, execution_time_ms=replay.execution_time_ms) == replay
        assert row.accuracy == 1 - row.incorrect / VARIABLES
        assert 0 <= row.entropy_bits <= np.log2(3)
        assert 0 <= row.mean_tv <= 1
        if row.observations <= 14:
            assert row.converged and row.mean_tv < 1e-12
            assert row.incorrect == row.exact_incorrect
    for n in [0, 14, 16, 18]:
        flips = [r.flipped for r in first if r.observations == n]
        assert flips[0] == 0 and flips == sorted(flips)


def test_benchmark_includes_capped_trials_and_exports_plots(tmp_path):
    main(["--trials", "2", "--batches", "1", "--max-iterations", "1",
          "--output", str(tmp_path)])
    with (tmp_path / "summary.csv").open(encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    with (tmp_path / "trials.csv").open(encoding="utf-8") as file:
        trials = list(csv.DictReader(file))
    assert len(trials) == 2 * len(summary) == 30
    for row in summary:
        assert float(row["accuracy"]) == pytest.approx(1 - float(row["mean_incorrect"]) / 8)
        if row["observations"] == "14":
            assert float(row["convergence_rate"]) == 0
            assert float(row["mean_iterations"]) == 1
    for name in ("convergence", "estimates"):
        image = imread(tmp_path / f"{name}.png")
        assert image.ndim == 3 and image.min() < image.max()
