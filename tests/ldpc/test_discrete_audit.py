import csv

import networkx as nx
import numpy as np
import pytest

from examples.discrete_audit import graph_history, replay, topology
from examples.discrete_benchmark import mean_interval, summarize
from examples.discrete_scaling import main as scale
from ldpc.discrete_bp import DiscreteBP
from ldpc.discrete_experiment import PRIOR, VARIABLES, _design, add_batch, run_trial
from ldpc.factor_graph import FactorGraph


def test_two_stars_then_cycles():
    history = graph_history(42, 0, 8)
    graph, _ = next(history)
    assert topology(graph) == dict(nodes=10, edges=8, components=2, cycle_rank=0, forest=True)
    view = graph.to_networkx()
    assert sorted(view.degree(n) for n in view) == [1] * 8 + [4, 4]
    assert sorted(map(len, nx.connected_components(view))) == [5, 5]
    for i, (graph, _) in enumerate(history, start=1):
        assert len(graph.factors) == 2 + 2 * i
        assert not topology(graph)["forest"]


@pytest.mark.parametrize("rho", [1.0, 0.95, 0.8])
def test_joint_weights_count_priors_and_raw_bits_once_at_every_prefix(rho):
    rng = np.random.default_rng([42, 40])
    truth = rng.choice(3, VARIABLES, p=PRIOR)
    graph = FactorGraph([PRIOR] * VARIABLES)
    bp = DiscreteBP(graph)
    states = np.indices((3,) * VARIABLES).reshape(VARIABLES, -1)
    raw = PRIOR[states].prod(axis=0)
    for index, batch in enumerate(_design(rng, 8)):
        add_batch(graph, truth, batch, rho)
        bp.infer(max_iterations=3)
        # Reconstruct the raw joint from original predicates and uniforms,
        # independently of add_batch, binary_likelihood and message passing.
        for scope, predicates, draws in batch:
            for predicate, uniform in zip(predicates, draws):
                actual = predicate[tuple(truth[list(scope)])]
                bit = actual if uniform < rho else 1 - actual
                matches = predicate[tuple(states[list(scope)])] == bit
                raw *= np.where(matches, rho, 1 - rho)

        assert len(graph.factors) == 2 * (index + 1)
        joint = np.ones_like(raw)
        for prior, column in zip(graph.log_priors, states):
            joint *= np.exp(prior[column])
        for factor in graph.factors:
            joint *= np.exp(factor.log_weights[tuple(states[list(factor.scope)])])
        np.testing.assert_allclose(joint, raw, atol=0, rtol=1e-12)


def test_resuming_without_observations_only_continues_message_updates():
    graph, _ = list(graph_history(42, 40, 2))[-1]
    # Use soft tables to keep all log messages finite.
    soft = FactorGraph([PRIOR] * VARIABLES)
    for factor in graph.factors:
        soft.add_factor(factor.scope, np.exp(factor.log_weights) + 0.01)
    continued = DiscreteBP(soft)
    continued.infer(max_iterations=3, tolerance=0)
    split = continued.infer(max_iterations=4, tolerance=0)
    full = DiscreteBP(soft).infer(max_iterations=7, tolerance=0)
    np.testing.assert_array_equal(split.marginals, full.marginals)


def test_perfect_observation_cap_is_in_log_messages():
    trace = list(replay(42, 40, 8, 50, 1e-8, extra=0))
    assert len(trace) == 50 and not trace[-1]["converged"]
    assert trace[-1]["incorrect"] == trace[-1]["support_changes"] == 0
    assert trace[-1]["marginal_change"] == trace[-1]["max_probability_change"] == 0
    assert trace[-1]["max_finite_log_change"] > 1e-8


def test_intervals_use_trial_units_and_handle_boundaries():
    assert mean_interval([0, 1]) == (0.5, 0, 1)
    assert mean_interval([1]) == (1, None, None)
    rows = [r for trial in range(3) for r in run_trial(trial, batches=0)]
    for row in summarize(rows):
        assert row["trials"] == 3
        assert row["convergence_rate_lo"] < 1
        assert row["convergence_rate_hi"] == pytest.approx(1)
        assert row["accuracy_lo"] <= row["accuracy"] <= row["accuracy_hi"]


def test_scaling_exports_timed_and_traced_runs_without_enumeration(tmp_path, monkeypatch):
    def forbid_enumeration(*args, **kwargs):
        pytest.fail("The scaling experiment must not enumerate joint states")

    monkeypatch.setattr("ldpc.discrete_experiment._exact_marginals", forbid_enumeration)
    scale(["--sizes", "8", "16", "--trials", "2", "--output", str(tmp_path)])
    with (tmp_path / "scaling.csv").open(encoding="utf-8") as file:
        points = list(csv.DictReader(file))
    assert [int(r["factors"]) for r in points] == [8, 16]
    assert all(float(r["time_ms"]) > 0 and float(r["peak_mib"]) > 0 for r in points)
    assert (tmp_path / "scaling.png").stat().st_size > 0
