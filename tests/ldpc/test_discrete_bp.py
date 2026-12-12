from itertools import product

import networkx as nx
import numpy as np
import pytest

from ldpc.discrete_bp import DiscreteBP, InconsistentEvidence
from ldpc.factor_graph import FactorGraph


def enumerate_marginals(priors, factors):
    """Direct joint probabilities in ordinary arithmetic, independent of BP."""
    marginals = [np.zeros(len(p)) for p in priors]
    for state in product(*(range(len(p)) for p in priors)):
        mass = np.prod([p[x] for p, x in zip(priors, state)])
        for scope, table in factors:
            mass *= table[tuple(state[i] for i in scope)]
        for marginal, x in zip(marginals, state):
            marginal[x] += mass
    return [p / p.sum() for p in marginals]


def test_random_forests_agree_with_enumeration_after_each_addition():
    rng = np.random.default_rng(16)
    for _ in range(10):
        sizes = rng.integers(2, 5, size=6)
        priors = [rng.dirichlet(np.ones(n)) for n in sizes]
        graph = FactorGraph(priors)
        bp = DiscreteBP(graph)
        factors = []
        order = rng.permutation(5)
        for indices in [[2, 0, 1], [3, 2], [4, 3], [0]]:
            scope = order[indices]
            table = rng.random(sizes[scope])
            graph.add_factor(scope, table)
            factors.append((scope, table))
            result = bp.infer()
            assert result.converged
            expected = enumerate_marginals(priors, factors)
            fresh = DiscreteBP(graph).infer()
            for p, q, ref in zip(result.marginals, fresh.marginals, expected):
                np.testing.assert_allclose(p, ref, rtol=0, atol=1e-12)
                np.testing.assert_allclose(p, q, rtol=0, atol=1e-12)
                assert p.sum() == pytest.approx(1)
            assert bp.infer().iterations == 1


def test_graph_preserves_domains_scope_order_and_isolated_variables():
    graph = FactorGraph([[1, 2], [1, 0, 3], [1]])
    result = DiscreteBP(graph).infer()
    assert result.converged and result.iterations == 0
    np.testing.assert_array_equal(result.estimates, [1, 2, 0])
    graph.add_factor([1, 0], np.ones((3, 2)))
    view = graph.to_networkx()
    assert nx.is_bipartite(view)
    assert set(nx.isolates(view)) == {"x3"}
    assert view["f1"]["x2"]["axis"] == 0
    assert view.nodes["f1"]["bipartite"] == 1
    np.testing.assert_allclose(view.nodes["x2"]["prior"], [0.25, 0, 0.75])


def test_opposing_soft_evidence_and_impossible_hard_evidence():
    graph = FactorGraph([[1, 1, 1]])
    bp = DiscreteBP(graph)
    graph.add_factor([0], [0.9, 0.1, 0.1])
    assert bp.infer().estimates[0] == 0
    graph.add_factor([0], [0.1, 0.9, 0.1])
    np.testing.assert_allclose(bp.infer().marginals[0], [9 / 19, 9 / 19, 1 / 19])
    graph.add_factor([0], [1, 0, 0])
    np.testing.assert_array_equal(bp.infer().marginals[0], [1, 0, 0])
    graph.add_factor([0], [0, 1, 0])
    with pytest.raises(InconsistentEvidence):
        bp.infer()


def test_tiny_likelihood_products_and_structural_zeros():
    graph = FactorGraph([[1, 2, 0], [1, 1, 1]])
    graph.add_factor([0, 1], np.eye(3))
    for _ in range(25):
        graph.add_factor([1], [1e-300, 1e-200, 1])
        graph.add_factor([1], [1e-200, 1e-300, 1])
    result = DiscreteBP(graph).infer()
    assert result.converged
    for p in result.marginals:
        np.testing.assert_allclose(p, [1 / 3, 2 / 3, 0], atol=1e-10)


def test_loop_can_converge_without_exact_marginals():
    priors = [[0.75, 0.25], [0.4, 0.6]]
    graph = FactorGraph(priors)
    table = np.array([[0.8, 0.2], [0.2, 0.8]])
    for _ in range(2):
        graph.add_factor([0, 1], table)
    result = DiscreteBP(graph).infer(max_iterations=100)
    assert result.converged
    expected = enumerate_marginals(priors, [([0, 1], table)] * 2)
    assert np.max(np.abs(np.array(result.marginals) - expected)) > 0.01


def test_oscillating_cycle_and_tolerance():
    graph = FactorGraph([[1, 9], [9, 1]])
    for _ in range(2):
        graph.add_factor([0, 1], np.eye(2))
    result = DiscreteBP(graph).infer(max_iterations=6)
    assert not result.converged and result.iterations == 6
    assert DiscreteBP(graph).infer(tolerance=3).iterations == 1


@pytest.mark.parametrize("priors", [[], [[]], [[0, 0]], [[-1, 2]], [[np.nan]], [[[1]]]])
def test_invalid_priors(priors):
    with pytest.raises(ValueError):
        FactorGraph(priors)


@pytest.mark.parametrize("scope,table", [
    ([], 1), ([0, 0], np.ones((2, 2))), ([0], [1]), ([-1], [1, 1]),
    ([1], [1, 1]), ([0], [1, np.inf]), ([0], [0, 0]), ([0], [-1, 1]),
])
def test_invalid_factor(scope, table):
    graph = FactorGraph([[1, 1]])
    with pytest.raises(ValueError):
        graph.add_factor(scope, table)
    assert not graph.factors


@pytest.mark.parametrize("options", [
    {"max_iterations": 0}, {"max_iterations": 1.5}, {"max_iterations": True},
    {"tolerance": -1}, {"tolerance": np.inf}, {"tolerance": np.nan},
])
def test_invalid_stopping_rules(options):
    with pytest.raises(ValueError):
        DiscreteBP(FactorGraph([[1, 1]])).infer(**options)
