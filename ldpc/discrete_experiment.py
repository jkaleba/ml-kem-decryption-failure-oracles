"""Controlled ternary experiments with an exhaustive posterior reference."""

from dataclasses import dataclass

import numpy as np
from scipy.special import entr

from .discrete_bp import DiscreteBP, marginal_modes
from .factor_graph import FactorGraph


PRIOR = np.array([0.2, 0.5, 0.3])
VARIABLES = 8
GROUP = 4
INITIAL_BITS = 7
ACCURACIES = (1.0, 0.99, 0.95, 0.9, 0.8)


@dataclass(frozen=True)
class Measurement:
    trial: int
    observation_accuracy: float
    observations: int
    flipped: int
    incorrect: int
    accuracy: float
    entropy_bits: float
    iterations: int
    converged: bool
    execution_time_ms: float
    exact_incorrect: int
    mean_tv: float


def _design(rng, batches, variables=VARIABLES):
    """Draw the entire experiment independently of the truth and BP output."""
    for batch in range(batches + 1):
        order = np.arange(variables) if batch == 0 else rng.permutation(variables)
        bits = INITIAL_BITS if batch == 0 else 1
        tables = []
        for scope in order.reshape(-1, GROUP):
            shape = (bits,) + (len(PRIOR),) * GROUP
            predicates = rng.integers(2, size=shape, dtype=np.int8)
            tables.append((tuple(scope), predicates, rng.random(bits)))
        yield tables


def add_batch(graph, truth, batch, rho):
    """Append one factor per group and return the raw bits for independent scoring."""
    records = []
    for scope, predicates, draws in batch:
        clean = predicates[(slice(None), *truth[list(scope)])]
        noise = draws >= rho
        observed = clean ^ noise
        graph.add_factor(scope, binary_likelihood(predicates, observed, rho))
        records.append((scope, predicates, observed, int(noise.sum())))
    return records


def binary_likelihood(predicates, observed, accuracy):
    """Joint likelihood of conditionally independent noisy bits (§3.1, §3.4.1)."""
    predicates = np.asarray(predicates)
    observed = np.asarray(observed)
    if not 0.5 < accuracy <= 1:
        raise ValueError("Expected observation accuracy in (0.5, 1]")
    if (predicates.ndim < 2 or not predicates.size
            or observed.shape != (len(predicates),)
            or not np.isin(predicates, [0, 1]).all() or not np.isin(observed, [0, 1]).all()):
        raise ValueError("Expected one observed bit per binary table")
    matches = predicates == observed.reshape((-1,) + (1,) * (predicates.ndim - 1))
    return np.prod(np.where(matches, accuracy, 1 - accuracy), axis=0)


def _exact_marginals(states, weights):
    return np.array([
        np.bincount(column, weights=weights, minlength=len(PRIOR)) for column in states
    ]) / weights.sum()


def run_trial(trial: int, seed: int = 42, batches: int = 8,
              max_iterations: int = 50, tolerance: float = 1e-8) -> list[Measurement]:
    """Pair all noise levels using the same truth, scopes, tables and noise draws."""
    if batches < 0:
        raise ValueError("Expected a nonnegative batch count")
    rng = np.random.default_rng([seed, trial])
    truth = rng.choice(len(PRIOR), VARIABLES, p=PRIOR)
    design = list(_design(rng, batches))
    states = np.indices((len(PRIOR),) * VARIABLES).reshape(VARIABLES, -1)
    rows = []
    for rho in ACCURACIES:
        graph = FactorGraph([PRIOR] * VARIABLES)
        decoder = DiscreteBP(graph)
        weights = PRIOR[states].prod(axis=0)
        observations = flipped = 0
        for batch in [[], *design]:
            for scope, predicates, observed, errors in add_batch(graph, truth, batch, rho):
                flipped += errors
                observations += len(observed)

                # Independent reference: score each full assignment one bit
                # at a time, without consulting the graph or its factors.
                coordinates = tuple(states[i] for i in scope)
                for table, bit in zip(predicates, observed):
                    weights *= np.where(table[coordinates] == bit, rho, 1 - rho)
                    weights /= weights.sum()

            result = decoder.infer(max_iterations=max_iterations, tolerance=tolerance)
            exact = _exact_marginals(states, weights)
            incorrect = int(np.count_nonzero(result.estimates != truth))
            rows.append(Measurement(
                trial=trial, observation_accuracy=rho, observations=observations,
                flipped=flipped, incorrect=incorrect, accuracy=1 - incorrect / VARIABLES,
                entropy_bits=float(entr(result.marginals).sum() / (VARIABLES * np.log(2))),
                iterations=result.iterations, converged=result.converged,
                execution_time_ms=result.execution_time_ms,
                exact_incorrect=int(np.count_nonzero(marginal_modes(exact) != truth)),
                mean_tv=float(np.abs(exact - result.marginals).sum() / (2 * VARIABLES)),
            ))
    return rows
