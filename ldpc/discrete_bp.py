"""Discrete sum-product with log-domain messages and incremental observations."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .factor_graph import Factor, FactorGraph


class InconsistentEvidence(ValueError):
    """A local message or belief has no possible state."""


@dataclass(frozen=True)
class InferenceResult:
    marginals: tuple[np.ndarray, ...]
    estimates: np.ndarray
    iterations: int
    converged: bool
    execution_time_ms: float


def marginal_modes(marginals) -> np.ndarray:
    """Choose the first state within 1e-12 of the maximum to break numerical ties."""
    return np.array([(p >= p.max() - 1e-12).argmax() for p in marginals])


def _normalize(log_weights: np.ndarray) -> np.ndarray:
    total = np.logaddexp.reduce(log_weights)
    if not np.isfinite(total):
        raise InconsistentEvidence("Zero probability for all states")
    return log_weights - total


def _variable_messages(prior, neighbors, incoming, outgoing):
    # Exclude each recipient with prefix and suffix sums. Subtracting a
    # recipient from a total would be undefined for hard evidence (-inf).
    prefixes = [prior]
    for edge in neighbors:
        prefixes.append(prefixes[-1] + incoming[edge])
    suffix = np.zeros_like(prior)
    for k in reversed(range(len(neighbors))):
        edge = neighbors[k]
        outgoing[edge] = _normalize(prefixes[k] + suffix)
        suffix += incoming[edge]


def _factor_messages(factor: Factor, messages: list[np.ndarray]):
    axes = tuple(range(len(messages)))
    for target in axes:
        weights = factor.log_weights.copy()
        for k, message in enumerate(messages):
            if k != target:
                shape = [1] * weights.ndim
                shape[k] = len(message)
                weights += message.reshape(shape)
        others = axes[:target] + axes[target + 1:]
        yield _normalize(np.logaddexp.reduce(weights, axis=others))


class DiscreteBP:
    """Keep factor-to-variable messages between calls on one growing graph."""

    def __init__(self, graph: FactorGraph):
        self._graph = graph
        self._incoming = {}

    def infer(self, *, max_iterations: int = 50, tolerance: float = 1e-8) -> InferenceResult:
        """Stop when normalized factor messages stabilize, or at the round cap."""
        start = perf_counter()
        if (isinstance(max_iterations, bool)
                or not isinstance(max_iterations, (int, np.integer))
                or max_iterations < 1):
            raise ValueError("Iteration limit must be a positive integer")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Tolerance must be finite and nonnegative")

        priors = self._graph.log_priors
        factors = self._graph.factors
        neighbors = [[] for _ in priors]
        incoming = self._incoming.copy()
        for a, factor in enumerate(factors):
            for i in factor.scope:
                edge = (a, i)
                neighbors[i].append(edge)
                if edge not in incoming:
                    size = len(priors[i])
                    incoming[edge] = np.full(size, -np.log(size))

        iterations = 0
        converged = not factors
        while not converged and iterations < max_iterations:
            outgoing = {}
            for prior, edges in zip(priors, neighbors):
                _variable_messages(prior, edges, incoming, outgoing)
            updated = {}
            converged = True
            for a, factor in enumerate(factors):
                inputs = [outgoing[a, i] for i in factor.scope]
                for i, message in zip(factor.scope, _factor_messages(factor, inputs)):
                    updated[a, i] = message
                    if converged:
                        previous = incoming[a, i]
                        # Equal -inf entries are unchanged. A change of support
                        # always needs another round, even for a very rare state.
                        changed = message != previous
                        delta = np.abs(message[changed] - previous[changed])
                        converged = bool(np.all(delta <= tolerance))
            incoming = updated
            iterations += 1

        marginals = tuple(
            np.exp(_normalize(sum((incoming[e] for e in edges), prior)))
            for prior, edges in zip(priors, neighbors)
        )
        self._incoming = incoming
        estimates = marginal_modes(marginals)
        return InferenceResult(
            marginals, estimates, iterations, converged, (perf_counter() - start) * 1000
        )
