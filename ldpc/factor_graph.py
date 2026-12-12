"""Append-only factor graphs for small finite domains."""

from collections.abc import Iterable
from dataclasses import dataclass

import networkx as nx
import numpy as np


def _log_weights(values) -> np.ndarray:
    weights = np.asarray(values, dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or not weights.any():
        raise ValueError("Expected finite nonnegative weights with positive mass")
    with np.errstate(divide="ignore"):
        logs = np.log(weights)
    logs.setflags(write=False)
    return logs


@dataclass(frozen=True)
class Factor:
    scope: tuple[int, ...]
    log_weights: np.ndarray


class FactorGraph:
    """Variable i has states 0 through len(priors[i])-1, in the supplied order."""

    def __init__(self, priors: Iterable):
        self._priors = []
        for prior in priors:
            logs = _log_weights(prior)
            if logs.ndim != 1:
                raise ValueError("Expected one vector per variable")
            normalized = logs - np.logaddexp.reduce(logs)
            normalized.setflags(write=False)
            self._priors.append(normalized)
        if not self._priors:
            raise ValueError("Expected at least one variable")
        self._factors = []

    @property
    def log_priors(self) -> tuple[np.ndarray, ...]:
        return tuple(self._priors)

    @property
    def factors(self) -> tuple[Factor, ...]:
        return tuple(self._factors)

    def add_factor(self, scope: Iterable[int], likelihood) -> None:
        """Append one observation. Table axis k belongs to variable scope[k]."""
        scope = tuple(scope)
        if not scope or any(
            isinstance(i, bool) or not isinstance(i, (int, np.integer))
            or not 0 <= i < len(self._priors) for i in scope
        ):
            raise ValueError("Expected a nonempty scope of valid variable indices")
        if len(set(scope)) != len(scope):
            raise ValueError("A variable may occur only once in a factor")
        logs = _log_weights(likelihood)
        shape = tuple(len(self._priors[i]) for i in scope)
        if logs.shape != shape:
            raise ValueError(f"Expected likelihood shape {shape}")
        self._factors.append(Factor(scope, logs))

    def to_networkx(self) -> nx.Graph:
        """Return a snapshot compatible with tanner_graph.plot_tanner_graph."""
        graph = nx.Graph()
        for i, prior in enumerate(self._priors):
            graph.add_node(f"x{i + 1}", bipartite=0, prior=np.exp(prior))
        for a, factor in enumerate(self._factors):
            name = f"f{a + 1}"
            graph.add_node(name, bipartite=1, factor=factor)
            for axis, i in enumerate(factor.scope):
                graph.add_edge(name, f"x{i + 1}", axis=axis)
        return graph
