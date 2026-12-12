"""Synthetic binary codes and a binary symmetric channel."""

import numpy as np

from .parity_check import as_binary_array


def make_regular_matrix(length: int, rng: np.random.Generator) -> np.ndarray:
    """Build a random (3, 6)-regular LDPC matrix for a multiple of eight bits."""
    if not isinstance(length, (int, np.integer)) or length < 8 or length % 8:
        raise ValueError("Length must be a positive multiple of eight")

    # Lift a 4-by-8 base graph. Each column group skips one row group.
    # A permutation block gives each bit one edge to that group, without repeats.
    size = length // 8
    H = np.zeros((length // 2, length), dtype=int)
    for col in range(8):
        for row in range(4):
            if row != col % 4:
                H[row * size + rng.permutation(size), col * size + np.arange(size)] = 1
    return H


def generator_matrix(H: np.ndarray) -> np.ndarray:
    """Return a row basis G for the binary null space, so (G @ H.T) % 2 == 0."""
    reduced = as_binary_array(H, ndim=2).copy()
    rows, cols = reduced.shape
    pivots = []
    for col in range(cols):
        rank = len(pivots)
        candidates = np.flatnonzero(reduced[rank:, col])
        if not candidates.size:
            continue
        pivot = rank + candidates[0]
        reduced[[rank, pivot]] = reduced[[pivot, rank]]
        eliminate = reduced[:, col].astype(bool)
        eliminate[rank] = False
        reduced[eliminate] ^= reduced[rank]
        pivots.append(col)
        if len(pivots) == rows:
            break

    # Set each free bit in turn and solve for pivot bits over GF(2).
    free = np.setdiff1d(np.arange(cols), pivots)
    G = np.zeros((len(free), cols), dtype=int)
    G[:, free] = np.eye(len(free), dtype=int)
    G[:, pivots] = reduced[:len(pivots), free].T
    return G


def sample_codeword(G: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Encode uniformly sampled information bits using a binary generator."""
    matrix = np.asarray(G)
    if matrix.ndim == 2 and matrix.shape[0] == 0 and matrix.shape[1] > 0:
        return np.zeros(matrix.shape[1], dtype=int)
    matrix = as_binary_array(matrix, ndim=2)
    message = rng.integers(0, 2, size=matrix.shape[0])
    return (message @ matrix) % 2


def simulate_bsc(
    bits: np.ndarray,
    error_probability: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Independently flip bits using the caller's random generator."""
    word = as_binary_array(bits, ndim=1)
    if not 0 <= error_probability <= 1:
        raise ValueError("Error probability must be between 0 and 1")
    errors = rng.random(word.size) < error_probability
    return word ^ errors
