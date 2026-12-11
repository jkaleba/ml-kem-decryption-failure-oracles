"""Synthetic binary symmetric channel for testing binary codes."""

import numpy as np

from .parity_check import as_binary_array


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
