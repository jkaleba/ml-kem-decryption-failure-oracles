"""Parity checks over the binary field GF(2)."""

import numpy as np


def as_binary_array(values: np.ndarray, ndim: int) -> np.ndarray:
    """Validate before casting so fractional values cannot silently become bits."""
    array = np.asarray(values)
    if array.ndim != ndim or not array.size:
        raise ValueError(f"Expected a non-empty {ndim}D array")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError("Expected binary values (0 or 1)")
    return array.astype(np.int64, copy=False)


def calculate_syndrome(H: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """Return one bit per check, with 1 marking an unsatisfied row."""
    matrix = as_binary_array(H, ndim=2)
    word = as_binary_array(bits, ndim=1)
    if matrix.shape[1] != word.size:
        raise ValueError("Expected one bit per column of H")
    return (matrix @ word) % 2


def is_valid_codeword(H: np.ndarray, bits: np.ndarray) -> bool:
    """Return whether every parity check is satisfied."""
    return not calculate_syndrome(H, bits).any()
