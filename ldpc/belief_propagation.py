"""Binary sum-product decoding with one message per Tanner graph edge."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import expit

from .parity_check import as_binary_array


@dataclass
class DecodingResult:
    decoded_bits: np.ndarray
    probabilities: np.ndarray  # Row i contains [P(x_i=0), P(x_i=1)].
    iterations: int
    converged: bool
    unsatisfied_checks: int
    execution_time_ms: float
    decision_history: np.ndarray  # Includes the initial decisions at index zero.


# Keep atanh finite even when every other bit is certain.
_MAX_BIAS = np.nextafter(1.0, 0.0)


def _check_messages(incoming: np.ndarray) -> np.ndarray:
    """Update a batch of checks of the same degree, one check per row."""
    bias = np.tanh(incoming / 2)
    # Prefix and suffix products exclude the recipient without dividing by zero
    # when one or more messages carry no information.
    products = np.ones_like(bias)
    products[:, 1:] = np.cumprod(bias[:, :-1], axis=1)
    products[:, :-1] *= np.cumprod(bias[:, :0:-1], axis=1)[:, ::-1]
    return 2 * np.arctanh(np.clip(products, -_MAX_BIAS, _MAX_BIAS))


class BeliefPropagation:
    """Compile the binary check matrix once and reuse it across independent frames."""

    def __init__(self, H: np.ndarray):
        matrix = as_binary_array(H, ndim=2)
        self._checks, self._bits = np.nonzero(matrix)
        self._rows, self._length = matrix.shape

        # np.nonzero lists each row's edges consecutively. Group by degree to
        # vectorize the check updates without padding to the largest degree.
        degrees = matrix.sum(axis=1)
        starts = np.cumsum(degrees) - degrees
        self._groups = [
            starts[degrees == degree, None] + np.arange(degree)
            for degree in np.unique(degrees) if degree > 0
        ]

    def decode(
        self,
        received: np.ndarray,
        error_probability: float,
        *,
        max_iterations: int = 50,
        tolerance: float = 1e-8,
    ) -> DecodingResult:
        """Decode a word received over a binary symmetric channel."""
        word = as_binary_array(received, ndim=1)
        if not 0 <= error_probability <= 1:
            raise ValueError("Error probability must be between 0 and 1")
        prior = np.where(word == 1, 1 - error_probability, error_probability)
        return self.infer(prior, max_iterations=max_iterations, tolerance=tolerance)

    def infer(
        self,
        prior: np.ndarray,
        *,
        max_iterations: int = 50,
        tolerance: float = 1e-8,
    ) -> DecodingResult:
        """Estimate bit marginals from independent input probabilities P(x_i=1)."""
        start = perf_counter()
        prior = np.asarray(prior, dtype=float)
        if prior.shape != (self._length,) or not np.all((0 <= prior) & (prior <= 1)):
            raise ValueError("Expected one probability in [0, 1] per bit")
        if (isinstance(max_iterations, bool)
                or not isinstance(max_iterations, (int, np.integer))
                or max_iterations < 1):
            raise ValueError("Iteration limit must be a positive integer")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Tolerance must be finite and nonnegative")

        # A positive log-likelihood ratio favors zero. Bound the log inputs
        # symmetrically so exact channel probabilities still give finite LLRs.
        floor = np.finfo(float).eps
        channel = np.log(np.maximum(1 - prior, floor)) - np.log(np.maximum(prior, floor))
        incoming = channel[self._bits]
        messages = np.zeros_like(incoming)
        history = [channel < 0]

        for iteration in range(1, max_iterations + 1):
            updated = np.empty_like(messages)
            for edges in self._groups:
                updated[edges] = _check_messages(incoming[edges])

            posterior = channel + np.bincount(self._bits, weights=updated, minlength=self._length)
            history.append(posterior < 0)
            converged = bool(np.all(np.abs(updated - messages) <= tolerance))
            if converged:
                break

            # Never send a check its own contribution back.
            incoming = posterior[self._bits] - updated
            messages = updated

        decoded = history[-1].astype(int)
        sums = np.bincount(self._checks, weights=decoded[self._bits], minlength=self._rows)
        probabilities = np.column_stack((expit(posterior), expit(-posterior)))
        return DecodingResult(
            decoded_bits=decoded,
            probabilities=probabilities,
            iterations=iteration,
            converged=converged,
            unsatisfied_checks=int(np.count_nonzero(sums % 2)),
            execution_time_ms=(perf_counter() - start) * 1000,
            decision_history=np.asarray(history),
        )
