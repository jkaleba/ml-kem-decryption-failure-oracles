"""Independent, symmetric noise model for synthetic DF observations.

B=1 means failure; B=0 means success. No ML-KEM key or ciphertext enters
this simulator. The caller supplies synthetic ground truth.
"""
from math import isfinite
from numbers import Integral, Real
from random import Random


def _bit(value: Integral) -> int:
    if not isinstance(value, Integral) or value not in (0, 1):
        raise ValueError("Ground truth must be an integer bit (0 or 1)")
    return int(value)


def synthetic_failure(reference: bytes, decoded: bytes) -> int:
    """Compare two synthetic 32-byte messages, not actual ML-KEM internals."""
    if not isinstance(reference, bytes) or not isinstance(decoded, bytes):
        raise TypeError("Expected bytes")
    if len(reference) != 32 or len(decoded) != 32:
        raise ValueError("Expected two 32-byte synthetic messages")
    return int(reference != decoded)


class SimulatedDFOracle:
    """Memoryless binary symmetric channel with P(Y=B)=accuracy.

    Each call consumes a fresh pseudorandom draw, even at accuracy=1.
    The returned integer is the only observation; truth is not logged.
    A seed controls simulations only, never cryptographic randomness.
    """

    def __init__(self, accuracy: float = 0.95, *, seed: int | None = None):
        if (isinstance(accuracy, bool) or not isinstance(accuracy, Real)
                or not isfinite(accuracy) or not 0.5 <= accuracy <= 1):
            raise ValueError("accuracy must belong to [0.5, 1]")
        self._accuracy = float(accuracy)
        self._rng = Random(seed)
        self._queries = 0

    @property
    def accuracy(self) -> float:
        return self._accuracy

    @property
    def error_rate(self) -> float:
        return 1 - self._accuracy

    @property
    def queries(self) -> int:
        return self._queries

    def observe(self, clean_bit: int) -> int:
        bit = _bit(clean_bit)
        flip = self._rng.random() >= self._accuracy
        self._queries += 1
        return bit ^ int(flip)

    def observe_messages(self, reference: bytes, decoded: bytes) -> int:
        return self.observe(synthetic_failure(reference, decoded))
