"""Controlled model of the final K-PKE message-decoding step (FIPS 203).

This laboratory models the residual polynomial after cancellation by an
exogenous, independent uniform perturbation. It never uses a key, a real
ciphertext or a key-dependent predicate; the residual distribution is not
the natural ML-KEM error distribution.
"""
from dataclasses import dataclass
from math import expm1, log1p
from numbers import Integral
from random import Random

from .oracle import SimulatedDFOracle, synthetic_failure

Q = 3329
N = 256
MESSAGE_BYTES = N // 8


def _check_amplitude(amplitude: int) -> int:
    if (isinstance(amplitude, bool) or not isinstance(amplitude, Integral)
            or not 0 <= amplitude <= Q // 2):
        raise ValueError(f"amplitude must be an integer in [0, {Q // 2}]")
    return int(amplitude)


def encode_message(message: bytes) -> tuple[int, ...]:
    """Decompress_1(ByteDecode_1(m)); each byte is read least-significant bit first."""
    if not isinstance(message, bytes):
        raise TypeError("Expected bytes")
    if len(message) != MESSAGE_BYTES:
        raise ValueError("Expected a 32-byte synthetic message")
    return tuple(((byte >> j) & 1) * ((Q + 1) // 2)
                 for byte in message for j in range(8))


def _decode_bit(coefficient: int) -> int:
    # Round 2*x/q to nearest integer using integer arithmetic, reduce mod 2.
    return ((2 * (coefficient % Q) + Q // 2) // Q) % 2


def decode_message(coefficients: tuple[int, ...]) -> bytes:
    """ByteEncode_1(Compress_1(w)) on an isolated synthetic polynomial."""
    if len(coefficients) != N:
        raise ValueError("Expected 256 coefficients")
    if any(not isinstance(c, Integral) for c in coefficients):
        raise TypeError("Expected integer coefficients")
    bits = tuple(_decode_bit(int(c)) for c in coefficients)
    return bytes(sum(bits[i+j] << j for j in range(8)) for i in range(0, N, 8))


@dataclass(frozen=True)
class DecoderTrial:
    bit_errors: int
    clean_failure: int


@dataclass(frozen=True)
class DiagnosticTrial:
    bit_errors: int
    clean_failure: int
    observation: int


class SyntheticDecoder:
    """Generate an independent synthetic message and perturb its encoded polynomial."""

    def __init__(self, amplitude: int, *, seed: int | None = None):
        self._amplitude = _check_amplitude(amplitude)
        self._rng = Random(seed)

    @property
    def amplitude(self) -> int:
        return self._amplitude

    def sample(self) -> DecoderTrial:
        reference = self._rng.randbytes(MESSAGE_BYTES)
        encoded = encode_message(reference)
        a = self.amplitude
        perturbed = tuple((coefficient + self._rng.randint(-a, a)) % Q
                          for coefficient in encoded)
        decoded = decode_message(perturbed)
        errors = sum((x ^ y).bit_count() for x, y in zip(reference, decoded))
        return DecoderTrial(errors, synthetic_failure(reference, decoded))


class SyntheticDecoderOracle:
    """Generate a fresh synthetic decoding trial and return its noisy DF bit.

    Two independently seeded pseudorandom streams keep the decoder and
    observation noise separate. query() has no ciphertext/key input.
    Diagnostic sampling is for offline simulator evaluation only.
    """

    def __init__(self, amplitude: int, accuracy: float = .95, *,
                 decoder_seed: int | None = None, oracle_seed: int | None = None):
        self._decoder = SyntheticDecoder(amplitude, seed=decoder_seed)
        self._oracle = SimulatedDFOracle(accuracy, seed=oracle_seed)

    @property
    def accuracy(self) -> float:
        return self._oracle.accuracy

    @property
    def queries(self) -> int:
        return self._oracle.queries

    @property
    def amplitude(self) -> int:
        return self._decoder.amplitude

    def diagnostic_trial(self) -> DiagnosticTrial:
        trial = self._decoder.sample()
        y = self._oracle.observe(trial.clean_failure)
        return DiagnosticTrial(trial.bit_errors, trial.clean_failure, y)

    def query(self) -> int:
        """Return just Y, with B calculated from internal synthetic decoding."""
        return self.diagnostic_trial().observation


def expected_rates(amplitude: int) -> tuple[float, float]:
    """Exact bit/message failure probabilities for this uniform IID toy model.

    Enumerate both equally probable message bits and all perturbations.
    This is not a prediction of the genuine ML-KEM decryption failure rate.
    """
    a = _check_amplitude(amplitude)
    # Independent reference, expressed as the interval of residues decoded to 1.
    first_one = (Q + 3) // 4
    last_one = (3 * Q) // 4
    errors = 0
    for bit, center in ((0, 0), (1, (Q + 1) // 2)):
        for residual in range(-a, a + 1):
            decoded = int(first_one <= (center + residual) % Q <= last_one)
            errors += decoded != bit
    p_bit = errors / (2 * (2 * a + 1))
    p_message = -expm1(N * log1p(-p_bit)) if p_bit else 0.0
    return p_bit, p_message
