"""Part 1: a standard ML-KEM laboratory and a separate simulated DF channel."""
from .oracle import SimulatedDFOracle, synthetic_failure
from .kem_lab import KEM_PARAMETERS, run_roundtrip
from .decoder_lab import SyntheticDecoderOracle

__all__ = ["SimulatedDFOracle", "synthetic_failure", "KEM_PARAMETERS", "run_roundtrip", "SyntheticDecoderOracle"]
