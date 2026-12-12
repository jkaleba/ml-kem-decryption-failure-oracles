"""Reproducible experiments on synthetic binary symmetric channels."""

from dataclasses import dataclass

import numpy as np

from .belief_propagation import BeliefPropagation
from .synthetic_data import (
    generator_matrix,
    make_regular_matrix,
    sample_codeword,
    simulate_bsc,
)


@dataclass(frozen=True)
class ExperimentResult:
    length: int
    information_bits: int
    error_probability: float
    max_iterations: int
    trials: int
    seed: int
    ber_before: float
    ber_after: float
    frame_error_rate: float
    convergence_rate: float
    valid_codeword_rate: float
    mean_iterations: float
    mean_execution_time_ms: float
    mean_remaining_errors: tuple[float, ...]


def run_experiment(
    length: int,
    error_probability: float,
    max_iterations: int,
    trials: int = 100,
    seed: int = 42,
) -> ExperimentResult:
    """Compare sent, received and decoded words for one fixed synthetic code."""
    for name, value in (("trials", trials), ("max_iterations", max_iterations)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not 0 <= error_probability <= 1:
        raise ValueError("Error probability must be between 0 and 1")

    # Use the same code, words and noise draws when varying the iteration limit.
    code_seed, channel_seed = np.random.SeedSequence([seed, length]).spawn(2)
    H = make_regular_matrix(length, np.random.default_rng(code_seed))
    G = generator_matrix(H)
    decoder = BeliefPropagation(H)
    rng = np.random.default_rng(channel_seed)

    errors_by_round = np.zeros(max_iterations + 1, dtype=np.int64)
    channel_errors = frame_errors = converged = valid = iterations = 0
    elapsed_ms = 0.0
    for _ in range(trials):
        sent = sample_codeword(G, rng)
        received = simulate_bsc(sent, error_probability, rng)
        result = decoder.decode(received, error_probability, max_iterations=max_iterations)
        channel_errors += np.count_nonzero(received != sent)
        errors = np.count_nonzero(result.decision_history != sent, axis=1)
        # Keep early finishers in the denominator of every subsequent round.
        errors_by_round[:len(errors)] += errors
        errors_by_round[len(errors):] += errors[-1]
        frame_errors += int(errors[-1] > 0)
        converged += result.converged
        valid += result.unsatisfied_checks == 0
        iterations += result.iterations
        elapsed_ms += result.execution_time_ms

    return ExperimentResult(
        length=length,
        information_bits=G.shape[0],
        error_probability=error_probability,
        max_iterations=max_iterations,
        trials=trials,
        seed=seed,
        ber_before=channel_errors / (length * trials),
        ber_after=int(errors_by_round[-1]) / (length * trials),
        frame_error_rate=frame_errors / trials,
        convergence_rate=converged / trials,
        valid_codeword_rate=valid / trials,
        mean_iterations=iterations / trials,
        mean_execution_time_ms=elapsed_ms / trials,
        mean_remaining_errors=tuple((errors_by_round / trials).tolist()),
    )
