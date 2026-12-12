"""Run with python -m examples.ldpc_demo from the repository root."""

import numpy as np

from ldpc.belief_propagation import BeliefPropagation
from ldpc.parity_check import calculate_syndrome, is_valid_codeword
from ldpc.tanner_graph import build_tanner_graph, plot_tanner_graph


def main() -> None:
    H = np.array([
        [1, 1, 0, 1, 0, 0],
        [0, 1, 1, 0, 1, 0],
        [1, 0, 1, 0, 0, 1],
    ])
    original = np.zeros(H.shape[1], dtype=int)
    received = original.copy()
    received[2] ^= 1

    print("Original:", original)
    print("Received:", received)
    print("Original valid:", is_valid_codeword(H, original))
    print("Received valid:", is_valid_codeword(H, received))
    print("Syndrome:", calculate_syndrome(H, received))

    result = BeliefPropagation(H).decode(received, error_probability=0.05)
    print("Estimated P(bit = 1):", result.probabilities[:, 1].round(4))
    print("Decoded:", result.decoded_bits)
    print("Iterations:", result.iterations)
    print("Messages converged:", result.converged)
    print("Unsatisfied checks:", result.unsatisfied_checks)

    plot_tanner_graph(build_tanner_graph(H))


if __name__ == "__main__":
    main()
