"""Run with python -m examples.ldpc_demo from the repository root."""

import numpy as np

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

    plot_tanner_graph(build_tanner_graph(H))


if __name__ == "__main__":
    main()
