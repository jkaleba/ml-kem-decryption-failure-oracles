import numpy as np
import pytest

from ldpc.parity_check import calculate_syndrome, is_valid_codeword


H = np.array([
    [1, 1, 0, 1, 0, 0],
    [0, 1, 1, 0, 1, 0],
    [1, 0, 1, 0, 0, 1],
])


def test_nonzero_codeword_satisfies_all_checks():
    word = np.array([1, 1, 0, 0, 1, 1], dtype=bool)
    assert is_valid_codeword(H.astype(bool), word)
    np.testing.assert_array_equal(calculate_syndrome(H, word), [0, 0, 0])


def test_single_error_syndrome_is_the_corresponding_column():
    for j, word in enumerate(np.eye(H.shape[1], dtype=int)):
        assert not is_valid_codeword(H, word)
        np.testing.assert_array_equal(calculate_syndrome(H, word), H[:, j])


@pytest.mark.parametrize("matrix, bits", [
    ([[1, 1]], [1]),
    ([[1, 1]], [[0, 0]]),
    ([[1, 1]], [0, 0.5]),
    ([[1, 2]], [1, 1]),
    ([1, 1], [1, 1]),
    ([[]], []),
])
def test_invalid_inputs(matrix, bits):
    with pytest.raises(ValueError):
        calculate_syndrome(matrix, bits)
