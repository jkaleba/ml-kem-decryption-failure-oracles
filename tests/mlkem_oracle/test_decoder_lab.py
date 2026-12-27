import unittest
from random import Random

from examples.decoder_benchmark import evaluate
from mlkem_oracle.decoder_lab import (
    N, Q, SyntheticDecoder, SyntheticDecoderOracle,
    decode_message, encode_message, expected_rates,
)


class DecoderLabTests(unittest.TestCase):
    def test_roundtrip_and_bit_order(self):
        message = b"\x81\x02" + bytes(range(30))
        encoded = encode_message(message)
        self.assertEqual(len(encoded), N)
        self.assertEqual(encoded[:16], (1665, 0, 0, 0, 0, 0, 0, 1665,
                                        0, 1665, 0, 0, 0, 0, 0, 0))
        self.assertEqual(decode_message(encoded), message)
        for _ in range(5):
            message = Random(_).randbytes(32)
            self.assertEqual(decode_message(encode_message(message)), message)

    def test_exhaustive_rounding_against_interval(self):
        # Exhaust all residues, not just a few selected examples.
        for residue in range(Q):
            expected = 0xff if 833 <= residue <= 2496 else 0
            self.assertEqual(decode_message((residue,) * N), bytes([expected]) * 32)

    def test_modular_invariance(self):
        r = Random(31)
        coefficients = tuple(r.randrange(Q) for _ in range(N))
        shifted = tuple(c + r.randint(-4, 4) * Q for c in coefficients)
        self.assertEqual(decode_message(coefficients), decode_message(shifted))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            encode_message(bytes(31))
        with self.assertRaises(TypeError):
            encode_message("not bytes")
        with self.assertRaises(ValueError):
            decode_message((0,) * 255)
        with self.assertRaises(TypeError):
            decode_message((0.2,) * N)
        for amplitude in (-1, 1665, True, 2.5):
            with self.subTest(amplitude=amplitude), self.assertRaises(ValueError):
                SyntheticDecoder(amplitude)

    def test_zero_and_low_perturbation(self):
        for a in (0, 400, 831):
            decoder = SyntheticDecoder(a, seed=7)
            for _ in range(20):
                sample = decoder.sample()
                self.assertEqual((sample.bit_errors, sample.clean_failure), (0, 0))
            self.assertEqual(expected_rates(a), (0, 0))

    def test_automatic_failure_and_perfect_oracle(self):
        oracle = SyntheticDecoderOracle(1000, 1, decoder_seed=2, oracle_seed=3)
        errors = 0
        for _ in range(30):
            r = oracle.diagnostic_trial()
            self.assertEqual(r.clean_failure, int(r.bit_errors > 0))
            self.assertEqual(r.observation, r.clean_failure)
            errors += r.bit_errors
        self.assertGreater(errors, 0)
        self.assertEqual(oracle.queries, 30)

    def test_query_and_diagnostic_accounting(self):
        first = SyntheticDecoderOracle(834, .95, decoder_seed=4, oracle_seed=11)
        second = SyntheticDecoderOracle(834, .95, decoder_seed=4, oracle_seed=11)
        self.assertEqual([first.query() for _ in range(25)],
                         [second.diagnostic_trial().observation for _ in range(25)])
        self.assertEqual(first.queries, second.queries)

    def test_independent_noise_stream(self):
        first = SyntheticDecoderOracle(834, 1, decoder_seed=5, oracle_seed=6)
        second = SyntheticDecoderOracle(834, .5, decoder_seed=5, oracle_seed=7)
        differences = 0
        for _ in range(80):
            a, b = first.diagnostic_trial(), second.diagnostic_trial()
            self.assertEqual((a.bit_errors, a.clean_failure), (b.bit_errors, b.clean_failure))
            differences += a.observation != b.observation
        self.assertGreater(differences, 10)
        self.assertLess(differences, 70)

    def test_expected_vs_empirical_message_and_bit_error(self):
        for amplitude in (832, 834, 850):
            with self.subTest(amplitude=amplitude):
                row = evaluate(amplitude, .95, 1200, 42, 137)
                self.assertAlmostEqual(row.clean_failure_rate,
                                       row.expected_clean_failure_rate, delta=.06)
                self.assertAlmostEqual(row.bit_error_rate,
                                       row.expected_bit_error_rate, delta=.001)
                self.assertAlmostEqual(row.observed_accuracy, .95, delta=.03)
                self.assertEqual(row.tn + row.fp + row.fn + row.tp, row.queries)
                self.assertEqual(row.clean_failures, row.fn + row.tp)
                self.assertEqual(row.observed_failures, row.fp + row.tp)

    def test_exact_low_noise_and_independent_classification_errors(self):
        row = evaluate(0, .95, 1000, 42, 137)
        self.assertEqual(row.clean_failures, 0)
        self.assertEqual(row.bit_errors, 0)
        self.assertGreater(row.observed_failures, 0)
        self.assertEqual(row.observed_failures, row.fp)
