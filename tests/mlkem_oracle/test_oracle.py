import unittest

from examples.oracle_benchmark import calibrate, wilson
from mlkem_oracle.oracle import SimulatedDFOracle, synthetic_failure


class OracleTests(unittest.TestCase):
    def test_perfect_oracle(self):
        oracle = SimulatedDFOracle(1, seed=4)
        for bit in (0, 1) * 50:
            self.assertEqual(oracle.observe(bit), bit)
        self.assertEqual(oracle.queries, 100)
        self.assertEqual(oracle.error_rate, 0)

    def test_reproducibility(self):
        a = SimulatedDFOracle(.8, seed=11)
        b = SimulatedDFOracle(.8, seed=11)
        bits = [0, 1] * 100
        self.assertEqual([a.observe(x) for x in bits], [b.observe(x) for x in bits])

    def test_invalid_accuracy(self):
        for bad in (-1, .49, 1.01, float("nan"), float("inf"), "0.95", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SimulatedDFOracle(bad)

    def test_invalid_bit_does_not_count_or_advance_rng(self):
        oracle = SimulatedDFOracle(.9, seed=13)
        control = SimulatedDFOracle(.9, seed=13)
        for bad in (-1, 2, 1.0, None, "1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                oracle.observe(bad)
        self.assertEqual(oracle.queries, 0)
        self.assertEqual([oracle.observe(1) for _ in range(50)],
                         [control.observe(1) for _ in range(50)])

    def test_synthetic_message_comparison(self):
        reference = bytes(32)
        decoded = bytes(31) + b"\x01"
        oracle = SimulatedDFOracle(1)
        self.assertEqual(synthetic_failure(reference, reference), 0)
        self.assertEqual(synthetic_failure(reference, decoded), 1)
        self.assertEqual(oracle.observe_messages(reference, reference), 0)
        self.assertEqual(oracle.observe_messages(reference, decoded), 1)

    def test_invalid_messages(self):
        with self.assertRaises(ValueError):
            synthetic_failure(bytes(31), bytes(32))
        with self.assertRaises(TypeError):
            synthetic_failure("not bytes", bytes(32))

    def test_both_conditional_error_rates(self):
        for rho in (.5, .8, .9, .95, .99, 1):
            with self.subTest(rho=rho):
                row = calibrate(rho, 10000, 42)
                self.assertEqual(row.queries, 20000)
                self.assertEqual(row.tn + row.fp, 10000)
                self.assertEqual(row.fn + row.tp, 10000)
                self.assertAlmostEqual(row.false_positive_rate, 1-rho, delta=.025)
                self.assertAlmostEqual(row.false_negative_rate, 1-rho, delta=.025)
                self.assertAlmostEqual(row.observed_accuracy, rho, delta=.02)

    def test_statistical_accounting(self):
        row = calibrate(.95, 250, 7)
        self.assertEqual(row.observed_accuracy, (row.tn + row.tp)/row.queries)
        self.assertLessEqual(row.accuracy_ci_low, row.observed_accuracy)
        self.assertGreaterEqual(row.accuracy_ci_high, row.observed_accuracy)
        self.assertEqual(wilson(100, 100)[1], 1)
        self.assertEqual(wilson(0, 100)[0], 0)

    def test_invalid_sample_size(self):
        with self.assertRaises(ValueError):
            calibrate(.95, 0, 42)
