import os
import unittest

from mlkem_oracle.kem_lab import KEMBackendError, KEM_PARAMETERS, run_roundtrip


class KEMLabTests(unittest.TestCase):
    def test_standard_parameter_sets(self):
        self.assertEqual([p.ciphertext_bytes for p in KEM_PARAMETERS.values()],
                         [768, 1088, 1568])

    def test_unknown_algorithm_rejected(self):
        with self.assertRaises(ValueError):
            run_roundtrip("Kyber512")

    def test_missing_backend(self):
        with self.assertRaises(KEMBackendError):
            run_roundtrip(executable="missing-openssl-for-test")

    def test_honest_key_establishment_all_variants(self):
        executable = os.environ.get("OPENSSL_EXE", "openssl")
        for algorithm, parameters in KEM_PARAMETERS.items():
            with self.subTest(algorithm=algorithm):
                result = run_roundtrip(algorithm, executable=executable)
                self.assertEqual(result.ciphertext_bytes, parameters.ciphertext_bytes)
                self.assertEqual(result.shared_secret_bytes, 32)
                self.assertTrue(result.shared_secrets_match)
