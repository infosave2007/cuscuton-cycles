"""Fast checks of the E1 proposal-chain diagnostics, without CLASS."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

from likelihood.e1_diagnostics import diagnostics  # noqa: E402


class TestChainDiagnostics(unittest.TestCase):
    def test_iid(self):
        samples = np.random.default_rng(41).normal(size=(4, 8000, 7))
        result = diagnostics(samples)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["r_hat_max"], max(result["r_hat"]))
        self.assertEqual(result["bulk_ess_min"], min(result["bulk_ess"]))
        self.assertEqual(result["tail_ess_min"], min(result["tail_ess"]))
        for key in ("r_hat", "bulk_ess", "tail_ess"):
            self.assertEqual(len(result[key]), 7)
        np.testing.assert_allclose(result["r_hat"], 1, atol=0.005)
        np.testing.assert_allclose(result["bulk_ess"], 32000, rtol=0.1)
        np.testing.assert_allclose(result["tail_ess"], 32000, rtol=0.1)

    def test_shift_scale_and_drift(self):
        x = np.random.default_rng(42).normal(size=(4, 2000, 3))
        x[0, :, 0] += 2
        x[0, :, 1] *= 8  # Only folding reliably detects this scale mismatch.
        x[:, 1000:, 2] += 2  # Only splitting detects this common drift.
        result = diagnostics(x)
        for value in result["r_hat"]:
            self.assertGreater(value, 1.1)
        self.assertLess(result["bulk_ess"][0], 100)
        self.assertLess(result["tail_ess"][1], 100)

    def test_correlated_chains(self):
        rho = 0.9
        x = np.random.default_rng(43).normal(size=(4, 8000, 1))
        draws = lfilter([1], [1, -rho], x, axis=1)
        result = diagnostics(draws)
        expected = draws.size * (1 - rho) / (1 + rho)
        self.assertAlmostEqual(result["bulk_ess_min"] / expected, 1, delta=0.25)
        self.assertLess(result["tail_ess_min"], draws.size / 4)

    def test_ties_and_odd_length(self):
        x = np.random.default_rng(44).normal(size=(4, 500, 1)).repeat(10, axis=1)
        result = diagnostics(x)
        self.assertEqual(result, diagnostics(np.insert(x, 2500, 100.0, axis=1)))
        for name in ("bulk_ess_min", "tail_ess_min"):
            self.assertAlmostEqual(result[name] / 2000, 1, delta=0.25)

    def test_invalid_draws(self):
        for shape in ((4, 12), (1, 100, 1), (4, 11, 7), (4, 100, 0)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                diagnostics(np.zeros(shape))
        x = np.random.default_rng(45).normal(size=(4, 100, 2))
        for value in (np.nan, np.inf, -np.inf):
            x[0, 0, 1] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                diagnostics(x)
        x[0, :50, 1] = 0
        with self.assertRaisesRegex(ValueError, "Constant"):
            diagnostics(x)
        with self.assertRaisesRegex(ValueError, "R-hat"):
            diagnostics(np.tile([-1, 1], (4, 50))[:, :, None])  # Folded draws are constant.
        x = np.zeros((4, 100, 1))
        x[:, ::50] = 1
        with self.assertRaisesRegex(ValueError, "tail indicator"):
            diagnostics(x)  # The 95th percentile coincides with the minimum.


if __name__ == "__main__":
    unittest.main()
