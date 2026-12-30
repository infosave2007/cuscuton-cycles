"""Offline checks of the fixed weak-branch calibration, without CAMB or mode solves."""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

from likelihood import e1_prior as prior  # noqa: E402


class TestE1Prior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(prior.OUTPUT.read_text())
        pivot = json.loads(prior.OUTPUT.with_name("pivot_closure.json").read_text())
        cls.anchor, = (r for r in pivot["rows"] if r["model"] == "benchmark")

    def test_photon_normalization_and_moving_edge(self):
        row, data = self.anchor, self.data
        self.assertEqual((data["point"], data["model"], data["mnu_eV"]), ("E1_1", "benchmark", 0.06))
        self.assertEqual(data["release_start_ln_a"], row["release_start_ln_a"])
        self.assertAlmostEqual(data["k_pivot_at_bounce"] / row["k_pivot_at_bounce"], 1, places=12)
        amplitude = row["A_gamma"] * 1e9
        self.assertAlmostEqual(prior.g(row["n_s"], amplitude), row["modulation_g"], delta=1e-4)
        self.assertAlmostEqual(prior.delta(row["n_s"]), row["kinetic_exponent_shift_delta"], delta=2e-6)
        edge = data["n_s_at_g_one"]
        self.assertAlmostEqual(edge, row["n_s_at_g_one"], delta=1e-5)
        self.assertAlmostEqual(prior.g(edge, amplitude), 1, places=9)
        ns = np.array([edge - 1e-4, edge + 1e-4])
        np.testing.assert_array_equal(prior.allowed(ns, amplitude), [True, False])
        g, shift = prior.evaluate(ns, np.array([[amplitude], [4 * amplitude]]))
        np.testing.assert_allclose(g[1], 2 * g[0])
        np.testing.assert_array_equal(shift[1], shift[0])
        self.assertLess(shift[0, 1], shift[0, 0])
        self.assertFalse(prior.allowed(ns, 4 * amplitude).any())

    def test_domain_and_invalid_inputs(self):
        ns = [0.929, 0.991, np.nan, np.inf]
        self.assertTrue(np.isnan(prior.delta(ns)).all())
        self.assertFalse(prior.allowed(ns, 2).any())
        self.assertFalse(prior.allowed(0.96, [-1, 0, np.inf, np.nan]).any())
        self.assertLess(prior.delta(0.99), 0)
        self.assertFalse(prior.allowed(0.99, 0.01))
        with self.assertRaises(ValueError):
            prior._spline(self.data["nodes"][::-1])

    def test_held_out_modes_and_background_controls(self):
        d = self.data
        self.assertEqual(d["n_s_range"], [0.93, 0.99])
        self.assertEqual(d["log_k_over_pivot"], [-1, 0, 1])
        self.assertEqual(len(d["midpoints"]), len(d["nodes"]) - 1)
        self.assertEqual(d["probe_targets"], [0.93, self.anchor["n_s"], d["n_s_at_g_one"], 0.99])
        for n, row in zip(d["probe_targets"], d["probes"]):
            self.assertAlmostEqual(n, row["n_s"], delta=1e-6)
            direct = 4 * math.sqrt(d["A_gamma_1e9"] * 1e-9 / row["power"][1])
            self.assertAlmostEqual(prior.g(n, d["A_gamma_1e9"]) / direct, 1, delta=1e-6)
        self.assertEqual(len(d["background_controls"]), 2)
        spline = prior._spline(d["nodes"])
        checks = [(d["midpoints"] + d["probes"], d["interpolation"]), (d["deep_probes"], d["deep_errors"])]
        for control in d["background_controls"]:
            self.assertAlmostEqual(abs(control["H0"] - d["H0"]), 2)
            self.assertAlmostEqual(abs(control["omega_c_h2"] - d["omega_c_h2"]), 0.003)
            checks.append((control["probes"], control))
        for rows, reference in checks:
            for row in rows:
                low, pivot, high = row["power"]
                self.assertGreater(min(low, pivot, high), 0)
                self.assertAlmostEqual(1 + math.log(high / low) / 2, row["n_s"])
            error = prior._errors(spline, rows)
            for key, value in error.items():
                self.assertAlmostEqual(value, reference[key], delta=1e-11)
            self.assertLess(error["max_relative_g"], 5e-4)
            self.assertLess(error["max_abs_delta"], 1e-5)


if __name__ == "__main__":
    unittest.main()
