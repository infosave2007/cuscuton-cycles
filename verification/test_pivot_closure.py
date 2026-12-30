"""Offline tests of the conditional photon calibration (no CAMB needed)."""

import json
import math
import sys
import unittest
from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

from likelihood import pivot_closure as pivot  # noqa: E402


class TestPivotClosure(unittest.TestCase):
    def test_analytic_spectrum_and_g_boundary(self):
        amplitude, running = 2.1e-9, -0.0003

        def power(q, shift, depth):
            return 16 * amplitude * math.exp(100 * (shift - 0.007) - (0.02 + 2 * shift) * q + running * q**2 / 2)

        for shift in (0.006, 0.008):
            row = pivot.spectrum(power, 0.98 - 2 * shift, amplitude)
            self.assertAlmostEqual(row["kinetic_exponent_shift_delta"], shift)
            self.assertAlmostEqual(row["modulation_g"], math.exp(-50 * (shift - 0.007)))
            self.assertEqual(row["passes_g"], shift > 0.007)
            self.assertAlmostEqual(row["n_s_at_g_one"], 0.966, delta=1e-6)
            self.assertAlmostEqual(row["running"], running)
            for k, delta in zip(pivot.K, row["gamma_over_power_law_minus_one"]):
                self.assertAlmostEqual(delta, math.expm1(running * math.log(k / pivot.v7.K_PIVOT)**2 / 2))

        def unstable(q, shift, depth):
            return power(q, shift, depth) * (1.01 if depth == pivot.SHALLOW else 1)

        with self.assertRaisesRegex(RuntimeError, "vacuum start"):
            pivot.spectrum(unstable, 0.965, amplitude)

    def test_recorded_photon_spectrum_and_fitted_inputs(self):
        data = json.loads(pivot.OUTPUT.read_text())
        fits = json.loads(pivot.joint.OUTPUT.read_text())
        cycles = json.loads(pivot.closure.OUTPUT.read_text())
        point = json.loads((VERIFICATION_DIR / "vmf_comparison.json").read_text())["points"]["E1_1"]
        self.assertEqual(data["point"], "E1_1")
        self.assertEqual(data["mnu_eV"], 0.06)
        self.assertEqual(data["camb"], fits["camb"])
        self.assertEqual(data["k_inv_Mpc"], list(pivot.K))
        self.assertEqual(data["pivot_inv_Mpc"], 0.05)
        self.assertEqual([r["model"] for r in data["rows"]], ["benchmark", "strong_screening"])
        for row in data["rows"]:
            par, = (p["mixed"]["parameters"] for p in fits["pairs"] if p["point"] == data["point"]
                    and p["mnu_eV"] == data["mnu_eV"] and p["model"] == row["model"])
            self.assertEqual(row["n_s"], par["n_s"])
            self.assertEqual(row["A_gamma"], par["A_gamma_1e9"] * 1e-9)
            self.assertLess(abs(row["n_s_recovered"] - row["n_s"]), 1e-6)
            self.assertLess(abs(row["n_s_half_step"] - row["n_s"]), 1e-4)
            self.assertLess(abs(row["n_s_deep"] - row["n_s"]), 1e-5)
            self.assertLess(abs(row["deep_power_over_main"] - 1), 1e-5)
            self.assertLess(row["max_relative_power_depth_change"], 1e-3)
            self.assertLess(abs(row["shallow_g"] / row["modulation_g"] - 1), 1e-3)
            self.assertTrue(row["passes_g"])
            self.assertLessEqual(row["modulation_g"], 1)
            self.assertLess(row["n_s"], row["n_s_at_g_one"])
            self.assertEqual(len(row["chi_power"]), len(pivot.K))
            self.assertEqual(row["chi_power_at_pivot"], row["chi_power"][pivot.K.index(0.05)])
            self.assertAlmostEqual(row["chi_power_at_pivot"] * (row["modulation_g"] / 4)**2 / row["A_gamma"], 1)
            residual = row["gamma_over_power_law_minus_one"]
            self.assertEqual(len(residual), len(pivot.K))
            self.assertEqual(max(map(abs, residual)), row["max_abs_shape_deviation"])
            self.assertAlmostEqual(residual[0], -0.005, delta=1e-4)
            for k, chi, difference in zip(pivot.K, row["chi_power"], residual):
                expected = row["A_gamma"] * (k / 0.05)**(row["n_s"] - 1)
                self.assertAlmostEqual(chi * (row["modulation_g"] / 4)**2 / expected - 1, difference)
            for profile, start in ((row, -35), (row["control"], -31)):
                self.assertEqual(profile["release_start_ln_a"], start)
                cycle, = (r for r in cycles["rows"] if r["model"] == row["model"]
                          and r["mnu_eV"] == data["mnu_eV"] and r["release_start_ln_a"] == start)
                expected_k = (0.05 * math.exp(cycle["N_today"]) * pivot.v4.M_PL_GEV /
                              (pivot.v7.GEV_IN_INV_MPC * point["E_b_GeV"]**2))
                self.assertAlmostEqual(profile["k_pivot_at_bounce"] / expected_k, 1, places=12)
                self.assertAlmostEqual(profile["dN_total"], cycle["dN_total"], delta=1e-5)
                self.assertLess(abs(profile["phase_error"]), pivot.v4.RETURN_PHASE_TOL)
            self.assertLess(abs(row["control"]["power_over_main"] - 1), 1e-4)
            self.assertLess(abs(row["control"]["n_s"] - row["n_s"]), 1e-4)


if __name__ == "__main__":
    unittest.main()
