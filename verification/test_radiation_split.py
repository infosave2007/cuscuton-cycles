"""Superhorizon modulation checks, without recomputing the short-wave spectra."""

import json
import math
import sys
import unittest
from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import radiation_split as split  # noqa: E402
import research_lqc_cuscuton_v4_hot_big_bang as v4  # noqa: E402
import research_lqc_cuscuton_v7_origin_structure as v7  # noqa: E402


class TestRadiationSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Rebuild the E1_1 initial conditions using the archived V4 fit.
        point = json.loads((VERIFICATION_DIR / "vmf_comparison.json").read_text())["points"]["E1_1"]
        params = {key: point[key] for key in ("V_DE", "f_mat", "c_gam_r")}
        charge = point["charge_injected_each_bounce"]
        cycles = v4.simulate_hbb_cycles(**params, E_b_ref_GeV=point["E_b_GeV"], quanta_per_bounce=charge, n_cycles=3)
        previous, row = cycles["cycles"][-2:]
        k0 = math.exp(row["N_today"]) * math.sqrt(row["x_today"] * (1 - row["x_today"]) / 3)
        cls.ref = {"params": params, "rho_r0": charge, "phi": previous["phi_bounce_mod_P"],
                   "x_s": row["x_s"], "k0": k0, "E_b_GeV": point["E_b_GeV"]}
        cls.result = split.compare(cls.ref)

    def test_fixed_quanta_and_weak_reheating(self):
        r = self.result
        self.assertLess(r["k_over_aH"], 1e-10)
        self.assertAlmostEqual(r["quanta_fraction"], 0.002423369, delta=1e-8)
        self.assertAlmostEqual(r["zeta_thermal"], 0.25, delta=1e-6)
        self.assertAlmostEqual(r["zeta_m"], 0.25, delta=1e-6)
        self.assertAlmostEqual(r["zeta_Q"], 0, delta=1e-10)
        self.assertAlmostEqual(r["S_Q_thermal"], -0.75, delta=1e-6)
        self.assertLess(abs(r["S_m_thermal"]), 1e-6)
        self.assertLess(r["S_total_radiation_m"], -0.001)
        self.assertAlmostEqual(r["zeta_total_radiation"], r["expected_zeta_total_radiation"], delta=1e-6)

    def test_recombines_to_unsplit_v7(self):
        r, ref = self.result, self.ref
        model = v7.ModulatedCycle(ref["k0"], ref["x_s"], params=ref["params"])
        samples = {"radiation": r["N"]}
        model.cycle(model.start(ref["phi"], ref["rho_r0"]), stop_N=31.0, samples=samples)
        original = samples["radiation"]["entropy"][1]
        self.assertLess(r["max_additivity_error"], 1e-8)
        self.assertAlmostEqual(original, r["S_total_radiation_m"], delta=1e-9)
        self.assertAlmostEqual(original, r["quanta_fraction"] * r["S_Q_thermal"] - r["S_m_thermal"], delta=1e-9)

    def test_independent_response_of_thermal_and_matter_charges(self):
        # Separate-universe check at fixed N. Differentiate the two final
        # comoving charges, not the total expansion at a mixed-fluid epoch.
        def log_charges(shift):
            bg = v7.Background(self.ref, shift, v7.MATTER_POWER * shift)
            y, _ = bg.leave_bounce()
            y, _ = bg.run(y, "density", lambda s, _b: s[5] - self.result["N"], 1)
            return math.log(math.exp(y[2] + 4 * y[5]) - self.ref["rho_r0"]), y[3] + 3 * y[5]

        step = 0.005
        lo, hi = log_charges(-step), log_charges(step)
        self.assertAlmostEqual((hi[0] - lo[0]) / (8 * step), self.result["zeta_thermal"], delta=1e-8)
        self.assertAlmostEqual((hi[1] - lo[1]) / (6 * step), self.result["zeta_m"], delta=1e-8)

    def test_zero_charge_has_no_quanta_observable(self):
        r = split.compare(dict(self.ref, rho_r0=0.0))
        self.assertIsNone(r["zeta_Q"])
        self.assertIsNone(r["S_Q_thermal"])
        self.assertEqual(r["quanta_fraction"], 0)
        self.assertAlmostEqual(r["zeta_thermal"], r["zeta_total_radiation"], delta=1e-9)
        self.assertAlmostEqual(r["S_m_thermal"], -r["S_total_radiation_m"], delta=1e-9)

    def test_tolerance_convergence(self):
        fine = split.compare(self.ref, rtol=1e-10)
        for key in ("zeta_thermal", "zeta_m", "zeta_Q", "S_m_thermal", "S_Q_thermal", "S_total_radiation_m"):
            self.assertAlmostEqual(fine[key], self.result[key], delta=1e-9, msg=key)


if __name__ == "__main__":
    unittest.main()
