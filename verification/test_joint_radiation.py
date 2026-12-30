"""Offline checks of V7 -> CAMB normalization and the recorded conditional fits."""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import quad

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

from likelihood import cycle_closure as closure  # noqa: E402
from likelihood import joint_radiation as joint  # noqa: E402


class TestJointRadiation(unittest.TestCase):
    def test_initial_mode_round_trip(self):
        self.assertEqual(joint.initial_vector(0), [-1, 0, 0, 0, 0])
        for delta in (0.00566, 0.006945, 0.027, 0.32):
            eta, dc, db, df, velocity = joint.initial_vector(delta)
            n = joint.STANDARD + delta
            photon = -eta - joint.C * n * df / 4
            self.assertAlmostEqual(photon, 1)
            self.assertAlmostEqual(-eta + df / 4, joint.STANDARD / n)
            self.assertAlmostEqual(-eta + dc / 3, photon)
            self.assertAlmostEqual(-eta + db / 3, photon)
            self.assertEqual(velocity, 0)
        for bad in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                joint.initial_vector(bad)

    def test_entropy_profile_and_tail(self):
        class FakeBackground:
            def get_background_densities(self, a):
                return {"nu": 0.02 * a, "photon": np.ones_like(a), "neutrino": joint.C * joint.STANDARD}

        for start in (-35, -31):
            bath = closure.Bath(FakeBackground(), 2.605, start, 0.0)
            self.assertEqual(bath.rate(-40), 0.0)
            self.assertAlmostEqual(math.exp(quad(bath.rate, start, -18)[0]), 2.605)
            self.assertAlmostEqual(bath.rate(4), bath.rate(4 + 1e-9))
            self.assertLess(bath.rate(5), 1.0)
            self.assertGreater(bath.rate(5), bath.rate(4))

    def test_frozen_field_and_ppf_domain(self):
        record = json.loads((VERIFICATION_DIR / "vmf_comparison.json").read_text())
        p, _ = joint.start("strong_screening")
        standard = joint.fit.late_solution("strong_screening", p, 1)
        self.assertGreater(joint.min_density(standard), 0)
        point = record["points"]["E1_1"]
        self.assertLess(joint.inputs(point)["min_rho_de_at_old_strong_seed"], 0)
        p[7:] = joint.STRONG_SEEDS["E1_1"]
        late = joint.fit.late_solution("strong_screening", p, 1, **joint.background_options(point, 0.06))
        self.assertGreater(joint.min_density(late), 0)
        self.assertAlmostEqual(late["x"][-1], 1.0)
        with self.assertRaises(RuntimeError):
            joint.inputs({**point, "split": {**point["split"], "zeta_Q": 0.25}})

    def test_recorded_pairs(self):
        record = json.loads(joint.OUTPUT.read_text())
        points = json.loads((VERIFICATION_DIR / "vmf_comparison.json").read_text())["points"]
        self.assertEqual(record["sha256"], joint.fit.SOURCES["planck2018_plik_lite_lensing_desi_dr2.npz"][1])
        self.assertAlmostEqual(record["plik_lite_test_loglike"], -291.33481235418)
        self.assertAlmostEqual(record["lcdm"]["chi2"], 613.06, delta=0.05)
        for name, point in points.items():
            expected = joint.inputs(point)
            for key in ("delta_N_eff_total", "phi_freeze", "min_rho_de_at_old_strong_seed"):
                self.assertAlmostEqual(record["points"][name][key], expected[key], delta=1e-6)
            np.testing.assert_allclose(record["points"][name]["initial_vector"], expected["initial_vector"])
        expected = {(k, m, 0.06) for k in points for m in ("benchmark", "strong_screening")}
        expected.add(("E1_1", "benchmark", 0.0))
        self.assertEqual(len(record["pairs"]), len(expected))
        for pair in record["pairs"]:
            expected.remove((pair["point"], pair["model"], pair["mnu_eV"]))
            ad, mix = pair["adiabatic"], pair["mixed"]
            self.assertAlmostEqual(ad["seed_bao_chi2"], mix["seed_bao_chi2"])
            self.assertAlmostEqual(mix["chi2"] - ad["chi2"], pair["delta_chi2_local"])
            self.assertAlmostEqual(mix["seed_chi2"] - ad["seed_chi2"], pair["delta_chi2_fixed_seed"])
            for result in (ad, mix):
                self.assertGreater(result["min_rho_de"], 0)
                self.assertLess(result["max_initial_zeta_error"], 1e-7)
                self.assertEqual(set(result["chi2_parts"]), {"priors", "plik_lite", "low_TT", "lensing", "desi_dr2"})
                self.assertAlmostEqual(sum(result["chi2_parts"].values()), result["chi2"])
                history = [result["seed_chi2"], *result["after_linearizations"], result["chi2"]]
                self.assertEqual(history, sorted(history, reverse=True))

    def test_recorded_cycle_matches_fitted_branch(self):
        record = json.loads(closure.OUTPUT.read_text())
        fits = json.loads(joint.OUTPUT.read_text())
        params = {(p["model"], p["mnu_eV"]): p["mixed"]["parameters"] for p in fits["pairs"] if p["point"] == "E1_1"}
        self.assertEqual(record["point"], "E1_1")
        expected = {(*key, start) for key in params for start in (-35, -31)}
        for row in record["rows"]:
            key = (row["model"], row["mnu_eV"])
            expected.remove((*key, row["release_start_ln_a"]))
            self.assertAlmostEqual(row["H0_target"], params[key]["H0"])
            self.assertAlmostEqual(row["c_de"], abs(params[key].get("c_de", 1.3)))
            self.assertAlmostEqual(row["x_s_over_x0"], math.exp(params[key].get("ln_x_s_over_x0", math.log(1e-3))))
            self.assertLess(abs(row["phase_error"]), closure.v4.RETURN_PHASE_TOL)
            self.assertEqual(len(row["z"]), len(row["H_over_CAMB_minus_one"]))
            self.assertLess(max(map(abs, row["H_over_CAMB_minus_one"])), 1e-3)
            self.assertGreater(row["dN_total"], row["N_today"])
            for component in ("cb", "scalar", "plasma"):
                self.assertLess(abs(row["relative_error_" + component]), 1e-5)
        self.assertFalse(expected)


if __name__ == "__main__":
    unittest.main()
