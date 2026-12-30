"""Check that the screening scans keep the original cuts and propagate the state."""
import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from likelihood import e1_screen as s  # noqa: E402


class TestScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(s.OUTPUT.read_text())
        cls.profile = json.loads(s.modes.fitted.OUTPUT.read_text())

    def check_entry(self, case):
        self.assertEqual(len(case["path_peaks"]), len(s.region.K_V5))
        self.assertEqual(case["max_rms"], max(case["path_peaks"]))
        passed = case["max_rms"] < 1.6 and all(abs(v-2) < .1 for v in case["long_order"])
        self.assertEqual(case["within_V5_limits"], passed)
        self.assertEqual(case["passes"], passed and case["peak_low_k"] < 1.6)
        self.assertTrue(.1 <= case["peak_at"] <= 3.)

    def test_scale_and_surface(self):
        self.assertEqual(tuple(r["x_s_over_x0"] for r in self.doc["fixed_H0"]), s.SCALES)
        for r in self.doc["fixed_H0"]+self.doc["matched_angle"]:
            self.assertEqual(r["standard"]["x_over_x_s"], 10.)
            self.assertAlmostEqual(r["fixed_x_ratio"]["x_over_x_s"]*r["x_s_over_x0"], .01)
            self.check_entry(r["standard"])
            self.check_entry(r["fixed_x_ratio"])
            self.assertEqual(r["both_V5_and_g"], r["g"] <= 1 and r["standard"]["passes"]
                             and r["fixed_x_ratio"]["passes"])
            for result in r["planck_desi"].values():
                self.assertAlmostEqual(sum(result["parts"].values()), result["chi2"])
            self.assertLess(abs(r["phase_error"]), 1e-6)
        anchor, = [r for r in self.doc["fixed_H0"] if r["x_s_over_x0"] == .001]
        self.assertEqual(anchor["standard"], anchor["fixed_x_ratio"])
        self.assertAlmostEqual(anchor["planck_desi"]["ordinary"]["chi2"], self.profile["chi2_profile"], delta=.01)
        self.assertFalse(anchor["both_V5_and_g"])
        self.assertEqual([r["x_s_over_x0"] for r in self.doc["fixed_H0"] if r["both_V5_and_g"]], [.07, .08, .095])

    def test_acoustic_matching(self):
        matched = self.doc["matched_angle"]
        self.assertEqual(len({p["theta_star_100"] for p in matched}), 1)
        for row in matched:
            fixed, = [r for r in self.doc["fixed_H0"] if r["x_s_over_x0"] == row["x_s_over_x0"]]
            self.assertTrue(row["both_V5_and_g"])
            self.assertLess(row["H0"], fixed["H0"])
            self.assertLess(row["planck_desi"]["ordinary"]["chi2"], fixed["planck_desi"]["ordinary"]["chi2"])
        selected, = [r for r in matched if r["x_s_over_x0"] == s.CANDIDATE]
        profile = self.doc["profile"]
        self.assertAlmostEqual(profile["parameters"]["H0"], selected["H0"])
        for key, value in self.profile["parameters"].items():
            if key != "H0":
                self.assertEqual(profile["parameters"][key], value)
        self.assertAlmostEqual(profile["g_direct"], selected["g"])
        self.assertAlmostEqual(math.exp(profile["parameters"]["ln_x_s_over_x0"]), s.CANDIDATE)
        self.assertEqual(profile["initial_background"]["V_DE"], selected["V_DE"])
        self.assertGreater(self.doc["pair_check"]["Q_next"], self.doc["matched_trajectory"][0]["Q"])

    def test_returned_state_and_fifty_intervals(self):
        for key in ("fixed_H0_trajectory", "matched_trajectory"):
            rows = self.doc[key]
            self.assertEqual([r["bounce"] for r in rows], list(range(51)))
            for prev, row in zip(rows, rows[1:]):
                self.assertLess(abs(row["Q"]/prev["Q"]-1), 1e-6)
                self.assertLess(abs(row["phase"]-prev["phase"]), 1e-6)
                self.assertLess(abs(row["relative_balance"]), 1e-5)
                self.assertLess(row["max_constraint"], 1e-11)
                self.assertLess(abs(prev["relative_H0_error"]), 1e-4)
                self.assertLess(abs(prev["relative_omega_cb_error"]), 1e-6)
                self.assertAlmostEqual(row["carried_Q"] / ((prev["Q"]+prev["carried_Q"])*math.exp(-4*prev["dN"])), 1)
                self.assertAlmostEqual(prev["delta_N_eff"], s.modes.v8.DNEFF_PER_RATIO*prev["Q"]/prev["thermal"])
        last = self.doc["matched_trajectory"][-1]
        self.assertEqual(last["outgoing"][0], s.continuous.RIGHT)
        after = self.doc["after_50"]
        self.assertAlmostEqual(after["H0"]/self.doc["profile"]["parameters"]["H0"]-1, after["relative_H0_error"])
        for result in after["planck_desi"].values():
            self.assertAlmostEqual(result["Neff"], s.cr.joint.STANDARD+after["delta_N_eff"])
        for case in after["V5"]:
            self.check_entry(case)
        self.assertEqual([r["x_over_x_s"] for r in after["V5"] if not r["passes"]], [3., 5., 7.])


if __name__ == "__main__":
    unittest.main()
