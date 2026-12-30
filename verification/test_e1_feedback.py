"""Offline consistency: V9 profile -> three transfers -> long modes and CLASS."""
import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from likelihood import e1_return as check  # noqa: E402


class TestE1Feedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(check.fitted.OUTPUT.read_text())
        cls.result = json.loads(check.OUTPUT.read_text())

    def test_same_calibration_and_profile(self):
        par, score = check.fitted.profile(check.engine.OUTPUT.with_suffix(".npz"))
        for key, value in par.items():
            self.assertAlmostEqual(value, self.record["parameters"][key], places=11)
        self.assertAlmostEqual(score, self.record["chi2_profile"])
        row = self.record["initial_background"]
        self.assertEqual((row["model"], row["mnu_eV"], row["H0_target"]), ("benchmark", 0.06, par["H0"]))
        self.assertLess(max(map(abs, row["H_over_CAMB_minus_one"])), 1e-5)
        self.assertTrue(self.record["g_direct_at_most_one"])
        self.assertLessEqual(self.record["g_direct"], 1)
        self.assertAlmostEqual(self.record["g_direct"] / self.record["g_prior"], 1, delta=1e-4)

    def test_passage_between_cycles(self):
        rows = self.record["cycles"]
        self.assertEqual([r["cycle"] for r in rows], [1, 2, 3])
        self.assertEqual(rows[0]["Q"], json.loads(check.feedback.OUTPUT.read_text())["Q_reference"])
        for row in rows:
            terms = row["components"].values()
            self.assertEqual(sum(x["modes"] for x in terms), 176)
            self.assertAlmostEqual(sum(x["charge"] for x in terms) / row["Q_produced"], 1)
            old = row["Q"] * math.exp(-4 * row["dN_total"])
            self.assertAlmostEqual(row["Q_diluted"] / old, 1)
            self.assertAlmostEqual((row["Q_produced"] + old) / row["Q_next"], 1)
            debit = row["kinetic_before"] - row["kinetic_after"]
            self.assertAlmostEqual(debit, row["Q_produced"], delta=1e-14)
            self.assertLess(abs(row["bounce_density_error"]), 1e-12)
            delta = check.pivot.v8.DNEFF_PER_RATIO * row["Q_next"] / row["next_thermal_charge"]
            self.assertAlmostEqual(row["next_delta_N_eff"], delta, places=13)
        for previous, current in zip(rows, rows[1:]):
            self.assertEqual(previous["Q_next"], current["Q"])
            for name in ("phase", "thermal_charge", "delta_N_eff"):
                self.assertEqual(previous["next_" + name], current[name])
            self.assertLess(abs(current["relative_Q_step"]), 1e-6)

    def test_return_and_long_modes(self):
        last = self.record["cycles"][-1]
        rec, par = self.result["after_transfer"], self.record["parameters"]
        self.assertEqual((rec["cycle"], rec["Q"], rec["delta_N_eff"]),
                         (last["cycle"], last["Q_next"], last["next_delta_N_eff"]))
        self.assertLess(abs(rec["relative_H0_error"]), 1e-5)
        self.assertLess(abs(rec["relative_omega_cb_error"]), 1e-5)
        self.assertEqual([p["depth"] for p in rec["pivot"]], [check.pivot.DEPTH, check.pivot.DEEP])
        for row in rec["pivot"]:
            low, power, high = row["power"]
            self.assertAlmostEqual(1 + math.log(high / low) / 2, row["n_s"])
            self.assertAlmostEqual(row["n_s"], par["n_s"], delta=1e-5)
            self.assertAlmostEqual(4 * math.sqrt(par["A_gamma_1e9"] * 1e-9 / power), row["g_required"])
            self.assertLessEqual(row["g_required"], 1)
            self.assertAlmostEqual(row["fixed_g_power_ratio"], 1, delta=1e-5)

    def test_scores_on_both_grids(self):
        scores = self.result["planck_desi"]
        self.assertAlmostEqual(scores["modulated"]["before"]["chi2"], self.record["chi2_profile"], delta=0.01)
        for row in scores.values():
            before, after = row["before"], row["after"]
            self.assertAlmostEqual(after["chi2"] - before["chi2"], row["delta_chi2"])
            self.assertEqual(before["parts"]["priors"], after["parts"]["priors"])
            self.assertAlmostEqual(after["Neff"], check.cr.joint.STANDARD + self.result["after_transfer"]["delta_N_eff"])
            for result in (before, after):
                self.assertAlmostEqual(sum(result["parts"].values()), result["chi2"])
        reference = json.loads(check.OUTPUT.with_name("v9_class_posteriors.json").read_text())
        lcdm = {p["data"]: p["chi2_min"] for p in reference["posteriors"] if p["model"] == "lcdm"}
        controls = self.result["controls"]
        self.assertEqual(set(controls), set(check.engine.fit.COMBINATIONS))
        self.assertAlmostEqual(controls["planck_desi"]["weak_refined"], scores["refined"]["before"]["chi2"])
        for key, row in controls.items():
            self.assertAlmostEqual(row["lcdm_replay"], lcdm[key], delta=0.01)
            self.assertAlmostEqual(row["weak_refined"] - row["lcdm_refined"], row["refined_difference"])


if __name__ == "__main__":
    unittest.main()
