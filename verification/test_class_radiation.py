"""Offline consistency checks. The external CLASS runs are not replayed in CI."""

import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from likelihood import class_radiation as cr  # noqa: E402
from likelihood import screening_path as path  # noqa: E402

BRANCHES = ("benchmark", "strong_screening")


class TestClassRadiation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(cr.OUTPUT.read_text())
        cls.models = cls.record["models"]
        cls.fit = json.loads(cr.joint.OUTPUT.read_text())
        cls.point = json.loads((HERE / "vmf_comparison.json").read_text())["points"]["E1_1"]

    def test_coherent_power(self):
        # Recover the covariance of the four columns from the CLASS settings,
        # including the relative sign of the two dust columns.
        self.assertEqual(cr.initial_data(0, 0.97, 2e-9), {"n_s": 0.97, "A_s": 2e-9})
        delta = self.point["delta_N_eff_total"]
        opts = cr.initial_data(delta, 0.97, 2e-9)
        modes = opts["ic"].split(",")
        self.assertEqual(modes, ["ad", "bi", "cdi", "nid"])
        rms = np.array([1.0, *(opts["f_" + name] for name in modes[1:])])
        cor = np.eye(4)
        for i, x in enumerate(modes):
            for j, y in enumerate(modes[i + 1:], i + 1):
                cor[i, j] = cor[j, i] = opts[f"c_{x}_{y}"]
        weight = cr.joint.initial_vector(delta)[:4]
        np.testing.assert_allclose(opts["A_s"] * cor * np.outer(rms, rms), 2e-9 * np.outer(weight, weight), rtol=1e-12)
        for key, check in self.record["initial_checks"].items():
            z = check["zeta"]
            self.assertLess(check["max_relative_power_error"], 1e-6)
            self.assertAlmostEqual(z["delta_g"], 1, places=6)
            self.assertAlmostEqual(z["delta_b"], z["delta_cdm"], places=6)
            if key == "grouped":
                self.assertAlmostEqual(z["delta_ncdm[0]"], z["delta_ur"], places=6)
            else:
                self.assertAlmostEqual(z["delta_ncdm[0]"], 1, places=6)
                self.assertLess(z["delta_ur"], 0.997)

    def test_table_and_photon_normalization(self):
        cycles = json.loads(cr.closure.OUTPUT.read_text())
        ad = cr.joint.initial_vector(self.record["delta_N_eff"])[0]
        for model in BRANCHES:
            pars = self.models[model]["parameters"]
            row, = (r for r in cycles["rows"] if r["model"] == model and r["mnu_eV"] == 0.06
                    and r["release_start_ln_a"] == -35)
            response = cr.freeze_response(self.point, row, cycles["phase_start"])
            self.assertAlmostEqual(response["u_per_ad"] * ad, 4 * response["dphi_dlnc"], places=12)
            self.assertAlmostEqual(self.record["field_response"][model]["u_per_ad"], response["u_per_ad"], places=6)
            self.assertAlmostEqual(response["u_per_ad"], 4.892, delta=0.001)
            table = cr.field_table(pars, self.point, 301)
            self.assertEqual(table.shape, (301, 7))
            self.assertAlmostEqual(table[-1, 0], 1)
            self.assertEqual(table[0, 3], 0)
            # The new phi must enter both late-time integrations, not just
            # the shooting for the potential amplitude.
            h = pars["H0"] / 100
            om = (pars["omega_b_h2"] + pars["omega_c_h2"] + 0.06 / 93.14) / h**2
            options = cr.joint.background_options(self.point, 0.06)
            late = cr.v8.late_universe(om, h, row["c_de"], row["x_s_over_x0"],
                                       phi_freeze=options["phi_freeze"], omega_r_h2=options["omega_r_h2"])
            shape = cr.closure.v4.make_periodic_hbb_potential(V_DE=late["V_DE_over_x0"], c_de=row["c_de"])
            self.assertAlmostEqual(table[0, 4], 3 * shape(self.point["phi_freeze"])[1], places=8)

    def test_class_stages(self):
        self.assertEqual(self.record["sha256"], self.fit["sha256"])
        self.assertEqual(self.record["delta_N_eff"], self.point["delta_N_eff_total"])
        self.assertEqual(set(self.models), {"lcdm", *BRANCHES})
        for name, model in self.models.items():
            fit = path.sn.fixed_fits(self.fit)[name]
            self.assertEqual(model["parameters"], fit["parameters"])
            stages = ("control", "refined") if name == "lcdm" else cr.STAGES
            first = model[stages[0]]
            for stage in stages:
                r = model[stage]
                self.assertEqual(set(r["parts"]), {"plik", "low_TT", "lensing", "desi_dr2", "priors"})
                self.assertAlmostEqual(r["chi2"], sum(r["parts"].values()))
                self.assertAlmostEqual(r["low_TT_diagnostic"], cr.low_tt_diagnostic(r["TT_2_to_10"]))
                self.assertAlmostEqual(r["parts"]["desi_dr2"], first["parts"]["desi_dr2"], delta=0.001)
                self.assertAlmostEqual(r["Neff"], 3.044 + (0 if name == "lcdm" else self.record["delta_N_eff"]), places=6)
            if name != "lcdm":
                shift = model["modulated"]["chi2"] - model["split"]["chi2"]
                self.assertAlmostEqual(shift, model["refined"]["chi2"] - model["refined_split"]["chi2"], delta=0.1)
                self.assertAlmostEqual(shift, {"benchmark": 0.36, "strong_screening": 10.27}[name], delta=0.05)
                self.assertAlmostEqual(model["field"]["chi2"], model["split"]["chi2"], delta=0.01)

    def test_screening_scan(self):
        data = json.loads(path.OUTPUT.read_text())
        self.assertEqual(data["class_record_sha256"], hashlib.sha256(cr.OUTPUT.read_bytes()).hexdigest())
        rows = data["rows"]
        self.assertEqual([r["t"] for r in rows], list(path.GRID))
        weak, strong = [self.models[m]["parameters"] for m in BRANCHES]
        with self.assertRaises(RuntimeError):
            path.interpolate(weak, strong, 1.2)
        for row in rows:
            t = row["t"]
            expected = path.interpolate(weak, strong, t)
            for key in expected.keys() - {"H0"}:
                self.assertAlmostEqual(row["parameters"][key], expected[key])
            self.assertAlmostEqual(math.exp(row["parameters"]["ln_x_s_over_x0"]),
                                   0.001 * (1 - t) + math.exp(strong["ln_x_s_over_x0"]) * t)
            self.assertAlmostEqual(row["theta_star_100"],
                                   (1 - t) * rows[0]["theta_star_100"] + t * rows[-1]["theta_star_100"], delta=1e-7)
            self.assertAlmostEqual(row["delta_planck_desi"], row["chi2"] - self.models["lcdm"]["control"]["chi2"])
            self.assertEqual(set(row["delta_sn"]), set(path.sn.SAMPLES))
        holdout = json.loads(path.sn.OUTPUT.read_text())["samples"]
        for name, row in zip(BRANCHES, (rows[0], rows[-1])):
            self.assertAlmostEqual(row["chi2"], self.models[name]["modulated"]["chi2"], delta=0.01)
            for sample, delta in row["delta_sn"].items():
                self.assertAlmostEqual(delta, holdout[sample]["delta_chi2_vs_lcdm"][name], delta=0.1)


if __name__ == "__main__":
    unittest.main()
