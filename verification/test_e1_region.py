"""Offline gates and a fresh second-cycle E1_1 transfer. No CAMB required."""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import e1_cross  # noqa: E402
import e1_region as region  # noqa: E402


class TestE1Region(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = region.bridge.read_json(region.OUTPUT)
        cls.rows = cls.result["rows"]
        cls.archive = cls.result["archive"]

    def test_scale_cross_checks(self):
        other = region.bridge.read_json(e1_cross.OUTPUT)
        self.assertEqual(other["nodes"], len(e1_cross.NODES))
        self.assertEqual(other["local_and_V5"], 18)
        self.assertEqual(other["also_at_5xs"], 1)
        for (energy, coupling, scale), row in zip(e1_cross.NODES, other["rows"], strict=True):
            self.assertEqual(row["E_b_GeV"], energy*1e15)
            self.assertEqual(row["c_gam_r"], coupling*1e-7)
            self.assertAlmostEqual(row["measured_scale"]/scale, 1, delta=1e-5)
            self.assertEqual(row["local_failures"], region.failures(row))
            for name in ("V5", "V5_at_5xs"):
                test = row[name]
                self.assertEqual(len(test["path_peaks"]), len(region.K_V5))
                self.assertEqual(max(test["path_peaks"]), test["max_rms"])
                self.assertEqual(test["within_V5_limits"], test["max_rms"] < 1.6
                                 and all(abs(v-2) < .1 for v in test["long_order"]))
            self.assertEqual(row["passes"], not row["local_failures"] and row["V5"]["within_V5_limits"])
        self.assertEqual(sum(r["passes"] for r in other["rows"]), other["local_and_V5"])
        self.assertEqual(sum(r["passes"] and r["V5_at_5xs"]["within_V5_limits"] for r in other["rows"]),
                         other["also_at_5xs"])

    def test_no_imputed_nodes_or_unmarked_failures(self):
        summary = region.summary(self.rows)
        stored = self.result["summary"]
        for key in ("nodes", "below_delta_caps", "local", "V5", "local_and_V5"):
            self.assertEqual(summary[key], stored[key])
        self.assertEqual((stored["nodes"], stored["local"], stored["V5"]), (45, 26, 4))
        self.assertEqual(stored["below_delta_caps"], {"0.076": 44, "0.17": 44, "0.3": 44})
        self.assertAlmostEqual(region.DELTA_LIMIT, region.v8.PROJECT_CUT, places=14)
        self.assertEqual(stored["core"]["local"], 15)
        self.assertLess(stored["core"]["s_grid"], 1.)
        self.assertEqual(stored["local_and_V5"], 0)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            region.summary(self.rows[:-1] + [self.rows[0]])

    def test_local_normalization_and_strict_bounds(self):
        for row in self.rows:
            q = row["charge_injected_each_bounce"] / row["thermal_charge"]
            self.assertAlmostEqual(q, row["quanta_over_thermal"])
            self.assertAlmostEqual(q * region.v8.DNEFF_PER_RATIO, row["delta_N_eff_total"])
            self.assertAlmostEqual(row["response"]["linear_response"], .25 / (1 + q), delta=1e-6)
            self.assertLess(abs((1 + row["z_eq"]) / (1 + region.v4.Z_EQ_TARGET) - 1), 1e-6)
            self.assertLess(abs(row["rho_de_over_target"] - 1), 1e-6)
            self.assertLess(row["phase_drift"], 1e-6)
            self.assertLess(row["constraints_k0"], 1e-6)
            self.assertLess(abs(row["S_Q_thermal"] + .75), 2e-6)
            self.assertEqual("response" not in row["local_failures"], row["response"]["passes_E1_response"])
        good = next(r for r in self.rows if not r["local_failures"])
        self.assertEqual(region.failures(dict(good, modulation_g=1., delta_N_eff_total=.076)), ["Delta_N_eff"])
        self.assertEqual(region.failures(dict(good, T_peak_over_ceiling=1., modulation_g=1.01)), ["T_peak", "g"])

    def test_phi_stress_is_a_separate_refit(self):
        stress = self.result["phi_charge_sensitivity"]
        self.assertEqual(len(stress), 4)
        grav, chi, _ = region.bridge.inputs()
        yields = region.v8.benchmark_radiation(grav, chi)
        fraction = yields["phi"] / sum(yields.values())
        for control in stress:
            original, = [row for row in self.rows if row["E_b_GeV"] == control["E_b_GeV"]
                         and row["c_gam_r"] == control["c_gam_r"]]
            ratio = control["Q"] / original["charge_injected_each_bounce"]
            self.assertAlmostEqual(ratio, 1 + (control["phi_factor"] - 1) * fraction)
            self.assertEqual(control["local_failures"], original["local_failures"])
            self.assertEqual(control["V5_peak"] < 1.6, original["V5"]["within_V5_limits"])

    def test_distinct_v5_criterion(self):
        self.assertEqual(tuple(self.result["k_over_H_in"]), region.K_V5)
        reference = region.bridge.read_json(region.v5.OUT_JSON)["section2_v4_physical_curvature"]
        self.assertAlmostEqual(self.archive["V5_original"]["max_rms"], reference["max_zeta_rms_ratio"], delta=1e-6)
        self.assertTrue(self.archive["V5_original"]["within_V5_limits"])
        self.assertFalse(self.archive["E1_1"]["within_V5_limits"])
        self.assertFalse(self.archive["E1_2"]["within_V5_limits"])
        for r in [row["V5"] for row in self.rows] + list(self.archive.values()):
            self.assertEqual(len(r["path_peaks"]), len(region.K_V5))
            self.assertEqual(max(r["path_peaks"]), r["max_rms"])
            self.assertGreaterEqual(r["max_rms"], r["max_at_events"])
            self.assertEqual(r["within_V5_limits"], r["max_rms"] < 1.6 and all(abs(x - 2) < .1 for x in r["long_order"]))

    def test_reintegrate_random_phase_in_two_coordinates(self):
        p = region.bridge.read_json(region.bridge.OUTPUT)["points"]["E1_1"]
        ref = dict(params={k: p[k] for k in ("V_DE", "f_mat", "c_gam_r")},
                   E_b_GeV=p["E_b_GeV"], rho_r0=p["charge_injected_each_bounce"])
        entry = region.cycle_two(ref)
        self.assertAlmostEqual(entry["w"], .3)
        original = region.v5.v4_transfer(entry, .7)["path_max"]
        self.assertAlmostEqual(original, self.archive["E1_1"]["path_peaks"][2], delta=1e-5)
        self.assertAlmostEqual(region.by_hubble(entry, .7)[1], original, delta=1e-4)

    def test_profile_not_ideal_fluid(self):
        profile = self.result["profile"]
        fit = region.bridge.read_json(region.PROFILE)["initial_background"]
        self.assertEqual(profile["H0"], fit["H0_target"])
        self.assertEqual(profile["V_DE"], fit["V_DE"])
        self.assertEqual(profile["f_mat"], fit["f_mat"])
        expected = region.v8.today_x(fit["H0_target"] / 100) * (region.v4.E_B_BENCH_GEV / 1.5e16)**4
        self.assertAlmostEqual(profile["x_s"] / expected, 1e-3)
        for test in (profile, self.archive["E1_1"]):
            cases = test["sensitivity"]
            self.assertLess(cases["max_abs_drift_first_six"], 1e-4)
            self.assertEqual([r["x_over_xs"] for r in cases["slices"]], [5, 8, 10, 12, 20])
            central = cases["slices"][2]
            self.assertAlmostEqual(central["k_same_mode"], .7)
            half, canonical, double = central["six_mode_max_by_u_weight"]
            self.assertLess(half, 1.6)
            self.assertGreater(canonical, 1.6)
            self.assertGreater(double, canonical)
            self.assertGreaterEqual(central["local_peak"], canonical)
            self.assertLess(cases["slices"][0]["local_peak"], 1.6)
        self.assertAlmostEqual(profile["after_third_transfer"]["max_rms"], profile["initial"]["max_rms"], delta=1e-5)
        controls = self.result["profile_parameters_at_new_points"]
        self.assertEqual([r["g"] <= 1 for r in controls], [False, True, True])
        for r in controls:
            self.assertLess(r["max_H_drift"], 1e-3)
            self.assertLess(abs(r["phase_error"]), 1e-6)

    def test_three_production_updates_not_an_entire_grid(self):
        extended = [r for r in self.rows if "extended" in r]
        self.assertEqual([(r["E_b_GeV"], r["c_gam_r"]) for r in extended],
                         [(e * 1e15, c * 1e-7) for e, c in region.DEEP])
        for row in extended:
            d = row["extended"]
            self.assertEqual(len(d["V6_adiabatic"]), 6)
            for mode in d["V6_adiabatic"]:
                self.assertLess(mode["constraints"], 1e-6)
                self.assertLess(mode["zeta_max"], 1.01)
            self.assertLess(d["chi_long_drift"], 1e-6)
            self.assertLess(d["pivot_depth_drift"], 1e-3)
            self.assertLess(max(d["reset_ln_gain"]), -50)
            p = d["production"]
            self.assertEqual(sum(s["modes"] for s in p["components"].values()), 176)
            ratio = math.fsum(s["charge"] for s in p["components"].values()) / row["charge_injected_each_bounce"]
            self.assertAlmostEqual(ratio, p["total_over_injected"])
            self.assertAlmostEqual(ratio * row["delta_N_eff_total"], p["delta_N_eff"])


if __name__ == "__main__":
    unittest.main()
