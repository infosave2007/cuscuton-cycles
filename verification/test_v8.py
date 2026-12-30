"""Fast checks of the V8 late-time solver, complete cycle, gravitons and recorded fits."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import research_lqc_cuscuton_v4_hot_big_bang as v4  # noqa: E402
import research_lqc_cuscuton_v6_full_cycle as v6  # noqa: E402
import research_lqc_cuscuton_v7_origin_structure as v7  # noqa: E402
import research_lqc_cuscuton_v8_data_comparison as v8  # noqa: E402


class TestDarkEnergy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fits = v8.load_fits()
        cls.strong = v8.strong_cases(cls.fits)

    def test_friedmann_inversion(self) -> None:
        for x in (1e-3, 0.5, 3.0, 1e4):
            source = 0.95 * x + 2 * 1.5 * (1 - math.exp(-x / 1.5))
            self.assertAlmostEqual(v8.solve_hubble(source, 0.05, 1.5, 1.0) / x, 1, places=10)

    def test_inferred_continuity_equation(self) -> None:
        """d rho_de/dN = -3 (1+w) rho_de must equal field loss plus the changing offset."""
        case = self.strong["planck_desi"]
        late, s = v8.late_universe(**{"omega_m": case["omega_m"], "h": case["h"], "c_de": case["c_de"], "s": case["x_s_over_x0"]}), case["x_s_over_x0"]
        self.assertAlmostEqual(late["x"][-1], 1, places=8)
        offset = 2 * s * (1 - np.exp(-late["x"] / s))
        field = late["rho_de"] + offset
        slope = np.gradient(field, late["N"])
        self.assertLess(slope[10:-10].max(), 1e-5)  # the field itself only loses energy
        self.assertGreater(np.gradient(late["rho_de"], late["N"]).max(), 0.1)

    def test_every_strong_fit_crosses_once_recently(self) -> None:
        self.assertEqual(set(self.strong), set(self.fits["data_combinations"]))
        for p in self.strong.values():
            late = v8.late_universe(p["omega_m"], p["h"], p["c_de"], p["x_s_over_x0"])
            w = late["w"][late["N"] > -0.5]
            self.assertGreater(w[-1], -1)
            self.assertEqual(int(np.sum(np.diff(np.sign(w + 1)) != 0)), 1)

    def test_variant_restores_globals(self) -> None:
        before = v6.POTENTIAL, v4.F_MAT_BENCH
        with v8.variant(v8.BENCHMARK) as case:
            self.assertIsNot(v6.POTENTIAL, before[0])
            self.assertAlmostEqual(v4.F_MAT_BENCH / before[1], 1, delta=0.01)
            small_scale = v8.growth_ratio(case, 300.0)
        self.assertEqual((v6.POTENTIAL, v4.F_MAT_BENCH), before)
        self.assertAlmostEqual(small_scale["growth_V6"] / small_scale["growth_constant_G"], 1, delta=1e-3)

    def test_fit_parts_and_null_model(self) -> None:
        rows = v8.section4_fits(self.fits)["rows"]
        self.assertTrue(all(r["delta_chi2"] < 0 for r in rows if r["model"] == "strong_screening"))
        for r in rows:
            if r["model"] == "cpl":
                self.assertLess(r["delta_chi2"], 0)


class TestGravitons(unittest.TestCase):
    def test_reference_budgets_keep_tensor_only_fields(self) -> None:
        result = json.loads(v8.OUT_JSON.read_text(encoding="utf-8"))
        s3 = result["section3_gravitons"]
        self.assertEqual(s3["delta_N_eff_benchmark"], s3["delta_N_eff_gravitons_benchmark"])
        combined = s3["phi_and_gravitons"]
        self.assertEqual(combined["sampled_c_gam_r_passing_cap_0p3"], [7e-8, 8e-8])
        for row in s3["rows"]:
            self.assertEqual(row["delta_N_eff"], row["delta_N_eff_gravitons"])
            self.assertEqual(row["passes_with_cap_0p3"], row["passes_V4"] and row["delta_N_eff"] < 0.3)
            self.assertAlmostEqual(row["delta_N_eff_phi_and_gravitons"], row["delta_N_eff"] + row["delta_N_eff_phi"])
        chi = json.loads(v7.OUT_JSON.read_text(encoding="utf-8"))["section2_spectrum"]["chi_quanta"]
        total = result["section5_radiation_candidate"]["benchmark_delta_N_eff_total"]
        self.assertAlmostEqual(total, combined["delta_N_eff_benchmark"] + chi["delta_N_eff_benchmark"], places=10)

    def test_shared_radiation_api(self) -> None:
        self.assertEqual(v8.DNEFF_PER_RATIO, v7.DNEFF_PER_RATIO)
        self.assertIs(v8.radiation_charge, v7.radiation_charge)
        self.assertIs(v8.graviton_number, v7.wave_number)

    def test_candidate_refits_without_changing_benchmark(self) -> None:
        before = v6.POTENTIAL, v4.F_MAT_BENCH, v6.C_GAM_R, v7.HBAR
        grav = {"thermal_charge_benchmark": 7.62143e-8, "delta_N_eff_gravitons_benchmark": 0.0077,
                "phi_quanta": {"delta_N_eff_benchmark": 0.3045}}
        result = v8.section5_radiation_candidate(grav, {"delta_N_eff_benchmark": 0.00913})
        self.assertEqual((v6.POTENTIAL, v4.F_MAT_BENCH, v6.C_GAM_R, v7.HBAR), before)
        self.assertAlmostEqual(result["delta_N_eff_total"], 0.027, delta=1e-4)
        self.assertAlmostEqual(result["delta_N_eff_total"], v7.DNEFF_PER_RATIO * result["quanta_over_thermal"])
        self.assertAlmostEqual(result["z_eq"], v4.Z_EQ_TARGET, delta=0.004)
        self.assertAlmostEqual(result["modulation_g"], 0.692, delta=0.003)
        self.assertTrue(result["below_project_cut"])
        self.assertFalse(result["within_original_0p25_tolerance"])
        for growth in result["dN_total"].values():
            self.assertAlmostEqual(growth, 74.054, delta=0.001)

    def test_two_methods_agree(self) -> None:
        ref = v6.reference_cycle()
        model = v7.Background(ref)
        trace, end = model.full()
        split = v7.wave_number(0.5, model, trace, end)
        self.assertAlmostEqual(v7.wave_number_direct(0.5, model, trace, end) / split, 1, delta=0.005)

    def test_phi_quanta_two_systems_agree(self) -> None:
        ref = v6.reference_cycle()
        model = v7.Background(ref)
        trace, end = model.full()
        for k, expected in ((0.1, 32.9), (1.0, 10.6), (2.74, 0.338)):
            pair = v8.phi_number(k, model, trace, end)
            self.assertAlmostEqual(pair / expected, 1, delta=0.02)
            self.assertAlmostEqual(v8.phi_number(k, model, trace, end, "comoving") / pair, 1, delta=1e-4)

    def test_benchmark_radiation_slightly_exceeds_the_cap(self) -> None:
        ref = v6.reference_cycle()
        model = v7.Background(ref)
        trace, end = model.full()
        exponents = np.arange(-8, 7) / 8
        spectrum = v7.quanta_energy(exponents, [v8.phi_number(10.0**e, model, trace, end) for e in exponents])
        per_charge = v7.DNEFF_PER_RATIO / v7.radiation_charge(ref, 0.0)
        phi = per_charge * float(trapezoid(spectrum, exponents * math.log(10)))
        self.assertAlmostEqual(phi, 0.3045, delta=0.006)
        self.assertGreater(phi + 0.0077, v8.DNEFF_CAP_V4)
        self.assertLess(phi, 1.1 * v8.DNEFF_CAP_V4)

    def test_radiation_scales_with_coupling(self) -> None:
        ref = v6.reference_cycle()
        ratio = v7.radiation_charge(ref, math.log(0.1)) / v7.radiation_charge(ref, 0.0)
        self.assertAlmostEqual(ratio, 0.1, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
