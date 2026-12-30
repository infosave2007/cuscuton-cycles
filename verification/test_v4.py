"""Regression tests for the physical events used by the V4 diagnostics."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

from scipy.integrate import quad

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import research_lqc_cuscuton_v4_hot_big_bang as v4  # noqa: E402


class TestBackground(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run = v4.simulate_hbb_cycles(n_cycles=2, extract_w0_wa=True)
        if not run["closed"]:
            raise RuntimeError(run)
        cls.cycle = run["cycles"][-1]

    def test_today_matches_fraction_density_and_equality(self):
        c = self.cycle
        x, xs = c["x_today"], c["x_s"]
        rho = x + 2 * xs * (1 - math.exp(-x / xs))
        self.assertAlmostEqual(c["rho_phi_today"] / rho, 0.69, places=9)
        self.assertAlmostEqual(c["rho_phi_today"] * (2.2e16 / 2.25e-12)**4, 1.0, places=6)
        self.assertAlmostEqual(x / xs, 1000, delta=0.001)
        self.assertAlmostEqual(math.expm1(c["N_today"] - c["N_equality"]), 3413.6, delta=0.01)
        self.assertLess(c["turnaround_constraint_error"], 1e-5)
        self.assertLess(-1.0, c["w0"])
        self.assertLess(c["wa"], 0.0)

    def test_radiation_temperature_and_peak(self):
        c = self.cycle
        for tag, key in [("reh", "rho_reh"), ("peak", "rho_r_peak")]:
            temperature = c[f"T_{tag}_GeV"]
            density = math.pi**2 * 106.75 / 30 * (temperature / 2.2e16)**4
            self.assertAlmostEqual(density / c[key], 1.0, places=11)
        self.assertAlmostEqual(c["T_reh_GeV"] / 4.14537e10, 1, places=5)
        self.assertAlmostEqual(c["T_peak_GeV"] / 1.20154e14, 1, places=5)
        self.assertTrue(0 < c["dN_at_rho_r_peak"] < c["N_kination"])

    def test_phases_are_stable_under_step_refinement(self):
        run = v4.simulate_hbb_cycles(n_cycles=2, expansion_max_step=0.05)
        self.assertTrue(run["closed"])
        c = run["cycles"][-1]
        v4.check_return_map(c, self.cycle)
        self.assertAlmostEqual(c["N_expansion"] + c["N_contraction"], c["dN_total"], places=10)
        self.assertAlmostEqual(
            sum(c[key] for key in ("N_kination", "N_radiation", "N_matter", "N_dark_energy",
                                   "N_late_kinetic", "N_expansion_after_s2")),
            c["N_expansion"], places=10,
        )
        for key in ("N_kination", "N_radiation", "N_matter", "N_dark_energy",
                    "T_reh_GeV", "T_peak_GeV", "z_eq_est", "rho_phi_today"):
            self.assertAlmostEqual(c[key] / self.cycle[key], 1.0, delta=1e-5, msg=key)

    def test_quanta_are_recreated_but_not_counted_as_heat(self):
        charge = 2.4e-9
        run = v4.simulate_hbb_cycles(n_cycles=3, quanta_per_bounce=charge, record_trace=True)
        self.assertTrue(run["closed"])
        for row in run["cycles"]:
            first = next(p for p in run["trace"] if p[0] == row["cycle"])
            self.assertAlmostEqual(first[2], 1.0, delta=1e-9)
            self.assertAlmostEqual(first[3] / charge, 1.0, places=10)
            self.assertLess(row["T_peak_thermal_GeV"], row["T_peak_GeV"])
            thermal_fraction = (row["T_reh_thermal_GeV"] / row["T_reh_GeV"])**4
            expected = 1 - charge * math.exp(-4 * row["N_kination"]) / row["rho_reh"]
            self.assertAlmostEqual(thermal_fraction, expected, places=8)
        v4.check_return_map(run["cycles"][2], run["cycles"][1])

    def test_invalid_radiation_is_rejected(self):
        for q in (-1e-9, math.nan, math.inf, 1.0):
            with self.subTest(q=q), self.assertRaises(ValueError):
                v4.simulate_hbb_cycles(quanta_per_bounce=q)

    def test_slow_turnaround_is_not_a_missing_cycle(self):
        run = v4.simulate_hbb_cycles(n_cycles=3, phi0_shift=-1.31)
        self.assertTrue(run["closed"])
        first, _, third = run["cycles"]
        self.assertLess(first["dN_total"], 0.0)
        self.assertAlmostEqual(third["dN_total"], self.cycle["dN_total"], delta=1e-3)
        v4.check_return_map(third, self.cycle)

    def test_return_map_checks_fluids_even_at_tiny_densities(self):
        for key in ("rho_r_bounce", "rho_m_bounce"):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, key):
                v4.check_return_map({**self.cycle, key: 2 * self.cycle[key]}, self.cycle)

    def test_temperature_is_not_a_joint_filter(self):
        valid = {**self.cycle, "c_gam_r": 3e-8, "regime": "HBB_eras_present", "peak_below_0p2_Mstar": True}
        rows = [
            valid,
            {**valid, "c_gam_r": 7e-8, "z_eq_est": 3587.0},
            {**valid, "c_gam_r": 4e-12, "regime": "incomplete_HBB", "rho_phi_today": None, "z_eq_est": None},
            {**valid, "c_gam_r": 9e-8, "peak_below_0p2_Mstar": False},
        ]
        background = {"benchmark_E_b_GeV": 2.2e16, "reheating_phase_diagram": rows}
        estimates = v4.section2_two_sided_treh_eb_window(alpha_pk=0.41)
        result = v4.check_reheating_samples(background, estimates)
        self.assertTrue(all(row["in_conditional_temperature_window"] for row in rows))
        self.assertEqual(result["sampled_c_gam_r_passing"], [3e-8])

    def test_displaced_phase_is_forgotten_in_one_cycle(self):
        phase = self.cycle["phi_bounce_mod_P"]
        for shift in (-0.2, 0.2):
            with self.subTest(shift=shift):
                first, second = v4.simulate_hbb_cycles(n_cycles=2, phi0_shift=phase + shift)["cycles"]
                self.assertNotAlmostEqual(first["dN_total"], self.cycle["dN_total"], places=3)
                self.assertLess(abs(first["phi_bounce_mod_P"] - phase), v4.RETURN_PHASE_TOL)
                v4.check_return_map(second, self.cycle)

    def test_refit_restores_targets_away_from_the_benchmark(self):
        raw = v4.simulate_hbb_cycles(n_cycles=2, c_gam_r=1e-9)["cycles"][-1]
        self.assertGreater(abs(raw["rho_phi_today"] / v4.RHO_DE_TARGET - 1), 0.1)
        amplitude, branching, fitted = v4.calibrate_hbb(c_gam_r=1e-9)
        self.assertNotAlmostEqual(amplitude / v4.V_DE_BENCH, 1.0, places=1)
        self.assertNotAlmostEqual(branching / v4.F_MAT_BENCH, 1.0, places=1)
        self.assertAlmostEqual(fitted["rho_phi_today"] / v4.RHO_DE_TARGET, 1.0, places=5)
        self.assertAlmostEqual(fitted["z_eq_est"], v4.Z_EQ_TARGET, delta=0.01)

    def test_weak_coupling_without_de_era_is_reported(self):
        with self.assertRaises(v4.NoDarkEnergyToday):
            v4.calibrate_hbb(c_gam_r=1e-11)

    def test_unscreened_background_cannot_define_screening_entrance(self):
        with self.assertRaisesRegex(ValueError, "requires IR screening"):
            v4.simulate_hbb_cycles(use_ir_screening=False, capture_turnaround=True)


class TestGWIntegral(unittest.TestCase):
    def test_matches_log_frequency_quadrature(self):
        for slope in (1, 3):
            peak, integral = v4.gw_energy_estimate(1e14, 1e11, slope)
            # f_reh = 1; f_b/f_reh = (H_b/H_reh)^(2/3) = 100.
            end = math.log(100)
            below = quad(lambda u: math.exp(2*u - slope*end), -math.inf, 0)[0]
            above = quad(lambda u: math.exp(slope*(u-end)), 0, end)[0]
            self.assertAlmostEqual(integral / peak, below + above, places=10)
        peak, integral = v4.gw_energy_estimate(1e14, 1e14)
        self.assertAlmostEqual(integral / peak, 0.5)
        with self.assertRaises(ValueError):
            v4.gw_energy_estimate(1e11, 1e14)


if __name__ == "__main__":
    unittest.main()
