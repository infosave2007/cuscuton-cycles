"""Fast checks of the V8 late-time solver, complete cycle, gravitons and recorded fits."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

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
    def test_two_methods_agree(self) -> None:
        ref = v6.reference_cycle()
        model = v7.Background(ref)
        trace, end = model.full()
        split = v8.graviton_number(0.5, model, trace, end)
        self.assertAlmostEqual(v8.graviton_number_direct(0.5, model, trace, end) / split, 1, delta=0.005)

    def test_radiation_scales_with_coupling(self) -> None:
        ref = v6.reference_cycle()
        ratio = v8.radiation_charge(ref, math.log(0.1)) / v8.radiation_charge(ref, 0.0)
        self.assertAlmostEqual(ratio, 0.1, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
