"""Fast checks of the V7 loop estimates, light field and collapse."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import research_lqc_cuscuton_v6_full_cycle as v6  # noqa: E402
import research_lqc_cuscuton_v7_origin_structure as v7  # noqa: E402


class TestOriginStructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ref = v6.reference_cycle()
        cls.model = v7.Background(cls.ref)
        cls.trace, cls.end = cls.model.full()

    def test_background_matches_v4(self) -> None:
        self.assertAlmostEqual(self.end[5], self.ref["dN"], places=5)

    def test_kinetic_factor_derivatives_and_period(self) -> None:
        h = 1e-5
        for phi in (10.0, 26.0, 30.0, 33.0, 36.0, 39.9):
            b, bp, bpp = v7.kinetic_factor(phi, 0.01)
            lo, hi = v7.kinetic_factor(phi - h, 0.01), v7.kinetic_factor(phi + h, 0.01)
            self.assertAlmostEqual(bp, (hi[0] - lo[0]) / (2 * h), delta=1e-5 * max(1, abs(bp)))
            self.assertAlmostEqual(bpp, (hi[1] - lo[1]) / (2 * h), delta=1e-5 * max(1, abs(bpp)))
            self.assertAlmostEqual(b, v7.kinetic_factor(phi + v7.PERIOD, 0.01)[0], places=9)

    def test_untuned_spectrum_is_slightly_red(self) -> None:
        lo, hi = (v7.chi_power(m * self.ref["k0"], 0.0, self.trace, self.end, self.model)[1] for m in (50.0, 500.0))
        tilt = 1 + math.log(hi / lo) / math.log(10)
        self.assertGreater(tilt, 0.98)
        self.assertLess(tilt, 0.99)

    def test_damping_removes_old_modes(self) -> None:
        H0 = v7.physical_scales(self.ref)["H0_unit"]
        gains = [v7.reset_gain(self.ref["k0"], self.trace, self.model, m * H0, 0.0) for m in (0.0, 30.0)]
        self.assertGreater(gains[0], 100)
        self.assertLess(gains[1], -100)

    def test_modulated_reheating_is_adiabatic_then_perturbs_dark_energy(self) -> None:
        model = v7.ModulatedCycle(0.01 * self.ref["k0"], self.ref["x_s"], 1e-8)
        samples = {"radiation": 30.0, "today": self.ref["N_today"]}
        model.cycle(model.start(self.ref["phi"]), stop_N=self.ref["N_today"] + 0.01, samples=samples)
        self.assertAlmostEqual(samples["radiation"]["zeta"][1], 0.25, places=6)
        self.assertLess(abs(samples["radiation"]["entropy"][1]), 1e-6)
        self.assertAlmostEqual(samples["today"]["zeta"][1], 0.75, delta=0.01)

    def test_collapse_threshold(self) -> None:
        collapse = v7.Collapse(self.trace, self.model, self.ref["N_today"])
        self.assertAlmostEqual(collapse.threshold(-math.log(4)), 1.686, delta=2e-3)


if __name__ == "__main__":
    unittest.main()
