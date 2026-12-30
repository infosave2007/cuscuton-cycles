"""Vacuum crossing, short-wave occupations and the chi integration grid."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import trapezoid

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import research_lqc_cuscuton_v6_full_cycle as v6  # noqa: E402
import research_lqc_cuscuton_v7_origin_structure as v7  # noqa: E402


def chi(phi):
    return v7.kinetic_factor(phi, 0.0107)[:2]


class TestWaveNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ref = v6.reference_cycle()
        cls.model = v7.Background(cls.ref)
        cls.trace, cls.end = cls.model.full()

    def test_vacuum_at_crossing_not_trace_node(self) -> None:
        for factor, grid in ((v7.free_field, np.arange(-32, 12) / 16), (chi, np.arange(-80, 13) / 16)):
            def rate(y, b):
                return max(abs(b["H"]), abs(b["H"] + factor(y[0])[1] * b["v"]))

            for e in grid:
                k = 10.0**e * math.exp(self.end[5])
                branch, y = v7.wave_start(self.model, self.trace, k, v7.QUANTA_DEPTH, rate)
                self.assertEqual(branch, "density")
                b = self.model.background(y, branch, -1.0)
                self.assertAlmostEqual(k * math.exp(-y[5]) / rate(y, b), 3000.0, delta=1e-6)

    def test_no_fallback_to_bounce(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "No vacuum crossing"):
            v7.wave_start(self.model, self.trace, 1.0, 3000.0, lambda y, b: 0.0)

    def test_first_riccati_trial_step_is_finite(self) -> None:
        with np.errstate(invalid="raise", over="raise"):
            power = v7.chi_power(310 * self.ref["k0"], 0.03, self.trace, self.end, self.model)[1]
        self.assertAlmostEqual(power / 3.2396064e-6, 1, delta=1e-5)

    def test_tail_occupations_and_deeper_vacuum(self) -> None:
        for factor, k in ((v7.free_field, 10.0**(11 / 16)), (chi, 10.0**0.75)):
            with self.subTest(k=k):
                args = k, self.model, self.trace, self.end, factor
                split = v7.wave_number(*args)
                self.assertAlmostEqual(v7.wave_number_direct(*args) / split, 1, delta=1e-4)
                deeper = v7.wave_number(*args, start_depth=6000.0)
                self.assertAlmostEqual(deeper / split, 1, delta=2e-3)

    def test_chi_grid_refinement_keeps_both_endpoints(self) -> None:
        # Replace only the ODE solves to exercise the actual grid and quadrature cheaply.
        def number(k, *args):
            return math.exp(-k**2)

        with patch.object(v7, "wave_number", number), patch.object(v7, "wave_number_direct", number):
            result = v7.chi_quanta(self.ref, self.trace, self.end, self.model, 0.0107)
        grid = np.log10(result["k_over_a_bounce"])
        np.testing.assert_allclose(grid, np.linspace(-5, 0.75, 93), atol=1e-14)
        for step, key in ((1, "delta_N_eff_benchmark"), (2, "delta_N_eff_half_resolution")):
            expected = trapezoid(result["delta_N_eff_per_lnk"][::step], grid[::step] * math.log(10))
            self.assertAlmostEqual(result[key] / expected, 1, places=12)


if __name__ == "__main__":
    unittest.main()
