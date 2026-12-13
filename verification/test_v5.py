"""Fast checks of the V5 fluid system and nonlinear turnaround."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import research_lqc_cuscuton_v5_turnaround as v5  # noqa: E402


class TestFluidSystem(unittest.TestCase):
    def test_symbolic_identities(self) -> None:
        self.assertEqual(v5.section1_symbolic_fluid_system()["scalar_energy_residual"], 0)

    def test_finite_at_turnaround(self) -> None:
        for K in (0.0, 1.0, 1e10):
            rates, alpha = v5.fluid_rates(0.0, K, 0.7, -0.2, 0.1, 0.3, (1.0, 0.5, 0.1, 0.2, 0.3, 0.4))
            self.assertTrue(np.all(np.isfinite([*rates, alpha])))


class TestNonlinearTurnaround(unittest.TestCase):
    def setUp(self) -> None:
        self.start = v5.expanding_start(0.3, 1e-2, 0.0)
        self.model = v5.PlaneSymmetricTurnaround(1.0, 0.3, 1e-2, v5.linear_potential(0.0), 48)

    def test_homogeneous_data_stay_homogeneous(self) -> None:
        row = self.model.run(self.start, 0.0, 1.0)
        self.assertLess(row["kinetic_contrast_exit"], 1e-10)
        self.assertAlmostEqual(row["min_lapse"], 1.0, places=8)

    def test_constraints_for_large_inhomogeneity(self) -> None:
        row = self.model.run(self.start, 0.2, 1.0)
        self.assertGreater(row["density_spread_over_Y_at_H0"], 0.3)
        self.assertLess(max(row["hamiltonian_error"], row["momentum_error"]), 1e-7)

    def test_constraint_monitor_detects_bad_data(self) -> None:
        self.model.run(self.start, 0.1, 1.0)
        y = self.model.final.copy()
        y[4 + 3 * 48:4 + 4 * 48] += 1e-3 * np.sin(self.model.x)
        self.assertGreater(self.model.evaluate(y)[4], 1e-5)

    def test_impossible_initial_data_are_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Initial data"):
            self.model.run(self.start, 1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
