"""Fast checks of the V6 full-cycle perturbations and quantum estimate."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import research_lqc_cuscuton_v6_full_cycle as v6  # noqa: E402


class TestFullCycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ref = v6.reference_cycle()

    def test_symbolic_constraints(self) -> None:
        self.assertEqual(v6.section1_symbolic_system()["energy_constraint_residual"], 0)

    def test_long_wave_curvature_survives_the_cycle(self) -> None:
        model = v6.FullCycle(1e-3 * self.ref["k0"], self.ref["x_s"])
        samples = {"radiation": 30.0, "matter": 59.0}
        y, trace = model.cycle(model.start(self.ref["phi"]), samples=samples)
        self.assertAlmostEqual(y[5], self.ref["dN"], places=6)
        self.assertAlmostEqual(trace[-1]["zeta"][0], 1.0, places=5)
        self.assertAlmostEqual(samples["radiation"]["Phi"][0], -2 / 3, places=6)
        self.assertAlmostEqual(samples["matter"]["Phi"][0], -3 / 5, delta=2e-3)
        self.assertLess(max(max(r["ham"], r["mom"]) for r in trace), 1e-6)

    def test_radiation_transfer_function(self) -> None:
        self.assertLess(v6.radiation_transfer_error(self.ref), 1e-3)


class TestQuantum(unittest.TestCase):
    def test_vacuum_is_insensitive_to_screening(self) -> None:
        for delta0 in (1.0, 0.0):
            row = v6.vacuum_at_turnaround(delta0, 100.0, 1e-8)
            self.assertAlmostEqual(row["lapse_over_shortwave"], 1.0, delta=0.02)


if __name__ == "__main__":
    unittest.main()
