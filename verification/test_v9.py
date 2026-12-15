"""Fast checks of the V9 action, linear constraint and recorded posteriors."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import research_lqc_cuscuton_v8_data_comparison as v8  # noqa: E402
import research_lqc_cuscuton_v9_action_posteriors as v9  # noqa: E402


class TestAction(unittest.TestCase):
    def test_equations_follow_from_the_action(self) -> None:
        self.assertEqual(set(v9.minisuperspace().values()), {"0"})

    def test_potential_reproduces_the_law(self) -> None:
        out = v9.reconstruction()
        residuals = [v for k, v in out.items() if k.endswith("residual")]
        self.assertEqual(len(residuals), 6)
        self.assertEqual(set(residuals), {"0"})

    def test_action_gives_the_bounce(self) -> None:
        # At the bounce the law has 2Hdot=+(rho+p); the action with the wrong sign of mu^2 would give -3(rho+p).
        law, action = v9.reconstruction()["bounce_2Hdot_law_and_action_for_unit_rho_plus_p"]
        self.assertAlmostEqual(law, action, places=12)
        self.assertGreater(law, 0.99)

    def test_potential_is_single_valued_for_strong_screening(self) -> None:
        self.assertGreater(v9.one_cycle_potential(1.0, 0.05)["Psi_range_per_half_period"], 0)

    def test_linear_constraint(self) -> None:
        out = v9.cuscuton_constraint()
        self.assertEqual((out["divergence_residual"], out["solution_residual"]), ("0", "0"))


class TestRecord(unittest.TestCase):
    def test_all_data_sets_recorded_for_all_models(self) -> None:
        recorded = v9.load_posteriors()
        keys = {(r["model"], r["delta0"], r["data"]) for r in recorded["posteriors"]}
        combinations = v8.load_fits()["data_combinations"]
        self.assertEqual(keys, {(m, d, c) for m, d in (("lcdm", None), ("strong_screening", 1.0), ("strong_screening", 0.3))
                                for c in combinations})

    def test_toys_use_the_recorded_fits(self) -> None:
        s4 = v9.section4_significance(v9.load_posteriors())
        self.assertEqual(len(s4["rows"]), 5)
        self.assertEqual(len(s4["ensembles"]), 10)

    def test_no_crossing_without_screening(self) -> None:
        w0, w1, z = v9.describe(v8.late_universe(0.31, 0.677, 1.3, 1e-3))
        self.assertGreater(min(w0, w1), -1)
        self.assertTrue(math.isnan(z))


if __name__ == "__main__":
    unittest.main()
