"""Offline checks of the next-bounce bath reset and one-step charge accounting."""

import json
import math
import sys
import unittest
from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

from likelihood import production_closure as production  # noqa: E402


class TestProductionClosure(unittest.TestCase):
    def test_wave_window_resets_pressure_only_after_bounce(self):
        class LateBath:
            start = -35.0

            @staticmethod
            def rate(n):
                return float(n > 0)

        ref = {"params": {"V_DE": 1e-111, "c_gam_r": 3e-7, "f_mat": 4e-24}, "x_s": 2e-111,
               "c_de": 1.94, "N_today": 63, "rho_r0": 2e-9}
        old = production.closure.ThermalCycle(ref, LateBath())
        window = production.pivot.WaveWindow(old, 66.0)
        state = [41.3, 1.0, math.log(1e-4), math.log(1e-24), 0, 67.0]
        self.assertEqual(window.flow(state, "density", -1), old.flow(state, "density", -1))
        self.assertGreater(old.background(state, "density")["trace"], 0)
        fresh = production.pivot.v7.Background(ref)
        fresh.potential = old.potential
        b, rates, wd = window.flow(state, "density")
        expected, early_rates, early_wd = fresh.flow(state, "density")
        self.assertEqual(b, {**expected, "trace": 0.0})
        self.assertEqual((rates, wd), (early_rates, early_wd))
        self.assertEqual(window.potential(20.8), old.potential(20.8))
        state[5] = 66 + 63 - 35
        with self.assertRaisesRegex(RuntimeError, "entropy release"):
            window.flow(state, "density")

    def test_recorded_production(self):
        data = json.loads(production.OUTPUT.read_text())
        source = json.loads(production.bridge.OUTPUT.read_text())
        point = source["points"][data["point"]]
        fixed = source["production_check"]["components"]
        calibrations = json.loads(production.pivot.OUTPUT.read_text())["rows"]
        self.assertEqual(data["frozen_Q"], point["charge_injected_each_bounce"])
        self.assertEqual(data["frozen_delta_N_eff"], point["delta_N_eff_total"])
        self.assertEqual(len(data["rows"]), 2)
        self.assertEqual(len(data["rows"]), len(calibrations))
        for row, pivot in zip(data["rows"], calibrations):
            for key in ("model", "kinetic_exponent_shift_delta", "release_start_ln_a"):
                self.assertEqual(row[key], pivot[key])
            self.assertGreater(row["max_N_after_bounce_sampled"], 0)
            self.assertLess(row["max_N_after_bounce_sampled"], row["entropy_release_N"])
            parts = row["components"]
            self.assertEqual({k: v["modes"] for k, v in parts.items()}, {"phi": 39, "gravitons": 44, "chi": 93})
            for k, value in parts.items():
                self.assertLess(abs(value["coarse_over_full"] - 1), 0.01)
                self.assertAlmostEqual(value["charge"] / fixed[k]["charge"], value["over_previous_integral"])
                self.assertAlmostEqual(value["delta_N_eff"] / point["delta_N_eff"][k], value["over_frozen"])
            total = sum(v["charge"] for v in parts.values())
            self.assertAlmostEqual(total / data["frozen_Q"], row["total_over_injected"])
            self.assertAlmostEqual(row["delta_N_eff"] / data["frozen_delta_N_eff"], row["total_over_injected"])
            self.assertAlmostEqual(sum(v["delta_N_eff"] for v in parts.values()), row["delta_N_eff"])


if __name__ == "__main__":
    unittest.main()
