"""Checks of the offline vmf background comparison and scale conventions."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import vmf_background as vmf  # noqa: E402


class TestVmfBackground(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        path = VERIFICATION_DIR / "research_lqc_cuscuton_v8_data_comparison.json"
        point = json.loads(path.read_text())["section5_radiation_candidate"]
        scaled = dict(point, E_b_GeV=2 * point["E_b_GeV"], modulation_g=2 * point["modulation_g"])
        cls.result = vmf.compare({"candidate": point, "scaling_test": scaled})

    def test_unscreened_bounce_and_negative_control(self) -> None:
        errors = self.result["unscreened_max_abs_errors"]
        self.assertEqual(set(errors), {"dust", "radiation", "stiff"})
        for row in errors.values():
            self.assertEqual(set(row), {"a", "density_ratio", "H_tchar", "dH_dt_tchar2"})
            self.assertLess(max(row.values()), 1e-9)
        control = self.result["screened_control"]["max_abs_errors"]
        self.assertGreater(control["H_tchar"], 0.06)
        self.assertAlmostEqual(control["density_ratio"], 0.1)

    def test_clock_has_a_finite_screening_correction(self) -> None:
        clock = self.result["v9_clock"]
        self.assertAlmostEqual(clock["numeric"], clock["analytic"], places=10)
        base = 2 * math.pi / math.sqrt(3)
        self.assertGreater(clock["numeric"], base)
        # At x_s=1e-6 the unscaled Bessel function overflows. Check the leading boundary layer.
        x_s = 1e-6
        correction = vmf.clock_advance(0.3, x_s) - base
        leading = 4 * 0.3 * math.sqrt(math.pi * x_s / 3)
        self.assertAlmostEqual(correction / leading, 1, places=6)

    def test_pivot_amplitude_and_distinct_density_conventions(self) -> None:
        ratios = self.result["scale_ratios"]
        point, scaled = ratios["candidate"], ratios["scaling_test"]
        self.assertAlmostEqual(point["sigma_chi_over_W0"] / 1e14, 7.58172, places=4)
        self.assertAlmostEqual(point["E_b4_over_B"] / point["E_b4_over_W04"], 4 / 1.05)
        self.assertAlmostEqual(scaled["sigma_chi_over_W0"] / point["sigma_chi_over_W0"], 0.5)
        self.assertAlmostEqual(scaled["E_b4_over_B"] / point["E_b4_over_B"], 16)
        json.dumps(self.result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
