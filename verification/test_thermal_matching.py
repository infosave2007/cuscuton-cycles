"""Check endpoint normalizations without requiring CAMB or likelihood data."""

import json
import math
import sys
import unittest
from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import thermal_matching as tm  # noqa: E402


class TestThermalMatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = json.loads((VERIFICATION_DIR / "vmf_comparison.json").read_text())["points"]

    def test_density_scales_and_massless_equality(self):
        # CAMB 1.6.0 get_background, TCMB=2.7255, mnu=0, nnu=3.044+Delta,
        # ombh2=0.0224, omch2=0.142221648-ombh2, H0=67.67554.
        equality = {"V8_candidate": 3387.06321, "E1_1": 3396.16546, "E1_2": 3396.75078}
        for name, z in equality.items():
            r = tm.compare(self.points[name])
            self.assertAlmostEqual(r["h_v4"], 0.6767554)
            self.assertAlmostEqual(r["omega_r_h2_v4"], 4.1651042e-5, delta=1e-11)
            self.assertAlmostEqual(r["omega_gamma_h2"], 2.47297533e-5, delta=1e-12)
            self.assertAlmostEqual(r["z_eq_at_v4_matter"], z, delta=0.001)
            self.assertGreater(r["omega_r_relative_gap"], 0)
            json.dumps(r, allow_nan=False)

    def test_entropy_gain_and_two_distinct_matching_conditions(self):
        p = self.points["E1_1"]
        r = tm.compare(p)
        self.assertAlmostEqual(r["quanta_fraction_early"], 0.002423369, delta=1e-9)
        self.assertAlmostEqual(r["quanta_fraction_late"], 0.000931666, delta=1e-9)
        self.assertAlmostEqual(r["thermal_charge_gain"], 2.605002, delta=1e-6)
        # Propagate each charge forward and verify both endpoint prescriptions.
        gain = r["quanta_fraction_early"] / r["quanta_fraction_late"]
        for shift, factor, target in (
            (r["delta_N_at_fixed_radiation"], r["matter_charge_factor_at_fixed_density"], 1),
            (r["matched_delta_N"], r["matched_matter_charge_factor"], 1 + r["omega_r_relative_gap"]),
        ):
            self.assertAlmostEqual(gain * math.exp(-4 * shift), target)
            self.assertAlmostEqual(factor * math.exp(-3 * shift), target)
        self.assertAlmostEqual(r["omega_m_h2_at_fixed_z_eq"] / r["omega_r_h2_cmb"], 1 + p["z_eq"])
        total = 1.002 * (r["matched_H0_km_s_Mpc"] / 100)**2
        self.assertAlmostEqual(total * r["matched_scalar_fraction"], 0.69 * 1.002 * r["h_v4"]**2)
        self.assertAlmostEqual(total * (1 - r["matched_scalar_fraction"]),
                               r["omega_r_h2_cmb"] + r["omega_m_h2_at_fixed_z_eq"])

    def test_zero_charge_does_not_eliminate_the_normalization_gap(self):
        p = dict(self.points["E1_1"], charge_injected_each_bounce=0, quanta_over_thermal=0, delta_N_eff_total=0)
        r = tm.compare(p)
        self.assertEqual(r["quanta_fraction_early"], 0)
        self.assertEqual(r["quanta_fraction_late"], 0)
        self.assertGreater(r["omega_r_relative_gap"], 0)
        self.assertLess(r["N_eff_implied_by_v4"], 3.044)

    def test_reject_inconsistent_charge_or_normalization(self):
        for key, value in (("thermal_charge", 0), ("quanta_over_thermal", 0), ("delta_N_eff_total", 0),
                           ("charge_injected_each_bounce", -1), ("z_eq", math.nan)):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                tm.compare({**self.points["E1_1"], key: value})


if __name__ == "__main__":
    unittest.main()
