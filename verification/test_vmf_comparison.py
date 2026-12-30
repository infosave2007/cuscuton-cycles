"""Cross-repository checks without a vmf checkout or network access."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import vmf_comparison as bridge  # noqa: E402


class TestVMFComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grav, cls.chi, cls.original = bridge.inputs()
        cls.grid = bridge.read_json(bridge.GRID)
        cls.screen = bridge.screen(cls.grid, cls.grav, cls.chi)

    def test_screen_on_archived_grid(self):
        self.assertEqual(self.screen["counts"], {"all": 91, "archived_V4": 82, "also_g": 24, "also_radiation": 8})
        self.assertEqual([(p["energy"], p["coupling"]) for p in self.screen["selected"]],
                         [(1.5e16, 3e-7), (1.5e16, 3.680538e-7)])
        self.assertAlmostEqual(self.screen["approx_response_cut_delta_N_eff"], bridge.v8.DNEFF_PER_RATIO / 249)
        # One thermal charge and two tensor polarizations, without adding the scalar twice.
        self.assertAlmostEqual(self.screen["charge_over_hbar"]["gravitons"], 0.03082329, delta=1e-7)
        self.assertAlmostEqual(self.screen["charge_over_hbar"]["phi"], 1.218366, delta=1e-6)
        self.assertEqual(self.screen, bridge.screen(dict(self.grid, rows=self.grid["rows"][::-1]), self.grav, self.chi))

    def test_bad_input_fails_before_integration(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "a2_grid.json"
            source.write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "audited"):
                bridge.extract_grid(source)
        row = self.grid["rows"][0]
        with self.assertRaisesRegex(RuntimeError, "Invalid E1 row"):
            bridge.screen(dict(self.grid, rows=[row, row]), self.grav, self.chi)
        for bad in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                bridge.v8.solve_radiation_point(self.grav, self.chi, bad, 1e-7)

    def test_local_units_do_not_mutate_the_benchmark(self):
        v7 = bridge.v7
        original = v7.HBAR
        model = v7.Background({"x_s": 0.001, "E_b_GeV": 0.5 * bridge.v4.E_B_BENCH_GEV})
        modes = np.array([-1.0, 0.0, 1.0])
        np.testing.assert_allclose(v7.quanta_energy(modes, [1, 2, 3], hbar=model.hbar) * 16,
                                   v7.quanta_energy(modes, [1, 2, 3]), atol=0)
        self.assertEqual(original, v7.HBAR)
        curvature, _ = v7.potential_derivatives(0.4, lambda phi: (phi**2, 2 * phi))
        self.assertAlmostEqual(curvature, 2.0, places=10)

    def test_refit_interior_point_on_corrected_background(self):
        point, ref, _ = bridge.v8.solve_radiation_point(self.grav, self.chi, 1.5e16, 3e-7)
        self.assertAlmostEqual(point["delta_N_eff_total"], 0.006945, delta=1e-5)
        self.assertAlmostEqual(point["T_peak_over_ceiling"], 0.946, delta=0.001)
        self.assertFalse(self.original["within_original_0p25_tolerance"])
        response = bridge.response_checks(ref)
        self.assertTrue(response["passes_E1_response"])
        self.assertTrue(response["passes_V7_radiation_second_derivative"])
        self.assertAlmostEqual(response["linear_response"], point["expected_at_fixed_quanta"], delta=1e-6)
        self.assertLess(response["total_radiation_minus_matter_entropy"], -0.001)
        split = bridge.split_checks(ref, point, response)
        self.assertAlmostEqual(split["S_m_thermal"], 0.0, delta=1e-6)
        self.assertAlmostEqual(split["S_Q_thermal"], -0.75, delta=1e-6)
        self.assertAlmostEqual(bridge.phi_freeze(ref), 20.82299785643, delta=1e-7)
        profile = bridge.late_history(ref, 0.005)
        chi2 = bridge.vmf_bao.compare({"interior": profile})["models"]["interior"]["chi2"]
        self.assertAlmostEqual(chi2, 10.70606, delta=0.001)


if __name__ == "__main__":
    unittest.main()
