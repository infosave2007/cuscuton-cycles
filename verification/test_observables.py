"""Independent controls for the V2/V3 lattice diagnostics and spectrum handoff."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import cuscuton_common as common  # noqa: E402
import research_lqc_cuscuton_v2_complete as v2  # noqa: E402
import research_lqc_cuscuton_v3_observables as v3  # noqa: E402


class TestLatticeDiagnostics(unittest.TestCase):
    def test_comoving_density_cancels_pure_time_shift(self):
        dt = np.array([-0.01, 0.0, 0.01])
        for H, phidot in [(-0.23, 0.31), (0.27, -0.48)]:
            rho_dot = -3.0 * H * phidot**2
            comoving = v3.comoving_density(rho_dot * dt, phidot * dt, H, phidot)
            np.testing.assert_allclose(comoving, 0.0, atol=1e-18)

    def test_gradient_energy_includes_nyquist_mode(self):
        x = np.arange(8)
        # A Nyquist cosine of amplitude 1 and a resolved cosine of amplitude 2,
        # with different constant offsets and different scale factors.
        modes = np.column_stack([(-1.0)**x, 2.0 * np.cos(np.pi * x / 2)])
        lap = -modes * [np.pi**2, (np.pi / 2)**2]
        phi = modes + [3.0, -4.0]
        grad = v2.gradient_energy_1d(phi, lap, np.array([1.0, 0.25]))
        np.testing.assert_allclose(grad, [np.pi**2 / 2, np.pi**2 / 16], rtol=1e-14)
        self.assertAlmostEqual(v2.gradient_energy_1d(phi[:, 0], lap[:, 0], 1.0), grad[0])


class TestV2Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture.json"
        k, a_b = 0.009, 0.4
        eb, tr = common.E_B_BENCH_GEV, common.T_REH_BENCH_GEV
        base = common.compute_cmb_pivot_efolds(eb, tr, k_num=0.01)
        shift = base["dN_pivot"] + math.log(k / (0.01 * a_b))
        self.spectrum = {
            "spectrum_schema_version": 2,
            "pivot_benchmark_E_b_GeV": eb,
            "pivot_benchmark_T_reh_GeV": tr,
            "reference_mode_k": k,
            "reference_q_over_pi": 0.35,
            "a_bounce_for_a_init_1": a_b,
            "fitted_n_s_adiabatic_R": 0.965,
            "fitted_n_t": 2.2,
            "modes": [
                {"k": k * 2, "P_R": 0.04 * 2**-0.035, "P_tensor": 4e-5 * 2**2.2},
                {"k": k, "P_R": 0.04, "P_tensor": 4e-5},
            ],
            "cmb_pivot_extrapolation": common.extrapolate_cmb_observables(0.04, 4e-5, 0.965, 2.2, shift),
        }

    def run_scale_test(self):
        artifact = {
            "model_status": "standalone_screened_lqc_cuscuton_v2_complete_not_NVG",
            "section3_dynamic_2field_conversion": self.spectrum,
        }
        self.path.write_text(json.dumps(artifact), encoding="utf-8")
        with patch.object(v3, "resolve_input_json", return_value=self.path):
            return v3.section3_physical_scale_and_khronometric_window()

    def test_uses_actual_reference_mode_and_bounce_normalization(self):
        result = self.run_scale_test()
        self.assertEqual(result["source_spectrum"]["k"], 0.009)
        self.assertAlmostEqual(result["cmb_pivot_extrapolated_scale"]["dN_pivot"],
                               self.spectrum["cmb_pivot_extrapolation"]["dN_pivot"], places=12)

    def test_missing_and_outdated_spectrum_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError, "Missing required V2"):
            v3.load_v2_spectrum(self.path)
        del self.spectrum["spectrum_schema_version"]
        with self.assertRaisesRegex(RuntimeError, "outdated V2"):
            self.run_scale_test()

    def test_wrong_mode_nonfinite_or_stale_fit_rejected(self):
        self.spectrum["reference_mode_k"] = 0.01
        with self.assertRaisesRegex(RuntimeError, "reference mode"):
            self.run_scale_test()
        self.spectrum["reference_mode_k"] = 0.009
        self.spectrum["modes"][0]["P_R"] = math.nan
        with self.assertRaisesRegex(RuntimeError, "Invalid V2 mode"):
            self.run_scale_test()
        self.spectrum["modes"][0]["P_R"] = 0.03
        with self.assertRaisesRegex(RuntimeError, "Inconsistent V2 fitted_n_s"):
            self.run_scale_test()

    def test_tiny_pivot_value_must_match_relatively(self):
        self.spectrum["cmb_pivot_extrapolation"]["r_cmb"] *= 2
        with self.assertRaisesRegex(RuntimeError, "pivot result: r_cmb"):
            self.run_scale_test()


if __name__ == "__main__":
    unittest.main()
