"""Offline checks of the shared DESI geometry and scale profiling."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import vmf_bao  # noqa: E402


class TestVMFBAO(unittest.TestCase):
    def test_same_bundle_as_v8(self):
        fits = json.loads((VERIFICATION_DIR / "data/v8_likelihood_fits.json").read_text())
        result = vmf_bao.compare({})
        self.assertEqual(result["n_desi_points"], 13)
        self.assertEqual(result["bundle_sha256"], fits["sha256"]["planck2018_plik_lite_lensing_desi_dr2.npz"])

    def test_f109_controls(self):
        controls = vmf_bao.compare({})["controls"]
        self.assertEqual(len(controls), 6)
        fixed_om = "NVG_F19_at_F80_Om"
        self.assertAlmostEqual(controls[fixed_om]["chi2"], 17.0060743048, delta=1e-8)
        for name, row in controls.items():
            if name != fixed_om:
                self.assertAlmostEqual(row["chi2_at_source_h_rd"], row["source_chi2"], delta=1e-8)
                self.assertLessEqual(row["chi2"], row["chi2_at_source_h_rd"] + 1e-10)
        lcdm = controls["Planck_F80_LCDM_fixed"]
        self.assertAlmostEqual(lcdm["source_h_rd_Mpc"], 0.6817371 * 147.09)
        self.assertAlmostEqual(lcdm["chi2"], 10.84823189, delta=1e-7)

    def test_analytic_coasting_history(self):
        # E=1+z: known distances, with D_H before D_M in the last pair.
        N = np.linspace(-1.3, 0, 30)
        result = vmf_bao.compare({"coasting": (N, np.exp(-N))})
        json.dumps(result, allow_nan=False)
        row = result["models"]["coasting"]
        data = json.loads(vmf_bao.DATA.read_text())
        z = np.array(data["desi_z"])
        dm, dh = np.log1p(z), 1 / (1 + z)
        shape = np.r_[np.cbrt(z[0] * dm[0] ** 2 * dh[0]),
                      np.column_stack((dm[1:11:2], dh[1:11:2])).ravel(), dh[-1], dm[-1]]
        residual = shape * (2997.92458 / row["h_rd_Mpc"]) - data["desi_val"]
        weighted = np.linalg.solve(data["desi_cov"], residual)
        self.assertAlmostEqual(row["chi2"], residual @ weighted, delta=1e-9)
        self.assertAlmostEqual(shape @ weighted, 0, delta=1e-9)  # stationary in scale

    def test_invalid_histories(self):
        for N, E in (([-1, 0], [3, 1]), ([-2, -1], [3, 1]), ([-2, -2, 0], [3, 3, 1]),
                     ([-2, 0], [0, 1]), ([-2, 0], [np.nan, 1]), ([-2, 0], [3, 2])):
            with self.subTest(N=N, E=E), self.assertRaises(ValueError):
                vmf_bao.compare({"bad": (N, E)})


if __name__ == "__main__":
    unittest.main()
