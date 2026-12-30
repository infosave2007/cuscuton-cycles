"""No CAMB or CLASS needed: use the saved V5 entry and an independent V6 check."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from likelihood import e1_transport as run  # noqa: E402


class TestE1Transport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = run.region.bridge.read_json(run.OUTPUT)
        cls.source = run.region.bridge.read_json(run.screen.OUTPUT)
        cls.entry = cls.source["after_50"]["V5"][-1]

    def test_ensemble_not_reset(self):
        data = self.data
        self.assertEqual(tuple(data["H_over_H_in"]), run.H)
        self.assertEqual(tuple(data["x_over_x_s_expansion"]), run.SURFACES)
        self.assertAlmostEqual(data["entry_N_after_today"], self.entry["N_after_today"])
        self.assertLess(data["max_abs_V5_mesh_error"], 1e-5)
        for row, k, peak in zip(data["rows"], run.region.K_V5, self.entry["path_peaks"], strict=True):
            self.assertEqual(row["k_over_a_in_H_in"], k)
            self.assertAlmostEqual(row["V5_mesh_peak"], peak, delta=1e-5)
            self.assertGreaterEqual(row["scalar"]["path_max"], row["V5_mesh_peak"] - 1e-12)
            np.testing.assert_allclose(row["delta_N"], data["rows"][0]["delta_N"], atol=1e-6)
            for q in ("scalar", "total"):
                self.assertEqual(len(row[q]["ratios"]), len(run.H))
                self.assertAlmostEqual(row[q]["ratios"][0], 1.)
                self.assertGreaterEqual(row[q]["path_max"] + 1e-9, max(row[q]["ratios"]))
        self.assertLess(data["local_peaks"]["scalar"]["peak"], 1.6)
        self.assertGreater(data["local_peaks"]["total"]["peak"], 3.9)

    def test_distinct_rms_denominators_and_identical_curvature_at_H_zero(self):
        v = self.entry["v_over_H"]
        P = v**2 + 4 * self.entry["rho_r_over_H2"] / 3 + self.entry["rho_m_over_H2"]
        for row in self.data["rows"]:
            a, b = run.v5.cuscuton_frame_norm(row["k_over_a_in_H_in"]**2, v, 1.)
            values = []
            for name, factor in (("scalar", 1 / v), ("total", v / P)):
                start = math.hypot(factor / a, 1 / b) / math.sqrt(2)
                self.assertAlmostEqual(row[name]["initial_rms"], start)
                values.append(start * row[name]["ratios"][run.H.index(0.)])
            self.assertAlmostEqual(*values, delta=1e-8)

    def test_total_peak_with_independent_shear_evolution(self):
        """V6 evolves shear and scalar momentum explicitly. Use H as time."""
        k = .9
        sample, = [r for r in self.data["rows"] if r["k_over_a_in_H_in"] == k]
        bg = self.source["profile"]["initial_background"]
        point = run.region.bridge.read_json(run.region.bridge.OUTPUT)["points"]["E1_1"]
        x0 = run.region.v8.today_x(bg["H0_target"] / 100) * (run.region.v4.E_B_BENCH_GEV / point["E_b_GeV"])**4
        h2 = 10 * bg["x_s_over_x0"] * x0 / 3
        potential = run.region.v4.make_periodic_hbb_potential(V_DE=bg["V_DE"], c_de=bg["c_de"])

        def slope(phi):
            return potential(phi)[1] / h2

        def rhs(h, y):
            phi, v, n = y[:3]
            rr = self.entry["rho_r_over_H2"] * math.exp(-4 * n)
            rm = self.entry["rho_m_over_H2"] * math.exp(-3 * n)
            dh = -(v**2 / 2 + 2 * rr / 3 + rm / 2) / (1 + 2 * math.exp(-10 * h**2))
            vp, vpp = slope(phi), (slope(phi + 1e-5) - slope(phi - 1e-5)) / 2e-5
            rates, _ = run.region.v6.exchange_rates(h, (k * math.exp(-n))**2, v, vp, vpp,
                                                     rr, rm, 0., 0., y[3:].reshape(8, 2))
            return np.r_[v, -3 * h * v - vp, h, np.ravel(rates)] / dh

        phi, v = self.entry["phi_mod_P"], self.entry["v_over_H"]
        state = np.zeros((8, 2))
        state[[0, 2]] = np.eye(2) / run.v5.cuscuton_frame_norm(k**2, v, 1.)
        state[1] = (2 * k**2 * state[2] - slope(phi) * state[0]) / v
        state[7] = 3 * v * state[0] / (2 * k**2)
        h = sample["total"]["H_at_max"]
        sol = solve_ivp(rhs, (1., h), np.r_[phi, v, 0., state.ravel()], method="DOP853", rtol=1e-10, atol=1e-13)
        self.assertTrue(sol.success)
        y = sol.y[:, -1]
        n = y[2]
        P = y[1]**2 + 4 * self.entry["rho_r_over_H2"] * math.exp(-4 * n) / 3
        P += self.entry["rho_m_over_H2"] * math.exp(-3 * n)
        _, _, z, _, _, _, _, shear = y[3:].reshape(8, 2)
        curvature = z - 2 * h * (k * math.exp(-n))**2 * shear / (3 * P)
        rms = np.linalg.norm(curvature) / math.sqrt(2)
        self.assertAlmostEqual(rms / sample["total"]["initial_rms"], sample["total"]["path_max"], delta=1e-6)


if __name__ == "__main__":
    unittest.main()
