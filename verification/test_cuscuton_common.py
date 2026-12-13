"""Unit tests for shared physics kernels and helpers in verification/cuscuton_common.py."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

from cuscuton_common import (  # noqa: E402
    E_B_BENCH_GEV,
    T_REH_BENCH_GEV,
    compute_cmb_pivot_efolds,
    covariant_entropic_params,
    extrapolate_cmb_observables,
    invert_screened_rho_to_x,
    make_twofield_ekpyrotic,
    require,
    resolve_input_json,
    resolve_out_json,
    screened_gravity_ratios,
    smooth_hubble_gate,
)
from run_verification import compare_with_reference  # noqa: E402


class TestRegressionComparator(unittest.TestCase):
    def test_tiny_values_are_compared_relatively(self) -> None:
        self.assertEqual(compare_with_reference({"V_DE": 1e-112}, {"V_DE": 1.001e-112}), [])
        self.assertTrue(compare_with_reference({"V_DE": 1e-112}, {"V_DE": 1.1e-112}))
        self.assertTrue(compare_with_reference({"min_Psidot": 1e-115}, {"min_Psidot": -1e-115}))
        self.assertTrue(compare_with_reference({"r_cmb": 7e-58}, {"r_cmb": 1e-10}))

    def test_nan_is_reported(self) -> None:
        self.assertTrue(compare_with_reference({"a": 1.0}, {"a": float("nan")}))

    def test_absolute_tolerance_is_key_specific(self) -> None:
        self.assertEqual(compare_with_reference({"zeta1_end": -4.9e-4}, {"zeta1_end": -5.1e-4}), [])
        self.assertTrue(compare_with_reference({"zeta1_end": 0.5}, {"zeta1_end": 0.6}))
        self.assertTrue(compare_with_reference({"other": -4.9e-4}, {"other": -5.1e-4}))


class TestCuscutonCommon(unittest.TestCase):
    def test_invert_screened_rho_to_x_across_112_orders(self) -> None:
        delta0 = 1.0
        x_s = 1e-3 * (1e-112 / 0.69)
        self.assertEqual(invert_screened_rho_to_x(0.0, delta0, x_s), 0.0)
        self.assertEqual(invert_screened_rho_to_x(-1e-120, delta0, x_s), 0.0)
        for rho in [1e-131, 1e-123, 1e-117, 1e-115, 1e-112, 1e-50, 1.0]:
            x = invert_screened_rho_to_x(rho, delta0, x_s)
            ratio = x / x_s
            rho_reconstructed = x - 2.0 * delta0 * x_s * math.expm1(-ratio)
            rel_err = abs(rho_reconstructed - rho) / rho
            self.assertLess(rel_err, 1e-13, f"Inversion failed at rho={rho}: rel_err={rel_err}")
        self.assertAlmostEqual(invert_screened_rho_to_x(1e-131, 1.0, 1e-115) / 1e-131, 1/3)

    def test_static_and_differential_gravity_are_distinct(self) -> None:
        self.assertEqual(screened_gravity_ratios(0, 1, 0.002), (1/3, 1/3))
        x, xs, h = 0.05, 0.002, 1e-6
        static, differential = screened_gravity_ratios(x, 1, xs)

        def density(y):
            return y + 2 * xs * (1 - math.exp(-y / xs))

        self.assertAlmostEqual(static, x * (1-x) / density(x), places=13)
        self.assertAlmostEqual(differential, 2*h*(1-2*x) / (density(x+h) - density(x-h)), places=9)
        self.assertGreater(abs(differential - static), 0.02)

    def test_smooth_hubble_gate_c3_continuity(self) -> None:
        self.assertEqual(smooth_hubble_gate(-0.1), 0.0)
        self.assertEqual(smooth_hubble_gate(0.0), 0.0)
        # g(H) = H^4 / (H^4 + H_sw^4) => g(H_sw) = 0.5, g'(0)=g''(0)=g'''(0)=0
        H_sw = 0.01
        self.assertAlmostEqual(smooth_hubble_gate(H_sw, H_sw=H_sw), 0.5, places=15)
        self.assertLess(smooth_hubble_gate(1e-4, H_sw=H_sw), 1e-7)
        self.assertGreater(smooth_hubble_gate(0.1, H_sw=H_sw), 0.999)

    def test_twofield_analytic_derivatives_match_finite_differences(self) -> None:
        _, _, b_all, W_all = make_twofield_ekpyrotic(c_ek=6.0, A_turn=0.80)
        eps = 1e-6
        for phi in [-0.25, -0.15, 0.05]:
            _, bp, bpp = b_all(phi)
            bp_fd = (b_all(phi + eps)[0] - b_all(phi - eps)[0]) / (2.0 * eps)
            bpp_fd = (b_all(phi + eps)[1] - b_all(phi - eps)[1]) / (2.0 * eps)
            self.assertAlmostEqual(bp, bp_fd, places=6)
            self.assertAlmostEqual(bpp, bpp_fd, places=5)

            sig = 0.12
            _, Wp, Ws, Wpp, Wps, Wss = W_all(phi, sig)
            Wp_fd = (W_all(phi + eps, sig)[0] - W_all(phi - eps, sig)[0]) / (2.0 * eps)
            Ws_fd = (W_all(phi, sig + eps)[0] - W_all(phi, sig - eps)[0]) / (2.0 * eps)
            Wpp_fd = (W_all(phi + eps, sig)[1] - W_all(phi - eps, sig)[1]) / (2.0 * eps)
            Wps_fd = (W_all(phi + eps, sig)[2] - W_all(phi - eps, sig)[2]) / (2.0 * eps)
            self.assertAlmostEqual(Wp, Wp_fd, places=6)
            self.assertAlmostEqual(Ws, Ws_fd, places=6)
            self.assertAlmostEqual(Wpp, Wpp_fd, places=4)
            self.assertAlmostEqual(Wps, Wps_fd, places=5)
            self.assertEqual(Wss, 0.0)

    def test_exponential_tails_do_not_flatten(self) -> None:
        *_, potential = make_twofield_ekpyrotic(6.0, 0.8)
        for phi in (-11.0, 11.0):
            step = 1e-5
            derivative = potential(phi, 0.0)[1]
            fd = (potential(phi+step, 0.0)[0] - potential(phi-step, 0.0)[0]) / (2 * step)
            self.assertAlmostEqual(fd / derivative, 1.0, places=7)

    def test_covariant_entropic_params_straight_limit(self) -> None:
        _, _, b_all, W_all = make_twofield_ekpyrotic(c_ek=6.0, A_turn=0.80)
        phi, phid = -0.15, -0.5
        Sd, thd, m_eff2, R_fs, W_NN = covariant_entropic_params(phi, phid, 0.0, 0.0, b_all, W_all)
        self.assertAlmostEqual(Sd, abs(phid), places=15)
        # When sigd = 0 and phid < 0: N_phi = 0, N_sig = -1/e^b => W_NN = (Wss + bp*e^(2b)*Wp)/e^(2b) = bp*Wp
        b, bp, bpp = b_all(phi)
        _, Wp, Ws, _, _, _ = W_all(phi, 0.0)
        self.assertAlmostEqual(thd, Ws / (math.exp(b) * abs(phid)), places=14)
        self.assertAlmostEqual(W_NN, bp * Wp, places=12)
        self.assertAlmostEqual(R_fs, -2.0 * (bpp + bp * bp), places=14)
        self.assertAlmostEqual(m_eff2, W_NN + 0.5 * R_fs * phid * phid + 3.0 * thd * thd, places=12)

    def test_pivot_invariant_under_rescaling_comoving_coordinates(self) -> None:
        a = compute_cmb_pivot_efolds(2.2e16, 4.145e10, 0.01, a_b=0.4)
        b = compute_cmb_pivot_efolds(2.2e16, 4.145e10, 0.025, a_b=1)
        self.assertAlmostEqual(a["dN_pivot"], b["dN_pivot"], places=13)
        with self.assertRaises(ValueError):
            compute_cmb_pivot_efolds(2.2e16, 4.145e10, a_b=0.0)

    def test_extrapolate_cmb_observables_scaling(self) -> None:
        piv = compute_cmb_pivot_efolds(E_b_GeV=E_B_BENCH_GEV, T_reh_GeV=T_REH_BENCH_GEV, k_num=0.01)
        self.assertGreater(piv["ln_kb_over_kcmb"], 58.0)
        self.assertLess(piv["ln_kb_over_kcmb"], 63.0)
        self.assertGreater(piv["dN_pivot"], 54.0)
        self.assertLess(piv["dN_pivot"], 60.0)
        res = extrapolate_cmb_observables(P_R_num=0.04, P_t_num=2e-5, n_s=0.965, n_t=2.17, dN_pivot=piv["dN_pivot"])
        self.assertGreater(res["P_R_cmb"], 0.04)
        self.assertLess(res["P_t_cmb"], 2e-5)
        self.assertLess(res["r_cmb"], 1e-45)

    def test_require_not_stripped_by_optimize(self) -> None:
        require(True, "should pass")
        with self.assertRaises(RuntimeError):
            require(False, "expected failure")

    def test_io_routing_with_cuscuton_output_dir(self) -> None:
        default = Path("/tmp/nonexistent_dir_xyz/sample.json")
        old = os.environ.get("CUSCUTON_OUTPUT_DIR")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["CUSCUTON_OUTPUT_DIR"] = tmp
                out_p = resolve_out_json(default)
                self.assertEqual(out_p, Path(tmp) / "sample.json")
                out_p.write_text("{}", encoding="utf-8")
                self.assertEqual(resolve_input_json(default), out_p)
        finally:
            if old is None:
                os.environ.pop("CUSCUTON_OUTPUT_DIR", None)
            else:
                os.environ["CUSCUTON_OUTPUT_DIR"] = old


if __name__ == "__main__":
    unittest.main()
