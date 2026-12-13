"""Fast checks of the V1–V1c event, normalization and stability diagnostics."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import sympy as sp

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

import cuscuton_common as common  # noqa: E402
import research_lqc_cuscuton_cyclic_attractor as v1  # noqa: E402
import research_lqc_cuscuton_turnaround_closure as v1b  # noqa: E402
import research_lqc_cuscuton_deep_closure as v1c  # noqa: E402


class TestPublishedScalarCoefficients(unittest.TestCase):
    """Guard the transcription of arXiv:2503.01992 used as a control in V1."""

    def test_gr_limit(self) -> None:
        H, Y, Yd, K = sp.symbols("H Y Yd K", positive=True)
        q_s, cs2 = v1.published_scalar_coefficients(H, -Y, -Yd, Y, Yd, K)
        self.assertEqual(sp.simplify(q_s - Y / H**2), 0)
        self.assertEqual(sp.simplify(cs2 - 1), 0)

    def test_matches_lqc_kernel_with_potential(self) -> None:
        for x, Y, g, K in ((0.3, 0.2, 0.07, 1.5), (0.8, 0.5, -0.04, 0.02), (0.05, 0.4, 0.1, 30.0)):
            for sign in (1, -1):  # expansion and contraction
                with self.subTest(x=x, sign=sign):
                    H = sign * math.sqrt(x * (1 - x) / 3)
                    Yd = -6 * H * Y - g / H
                    Hd = -Y * (1 - 2 * x)
                    Hdd = -Yd * (1 - 2 * x) - 12 * H * Y**2
                    expected = v1.compute_cs2_Qs(x, Y, g, K)
                    for got, ours in zip(v1.published_scalar_coefficients(H, Hd, Hdd, Y, Yd, K), expected):
                        self.assertAlmostEqual(got / ours, 1.0, places=9)

    def test_wrong_background_is_detected(self) -> None:
        args = [0.3, -0.1, 0.05, 0.2, -0.4, 1.5]
        reference = v1.published_scalar_coefficients(*args)[1]
        args[2] *= 1.1  # Hddot enters c_s^2 only
        self.assertGreater(abs(v1.published_scalar_coefficients(*args)[1] - reference), 1e-4)


class TestRegularTurnaroundFrame(unittest.TestCase):
    def test_equivalence_and_reflectionless_limit(self) -> None:
        result = v1b.section4_regular_frame_theorem()
        self.assertEqual(result["zeta_equation_residual"], 0)
        self.assertEqual(result["short_wave_reflection"], 0)

    def test_rates_are_finite_at_turnaround_and_for_long_waves(self) -> None:
        for H in (0.0, 1e-12, -0.3):
            for K in (0.0, 1.0, 1e12):
                rates = common.cuscuton_frame_rates(H, K, 0.7, -0.2)
                self.assertTrue(all(math.isfinite(r) for r in rates))

    def test_negative_comoving_speed_does_not_amplify_short_waves(self) -> None:
        # delta0=0.05 has comoving c_s^2(UV)=-0.82 at H=0.
        gain, defect = v1b.turnaround_gain(100.0, 0.05, 1e-2)
        self.assertLess(gain, 1.02)
        self.assertLess(defect, 1e-9)

    def test_screening_enters_only_through_the_background(self) -> None:
        # Strong changes of the dip in comoving c_s^2 barely change the actual transfer.
        gains = [v1b.turnaround_gain(30.0, d, 1e-2)[0] for d in (0.0, 0.05, 1.0)]
        self.assertLess(max(gains) - min(gains), 0.06)


class TestBounceEvents(unittest.TestCase):
    def test_skipped_or_duplicate_bounce_rejected(self) -> None:
        for phases in ([0, 1, 3], [0, 1, 1], [0, 1, 0]):
            with self.subTest(phases=phases), self.assertRaisesRegex(RuntimeError, "bounce"):
                v1._bounce_states(np.array(phases)[:, None] * math.pi, 0)

    def test_periodic_restart_constraint(self) -> None:
        for module, rho in ((v1, 1.0), (v1b, 1.004)):
            with self.subTest(module=module.__name__):
                phi = 0.76
                potential = module.V_and_Vp(phi + module.P_PERIOD)[0]
                state = {"phi_mod_P": phi, "phidot": math.sqrt(2 * (rho - potential))}
                self.assertLess(module._restart_constraint_error(state), 1e-14)

    def test_transfer_rejects_off_constraint_restart(self) -> None:
        # These are order-of-magnitude defects seen when taking the nearest node.
        for transfer, rho in ((v1.section5_direct_perturbation_transfer, 1.0),
                              (v1b.section3_continuous_5cycle_perturbations, 1.004)):
            with self.subTest(transfer=transfer.__name__), self.assertRaisesRegex(RuntimeError, "Off-constraint"):
                transfer({"phi_mod_P": 0.0, "phidot": math.sqrt(2 * (rho + 0.4 - 4e-5))})

    def test_negative_fraction_uses_interval_lengths(self) -> None:
        self.assertAlmostEqual(v1b._negative_time_fraction(np.array([1, 1.5, 7, 9]), 10), 0.25)
        self.assertEqual(v1b._negative_time_fraction(np.array([]), 10), 0.0)
        for bad in ([1.0], [2.0, 1.0], [1.0, 12.0]):
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "crossings"):
                v1b._negative_time_fraction(np.array(bad), 10)


class TestDeepClosure(unittest.TestCase):
    def test_bianchi_curvature_gradient(self) -> None:
        self.assertEqual(v1c.bix_V_grad(0, 0), (-1.0, 0.0, 0.0))
        h = 1e-6
        for bp, bm in ((0.25, 0.2), (-0.2, 0.1)):
            _, dp, dm = v1c.bix_V_grad(bp, bm)
            for h1, h2, expected in ((h, 0, dp), (0, h, dm)):
                plus = v1c.bix_V_grad(bp + h1, bm + h2)[0]
                minus = v1c.bix_V_grad(bp - h1, bm - h2)[0]
                self.assertAlmostEqual((plus - minus) / (2 * h), expected, places=7)

    def test_bianchi_shear_and_constraint(self) -> None:
        result = v1c._run_bianchi9(0.02, 0.5)
        self.assertAlmostEqual(result["traj"][0]["rho_shear"], 3 * (0.25**2 + 0.20**2))
        self.assertLess(result["max_abs_energy_constraint_error"], 1e-10)

    def test_kinetic_candidates_report_true_derivatives(self) -> None:
        rows = v1c.section1_uv_kessence_nogo()
        x = sp.Symbol("X")
        for name in ("P1_regularized_sqrt", "P2_higher_X_correction"):
            row = rows[name]
            self.assertEqual(sp.simplify(sp.diff(sp.sympify(row["P"]), x) - sp.sympify(row["P_X"])), 0)
        # Lambda=1: the causal sign change is at X=1/2, not X=1/4.
        cs2 = sp.sympify(rows["P2_higher_X_correction"]["sound_speed_sq"]).subs("Lam", 1)
        self.assertEqual(cs2.subs(x, sp.Rational(1, 2)), 0)
        self.assertLess(cs2.subs(x, sp.Rational(1, 3)), 0)


if __name__ == "__main__":
    unittest.main()
