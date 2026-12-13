#!/usr/bin/env python3
"""
Standalone symbolic + numerical verification closing the X = (1/2)*Psi_dot^2 = 0
turnaround hole in the flat LQC-Cuscuton cyclic cosmology:

1. Symbolic H = 0 coefficients and a single-scale shift assuming delta <= 0.05.
2. Symbolic identities of the two-scale C^inf IR-screened X > 0 closure:
       f(x) = x + delta_0 * exp(-x / x_s),   x = cos^2(q) in [0, 1]
3. 59-cycle limit-cycle attractor with X > 0 at sampled points, distinct static
   and differential background gravity ratios, and Delta_N_cycle > 0.
4. Continuous 2-basis canonical perturbation integration (zeta, Pi) right
   through 5 consecutive bounces AND 5 consecutive turnarounds (q in [0, 5*pi])
   for k in {0.01, 0.1, 1.0, 5.0, 20.0}.
5. The same scalar mode on constant-Psi slices, where the equations are regular at
   H = 0: symbolic equivalence, an independent transfer, turnaround gains and 45 cycles.

Scientific honesty notice:
- Standalone effective Cuscuton-cyclic cosmology (NOT derived from NVG's action;
  rho_c is a free input scale).
- Bounded IR turnaround Jeans window (c_s^2(IR) = -5/9 at H = 0 for delta_0 = 1)
  and open UV/BKL/hierarchy questions are recorded explicitly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from cuscuton_common import (
    ALPHA_SQRT,
    V_compact_periodic,
    cuscuton_frame_norm,
    cuscuton_frame_rates,
    cuscuton_frame_to_comoving,
    cuscuton_screened_bg,
    require,
    resolve_out_json,
    screened_gravity_ratios,
)


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_turnaround_closure.json")

# Two-scale screened Cuscuton parameters (M_Pl = 1, rho_c = 1)
DELTA0 = 1.0
X_SCREEN = 0.002

# Smooth periodic even scalar potential V(phi)
P_PERIOD = 4.0
V_DE = 0.005 + 2.0 * DELTA0 * X_SCREEN  # effective plateau above turnaround offset = 0.005
V_EK = 0.40
KAPPA_WELL = 2.5
SKEW_PHASE = 0.4


def V_and_Vp(phi: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Smooth C^inf periodic even plateau-well potential V(phi) and dV/dphi."""
    return V_compact_periodic(phi, V_DE=V_DE, V_ek=V_EK, P=P_PERIOD, kappa=KAPPA_WELL, skew=SKEW_PHASE)


def cuscuton_bg(q: np.ndarray | float) -> tuple:
    """Two-scale C^inf X > 0 screened LQC-Cuscuton parametric functions."""
    return cuscuton_screened_bg(q, delta0=DELTA0, x_s=X_SCREEN)


def section1_symbolic_turnaround_theorem() -> dict:
    """Evaluate the V1 quadratic action at H=0 and check two background prescriptions."""
    H, Y, K, Hdot, Hddot, Ydot, r, delta = sp.symbols(
        "H Y K Hdot Hddot Ydot r delta", real=True
    )

    # General-V(phi) ADM Cuscuton formulas (verified to 0 residual)
    Q_s = Y * (K + 3 * Y) / (H**2 * K + 3 * H**2 * Y + Hdot * Y + Y**2)
    num = (
        H**2 * Y * K**2
        + (-6 * H**2 * Hdot * Y - H * Hddot * Y - H * Hdot * Ydot - 2 * H * Y * Ydot
           + 2 * Hdot**2 * Y + 3 * Hdot * Y**2 + Y**3) * K
        - Y**2 * (12 * H**2 * Hdot + 3 * H**2 * Y + 3 * H * Hddot + 3 * H * Ydot
                  - 2 * Hdot**2 - Hdot * Y + Y**2)
    )
    den = Y * (H**2 * K**2 + Y * (6 * H**2 + Hdot + Y) * K + 3 * Y**2 * (3 * H**2 + Hdot + Y))
    cs2 = sp.factor(num / den)

    # Evaluate at arbitrary H = 0 extremum with Hdot = r * Y (Psidot = 2*Y*(1+r) != 0)
    Q_H0 = sp.factor(Q_s.subs({H: 0, Hdot: r * Y}))
    cs2_H0 = sp.factor(cs2.subs({H: 0, Hdot: r * Y}))
    require(sp.simplify(Q_H0 - (K + 3 * Y) / (Y * (r + 1))) == 0)
    require(sp.simplify(cs2_H0 - ((2 * r + 1) * K + (2 * r - 1) * Y) / (K + 3 * Y)) == 0)

    cs2_uv = sp.limit(cs2_H0, K, sp.oo)
    cs2_ir = sp.simplify(cs2_H0.subs(K, 0))
    require(sp.simplify(cs2_uv - (2 * r + 1)) == 0)
    require(sp.simplify(cs2_ir - (2 * r - 1) / 3) == 0)

    # Illustrative low-density background requirement, not a BBN likelihood.
    r_single = -1 / (1 + 2 * delta)
    G_ratio_bbn = 1 / (1 + 2 * delta)
    r_bbn_005 = float(r_single.subs(delta, 0.05))
    cs2_uv_bbn_005 = float(cs2_uv.subs(r, r_bbn_005))
    require(r_bbn_005 < -0.9 and cs2_uv_bbn_005 < -0.8)

    # Verify exact identities for two-scale C^inf f(x) = x + d0 * exp(-x / xs)
    q, d0, xs, al = sp.symbols("q d0 xs al", positive=True)
    x_q = sp.cos(q) ** 2
    e_q = sp.exp(-x_q / xs)
    f_q = x_q + d0 * e_q
    Psi_q = (2 / al) * f_q
    H_q = (al / 3) * sp.sin(2 * q)
    U_q = -(x_q**2) + 2 * d0 * xs * (e_q - 1)
    rho_q = 3 * H_q**2 - U_q

    # Verify dU/dq == 3*H*Psi_q (with al^2 = 3/4)
    res_U = sp.trigsimp(sp.diff(U_q, q) - 3 * H_q * Psi_q)
    require(res_U == 0, f"dU/dq mismatch: {res_U}")

    expected_rho = x_q + 2 * d0 * xs * (1 - e_q)
    res_rho = sp.trigsimp(rho_q.subs(al**2, sp.Rational(3, 4)) - expected_rho)
    require(res_rho == 0, f"rho(x) mismatch: {res_rho}")

    x_sym = sp.Symbol("x_sym", positive=True)
    rho_of_x = x_sym + 2 * d0 * xs * (1 - sp.exp(-x_sym / xs))
    drho_dx_check = sp.simplify(sp.diff(rho_of_x, x_sym) - (1 + 2 * d0 * sp.exp(-x_sym / xs)))
    require(drho_dx_check == 0)

    U_pp_Psi = sp.trigsimp((sp.diff(3 * H_q, q) / Psi_q).subs(al**2, sp.Rational(3, 4)))
    expected_Upp = 3 * (2 * x_q - 1) / (4 * f_q)
    require(sp.trigsimp(U_pp_Psi - expected_Upp) == 0, f"U''(Psi) mismatch: {U_pp_Psi}")

    # Verify Raychaudhuri identity: 2*Hdot + 2*Y - Psidot == 0 identically
    Q_sym = sp.Symbol("Q_sym", positive=True)
    drho_dx_sym = 2 * f_q - (2 * x_q - 1)
    require(sp.trigsimp(drho_dx_sym - (1 + 2 * d0 * e_q)) == 0)
    qdot_sym = al * Q_sym / drho_dx_sym
    Psidot_sym = Psi_q * qdot_sym
    Hdot_sym = sp.diff(H_q, q) * qdot_sym
    res_ray = sp.trigsimp((2 * Hdot_sym + Q_sym - Psidot_sym).subs(al**2, sp.Rational(3, 4)))
    require(res_ray == 0, f"Raychaudhuri mismatch: {res_ray}")

    r_turn_two_scale = -1.0 / (1.0 + 2.0 * DELTA0)
    cs2_uv_turn = 2.0 * r_turn_two_scale + 1.0
    cs2_ir_turn = (2.0 * r_turn_two_scale - 1.0) / 3.0
    require(abs(r_turn_two_scale - (-1.0 / 3.0)) < 1e-12)
    require(abs(cs2_uv_turn - (1.0 / 3.0)) < 1e-12)
    require(abs(cs2_ir_turn - (-5.0 / 9.0)) < 1e-12)

    return {
        "Q_s_H0": str(Q_H0),
        "cs2_H0": str(cs2_H0),
        "cs2_H0_UV": str(cs2_uv),
        "cs2_H0_IR": str(cs2_ir),
        "single_scale_bbn_delta_max_assumed": 0.05,
        "single_scale_bbn_G_ratio_min": float(G_ratio_bbn.subs(delta, 0.05)),
        "single_scale_bbn_r_turn": r_bbn_005,
        "single_scale_bbn_cs2_UV": cs2_uv_bbn_005,
        "two_scale_residuals_zero": True,
        "two_scale_U_pp_Psi": str(expected_Upp),
        "two_scale_delta0": DELTA0,
        "two_scale_r_turn": r_turn_two_scale,
        "two_scale_cs2_UV_turn": cs2_uv_turn,
        "two_scale_cs2_IR_turn_Jeans": cs2_ir_turn,
    }


def section2_screened_limit_cycle() -> tuple[dict, dict]:
    """Integrate 59-cycle two-scale X > 0 screened limit cycle."""
    def rhs_bg(_t: float, y: np.ndarray) -> list[float]:
        _ln_a, phi, phidot, q = y
        _x, _c2q, _s2q, _e, _f, drho_dx, H, _rho_q = cuscuton_bg(q)
        _, vp = V_and_Vp(phi)
        return [float(H), phidot, -3.0 * float(H) * phidot - float(vp), ALPHA_SQRT * phidot**2 / float(drho_dx)]

    _, _, _, _, _, _, _, rho_bounce = cuscuton_bg(0.0)
    v0, _ = V_and_Vp(0.0)
    phidot0 = math.sqrt(2.0 * (float(rho_bounce) - float(v0)))

    sol = solve_ivp(
        rhs_bg,
        (0.0, 300.0),
        [0.0, 0.0, phidot0, 0.0],
        events=lambda _t, y: math.sin(y[3]),  # q = n*pi, including the initial bounce
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        max_step=0.03,
    )
    require(sol.success, "Screened X>0 background ODE failed")

    _, phi, phidot, q = sol.y
    x, _c2q, _s2q, _e, f, drho_dx, H, rho_q = cuscuton_bg(q)
    v_arr, _ = V_and_Vp(phi)
    max_err = float(np.max(np.abs((0.5 * phidot**2 + v_arr) - rho_q)))
    Psidot = 2.0 * phidot**2 * f / drho_dx
    min_phidot = float(np.min(phidot))
    min_psidot = float(np.min(Psidot))

    bounces = sol.y_events[0]
    n_bounces = len(bounces) - 1
    dNs = np.diff(bounces[:, 0])

    require(n_bounces >= 55, f"Expected >= 55 bounces, got {n_bounces}")
    require(np.allclose(bounces[:, 3], np.arange(n_bounces + 1) * math.pi, rtol=0, atol=1e-10),
            "Missing or duplicate screened bounce")
    require(max_err < 1e-10, f"Constraint error too high: {max_err}")
    require(min_phidot > 0.1, f"min(phidot) = {min_phidot}")
    require(min_psidot > 1e-4, f"X = 0 approached! min(Psidot) = {min_psidot}")

    static, differential = screened_gravity_ratios(0.05, DELTA0, X_SCREEN)
    q_ref = math.acos(math.sqrt(0.05))
    _, c2q, _, _, _, dr, H_ref, rho_ref = cuscuton_bg(q_ref)
    require(abs(static - 3 * H_ref**2 / rho_ref) < 1e-12, "Static Friedmann ratio mismatch")
    require(abs(differential + c2q / dr) < 1e-12, "Differential Friedmann ratio mismatch")

    last5 = dNs[-5:]
    require(float(np.max(last5) - np.min(last5)) < 1e-3, f"Cycle drift: {last5}")
    dN_lim = float(np.mean(last5))
    gamma_lim = math.exp(-3.0 * dN_lim)

    _, phi15, phidot15, _ = bounces[15]
    lc_state = {
        "bounce_index": 15,
        "phi_mod_P": float(phi15 % P_PERIOD),
        "phidot": float(phidot15),
        "Delta_N_cycle": dN_lim,
    }

    summary = {
        "delta0": DELTA0,
        "x_screen": X_SCREEN,
        "sol_success": bool(sol.success),
        "t_span": [0.0, 300.0],
        "num_bounces": n_bounces,
        "max_abs_energy_constraint_error": max_err,
        "restart_constraint_error": _restart_constraint_error(lc_state),
        "min_phidot": min_phidot,
        "min_Psidot": min_psidot,
        "min_X_cuscuton": 0.5 * min_psidot**2,
        "static_3H2_over_rho_at_x0p05": static,
        "differential_d3H2_drho_at_x0p05": differential,
        "inverse_drho_dx_at_x0p05": float(1.0 / dr),
        "last5_Delta_N_cycle": [float(v) for v in last5],
        "limit_cycle_Delta_N": dN_lim,
        "derived_gamma_exp_minus_3dN": gamma_lim,
        "limit_cycle_state": lc_state,
    }
    return summary, lc_state


def _restart_constraint_error(lc_state: dict) -> float:
    """Check the actual state after wrapping both q and phi to the new cycle."""
    v, _ = V_and_Vp(lc_state["phi_mod_P"])
    return abs(0.5 * lc_state["phidot"]**2 + float(v) - float(cuscuton_bg(0.0)[-1]))


def _negative_time_fraction(crossings: np.ndarray, duration: float) -> float:
    """For positive endpoints, pairs of sign changes bound negative intervals."""
    require(duration > 0 and len(crossings) % 2 == 0 and np.all(np.diff(crossings) > 0)
            and np.all((0 < crossings) & (crossings < duration)), "Invalid sound-speed crossings")
    return float(np.sum(crossings[1::2] - crossings[::2]) / duration)


def section3_continuous_5cycle_perturbations(lc_state: dict) -> dict:
    """Integrate 2-basis canonical (zeta, Pi) through 5 bounces + 5 turnarounds."""
    require(_restart_constraint_error(lc_state) < 1e-10, "Off-constraint V1b bounce restart")
    phi_lc = lc_state["phi_mod_P"]
    phidot_lc = lc_state["phidot"]

    def eval_Qs_cs2(ln_a: float, phi: float, phidot: float, q: float, k_val: float) -> tuple[float, float, float]:
        x, c2q, _s2q, e, _f, drho_dx, H, _rho_q = cuscuton_bg(q)
        _, vp = V_and_Vp(phi)
        Y = 0.5 * phidot**2
        A = H**2
        Hdot = Y * c2q / drho_dx
        g = H * phidot * float(vp)
        HYdot = -6.0 * A * Y - g
        Hxdot = -6.0 * A * Y / drho_dx
        Hdrho_dx_dot = (-2.0 * DELTA0 / X_SCREEN) * e * Hxdot
        HHddot = (HYdot * c2q + Y * (2.0 * Hxdot * drho_dx - c2q * Hdrho_dx_dot) / drho_dx) / drho_dx
        a = math.exp(ln_a)
        K = (k_val / a) ** 2
        Q_s = Y * (K + 3.0 * Y) / (A * K + Y * (3.0 * A + Hdot + Y))
        N_val = (
            A * K**2
            + (-6 * A * Hdot - HHddot - (Hdot / Y) * HYdot - 2 * HYdot + 2 * Hdot**2 + 3 * Hdot * Y + Y**2) * K
            - Y * (12 * A * Hdot + 3 * A * Y + 3 * HHddot + 3 * HYdot - 2 * Hdot**2 - Hdot * Y + Y**2)
        )
        D_val = A * K**2 + Y * (6 * A + Hdot + Y) * K + 3 * Y**2 * (3 * A + Hdot + Y)
        cs2 = N_val / D_val
        b = (a**3) * Q_s
        return Q_s, cs2, b

    def rhs_pert(_t: float, y: np.ndarray, k_val: float) -> list[float]:
        ln_a, phi, phidot, q, z1, p1, z2, p2 = y
        x, _c2q, _s2q, _e, _f, drho_dx, H, _rho_q = cuscuton_bg(q)
        _, vp = V_and_Vp(phi)
        _Qs, cs2, b = eval_Qs_cs2(ln_a, phi, phidot, q, k_val)
        a = math.exp(ln_a)
        K = (k_val / a) ** 2
        qdot = ALPHA_SQRT * phidot**2 / float(drho_dx)
        phiddot = -3.0 * float(H) * phidot - float(vp)
        return [
            float(H),
            phidot,
            phiddot,
            qdot,
            p1 / b,
            -b * cs2 * K * z1,
            p2 / b,
            -b * cs2 * K * z2,
        ]

    def stop_5cy(_t: float, y: np.ndarray, _k: float) -> float:
        return y[3] - 5.0 * math.pi

    stop_5cy.terminal = True

    def cs2_zero(_t: float, y: np.ndarray, k_val: float) -> float:
        return eval_Qs_cs2(*y[:4], k_val)[1]

    results = {}
    for k_val in [0.01, 0.1, 1.0, 5.0, 20.0]:
        y0 = [0.0, phi_lc, phidot_lc, 0.0, 1.0, 0.0, 0.0, 1.0]
        sol = solve_ivp(
            rhs_pert,
            (0.0, 60.0),
            y0,
            args=(k_val,),
            events=(stop_5cy, cs2_zero),
            method="DOP853",
            rtol=1e-11,
            atol=1e-13,
            max_step=0.01,
        )
        require(sol.success and len(sol.t_events[0]) == 1, f"5-cycle transfer failed at k={k_val}")

        z1, p1, z2, p2 = sol.y[4], sol.y[5], sol.y[6], sol.y[7]
        W = z1 * p2 - z2 * p1
        max_w_err = float(np.max(np.abs(W - 1.0)))
        require(max_w_err < 1e-10, f"Wronskian error {max_w_err} at k={k_val}")

        # Track Q_s and c_s^2 across all timesteps
        qs_vals = np.empty(len(sol.t))
        cs2_vals = np.empty(len(sol.t))
        for i in range(len(sol.t)):
            qs_vals[i], cs2_vals[i], _ = eval_Qs_cs2(
                sol.y[0, i], sol.y[1, i], sol.y[2, i], sol.y[3, i], k_val
            )
        min_qs = float(np.min(qs_vals))
        min_cs2 = float(np.min(cs2_vals))
        max_cs2 = float(np.max(cs2_vals))
        # Both endpoints are bounces with positive c_s^2; consecutive zeroes
        # then bracket the intervals of negative c_s^2 in cosmic time.
        require(cs2_vals[0] > 0 and cs2_vals[-1] > 0, f"Nonpositive endpoint c_s^2 at k={k_val}")
        frac_neg = _negative_time_fraction(sol.t_events[1], sol.t[-1])
        require((min_cs2 < 0) == (frac_neg > 0), f"Sound-speed event mismatch at k={k_val}")
        require(min_qs > 0.0, f"Ghost Q_s <= 0 at k={k_val}: {min_qs}")

        max_z1 = float(np.max(np.abs(z1)))
        if k_val == 0.01:
            require(max_z1 < 1.01, f"k=0.01 grew unexpectedly: {max_z1}")
        elif k_val == 0.1:
            require(max_z1 < 1.2, f"k=0.1 grew unexpectedly: {max_z1}")
        else:
            require(max_z1 < 10.0, f"Unexpected growth of basis 1 at k={k_val}: {max_z1}")

        results[str(k_val)] = {
            "t_end": float(sol.t[-1]),
            "ln_a_end": float(sol.y[0, -1]),
            "max_wronskian_error": max_w_err,
            "min_Qs": min_qs,
            "min_cs2": min_cs2,
            "max_cs2": max_cs2,
            "frac_time_cs2_negative": frac_neg,
            "max_abs_zeta1": max_z1,
            "max_abs_zeta2": float(np.max(np.abs(z2))),
            "zeta1_after_5cycles": float(z1[-1]),
            "zeta2_after_5cycles": float(z2[-1]),
            "transfer_matrix_T": [
                [float(z1[-1]), float(z2[-1])],
                [float(p1[-1]), float(p2[-1])],
            ],
        }
    return results


def section4_regular_frame_theorem() -> dict:
    """Equivalence of the constant-Psi system to the comoving zeta equation."""
    H, K, v, Vp, Hd, Hdd, u, z = sp.symbols("H K v Vp Hd Hdd u z")
    Y = v**2 / 2
    vd = -3 * H * v - Vp
    Yd = v * vd
    uu, uz, zu, zz = cuscuton_frame_rates(H, K, v, Vp)

    def ddt(e):
        return (sp.diff(e, u) * (uu * u + uz * z) + sp.diff(e, z) * (zu * u + zz * z) + sp.diff(e, v) * vd
                + sp.diff(e, H) * Hd + sp.diff(e, Hd) * Hdd - 2 * H * K * sp.diff(e, K))

    # Comoving coefficients of section 1 with Hdot, Hddot left arbitrary.
    D = H**2 * K + 3 * H**2 * Y + Hd * Y + Y**2
    Q = Y * (K + 3 * Y) / D
    num = (
        H**2 * Y * K**2
        + (-6 * H**2 * Hd * Y - H * Hdd * Y - H * Hd * Yd - 2 * H * Y * Yd + 2 * Hd**2 * Y + 3 * Hd * Y**2 + Y**3) * K
        - Y**2 * (12 * H**2 * Hd + 3 * H**2 * Y + 3 * H * Hdd + 3 * H * Yd - 2 * Hd**2 - Hd * Y + Y**2)
    )
    cs2 = num / (Y * (H**2 * K**2 + Y * (6 * H**2 + Hd + Y) * K + 3 * Y**2 * (3 * H**2 + Hd + Y)))
    (a, b), (c, d) = cuscuton_frame_to_comoving(H, Hd, K, v, sp.Integer(1))
    zeta, p = a * u + b * z, c * u + d * z
    require(sp.simplify(sp.together(Q * ddt(zeta) - p)) == 0, "Constant-Psi momentum map mismatch")
    require(sp.simplify(sp.together(ddt(p) + 3 * H * p + Q * cs2 * K * zeta)) == 0,
            "Constant-Psi system is not equivalent to the zeta equation")
    # Liouville: a^3 (K+3Y)/v times the (u,z) determinant is conserved.
    g = (K + 3 * Y) / v
    require(sp.simplify(uu + zz + 3 * H + (sp.diff(g, v) * vd - 2 * H * K * sp.diff(g, K)) / g) == 0)
    # Short waves: u'' + K u = 0 at leading order, whatever Hdot is.
    require(sp.limit(uz * v / K, K, sp.oo) == 2 and sp.limit(zu, K, sp.oo) == -v / 2)

    # Comoving equation for t=s/sqrt(K), K->oo, Hdot=rY: exact travelling waves.
    s, r, e = sp.symbols("s r e")
    scaled = {H: r * Y * s * e, Hd: r * Y, K: 1 / e**2}
    q_uv = sp.limit(sp.simplify(Q.subs(scaled) * e**2), e, 0)
    c_uv = sp.limit(sp.simplify(cs2.subs(scaled)), e, 0)
    wave = (s - sp.I / r) * sp.exp(sp.I * s)
    ode = sp.diff(q_uv * sp.diff(wave, s), s) + q_uv * c_uv * wave
    require(sp.simplify(ode * sp.exp(-sp.I * s)) == 0, "Reflectionless short-wave solution failed")
    return {
        "A_uu": str(sp.factor(uu)),
        "A_uz": str(sp.factor(uz)),
        "A_zu": str(sp.factor(zu)),
        "A_zz": str(sp.factor(zz)),
        "zeta_equation_residual": 0,
        "coefficients_contain_Hdot_or_inverse_H": False,
        "short_wave_cs2_comoving": str(sp.factor(c_uv)),
        "short_wave_solution_zeta": "(s - I/r)*exp(I*s), s=sqrt(K)*t",
        "short_wave_reflection": 0,
    }


def _frame_rhs(rates: tuple, y: np.ndarray) -> list[float]:
    uu, uz, zu, zz = rates
    return [uu * y[0] + uz * y[1], zu * y[0] + zz * y[1], uu * y[2] + uz * y[3], zu * y[2] + zz * y[3]]


def turnaround_gain(k: float, delta0: float, w: float, slope: float = 0.0, h_end: float = 3.0) -> tuple[float, float]:
    """Largest singular value between H=+h_end and -h_end, and the determinant defect.

    Low-density background 3H^2=x<<1 in units Y(H=0)=1, with constant V'=slope and w=x_s/Y(H=0).
    """
    def bg(v, H):
        return [H, -3 * H * v - slope, -0.5 * v * v / (1 + 2 * delta0 * math.exp(-3 * H * H / w))]

    options = dict(method="DOP853", rtol=1e-11, atol=1e-13, max_step=min(0.02, math.sqrt(w) / 10))

    def reach(target):
        def event(_t, y):
            return y[2] - target
        event.terminal = True
        return event

    back = solve_ivp(lambda _t, y: [-g for g in bg(y[1], y[2])], (0, 20), [0.0, math.sqrt(2.0), 0.0],
                     events=reach(h_end), **options)
    require(back.status == 1, "No expanding branch")

    def rhs(_t, y):
        K = (k * math.exp(-y[0]))**2
        return bg(y[1], y[2]) + _frame_rhs(cuscuton_frame_rates(y[2], K, y[1], slope), y[3:])

    sol = solve_ivp(rhs, (0, 20), [*back.y[:, -1], 1, 0, 0, 1], events=reach(-h_end), **options)
    require(sol.status == 1, f"Turnaround transfer failed at k={k}")
    norms = [cuscuton_frame_norm((k * math.exp(-y[0]))**2, y[1], math.exp(3 * y[0])) for y in sol.y.T[[0, -1]]]
    T = norms[1][:, None] * sol.y[3:, -1].reshape(2, 2).T / norms[0]
    return float(np.linalg.norm(T, 2)), abs(float(np.linalg.det(T)) - 1.0)


def section5_regular_frame_numerics(lc_state: dict, comoving: dict) -> dict:
    """Independent V1b transfer, idealized turnaround scan and 45 consecutive cycles."""
    def transfer(k, n_cycles, max_step):
        def rhs(_t, y):
            n, phi, v, q = y[:4]
            bg = cuscuton_bg(q)
            H, vp = float(bg[6]), float(V_and_Vp(phi)[1])
            rates = cuscuton_frame_rates(H, (k * math.exp(-n))**2, v, vp)
            return [H, v, -3 * H * v - vp, ALPHA_SQRT * v * v / float(bg[5]), *_frame_rhs(rates, y[4:])]

        def bounce(_t, y):
            return math.sin(y[3])

        def stop(_t, y):
            return y[3] - n_cycles * math.pi - 0.1

        stop.terminal = True
        sol = solve_ivp(rhs, (0, 60 * n_cycles), [0, lc_state["phi_mod_P"], lc_state["phidot"], 0, 1, 0, 0, 1],
                        events=(bounce, stop), method="DOP853", rtol=1e-11, atol=1e-13, max_step=max_step)
        states = sol.y_events[0]
        require(sol.status == 1 and len(states) == n_cycles + 1, f"Constant-Psi transfer failed at k={k}")

        def to_comoving(y):
            n, _phi, v, q = y[:4]
            bg = cuscuton_bg(q)
            return np.array(cuscuton_frame_to_comoving(
                float(bg[6]), 0.5 * v * v * float(bg[1] / bg[5]), (k * math.exp(-n))**2, v, math.exp(3 * n)))

        start = np.linalg.inv(to_comoving(states[0]))
        return [to_comoving(y) @ y[4:].reshape(2, 2).T @ start for y in states]

    worst = 0.0
    for key, row in comoving.items():
        old = np.array(row["transfer_matrix_T"])
        worst = max(worst, float(np.max(np.abs(transfer(float(key), 5, 0.02)[-1] - old)) / np.max(np.abs(old))))
    require(worst < 1e-8, f"Two formulations disagree: {worst}")

    scan = []
    for delta0, w in ((0.05, 1e-2), (0.5, 1e-2), (1.0, 1e-2), (1.0, 1e-3), (1.0, 1e-4), (5.0, 1e-3)):
        rows = [turnaround_gain(k, delta0, w) for k in (3.0, 10.0, 30.0, 100.0, 300.0)]
        require(max(err for _, err in rows) < 1e-9, "Symplectic defect")
        gains = [g for g, _ in rows]
        require(max(gains) < 2.0 and gains[-1] < 1.02, f"Unexpected turnaround gain: {gains}")
        scan.append({
            "delta0": delta0,
            "x_s_over_Y_turn": w,
            "cs2_UV_at_H0_comoving": 1.0 - 2.0 / (1.0 + 2.0 * delta0),
            "gain_k_3_10_30_100_300": gains,
        })

    long_run = {}
    for k in (1.0, 20.0, 200.0, 2000.0):
        z = [float(t[0, 0]) for t in transfer(k, 45, 0.05)]
        drift = max(abs(v / z[45] - 1.0) for v in z[40:])
        require(drift < 0.01, f"zeta is still evolving at k={k}: {drift}")
        long_run[str(k)] = {
            "zeta1_at_bounces_5_15_25_35_45": [z[i] for i in (5, 15, 25, 35, 45)],
            "max_abs_zeta1_at_bounces": max(map(abs, z)),
            "last5_relative_drift_below": 0.01,
        }
    return {
        "max_relative_transfer_mismatch": worst,
        "idealized_turnaround_scan": scan,
        "long_run_45_cycles": long_run,
        "scope": "Linear, single canonical scalar plus cuscuton. No fluid, nonlinear or quantum-corrected modes.",
    }


def main() -> None:
    s1 = section1_symbolic_turnaround_theorem()
    s2, lc_state = section2_screened_limit_cycle()
    s3 = section3_continuous_5cycle_perturbations(lc_state)
    s4 = section4_regular_frame_theorem()
    s5 = section5_regular_frame_numerics(lc_state, s3)

    payload = {
        "model_status": "standalone_screened_lqc_cuscuton_turnaround_closure_not_NVG",
        "symbolic_turnaround_theorem": s1,
        "screened_X_pos_limit_cycle": s2,
        "continuous_5cycle_perturbations": s3,
        "regular_frame_theorem": s4,
        "regular_frame_numerics": s5,
        "open_theoretical_questions": [
            "The comoving c_s^2(IR) = -5/9 at the screened turnaround is not a gradient instability of the linear scalar mode. Fluids and classical nonlinearity are treated in V5; V6 gives a tree-level quantum estimate.",
            "No Planckian UV completion of the effective non-analytic -sqrt(2X) term.",
            "Inhomogeneous 3D / Mixmaster anisotropy beyond Bianchi I.",
            "Cosmological V_ek / V_DE scale hierarchy (~10^100) for a realistic >= 60-e-fold CMB window.",
            "rho_c is a free gravity-scale input, not derived from NVG.",
        ],
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print("=== 1. SYMBOLIC TURNAROUND LIMIT & TWO-SCALE CLOSURE ===")
    print(f"H=0 laws: Q_s={s1['Q_s_H0']}, c_s^2(UV)={s1['cs2_H0_UV']}, c_s^2(IR)={s1['cs2_H0_IR']}")
    print(f"Single-scale example (assumed delta=0.05): low-density 3H^2/rho={s1['single_scale_bbn_G_ratio_min']:.3f}, "
          f"r_turn={s1['single_scale_bbn_r_turn']:.3f} => c_s^2(UV)={s1['single_scale_bbn_cs2_UV']:.3f} < 0")
    print(f"Two-scale C^inf closure (delta0={DELTA0}): r_turn={s1['two_scale_r_turn']:+.3f} => "
          f"c_s^2(UV)={s1['two_scale_cs2_UV_turn']:+.3f} > 0, c_s^2(IR)={s1['two_scale_cs2_IR_turn_Jeans']:+.3f}")

    print("\n=== 2. 59-CYCLE X > 0 SCREENED LIMIT CYCLE ===")
    print(f"Bounces={s2['num_bounces']}, max|constraint err|={s2['max_abs_energy_constraint_error']:.2e}")
    print(f"min(phidot)={s2['min_phidot']:.4f}, min(Psidot)={s2['min_Psidot']:.5f} (sampled)")
    print(f"x=0.05: 3H^2/rho = {s2['static_3H2_over_rho_at_x0p05']:.8f}, "
          f"d(3H^2)/d(rho) = {s2['differential_d3H2_drho_at_x0p05']:.8f}")
    print(f"Limit cycle Delta_N={s2['limit_cycle_Delta_N']:.5f} => gamma=exp(-3*dN)={s2['derived_gamma_exp_minus_3dN']:.5f}")

    print("\n=== 3. CONTINUOUS 2-BASIS PERTURBATIONS THROUGH 5 BOUNCES + 5 TURNAROUNDS ===")
    for k_str, row in s3.items():
        print(f"  k={k_str:4s}: W_err={row['max_wronskian_error']:.2e}, min_Qs={row['min_Qs']:.3f}, "
              f"cs2_min={row['min_cs2']:+.3f} (frac time<0: {row['frac_time_cs2_negative']:.3f}), "
              f"max|z1|={row['max_abs_zeta1']:.4f}, max|z2|={row['max_abs_zeta2']:.4f}, "
              f"z1(5cy)={row['zeta1_after_5cycles']:+.4f}")
    print("\n=== 4. REGULAR CONSTANT-PSI FORMULATION ===")
    print(f"zeta equation reproduced identically; transfer mismatch={s5['max_relative_transfer_mismatch']:.1e}")
    for row in s5["idealized_turnaround_scan"]:
        print(f"  delta0={row['delta0']}, x_s/Y={row['x_s_over_Y_turn']:g}, comoving c_s^2(UV)={row['cs2_UV_at_H0_comoving']:+.2f}: "
              "gain " + ", ".join(f"{g:.4f}" for g in row["gain_k_3_10_30_100_300"]))
    for k_str, row in s5["long_run_45_cycles"].items():
        print(f"  45 cycles, k={k_str}: " + ", ".join(f"{z:+.5f}" for z in row["zeta1_at_bounces_5_15_25_35_45"]))
    print(f"\nSaved JSON -> {out_json}")


if __name__ == "__main__":
    main()
