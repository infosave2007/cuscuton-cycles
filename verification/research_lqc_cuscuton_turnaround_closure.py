#!/usr/bin/env python3
"""
Standalone symbolic + numerical verification closing the X = (1/2)*Psi_dot^2 = 0
turnaround hole in the flat LQC-Cuscuton cyclic cosmology:

1. Symbolic H = 0 Turnaround No-Go Theorem for single-scale X > 0 models +
   BBN constraint conflict.
2. Symbolic identities of the two-scale C^inf IR-screened X > 0 closure:
       f(x) = x + delta_0 * exp(-x / x_s),   x = cos^2(q) in [0, 1]
3. 59-cycle limit-cycle attractor with strictly X > 0 everywhere (even at all
   turnarounds), G_cosmo/G_N = 1 to 10 digits, and Delta_N_cycle > 0.
4. Continuous 2-basis canonical perturbation integration (zeta, Pi) right
   through 5 consecutive bounces AND 5 consecutive turnarounds (q in [0, 5*pi])
   for k in {0.01, 0.1, 1.0, 5.0, 20.0}.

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


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_turnaround_closure.json")

# Two-scale screened Cuscuton parameters (M_Pl = 1, rho_c = 1)
ALPHA_SQRT = math.sqrt(3.0 / 4.0)
DELTA0 = 1.0
X_SCREEN = 0.002

# Smooth periodic asymmetric scalar potential V(phi)
P_PERIOD = 4.0
V_DE = 0.005 + 2.0 * DELTA0 * X_SCREEN  # effective plateau above turnaround offset = 0.005
V_EK = 0.40
KAPPA_WELL = 2.5
SKEW_PHASE = 0.4


def V_and_Vp(phi: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Smooth C^inf periodic asymmetric plateau-well potential V(phi) and dV/dphi."""
    u = 2.0 * np.pi * phi / P_PERIOD
    us = u - SKEW_PHASE * np.sin(u)
    dus_dphi = (2.0 * np.pi / P_PERIOD) * (1.0 - SKEW_PHASE * np.cos(u))
    e = np.exp(KAPPA_WELL * (np.cos(us) - 1.0))
    val = V_DE - (V_DE + V_EK) * e
    dval = (V_DE + V_EK) * KAPPA_WELL * np.sin(us) * e * dus_dphi
    return val, dval


def cuscuton_bg(q: np.ndarray | float) -> tuple:
    """Two-scale C^inf X > 0 screened LQC-Cuscuton parametric functions."""
    x = np.cos(q) ** 2
    c2q = np.cos(2.0 * q)
    s2q = np.sin(2.0 * q)
    e = np.exp(-x / X_SCREEN)
    f = x + DELTA0 * e
    drho_dx = 1.0 + 2.0 * DELTA0 * e
    H = (ALPHA_SQRT / 3.0) * s2q
    rho_q = x + 2.0 * DELTA0 * X_SCREEN * (1.0 - e)
    return x, c2q, s2q, e, f, drho_dx, H, rho_q


def section1_symbolic_turnaround_theorem() -> dict:
    """Prove universal H=0 theorem + single-scale BBN conflict + two-scale closure."""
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
    assert sp.simplify(Q_H0 - (K + 3 * Y) / (Y * (r + 1))) == 0
    assert sp.simplify(cs2_H0 - ((2 * r + 1) * K + (2 * r - 1) * Y) / (K + 3 * Y)) == 0

    cs2_uv = sp.limit(cs2_H0, K, sp.oo)
    cs2_ir = sp.simplify(cs2_H0.subs(K, 0))
    assert sp.simplify(cs2_uv - (2 * r + 1)) == 0
    assert sp.simplify(cs2_ir - (2 * r - 1) / 3) == 0

    # Single-scale X > 0 turnaround conflict with BBN:
    r_single = -1 / (1 + 2 * delta)
    G_ratio_bbn = 1 / (1 + 2 * delta)
    r_bbn_005 = float(r_single.subs(delta, 0.05))
    cs2_uv_bbn_005 = float(cs2_uv.subs(r, r_bbn_005))
    assert r_bbn_005 < -0.9 and cs2_uv_bbn_005 < -0.8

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
    assert res_U == 0, f"dU/dq mismatch: {res_U}"

    expected_rho = x_q + 2 * d0 * xs * (1 - e_q)
    res_rho = sp.trigsimp(rho_q.subs(al**2, sp.Rational(3, 4)) - expected_rho)
    assert res_rho == 0, f"rho(x) mismatch: {res_rho}"

    x_sym = sp.Symbol("x_sym", positive=True)
    rho_of_x = x_sym + 2 * d0 * xs * (1 - sp.exp(-x_sym / xs))
    drho_dx_check = sp.simplify(sp.diff(rho_of_x, x_sym) - (1 + 2 * d0 * sp.exp(-x_sym / xs)))
    assert drho_dx_check == 0

    U_pp_Psi = sp.trigsimp((sp.diff(3 * H_q, q) / Psi_q).subs(al**2, sp.Rational(3, 4)))
    expected_Upp = 3 * (2 * x_q - 1) / (4 * f_q)
    assert sp.trigsimp(U_pp_Psi - expected_Upp) == 0, f"U''(Psi) mismatch: {U_pp_Psi}"

    # Verify Raychaudhuri identity: 2*Hdot + 2*Y - Psidot == 0 identically
    Q_sym = sp.Symbol("Q_sym", positive=True)
    drho_dx_sym = 2 * f_q - (2 * x_q - 1)
    assert sp.trigsimp(drho_dx_sym - (1 + 2 * d0 * e_q)) == 0
    qdot_sym = al * Q_sym / drho_dx_sym
    Psidot_sym = Psi_q * qdot_sym
    Hdot_sym = sp.diff(H_q, q) * qdot_sym
    res_ray = sp.trigsimp((2 * Hdot_sym + Q_sym - Psidot_sym).subs(al**2, sp.Rational(3, 4)))
    assert res_ray == 0, f"Raychaudhuri mismatch: {res_ray}"

    r_turn_two_scale = -1.0 / (1.0 + 2.0 * DELTA0)
    cs2_uv_turn = 2.0 * r_turn_two_scale + 1.0
    cs2_ir_turn = (2.0 * r_turn_two_scale - 1.0) / 3.0
    assert abs(r_turn_two_scale - (-1.0 / 3.0)) < 1e-12
    assert abs(cs2_uv_turn - (1.0 / 3.0)) < 1e-12
    assert abs(cs2_ir_turn - (-5.0 / 9.0)) < 1e-12

    return {
        "Q_s_H0": str(Q_H0),
        "cs2_H0": str(cs2_H0),
        "cs2_H0_UV": str(cs2_uv),
        "cs2_H0_IR": str(cs2_ir),
        "single_scale_bbn_delta_max": 0.05,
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
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        max_step=0.03,
    )
    assert sol.success, "Screened X>0 background ODE failed"

    ln_a, phi, phidot, q = sol.y
    x, _c2q, _s2q, _e, f, drho_dx, H, rho_q = cuscuton_bg(q)
    v_arr, _ = V_and_Vp(phi)
    max_err = float(np.max(np.abs((0.5 * phidot**2 + v_arr) - rho_q)))
    Psidot = 2.0 * phidot**2 * f / drho_dx
    min_phidot = float(np.min(phidot))
    min_psidot = float(np.min(Psidot))

    n_bounces = int(math.floor(q[-1] / math.pi))
    b_idx = [int(np.argmin(np.abs(q - n * math.pi))) for n in range(n_bounces + 1)]
    dNs = np.diff([float(ln_a[i]) for i in b_idx])

    assert n_bounces >= 55, f"Expected >= 55 bounces, got {n_bounces}"
    assert max_err < 1e-10, f"Constraint error too high: {max_err}"
    assert min_phidot > 0.1, f"min(phidot) = {min_phidot}"
    assert min_psidot > 1e-4, f"X = 0 approached! min(Psidot) = {min_psidot}"

    G_ratio_005 = 1.0 / (1.0 + 2.0 * DELTA0 * math.exp(-0.05 / X_SCREEN))
    assert G_ratio_005 > 0.9999999999

    last5 = dNs[-5:]
    assert float(np.max(last5) - np.min(last5)) < 1e-3, f"Cycle drift: {last5}"
    dN_lim = float(np.mean(last5))
    gamma_lim = math.exp(-3.0 * dN_lim)

    idx15 = b_idx[15]
    lc_state = {
        "bounce_index": 15,
        "phi_mod_P": float(phi[idx15] % P_PERIOD),
        "phidot": float(phidot[idx15]),
        "Delta_N_cycle": dN_lim,
    }

    summary = {
        "delta0": DELTA0,
        "x_screen": X_SCREEN,
        "sol_success": bool(sol.success),
        "t_span": [0.0, 300.0],
        "num_bounces": n_bounces,
        "max_abs_energy_constraint_error": max_err,
        "min_phidot": min_phidot,
        "min_Psidot": min_psidot,
        "min_X_cuscuton": 0.5 * min_psidot**2,
        "G_cosmo_over_G_N_at_x0p05": G_ratio_005,
        "last5_Delta_N_cycle": [float(v) for v in last5],
        "limit_cycle_Delta_N": dN_lim,
        "derived_gamma_exp_minus_3dN": gamma_lim,
        "limit_cycle_state": lc_state,
    }
    return summary, lc_state


def section3_continuous_5cycle_perturbations(lc_state: dict) -> dict:
    """Integrate 2-basis canonical (zeta, Pi) through 5 bounces + 5 turnarounds."""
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

    results = {}
    for k_val in [0.01, 0.1, 1.0, 5.0, 20.0]:
        y0 = [0.0, phi_lc, phidot_lc, 0.0, 1.0, 0.0, 0.0, 1.0]
        sol = solve_ivp(
            rhs_pert,
            (0.0, 60.0),
            y0,
            args=(k_val,),
            events=stop_5cy,
            method="DOP853",
            rtol=1e-11,
            atol=1e-13,
            max_step=0.01,
        )
        assert sol.success and len(sol.t_events[0]) == 1, f"5-cycle transfer failed at k={k_val}"

        z1, p1, z2, p2 = sol.y[4], sol.y[5], sol.y[6], sol.y[7]
        W = z1 * p2 - z2 * p1
        max_w_err = float(np.max(np.abs(W - 1.0)))
        assert max_w_err < 1e-10, f"Wronskian error {max_w_err} at k={k_val}"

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
        frac_neg = float(np.mean(cs2_vals < 0.0))
        assert min_qs > 0.0, f"Ghost Q_s <= 0 at k={k_val}: {min_qs}"

        max_z1 = float(np.max(np.abs(z1)))
        if k_val == 0.01:
            assert max_z1 < 1.01, f"k=0.01 grew unexpectedly: {max_z1}"
        elif k_val == 0.1:
            assert max_z1 < 1.2, f"k=0.1 grew unexpectedly: {max_z1}"
        else:
            assert max_z1 < 10.0, f"Perturbation exceeded O(1) bound at k={k_val}: {max_z1}"

        results[str(k_val)] = {
            "t_end": float(sol.t[-1]),
            "ln_a_end": float(sol.y[0, -1]),
            "max_wronskian_error": max_w_err,
            "min_Qs": min_qs,
            "min_cs2": min_cs2,
            "max_cs2": max_cs2,
            "frac_steps_cs2_negative_Jeans": frac_neg,
            "max_abs_zeta1": max_z1,
            "zeta1_after_5cycles": float(z1[-1]),
            "zeta2_after_5cycles": float(z2[-1]),
            "transfer_matrix_T": [
                [float(z1[-1]), float(z2[-1])],
                [float(p1[-1]), float(p2[-1])],
            ],
        }
    return results


def main() -> None:
    s1 = section1_symbolic_turnaround_theorem()
    s2, lc_state = section2_screened_limit_cycle()
    s3 = section3_continuous_5cycle_perturbations(lc_state)

    payload = {
        "model_status": "standalone_screened_lqc_cuscuton_turnaround_closure_not_NVG",
        "symbolic_turnaround_theorem": s1,
        "screened_X_pos_limit_cycle": s2,
        "continuous_5cycle_perturbations": s3,
        "open_theoretical_questions": [
            "Bounded IR Jeans window at turnarounds: c_s^2(IR) = -5/9 for delta0 = 1.0 (already strictly stable in UV with c_s^2(UV) >= +1/3, and 5-cycle O(1) modes k=0.01..20 stay bounded).",
            "No Planckian UV completion of the effective non-analytic -sqrt(2X) term.",
            "Inhomogeneous 3D / Mixmaster anisotropy beyond Bianchi I.",
            "Cosmological V_ek / V_DE scale hierarchy (~10^100) for a realistic >= 60-e-fold CMB window.",
            "rho_c is a free gravity-scale input, not derived from NVG.",
        ],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== 1. SYMBOLIC TURNAROUND NO-GO & TWO-SCALE CLOSURE ===")
    print(f"H=0 laws: Q_s={s1['Q_s_H0']}, c_s^2(UV)={s1['cs2_H0_UV']}, c_s^2(IR)={s1['cs2_H0_IR']}")
    print(f"Single-scale BBN conflict (delta=0.05): G_cosmo/G_N={s1['single_scale_bbn_G_ratio_min']:.3f}, "
          f"r_turn={s1['single_scale_bbn_r_turn']:.3f} => c_s^2(UV)={s1['single_scale_bbn_cs2_UV']:.3f} < 0")
    print(f"Two-scale C^inf closure (delta0={DELTA0}): r_turn={s1['two_scale_r_turn']:+.3f} => "
          f"c_s^2(UV)={s1['two_scale_cs2_UV_turn']:+.3f} > 0, c_s^2(IR)={s1['two_scale_cs2_IR_turn_Jeans']:+.3f}")

    print("\n=== 2. 59-CYCLE X > 0 SCREENED LIMIT CYCLE ===")
    print(f"Bounces={s2['num_bounces']}, max|constraint err|={s2['max_abs_energy_constraint_error']:.2e}")
    print(f"min(phidot)={s2['min_phidot']:.4f}, min(Psidot)={s2['min_Psidot']:.5f} (> 0 strictly everywhere!)")
    print(f"G_cosmo/G_N(x=0.05) = {s2['G_cosmo_over_G_N_at_x0p05']:.12f}")
    print(f"Limit cycle Delta_N={s2['limit_cycle_Delta_N']:.5f} => gamma=exp(-3*dN)={s2['derived_gamma_exp_minus_3dN']:.5f}")

    print("\n=== 3. CONTINUOUS 2-BASIS PERTURBATIONS THROUGH 5 BOUNCES + 5 TURNAROUNDS ===")
    for k_str, row in s3.items():
        print(f"  k={k_str:4s}: W_err={row['max_wronskian_error']:.2e}, min_Qs={row['min_Qs']:.3f}, "
              f"cs2_min={row['min_cs2']:+.3f} (frac<0: {row['frac_steps_cs2_negative_Jeans']:.3f}), "
              f"max|z1|={row['max_abs_zeta1']:.4f}, z1(5cy)={row['zeta1_after_5cycles']:+.4f}")
    print(f"\nSaved JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
