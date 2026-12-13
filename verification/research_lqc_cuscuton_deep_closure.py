#!/usr/bin/env python3
"""
Deep-closure symbolic + numerical verification across all 4 remaining frontiers
of the standalone screened LQC-Cuscuton cyclic cosmology:

1. Two candidate k-essence modifications of -sqrt(2X): one introduces a
   ghost and the other a small-X gradient instability.
2. Homogeneous Bianchi IX shear and curvature in an effective screened
   background, with a scan over the curvature scale.
3. Two-basis turnaround transfer for a finite grid of k and x_s.
4. Spectator and tensor mode integration through the bounce. The ratio of
   their powers is NOT the observable tensor-to-curvature ratio.

Scientific honesty notice:
- Standalone effective Cuscuton-cyclic model (NOT derived from NVG's action;
  rho_c is a free input scale).
- No conversion of spectator fluctuations delta_sigma -> adiabatic zeta
  is computed here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from cuscuton_common import (
    ALPHA_SQRT, V_compact_periodic, cuscuton_screened_bg, make_twofield_ekpyrotic,
    require, resolve_out_json,
)


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_deep_closure.json")

# Shared screened LQC-Cuscuton parameters (M_Pl = 1, rho_c = 1)
DELTA0 = 1.0
X_SCREEN = 0.002

# Smooth periodic even plateau-well potential V(phi)
P_PERIOD = 4.0
V_DE = 0.005 + 2.0 * DELTA0 * X_SCREEN
V_EK = 0.40
KAPPA_WELL = 2.5
SKEW_PHASE = 0.4

# V_BIX(beta) = U(2*beta)/3, with the overall curvature scale in k_scale.
# Bramberger & Lehners, arXiv:1901.10198, Eqs. (6)-(12):
# (3/4) sum[d(2*beta)/dt]^2 = 3 sum[betadot^2].
BIX_SHEAR_COEFF = 3.0


def V_and_Vp(phi: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Smooth C^inf periodic even plateau-well potential V(phi) and dV/dphi."""
    return V_compact_periodic(phi, V_DE=V_DE, V_ek=V_EK, P=P_PERIOD, kappa=KAPPA_WELL, skew=SKEW_PHASE)


def cuscuton_bg(q: np.ndarray | float) -> tuple:
    """Two-scale C^inf X > 0 screened LQC-Cuscuton parametric functions."""
    return cuscuton_screened_bg(q, delta0=DELTA0, x_s=X_SCREEN)


def bix_V_grad(bp: float, bm: float) -> tuple[float, float, float]:
    """Misner Bianchi IX curvature potential V_BIX(beta_+, beta_-) and gradients."""
    s3 = math.sqrt(3.0)
    # Do not clip individual arguments: the returned gradients would then
    # cease to be derivatives of the curvature potential.
    e_m8 = math.exp(-8.0 * bp)
    e_m2 = math.exp(-2.0 * bp)
    e_p4 = math.exp(4.0 * bp)
    c2 = math.cosh(2.0 * s3 * bm)
    s2 = math.sinh(2.0 * s3 * bm)
    c4 = math.cosh(4.0 * s3 * bm)
    s4 = math.sinh(4.0 * s3 * bm)
    val = (e_m8 - 4.0 * e_m2 * c2 + 2.0 * e_p4 * (c4 - 1.0)) / 3.0
    dv_bp = (-8.0 * e_m8 + 8.0 * e_m2 * c2 + 8.0 * e_p4 * (c4 - 1.0)) / 3.0
    dv_bm = (-8.0 * s3 * e_m2 * s2 + 8.0 * s3 * e_p4 * s4) / 3.0
    return val, dv_bp, dv_bm


def section1_uv_kessence_nogo() -> dict:
    """Check the stability of two modifications of -sqrt(2X)."""
    X, eps, Lam = sp.symbols("X eps Lam", positive=True)

    P1 = -sp.sqrt(2 * X + eps**2)
    kin1 = sp.simplify(sp.diff(P1, X) + 2 * X * sp.diff(P1, X, 2))
    cs2_1 = sp.simplify(sp.diff(P1, X) / kin1)
    require(sp.simplify(kin1 - (-eps**2 / (2 * X + eps**2) ** sp.Rational(3, 2))) == 0)
    require(sp.simplify(cs2_1 - (2 * X / eps**2 + 1)) == 0)

    P2 = -sp.sqrt(2 * X) + X**2 / Lam**4
    kin2 = sp.simplify(sp.diff(P2, X) + 2 * X * sp.diff(P2, X, 2))
    cs2_2 = sp.simplify(sp.diff(P2, X) / kin2)
    require(sp.simplify(kin2 - 6 * X / Lam**4) == 0)
    require(sp.simplify(cs2_2 - (sp.Rational(1, 3) - sp.sqrt(2) * Lam**4 / (12 * X ** sp.Rational(3, 2)))) == 0)
    cutoff = (Lam**4 / (2 * sp.sqrt(2))) ** sp.Rational(2, 3)
    require(sp.simplify(cs2_2.subs(X, cutoff)) == 0, "Gradient-instability threshold mismatch")

    return {
        "P1_regularized_sqrt": {
            "P": str(P1),
            "P_X": str(sp.diff(P1, X)),
            "kinetic_coeff_P_X_plus_2X_P_XX": str(kin1),
            "sound_speed_sq": str(cs2_1),
            "verdict": "GHOST everywhere (kin1 < 0) + superluminal",
        },
        "P2_higher_X_correction": {
            "P": str(P2),
            "P_X": str(sp.diff(P2, X)),
            "kinetic_coeff_P_X_plus_2X_P_XX": str(kin2),
            "sound_speed_sq": str(cs2_2),
            "gradient_instability_bound": "X < (Lam^4 / (2*sqrt(2)))^(2/3)",
            "verdict": "GRADIENT INSTABILITY at small X (turning around X -> 0)",
        },
        "implication": (
            "Neither of these two P(X) candidates is healthy near X=0. "
            "This is not a no-go theorem for arbitrary P(X)."
        ),
    }


def _run_bianchi9(k_scale: float, t_end: float) -> dict:
    """Couple homogeneous Bianchi IX shear and curvature to the screened Friedmann law."""
    def rhs(_t: float, y: np.ndarray) -> list[float]:
        ln_a, phi, phidot, q, bp, bpdot, bm, bmdot = y
        _x, _c2q, _s2q, _e, _f, drho_dx, H, _rho_q = cuscuton_bg(q)
        _, vp = V_and_Vp(phi)
        vb, dvp, dvm = bix_V_grad(bp, bm)
        inv_a2 = math.exp(-2.0 * ln_a)
        rho_K = k_scale * inv_a2 * vb
        rho_sh = BIX_SHEAR_COEFF * (bpdot**2 + bmdot**2)
        Q_tot = phidot**2 + 2.0 * rho_sh + (2.0 / 3.0) * rho_K
        qdot = ALPHA_SQRT * Q_tot / float(drho_dx)
        phiddot = -3.0 * float(H) * phidot - float(vp)
        force_scale = k_scale * inv_a2 / (2.0 * BIX_SHEAR_COEFF)
        bpddot = -3.0 * float(H) * bpdot - force_scale * dvp
        bmddot = -3.0 * float(H) * bmdot - force_scale * dvm
        return [float(H), phidot, phiddot, qdot, bpdot, bpddot, bmdot, bmddot]

    bp0, bm0, bpd0, bmd0 = 0.25, 0.20, 0.25, -0.20
    vb0, _, _ = bix_V_grad(bp0, bm0)
    rho_K0 = k_scale * vb0
    rho_sh0 = BIX_SHEAR_COEFF * (bpd0**2 + bmd0**2)
    rho_b = float(cuscuton_bg(0.0)[-1])
    v0, _ = V_and_Vp(0.0)
    rad_arg = rho_b - float(v0) - rho_sh0 - rho_K0
    if rad_arg <= 0:
        return {"k_scale": k_scale, "status": "initial_radicand_nonpositive"}

    phidot0 = math.sqrt(2.0 * rad_arg)
    sol = solve_ivp(
        rhs,
        (0.0, t_end),
        [0.0, 0.0, phidot0, 0.0, bp0, bpd0, bm0, bmd0],
        events=lambda _t, y: math.sin(y[3]),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        max_step=0.03,
    )
    if not sol.success:
        return {"k_scale": k_scale, "status": "solver_failed", "message": sol.message}

    ln_a, phi, phidot, q, bp, bpdot, bm, bmdot = sol.y
    _x, _c2q, _s2q, _e, _f, _dr, _H, rho_q_arr = cuscuton_bg(q)
    v_arr, _ = V_and_Vp(phi)
    vb_arr = np.array([bix_V_grad(bp[i], bm[i])[0] for i in range(len(q))])
    rho_sh_arr = BIX_SHEAR_COEFF * (bpdot**2 + bmdot**2)
    rho_K_arr = k_scale * np.exp(-2.0 * ln_a) * vb_arr
    max_err = float(np.max(np.abs((0.5 * phidot**2 + v_arr + rho_sh_arr + rho_K_arr) - rho_q_arr)))

    bounces = sol.y_events[0]
    n_bounces = len(bounces) - 1
    require(np.allclose(bounces[:, 3], np.arange(n_bounces + 1) * math.pi, rtol=0, atol=1e-10),
            f"Missing or reversed q crossing at k_scale={k_scale}")
    dNs = np.diff(bounces[:, 0])
    traj = [
        {
            "bounce": n,
            "ln_a": float(la),
            "beta_plus": float(bp_b),
            "beta_minus": float(bm_b),
            "rho_shear": float(BIX_SHEAR_COEFF * (bpd_b**2 + bmd_b**2)),
            "abs_rho_K": float(abs(k_scale * math.exp(-2 * la) * bix_V_grad(bp_b, bm_b)[0])),
        }
        for n, (la, _, _, _, bp_b, bpd_b, bm_b, bmd_b) in enumerate(bounces)
    ]
    survives = n_bounces >= 10 and (len(dNs) > 0 and float(np.mean(dNs[-3:])) > 0.1)
    return {
        "k_scale": k_scale,
        "status": "attractor_survives" if survives else "attractor_stalled_or_recollapsed",
        "num_bounces": n_bounces,
        "max_abs_energy_constraint_error": max_err,
        "last3_Delta_N": [float(d) for d in dNs[-3:]] if len(dNs) >= 3 else [float(d) for d in dNs],
        "final_rho_shear": float(rho_sh_arr[-1]),
        "final_abs_rho_K": float(abs(rho_K_arr[-1])),
        "traj": traj,
    }


def section2_bianchi9_mixmaster() -> dict:
    """Run primary Bianchi IX simulation + 3-sphere curvature threshold scan."""
    primary = _run_bianchi9(0.02, 120.0)
    require(primary["status"] == "attractor_survives" and primary["num_bounces"] >= 19)
    require(primary["max_abs_energy_constraint_error"] < 1e-10)
    require(math.isclose(primary["traj"][0]["rho_shear"], 0.3075), "Wrong shear normalization")
    require(primary["traj"][0]["rho_shear"] / primary["traj"][15]["rho_shear"] > 1e8)
    require(primary["traj"][19]["rho_shear"] < 1e-10)
    require(primary["traj"][0]["abs_rho_K"] / primary["traj"][15]["abs_rho_K"] > 1e4)

    scan = []
    for ks in [0.005, 0.02, 0.05, 0.10, 0.20]:
        res = _run_bianchi9(ks, 80.0)
        require(res["status"] == "attractor_survives", f"Curvature scan failed at k_scale={ks}: {res['status']}")
        require(res["max_abs_energy_constraint_error"] < 1e-10, f"Constraint drift at k_scale={ks}")
        res_compact = {k: v for k, v in res.items() if k != "traj"}
        scan.append(res_compact)

    return {
        "shear_energy_coefficient": BIX_SHEAR_COEFF,
        "primary_k0p02": primary,
        "curvature_threshold_scan": scan,
        "curvature_scan_note": (
            "All 5 tested values k_scale in [0.005, 0.20] survived without stalling; "
            "no breakdown threshold was reached within this scan range."
        ),
    }


def section3_turnaround_ir_scaling() -> dict:
    """Local turnaround with Y=0.25/a^6; both unit canonical initial conditions."""
    k_vals = [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 5.0]
    xs_vals = [0.005, 0.002, 0.0005, 0.0001, 2e-5]
    scan = []
    trends = []

    for k_val in k_vals:
        by_k = []
        for xs_try in xs_vals:
            def rhs_turn(_t: float, y: np.ndarray, kv: float = k_val, xs: float = xs_try) -> list[float]:
                ln_a_t, q_t, z1, p1, z2, p2 = y
                xt = math.cos(q_t) ** 2
                c2 = math.cos(2.0 * q_t)
                ratio = xt / xs
                et = math.exp(-ratio) if ratio < 700.0 else 0.0
                dr = 1.0 + 2.0 * DELTA0 * et
                Ht = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q_t)
                Yt = 0.25 * math.exp(-6.0 * ln_a_t)
                At = Ht**2
                Hdt = Yt * c2 / dr
                HYdt = -6.0 * At * Yt
                Hxdt = -6.0 * At * Yt / dr
                Hdrdt = (-2.0 * DELTA0 / xs) * et * Hxdt
                HHddt = (HYdt * c2 + Yt * (2.0 * Hxdt * dr - c2 * Hdrdt) / dr) / dr
                at = math.exp(ln_a_t)
                Kt = (kv / at) ** 2
                Qst = Yt * (Kt + 3.0 * Yt) / (At * Kt + Yt * (3.0 * At + Hdt + Yt))
                Nt = (
                    At * Kt**2
                    + (-6 * At * Hdt - HHddt - (Hdt / Yt) * HYdt - 2 * HYdt + 2 * Hdt**2 + 3 * Hdt * Yt + Yt**2) * Kt
                    - Yt * (12 * At * Hdt + 3 * At * Yt + 3 * HHddt + 3 * HYdt - 2 * Hdt**2 - Hdt * Yt + Yt**2)
                )
                Dt = At * Kt**2 + Yt * (6 * At + Hdt + Yt) * Kt + 3 * Yt**2 * (3 * At + Hdt + Yt)
                cs2t = Nt / Dt
                bt = (at**3) * Qst
                return [Ht, 2.0 * ALPHA_SQRT * Yt / dr,
                        p1 / bt, -bt * cs2t * Kt * z1, p2 / bt, -bt * cs2t * Kt * z2]

            def ev_end(_t: float, y: np.ndarray) -> float:
                return y[1] - 0.65 * math.pi

            ev_end.terminal = True
            st = solve_ivp(
                rhs_turn,
                (0.0, 20.0),
                [0.0, 0.35 * math.pi, 1.0, 0.0, 0.0, 1.0],
                events=ev_end,
                method="DOP853",
                rtol=1e-11,
                atol=1e-13,
                max_step=0.005,
            )
            require(st.success and len(st.t_events[0]) == 1)
            z1, p1, z2, p2 = st.y[2:]
            w_err = float(np.max(np.abs(z1 * p2 - z2 * p1 - 1.0)))
            require(w_err < 1e-8, f"Transfer determinant drift at k={k_val}, x_s={xs_try}: {w_err}")
            row = {
                "k": k_val,
                "x_s": xs_try,
                "dt_turn": float(st.t[-1]),
                "max_abs_zeta1": float(np.max(np.abs(z1))),
                "max_abs_zeta2": float(np.max(np.abs(z2))),
                "max_wronskian_error": w_err,
                "abs_zeta1_end_minus_1": float(abs(z1[-1] - 1.0)),
            }
            by_k.append(row)
        scan.extend(by_k)
        decreasing = all(b["max_abs_zeta1"] <= a["max_abs_zeta1"] + 1e-12
                         for a, b in zip(by_k, by_k[1:]))
        trends.append({"k": k_val, "max_abs_zeta1_nonincreasing_as_xs_decreases": decreasing})
        # Regression examples, not assertions of a bound across untested k.
        if k_val == 0.1:
            require(decreasing, "Lost the k=0.1 reference trend")
        if k_val == 0.3:
            require(by_k[0]["max_abs_zeta1"] > 1.15, "Lost the k=0.3 counterexample")
        if k_val == 0.4:
            require(not decreasing, "Lost the k=0.4 counterexample")

    return {"k0p1_summary": [r for r in scan if r["k"] == 0.1], "multi_k_xs_scan": scan, "trends": trends}


def section4_direct_2field_cmb_spectrum() -> dict:
    """Integrate spectator and tensor modes on an unscreened single-bounce background."""
    c_ek = 6.0
    # Share the smooth potential, but use the linear b=-beta*phi, no turn.
    eps_ek, beta, _, W_all = make_twofield_ekpyrotic(c_ek, A_turn=0.0)

    p_ek = 1.0 / eps_ek
    t_init = -1e4
    H_init = p_ek / t_init
    phidot_init = 2.0 / (c_ek * t_init)
    rho_init = 3.0 * H_init**2
    V_target = rho_init - 0.5 * phidot_init**2
    phi_init = brentq(lambda p: W_all(p, 0.0)[0] - V_target, 0.5, 10.0)
    q_init = -math.acos(math.sqrt(rho_init))

    def rhs_bg(_t: float, y: np.ndarray) -> list[float]:
        _ln_a, phi, phidot, q = y
        H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
        vp = W_all(phi, 0.0)[1]
        return [H, phidot, -3.0 * H * phidot - float(vp), ALPHA_SQRT * phidot**2]

    def ev_post(_t: float, y: np.ndarray) -> float:
        return y[3] - 0.35 * math.pi

    ev_post.terminal = True
    sol_bg = solve_ivp(
        rhs_bg,
        (t_init, 500.0),
        [0.0, phi_init, phidot_init, q_init],
        events=ev_post,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    require(sol_bg.success and len(sol_bg.t_events[0]) == 1)

    ln_a_bg, phi_bg, phidot_bg, q_bg = sol_bg.y
    v_bg_arr = np.array([W_all(p, 0.0)[0] for p in phi_bg])
    bg_err = float(np.max(np.abs((0.5 * phidot_bg**2 + v_bg_arr) - np.cos(q_bg) ** 2)))
    require(bg_err < 1e-11)
    t_end = float(sol_bg.t[-1])

    ks = np.geomspace(0.003, 0.03, 12)
    mode_rows = []
    max_ws_err = 0.0

    for k_val in ks:
        t_s = max(t_init, -50.0 / float(k_val))
        ln_a_s, phi_s, phidot_s, q_s = sol_bg.sol(t_s)
        a_s = math.exp(float(ln_a_s))
        H_s = (ALPHA_SQRT / 3.0) * math.sin(2.0 * float(q_s))
        b_s = -beta * float(phi_s)
        z_s = a_s * math.exp(b_s)
        zdot_over_z = H_s - beta * float(phidot_s)

        ds0 = (1.0 / (z_s * math.sqrt(2.0 * float(k_val)))) + 0j
        dsdot0 = (-1j * (float(k_val) / a_s) - zdot_over_z) * ds0
        h0 = (1.0 / (a_s * math.sqrt(float(k_val)))) + 0j
        hdot0 = (-1j * (float(k_val) / a_s) - H_s) * h0

        def rhs_mode(t: float, ym: np.ndarray) -> list[float]:
            ln_a_m, _phi_m, phidot_m, q_m = sol_bg.sol(t)
            a_m = math.exp(float(ln_a_m))
            H_m = (ALPHA_SQRT / 3.0) * math.sin(2.0 * float(q_m))
            bdot_m = -beta * float(phidot_m)
            K_m = (float(k_val) / a_m) ** 2
            ds_r, ds_i, dsd_r, dsd_i, h_r, h_i, hd_r, hd_i = ym
            fric_s = 3.0 * H_m + 2.0 * bdot_m
            fric_t = 3.0 * H_m
            return [
                dsd_r,
                dsd_i,
                -fric_s * dsd_r - K_m * ds_r,
                -fric_s * dsd_i - K_m * ds_i,
                hd_r,
                hd_i,
                -fric_t * hd_r - K_m * h_r,
                -fric_t * hd_i - K_m * h_i,
            ]

        ym0 = [ds0.real, ds0.imag, dsdot0.real, dsdot0.imag, h0.real, h0.imag, hdot0.real, hdot0.imag]
        sm = solve_ivp(rhs_mode, (t_s, t_end), ym0, method="DOP853", rtol=1e-10, atol=1e-12)
        require(sm.success)

        y_e = sol_bg.sol(t_end)
        a_e = math.exp(float(y_e[0]))
        b_e = -beta * float(y_e[1])
        ds_e = sm.y[0, -1] + 1j * sm.y[1, -1]
        dsd_e = sm.y[2, -1] + 1j * sm.y[3, -1]
        h_e = sm.y[4, -1] + 1j * sm.y[5, -1]

        W_s = float(np.imag((a_e**3) * math.exp(2.0 * b_e) * np.conj(ds_e) * dsd_e))
        ws_err = abs(W_s + 0.5)
        max_ws_err = max(max_ws_err, ws_err)

        P_s = (float(k_val) ** 3 / (2.0 * math.pi**2)) * (abs(ds_e) ** 2)
        P_t = (2.0 * float(k_val) ** 3 / (math.pi**2)) * (abs(h_e) ** 2)
        mode_rows.append(
            {"k": float(k_val), "P_spectator": float(P_s), "P_tensor": float(P_t),
             "tensor_over_spectator": float(P_t / P_s), "wronskian_err": ws_err}
        )

    require(max_ws_err < 1e-6, f"Spectator Wronskian err too large: {max_ws_err}")
    k_arr = np.array([m["k"] for m in mode_rows])
    Ps_arr = np.array([m["P_spectator"] for m in mode_rows])
    Pt_arr = np.array([m["P_tensor"] for m in mode_rows])
    ratios = np.array([m["tensor_over_spectator"] for m in mode_rows])
    require(np.all(np.isfinite(ratios) & (ratios > 0)), "Invalid tensor/spectator ratio")

    slope_s, _ = np.polyfit(np.log(k_arr), np.log(Ps_arr), 1)
    slope_t, _ = np.polyfit(np.log(k_arr), np.log(Pt_arr), 1)
    ns_fit = float(1.0 + slope_s)
    nt_fit = float(slope_t)
    require(0.955 <= ns_fit <= 0.975, f"Fitted n_s out of range: {ns_fit}")
    require(nt_fit > 1.8, f"Expected blue tensor tilt > 1.8, got {nt_fit}")

    return {
        "c_ek": c_ek,
        "eps_ek": eps_ek,
        "w_ek": (2.0 * eps_ek / 3.0) - 1.0,
        "beta": beta,
        "max_bg_constraint_error": bg_err,
        "max_spectator_wronskian_error": max_ws_err,
        "fitted_n_s": ns_fit,
        "fitted_n_t": nt_fit,
        "tensor_over_spectator_min": float(np.min(ratios)),
        "tensor_over_spectator_max": float(np.max(ratios)),
        "modes": mode_rows,
        "conversion_caveat": (
            "Measures the pre-conversion spectator entropy power spectrum P_delta_sigma(k) after the bounce; "
            "no conversion to adiabatic curvature zeta is included. P_t/P_delta_sigma is not r."
        ),
    }


def main() -> None:
    s1 = section1_uv_kessence_nogo()
    s2 = section2_bianchi9_mixmaster()
    s3 = section3_turnaround_ir_scaling()
    s4 = section4_direct_2field_cmb_spectrum()

    payload = {
        "model_status": "standalone_screened_lqc_cuscuton_deep_closure_not_NVG",
        "section1_uv_kessence_nogo": s1,
        "section2_bianchi9_mixmaster": s2,
        "section3_turnaround_ir_scaling": s3,
        "section4_direct_2field_cmb_spectrum": s4,
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print("=== 1. TWO k-ESSENCE CANDIDATES FOR -sqrt(2X) ===")
    print(f"  P1: {s1['P1_regularized_sqrt']['verdict']}")
    print(f"  P2: {s1['P2_higher_X_correction']['verdict']}")

    print("\n=== 2. EFFECTIVE HOMOGENEOUS BIANCHI IX + CURVATURE SCAN ===")
    p9 = s2["primary_k0p02"]
    print(f"  Primary (k_scale=0.02): bounces={p9['num_bounces']}, err={p9['max_abs_energy_constraint_error']:.2e}, "
          f"rho_shear #0={p9['traj'][0]['rho_shear']:.3e} -> #15={p9['traj'][15]['rho_shear']:.3e}")
    for row in s2["curvature_threshold_scan"]:
        print(f"  Scan k_scale={row['k_scale']:5.3f}: status={row['status']}, bounces={row['num_bounces']}, "
              f"final_shear={row['final_rho_shear']:.2e}")

    print("\n=== 3. TURNAROUND IR SCALING AS x_s -> 0 (MULTI-k) ===")
    for row in s3["k0p1_summary"]:
        print(f"  k=0.1, x_s={row['x_s']:7.5f}: max|z1|={row['max_abs_zeta1']:.6f}, |z1_end-1|={row['abs_zeta1_end_minus_1']:.3e}")
    max_all_k = max(r["max_abs_zeta1"] for r in s3["multi_k_xs_scan"])
    max_all_k_2 = max(r["max_abs_zeta2"] for r in s3["multi_k_xs_scan"])
    print(f"  On the grid: max|z1| = {max_all_k:.6f}, max|z2| = {max_all_k_2:.6f}")

    print("\n=== 4. SPECTATOR AND TENSOR SPECTRA THROUGH ONE BOUNCE ===")
    print(f"  n_s (spectator) = {s4['fitted_n_s']:.5f}, n_t = {s4['fitted_n_t']:+.4f}, "
          f"P_t/P_spectator in [{s4['tensor_over_spectator_min']:.2e}, {s4['tensor_over_spectator_max']:.2e}]")
    print(f"\nSaved JSON -> {out_json}")


if __name__ == "__main__":
    main()
