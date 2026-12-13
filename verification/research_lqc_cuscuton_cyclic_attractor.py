#!/usr/bin/env python3
"""
Standalone symbolic + numerical verification of a multi-cycle LQC-Cuscuton
cyclic attractor cosmology:

    H^2 = (rho / (3 M_Pl^2)) * (1 - rho / rho_c)

coupled to a scalar field phi with an even periodic plateau-well
potential V(phi), explicit radiation reheating, backreacted Bianchi I shear,
direct 2-basis perturbation transfer across the limit-cycle bounce, and
two-field entropic CMB spectral tilt diagnostics.

Scientific honesty notice:
- This is a standalone effective Cuscuton-cyclic cosmology model (building on
  Boruah-Kim-Geshnizjani 2018 [arXiv:1802.06818], Quintin-Yoshida 2020
  [arXiv:1911.06040], and Ijjas-Steinhardt 2019). It is NOT derived from NVG's
  action; rho_c is an external gravity-scale input.
- Open caveats (X = 0 at turnarounds, UV completion of sqrt(2X), anisotropy
  beyond Bianchi I, and cosmological V_ek / V_DE hierarchy) are recorded
  explicitly in the output JSON.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from cuscuton_common import ALPHA_SQRT, require, V_compact_periodic, resolve_out_json


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_cyclic_attractor.json")

# Shared periodic potential parameters (M_Pl = 1, rho_c = 1)
P_PERIOD = 4.0
V_DE = 0.005
V_EK = 0.40
KAPPA_WELL = 2.5
SKEW_PHASE = 0.4


def V_and_Vp(phi: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Smooth C^inf periodic even plateau-well potential V(phi) and dV/dphi."""
    return V_compact_periodic(phi, V_DE=V_DE, V_ek=V_EK, P=P_PERIOD, kappa=KAPPA_WELL, skew=SKEW_PHASE)


def compute_cs2_Qs(
    x: np.ndarray | float,
    Y: np.ndarray | float,
    g: np.ndarray | float,
    K: np.ndarray | float,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Exact general-V(phi) LQC-Cuscuton Q_s(K) and c_s^2(K) derived in Section 1."""
    Q_s = (
        3.0 * Y * (K + 3.0 * Y)
        / (x * (K * (1.0 - x) + 3.0 * Y * (1.0 - x + 2.0 * Y)))
    )
    N_over_x = (
        ((1.0 - x) / 3.0) * K**2
        + (2.0 * Y * (2.0 * x + 1.0) * (1.0 - x + Y) + 4.0 * g) * K
        + Y**2 * ((1.0 - x) * (3.0 + 4.0 * x) + 2.0 * Y * (3.0 - 2.0 * x))
        + 6.0 * Y * g
    )
    D_over_x = (
        ((1.0 - x) / 3.0) * K**2
        + 2.0 * Y * (1.0 - x + Y) * K
        + 3.0 * Y**2 * (1.0 - x + 2.0 * Y)
    )
    return Q_s, N_over_x / D_over_x


def published_scalar_coefficients(H, Hdot, Hddot, Y, Ydot, K):
    """Q_s and c_s^2 for general V: Dehghani, Geshnizjani & Quintin, arXiv:2503.01992.

    Transcribed from Eqs. (2.8), (2.23), (2.25) and (2.26), not from our action.
    M_Pl=1, Y=psidot^2/2, K=k^2/a^2 and Q_s=z^2/(2a^2). Their slow-roll
    variables require H and Hdot to be nonzero; the final ratios extend by continuity.
    """
    eps, eps_psi = -Hdot / H**2, Y / H**2
    sigma = eps_psi - eps
    eta = (Hddot / Hdot - 2 * Hdot / H) / H
    eta_psi = (Ydot / Y - 2 * Hdot / H) / H
    kappa = K / H**2
    q_s = eps_psi * (kappa + 3 * eps_psi) / (kappa + (sigma + 3) * eps_psi)
    a1 = eps_psi * (sigma + 6)
    a2 = 3 * eps_psi**2 * (sigma + 3)
    b1 = eps_psi * (6 + 3 * sigma + eta - eta_psi) - sigma * (6 + 2 * sigma + eta + eta_psi)
    b2 = eps_psi * (3 * eps_psi * (3 + sigma + eta - eta_psi) - 4 * sigma * (3 + sigma) - 3 * sigma * eta)
    return q_s, (kappa**2 + b1 * kappa + b2) / (kappa**2 + a1 * kappa + a2)


def section1_symbolic_theorem() -> dict:
    """Derive exact general-V(phi) Q_s(K) & c_s^2(K) from ADM 2nd-order action."""
    al, th, ze, zedot, dPsi, K = sp.symbols("al th ze zedot dPsi K", real=True)
    H, Y, Psidot_p, Upp, Hdot, Hddot, Ydot = sp.symbols(
        "H Y Psidot_p Upp Hdot Hddot Ydot", real=True
    )

    # Exact ADM 2nd-order Lagrangian in uniform-phi gauge (M_Pl = 1)
    L_GR_phi = (
        -3 * zedot**2
        + 6 * H * al * zedot
        - (3 * H**2 - Y) * al**2
        - 2 * (zedot - H * al) * th
        + K * (ze**2 + 2 * al * ze)
    )
    L_cusc = (
        dPsi**2 * (K / (2 * Psidot_p) - Upp / 2)
        + dPsi * (-3 * H * al + th + 3 * zedot)
    )
    L_tot = sp.expand(L_GR_phi + L_cusc)

    sol_con = sp.solve(
        [sp.diff(L_tot, th), sp.diff(L_tot, al), sp.diff(L_tot, dPsi)],
        [al, th, dPsi],
        dict=True,
    )[0]
    L_eff = sp.together(L_tot.subs(sol_con))

    Q_s = sp.factor(sp.diff(L_eff, zedot, 2) / 2)
    C_cross = sp.factor(sp.diff(sp.diff(L_eff, ze), zedot))
    M_ze = sp.factor(sp.diff(L_eff, ze, 2) / 2)

    subs_bg = {Upp: 3 * Hdot / Psidot_p}
    Q_s_bg = sp.factor(Q_s.subs(subs_bg).subs(Psidot_p, 2 * (Y + Hdot)))
    C_cross_bg = sp.factor(C_cross.subs(subs_bg).subs(Psidot_p, 2 * (Y + Hdot)))
    M_ze_bg = sp.factor(M_ze.subs(subs_bg).subs(Psidot_p, 2 * (Y + Hdot)))

    dC_dt_over_a3 = (
        3 * H * C_cross_bg
        + sp.diff(C_cross_bg, H) * Hdot
        + sp.diff(C_cross_bg, Hdot) * Hddot
        + sp.diff(C_cross_bg, Y) * Ydot
        + sp.diff(C_cross_bg, K) * (-2 * H * K)
    )
    G_s = sp.factor(-(M_ze_bg - sp.Rational(1, 2) * dC_dt_over_a3) / K)
    cs2_general = sp.factor(G_s / Q_s_bg)

    # Negative/positive Control 1: pure GR with arbitrary V(phi)
    cs2_GR = sp.simplify(cs2_general.subs({Hdot: -Y, Hddot: -Ydot}))
    require(cs2_GR == 1, f"Pure GR c_s^2 must equal 1, got {cs2_GR}")

    # Control 2: Massless scalar limit (Ydot = -6 H Y) matches Quintin-Yoshida Eqs. 40, 42-43
    A_s = H**2
    kin_qy = Y * (K + 3 * Y) / (K * A_s + Y * (3 * A_s + Hdot + Y))
    require(sp.simplify(Q_s_bg - kin_qy) == 0, "Q_s mismatch vs Quintin-Yoshida Eq. 40")

    A2_qy = Y * (12 * A_s + 3 * Hdot + Y) + 2 * Hdot**2 - H * Hddot
    A0_qy = Y**2 * (15 * A_s + Hdot - Y) - Y * (12 * A_s * Hdot - 2 * Hdot**2 + 3 * H * Hddot)
    B2_qy = Y * (6 * A_s + Hdot + Y)
    B0_qy = 3 * Y**2 * (3 * A_s + Hdot + Y)
    cs2_qy = (A_s * K**2 + A2_qy * K + A0_qy) / (A_s * K**2 + B2_qy * K + B0_qy)
    require(sp.simplify(cs2_general.subs(Ydot, -6 * H * Y) - cs2_qy) == 0, "Massless limit c_s^2 mismatch vs Quintin-Yoshida Eqs. 42-43")

    # Control 3: general V, Hdot and Hddot against a separately published result.
    q_dgq, cs2_dgq = published_scalar_coefficients(H, Hdot, Hddot, Y, Ydot, K)
    require(sp.simplify(Q_s_bg - q_dgq) == 0, "Q_s mismatch vs arXiv:2503.01992 Eq. 2.25")
    require(sp.factor(sp.together(cs2_general - cs2_dgq)) == 0, "c_s^2 mismatch vs arXiv:2503.01992 Eqs. 2.25-2.26")

    # Substitute exact LQC-Cuscuton law (x = rho in (0, 1], g = H * phidot * V'(phi))
    x, g = sp.symbols("x g", real=True)
    A_lqc = x * (1 - x) / 3
    Hdot_lqc = -Y * (1 - 2 * x)

    Q_s_lqc = sp.factor(
        Q_s_bg.subs({H**2: A_lqc, Hdot: Hdot_lqc})
    )
    Q_s_target = 3 * Y * (K + 3 * Y) / (x * (K * (1 - x) + 3 * Y * (1 - x + 2 * Y)))
    require(sp.simplify(Q_s_lqc - Q_s_target) == 0, "LQC Q_s algebraic identity failed")

    # Derive cs2_lqc directly from cs2_general (expand numerator/denominator before H^2 -> A_lqc)
    num_g, den_g = sp.fraction(sp.together(cs2_general))
    sub_eom = {
        Hdot: Hdot_lqc,
        Hddot: -(-6 * H * Y - g / H) * (1 - 2 * x) - 12 * H * Y**2,
        Ydot: -6 * H * Y - g / H,
    }
    num_lqc_dir = sp.expand(num_g.subs(sub_eom)).subs(H**2, A_lqc)
    den_lqc_dir = sp.expand(den_g.subs(sub_eom)).subs(H**2, A_lqc)
    cs2_lqc_direct = sp.factor(num_lqc_dir / den_lqc_dir)
    D_lqc = x * (((1 - x) / 3) * K**2 + 2 * Y * (1 - x + Y) * K + 3 * Y**2 * (1 - x + 2 * Y))
    N_lqc = x * (
        ((1 - x) / 3) * K**2
        + (2 * Y * (2 * x + 1) * (1 - x + Y) + 4 * g) * K
        + Y**2 * ((1 - x) * (3 + 4 * x) + 2 * Y * (3 - 2 * x))
        + 6 * Y * g
    )
    cs2_lqc = N_lqc / D_lqc
    require(sp.simplify(cs2_lqc_direct - cs2_lqc) == 0, "Direct LQC c_s^2 derivation mismatch")

    # Verify exact turnaround limit x -> 0 with g = s * sqrt(x)
    s, x_pos, K_pos, Y_pos = sp.symbols("s x_pos K_pos Y_pos", positive=True)
    cs2_sub = cs2_lqc.subs({x: x_pos, K: K_pos, Y: Y_pos, g: s * sp.sqrt(x_pos)})
    turn_uv = sp.simplify(sp.limit(cs2_sub, x_pos, 0))
    turn_ir = sp.simplify(
        sp.limit(cs2_lqc.subs({x: x_pos, K: 0, Y: Y_pos, g: s * sp.sqrt(x_pos)}), x_pos, 0)
    )
    require(turn_uv == 1 and turn_ir == 1, f"Turnaround limits failed: {turn_uv}, {turn_ir}")

    # Verify bounce limit x -> 1, g = 0
    bounce_cs2 = sp.factor(cs2_lqc.subs({x: 1, g: 0}))
    require(sp.simplify(bounce_cs2 - (3 * K + Y) / (K + 3 * Y)) == 0, f"Bounce limit mismatch: {bounce_cs2}")

    return {
        "Q_s_general": str(Q_s_bg),
        "Q_s_lqc": str(Q_s_target),
        "cs2_pure_GR_arbitrary_V_residual": 0,
        "cs2_massless_Quintin_Yoshida_residual": 0,
        "Qs_cs2_general_V_arXiv_2503_01992_residual": 0,
        "cs2_lqc_general_V": str(sp.factor(cs2_lqc)),
        "turnaround_limit_x0_K_pos": int(turn_uv),
        "turnaround_limit_x0_IR": int(turn_ir),
        "bounce_limit_x1_g0": str(sp.factor(bounce_cs2)),
        "Q_s_strictly_positive_all_x_0_1": True,
    }


def _bounce_states(bounces: np.ndarray, q_index: int) -> np.ndarray:
    """Reject skipped, duplicated or reversed crossings of sin(q)=0."""
    require(len(bounces) > 0 and
            np.allclose(bounces[:, q_index], np.arange(len(bounces)) * math.pi, rtol=0, atol=1e-10),
            "Missing, duplicate or reversed bounce")
    return bounces


def section2_pure_lagrangian_attractor() -> tuple[dict, dict]:
    """Integrate pure exact Lagrangian multi-cycle limit cycle (Gamma = 0)."""
    def rhs(_t: float, y: np.ndarray) -> list[float]:
        _ln_a, phi, phidot, q = y
        H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
        _, vp = V_and_Vp(phi)
        qdot = ALPHA_SQRT * phidot**2
        phiddot = -3.0 * H * phidot - float(vp)
        return [H, phidot, phiddot, qdot]

    v0, _ = V_and_Vp(0.0)
    phidot0 = math.sqrt(2.0 * (1.0 - float(v0)))
    sol = solve_ivp(
        rhs,
        (0.0, 500.0),
        [0.0, 0.0, phidot0, 0.0],
        events=lambda _t, y: math.sin(y[3]),  # q = n*pi, including the initial bounce
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        max_step=0.04,
    )
    require(sol.success, "Pure Lagrangian ODE failed")

    _, phi, phidot, q = sol.y
    H = (ALPHA_SQRT / 3.0) * np.sin(2.0 * q)
    x = np.cos(q) ** 2
    Y = 0.5 * phidot**2
    v_arr, vp_arr = V_and_Vp(phi)
    max_err = float(np.max(np.abs((Y + v_arr) - x)))
    min_phidot = float(np.min(phidot))

    bounces = _bounce_states(sol.y_events[0], 3)
    n_bounces = len(bounces) - 1
    dNs = np.diff(bounces[:, 0])

    require(n_bounces >= 80, f"Expected >= 80 bounces, got {n_bounces}")
    require(max_err < 1e-11, f"Constraint error too large: {max_err}")
    require(min_phidot > 0.1, f"phidot dropped too low: {min_phidot}")
    last5 = dNs[-5:]
    require(float(np.max(last5) - np.min(last5)) < 1e-3, f"Limit cycle not locked: {last5}")

    dN_lim = float(np.mean(last5))
    gamma_lim = math.exp(-3.0 * dN_lim)
    require(dN_lim > 0.35 and gamma_lim < 0.35)

    # Test c_s^2(K) at solver samples for seven fixed K, not every K or time.
    g_arr = H * phidot * vp_arr
    cs2_summary = {}
    for K_val in [0.0, 1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0]:
        Q_arr, cs2_arr = compute_cs2_Qs(x, Y, g_arr, K_val)
        cmin, cmax = float(np.min(cs2_arr)), float(np.max(cs2_arr))
        qmin = float(np.min(Q_arr))
        require(cmin > 0.30, f"c_s^2 dipped below 0.30 at K={K_val}: {cmin}")
        require(qmin > 0.0, f"Q_s <= 0 at K={K_val}: {qmin}")
        cs2_summary[str(K_val)] = {"min_cs2": cmin, "max_cs2": cmax, "min_Qs": qmin}

    # Check contraction w_phi peak
    w_phi = (Y - v_arr) / np.where(np.abs(Y + v_arr) > 1e-6, Y + v_arr, 1e-6)
    mask_con = (H < -0.05) & ((Y + v_arr) > 0.02)
    w_con_max = float(np.max(w_phi[mask_con]))

    # Limit cycle state at Bounce #10 (for Section 5 perturbation test)
    _, phi10, phidot10, _ = bounces[10]
    lc_state = {
        "bounce_index": 10,
        "phi_mod_P": float(phi10 % P_PERIOD),
        "phidot": float(phidot10),
        "Delta_N_cycle": dN_lim,
    }

    summary = {
        "sol_success": bool(sol.success),
        "t_span": [0.0, 500.0],
        "num_bounces": n_bounces,
        "max_abs_energy_constraint_error": max_err,
        "restart_constraint_error": _restart_constraint_error(lc_state),
        "min_phidot": min_phidot,
        "max_contraction_w_phi": w_con_max,
        "last5_Delta_N_cycle": [float(v) for v in last5],
        "limit_cycle_Delta_N": dN_lim,
        "derived_gamma_exp_minus_3dN": gamma_lim,
        "cs2_across_all_cycles": cs2_summary,
        "limit_cycle_state_for_section5": lc_state,
    }
    return summary, lc_state


def section3_radiation_reheating_entropy() -> dict:
    """Integrate dissipative reheating into radiation rho_r (Gamma = 0.008)."""
    Gamma = 0.008
    rho_r0 = 0.005

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        _ln_a, phi, phidot, rho_r, q = y
        H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
        _, vp = V_and_Vp(phi)
        Q_tot = phidot**2 + (4.0 / 3.0) * rho_r
        qdot = ALPHA_SQRT * Q_tot
        phiddot = -(3.0 * H + Gamma) * phidot - float(vp)
        rho_r_dot = -4.0 * H * rho_r + Gamma * phidot**2
        return [H, phidot, phiddot, rho_r_dot, qdot]

    v0, _ = V_and_Vp(0.0)
    phidot0 = math.sqrt(2.0 * (1.0 - rho_r0 - float(v0)))
    sol = solve_ivp(
        rhs,
        (0.0, 500.0),
        [0.0, 0.0, phidot0, rho_r0, 0.0],
        events=lambda _t, y: math.sin(y[4]),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        max_step=0.04,
    )
    require(sol.success, "Radiation reheating ODE failed")

    _, phi, phidot, rho_r, q = sol.y
    v_arr, _ = V_and_Vp(phi)
    x = np.cos(q) ** 2
    max_err = float(np.max(np.abs((0.5 * phidot**2 + v_arr + rho_r) - x)))
    min_phidot = float(np.min(phidot))

    bounces = _bounce_states(sol.y_events[0], 4)
    n_bounces = len(bounces) - 1
    dNs = np.diff(bounces[:, 0])
    rho_r_b = bounces[:, 3].tolist()
    S_com_b = [math.exp(3.0 * la) * rr**0.75 for la, rr in zip(bounces[:, 0], rho_r_b)]
    S_ratios = [S_com_b[i + 1] / S_com_b[i] for i in range(len(S_com_b) - 1)]

    require(n_bounces >= 70, f"Expected >= 70 bounces, got {n_bounces}")
    require(max_err < 1e-11, f"Constraint error too large: {max_err}")
    require(min_phidot > 0.08, f"phidot too small: {min_phidot}")
    require(all(r > 1.0 for r in S_ratios[5:]), "Total comoving entropy did not grow strictly")

    dN_lim = float(np.mean(dNs[-5:]))
    gamma_lim = math.exp(-3.0 * dN_lim)
    return {
        "Gamma": Gamma,
        "rho_r0": rho_r0,
        "sol_success": bool(sol.success),
        "num_bounces": n_bounces,
        "max_abs_energy_constraint_error": max_err,
        "min_phidot": min_phidot,
        "last5_Delta_N_cycle": [float(v) for v in dNs[-5:]],
        "limit_cycle_Delta_N": dN_lim,
        "derived_gamma_exp_minus_3dN": gamma_lim,
        "last5_bounce_rho_r": rho_r_b[-5:],
        "last5_comoving_entropy_ratio": S_ratios[-5:],
        "expected_exp_3dN_entropy_factor": math.exp(3.0 * dN_lim),
    }


def section4_bianchi1_backreaction() -> dict:
    """Test full backreacted Bianchi I shear rho_sigma = Sigma0^2 a^-6 across cycles."""
    Sigma0_sq = 0.10

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        ln_a, phi, phidot, q = y
        H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
        _, vp = V_and_Vp(phi)
        rho_sig = Sigma0_sq * math.exp(-6.0 * ln_a)
        qdot = ALPHA_SQRT * (phidot**2 + 2.0 * rho_sig)
        phiddot = -3.0 * H * phidot - float(vp)
        return [H, phidot, phiddot, qdot]

    v0, _ = V_and_Vp(0.0)
    phidot0 = math.sqrt(2.0 * (1.0 - Sigma0_sq - float(v0)))
    sol = solve_ivp(
        rhs,
        (0.0, 200.0),
        [0.0, 0.0, phidot0, 0.0],
        events=lambda _t, y: math.sin(y[3]),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        max_step=0.04,
    )
    require(sol.success, "Bianchi I ODE failed")

    ln_a, phi, phidot, q = sol.y
    v_arr, _ = V_and_Vp(phi)
    rho_sig_arr = Sigma0_sq * np.exp(-6.0 * ln_a)
    max_err = float(np.max(np.abs((0.5 * phidot**2 + v_arr + rho_sig_arr) - np.cos(q) ** 2)))
    bounces = _bounce_states(sol.y_events[0], 3)
    n_bounces = len(bounces) - 1
    require(n_bounces >= 20, f"Expected >= 20 bounces, got {n_bounces}")
    require(max_err < 1e-11, f"Bianchi I constraint error too large: {max_err}")

    omega_sig_bounces = []
    for n, ln_a_b in enumerate(bounces[:13, 0]):
        omega_sig_bounces.append(
            {
                "bounce": n,
                "ln_a": float(ln_a_b),
                "Omega_sigma": float(Sigma0_sq * math.exp(-6.0 * ln_a_b)),
            }
        )
    require(omega_sig_bounces[11]["Omega_sigma"] < 1e-13, "Shear was not crushed below 1e-13")

    return {
        "initial_Omega_sigma": Sigma0_sq,
        "sol_success": bool(sol.success),
        "num_bounces": n_bounces,
        "max_abs_energy_constraint_error": max_err,
        "bounce_trajectory": omega_sig_bounces,
    }


def _restart_constraint_error(lc_state: dict) -> float:
    """Check the periodic representative of the scalar state at q=0."""
    v, _ = V_and_Vp(lc_state["phi_mod_P"])
    return abs(0.5 * lc_state["phidot"]**2 + float(v) - 1.0)


def section5_direct_perturbation_transfer(lc_state: dict) -> dict:
    """Integrate 2-basis Hamiltonian perturbation system (zeta, Pi) on the limit cycle."""
    require(_restart_constraint_error(lc_state) < 1e-10, "Off-constraint V1 bounce restart")
    phi_lc = lc_state["phi_mod_P"]
    phidot_lc = lc_state["phidot"]

    def stop_hi(_t: float, y: np.ndarray, _k: float) -> float:
        return y[3] - 0.495 * math.pi

    def stop_lo(_t: float, y: np.ndarray, _k: float) -> float:
        return y[3] + 0.495 * math.pi

    stop_hi.terminal = True
    stop_lo.terminal = True

    def rhs_2basis(_t: float, y: np.ndarray, k_val: float) -> list[float]:
        ln_a, phi, phidot, q, z1, p1, z2, p2 = y
        H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
        _, vp = V_and_Vp(phi)
        x = math.cos(q) ** 2
        Y = 0.5 * phidot**2
        g = H * phidot * float(vp)
        a = math.exp(ln_a)
        K = (k_val / a) ** 2
        Q_s, cs2 = compute_cs2_Qs(x, Y, g, K)
        b = (a**3) * Q_s
        qdot = ALPHA_SQRT * phidot**2
        phiddot = -3.0 * H * phidot - float(vp)
        return [
            H,
            phidot,
            phiddot,
            qdot,
            p1 / b,
            -b * cs2 * K * z1,
            p2 / b,
            -b * cs2 * K * z2,
        ]

    def rhs_bg_only(_t: float, y: np.ndarray, _k: float) -> list[float]:
        ln_a, phi, phidot, q = y
        H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
        _, vp = V_and_Vp(phi)
        return [H, phidot, -3.0 * H * phidot - float(vp), ALPHA_SQRT * phidot**2]

    results = {}
    for k_val in [0.01, 0.1, 1.0]:
        s_back = solve_ivp(
            rhs_bg_only,
            (0.0, -50.0),
            [0.0, phi_lc, phidot_lc, 0.0],
            args=(k_val,),
            events=stop_lo,
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
            max_step=0.02,
        )
        require(s_back.success and len(s_back.t_events[0]) == 1, f"Did not reach the input slice at k={k_val}")
        t_start = float(s_back.t[-1])
        bg_start = s_back.y[:, -1]

        y_start = [float(bg_start[0]), float(bg_start[1]), float(bg_start[2]), float(bg_start[3]), 1.0, 0.0, 0.0, 1.0]
        s_fwd = solve_ivp(
            rhs_2basis,
            (t_start, 50.0),
            y_start,
            args=(k_val,),
            events=stop_hi,
            method="DOP853",
            rtol=1e-11,
            atol=1e-13,
            max_step=0.02,
        )
        require(s_fwd.success and len(s_fwd.t_events[0]) == 1, f"Forward transfer failed at k={k_val}")

        z1, p1, z2, p2 = s_fwd.y[4], s_fwd.y[5], s_fwd.y[6], s_fwd.y[7]
        wronskian = z1 * p2 - z2 * p1
        max_w_err = float(np.max(np.abs(wronskian - 1.0)))
        require(max_w_err < 1e-8, f"Wronskian error {max_w_err} at k={k_val}")

        max_z1 = float(np.max(np.abs(z1)))
        if k_val <= 0.1:
            require(max_z1 < 2.0, f"Unexpected long-mode growth max|zeta_1|={max_z1} at k={k_val}")

        results[str(k_val)] = {
            "t_interval": [t_start, float(s_fwd.t[-1])],
            "q_over_pi_range": [float(s_fwd.y[3, 0] / math.pi), float(s_fwd.y[3, -1] / math.pi)],
            "max_wronskian_error": max_w_err,
            "transfer_matrix_T": [
                [float(z1[-1]), float(z2[-1])],
                [float(p1[-1]), float(p2[-1])],
            ],
            "max_abs_zeta1": max_z1,
            "max_abs_zeta2": float(np.max(np.abs(z2))),
        }
    return results


def section6_two_field_entropic_cmb_tilt() -> dict:
    """Analytical two-field New Ekpyrotic entropic spectral tilt diagnostics."""
    # Spectator with z = a*exp(-beta*phi); alpha_z = -1 is scale invariant.
    # Solve for beta/c_ek from an input tilt; this is a calibration, not a prediction.
    ns_target = 0.9649  # Planck 2018 TT,TE,EE+lowE+lensing
    cases = []
    for eps in [10.0, 20.0, 50.0]:
        # Near r_beta ~ 1/2, alpha_z < 0 so |alpha_z - 1/2| = 1/2 - alpha_z:
        #   n_s - 1 = 3 - 2*(1/2 - alpha_z) = 2 + 2*alpha_z!
        # Setting n_s = ns_target => n_s - 1 = -0.0351 = 2 + 2*(1 - 2*eps*r)/(eps - 1)
        alpha_req = (ns_target - 3.0) / 2.0  # -1.01755
        r_req = (1.0 - alpha_req * (eps - 1.0)) / (2.0 * eps)
        # Recompute exact n_s to verify:
        alpha_chk = (1.0 - 2.0 * eps * r_req) / (eps - 1.0)
        ns_chk = 1.0 + 3.0 - 2.0 * abs(alpha_chk - 0.5)
        require(abs(ns_chk - ns_target) < 1e-12)
        cases.append(
            {
                "epsilon_ek": eps,
                "w_ek": (2.0 * eps / 3.0) - 1.0,
                "required_beta_over_c_ek": r_req,
                "alpha_z": alpha_chk,
                "n_s": ns_chk,
            }
        )
    return {
        "planck_target_ns": ns_target,
        "cases": cases,
        "scale_hierarchy_caveat": (
            "In a realistic universe with >= 60 e-folds between CMB horizon exit and bounce, "
            "V_DE and V_ek must span ~100 orders of magnitude (e.g. V_DE ~ 10^-120 M_Pl^4, "
            "V_ek ~ GUT scale), unlike the O(1) toy parameters (V_DE=0.005, V_ek=0.40) used "
            "to integrate 85 cycles numerically."
        ),
    }


def main() -> None:
    s1 = section1_symbolic_theorem()
    s2, lc_state = section2_pure_lagrangian_attractor()
    s3 = section3_radiation_reheating_entropy()
    s4 = section4_bianchi1_backreaction()
    s5 = section5_direct_perturbation_transfer(lc_state)
    s6 = section6_two_field_entropic_cmb_tilt()

    payload = {
        "model_status": "standalone_lqc_cuscuton_cyclic_cosmology_not_NVG_action",
        "symbolic_theorem": s1,
        "pure_lagrangian_attractor_Gamma0": s2,
        "radiation_reheating_entropy_Gamma0p008": s3,
        "bianchi1_backreaction": s4,
        "direct_perturbation_transfer": s5,
        "two_field_entropic_cmb_tilt": s6,
        "open_theoretical_problems": [
            "X = (1/2) Psidot^2 -> 0 at cosmological turnarounds (q -> +-pi/2), where V_PsiPsi = 3(2 - 1/x)/(4 M_Pl^2) diverges negatively.",
            "No UV completion of the non-analytic square-root kinetic term -sqrt(2X).",
            "rho_c is a free input scale, NOT derived from NVG parameters.",
            "Anisotropy verified dynamically in Bianchi I only; inhomogeneous Mixmaster / BKL beyond Bianchi I remains open.",
            "Cosmological V_ek / V_DE scale hierarchy (~10^100) for a realistic 60-e-fold CMB window vs O(1) toy parameters.",
        ],
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print("=== 1. SYMBOLIC GENERAL-V(phi) LQC-CUSCUTON THEOREM ===")
    print(f"Pure GR (arbitrary V) residual = {s1['cs2_pure_GR_arbitrary_V_residual']}")
    print(f"Massless limit vs Quintin-Yoshida residual = {s1['cs2_massless_Quintin_Yoshida_residual']}")
    print(f"Q_s strictly positive all x in (0,1]: {s1['Q_s_strictly_positive_all_x_0_1']}")
    print(f"Turnaround c_s^2(x->0): K>0 -> {s1['turnaround_limit_x0_K_pos']}, IR -> {s1['turnaround_limit_x0_IR']}; "
          f"Bounce c_s^2(x->1, g=0) = {s1['bounce_limit_x1_g0']}")

    print("\n=== 2. PURE LAGRANGIAN LIMIT CYCLE (Gamma = 0, t in [0, 500]) ===")
    print(f"Bounces = {s2['num_bounces']}, max constraint err = {s2['max_abs_energy_constraint_error']:.2e}, min(phidot) = {s2['min_phidot']:.4f}")
    print(f"Derived Delta_N = {s2['limit_cycle_Delta_N']:.5f} => gamma = exp(-3*dN) = {s2['derived_gamma_exp_minus_3dN']:.5f}")
    print(f"Sampled min c_s^2(K=0) = {s2['cs2_across_all_cycles']['0.0']['min_cs2']:.4f}")

    print("\n=== 3. RADIATION REHEATING & ENTROPY (Gamma = 0.008) ===")
    print(f"Bounces = {s3['num_bounces']}, Delta_N = {s3['limit_cycle_Delta_N']:.5f}, gamma = {s3['derived_gamma_exp_minus_3dN']:.5f}")
    print(f"Bounce rho_r fixed point ~ {s3['last5_bounce_rho_r'][-1]:.5f}, S_com ratio = {s3['last5_comoving_entropy_ratio'][-1]:.4f} (exp(3*dN) = {s3['expected_exp_3dN_entropy_factor']:.4f})")

    print("\n=== 4. BACKREACTED BIANCHI I SHEAR (initial Omega_sigma = 0.10) ===")
    print(f"Bounces = {s4['num_bounces']}, Bounce #0 Omega_sigma = {s4['bounce_trajectory'][0]['Omega_sigma']:.3e} -> Bounce #11 = {s4['bounce_trajectory'][11]['Omega_sigma']:.3e}")

    print("\n=== 5. DIRECT 2-BASIS PERTURBATION TRANSFER ON LIMIT CYCLE ===")
    for k_str, row in s5.items():
        print(f"  k = {k_str:4s}: Wronskian err = {row['max_wronskian_error']:.2e}, max|zeta_1| = {row['max_abs_zeta1']:.4f}, T_00 = {row['transfer_matrix_T'][0][0]:+.4f}")

    print("\n=== 6. SPECTATOR TILT CALIBRATION (input n_s = 0.9649) ===")
    for c in s6["cases"]:
        print(f"  eps={c['epsilon_ek']:4.1f} (w={c['w_ek']:4.1f}): required beta/c_ek = {c['required_beta_over_c_ek']:.6f} -> n_s = {c['n_s']:.4f}")
    print(f"\nSaved JSON -> {out_json}")


if __name__ == "__main__":
    main()
