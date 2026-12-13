#!/usr/bin/env python3
"""
V2-Complete verification of the standalone screened LQC-Cuscuton cyclic
cosmology across 4 advanced physics upgrades:

1. Symbolic dispersion of a quadratic UV ansatz on uniform-phi slices.
2. Vacuum ~73-e-fold slow-roll + ekpyrotic cosmological cycle with
   derived forgetting factor gamma = exp(-3 * Delta_N) ~ 2.2e-96.
3. Long-wavelength 2-field entropic-to-adiabatic transfer (Q_s -> R_k),
   with a comparison of spectra on two post-bounce slices.
4. 1+1D nonlinear inhomogeneous scalar PDE lattice at three resolutions.

Scientific honesty notice:
- Standalone effective Cuscuton-cyclic cosmology (NOT derived from NVG's action;
  rho_c is a free gravity-scale input).
- 1+1D PDE uses spatially averaged metric backreaction (not full 3+1D NR);
  conversion uses leading-order super-horizon Gordon-Wands-Bassett-Maartens
  coupling, not a metric perturbation solution at finite k through H=0.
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
    ALPHA_SQRT,
    E_B_BENCH_GEV,
    T_REH_BENCH_GEV,
    V_compact_periodic,
    compute_cmb_pivot_efolds,
    covariant_entropic_params,
    extrapolate_cmb_observables,
    make_twofield_ekpyrotic,
    require,
    resolve_out_json,
    screened_gravity_ratios,
)


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_v2_complete.json")


def section1_horava_lifshitz_uv() -> dict:
    """Derive exact ADM+UV dispersion symbolically from 2nd-order action (z=2 at H=0, z=3 away)."""
    al, th, ze, zedot, dPsi = sp.symbols("al th ze zedot dPsi", real=True)
    K, Y, Mstar, c4, c6, H = sp.symbols("K Y Mstar c4 c6 H", positive=True)
    Psidot_p, Upp, r_real = sp.symbols("Psidot_p Upp r_real", real=True)

    # As in V1, delta phi = 0. The UV operators here are intrinsic curvatures
    # of uniform-phi slices, NOT the uniform-Psi slices of the reheating gate.
    # delta R^(3) = 4*K*ze => L_UV = -1/2 * (c4/M*^2 * (delta R^(3))^2 + c6/M*^4 * K * (delta R^(3))^2)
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
    L_UV = -sp.Rational(1, 2) * (c4 / Mstar**2 * (4 * K * ze) ** 2 + c6 / Mstar**4 * K * (4 * K * ze) ** 2)
    L_base = sp.expand(L_GR_phi + L_cusc)
    L_full = sp.expand(L_base + L_UV)

    sol_base = sp.solve(
        [sp.diff(L_base, th), sp.diff(L_base, al), sp.diff(L_base, dPsi)],
        [al, th, dPsi],
        dict=True,
    )[0]
    sol_full = sp.solve(
        [sp.diff(L_full, th), sp.diff(L_full, al), sp.diff(L_full, dPsi)],
        [al, th, dPsi],
        dict=True,
    )[0]
    Le_base = sp.together(L_base.subs(sol_base))
    Le_full = sp.together(L_full.subs(sol_full))

    Qs_base = sp.factor(sp.diff(Le_base, zedot, 2) / 2)
    Qs_full = sp.factor(sp.diff(Le_full, zedot, 2) / 2)
    C_base = sp.factor(sp.diff(sp.diff(Le_base, ze), zedot))
    C_full = sp.factor(sp.diff(sp.diff(Le_full, ze), zedot))
    M_base = sp.factor(sp.diff(Le_base, ze, 2) / 2)
    M_full = sp.factor(sp.diff(Le_full, ze, 2) / 2)

    qs_diff = sp.simplify(Qs_full - Qs_base)
    c_diff = sp.simplify(C_full - C_base)
    m_diff = sp.simplify(M_full - M_base)
    require(qs_diff == 0, f"UV terms modified kinetic Q_s: {qs_diff}")
    require(c_diff == 0, f"UV terms modified cross-coupling C: {c_diff}")
    expected_m_diff = -8 * K**2 * (c4 / Mstar**2 + c6 * K / Mstar**4)
    require(sp.simplify(m_diff - expected_m_diff) == 0, f"Unexpected M_ze UV shift: {m_diff}")

    # UV dispersion shift delta_omega2 = -m_diff / Q_s = 8*K^2*(c4/M*^2 + c6*K/M*^4) / Q_s
    # Apply the same background identities as V1 before taking either limit.
    # r_real = Hdot / Y, with r_real > -1 for a nondegenerate cuscuton.
    Q_bg = sp.factor(Qs_full.subs(Upp, 3 * r_real * Y / Psidot_p).subs(Psidot_p, 2 * Y * (1 + r_real)))
    Q_H0 = Q_bg.subs(H, 0)
    require(sp.simplify(Q_H0 - (K + 3 * Y) / (Y * (r_real + 1))) == 0, "Wrong kinetic factor at H=0")
    cs2_H0 = ((2 * r_real + 1) * K + (2 * r_real - 1) * Y) / (K + 3 * Y)
    om2_H0 = sp.factor(cs2_H0 * K + (-m_diff) / Q_H0)

    uv_coeff_H0 = sp.factor(sp.limit(om2_H0 / K**2, K, sp.oo))
    require(sp.simplify(uv_coeff_H0 - 8 * (1 + r_real) * Y * c6 / Mstar**4) == 0)
    uv_coeff_screened = uv_coeff_H0.subs(r_real, -sp.Rational(1, 3))
    uv_coeff_bounce = uv_coeff_H0.subs(r_real, 1)
    expected_uv = 16 * Y * c6 / (3 * Mstar**4)
    require(sp.simplify(uv_coeff_screened - expected_uv) == 0, f"H=0 z=2 coeff mismatch: {uv_coeff_screened}")
    require(sp.simplify(uv_coeff_bounce - 16 * Y * c6 / Mstar**4) == 0, "Bounce z=2 coeff mismatch")

    # Away from H = 0: Q_s(K -> inf) = Y / H^2 => omega^2(K -> inf) ~ 8*c6*H^2/(M*^4 * Y) * K^3 (z = 3)
    uv_coeff_away_K3 = sp.simplify(sp.limit(((-m_diff) / Q_bg) / K**3, K, sp.oo))
    require(
        sp.simplify(uv_coeff_away_K3 - 8 * c6 * H**2 / (Mstar**4 * Y)) == 0,
        f"Away H!=0 z=3 coeff mismatch: {uv_coeff_away_K3}",
    )

    return {
        "Qs_diff_symbolic": int(qs_diff),
        "C_cross_diff_symbolic": int(c_diff),
        "M_ze_UV_shift_symbolic": str(m_diff),
        "omega2_at_H0": str(om2_H0),
        "scaling_at_H0": "z=2 (omega^2 ~ K^2 = k^4)",
        "scaling_away_from_H0": "z=3 (omega^2 ~ K^3 = k^6)",
        "general_r_H0_K2_coeff": str(uv_coeff_H0),
        "bounce_r_1_K2_coeff": str(uv_coeff_bounce),
        "screened_turnaround_r_minus_1_3_K2_coeff": str(uv_coeff_screened),
        "away_from_H0_z3_Lifshitz_K3_coeff": str(uv_coeff_away_K3),
        "scope": "Unchanged kinetic and cross terms for the uniform-phi quadratic scalar ansatz only; "
                 "not a nonlinear degree-of-freedom count or a proof for uniform-Psi slices.",
    }


def section2_realistic_73efold_cycle() -> dict:
    """Integrate 4 consecutive ~73-e-fold cosmological cycles with X > 0."""
    delta0 = 1.0
    x_s = 1e-6
    P_try = 12.0
    V_DE_eff = 1e-4
    V_DE = V_DE_eff + 2.0 * delta0 * x_s
    V_ek = 0.40
    a_h = 0.35
    s_skew = 0.85
    kappa_try = 15.0

    def V_fn(phi: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
        u = 2.0 * np.pi * phi / P_try
        du = 2.0 * np.pi / P_try
        w = u + s_skew * np.sin(u)
        dw = (1.0 + s_skew * np.cos(u)) * du
        e = np.exp(kappa_try * (np.cos(u) - 1.0))
        hill = V_DE * (1.0 + a_h * np.sin(w))
        dhill = V_DE * a_h * np.cos(w) * dw
        return hill - (V_DE + V_ek) * e, dhill + (V_DE + V_ek) * kappa_try * np.sin(u) * e * du

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        _ln_a, phi, phidot, q = y
        x = math.cos(q) ** 2
        dr = 1.0 + 2.0 * delta0 * math.exp(-x / x_s)
        H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
        _, vp = V_fn(phi)
        return [H, phidot, -3.0 * H * phidot - float(vp), ALPHA_SQRT * phidot**2 / dr]

    def ev_4b(_t: float, y: np.ndarray) -> float:
        return y[3] - 4.0 * math.pi

    ev_4b.terminal = True

    rho_b = 1.0 - 2.0 * delta0 * x_s * math.expm1(-1.0 / x_s)
    v0, _ = V_fn(0.0)
    phidot0 = math.sqrt(2.0 * (rho_b - float(v0)))
    sol = solve_ivp(
        rhs,
        (0.0, 5e5),
        [0.0, 0.0, phidot0, 0.0],
        events=ev_4b,
        dense_output=True,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    require(sol.success and len(sol.t_events[0]) == 1, "73-e-fold ODE did not reach bounce 4")

    ln_a, phi, phidot, q = sol.y
    x_arr = np.cos(q) ** 2
    e_arr = np.exp(-x_arr / x_s)
    f_arr = x_arr + delta0 * e_arr
    dr_arr = 1.0 + 2.0 * delta0 * e_arr
    rho_q = x_arr - 2.0 * delta0 * x_s * np.expm1(-x_arr / x_s)
    v_arr, _ = V_fn(phi)
    max_err = float(np.max(np.abs((0.5 * phidot**2 + v_arr) - rho_q)))
    Psidot = 2.0 * phidot**2 * f_arr / dr_arr

    bounce_times = [sol.t[0]]
    for n in range(1, 4):
        bounce_times.append(brentq(lambda t: sol.sol(t)[3] - n * math.pi, bounce_times[-1], sol.t[-1]))
    bounce_times.append(sol.t_events[0][0])
    bounce_states = sol.sol(bounce_times)
    require(np.max(np.abs(bounce_states[3] - math.pi * np.arange(5))) < 1e-9, "Wrong bounce phase")
    dNs = np.diff(bounce_states[0]).tolist()
    require(max_err < 1e-10, f"Constraint error: {max_err}")
    require(float(np.min(phidot)) > 0.0 and float(np.min(Psidot)) > 0.0)
    static, differential = screened_gravity_ratios(1e-4, delta0, x_s)
    require(math.isclose(static, (1.0 - 1e-4) / 1.02, rel_tol=1e-12))
    require(math.isclose(differential, 1.0 - 2e-4, rel_tol=1e-12))
    require(dNs[-1] > 60.0 and math.exp(-3.0 * dNs[-1]) < 1e-90)

    return {
        "parameters": {"P": P_try, "V_DE_eff": V_DE_eff, "V_ek": V_ek, "x_s": x_s, "a_h": a_h, "s_skew": s_skew},
        "num_bounces": len(dNs),
        "t_end": float(sol.t[-1]),
        "max_abs_energy_constraint_error": max_err,
        "min_phidot": float(np.min(phidot)),
        "min_Psidot": float(np.min(Psidot)),
        "static_3H2_over_rho_at_x1e_4": static,
        "differential_d3H2_drho_at_x1e_4": differential,
        "Delta_N_per_cycle": dNs,
        "locked_Delta_N": dNs[-1],
        "derived_gamma_exp_minus_3dN": math.exp(-3.0 * dNs[-1]),
    }


def section3_dynamic_2field_conversion() -> dict:
    """Evaluate the one-way large-scale Q_s -> R_k approximation on two final slices."""
    c_ek = 6.0
    eps_ek, beta, b_all, W_all = make_twofield_ekpyrotic(c_ek=c_ek, A_turn=0.80)

    t_init = -1e4
    p_ek = 1.0 / eps_ek
    H_init = p_ek / t_init
    phidot_init = 2.0 / (c_ek * t_init)
    rho_init = 3.0 * H_init**2
    V_target = rho_init - 0.5 * phidot_init**2
    phi_init = brentq(lambda p: float(W_all(p, 0.0)[0]) - V_target, 0.5, 10.0)
    q_init = -math.acos(math.sqrt(rho_init))

    def rhs_bg(_t: float, y: np.ndarray) -> list[float]:
        _ln_a, phi, phidot, sig, sigdot, q = y
        H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
        b, bp, _ = b_all(float(phi))
        e2b = math.exp(2.0 * float(b))
        _, W_phi, W_sig, _, _, _ = W_all(float(phi), float(sig))
        Q_tot = phidot**2 + e2b * sigdot**2
        phiddot = -3.0 * H * phidot + float(bp) * e2b * sigdot**2 - float(W_phi)
        sigddot = -(3.0 * H + 2.0 * float(bp) * phidot) * sigdot - (float(W_sig) / e2b)
        return [H, phidot, phiddot, sigdot, sigddot, ALPHA_SQRT * Q_tot]

    def ev_post(_t: float, y: np.ndarray) -> float:
        return y[5] - 0.45 * math.pi

    ev_post.terminal = True
    sol_bg = solve_ivp(
        rhs_bg,
        (t_init, 500.0),
        [0.0, phi_init, phidot_init, 0.0, 0.0, q_init],
        events=ev_post,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    require(sol_bg.success and len(sol_bg.t_events[0]) == 1)

    _la, phi_a, phid_a, sig_a, sigd_a, q_a = sol_bg.y
    b_a = np.array([b_all(float(p))[0] for p in phi_a])
    W_a = np.array([W_all(float(p), float(s))[0] for p, s in zip(phi_a, sig_a)])
    bg_err = float(np.max(np.abs(0.5 * (phid_a**2 + np.exp(2.0 * b_a) * sigd_a**2) + W_a - np.cos(q_a) ** 2)))
    require(bg_err < 1e-11, f"2-field bg constraint err: {bg_err}")

    t_end = float(sol_bg.t[-1])
    t_b = brentq(lambda t: sol_bg.sol(t)[5], t_init, t_end)
    a_b = math.exp(float(sol_bg.sol(t_b)[0]))
    t_reference = brentq(lambda t: sol_bg.sol(t)[5] - 0.35 * math.pi, t_b, t_end)
    ks = np.geomspace(0.003, 0.025, 10)
    modes = []
    late_modes = []

    for k_val in ks:
        t_s = max(t_init, -50.0 / float(k_val))
        ybg = sol_bg.sol(t_s)
        a_s = math.exp(float(ybg[0]))
        H_s = (ALPHA_SQRT / 3.0) * math.sin(2.0 * float(ybg[5]))
        b_s, bp_s, _ = b_all(float(ybg[1]))
        z_s = a_s * math.exp(float(b_s))
        zdot_z = H_s + float(bp_s) * float(ybg[2])

        ds0 = 1.0 / (z_s * math.sqrt(2.0 * float(k_val))) + 0j
        dsdot0 = (-1j * (float(k_val) / a_s) - zdot_z) * ds0
        Qs0 = math.exp(float(b_s)) * ds0
        Qsdot0 = math.exp(float(b_s)) * (dsdot0 + float(bp_s) * float(ybg[2]) * ds0)
        h0 = 1.0 / (a_s * math.sqrt(float(k_val))) + 0j
        hdot0 = (-1j * (float(k_val) / a_s) - H_s) * h0

        def rhs_conv(t: float, ym: np.ndarray, kv: float = float(k_val)) -> list[float]:
            ln_am, phim, phidm, sigm, sigdm, qm = sol_bg.sol(t)
            am = math.exp(float(ln_am))
            Hm = (ALPHA_SQRT / 3.0) * math.sin(2.0 * float(qm))
            Sdm, thd_m, m_eff2, _, _ = covariant_entropic_params(
                float(phim), float(phidm), float(sigm), float(sigdm), b_all, W_all
            )
            Km = (kv / am) ** 2
            qr, qi, qdr, qdi, R_r, R_i, h_r, h_i, hd_r, hd_i = ym
            src = (2.0 * Hm / Sdm) * thd_m
            return [
                qdr,
                qdi,
                -3.0 * Hm * qdr - (Km + m_eff2) * qr,
                -3.0 * Hm * qdi - (Km + m_eff2) * qi,
                src * qr,
                src * qi,
                hd_r,
                hd_i,
                -3.0 * Hm * hd_r - Km * h_r,
                -3.0 * Hm * hd_i - Km * h_i,
            ]

        ym0 = [Qs0.real, Qs0.imag, Qsdot0.real, Qsdot0.imag, 0.0, 0.0, h0.real, h0.imag, hdot0.real, hdot0.imag]
        sm = solve_ivp(
            rhs_conv, (t_s, t_end), ym0, t_eval=[t_reference, t_end],
            method="DOP853", rtol=1e-10, atol=1e-12,
        )
        require(sm.success)

        for i, rows in enumerate((modes, late_modes)):
            R_e = sm.y[4, i] + 1j * sm.y[5, i]
            h_e = sm.y[6, i] + 1j * sm.y[7, i]
            P_R = (float(k_val) ** 3 / (2.0 * math.pi**2)) * (abs(R_e) ** 2)
            P_t = (2.0 * float(k_val) ** 3 / (math.pi**2)) * (abs(h_e) ** 2)
            rows.append({"k": float(k_val), "P_R": float(P_R), "P_tensor": float(P_t), "r": float(P_t / P_R)})

    idx_ref = int(np.argmin(np.abs(ks - 0.01)))
    k_ref = float(ks[idx_ref])
    piv = compute_cmb_pivot_efolds(E_B_BENCH_GEV, T_REH_BENCH_GEV, k_num=k_ref, a_b=a_b)

    def fit_and_extrapolate(rows: list[dict]) -> tuple[float, float, dict]:
        ns = float(1.0 + np.polyfit(np.log(ks), np.log([m["P_R"] for m in rows]), 1)[0])
        nt = float(np.polyfit(np.log(ks), np.log([m["P_tensor"] for m in rows]), 1)[0])
        anchor = rows[idx_ref]
        cmb = extrapolate_cmb_observables(
            anchor["P_R"], anchor["P_tensor"], n_s=ns, n_t=nt, dN_pivot=piv["dN_pivot"]
        )
        return ns, nt, cmb

    ns_R, nt_R, cmb_ext = fit_and_extrapolate(modes)
    ns_late, nt_late, cmb_late = fit_and_extrapolate(late_modes)
    r_arr = np.array([m["r"] for m in modes])
    require(0.960 <= ns_R <= 0.970, f"Converted n_s(R) out of target window: {ns_R}")
    require(nt_R > 2.0, f"Expected blue n_t > 2.0, got {nt_R}")
    require(float(np.max(r_arr)) < 0.02, f"Numerical-box r too high: {np.max(r_arr)}")

    cmb_ext["ln_kb_over_kcmb"] = piv["ln_kb_over_kcmb"]
    cmb_ext["note"] = (
        "Power-law extrapolation outside the simulated box using an analytical kination/entropy "
        "history with fixed benchmark scales, not direct evolution of the CMB mode."
    )

    return {
        "spectrum_schema_version": 2,
        "perturbation_system": "covariant_entropic_Q_s_with_one_way_long_wavelength_curvature_transfer",
        "a_bounce_for_a_init_1": a_b,
        "reference_mode_k": k_ref,
        "reference_q_over_pi": 0.35,
        "pivot_benchmark_E_b_GeV": E_B_BENCH_GEV,
        "pivot_benchmark_T_reh_GeV": T_REH_BENCH_GEV,
        "later_slice_sensitivity": {
            "q_over_pi": 0.45, "fitted_n_s": ns_late, "fitted_n_t": nt_late,
            "r_cmb": cmb_late["r_cmb"], "r_cmb_over_reference": cmb_late["r_cmb"] / cmb_ext["r_cmb"],
        },
        "max_bg_constraint_error": bg_err,
        "final_sigma": float(sol_bg.sol(t_reference)[3]),
        "fitted_n_s_adiabatic_R": ns_R,
        "planck_2018_n_s": "0.9649 +/- 0.0042",
        "fitted_n_t": nt_R,
        "observable_r_box_min": float(np.min(r_arr)),
        "observable_r_box_max": float(np.max(r_arr)),
        "cmb_pivot_extrapolation": cmb_ext,
        "modes": modes,
    }


def gradient_energy_1d(phi: np.ndarray, lap: np.ndarray, inv_a2: float | np.ndarray):
    """Use the evolution Laplacian, including Nyquist power lost by a real first derivative."""
    fluctuation = phi - np.mean(phi, axis=0)
    return -0.5 * inv_a2 * np.mean(fluctuation * lap, axis=0)


def section4_inhomogeneous_1d_pde(Nx: int = 64) -> list[dict]:
    """Run the same 1+1D periodic lattice experiment at any specified resolution."""
    L_box = 20.0
    dx = L_box / Nx
    x_grid = np.linspace(0.0, L_box, Nx, endpoint=False)
    k2_fft = (2.0 * np.pi * np.fft.rfftfreq(Nx, d=dx)) ** 2

    def laplacian(phi: np.ndarray) -> np.ndarray:
        # Axis 0 is spatial; an optional second axis holds solver output times.
        k2 = k2_fft if phi.ndim == 1 else k2_fft[:, None]
        return np.fft.irfft(-k2 * np.fft.rfft(phi, axis=0), n=Nx, axis=0)

    delta0, x_s = 1.0, 0.002
    P_pde, V_DE_pde, V_ek_pde = 4.0, 0.005 + 2.0 * delta0 * x_s, 0.40

    def V_pde(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return V_compact_periodic(phi, V_DE=V_DE_pde, V_ek=V_ek_pde, P=P_pde)

    def rhs_pde(_t: float, y: np.ndarray) -> np.ndarray:
        ln_a, q = y[0], y[1]
        phi, phidot = y[2 : 2 + Nx], y[2 + Nx : 2 + 2 * Nx]
        xc = math.cos(q) ** 2
        dr = 1.0 + 2.0 * delta0 * math.exp(-xc / x_s)
        H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
        _, vp = V_pde(phi)
        d2phi = laplacian(phi)
        inv_a2 = math.exp(-2.0 * ln_a)
        rho_grad = float(gradient_energy_1d(phi, d2phi, inv_a2))
        Q_bar = float(np.mean(phidot**2)) + (2.0 / 3.0) * rho_grad
        return np.concatenate([[H, ALPHA_SQRT * Q_bar / dr], phidot, -3.0 * H * phidot + inv_a2 * d2phi - vp])

    rows = []
    for amp in [1e-5, 1e-3, 1e-2, 1e-1]:
        phi0_x = amp * (np.cos(2.0 * np.pi * x_grid / L_box) + 0.5 * np.sin(4.0 * np.pi * x_grid / L_box))
        rg0 = float(gradient_energy_1d(phi0_x, laplacian(phi0_x), 1.0))
        v0m = float(np.mean(V_pde(phi0_x)[0]))
        rb0 = 1.0 + 2.0 * delta0 * x_s * (1.0 - math.exp(-1.0 / x_s))
        phd0 = np.full(Nx, math.sqrt(2.0 * (rb0 - v0m - rg0)))

        sol = solve_ivp(
            rhs_pde,
            (0.0, 50.0),
            np.concatenate([[0.0, 0.0], phi0_x, phd0]),
            method="RK45",
            rtol=1e-8,
            atol=1e-10,
        )
        require(sol.success)
        nb = int(math.floor(sol.y[1, -1] / math.pi))
        ln_a_e = float(sol.y[0, -1])
        ph = sol.y[2 : 2 + Nx]
        ph_e = ph[:, -1]
        grad = gradient_energy_1d(ph, laplacian(ph), np.exp(-2.0 * sol.y[0]))
        rg_e = float(grad[-1])
        rho = np.mean(0.5 * sol.y[2 + Nx:]**2 + V_pde(ph)[0], axis=0) + grad
        x = np.cos(sol.y[1])**2
        rho_constraint = x - 2.0 * delta0 * x_s * np.expm1(-x / x_s)
        constraint_error = float(np.max(np.abs(rho - rho_constraint)))
        require(constraint_error < 1e-6, f"1D lattice constraint drift at Nx={Nx}, amp={amp}: {constraint_error}")
        std0, std_e = float(np.std(phi0_x)), float(np.std(ph_e))

        if amp <= 1e-3:
            require(rg0 / rg_e > 1e3, f"Gradient energy not strongly suppressed at amp={amp}: {rg0} -> {rg_e}")
            require(std_e < std0, f"Field ripple did not shrink at amp={amp}: {std0} -> {std_e}")

        regime = "smooth_homogenization" if rg_e < rg0 and std_e <= std0 else "inhomogeneous_growth"
        rows.append(
            {
                "init_amp": amp,
                "grid_points": Nx,
                "max_lattice_constraint_error_1d": constraint_error,
                "bounces": nb,
                "ln_a_end": ln_a_e,
                "std_phi_init": std0,
                "std_phi_end": std_e,
                "rho_grad_init": rg0,
                "rho_grad_end": rg_e,
                "regime": regime,
            }
        )
    return rows


def main() -> None:
    s1 = section1_horava_lifshitz_uv()
    s2 = section2_realistic_73efold_cycle()
    s3 = section3_dynamic_2field_conversion()
    s4 = section4_inhomogeneous_1d_pde()
    finer = [section4_inhomogeneous_1d_pde(n) for n in (128, 256)]
    for coarse, medium, fine in zip(s4, *finer):
        require(coarse["regime"] == medium["regime"] == fine["regime"], "1D regime is grid dependent")
        if coarse["init_amp"] <= 1e-3:
            for row in (coarse, medium):
                require(math.isclose(row["rho_grad_end"], fine["rho_grad_end"], rel_tol=0.01),
                        "1D small-amplitude gradient energy has not converged")

    payload = {
        "model_status": "standalone_screened_lqc_cuscuton_v2_complete_not_NVG",
        "section1_horava_lifshitz_uv": s1,
        "section2_realistic_73efold_cycle": s2,
        "section3_dynamic_2field_conversion": s3,
        "section4_inhomogeneous_1d_pde": s4,
        "section4_resolution_checks": {"Nx128": finer[0], "Nx256": finer[1]},
        "remaining_frontiers": [
            "Full 3+1D numerical relativity beyond Bianchi IX & 1+1D Hartree scalar lattice.",
            "Concrete renormalization-group running of Horava-Lifshitz parameters c4, c6 to IR GR.",
            "No grid-independent nonlinear fragmentation threshold follows from these sampled amplitudes.",
            "rho_c remains a free gravity-scale input outside NVG.",
        ],
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print("=== 1. QUADRATIC UV ANSATZ ON UNIFORM-PHI SLICES ===")
    print(f"  Bounce (r=1) UV K^2 coeff        = {s1['bounce_r_1_K2_coeff']}")
    print(f"  Turnaround (r=-1/3) UV K^2 coeff = {s1['screened_turnaround_r_minus_1_3_K2_coeff']}")
    print(f"  Away from H=0 z=3 K^3 coeff      = {s1['away_from_H0_z3_Lifshitz_K3_coeff']}")

    print("\n=== 2. VACUUM ~73-E-FOLD COSMOLOGICAL CYCLE ===")
    print(f"  Bounces={s2['num_bounces']}, err={s2['max_abs_energy_constraint_error']:.2e}, "
          f"Delta_N={s2['Delta_N_per_cycle']}, gamma={s2['derived_gamma_exp_minus_3dN']:.2e}")

    print("\n=== 3. LONG-WAVELENGTH 2-FIELD CONVERSION (covariant Q_s -> R_k) ===")
    print(f"  n_s(R) = {s3['fitted_n_s_adiabatic_R']:.5f} (Planck: {s3['planck_2018_n_s']}), "
          f"n_t = {s3['fitted_n_t']:+.4f}, r_box in [{s3['observable_r_box_min']:.2e}, {s3['observable_r_box_max']:.2e}], "
          f"r(k_CMB) = {s3['cmb_pivot_extrapolation']['r_cmb']:.2e}")

    print("\n=== 4. 1+1D LATTICE (Nx=64; resolution checks at 128 and 256 in JSON) ===")
    for r in s4:
        print(f"  amp={r['init_amp']:6.0e}: bounces={r['bounces']:2d}, ln_a={r['ln_a_end']:4.2f}, "
              f"std: {r['std_phi_init']:.2e}->{r['std_phi_end']:.2e}, rho_grad: {r['rho_grad_init']:.2e}->{r['rho_grad_end']:.2e} ({r['regime']})")
    print(f"\nSaved JSON -> {out_json}")


if __name__ == "__main__":
    main()
