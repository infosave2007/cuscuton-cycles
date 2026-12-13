#!/usr/bin/env python3
"""
V4 Hot Big Bang Closure for Screened LQC-Cuscuton Cyclic Cosmology.

NOTE ON SCOPE AND HONESTY:
- Standalone cyclic cosmology EFT (NOT derived from legacy NVG; bounce density
  rho_c is a free EFT scale bounded by CMB A_s, pulsar PPN, and BBN GW bounds).
- Calibrated parameters vs genuine predictions are separated explicitly.

Sections:
1. Self-consistent 112-order (V_DE/rho_c = rho_DE_obs/E_b^4 = 1.09e-112 at E_b = 2.20e16 GeV)
   Hot Big Bang cyclic attractor:
   - Integrates the two-scale C^inf IR-screened X > 0 law directly in the 5-branch ODE,
     verifying Psiddot > 0 dynamically at all turnarounds.
   - Uses a C^3-smooth post-bounce activation switch S(theta/3) at theta = nabla_mu u^mu = 3H = 0
     (covariant local source Q_{r,m} = c_{Gamma,{r,m}} (u^mu d_mu phi)^4 S(theta/3),
     eliminating the Theta(H) discontinuity) and dense_output root-finding for exact z_eq and (w0, wa).
   - Tracks BOTH peak radiation temperature T_peak (during kination) and T_reh (radiation domination).
   - Wide-shift initial-condition attractor convergence (phi0 in [-10, +10] + nonzero rho_r0 = 1e-4).
   - 10-order reheating stability phase diagram identifying plateau-capture and peak-EFT bounds.
2. Exact two-sided T_reh and E_b window: BBN GW Delta N_eff < 0.3 vs strict T_peak <= 0.2 M_*
   (and delayed-thermalization T_reh <= 0.2 M_*).
3. Exact 2-field (c_ek, A_turn) band via covariant entropic perturbation Q_s (with W_NN and
   field-space Ricci curvature R_fs) cross-checked against nonlinear delta-N, using the
   k_CMB = 0.05 Mpc^-1 pivot derived from V4 expansion history.
4. Thawing Dark Energy (w_0, w_a) extraction + exact turnaround G_eff/G_N screening audit +
   direct 2-basis turnaround perturbation audit across V4's actual screening transition.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from cuscuton_common import (
    ALPHA_SQRT,
    A_S_PLANCK,
    G_STAR_REH,
    M_PL_GEV,
    M_STAR_MAX_GEV,
    RHO_DE_OBS_GEV4,
    compute_cmb_pivot_efolds,
    covariant_entropic_params,
    extrapolate_cmb_observables,
    invert_screened_rho_to_x,
    make_twofield_ekpyrotic,
    require,
    resolve_out_json,
    smooth_hubble_gate,
)


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_v4_hot_big_bang.json")
E_B_BENCH_GEV = 2.20e16
V_DE_BENCH = RHO_DE_OBS_GEV4 / (E_B_BENCH_GEV**4)  # ~1.094e-112 consistent with E_b = 2.20e16 GeV


# ---------------------------------------------------------------------------
# Potential & 5-branch zero-drift HBB solver (handles 10^-112 dynamic range)
# ---------------------------------------------------------------------------
def make_periodic_hbb_potential(
    V_DE: float = V_DE_BENCH,
    P: float = 40.0,
    V_ek: float = 0.25,
    c_de: float = 1.3,
    alpha: float = 1100.0,
):
    A_de = c_de * P / (2.0 * math.pi)
    k_p = 2.0 * math.pi / P

    def V_and_dV(phi: float) -> tuple[float, float]:
        s = math.sin(math.pi * phi / P)
        c = math.cos(math.pi * phi / P)
        arg = alpha * s * s
        if arg > 700.0:
            V_tr = 0.0
            dV_tr = 0.0
        else:
            e = math.exp(-arg)
            V_tr = -V_ek * e
            dV_tr = V_ek * e * (2.0 * alpha * s * c * (math.pi / P))
        th = k_p * phi
        g = (
            math.sin(th)
            + 0.45 * math.sin(2.0 * th)
            + 0.18 * math.sin(3.0 * th)
            + 0.05 * math.sin(4.0 * th)
        )
        dg = (
            math.cos(th)
            + 0.90 * math.cos(2.0 * th)
            + 0.54 * math.cos(3.0 * th)
            + 0.20 * math.cos(4.0 * th)
        )
        V_pl = V_DE * math.exp(A_de * g)
        dV_pl = V_pl * (A_de * k_p * dg)
        return V_tr + V_pl, dV_tr + dV_pl

    return V_and_dV


def simulate_hbb_cycles(
    V_DE: float = V_DE_BENCH,
    c_gam_r: float = 3e-8,
    f_mat: float = 1.40e-24,
    P: float = 40.0,
    V_ek: float = 0.25,
    c_de: float = 1.3,
    alpha: float = 1100.0,
    n_cycles: int = 5,
    phi0_shift: float = 0.0,
    rho_r0: float = 0.0,
    extract_w0_wa: bool = False,
    use_ir_screening: bool = True,
    delta0: float = 1.0,
    x_s_over_xtoday: float = 1e-3,
    H_sw: float = 0.01,
    E_b_ref_GeV: float = E_B_BENCH_GEV,
    record_trace: bool = False,
) -> dict:
    V_and_dV = make_periodic_hbb_potential(V_DE=V_DE, P=P, V_ek=V_ek, c_de=c_de, alpha=alpha)
    H_floor = math.sqrt(V_DE / 3.0)
    c_gam_m = f_mat * c_gam_r
    d0 = delta0 if use_ir_screening else 0.0
    x_s = x_s_over_xtoday * (V_DE / 0.69) if use_ir_screening else 0.0

    def screened_factors(rt: float) -> tuple[float, float, float]:
        x = invert_screened_rho_to_x(rt, d0, x_s)
        if use_ir_screening and x_s > 0.0:
            ratio = x / x_s
            e = math.exp(-ratio) if ratio < 700.0 else 0.0
            f = x + d0 * e
            drho_dx = 1.0 + 2.0 * d0 * e
        else:
            f = x
            drho_dx = 1.0
        return x, f, drho_dx

    def integrate_bounce_branch(y0_lin, stop_event, reheat_on: bool):
        def rhs(_tau, y):
            phi, v, rr, rm, H, _N = y
            rr = max(rr, 0.0)
            rm = max(rm, 0.0)
            V, dV = V_and_dV(phi)
            rt = 0.5 * v * v + V + rr + rm
            x, _, drho_dx = screened_factors(rt)
            pr = v * v + (4.0 / 3.0) * rr + rm
            dH = -0.5 * pr * (1.0 - 2.0 * x) / drho_dx
            dt = 1.0 / math.sqrt(H * H + 0.01 + 0.25 * abs(dH))
            if reheat_on:
                g_sw = smooth_hubble_gate(H, H_sw)
                gr = c_gam_r * v * v * g_sw
                gm = c_gam_m * v * v * g_sw
            else:
                gr = 0.0
                gm = 0.0
            return [
                v * dt,
                (-3.0 * H * v - dV - (gr + gm) * v) * dt,
                (-4.0 * H * rr + gr * v * v) * dt,
                (-3.0 * H * rm + gm * v * v) * dt,
                dH * dt,
                H * dt,
            ]

        atols = [
            1e-11,
            1e-11,
            1e-18 * max(c_gam_r, 1e-12),
            1e-18 * max(c_gam_m, 1e-36),
            1e-11,
            1e-11,
        ]
        return solve_ivp(
            rhs, (0.0, 20.0), y0_lin, method="DOP853", rtol=1e-10, atol=atols,
            events=stop_event, max_step=0.05,
        )

    def integrate_ta_branch(y0_log, stop_event, h_scale: float):
        def rhs(_tau, y):
            phi, v, ur, um, H, _N = y
            rr = math.exp(min(max(ur, -700.0), 5.0))
            rm = math.exp(min(max(um, -700.0), 5.0))
            V, dV = V_and_dV(phi)
            rt = 0.5 * v * v + V + rr + rm
            x, _, drho_dx = screened_factors(rt)
            pr = v * v + (4.0 / 3.0) * rr + rm
            dH = -0.5 * pr * (1.0 - 2.0 * x) / drho_dx
            dt = 1.0 / math.sqrt(H * H + h_scale * h_scale + 0.25 * abs(dH))
            return [v * dt, (-3.0 * H * v - dV) * dt, -4.0 * H * dt, -3.0 * H * dt, dH * dt, H * dt]

        atols = [1e-10, 1e-10 * h_scale, 1e-9, 1e-9, 1e-10 * h_scale, 1e-9]
        return solve_ivp(
            rhs, (0.0, 50.0), y0_log, method="DOP853", rtol=1e-9, atol=atols,
            events=stop_event, max_step=0.1,
        )

    def integrate_alg_branch(y0_5, sign_H: float, stop_event, tau_max: float = 600.0):
        def rhs(_tau, y):
            phi, v, ur, um, _N = y
            rr = math.exp(min(max(ur, -700.0), 5.0))
            rm = math.exp(min(max(um, -700.0), 5.0))
            V, dV = V_and_dV(phi)
            rt = 0.5 * v * v + V + rr + rm
            x, _, _ = screened_factors(rt)
            H = sign_H * math.sqrt(max(x * (1.0 - x), 0.0) / 3.0)
            dt = 1.0 / max(abs(H), 1e-12 * H_floor)
            if sign_H > 0.0:
                g_sw = smooth_hubble_gate(H, H_sw)
                gr = c_gam_r * v * v * g_sw
                gm = c_gam_m * v * v * g_sw
                src_r = gr * v * v / rr if (rr > 1e-290 and gr > 0.0) else 0.0
                src_m = gm * v * v / rm if (rm > 1e-290 and gm > 0.0) else 0.0
            else:
                gr = gm = src_r = src_m = 0.0
            return [
                v * dt,
                (-3.0 * H * v - dV - (gr + gm) * v) * dt,
                (-4.0 * H + src_r) * dt,
                (-3.0 * H + src_m) * dt,
                H * dt,
            ]

        atols = [1e-10, 1e-15 * H_floor, 1e-9, 1e-9, 1e-9]
        return solve_ivp(
            rhs, (0.0, tau_max), y0_5, method="DOP853", rtol=1e-9, atol=atols,
            events=stop_event, max_step=0.5, dense_output=True,
        )

    V0, _ = V_and_dV(phi0_shift)
    rho_bounce = 1.0 + 2.0 * d0 * x_s
    v0 = math.sqrt(2.0 * (rho_bounce - V0 - rho_r0))
    y_b = np.array([phi0_shift, v0, rho_r0, 0.0, 0.0, 0.0], dtype=float)

    cycles = []
    trace = [] if record_trace else None
    rad_pref = math.pi**2 * G_STAR_REH / 30.0
    for cyc in range(1, n_cycles + 1):
        N_start = float(y_b[5])

        def ev_exit_b(_t, y):
            V, _ = V_and_dV(y[0])
            return 0.5 * y[1] ** 2 + V + max(y[2], 0.0) + max(y[3], 0.0) - 0.90

        ev_exit_b.direction = -1.0
        ev_exit_b.terminal = True
        s1 = integrate_bounce_branch(y_b, ev_exit_b, reheat_on=True)
        if len(s1.t_events[0]) == 0:
            return {"closed": False, "fail_stage": f"bounce_exit_c{cyc}", "cycles": cycles}
        ye1 = s1.y_events[0][0]
        Ve1, _ = V_and_dV(ye1[0])
        rte1 = 0.5 * ye1[1] ** 2 + Ve1 + max(ye1[2], 0.0) + max(ye1[3], 0.0)
        xe1, _, _ = screened_factors(rte1)
        H_exact1 = math.sqrt(max(xe1 * (1.0 - xe1), 0.0) / 3.0)
        err_b1 = abs(ye1[4] - H_exact1) / max(H_exact1, 1e-300)

        def ev_enter_ta(_t, y):
            V, _ = V_and_dV(y[0])
            if V >= 0.0:
                return 1.0
            rr = math.exp(min(max(y[2], -700.0), 5.0))
            rm = math.exp(min(max(y[3], -700.0), 5.0))
            return 0.5 * y[1] ** 2 + V + rr + rm - 0.1 * (-V)

        ev_enter_ta.direction = -1.0
        ev_enter_ta.terminal = True
        s2 = integrate_alg_branch(
            [ye1[0], ye1[1], math.log(max(ye1[2], 1e-290)), math.log(max(ye1[3], 1e-290)), ye1[5]],
            +1.0,
            ev_enter_ta,
            tau_max=600.0,
        )
        if len(s2.t_events[0]) == 0:
            return {"closed": False, "fail_stage": f"expansion_plateau_trap_c{cyc}", "cycles": cycles}
        ye2 = s2.y_events[0][0]

        N_kin = N_rad = N_mat = N_de = 0.0
        max_Om_r = max_Om_m = 0.0
        rho_reh = 0.0
        phi_frz = 0.0
        Ns_arr = s2.y[4]
        Om_phis = np.zeros(len(s2.t))
        Om_ms = np.zeros(len(s2.t))
        ur_um_diff = np.zeros(len(s2.t))

        # Peak radiation density occurs near the end of s1 or start of s2
        rr_s1 = np.maximum(s1.y[2], 0.0)
        rr_s2 = np.exp(np.clip(s2.y[2], -700.0, 5.0))
        if float(np.max(rr_s1)) >= float(np.max(rr_s2)):
            idx_pk = int(np.argmax(rr_s1))
            rho_r_peak = float(rr_s1[idx_pk])
            dN_at_peak = float(s1.y[5, idx_pk] - N_start)
        else:
            idx_pk = int(np.argmax(rr_s2))
            rho_r_peak = float(rr_s2[idx_pk])
            dN_at_peak = float(s2.y[4, idx_pk] - N_start)

        for j in range(len(s2.t)):
            phi_j, v_j, ur_j, um_j, N_j = s2.y[:, j]
            V_j, _ = V_and_dV(phi_j)
            rr = math.exp(min(max(ur_j, -700.0), 5.0))
            rm = math.exp(min(max(um_j, -700.0), 5.0))
            rk = 0.5 * v_j * v_j
            rphi = rk + V_j
            rt = max(rphi + rr + rm, 1e-300)
            Om_r, Om_m, Om_k, Om_v = rr / rt, rm / rt, rk / rt, V_j / rt
            Om_ms[j] = Om_m
            Om_phis[j] = rphi / rt
            ur_um_diff[j] = ur_j - um_j
            if Om_r > max_Om_r:
                max_Om_r = Om_r
            if Om_r > 0.5 and rho_reh == 0.0:
                rho_reh = rt
                phi_frz = phi_j
            if Om_m > max_Om_m:
                max_Om_m = Om_m
            if j < len(s2.t) - 1:
                dN_j = max(0.0, float(Ns_arr[j + 1] - N_j))
                if Om_r + Om_m > 0.5:
                    if Om_r >= Om_m:
                        N_rad += dN_j
                    else:
                        N_mat += dN_j
                elif Om_k > 0.5:
                    N_kin += dN_j
                elif Om_v > 0.5:
                    N_de += dN_j

        def eval_s2_dense(tau: float) -> tuple[float, float, float, float, float]:
            phi_d, v_d, ur_d, um_d, N_d = s2.sol(tau)
            V_d, _ = V_and_dV(phi_d)
            rr_d = math.exp(min(max(ur_d, -700.0), 5.0))
            rm_d = math.exp(min(max(um_d, -700.0), 5.0))
            rk_d = 0.5 * v_d * v_d
            rphi_d = rk_d + V_d
            rt_d = max(rphi_d + rr_d + rm_d, 1e-300)
            w_phi_d = (rk_d - V_d) / max(abs(rphi_d), 1e-300) if rphi_d > 0.0 else -1.0
            return float(rphi_d / rt_d), float(w_phi_d), float(N_d), float(ur_d - um_d), float(rt_d)

        z_eq_est = None
        w0_val = wa_val = None
        idx_mat_dom = np.where(Om_ms > 0.5)[0]
        if len(idx_mat_dom) > 0:
            i_m0 = int(idx_mat_dom[0])
            i_eq_lo = i_m0
            while i_eq_lo > 0 and ur_um_diff[i_eq_lo] < 0.0:
                i_eq_lo -= 1
            tau_eq = None
            if ur_um_diff[i_eq_lo] * ur_um_diff[i_eq_lo + 1] <= 0.0:
                tau_eq = brentq(lambda t: eval_s2_dense(t)[3], float(s2.t[i_eq_lo]), float(s2.t[i_eq_lo + 1]))

            post_m = np.where(Om_phis[i_m0:] >= 0.69)[0]
            if len(post_m) > 0 and tau_eq is not None:
                i_today = i_m0 + int(post_m[0])
                tau_0 = brentq(lambda t: eval_s2_dense(t)[0] - 0.69, float(s2.t[i_today - 1]), float(s2.t[i_today]))
                _, w0_exact, N0_exact, _, _ = eval_s2_dense(tau_0)
                _, _, N_eq_exact, _, _ = eval_s2_dense(tau_eq)
                z_eq_est = float(math.exp(N0_exact - N_eq_exact) - 1.0)
                if extract_w0_wa:
                    w0_val = float(w0_exact)
                    tau_lo = brentq(lambda t: eval_s2_dense(t)[2] - (N0_exact - 0.5), float(s2.t[0]), tau_0)
                    t_grid = np.linspace(tau_lo, tau_0, 50)
                    samples = [eval_s2_dense(float(tg)) for tg in t_grid]
                    a_arr = np.array([math.exp(sp_i[2] - N0_exact) for sp_i in samples])
                    w_arr = np.array([sp_i[1] for sp_i in samples])
                    wa_val = float(np.polyfit(1.0 - a_arr, w_arr, 1)[0])

        Ve2, _ = V_and_dV(ye2[0])
        rte2 = 0.5 * ye2[1] ** 2 + Ve2 + math.exp(min(max(ye2[2], -700.0), 5.0)) + math.exp(min(max(ye2[3], -700.0), 5.0))
        xe2, _, _ = screened_factors(rte2)
        He2 = math.sqrt(max(xe2 * (1.0 - xe2), 0.0) / 3.0)

        def ev_exit_ta(_t, y):
            return y[4] + He2

        ev_exit_ta.direction = -1.0
        ev_exit_ta.terminal = True
        s3 = integrate_ta_branch([ye2[0], ye2[1], ye2[2], ye2[3], He2, ye2[4]], ev_exit_ta, max(He2, 1e-70))
        if len(s3.t_events[0]) == 0:
            return {"closed": False, "fail_stage": f"turnaround_c{cyc}", "cycles": cycles}
        ye3 = s3.y_events[0][0]

        min_psidot_ta = float("inf")
        for j in range(len(s3.t)):
            pj, vj, urj, umj, _, _ = s3.y[:, j]
            Vj, _ = V_and_dV(pj)
            rrj = math.exp(min(max(urj, -700.0), 5.0))
            rmj = math.exp(min(max(umj, -700.0), 5.0))
            rtj = 0.5 * vj * vj + Vj + rrj + rmj
            _, fj, drj = screened_factors(rtj)
            prj = vj * vj + (4.0 / 3.0) * rrj + rmj
            psidot_j = 2.0 * prj * fj / drj
            if psidot_j < min_psidot_ta:
                min_psidot_ta = psidot_j

        Ve3, _ = V_and_dV(ye3[0])
        rte3 = 0.5 * ye3[1] ** 2 + Ve3 + math.exp(min(max(ye3[2], -700.0), 5.0)) + math.exp(min(max(ye3[3], -700.0), 5.0))
        xe3, _, _ = screened_factors(rte3)
        err_ta = abs(ye3[4] + math.sqrt(max(xe3 * (1.0 - xe3), 0.0) / 3.0)) / max(abs(ye3[4]), 1e-300)

        def ev_enter_b(_t, y):
            V, _ = V_and_dV(y[0])
            rr = math.exp(min(max(y[2], -700.0), 5.0))
            rm = math.exp(min(max(y[3], -700.0), 5.0))
            return 0.5 * y[1] ** 2 + V + rr + rm - 0.90

        ev_enter_b.direction = 1.0
        ev_enter_b.terminal = True
        s4 = integrate_alg_branch([ye3[0], ye3[1], ye3[2], ye3[3], ye3[5]], -1.0, ev_enter_b, tau_max=600.0)
        if len(s4.t_events[0]) == 0:
            return {"closed": False, "fail_stage": f"contraction_c{cyc}", "cycles": cycles}
        ye4 = s4.y_events[0][0]
        N_contr = float(ye4[4] - ye3[5])

        Ve4, _ = V_and_dV(ye4[0])
        rr4 = math.exp(min(max(ye4[2], -700.0), 5.0))
        rm4 = math.exp(min(max(ye4[3], -700.0), 5.0))
        rte4 = 0.5 * ye4[1] ** 2 + Ve4 + rr4 + rm4
        xe4, _, _ = screened_factors(rte4)
        He4 = -math.sqrt(max(xe4 * (1.0 - xe4), 0.0) / 3.0)

        def ev_hit_b(_t, y):
            return y[4]

        ev_hit_b.direction = 1.0
        ev_hit_b.terminal = True
        s5 = integrate_bounce_branch([ye4[0], ye4[1], rr4, rm4, He4, ye4[4]], ev_hit_b, reheat_on=False)
        if len(s5.t_events[0]) == 0:
            return {"closed": False, "fail_stage": f"bounce_entry_c{cyc}", "cycles": cycles}
        ye5 = s5.y_events[0][0]
        Ve5, _ = V_and_dV(ye5[0])
        rte5 = 0.5 * ye5[1] ** 2 + Ve5 + max(ye5[2], 0.0) + max(ye5[3], 0.0)
        err_b2 = abs(rte5 - rho_bounce)
        dN_tot = float(ye5[5] - N_start)
        T_reh_GeV = E_b_ref_GeV * (rho_reh / rad_pref) ** 0.25 if rho_reh > 0.0 else 0.0
        T_peak_GeV = E_b_ref_GeV * (rho_r_peak / rad_pref) ** 0.25 if rho_r_peak > 0.0 else 0.0

        cycles.append(
            {
                "cycle": cyc,
                "dN_total": dN_tot,
                "N_contraction": N_contr,
                "N_kination": float(N_kin),
                "N_radiation": float(N_rad),
                "N_matter": float(N_mat),
                "N_HBB_rad_plus_mat": float(N_rad + N_mat),
                "N_dark_energy": float(N_de),
                "max_Omega_r": float(max_Om_r),
                "max_Omega_m": float(max_Om_m),
                "z_eq_est": z_eq_est,
                "rho_r_peak": float(rho_r_peak),
                "dN_at_rho_r_peak": float(dN_at_peak),
                "rho_reh": float(rho_reh),
                "T_reh_GeV": float(T_reh_GeV),
                "T_peak_GeV": float(T_peak_GeV),
                "phi_freeze_mod_P": float(phi_frz % P),
                "phi_bounce_mod_P": float(ye5[0] % P),
                "min_Psidot_turnaround": float(min_psidot_ta),
                "bounce_exit_H_rel_err": float(err_b1),
                "turnaround_H_rel_err": float(err_ta),
                "bounce_entry_rho_err": float(err_b2),
                "w0": w0_val,
                "wa": wa_val,
            }
        )
        if trace is not None:
            for j in range(len(s1.t)):
                ph_j, v_j, rr_j, rm_j, _H_j, N_j = s1.y[:, j]
                V_j, _ = V_and_dV(float(ph_j))
                rk_j = 0.5 * float(v_j) ** 2
                rr_j = max(float(rr_j), 1e-300)
                rm_j = max(float(rm_j), 1e-300)
                rphi_j = rk_j + V_j
                rt_j = max(rphi_j + rr_j + rm_j, 1e-300)
                trace.append((cyc, float(N_j), rt_j, rr_j, rm_j, rk_j, float(V_j), rk_j / rt_j, rr_j / rt_j, rm_j / rt_j, rphi_j / rt_j))
            for tau_d in np.linspace(float(s2.t[0]), float(s2.t[-1]), 350):
                ph_d, v_d, ur_d, um_d, N_d = s2.sol(float(tau_d))
                V_d, _ = V_and_dV(float(ph_d))
                rk_d = 0.5 * float(v_d) ** 2
                rr_d = math.exp(min(max(float(ur_d), -700.0), 5.0))
                rm_d = math.exp(min(max(float(um_d), -700.0), 5.0))
                rphi_d = rk_d + V_d
                rt_d = max(rphi_d + rr_d + rm_d, 1e-300)
                trace.append((cyc, float(N_d), rt_d, rr_d, rm_d, rk_d, float(V_d), rk_d / rt_d, rr_d / rt_d, rm_d / rt_d, rphi_d / rt_d))
            for j in range(len(s4.t)):
                ph_j, v_j, ur_j, um_j, N_j = s4.y[:, j]
                V_j, _ = V_and_dV(float(ph_j))
                rk_j = 0.5 * float(v_j) ** 2
                rr_j = math.exp(min(max(float(ur_j), -700.0), 5.0))
                rm_j = math.exp(min(max(float(um_j), -700.0), 5.0))
                rphi_j = rk_j + V_j
                rt_j = max(abs(rphi_j) + rr_j + rm_j, 1e-300)
                trace.append((cyc, float(N_j), max(rphi_j + rr_j + rm_j, 1e-300), rr_j, rm_j, rk_j, float(V_j), rk_j / rt_j, rr_j / rt_j, rm_j / rt_j, rphi_j / rt_j))
        y_b = ye5.copy()

    out = {"closed": True, "cycles": cycles}
    if trace is not None:
        out["trace"] = trace
    return out


def section1_hot_big_bang_attractor() -> dict:
    """Verify self-consistent 112-order IR-screened HBB attractor, wide shifts, and phase diagram."""
    bench = simulate_hbb_cycles(
        V_DE=V_DE_BENCH, c_gam_r=3e-8, f_mat=1.40e-24, P=40.0, c_de=1.3, alpha=1100.0,
        n_cycles=5, E_b_ref_GeV=E_B_BENCH_GEV,
    )
    require(bench["closed"] and len(bench["cycles"]) == 5, f"Benchmark failed: {bench}")
    c2, c5 = bench["cycles"][1], bench["cycles"][4]
    require(c5["N_radiation"] > 42.0, f"Too few radiation e-folds: {c5['N_radiation']}")
    require(7.0 <= c5["N_matter"] <= 9.0, f"Matter e-folds off z_eq~3400 window: {c5['N_matter']}")
    require(c5["N_HBB_rad_plus_mat"] > 53.0, f"HBB < 53: {c5['N_HBB_rad_plus_mat']}")
    require(3300.0 <= c5["z_eq_est"] <= 3500.0, f"z_eq off Planck target ~3400: {c5['z_eq_est']}")
    require(c5["max_Omega_r"] > 0.999 and c5["max_Omega_m"] > 0.99, "Incomplete rad/mat domination")
    require(c5["T_peak_GeV"] < 0.2 * M_STAR_MAX_GEV, f"Peak temp exceeded 0.2*M_*: {c5['T_peak_GeV']}")
    require(c5["T_reh_GeV"] > 1e9, f"T_reh unexpectedly low: {c5['T_reh_GeV']}")
    require(abs(c5["dN_total"] - c2["dN_total"]) < 1e-3, "Limit cycle dN failed to lock")
    require(abs(c5["phi_bounce_mod_P"] - c2["phi_bounce_mod_P"]) < 1e-4, "Limit cycle phi failed to lock")
    min_psidot_all = min(c["min_Psidot_turnaround"] for c in bench["cycles"])
    require(min_psidot_all > 1e-120, f"Turnaround X>0 screening violated: min_Psidot={min_psidot_all}")
    max_b_err = max(max(c["bounce_exit_H_rel_err"], c["bounce_entry_rho_err"]) for c in bench["cycles"])
    max_ta_err = max(c["turnaround_H_rel_err"] for c in bench["cycles"])
    require(max_b_err < 1e-9 and max_ta_err < 1e-5, f"Constraint error too high: {max_b_err}, {max_ta_err}")

    # Wide-shift initial-condition attractor check (phi0 in [-10, +10] + nonzero rho_r0)
    attractor_runs = []
    ref_dN = None
    ref_phi = None
    for phi0_s, rr0 in [(-10.0, 0.0), (-0.4, 0.0), (0.0, 0.0), (+0.4, 0.0), (+10.0, 0.0), (0.0, 1e-4)]:
        run = simulate_hbb_cycles(
            V_DE=V_DE_BENCH, c_gam_r=3e-8, f_mat=1.40e-24, P=40.0, c_de=1.3, alpha=1100.0,
            n_cycles=3, phi0_shift=phi0_s, rho_r0=rr0, E_b_ref_GeV=E_B_BENCH_GEV,
        )
        require(run["closed"] and len(run["cycles"]) == 3, f"Attractor run failed at ({phi0_s}, {rr0})")
        dNs = [round(c["dN_total"], 4) for c in run["cycles"]]
        pb3 = run["cycles"][-1]["phi_bounce_mod_P"]
        dN3 = run["cycles"][-1]["dN_total"]
        if ref_dN is None:
            ref_dN, ref_phi = dN3, pb3
        else:
            require(abs(dN3 - ref_dN) < 1e-3, f"Attractor dN mismatch: {dN3} vs {ref_dN}")
            require(abs(pb3 - ref_phi) < 1e-4, f"Attractor phi mismatch: {pb3} vs {ref_phi}")
        attractor_runs.append(
            {
                "phi0_shift": phi0_s,
                "rho_r0": rr0,
                "dN_cycles_1_to_3": dNs,
                "phi_bounce3_mod_P": pb3,
            }
        )

    # 10-order Reheating Stability Phase Diagram (including T_peak vs M_* audit)
    phase_scan = []
    for c_g in [1e-10, 1e-8, 3e-8, 1e-6, 1e-4, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 2.0]:
        res = simulate_hbb_cycles(
            V_DE=V_DE_BENCH, c_gam_r=c_g, f_mat=1.40e-24, P=40.0, c_de=1.3, alpha=1100.0,
            n_cycles=3, E_b_ref_GeV=E_B_BENCH_GEV,
        )
        require(res["closed"], f"Phase scan failed at c_gam_r={c_g}: {res}")
        last = res["cycles"][-1]
        regime = (
            "full_HBB_plateau_attractor"
            if (last["N_matter"] > 5.0 and last["N_dark_energy"] > 1.0)
            else "radiation_quenched_trough_skip_regime"
        )
        phase_scan.append(
            {
                "c_gam_r": c_g,
                "dN_cycle3": last["dN_total"],
                "N_kin": last["N_kination"],
                "N_rad": last["N_radiation"],
                "N_mat": last["N_matter"],
                "N_DE": last["N_dark_energy"],
                "T_reh_GeV": last["T_reh_GeV"],
                "T_peak_GeV": last["T_peak_GeV"],
                "peak_below_0p2_Mstar": bool(last["T_peak_GeV"] < 0.2 * M_STAR_MAX_GEV),
                "peak_below_Mstar": bool(last["T_peak_GeV"] < M_STAR_MAX_GEV),
                "phi_freeze_mod_P": last["phi_freeze_mod_P"],
                "regime": regime,
            }
        )

    require(phase_scan[2]["peak_below_0p2_Mstar"], "Benchmark c_gam_r=3e-8 must satisfy T_peak < 0.2*M_*")
    require(not phase_scan[3]["peak_below_0p2_Mstar"], "c_gam_r=1e-6 exceeds T_peak < 0.2*M_*")
    require(phase_scan[6]["regime"] == "full_HBB_plateau_attractor", "c_gam_r=3e-2 should capture plateau")
    require(phase_scan[7]["regime"] == "radiation_quenched_trough_skip_regime", "c_gam_r=1e-1 should skip plateau")

    alpha_pk = c5["rho_r_peak"] / (c5["rho_reh"] ** (1.0 / 3.0))
    return {
        "benchmark_E_b_GeV": E_B_BENCH_GEV,
        "benchmark_V_DE_over_rho_c": V_DE_BENCH,
        "benchmark_alpha_pk": alpha_pk,
        "benchmark_5cycle_runs": bench["cycles"],
        "attractor_convergence_runs": attractor_runs,
        "reheating_phase_diagram": phase_scan,
        "min_Psidot_turnaround_all_cycles": min_psidot_all,
        "max_bounce_H_or_rho_err": max_b_err,
        "max_turnaround_H_err": max_ta_err,
    }


def section2_two_sided_treh_eb_window(alpha_pk: float) -> dict:
    """Compute exact two-sided window: BBN GW Delta N_eff < 0.3 vs strict T_peak <= 0.2 M_* & delayed T_reh <= 0.2 M_*."""
    g_star = G_STAR_REH
    g_s0 = 3.91
    Omega_r0_h2 = 4.18e-5
    T0_GeV = 2.348e-13
    hbar_GeV_s = 6.582119569e-25

    E_b_max_Hb_eq_Mstar = math.sqrt(math.sqrt(12.0) * M_PL_GEV * M_STAR_MAX_GEV)
    E_b_max_10x = math.sqrt(math.sqrt(12.0) * M_PL_GEV * (0.1 * M_STAR_MAX_GEV))
    c_H = math.sqrt(math.pi ** 2 * g_star / 90.0)
    c_k = (math.pi ** 2 * g_star / 30.0) ** 0.25
    T_eft_lim = 0.2 * M_STAR_MAX_GEV
    # Standard Caprini-Figueroa adiabatic dilution factor (g_s0/g_*)^(1/3) ~ 0.39
    pref = (Omega_r0_h2 / 24.0) * 0.39 * (2.0 / math.pi ** 2) / 3.0
    bbn_int_cap = 5.6e-6 * 0.3  # Delta N_eff < 0.3

    rows = []
    for E_b in [5e15, 1e16, 2.2e16, 3.2e16, 5e16, 1e17]:
        H_b = E_b ** 2 / (math.sqrt(12.0) * M_PL_GEV)
        T_max_delayed = min(T_eft_lim, E_b / c_k)
        # Strict instantaneous-thermalization peak bound: rho_r_peak = alpha_pk * rho_reh^(1/3) <= (T_eft_lim*c_k/E_b)^4
        T_max_peak_limited = min(T_max_delayed, (T_eft_lim ** 3) * (c_k ** 2) / ((E_b ** 2) * (alpha_pk ** 0.75)))
        rhs = bbn_int_cap / (pref * (H_b / M_PL_GEV) ** 2)
        T_min_bbn = math.sqrt(H_b * M_PL_GEV / (c_H * rhs ** 1.5))

        ref_pts = {}
        for T_ref in [4.5e10, 1e12]:
            H_reh = c_H * T_ref ** 2 / M_PL_GEV
            dN_kin = (1.0 / 3.0) * math.log(H_b / H_reh)
            Om_gw_h2 = pref * (H_b / M_PL_GEV) ** 2 * (H_b / H_reh) ** (2.0 / 3.0)
            f_b_Hz = (
                (H_b / (2.0 * math.pi * hbar_GeV_s))
                * (H_reh / H_b) ** (1.0 / 3.0)
                * (T0_GeV / T_ref)
                * (g_s0 / g_star) ** (1.0 / 3.0)
            )
            T_pk_est = (T_ref ** (1.0 / 3.0)) * (E_b ** (2.0 / 3.0)) * (alpha_pk ** 0.25) / (c_k ** (2.0 / 3.0))
            ref_pts[f"T_{T_ref:.1e}"] = {
                "dN_kination": dN_kin,
                "T_peak_est_GeV": T_pk_est,
                "Omega_GW_0_h2_peak": Om_gw_h2,
                "peak_freq_Hz": f_b_Hz,
            }

        rows.append(
            {
                "E_b_GeV": E_b,
                "H_b_GeV": H_b,
                "M_star_over_H_b": M_STAR_MAX_GEV / H_b,
                "T_reh_min_BBN_GeV": T_min_bbn,
                "T_reh_max_peak_EFT_GeV": T_max_peak_limited,
                "T_reh_max_delayed_therm_GeV": T_max_delayed,
                "open_decades_T_reh_peak_limited": (
                    math.log10(T_max_peak_limited / T_min_bbn) if T_max_peak_limited > T_min_bbn else 0.0
                ),
                "open_decades_delayed_therm": (
                    math.log10(T_max_delayed / T_min_bbn) if T_max_delayed > T_min_bbn else 0.0
                ),
                "valid_semiclassical_eft": bool(M_STAR_MAX_GEV > H_b and T_max_peak_limited > T_min_bbn),
                "benchmarks": ref_pts,
            }
        )

    require(rows[2]["open_decades_T_reh_peak_limited"] > 3.0, "Expected >3 decades peak-limited window at E_b=2.2e16")
    require(rows[3]["open_decades_T_reh_peak_limited"] > 2.0, "Expected >2 decades peak-limited window at E_b=3.2e16")
    require(not rows[5]["valid_semiclassical_eft"], "E_b=1e17 should violate H_b < M_*")

    return {
        "M_star_max_pulsar_GeV": M_STAR_MAX_GEV,
        "alpha_pk_used": alpha_pk,
        "E_b_max_for_Hb_lt_Mstar_GeV": E_b_max_Hb_eq_Mstar,
        "E_b_safe_10x_hierarchy_GeV": E_b_max_10x,
        "E_b_scan": rows,
    }


def section3_twofield_band(T_reh_bench_GeV: float) -> dict:
    """Map covariant linear P_R(k=0.01) + nonlinear delta-N f_NL^local across (c_ek, A_turn)."""
    k_pivot = 0.01
    piv = compute_cmb_pivot_efolds(E_b_GeV=E_B_BENCH_GEV, T_reh_GeV=T_reh_bench_GeV, k_num=k_pivot)
    dN_pivot_cmb = piv["dN_pivot"]

    def solve_point(c_ek: float, A_turn: float, do_conv_check: bool = False) -> dict:
        eps_ek, _, b_all, W_all = make_twofield_ekpyrotic(c_ek=c_ek, A_turn=A_turn)

        t_init = -1e4
        p_ek = 1.0 / eps_ek
        H_init = p_ek / t_init
        phidot_init = 2.0 / (c_ek * t_init)
        rho_init = 3.0 * H_init ** 2
        V_target = rho_init - 0.5 * phidot_init ** 2
        phi_init = brentq(lambda p: float(W_all(p, 0.0)[0]) - V_target, 0.1, 15.0)
        q_init = -math.acos(math.sqrt(rho_init))

        def rhs_bg(_t: float, y):
            _la, phi, phid, sig, sigd, q = y
            H = (ALPHA_SQRT / 3.0) * math.sin(2.0 * q)
            b, bp, _ = b_all(float(phi))
            e2b = math.exp(2.0 * float(b))
            _, Wp, Ws, _, _, _ = W_all(float(phi), float(sig))
            Qt = phid ** 2 + e2b * sigd ** 2
            return [
                H,
                phid,
                -3.0 * H * phid + float(bp) * e2b * sigd ** 2 - float(Wp),
                sigd,
                -(3.0 * H + 2.0 * float(bp) * phid) * sigd - float(Ws) / e2b,
                ALPHA_SQRT * Qt,
            ]

        def ev_post(_t: float, y):
            return y[5] - 0.35 * math.pi

        ev_post.terminal = True
        sol_bg = solve_ivp(
            rhs_bg, (t_init, 500.0), [0.0, phi_init, phidot_init, 0.0, 0.0, q_init],
            events=ev_post, method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True,
        )
        require(sol_bg.success and len(sol_bg.t_events[0]) == 1, "2-field bg ODE failed")
        t_end = float(sol_bg.t[-1])

        # Exact covariant linear perturbation ODE (Q_s + R) at k_pivot = 0.01
        t_s = max(t_init, -50.0 / k_pivot)
        ybg = sol_bg.sol(t_s)
        a_s = math.exp(float(ybg[0]))
        H_s = (ALPHA_SQRT / 3.0) * math.sin(2.0 * float(ybg[5]))
        b_s, bp_s, _ = b_all(float(ybg[1]))
        z_s = a_s * math.exp(float(b_s))
        zdot_z = H_s + float(bp_s) * float(ybg[2])
        ds0 = 1.0 / (z_s * math.sqrt(2.0 * k_pivot)) + 0j
        dsdot0 = (-1j * (k_pivot / a_s) - zdot_z) * ds0
        Qs0 = math.exp(float(b_s)) * ds0
        Qsdot0 = math.exp(float(b_s)) * (dsdot0 + float(bp_s) * float(ybg[2]) * ds0)

        def rhs_cov_mode(t, ym):
            ln_am, phim, phidm, sigm, sigdm, qm = sol_bg.sol(t)
            am = math.exp(float(ln_am))
            Hm = (ALPHA_SQRT / 3.0) * math.sin(2.0 * float(qm))
            Sdm, thd_m, m_eff2, _, _ = covariant_entropic_params(
                float(phim), float(phidm), float(sigm), float(sigdm), b_all, W_all
            )
            Km = (k_pivot / am) ** 2
            qr, qi, qdr, qdi, R_r, R_i = ym
            src = (2.0 * Hm / Sdm) * thd_m
            return [
                qdr, qdi,
                -3.0 * Hm * qdr - (Km + m_eff2) * qr,
                -3.0 * Hm * qdi - (Km + m_eff2) * qi,
                src * qr, src * qi,
            ]

        sm = solve_ivp(
            rhs_cov_mode, (t_s, t_end), [Qs0.real, Qs0.imag, Qsdot0.real, Qsdot0.imag, 0.0, 0.0],
            method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True,
        )
        require(sm.success, "Covariant linear mode ODE failed")
        R_e = sm.y[4, -1] + 1j * sm.y[5, -1]
        P_R_unit = float((k_pivot ** 3 / (2.0 * math.pi ** 2)) * (abs(R_e) ** 2))
        rho_c_Mpl4 = A_S_PLANCK / P_R_unit
        E_b_GeV = (rho_c_Mpl4 ** 0.25) * M_PL_GEV
        H_b_GeV = math.sqrt(rho_c_Mpl4 / 12.0) * M_PL_GEV

        # Pre-turn frozen spectator amplitude at t_pre = -20.0 for linear-vs-deltaN cross-check
        def rhs_free_spectator(t, ym):
            ln_am, phim, phidm, _sigm, _sigdm, qm = sol_bg.sol(t)
            am = math.exp(float(ln_am))
            Hm = (ALPHA_SQRT / 3.0) * math.sin(2.0 * float(qm))
            _, bp_m, _ = b_all(float(phim))
            Km = (k_pivot / am) ** 2
            ds_r, ds_i, dsd_r, dsd_i = ym
            fric = 3.0 * Hm + 2.0 * float(bp_m) * float(phidm)
            return [dsd_r, dsd_i, -fric * dsd_r - Km * ds_r, -fric * dsd_i - Km * ds_i]

        sm_pre = solve_ivp(
            rhs_free_spectator, (t_s, -20.0), [ds0.real, ds0.imag, dsdot0.real, dsdot0.imag],
            method="DOP853", rtol=1e-10, atol=1e-12,
        )
        require(sm_pre.success, "Free spectator pre-turn ODE failed")
        ds_pre = abs(sm_pre.y[0, -1] + 1j * sm_pre.y[1, -1])

        # Exact nonlinear delta-N f_NL^local
        def run_traj(sig0: float) -> float:
            v_s = W_all(phi_init, sig0)[0]
            phid0 = -math.sqrt(2.0 * (rho_init - float(v_s)))
            s_traj = solve_ivp(
                rhs_bg, (t_init, 500.0), [0.0, phi_init, phid0, sig0, 0.0, q_init],
                events=ev_post, method="DOP853", rtol=1e-13, atol=1e-15,
            )
            require(s_traj.success and len(s_traj.t_events[0]) == 1, "delta-N trajectory failed")
            return float(s_traj.y[0, -1])

        def eval_fnl(ds: float) -> tuple[float, float]:
            N0 = run_traj(0.0)
            Np = run_traj(+ds)
            Nm = run_traj(-ds)
            N_s = (Np - Nm) / (2.0 * ds)
            N_ss = (Np - 2.0 * N0 + Nm) / (ds * ds)
            return float(N_s), float((5.0 / 6.0) * N_ss / (N_s ** 2))

        N_s, fNL = eval_fnl(1e-4)
        conv_diff = None
        if do_conv_check:
            _, fNL_fine = eval_fnl(5e-5)
            conv_diff = abs(fNL - fNL_fine)

        P_R_deltaN = float((k_pivot ** 3 / (2.0 * math.pi ** 2)) * (abs(N_s) * ds_pre) ** 2)
        cov_over_deltaN = P_R_unit / P_R_deltaN
        require(
            0.85 <= cov_over_deltaN <= 1.05,
            f"Covariant linear vs delta-N mismatch at ({c_ek}, {A_turn}): ratio={cov_over_deltaN}",
        )

        cmb_ext = extrapolate_cmb_observables(
            P_R_unit, P_t_num=4.12e-5, n_s=0.965, n_t=2.17, dN_pivot=dN_pivot_cmb
        )

        return {
            "c_ek": c_ek,
            "A_turn": A_turn,
            "P_R_unit_k0p01": P_R_unit,
            "P_R_deltaN_k0p01": P_R_deltaN,
            "covariant_over_deltaN_ratio": cov_over_deltaN,
            "E_b_GeV": E_b_GeV,
            "H_b_GeV": H_b_GeV,
            "M_star_over_H_b": M_STAR_MAX_GEV / H_b_GeV,
            "E_b_GeV_at_k_CMB": cmb_ext["E_b_cmb_GeV"],
            "M_star_over_H_b_at_k_CMB": M_STAR_MAX_GEV / cmb_ext["H_b_cmb_GeV"],
            "deltaN_N_s": N_s,
            "f_NL_local": fNL,
            "within_Planck_1sigma": abs(fNL - (-0.9)) <= 5.1,
            "step_convergence_diff": conv_diff,
        }

    scan = []
    for c_ek in [6.0, 8.0, 10.0, 12.0]:
        for A_turn in [0.40, 0.80, 1.20]:
            scan.append(solve_point(c_ek, A_turn, do_conv_check=(c_ek == 6.0 and A_turn == 0.80)))

    bench = [r for r in scan if r["c_ek"] == 6.0 and r["A_turn"] == 0.80][0]
    require(abs(bench["P_R_unit_k0p01"] - 0.03755) / 0.03755 < 1e-2, "Benchmark P_R mismatch")
    require(abs(bench["f_NL_local"] - (-4.3011)) < 0.01, "Benchmark f_NL mismatch")
    require(bench["step_convergence_diff"] < 1e-4, "delta-N step convergence failed")

    sweet = [r for r in scan if r["c_ek"] == 10.0 and r["A_turn"] == 0.80][0]
    require(sweet["M_star_over_H_b"] > 7.0 and sweet["M_star_over_H_b_at_k_CMB"] > 15.0, "Sweet spot EFT margin low")
    require(abs(sweet["f_NL_local"]) < 1.0, "Sweet spot |f_NL| >= 1")

    E_bs = [r["E_b_GeV"] for r in scan if abs(r["f_NL_local"]) < 20.0]
    E_bs_cmb = [r["E_b_GeV_at_k_CMB"] for r in scan if abs(r["f_NL_local"]) < 20.0]
    return {
        "derived_dN_pivot_from_k0p01_to_kCMB": dN_pivot_cmb,
        "derived_ln_kb_over_kCMB": piv["ln_kb_over_kcmb"],
        "band_E_b_GeV_min_max": [min(E_bs), max(E_bs)],
        "band_E_b_GeV_at_k_CMB_min_max": [min(E_bs_cmb), max(E_bs_cmb)],
        "grid": scan,
    }


def _run_v4_turnaround_perturbation_audit() -> dict:
    """Integrate exact 2-basis scalar perturbations directly across V4's screened turnaround."""
    V_DE = V_DE_BENCH
    P, V_ek, c_de, alpha = 40.0, 0.25, 1.3, 1100.0
    V_and_dV = make_periodic_hbb_potential(V_DE=V_DE, P=P, V_ek=V_ek, c_de=c_de, alpha=alpha)
    delta0 = 1.0
    x_s = 1e-3 * (V_DE / 0.69)
    H_floor = math.sqrt(V_DE / 3.0)
    c_gam_r, f_mat = 3e-8, 1.40e-24
    c_gam_m = f_mat * c_gam_r

    def sf(rt: float) -> tuple[float, float, float]:
        x = invert_screened_rho_to_x(rt, delta0, x_s)
        ratio = x / x_s
        e = math.exp(-ratio) if ratio < 700.0 else 0.0
        return x, x + delta0 * e, 1.0 + 2.0 * delta0 * e

    def rhs_b(_t, y, reh: bool = True):
        ph, v, rr, rm, H, _N = y
        rr = max(rr, 0.0)
        rm = max(rm, 0.0)
        V, dV = V_and_dV(ph)
        rt = 0.5 * v * v + V + rr + rm
        x, _, dr = sf(rt)
        pr = v * v + (4.0 / 3.0) * rr + rm
        dH = -0.5 * pr * (1.0 - 2.0 * x) / dr
        dt = 1.0 / math.sqrt(H * H + 0.01 + 0.25 * abs(dH))
        g = smooth_hubble_gate(H, 0.01) if reh else 0.0
        gr, gm = c_gam_r * v * v * g, c_gam_m * v * v * g
        return [v * dt, (-3.0 * H * v - dV - (gr + gm) * v) * dt, (-4.0 * H * rr + gr * v * v) * dt, (-3.0 * H * rm + gm * v * v) * dt, dH * dt, H * dt]

    def ev_eb(_t, y):
        V, _ = V_and_dV(y[0])
        return 0.5 * y[1] ** 2 + V + max(y[2], 0.0) + max(y[3], 0.0) - 0.90

    ev_eb.direction = -1.0
    ev_eb.terminal = True

    def rhs_alg(_t, y, sgn: float):
        ph, v, ur, um, _N = y
        rr = math.exp(min(max(ur, -700.0), 5.0))
        rm = math.exp(min(max(um, -700.0), 5.0))
        V, dV = V_and_dV(ph)
        rt = 0.5 * v * v + V + rr + rm
        x, _, _ = sf(rt)
        H = sgn * math.sqrt(max(x * (1.0 - x), 0.0) / 3.0)
        dt = 1.0 / max(abs(H), 1e-12 * H_floor)
        g = smooth_hubble_gate(H, 0.01) if sgn > 0.0 else 0.0
        gr, gm = c_gam_r * v * v * g, c_gam_m * v * v * g
        sr = gr * v * v / rr if (rr > 1e-290 and gr > 0.0) else 0.0
        sm = gm * v * v / rm if (rm > 1e-290 and gm > 0.0) else 0.0
        return [v * dt, (-3.0 * H * v - dV - (gr + gm) * v) * dt, (-4.0 * H + sr) * dt, (-3.0 * H + sm) * dt, H * dt]

    # Advance through Cycle 1 to Cycle 2 turnaround entry (x = 10 * x_s and s3 entry)
    V0, _ = V_and_dV(0.0)
    y_b = np.array([0.0, math.sqrt(2.0 * (1.0 + 2.0 * delta0 * x_s - V0)), 0.0, 0.0, 0.0, 0.0])
    ye_in = None
    ye_s3 = None
    for cyc in (1, 2):
        s1 = solve_ivp(lambda t, y: rhs_b(t, y, True), (0.0, 20.0), y_b, method="DOP853", rtol=1e-10, atol=[1e-11, 1e-11, 1e-18 * c_gam_r, 1e-18 * c_gam_m, 1e-11, 1e-11], events=ev_eb, max_step=0.05)
        ye1 = s1.y_events[0][0]
        if cyc == 2:
            def ev_10xs(_t, y):
                V, _ = V_and_dV(y[0])
                rt = 0.5 * y[1] ** 2 + V + math.exp(min(max(y[2], -700.0), 5.0)) + math.exp(min(max(y[3], -700.0), 5.0))
                return sf(rt)[0] - 10.0 * x_s
            ev_10xs.direction = -1.0
            ev_10xs.terminal = True
            s2_in = solve_ivp(lambda t, y: rhs_alg(t, y, +1.0), (0.0, 600.0), [ye1[0], ye1[1], math.log(max(ye1[2], 1e-290)), math.log(max(ye1[3], 1e-290)), ye1[5]], method="DOP853", rtol=1e-9, atol=[1e-10, 1e-15 * H_floor, 1e-9, 1e-9, 1e-9], events=ev_10xs, max_step=0.5)
            ye_in = s2_in.y_events[0][0]

        def ev_ta(_t, y):
            V, _ = V_and_dV(y[0])
            if V >= 0.0:
                return 1.0
            return 0.5 * y[1] ** 2 + V + math.exp(min(max(y[2], -700.0), 5.0)) + math.exp(min(max(y[3], -700.0), 5.0)) - 0.1 * (-V)

        ev_ta.direction = -1.0
        ev_ta.terminal = True
        s2 = solve_ivp(lambda t, y: rhs_alg(t, y, +1.0), (0.0, 600.0), [ye1[0], ye1[1], math.log(max(ye1[2], 1e-290)), math.log(max(ye1[3], 1e-290)), ye1[5]], method="DOP853", rtol=1e-9, atol=[1e-10, 1e-15 * H_floor, 1e-9, 1e-9, 1e-9], events=ev_ta, max_step=0.5)
        ye2 = s2.y_events[0][0]
        if cyc == 2:
            ye_s3 = ye2
            break
        Ve2, _ = V_and_dV(ye2[0])
        xe2 = sf(0.5 * ye2[1] ** 2 + Ve2 + math.exp(min(max(ye2[2], -700.0), 5.0)) + math.exp(min(max(ye2[3], -700.0), 5.0)))[0]
        He2 = math.sqrt(max(xe2 * (1.0 - xe2), 0.0) / 3.0)

        def rhs_ta_c1(_t, y):
            ph, v, ur, um, H, _N = y
            rr = math.exp(min(max(ur, -700.0), 5.0))
            rm = math.exp(min(max(um, -700.0), 5.0))
            V, dV = V_and_dV(ph)
            rt = 0.5 * v * v + V + rr + rm
            x, _, dr = sf(rt)
            pr = v * v + (4.0 / 3.0) * rr + rm
            dH = -0.5 * pr * (1.0 - 2.0 * x) / dr
            dt = 1.0 / math.sqrt(H * H + He2 * He2 + 0.25 * abs(dH))
            return [v * dt, (-3.0 * H * v - dV) * dt, -4.0 * H * dt, -3.0 * H * dt, dH * dt, H * dt]

        def ev_eta(_t, y):
            return y[4] + He2

        ev_eta.direction = -1.0
        ev_eta.terminal = True
        s3 = solve_ivp(rhs_ta_c1, (0.0, 50.0), [ye2[0], ye2[1], ye2[2], ye2[3], He2, ye2[4]], method="DOP853", rtol=1e-9, atol=[1e-10, 1e-10 * He2, 1e-9, 1e-9, 1e-10 * He2, 1e-9], events=ev_eta, max_step=0.1)
        ye3 = s3.y_events[0][0]

        def ev_b(_t, y):
            V, _ = V_and_dV(y[0])
            return 0.5 * y[1] ** 2 + V + math.exp(min(max(y[2], -700.0), 5.0)) + math.exp(min(max(y[3], -700.0), 5.0)) - 0.90

        ev_b.direction = 1.0
        ev_b.terminal = True
        s4 = solve_ivp(lambda t, y: rhs_alg(t, y, -1.0), (0.0, 600.0), [ye3[0], ye3[1], ye3[2], ye3[3], ye3[5]], method="DOP853", rtol=1e-9, atol=[1e-10, 1e-15 * H_floor, 1e-9, 1e-9, 1e-9], events=ev_b, max_step=0.5)
        ye4 = s4.y_events[0][0]
        Ve4, _ = V_and_dV(ye4[0])
        rr4 = math.exp(min(max(ye4[2], -700.0), 5.0))
        rm4 = math.exp(min(max(ye4[3], -700.0), 5.0))
        xe4 = sf(0.5 * ye4[1] ** 2 + Ve4 + rr4 + rm4)[0]
        He4 = -math.sqrt(max(xe4 * (1.0 - xe4), 0.0) / 3.0)

        def ev_hb(_t, y):
            return y[4]

        ev_hb.direction = 1.0
        ev_hb.terminal = True
        s5 = solve_ivp(lambda t, y: rhs_b(t, y, False), (0.0, 20.0), [ye4[0], ye4[1], rr4, rm4, He4, ye4[4]], method="DOP853", rtol=1e-10, atol=[1e-11, 1e-11, 1e-18 * c_gam_r, 1e-18 * c_gam_m, 1e-11, 1e-11], events=ev_hb, max_step=0.05)
        y_b = s5.y_events[0][0].copy()

    # Background across screening transition x = 10 * x_s -> 0 -> -H_in
    H_in = math.sqrt(10.0 * x_s / 3.0)
    H2 = H_in * H_in

    def rhs_ta_bg(_tau, y):
        ph, v, H, N_rel = y
        V, dV = V_and_dV(ph)
        Y = 0.5 * v * v
        x, _, dr = sf(Y + V)
        dH = -Y * (1.0 - 2.0 * x) / dr
        dt = 1.0 / math.sqrt(H * H + H_in * H_in + 0.25 * abs(dH))
        return [v * dt, (-3.0 * H * v - dV) * dt, dH * dt, H * dt]

    def ev_out(_t, y):
        return y[2] + H_in

    ev_out.direction = -1.0
    ev_out.terminal = True
    sbg = solve_ivp(rhs_ta_bg, (0.0, 200.0), [ye_in[0], ye_in[1], H_in, 0.0], events=ev_out, method="DOP853", rtol=1e-10, atol=[1e-11, 1e-11 * H_in, 1e-11 * H_in, 1e-10], max_step=0.05)
    require(len(sbg.t_events[0]) == 1, "V4 turnaround background failed to exit")
    N_ta = float(np.max(sbg.y[3]))
    i_start = int(np.argmin(np.abs(sbg.y[3] - (N_ta - 0.5))))
    y0_st = sbg.y[:, i_start]

    def eval_bg_pert(ph, v, H, N_rel, k_over_H, H_ref):
        H2_ref = H_ref * H_ref
        V, dV = V_and_dV(ph)
        Y = 0.5 * v * v
        rt = Y + V
        x, _, dr = sf(rt)
        ratio = x / x_s
        e = math.exp(-ratio) if ratio < 700.0 else 0.0
        h = H / H_ref
        A = h * h
        Yh = Y / H2_ref
        dVh = dV / H2_ref
        vh = v / H_ref
        Hdot_h = -Yh * (1.0 - 2.0 * x) / dr
        gh = h * vh * dVh
        HYdot_h = -6.0 * A * Yh - gh
        Hxdot_h = -6.0 * A * Yh / dr
        Hdrdot_h = (-2.0 * delta0 * (H2_ref / x_s)) * e * Hxdot_h
        HHddot_h = -(HYdot_h * (1.0 - 2.0 * x) - 2.0 * Yh * Hxdot_h * H2_ref - Yh * (1.0 - 2.0 * x) * Hdrdot_h / dr) / dr
        a = math.exp(N_rel)
        Kh = (k_over_H / a) ** 2
        Q_s = Yh * (Kh + 3.0 * Yh) / (A * Kh + Yh * (3.0 * A + Hdot_h + Yh))
        N_val = (
            A * Kh**2
            + (-6 * A * Hdot_h - HHddot_h - (Hdot_h / Yh) * HYdot_h - 2 * HYdot_h + 2 * Hdot_h**2 + 3 * Hdot_h * Yh + Yh**2) * Kh
            - Yh * (12 * A * Hdot_h + 3 * A * Yh + 3 * HHddot_h + 3 * HYdot_h - 2 * Hdot_h**2 - Hdot_h * Yh + Yh**2)
        )
        D_val = A * Kh**2 + Yh * (6 * A + Hdot_h + Yh) * Kh + 3 * Yh**2 * (3 * A + Hdot_h + Yh)
        cs2 = N_val / D_val
        return Q_s, cs2, (a**3) * Q_s, Kh, Hdot_h * H2_ref

    def mode_stats(sol, k_over_H: float, H_ref: float, N_ref: float) -> tuple[float, float, float]:
        """min Q_s, min c_s^2 and the cosmic-time fraction with c_s^2 < 0.

        Samples the dense output 16x inside every adaptive step (the c_s^2 dip is too narrow for a uniform
        grid) and weights by cosmic time: counting raw solver steps would make the fraction platform-dependent.
        """
        tau = np.append((sol.t[:-1, None] + np.diff(sol.t)[:, None] * np.arange(16) / 16.0).ravel(), sol.t[-1])
        ys = sol.sol(tau)
        st = np.array([eval_bg_pert(*ys[:3, i], ys[3, i] - N_ref, k_over_H, H_ref) for i in range(len(tau))])
        dt_dtau = 1.0 / np.sqrt(ys[2] ** 2 + H_ref * H_ref + 0.25 * np.abs(st[:, 4]))
        dt = np.gradient(tau) * dt_dtau
        return float(np.min(st[:, 0])), float(np.min(st[:, 1])), float(np.sum(dt[st[:, 1] < 0.0]) / np.sum(dt))

    # Scan 1: physical modes normalized at turnaround (k_ta / H_in) across full screening transition
    ta_norm_rows = []
    for k_ta in [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]:
        def rhs_2b(_tau, y, kt=k_ta):
            ph, v, H, N_rel, z1, p1, z2, p2 = y
            V, dV = V_and_dV(ph)
            _, cs2, b, Kh, dH = eval_bg_pert(ph, v, H, N_rel - N_ta, kt, H_in)
            dt = 1.0 / math.sqrt(H * H + H2 + 0.25 * abs(dH))
            dt_h = H_in * dt
            return [v * dt, (-3.0 * H * v - dV) * dt, dH * dt, H * dt, (p1 / b) * dt_h, (-b * cs2 * Kh * z1) * dt_h, (p2 / b) * dt_h, (-b * cs2 * Kh * z2) * dt_h]

        sol = solve_ivp(rhs_2b, (0.0, 100.0), [y0_st[0], y0_st[1], y0_st[2], y0_st[3], 1.0, 0.0, 0.0, 1.0], events=ev_out, method="DOP853", rtol=1e-9, atol=[1e-10, 1e-10 * H_in, 1e-10 * H_in, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9], max_step=0.05, dense_output=True)
        require(sol.success and len(sol.t_events[0]) == 1, f"V4 turnaround perturbation failed at k_ta={k_ta}")
        min_qs, min_cs2, frac_neg = mode_stats(sol, k_ta, H_in, N_ta)
        w_err = float(np.max(np.abs(sol.y[4] * sol.y[7] - sol.y[6] * sol.y[5] - 1.0)))
        require(w_err < 1e-6 and min_qs > 0.0, f"Ghost/Wronskian check failed at k_ta={k_ta}")
        ta_norm_rows.append(
            {
                "k_ta_over_H_in": k_ta,
                "wronskian_err": w_err,
                "min_Qs": min_qs,
                "min_cs2": min_cs2,
                "frac_time_cs2_negative": frac_neg,
                "max_abs_zeta1": float(np.max(np.abs(sol.y[4]))),
                "zeta1_end": float(sol.y[4, -1]),
            }
        )

    # Scan 2: inner s3 turnaround band (where k/H_e2 in [50..3000] exposes transient Jeans amplification)
    Vs3, _ = V_and_dV(ye_s3[0])
    xes3 = sf(0.5 * ye_s3[1] ** 2 + Vs3 + math.exp(min(max(ye_s3[2], -700.0), 5.0)) + math.exp(min(max(ye_s3[3], -700.0), 5.0)))[0]
    He2 = math.sqrt(max(xes3 * (1.0 - xes3), 0.0) / 3.0)

    def ev_s3_out(_t, y):
        return y[2] + He2

    ev_s3_out.direction = -1.0
    ev_s3_out.terminal = True
    s3_rows = []
    for k_he in [10.0, 200.0, 500.0, 1000.0, 3000.0]:
        def rhs_s3p(_tau, y, kh=k_he):
            ph, v, H, N_rel, z1, p1, z2, p2 = y
            V, dV = V_and_dV(ph)
            _, cs2, b, Kh, dH = eval_bg_pert(ph, v, H, N_rel, kh, He2)
            dt = 1.0 / math.sqrt(H * H + He2 * He2 + 0.25 * abs(dH))
            dt_h = He2 * dt
            return [v * dt, (-3.0 * H * v - dV) * dt, dH * dt, H * dt, (p1 / b) * dt_h, (-b * cs2 * Kh * z1) * dt_h, (p2 / b) * dt_h, (-b * cs2 * Kh * z2) * dt_h]

        sol = solve_ivp(rhs_s3p, (0.0, 60.0), [ye_s3[0], ye_s3[1], He2, 0.0, 1.0, 0.0, 0.0, 1.0], events=ev_s3_out, method="DOP853", rtol=1e-9, atol=[1e-10, 1e-10 * He2, 1e-10 * He2, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9], max_step=0.05, dense_output=True)
        require(sol.success and len(sol.t_events[0]) == 1, f"V4 s3 perturbation failed at k/He2={k_he}")
        min_qs, min_cs2, frac_neg = mode_stats(sol, k_he, He2, 0.0)
        w_err = float(np.max(np.abs(sol.y[4] * sol.y[7] - sol.y[6] * sol.y[5] - 1.0)))
        require(w_err < 1e-6 and min_qs > 0.0, f"Ghost/Wronskian check failed in s3 at k/He2={k_he}")
        s3_rows.append(
            {
                "k_over_He2": k_he,
                "wronskian_err": w_err,
                "min_Qs": min_qs,
                "min_cs2": min_cs2,
                "frac_time_cs2_negative": frac_neg,
                "max_abs_zeta1": float(np.max(np.abs(sol.y[4]))),
                "zeta1_end": float(sol.y[4, -1]),
            }
        )

    # Scan 3: full 2-basis transfer gain between endpoints where c_s^2 > 0.
    # zeta_1 alone (zero initial momentum) misses the growth carried by the second solution, so take the
    # largest singular value of the transfer matrix for the adiabatic amplitude sqrt(b*omega)*zeta, i.e. the
    # worst case over initial phases (= 1 for adiabatic propagation). k is in units of H_in at entry (a = 1).
    # All modes enter sub-horizon, but long ones exit super-horizon (a grows ~4 e-folds before H = 0), so
    # k/(aH) is recorded at both ends and the gain of modes with k/(aH) >= 10 at both ends is quoted separately.
    def wkb_scan(k_h: float, exit_factor: float) -> dict:
        def rhs_w(_tau, y):
            ph, v, H, N_rel, z1, p1, z2, p2 = y
            V, dV = V_and_dV(ph)
            _, cs2, b, Kh, dH = eval_bg_pert(ph, v, H, N_rel, k_h, H_in)
            dt = 1.0 / math.sqrt(H * H + H2 + 0.25 * abs(dH))
            dt_h = H_in * dt
            return [v * dt, (-3.0 * H * v - dV) * dt, dH * dt, H * dt, (p1 / b) * dt_h, (-b * cs2 * Kh * z1) * dt_h, (p2 / b) * dt_h, (-b * cs2 * Kh * z2) * dt_h]

        def ev_w(_t, y):
            return y[2] + exit_factor * H_in

        ev_w.direction = -1.0
        ev_w.terminal = True
        sol = solve_ivp(rhs_w, (0.0, 200.0), [ye_in[0], ye_in[1], H_in, 0.0, 1.0, 0.0, 0.0, 1.0], events=ev_w, method="DOP853", rtol=1e-10, atol=[1e-11, 1e-11 * H_in, 1e-11 * H_in, 1e-11, 1e-11, 1e-11, 1e-11, 1e-11], max_step=0.05)
        require(sol.success and len(sol.t_events[0]) == 1, f"V4 WKB transfer failed at k/H_in={k_h}")
        w, cs2_ends, k_over_aH = [], [], []
        for i in (0, -1):
            _, cs2, b, Kh, _ = eval_bg_pert(*sol.y[:4, i], k_h, H_in)
            require(cs2 > 0.0, f"WKB endpoint has c_s^2 <= 0 at k/H_in={k_h}")
            w.append(math.sqrt(b * math.sqrt(cs2 * Kh)))
            cs2_ends.append(float(cs2))
            k_over_aH.append(float(math.sqrt(Kh) / abs(sol.y[2, i] / H_in)))
        z1, p1, z2, p2 = sol.y[4:, -1]
        transfer = np.array([[z1 * w[1] / w[0], z2 * w[1] * w[0]], [p1 / (w[1] * w[0]), p2 * w[0] / w[1]]])
        det_err = abs(float(np.linalg.det(transfer)) - 1.0)
        require(det_err < 1e-5, f"WKB transfer determinant drift at k/H_in={k_h}: {det_err}")
        return {
            "k_over_H_in_at_entry": k_h,
            "k_over_aH_entry_exit": k_over_aH,
            "cs2_entry_exit": cs2_ends,
            "wkb_det_err": det_err,
            "wkb_amplitude_gain": float(np.linalg.norm(transfer, 2)),
        }

    gain_rows = []
    for k_h in [30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]:
        row, late = wkb_scan(k_h, 6.0), wkb_scan(k_h, 12.0)
        row["wkb_amplitude_gain_late_exit"] = late["wkb_amplitude_gain"]
        row["sub_horizon_at_both_ends"] = bool(min(row["k_over_aH_entry_exit"] + late["k_over_aH_entry_exit"]) >= 10.0)
        require(
            abs(late["wkb_amplitude_gain"] / row["wkb_amplitude_gain"] - 1.0) < 0.10,
            f"Amplitude gain depends on exit point at k/H_in={k_h}",
        )
        gain_rows.append(row)

    min_cs2_overall = min(min(r["min_cs2"] for r in ta_norm_rows), min(r["min_cs2"] for r in s3_rows))
    max_z1_overall = max(max(r["max_abs_zeta1"] for r in ta_norm_rows), max(r["max_abs_zeta1"] for r in s3_rows))
    max_gain = max(r["wkb_amplitude_gain"] for r in gain_rows)
    max_gain_sub = max(r["wkb_amplitude_gain"] for r in gain_rows if r["sub_horizon_at_both_ends"])
    require(min_cs2_overall < -10.0 and max_z1_overall < 10.0, "Unexpected V4 turnaround Jeans behavior")
    require(10.0 < max_gain < 100.0, f"Unexpected V4 turnaround amplitude gain: {max_gain}")

    return {
        "H_in_screening_transition": H_in,
        "He2_s3_entry": He2,
        "min_cs2_overall": min_cs2_overall,
        "max_abs_zeta1_overall": max_z1_overall,
        "max_wkb_amplitude_gain": max_gain,
        "max_wkb_amplitude_gain_sub_horizon": max_gain_sub,
        "full_screening_transition_modes": ta_norm_rows,
        "inner_s3_jeans_band_modes": s3_rows,
        "wkb_transfer_modes": gain_rows,
        "turnaround_jeans_note": (
            f"On the actual V4 112-order background, Q_s > 0 everywhere (zero ghosts), while c_s^2 dips transiently "
            f"to {min_cs2_overall:.2f} during the IR turnaround transition. The zero-momentum solution zeta_1 alone stays at "
            f"max|zeta_1| = {max_z1_overall:.2f}, but the full 2-basis transfer matrix amplifies the WKB-normalized amplitude by up to "
            f"{max_gain:.1f}x per turnaround ({max_gain_sub:.1f}x for modes with k/(aH) >= 10 at both ends): finite, but not O(1). "
            f"The share due to c_s^2 < 0 versus background pumping is not separated, and accumulation over many cycles is not tested. c_s^2 > 0 returns because the screening transition ends; UV k^4/k^6 operators are not included here and are "
            f"negligible at these near-Hubble scales (k << M_*)."
        ),
    }


def section4_thawing_de_and_geff_audit() -> dict:
    """Extract (w_0, w_a), audit G_eff screening, and run V4 turnaround perturbation audit."""
    de_scan = []
    for c_de in [0.5, 0.8, 1.0, 1.2, 1.4]:
        res = simulate_hbb_cycles(
            V_DE=V_DE_BENCH, c_gam_r=3e-8, f_mat=1.40e-24, P=40.0, c_de=c_de, alpha=1100.0,
            n_cycles=2, extract_w0_wa=True, E_b_ref_GeV=E_B_BENCH_GEV,
        )
        require(res["closed"], f"DE thawing scan failed at c_de={c_de}")
        c2 = res["cycles"][-1]
        w0, wa = c2["w0"], c2["wa"]
        require(w0 is not None and wa is not None, "Missing w0/wa")
        require(-1.0 < w0 < -0.85 and wa < 0.0, f"Unexpected (w0, wa) at c_de={c_de}: ({w0}, {wa})")
        de_scan.append(
            {
                "c_de": c_de,
                "N_radiation": c2["N_radiation"],
                "N_matter": c2["N_matter"],
                "N_DE": c2["N_dark_energy"],
                "w0": w0,
                "wa": wa,
                "thawing_ratio_wa_over_1plusw0": wa / (1.0 + w0),
            }
        )

    # Exact turnaround G_eff/G_N and IR screening audit
    x_DE = V_DE_BENCH
    x_today = x_DE / 0.69
    x_s = 1e-3 * x_today  # turns on strictly in the future turnaround (x < x_today)
    x_bbn = (2.20e16 / E_B_BENCH_GEV) ** 4 * 4.2e-78
    x_cmb = 4.6e-103      # z = 1100

    epochs = {}
    for name, x_val in [("BBN_1MeV", x_bbn), ("CMB_z1100", x_cmb), ("Today_z0", x_today), ("Turnaround_x0", 0.0)]:
        ratio = x_val / x_s
        screen = 2.0 * 1.0 * math.exp(-ratio) if ratio < 700.0 else 0.0
        G_eff_over_GN = (1.0 - x_val) / (1.0 + screen)
        epochs[name] = {
            "x_rho_over_rho_c": x_val,
            "IR_screening_2delta0_exp": screen,
            "G_cosmo_over_G_N_static": G_eff_over_GN,
            "deviation_from_1": abs(G_eff_over_GN - 1.0),
        }

    require(epochs["BBN_1MeV"]["IR_screening_2delta0_exp"] == 0.0, "BBN screening nonzero")
    require(epochs["Today_z0"]["IR_screening_2delta0_exp"] < 1e-300, "Today screening too large")
    require(abs(epochs["Turnaround_x0"]["G_cosmo_over_G_N_static"] - 1.0 / 3.0) < 1e-12, "Turnaround G_eff != 1/3")

    ta_audit = _run_v4_turnaround_perturbation_audit()

    return {
        "thawing_w0_wa_scan": de_scan,
        "screening_and_Geff_epochs": epochs,
        "turnaround_perturbation_audit": ta_audit,
        "turnaround_threshold_rule": (
            "UV turnaround stability c_s^2(H=0, UV) = 2*r_turn + 1 > 0 requires delta_0 > 0.5, "
            "meaning future-turnaround G_eff/G_N = 1/(1 + 2*delta_0) < 0.5 (1/3 at delta_0 = 1), "
            "while x_s = 1e-3 * x_today keeps IR screening < 1e-300 at BBN, CMB, and z = 0."
        ),
    }


def main() -> None:
    t0 = time.time()
    s1 = section1_hot_big_bang_attractor()
    c5 = s1["benchmark_5cycle_runs"][-1]
    s2 = section2_two_sided_treh_eb_window(alpha_pk=s1["benchmark_alpha_pk"])
    s3 = section3_twofield_band(T_reh_bench_GeV=c5["T_reh_GeV"])
    s4 = section4_thawing_de_and_geff_audit()
    elapsed = time.time() - t0

    eb_min, eb_max = s3["band_E_b_GeV_min_max"]
    eb_cmb_min, eb_cmb_max = s3["band_E_b_GeV_at_k_CMB_min_max"]
    payload = {
        "model_status": "standalone_hot_big_bang_lqc_cuscuton_v4_not_NVG",
        "elapsed_seconds": round(elapsed, 2),
        "section1_hot_big_bang_attractor": s1,
        "section2_two_sided_treh_eb_window": s2,
        "section3_twofield_band": s3,
        "section4_thawing_de_and_geff_audit": s4,
        "calibrated_vs_predicted": {
            "calibrated_inputs": [
                (
                    f"Bounce scale E_b in [{eb_min:.2e}, {eb_max:.2e}] GeV at numerical pivot k=0.01 "
                    f"(or [{eb_cmb_min:.2e}, {eb_cmb_max:.2e}] GeV extrapolated to derived k_CMB = 0.05 Mpc^-1) fitted to Planck A_s = 2.10e-9."
                ),
                "Kinetic-coupling slope ratio beta/c_ek adjusted to Planck n_s = 0.9649 in the 2-field ekpyrotic sector.",
                f"Dark energy scale V_DE/rho_c = {V_DE_BENCH:.2e} (consistent with E_b = {E_B_BENCH_GEV:.2e} GeV) and f_mat = 1.40e-24 adjusted to z_eq ~ 3400.",
            ],
            "genuine_predictions_and_consistency_tests": [
                "54+ e-fold Hot Big Bang (Radiation + Matter) inside a closed zero-drift 5-cycle IR-screened X > 0 limit attractor.",
                "Blue tensor tilt n_t ~ +2.17 with derived CMB-pivot r << 1e-55 (undetectable primordial B-modes at CMB scales).",
                "GHz high-frequency kination GW background with >3 decades peak-limited T_reh window (T_peak < 0.2 M_*) at E_b = 2.2e16 GeV.",
                "Canonical thawing Dark Energy (-0.99 <= w_0 <= -0.92, w_a < 0) without phantom crossing (parametrized by plateau slope c_de).",
                "Local non-Gaussianity f_NL^local in [-6.8, +0.4] inside Planck 2-sigma for A_turn <= 0.80 (and |f_NL| < 1 at c_ek = 10, A_turn = 0.80).",
            ],
        },
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== 1. 112-ORDER IR-SCREENED HOT BIG BANG CYCLIC ATTRACTOR ===")
    for c in s1["benchmark_5cycle_runs"]:
        print(
            f"  Cycle {c['cycle']}: dN={c['dN_total']:.4f} | kin={c['N_kination']:.2f}, "
            f"RAD={c['N_radiation']:.2f}, MAT={c['N_matter']:.2f} (z_eq={c['z_eq_est']:.0f}), DE={c['N_dark_energy']:.2f} | "
            f"T_reh={c['T_reh_GeV']:.2e}, T_peak={c['T_peak_GeV']:.2e} GeV | min_Psidot={c['min_Psidot_turnaround']:.2e}"
        )
    print("\n=== 1B. REHEATING STABILITY PHASE DIAGRAM ===")
    for r in s1["reheating_phase_diagram"]:
        print(
            f"  c_gam={r['c_gam_r']:.1e}: dN={r['dN_cycle3']:.2f} | RAD={r['N_rad']:.2f}, "
            f"MAT={r['N_mat']:.2f}, DE={r['N_DE']:.2f} | T_reh={r['T_reh_GeV']:.2e}, T_pk={r['T_peak_GeV']:.2e} (pk<0.2M*: {r['peak_below_0p2_Mstar']}) | {r['regime']}"
        )

    print("\n=== 2. TWO-SIDED T_reh / E_b WINDOW (BBN GW vs PEAK T_peak <= 0.2 M_*) ===")
    for r in s2["E_b_scan"]:
        print(
            f"  E_b={r['E_b_GeV']:.1e} GeV | M_*/H_b={r['M_star_over_H_b']:5.1f}x | "
            f"peak-limited=[{r['T_reh_min_BBN_GeV']:.2e}, {r['T_reh_max_peak_EFT_GeV']:.2e}] ({r['open_decades_T_reh_peak_limited']:.2f} dec) | valid={r['valid_semiclassical_eft']}"
        )

    print("\n=== 3. COVARIANT 2-FIELD (c_ek, A_turn) BAND & DELTA-N CROSS-CHECK ===")
    print(f"  Derived dN_pivot(k=0.01 -> k_CMB) = {s3['derived_dN_pivot_from_k0p01_to_kCMB']:.2f}")
    for r in s3["grid"]:
        print(
            f"  c_ek={r['c_ek']:4.1f}, A_t={r['A_turn']:.2f} | P_R={r['P_R_unit_k0p01']:.4e} "
            f"(cov/dN={r['covariant_over_deltaN_ratio']:.3f}) | "
            f"E_b={r['E_b_GeV']:.2e} (CMB:{r['E_b_GeV_at_k_CMB']:.2e}) | "
            f"M_*/H_b={r['M_star_over_H_b']:4.1f}x | f_NL={r['f_NL_local']:+7.3f}"
        )

    print("\n=== 4. THAWING DARK ENERGY & V4 TURNAROUND PERTURBATION AUDIT ===")
    for r in s4["thawing_w0_wa_scan"]:
        print(f"  c_de={r['c_de']:.2f}: N_DE={r['N_DE']:.2f} | w0={r['w0']:.4f}, wa={r['wa']:.4f}")
    ta = s4["turnaround_perturbation_audit"]
    print(f"  V4 turnaround audit: min_cs2={ta['min_cs2_overall']:.2f}, max|zeta_1|={ta['max_abs_zeta1_overall']:.2f}, max WKB gain={ta['max_wkb_amplitude_gain']:.1f}x")
    print(f"\nALL V4 CHECKS PASSED in {elapsed:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
