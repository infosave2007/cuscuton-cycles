#!/usr/bin/env python3
"""Screened LQC-cuscuton: calibrated five-branch background and conditional diagnostics.

The periodic one-field cycles and constant-slope two-field conversion are
separate models. The GW window is an analytic estimate, not a joint fit.
The scalar transfer diagnostic retains homogeneous fluids but not their
independent perturbations. No UV operators are evolved in that diagnostic.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from cuscuton_common import (
    ALPHA_SQRT,
    A_S_PLANCK,
    E_B_BENCH_GEV,
    G_STAR_REH,
    M_PL_GEV,
    M_STAR_MAX_GEV,
    RHO_DE_OBS_GEV4,
    T_REH_BENCH_GEV,
    compute_cmb_pivot_efolds,
    covariant_entropic_params,
    cuscuton_frame_norm,
    cuscuton_frame_rates,
    cuscuton_frame_to_comoving,
    invert_screened_rho_to_x,
    make_twofield_ekpyrotic,
    require,
    resolve_out_json,
    screened_gravity_ratios,
    smooth_hubble_gate,
)


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_v4_hot_big_bang.json")
RHO_DE_TARGET = RHO_DE_OBS_GEV4 / E_B_BENCH_GEV**4
OMEGA_DE_TODAY = 0.69
Z_EQ_TARGET = 3413.6
# Parameters of the potential, not measured densities. See calibrate_hbb().
V_DE_BENCH = 1.15714313e-111
F_MAT_BENCH = 2.52529848e-24
# Bounce-phase accuracy demanded one cycle after a displaced start.
RETURN_PHASE_TOL = 1e-6


# ---------------------------------------------------------------------------
# Potential & five-branch HBB solver (handles 10^-112 dynamic range)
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
    f_mat: float = F_MAT_BENCH,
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
    expansion_max_step: float = 0.5,
    capture_turnaround: bool = False,
    quanta_per_bounce: float = 0.0,
) -> dict:
    """Evolve bounce-to-bounce. closed means all events fired, not an attractor test.

    V_DE sets the potential amplitude; the screening scale is tied instead
    to the target physical density. Changing c_de generally requires refitting.
    rho_r0 is initial thermal radiation only. quanta_per_bounce transfers a
    fixed density from scalar kinetic energy to freely redshifting radiation
    at EACH bounce. The two radiation components share the background equation
    of state; thermal temperatures exclude the freely redshifting component.
    """
    if not (0 <= quanta_per_bounce < 1 and 0 <= rho_r0 < math.inf):
        raise ValueError("Invalid initial or injected radiation density")
    if capture_turnaround and not use_ir_screening:
        raise ValueError("The x=10 x_s entrance requires IR screening")
    V_and_dV = make_periodic_hbb_potential(V_DE=V_DE, P=P, V_ek=V_ek, c_de=c_de, alpha=alpha)
    H_floor = math.sqrt(V_DE / 3.0)
    c_gam_m = f_mat * c_gam_r
    d0 = delta0 if use_ir_screening else 0.0
    # rho(x0) = rho_DE,obs / Omega_DE,0 with x_s / x0 fixed.
    target_today = RHO_DE_OBS_GEV4 / E_b_ref_GeV**4 / OMEGA_DE_TODAY
    x_s = 0.0
    if use_ir_screening:
        if x_s_over_xtoday <= 0.0:
            raise ValueError("Screening requires a positive x_s/x_today")
        x_s = target_today / (1.0 / x_s_over_xtoday - 2.0 * d0 * math.expm1(-1.0 / x_s_over_xtoday))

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
            events=stop_event, max_step=0.05, dense_output=True,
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
            rhs, (0.0, 350.0), y0_log, method="DOP853", rtol=1e-9, atol=atols,
            events=stop_event, max_step=0.1, dense_output=True,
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
            events=stop_event, max_step=expansion_max_step, dense_output=True,
        )

    V0, _ = V_and_dV(phi0_shift)
    rho_bounce = 1.0 + 2.0 * d0 * x_s
    v0 = math.sqrt(2.0 * (rho_bounce - V0 - rho_r0))
    y_b = np.array([phi0_shift, v0, rho_r0, 0.0, 0.0, 0.0], dtype=float)
    nonthermal = 0.0

    def failure(sol, stage):
        return {"closed": False, "fail_stage": f"{stage}_c{cyc}", "cycles": cycles,
                "reason": "time_limit" if sol.success else "solver_failure", "message": sol.message}

    if n_cycles < 1:
        raise ValueError("At least one cycle is required")
    cycles = []
    trace = [] if record_trace else None
    rad_pref = math.pi**2 * G_STAR_REH / 30.0
    for cyc in range(1, n_cycles + 1):
        N_start = float(y_b[5])
        if quanta_per_bounce:
            if 0.5 * y_b[1]**2 <= quanta_per_bounce:
                raise ValueError("Insufficient kinetic energy for bounce radiation")
            y_b[1] = math.sqrt(y_b[1]**2 - 2 * quanta_per_bounce)
            y_b[2] += quanta_per_bounce
            nonthermal += quanta_per_bounce

        def ev_exit_b(_t, y):
            V, _ = V_and_dV(y[0])
            return 0.5 * y[1] ** 2 + V + max(y[2], 0.0) + max(y[3], 0.0) - 0.90

        ev_exit_b.direction = -1.0
        ev_exit_b.terminal = True
        s1 = integrate_bounce_branch(y_b, ev_exit_b, reheat_on=True)
        if len(s1.t_events[0]) == 0:
            return failure(s1, "bounce_exit")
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
            return failure(s2, "expansion_plateau_trap")
        ye2 = s2.y_events[0][0]

        def components(y):
            phi, v, ur, um, N = y
            V, _ = V_and_dV(phi)
            return 0.5 * v * v, V, math.exp(ur), math.exp(um), float(N)

        nodes = [components(y) for y in s2.y.T]

        def state(t):
            return components(s2.sol(t))

        def crossings(fn):
            vals = [fn(*y) for y in nodes]
            return [brentq(lambda t: fn(*state(t)), lo, hi)
                    for lo, hi, left, right in zip(s2.t, s2.t[1:], vals, vals[1:])
                    if (left < 0) != (right < 0)]

        # Integrate phase lengths between physical events, not left endpoints of solver steps.
        hot = crossings(lambda k, V, r, m, N: r + m - k - V)
        equality = crossings(lambda k, V, r, m, N: r - m)
        thaw = crossings(lambda k, V, r, m, N: k - V)
        times = sorted({0.0, *hot, *equality, *thaw, float(s2.t[-1])})
        # Strong reheating can already reach equality during the linear-density branch.
        def bounce_fraction(t):
            phi, vel, rr, rm, _, _ = s1.sol(t)
            return rr - (0.5 * vel**2 + V_and_dV(phi)[0] + rm)

        rho_reh = phi_frz = 0.0
        n_reh = N_start
        N_kin = float(ye1[5] - N_start)
        N_rad = N_mat = N_de = N_late_kin = 0.0
        if bounce_fraction(s1.t[0]) >= 0.0 or bounce_fraction(s1.t[-1]) >= 0.0:
            t_reh = (s1.t[0] if bounce_fraction(s1.t[0]) >= 0.0
                     else brentq(bounce_fraction, s1.t[0], s1.t[-1]))
            phi_frz, _, rho_reh, _, _, n_reh = s1.sol(t_reh)
            N_kin, N_rad = float(n_reh - N_start), float(ye1[5] - n_reh)
        for left, right in zip(times, times[1:]):
            k, V, r, m, _ = state((left + right) / 2)
            length = state(right)[4] - state(left)[4]
            if r + m > k + V:
                if r >= m:
                    N_rad += length
                else:
                    N_mat += length
            elif V > k:
                N_de += length
            elif N_rad > 0 or N_de > 0:
                N_late_kin += length
            else:
                N_kin += length

        max_Om_r = max(r / (k + V + r + m) for k, V, r, m, _ in nodes)
        max_Om_m = max(m / (k + V + r + m) for k, V, r, m, _ in nodes)
        reh = crossings(lambda k, V, r, m, N: r - (k + V + m))
        if reh and not rho_reh:
            rho_reh = state(reh[0])[2]
            n_reh = state(reh[0])[-1]
            phi_frz = s2.sol(reh[0])[0]

        # Refine a peak in each branch's dense output, including endpoint maxima.
        def peak(sol, logarithmic, subtract=0.0):
            def radiation(t):
                point = sol.sol(t)
                rr = math.exp(point[2]) if logarithmic else float(point[2])
                return rr - subtract * math.exp(-4 * (point[-1] - N_start))

            if subtract:
                rr = np.exp(sol.y[2]) if logarithmic else sol.y[2]
                idx = int(np.argmax(rr - subtract * np.exp(-4 * (sol.y[-1] - N_start))))
            else:
                idx = int(np.argmax(sol.y[2]))
            lo, hi = sol.t[max(0, idx - 1)], sol.t[min(idx + 1, len(sol.t) - 1)]
            opt = minimize_scalar(lambda t: -radiation(t), bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-12})
            t_peak = max((lo, hi, opt.x), key=radiation)
            return radiation(t_peak), float(sol.sol(t_peak)[-1] - N_start)

        rho_r_peak, dN_at_peak = max(peak(s1, False), peak(s2, True))
        z_eq_est = w0_val = wa_val = None
        rho_phi_today = x_today = N_today = N_eq = None
        if equality and max_Om_m > 0.5:
            tau_eq = equality[0]
            today = crossings(lambda k, V, r, m, N: k + V - OMEGA_DE_TODAY * (k + V + r + m))
            tau_0 = next((t for t in today if t > tau_eq), None)
            if tau_0 is not None:
                k, V, r, m, N0 = state(tau_0)
                rho_phi_today = float(k + V)
                x_today = screened_factors(rho_phi_today + r + m)[0]
                N_today = float(N0 - N_start)
                N_eq = float(state(tau_eq)[4] - N_start)
                z_eq_est = math.expm1(N_today - N_eq)
                if extract_w0_wa:
                    # Fit w(a)=w0+wa(1-a) with the intercept fixed at the measured w0.
                    w0_val = float((k - V) / (k + V))
                    tau_lo = brentq(lambda t: state(t)[4] - (N0 - 0.5), 0.0, tau_0)
                    samples = np.asarray([state(t) for t in np.linspace(tau_lo, tau_0, 50)])
                    da = -np.expm1(samples[:, 4] - N0)
                    w = (samples[:, 0] - samples[:, 1]) / (samples[:, 0] + samples[:, 1])
                    wa_val = float(da @ (w - w0_val) / (da @ da))

        if capture_turnaround and cyc == n_cycles:
            def entry(t):
                k, V, r, m, _ = state(t)
                return screened_factors(k + V + r + m)[0] / x_s - 10.0

            t_in = brentq(entry, 0, s2.t[-1])
            ta_data = (x_s, s2.sol(t_in), ye2)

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
            return failure(s3, "turnaround")
        ye3 = s3.y_events[0][0]

        tau_turn = brentq(lambda t: s3.sol(t)[4], 0, s3.t[-1], xtol=1e-14)
        pt, vt, urt, umt, _, N_turn = s3.sol(tau_turn)
        kt = 0.5 * vt**2
        residual_ta = abs(kt + V_and_dV(pt)[0] + math.exp(urt) + math.exp(umt)) / kt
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
            return failure(s4, "contraction")
        ye4 = s4.y_events[0][0]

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
            return failure(s5, "bounce_entry")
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
                "N_expansion": float(N_turn - N_start),
                "N_expansion_after_s2": float(N_turn - ye2[4]),
                "N_contraction": float(ye5[5] - N_turn),
                "N_kination": float(N_kin),
                "N_late_kinetic": float(N_late_kin),
                "N_radiation": float(N_rad),
                "N_matter": float(N_mat),
                "N_HBB_rad_plus_mat": float(N_rad + N_mat),
                "N_dark_energy": float(N_de),
                "max_Omega_r": float(max_Om_r),
                "max_Omega_m": float(max_Om_m),
                "z_eq_est": z_eq_est,
                "N_equality": N_eq,
                "N_today": N_today,
                "rho_phi_today": rho_phi_today,
                "x_today": x_today,
                "x_s": x_s,
                "turnaround_constraint_error": float(residual_ta),
                "rho_r_peak": float(rho_r_peak),
                "dN_at_rho_r_peak": float(dN_at_peak),
                "rho_reh": float(rho_reh),
                "T_reh_GeV": float(T_reh_GeV),
                "T_peak_GeV": float(T_peak_GeV),
                "phi_freeze_mod_P": float(phi_frz % P),
                "phi_bounce_mod_P": float(ye5[0] % P),
                "phidot_bounce": float(ye5[1]),
                "rho_r_bounce": float(ye5[2]),
                "rho_m_bounce": float(ye5[3]),
                "min_Psidot_turnaround": float(min_psidot_ta),
                "bounce_exit_H_rel_err": float(err_b1),
                "turnaround_H_rel_err": float(err_ta),
                "bounce_entry_rho_err": float(err_b2),
                "w0": w0_val,
                "wa": wa_val,
            }
        )
        if quanta_per_bounce:
            # Locate the thermal peak anew: the total radiation peaks at a different time.
            hot_peak = max(peak(s1, False, nonthermal), peak(s2, True, nonthermal))[0]
            hot_reh = rho_reh - nonthermal * math.exp(-4 * (n_reh - N_start))
            cycles[-1].update(
                T_peak_thermal_GeV=float(E_b_ref_GeV * (max(hot_peak, 0.0) / rad_pref)**0.25),
                T_reh_thermal_GeV=float(E_b_ref_GeV * (max(hot_reh, 0.0) / rad_pref)**0.25),
            )
            nonthermal *= math.exp(-4 * dN_tot)
        if trace is not None:
            for sol, log_fluids in ((s1, False), (s2, True), (s3, True), (s4, True), (s5, False)):
                for point in sol.y.T:
                    ph, vel, rr, rm, *_, N = point
                    if log_fluids:
                        rr, rm = math.exp(rr), math.exp(rm)
                    V = V_and_dV(ph)[0]
                    k = 0.5 * vel**2
                    rt = max(k + V + rr + rm, 1e-300)
                    trace.append((cyc, float(N), rt, rr, rm, k, V, k/rt, rr/rt, rm/rt, (k+V)/rt))
        y_b = ye5.copy()

    out = {"closed": True, "cycles": cycles}
    if capture_turnaround:
        out["turnaround_entry"] = ta_data
    if trace is not None:
        out["trace"] = trace
    return out


class NoDarkEnergyToday(RuntimeError):
    """The trajectory has no post-equality crossing of the target DE fraction."""


def calibrate_hbb(c_de: float = 1.3, c_gam_r: float = 3e-8,
                  guess: tuple[float, float] = (V_DE_BENCH, F_MAT_BENCH), *,
                  E_b_ref_GeV: float = E_B_BENCH_GEV, quanta_per_bounce: float = 0.0,
                  x_s_over_xtoday: float = 1e-3) -> tuple[float, float, dict]:
    """Match absolute DE density and equality on cycle 2, not just the DE fraction.

    At fixed radiation injection, matter dilution gives 1+z_eq proportional
    to f_mat^(4/3) rho_today^(-1/3). Use that scaling to propose updates
    and check both targets on a freshly integrated trajectory.
    """
    label = f"c_de={c_de}, c_gam_r={c_gam_r}"
    amplitude, branching = guess
    for _ in range(12):
        run = simulate_hbb_cycles(V_DE=amplitude, f_mat=branching, c_de=c_de, c_gam_r=c_gam_r,
                                  E_b_ref_GeV=E_b_ref_GeV, quanta_per_bounce=quanta_per_bounce,
                                  x_s_over_xtoday=x_s_over_xtoday, n_cycles=2, extract_w0_wa=True)
        require(run["closed"], f"Calibration failed at {label}: {run}")
        last = run["cycles"][-1]
        if last["rho_phi_today"] is None:
            raise NoDarkEnergyToday(f"No matter/DE transition at {label}")
        density = last["rho_phi_today"] / (RHO_DE_OBS_GEV4 / E_b_ref_GeV**4)
        redshift = (1 + last["z_eq_est"]) / (1 + Z_EQ_TARGET)
        if max(abs(density - 1), abs(redshift - 1)) < 1e-6:
            return amplitude, branching, last
        amplitude /= density
        branching /= redshift**0.75 * density**0.25
    raise RuntimeError(f"Calibration did not converge at {label}")


def check_return_map(cycle: dict, reference: dict) -> None:
    """Compare all homogeneous state variables at H=0 modulo P and the scale of a."""
    require(abs(cycle["dN_total"] - reference["dN_total"]) < 1e-3, "Net expansion did not converge")
    require(abs(cycle["phi_bounce_mod_P"] - reference["phi_bounce_mod_P"]) < 1e-4,
            "Bounce phase did not converge")
    for key in ("phidot_bounce", "rho_r_bounce", "rho_m_bounce"):
        require(cycle[key] > 0 and math.isclose(cycle[key], reference[key], rel_tol=1e-5),
                f"Return map mismatch for {key}: {cycle[key]} vs {reference[key]}")


def local_return_map_test(reference: dict) -> dict:
    """Displace the periodic bounce state and measure what survives.

    On the constraint with phidot > 0 the free data are phase and fluids.
    The surviving phase error is at integrator accuracy and does not grow with
    the shift, so only an upper bound on the contraction is reported. Each run
    gives lambda |shift| <= error + noise; the noise is bounded by the largest
    error of all runs, and the largest shift gives the tightest bound. The ratio
    error/|shift| of a single small shift is noise, not a contraction factor.
    All three numbers are integrator noise and differ between platforms.
    Matter at H=0 is not displaced.
    """
    phase = reference["phi_bounce_mod_P"]
    rows = []
    for d_phi, rho_r0 in [(-0.3, 0.0), (-0.1, 0.0), (-0.01, 0.0), (0.01, 0.0), (0.1, 0.0), (0.3, 0.0), (0.0, 1e-6)]:
        run = simulate_hbb_cycles(n_cycles=2, phi0_shift=phase + d_phi, rho_r0=rho_r0)
        require(run["closed"], f"Local return failed at {(d_phi, rho_r0)}: {run}")
        first, second = run["cycles"]
        error = abs(first["phi_bounce_mod_P"] - phase)
        require(error < RETURN_PHASE_TOL, f"Phase displacement survived at {(d_phi, rho_r0)}: {error}")
        check_return_map(second, reference)
        row = {"delta_phi": d_phi, "rho_r0": rho_r0, "dN_cycle1": first["dN_total"], "phase_error_after_one_cycle": error}
        if d_phi:
            row["error_over_shift"] = error / abs(d_phi)
        rows.append(row)
    noise = max(r["phase_error_after_one_cycle"] for r in rows)
    shifted = [r for r in rows if r["delta_phi"]]
    bound = min((r["phase_error_after_one_cycle"] + noise) / abs(r["delta_phi"]) for r in shifted)
    largest = max(shifted, key=lambda r: abs(r["delta_phi"]))
    small = min(shifted, key=lambda r: abs(r["delta_phi"]))
    # The errors do not scale with the shift: noise, not a contraction.
    require(small["phase_error_after_one_cycle"] > 0.1 * largest["phase_error_after_one_cycle"], f"Phase error scales: {rows}")
    return {
        "phase_tolerance": RETURN_PHASE_TOL,
        "phase_noise_max": noise,
        "phase_contraction_factor_upper_bound": bound,
        "runs": rows,
        "scope": "Sampled displacements of one homogeneous cycle with phidot > 0; not a proof or a perturbation test.",
    }


def section1_hot_big_bang_attractor() -> dict:
    """Verify calibrated events, sampled initial conditions and reheating regimes."""
    bench = simulate_hbb_cycles(extract_w0_wa=True)
    require(bench["closed"] and len(bench["cycles"]) == 5, f"Benchmark failed: {bench}")
    c2, c5 = bench["cycles"][1], bench["cycles"][4]
    require(c5["N_radiation"] > 42.0, f"Too few radiation e-folds: {c5['N_radiation']}")
    require(7.0 <= c5["N_matter"] <= 9.0, f"Matter e-folds off z_eq~3400 window: {c5['N_matter']}")
    require(c5["N_HBB_rad_plus_mat"] > 53.0, f"HBB < 53: {c5['N_HBB_rad_plus_mat']}")
    require(3300.0 <= c5["z_eq_est"] <= 3500.0, f"z_eq off Planck target ~3400: {c5['z_eq_est']}")
    require(c5["max_Omega_r"] > 0.999 and c5["max_Omega_m"] > 0.99, "Incomplete rad/mat domination")
    require(c5["T_peak_GeV"] < 0.2 * M_STAR_MAX_GEV, f"Peak temp exceeded 0.2*M_*: {c5['T_peak_GeV']}")
    require(abs(c5["T_reh_GeV"] / T_REH_BENCH_GEV - 1) < 1e-5, "Update the V2/V3 thermal anchor")
    for cycle in bench["cycles"][1:]:
        require(abs(cycle["rho_phi_today"] / RHO_DE_TARGET - 1) < 1e-6, "DE calibration drift")
        require(abs(cycle["x_today"] / cycle["x_s"] - 1000) < 0.01, "Screening scale drift")
        require(abs(cycle["z_eq_est"] - Z_EQ_TARGET) < 0.01, "Equality calibration drift")
        require(cycle["turnaround_constraint_error"] < 1e-5, "Off-constraint at H=0")
        check_return_map(cycle, c2)
    min_psidot_all = min(c["min_Psidot_turnaround"] for c in bench["cycles"])
    require(min_psidot_all > 1e-120, f"Turnaround X>0 screening violated: min_Psidot={min_psidot_all}")
    max_b_err = max(max(c["bounce_exit_H_rel_err"], c["bounce_entry_rho_err"]) for c in bench["cycles"])
    max_ta_err = max(c["turnaround_H_rel_err"] for c in bench["cycles"])
    require(max_b_err < 1e-9 and max_ta_err < 1e-5, f"Constraint error too high: {max_b_err}, {max_ta_err}")

    # Wide-shift initial-condition attractor check (phi0 in [-10, +10] + nonzero rho_r0)
    attractor_runs = []
    for phi0_s, rr0 in [(-10.0, 0.0), (-1.31, 0.0), (-0.4, 0.0), (0.0, 0.0), (+0.4, 0.0), (+10.0, 0.0), (0.0, 1e-4)]:
        run = simulate_hbb_cycles(n_cycles=3, phi0_shift=phi0_s, rho_r0=rr0)
        require(run["closed"] and len(run["cycles"]) == 3, f"Attractor run failed at ({phi0_s}, {rr0})")
        dNs = [round(c["dN_total"], 4) for c in run["cycles"]]
        third = run["cycles"][-1]
        check_return_map(third, c2)
        attractor_runs.append(
            {
                "phi0_shift": phi0_s,
                "rho_r0": rr0,
                "dN_cycles_1_to_3": dNs,
                "phi_bounce3_mod_P": third["phi_bounce_mod_P"],
                "phidot_bounce3": third["phidot_bounce"],
                "rho_r_bounce3": third["rho_r_bounce"],
                "rho_m_bounce3": third["rho_m_bounce"],
            }
        )

    # The same test over one full field period (the other starts are above).
    period_runs = []
    for phi0_s in [-17.5, -15.0, -12.5, -7.5, -5.0, -2.5, 2.5, 5.0, 7.5, 12.5, 15.0, 17.5, 20.0]:
        run = simulate_hbb_cycles(n_cycles=3, phi0_shift=phi0_s)
        require(run["closed"], f"Period scan failed at phi0={phi0_s}: {run}")
        check_return_map(run["cycles"][-1], c2)
        period_runs.append({"phi0_shift": phi0_s, "dN_cycles_1_to_3": [c["dN_total"] for c in run["cycles"]]})
    contraction = local_return_map_test(c2)

    # 10-order Reheating Stability Phase Diagram (including T_peak vs M_* audit)
    phase_scan = []
    for c_g in [4e-12, 1e-10, 1e-8, 3e-8, 7e-8, 8e-8, 9e-8, 1e-6, 1e-4, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 2.0]:
        res = simulate_hbb_cycles(c_gam_r=c_g, n_cycles=3)
        require(res["closed"], f"Phase scan failed at c_gam_r={c_g}: {res}")
        last = res["cycles"][-1]
        regime = (
            "HBB_eras_present"
            if (last["N_matter"] > 5.0 and last["N_dark_energy"] > 1.0)
            else "incomplete_HBB"
        )
        phase_scan.append(
            {
                "c_gam_r": c_g,
                "dN_cycle3": last["dN_total"],
                "N_kin": last["N_kination"],
                "z_eq_est": last["z_eq_est"],
                "rho_phi_today": last["rho_phi_today"],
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

    by_coupling = {row["c_gam_r"]: row for row in phase_scan}
    require(by_coupling[8e-8]["peak_below_0p2_Mstar"], "Peak ceiling crossed too early")
    require(not by_coupling[9e-8]["peak_below_0p2_Mstar"], "Peak ceiling crossed too late")
    require(by_coupling[3e-2]["regime"] == "HBB_eras_present", "Missing plateau")
    require(by_coupling[1e-1]["regime"] == "incomplete_HBB", "Expected quenched reheating")
    alpha_pk = c5["rho_r_peak"] / (c5["rho_reh"] ** (1.0 / 3.0))
    return {
        "benchmark_E_b_GeV": E_B_BENCH_GEV,
        "benchmark_V_DE_over_rho_c": V_DE_BENCH,
        "benchmark_f_mat": F_MAT_BENCH,
        "target_rho_DE_over_rho_c": RHO_DE_TARGET,
        "benchmark_alpha_pk": alpha_pk,
        "benchmark_5cycle_runs": bench["cycles"],
        "attractor_convergence_runs": attractor_runs,
        "period_coverage_runs": period_runs,
        "local_return_map": contraction,
        "reheating_phase_diagram": phase_scan,
        "min_Psidot_turnaround_all_cycles": min_psidot_all,
        "max_bounce_H_or_rho_err": max_b_err,
        "max_turnaround_H_err": max_ta_err,
    }


def gw_energy_estimate(H_b: float, H_reh: float, slope: float = 3.0) -> tuple[float, float]:
    """Return (peak, integral) in h² units for a *postulated* broken power law.

    For f_reh < f < f_b assume Omega ~ f^slope, below f_reh ~ f^2,
    with a sharp upper cutoff at f_b. Integrate down to zero (conservative
    extension past the BBN horizon). No transfer from V2 is assumed here.
    """
    if not 0 < H_reh <= H_b or slope <= 0:
        raise ValueError("Invalid kination scales or slope")
    # Phenomenological normalization and relativistic-species dilution factor.
    at_reh = (4.18e-5 / 24.0) * 0.39 * (2.0 / math.pi**2) * (H_b / M_PL_GEV)**2
    log_span = (2.0 / 3.0) * math.log(H_b / H_reh)
    peak = at_reh * math.exp(log_span)
    area = peak * (-math.expm1(-slope * log_span) / slope
                   + 0.5 * math.exp(-slope * log_span))
    return peak, area


def section2_two_sided_treh_eb_window(alpha_pk: float) -> dict:
    """Conditional temperature inequalities, not a fit or a scan of complete cycles."""
    g_star = G_STAR_REH
    g_s0 = 3.91
    T0_GeV = 2.348e-13
    hbar_GeV_s = 6.582119569e-25

    E_b_max_Hb_eq_Mstar = math.sqrt(math.sqrt(12.0) * M_PL_GEV * M_STAR_MAX_GEV)
    E_b_max_10x = math.sqrt(math.sqrt(12.0) * M_PL_GEV * (0.1 * M_STAR_MAX_GEV))
    c_H = math.sqrt(math.pi ** 2 * g_star / 90.0)
    c_k = (math.pi ** 2 * g_star / 30.0) ** 0.25
    T_eft_lim = 0.2 * M_STAR_MAX_GEV
    bbn_int_cap = 5.6e-6 * 0.3  # Delta N_eff < 0.3

    rows = []
    for E_b in [5e15, 1e16, 2.2e16, 3.2e16, 5e16, 1e17]:
        H_b = E_b ** 2 / (math.sqrt(12.0) * M_PL_GEV)
        T_max_delayed = min(T_eft_lim, E_b / c_k)
        # Strict instantaneous-thermalization peak bound: rho_r_peak = alpha_pk * rho_reh^(1/3) <= (T_eft_lim*c_k/E_b)^4
        T_max_peak_limited = min(T_max_delayed, (T_eft_lim ** 3) * (c_k ** 2) / ((E_b ** 2) * (alpha_pk ** 0.75)))
        def lower_bound(slope):
            def excess(logT):
                H_r = c_H * math.exp(2 * logT) / M_PL_GEV
                return gw_energy_estimate(H_b, H_r, slope)[1] / bbn_int_cap - 1.0

            upper = math.log(math.sqrt(H_b * M_PL_GEV / c_H)) - 1e-10
            return math.exp(brentq(excess, 0.0, upper))

        T_min_bbn = lower_bound(3.0)
        ref_pts = {}
        for T_ref in [T_REH_BENCH_GEV, 1e12]:
            H_reh = c_H * T_ref ** 2 / M_PL_GEV
            dN_kin = (1.0 / 3.0) * math.log(H_b / H_reh)
            Om_gw_h2, area = gw_energy_estimate(H_b, H_reh)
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
                "T_reh_GeV": T_ref,
                "Omega_GW_0_h2_peak": Om_gw_h2,
                "integrated_Omega_GW_h2": area,
                "peak_freq_Hz": f_b_Hz,
            }

        rows.append(
            {
                "E_b_GeV": E_b,
                "H_b_GeV": H_b,
                "M_star_over_H_b": M_STAR_MAX_GEV / H_b,
                "T_reh_min_BBN_GeV": T_min_bbn,
                "T_reh_min_BBN_slope1_GeV": lower_bound(1.0),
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

    require(all(row["T_reh_min_BBN_slope1_GeV"] > row["T_reh_min_BBN_GeV"] for row in rows),
            "Flatter high-frequency branch should increase the BBN integral at fixed peak")
    require(not rows[5]["valid_semiclassical_eft"], "E_b=1e17 should violate H_b < M_*")

    return {
        "M_star_max_pulsar_GeV": M_STAR_MAX_GEV,
        "alpha_pk_used": alpha_pk,
        "assumptions": "Fixed peak scaling from one cycle; broken GW power law (2,3), sharp high cutoff; not a joint HBB fit.",
        "BBN_integral_cap_h2": bbn_int_cap,
        "E_b_max_for_Hb_lt_Mstar_GeV": E_b_max_Hb_eq_Mstar,
        "E_b_safe_10x_hierarchy_GeV": E_b_max_10x,
        "E_b_scan": rows,
    }


def check_reheating_samples(background: dict, estimates: dict) -> dict:
    """Intersect sampled cycle and temperature tests without inferring a continuous band."""
    bounds = next(row for row in estimates["E_b_scan"] if row["E_b_GeV"] == background["benchmark_E_b_GeV"])
    accepted = []
    for row in background["reheating_phase_diagram"]:
        rho, z = row["rho_phi_today"], row["z_eq_est"]
        row["matches_calibration"] = (
            rho is not None and z is not None
            and abs(rho / RHO_DE_TARGET - 1) < 1e-6
            and abs(z - Z_EQ_TARGET) < 0.01
        )
        row["in_conditional_temperature_window"] = (
            bounds["valid_semiclassical_eft"]
            and bounds["T_reh_min_BBN_GeV"] < row["T_reh_GeV"] < bounds["T_reh_max_peak_EFT_GeV"]
        )
        if (row["matches_calibration"] and row["in_conditional_temperature_window"]
                and row["peak_below_0p2_Mstar"] and row["regime"] == "HBB_eras_present"):
            accepted.append(row["c_gam_r"])
    return {
        "criteria": "Fixed benchmark inputs; HBB eras, density (relative 1e-6), equality (absolute 0.01), "
                    "measured peak and conditional slope-3 temperature window.",
        "sampled_c_gam_r_passing": accepted,
    }


def refit_reheating_scan(estimates: dict) -> dict:
    """Refit density and equality at each coupling, then apply the same temperature tests.

    Unlike the fixed-input scan, every calibrated row describes a cycle with
    the target density and equality. Each fit starts from its neighbour.
    """
    bounds = next(row for row in estimates["E_b_scan"] if row["E_b_GeV"] == E_B_BENCH_GEV)
    rows = []

    def test(c_gam_r, guess):
        amplitude, branching, c2 = calibrate_hbb(c_gam_r=c_gam_r, guess=guess)
        checks = {
            "eras_present": c2["N_matter"] > 5.0 and c2["N_dark_energy"] > 1.0,
            "peak_below_0p2_Mstar": c2["T_peak_GeV"] < 0.2 * M_STAR_MAX_GEV,
            "above_GW_bound_slope3": c2["T_reh_GeV"] > bounds["T_reh_min_BBN_GeV"],
            "above_GW_bound_slope1": c2["T_reh_GeV"] > bounds["T_reh_min_BBN_slope1_GeV"],
        }
        rows.append({
            "c_gam_r": c_gam_r, "V_DE_over_rho_c": amplitude, "f_mat": branching,
            "rho_phi_today": c2["rho_phi_today"], "z_eq_est": c2["z_eq_est"],
            "dN_total": c2["dN_total"], "N_radiation": c2["N_radiation"],
            "N_matter": c2["N_matter"], "N_DE": c2["N_dark_energy"],
            "T_reh_GeV": c2["T_reh_GeV"], "T_peak_GeV": c2["T_peak_GeV"],
            "w0": c2["w0"], "wa": c2["wa"],
            "phi_freeze_mod_P": c2["phi_freeze_mod_P"], **checks, "passes": all(checks.values()),
        })
        return amplitude, branching

    start = test(3e-8, (V_DE_BENCH, F_MAT_BENCH))
    guess = start
    for c_gam_r in (1e-8, 3e-9, 1e-9, 3e-10, 1e-10, 3e-11):
        guess = test(c_gam_r, guess)
    guess = start
    for c_gam_r in (7e-8, 8e-8, 9e-8, 1e-6):
        guess = test(c_gam_r, guess)
    rows.sort(key=lambda row: row["c_gam_r"])

    # At weaker coupling the field freezes far past the potential crest. No amplitude in
    # this range gives a matter era followed by Omega_phi = 0.69.
    weak, amplitudes = 1e-11, [1e-112, 1e-110, 1e-108, 1e-106, 1e-104]
    for amplitude in amplitudes:
        run = simulate_hbb_cycles(V_DE=amplitude, f_mat=rows[0]["f_mat"], c_gam_r=weak, n_cycles=2)
        require(run["closed"], f"Weak-coupling probe failed at V_DE={amplitude}: {run}")
        require(run["cycles"][-1]["rho_phi_today"] is None, f"Unexpected DE era at c_gam_r={weak}")
    accepted = [row["c_gam_r"] for row in rows if row["passes"]]
    return {
        "criteria": "Refitted V_DE and f_mat at fixed E_b, c_de and x_s/x_today; HBB eras, measured peak "
                    "below 0.2 M_*, T_reh above the conditional GW bounds for slopes 3 and 1. "
                    "w0 and wa are reported, not filtered.",
        "rows": rows,
        "sampled_c_gam_r_passing": accepted,
        "T_reh_range_passing_GeV": [min(r["T_reh_GeV"] for r in rows if r["passes"]),
                                    max(r["T_reh_GeV"] for r in rows if r["passes"])],
        "no_DE_era_probe": {"c_gam_r": weak, "f_mat": rows[0]["f_mat"], "V_DE_over_rho_c": amplitudes},
    }


def section3_twofield_band(T_reh_bench_GeV: float) -> dict:
    """Map covariant linear P_R(k=0.01) + nonlinear delta-N f_NL^local across (c_ek, A_turn)."""
    k_pivot = 0.01
    def solve_point(c_ek: float, A_turn: float) -> dict:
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

        # The scale factor was set to one at t_init, not at the bounce.
        t_b = brentq(lambda t: sol_bg.sol(t)[5], t_init, t_end)
        a_b = math.exp(sol_bg.sol(t_b)[0])
        piv = compute_cmb_pivot_efolds(E_B_BENCH_GEV, T_reh_bench_GeV, k_pivot, a_b=a_b)

        # One-way, large-scale curvature source as in V2 (not all metric gradients).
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

        # Separate-universe finite differences on a fixed final-density slice.
        def run_traj(sig0: float) -> float:
            v_s = W_all(phi_init, sig0)[0]
            phid0 = -math.sqrt(2.0 * (rho_init - float(v_s)))
            s_traj = solve_ivp(
                rhs_bg, (t_init, 500.0), [0.0, phi_init, phid0, sig0, 0.0, q_init],
                events=ev_post, method="DOP853", rtol=1e-13, atol=1e-15,
            )
            require(s_traj.success and len(s_traj.t_events[0]) == 1, "delta-N trajectory failed")
            return float(s_traj.y[0, -1])

        N0 = run_traj(0.0)

        def eval_fnl(ds: float) -> tuple[float, float]:
            Np = run_traj(+ds)
            Nm = run_traj(-ds)
            N_s = (Np - Nm) / (2.0 * ds)
            N_ss = (Np - 2.0 * N0 + Nm) / (ds * ds)
            return float(N_s), float((5.0 / 6.0) * N_ss / (N_s ** 2))

        # Very small steps lose precision in the second difference for weak turns.
        # Compare both resolutions everywhere, then remove the leading O(ds²) term.
        n_coarse, f_coarse = eval_fnl(5e-4)
        n_fine, f_fine = eval_fnl(2.5e-4)
        conv_diff = abs(f_coarse - f_fine)
        require(conv_diff < 1e-2, f"delta-N step drift at {(c_ek, A_turn)}: {conv_diff}")
        N_s = (4 * n_fine - n_coarse) / 3
        fNL = (4 * f_fine - f_coarse) / 3

        P_R_deltaN = float((k_pivot ** 3 / (2.0 * math.pi ** 2)) * (abs(N_s) * ds_pre) ** 2)
        cov_over_deltaN = P_R_unit / P_R_deltaN
        require(
            0.85 <= cov_over_deltaN <= 1.05,
            f"Covariant linear vs delta-N mismatch at ({c_ek}, {A_turn}): ratio={cov_over_deltaN}",
        )

        # Scalar continuation only. No tensor normalization is inferred on this grid.
        P_R_cmb = P_R_unit * math.exp((1.0 - 0.965) * piv["dN_pivot"])
        E_b_cmb = M_PL_GEV * (A_S_PLANCK / P_R_cmb)**0.25
        H_b_cmb = E_b_cmb**2 / (math.sqrt(12.0) * M_PL_GEV)

        return {
            "c_ek": c_ek,
            "A_turn": A_turn,
            "P_R_unit_k0p01": P_R_unit,
            "P_R_deltaN_k0p01": P_R_deltaN,
            "covariant_over_deltaN_ratio": cov_over_deltaN,
            "E_b_GeV": E_b_GeV,
            "H_b_GeV": H_b_GeV,
            "M_star_over_H_b": M_STAR_MAX_GEV / H_b_GeV,
            "a_b": a_b,
            "dN_pivot": piv["dN_pivot"],
            "E_b_GeV_at_k_CMB": E_b_cmb,
            "M_star_over_H_b_at_k_CMB": M_STAR_MAX_GEV / H_b_cmb,
            "deltaN_N_s": N_s,
            "f_NL_local": fNL,
            "within_Planck_1sigma": abs(fNL - (-0.9)) <= 5.1,
            "within_Planck_2sigma": abs(fNL + 0.9) <= 10.2,
            "step_convergence_diff": conv_diff,
        }

    scan = []
    for c_ek in [6.0, 8.0, 10.0, 12.0]:
        for A_turn in [0.40, 0.80, 1.20]:
            scan.append(solve_point(c_ek, A_turn))

    bench = [r for r in scan if r["c_ek"] == 6.0 and r["A_turn"] == 0.80][0]
    require(abs(bench["P_R_unit_k0p01"] - 0.03755) / 0.03755 < 1e-2, "Benchmark P_R mismatch")
    require(abs(bench["f_NL_local"] - (-4.3011)) < 0.01, "Benchmark f_NL mismatch")
    require(bench["step_convergence_diff"] < 1e-4, "delta-N step convergence failed")

    sweet = [r for r in scan if r["c_ek"] == 10.0 and r["A_turn"] == 0.80][0]
    require(sweet["M_star_over_H_b"] > 7.0 and sweet["M_star_over_H_b_at_k_CMB"] > 15.0, "Sweet spot EFT margin low")
    require(abs(sweet["f_NL_local"]) < 1.0, "Sweet spot |f_NL| >= 1")

    E_bs = [r["E_b_GeV"] for r in scan if r["within_Planck_2sigma"]]
    E_bs_cmb = [r["E_b_GeV_at_k_CMB"] for r in scan if r["within_Planck_2sigma"]]
    f_values = [r["f_NL_local"] for r in scan if r["A_turn"] <= 0.8]
    return {
        "pivot_assumptions": "Analytic thermal history at benchmark E_b and T_reh; n_s=0.965 assumed across grid.",
        "benchmark_dN_pivot": bench["dN_pivot"],
        "f_NL_range_sampled_A_le_0p80": [min(f_values), max(f_values)],
        "energy_band_filter": "abs(f_NL + 0.9) <= 2 * 5.1",
        "band_E_b_GeV_min_max": [min(E_bs), max(E_bs)],
        "band_E_b_GeV_at_k_CMB_min_max": [min(E_bs_cmb), max(E_bs_cmb)],
        "grid": scan,
    }


def _run_v4_turnaround_perturbation_audit() -> dict:
    """Two scalar basis solutions on the same homogeneous fluid background as cycle 2.

    Use H_ref units to avoid underflow. The radiation and matter densities
    are conserved in this low-H interval (the heating rate is negligible).
    Their independent perturbations are NOT in this scalar diagnostic.
    """
    run = simulate_hbb_cycles(n_cycles=2, capture_turnaround=True)
    require(run["closed"], "Could not recover cycle 2 turnaround")
    x_s, outer, inner = run["turnaround_entry"]
    potential = make_periodic_hbb_potential()

    def background(entry):
        phi, vel, ur, um, _ = entry
        rho = 0.5 * vel**2 + potential(phi)[0] + math.exp(ur) + math.exp(um)
        x0 = invert_screened_rho_to_x(rho, 1.0, x_s)
        scale = x0 * (1.0 - x0) / 3.0
        href = math.sqrt(scale)
        y_in = [phi, vel / href, 1.0, 0.0]

        def coefficients(y, k):
            ph, v, h, n = y[:4]
            V, grad = potential(ph)
            V, grad = V / scale, grad / scale
            r = math.exp(ur - 4.0 * n) / scale
            m = math.exp(um - 3.0 * n) / scale
            Y = 0.5 * v * v
            total = Y + V + r + m
            x = invert_screened_rho_to_x(total * scale, 1.0, x_s)
            e = math.exp(-x / x_s)
            dr = 1.0 + 2.0 * e
            enthalpy_half = Y + 2.0 * r / 3.0 + 0.5 * m
            dh = -enthalpy_half * (1.0 - 2.0 * x) / dr
            A = h * h
            dt = 1.0 / math.sqrt(A + 1.0 + 0.25 * abs(dh))
            rhs = (v * dt, (-3.0 * h * v - grad) * dt, dh * dt, h * dt)
            if k is None:
                return rhs

            # H times derivatives in H_ref units. Keep the fluid terms in Hdot and Hddot.
            HYdot = -6.0 * A * Y - h * v * grad
            HEdot = HYdot - A * (8.0 * r / 3.0 + 1.5 * m)
            Hxdot = -6.0 * A * enthalpy_half * scale / dr
            Hdrdot = -2.0 * e * (Hxdot / x_s)
            HHddot = (-HEdot * (1.0 - 2.0 * x) + 2.0 * enthalpy_half * Hxdot - dh * Hdrdot) / dr
            a = math.exp(n)
            K = (k / a)**2
            Q = Y * (K + 3.0 * Y) / (A * K + Y * (3.0 * A + dh + Y))
            num = (
                A * K**2
                + (-6 * A * dh - HHddot - (dh / Y) * HYdot - 2 * HYdot
                   + 2 * dh**2 + 3 * dh * Y + Y**2) * K
                - Y * (12 * A * dh + 3 * A * Y + 3 * HHddot + 3 * HYdot
                       - 2 * dh**2 - dh * Y + Y**2)
            )
            den = A * K**2 + Y * (6 * A + dh + Y) * K + 3 * Y**2 * (3 * A + dh + Y)
            # Use rho(x(H)) to measure the residual even if total dips below zero.
            x_h = 3.0 * A * scale  # x < 1e-111 here; O(x²) is below roundoff
            rho_h = x_h - 2.0 * x_s * math.expm1(-x_h / x_s)
            residual = abs(total - rho_h / scale) / (Y + abs(V) + r + m)
            return rhs, dt, Q, num / den, a**3 * Q, K, residual

        return href, y_in, coefficients

    def event(exit_h, terminal=True):
        def hit(_tau, y):
            return y[2] - exit_h
        hit.direction = -1
        hit.terminal = terminal
        return hit

    H_in, y_outer, bg_outer = background(outer)
    He2, y_inner, bg_inner = background(inner)
    ref = solve_ivp(lambda t, y: bg_outer(y, None), (0, 200), y_outer,
                    method="DOP853", events=event(0), max_step=0.05, rtol=1e-11, atol=1e-13)
    require(ref.success and ref.status == 1, "Missing turnaround at H=0")
    N_ta = float(ref.y[3, -1])

    def integrate(bg, y0, k, *, transfer=False):
        def rhs(_tau, y):
            deriv, dt, _, cs2, b, K, _ = bg(y, k)
            z1, p1, z2, p2 = y[4:]
            return (*deriv, dt * p1 / b, -dt * b * cs2 * K * z1,
                    dt * p2 / b, -dt * b * cs2 * K * z2)

        events = (event(-6, False), event(-12)) if transfer else event(-1)
        sol = solve_ivp(rhs, (0, 200), [*y0, 1.0, 0.0, 0.0, 1.0], events=events,
                        method="DOP853", rtol=1e-10, atol=1e-12, max_step=0.05,
                        dense_output=not transfer)
        require(sol.success and sol.status == 1, f"Mode integration failed at k={k}")
        return sol

    def mode_stats(bg, y0, k):
        sol = integrate(bg, y0, k)
        # Resolve narrow dips inside each adaptive step; integrate in cosmic time.
        tau = np.append((sol.t[:-1, None] + np.diff(sol.t)[:, None] * np.arange(8) / 8).ravel(), sol.t[-1])
        ys = sol.sol(tau)
        dt, qs, cs2, _, _, residual = np.array([bg(y, k)[1:] for y in ys.T]).T
        weights = np.diff(tau) * (dt[1:] + dt[:-1]) * 0.5
        negative = (cs2 < 0).astype(float)
        fraction = weights @ (negative[:-1] + negative[1:]) / (2 * weights.sum())
        wronskian = ys[4] * ys[7] - ys[5] * ys[6]
        err = float(np.max(np.abs(wronskian - 1)))
        require(err < 1e-6 and min(qs) > 0, f"Scalar kinetic or Wronskian check failed at k={k}")
        require(max(residual) < 1e-5, f"Background constraint failed at k={k}")
        return {
            "wronskian_err": err,
            "background_constraint_error": float(max(residual)),
            "min_Qs": float(min(qs)),
            "min_cs2": float(min(cs2)),
            "frac_time_cs2_negative": float(fraction),
            "max_abs_zeta1": float(np.max(np.abs(ys[4]))),
            "max_abs_zeta2": float(np.max(np.abs(ys[6]))),
            "zeta1_end": float(ys[4, -1]),
        }

    def endpoint(y, k):
        # These are instantaneous oscillator coordinates, not necessarily WKB states.
        def normalization(state):
            deriv, dt, _, cs2, b, K, _ = bg_outer(state, k)
            require(cs2 > 0, f"Nonoscillatory endpoint at k={k}")
            omega = math.sqrt(cs2 * K)
            return math.sqrt(b * omega), omega, math.sqrt(K) / abs(state[2]), cs2, np.array(deriv) / dt

        w, omega, ratio, cs2, velocity = normalization(y)
        # |d ln(sqrt(b omega)) / dt| / omega along the background trajectory.
        step = 1e-6 / max(1.0, float(np.max(np.abs(velocity))))
        wp = normalization(y[:4] + step * velocity)[0]
        wm = normalization(y[:4] - step * velocity)[0]
        epsilon = abs(math.log(wp / wm)) / (2.0 * step * omega)
        return w, float(ratio), float(cs2), epsilon

    def frame(y, k):
        """(zeta, p) to canonically normalized constant-Psi variables, regular at H=0."""
        rhs, dt, _, _, _, K, _ = bg_outer(y, k)
        v, h, a3 = y[1], y[2], math.exp(3.0 * y[3])
        to_comoving = np.array(cuscuton_frame_to_comoving(h, rhs[2] / dt, K, v, a3))
        return np.diag(cuscuton_frame_norm(K, v, a3)) @ np.linalg.inv(to_comoving)

    def gain_scan(k):
        sol = integrate(bg_outer, y_outer, k, transfer=True)
        wi, ki, ci, ei = endpoint(sol.y[:, 0], k)
        first = frame(sol.y[:, 0], k)
        frame_gains = []
        gains, errors, eps, ratios, sounds = [], [], [ei], [ki], [ci]
        for states in sol.y_events:
            y = states[0]
            wf, kf, cf, ef = endpoint(y, k)
            z1, p1, z2, p2 = y[4:]
            transfer = np.array([[z1 * wf / wi, z2 * wf * wi],
                                 [p1 / (wf * wi), p2 * wi / wf]])
            errors.append(abs(float(np.linalg.det(transfer)) - 1))
            gains.append(float(np.linalg.norm(transfer, 2)))
            eps.append(ef)
            ratios.append(kf)
            sounds.append(cf)
            regular = frame(y, k) @ np.array([[z1, z2], [p1, p2]]) @ np.linalg.inv(first)
            errors.append(abs(float(np.linalg.det(regular)) - 1))
            frame_gains.append(float(np.linalg.norm(regular, 2)))
        require(max(errors) < 1e-5, f"Determinant drift at k={k}")
        return {
            "k_over_H_in_at_entry": k,
            "k_over_aH_entry_exit_late": ratios,
            "cs2_entry_exit_late": sounds,
            "adiabaticity_entry_exit_late": eps,
            "wkb_det_err": max(errors),
            "instantaneous_gain": gains[0],
            "instantaneous_gain_late_exit": gains[1],
            "constant_psi_gain": frame_gains[0],
            "constant_psi_gain_late_exit": frame_gains[1],
            "sub_horizon_at_both_ends": min(ratios) >= 10,
            "adiabatic_endpoints": max(eps) < 0.1,
        }

    def direct_gain(k, delta0, exits):
        """Integrate the regular constant-Psi system from the same field state at H=H_in.

        Homogeneous radiation and matter are dropped: they are below 1e-8 of Y here.
        delta0=0 is general relativity without the cuscuton modification. Keeping the
        entry state fixed amounts to shifting V by the constant 2*(1-delta0)*x_s; V' is unchanged.
        """
        w = x_s / H_in**2

        def rhs(_tau, y):
            ph, v, h, n = y[:4]
            grad = potential(ph)[1] / H_in**2
            dh = -0.5 * v * v / (1.0 + 2.0 * delta0 * math.exp(-3.0 * h * h / w))
            uu, uz, zu, zz = cuscuton_frame_rates(h, (k * math.exp(-n))**2, v, grad)
            dt = 1.0 / math.sqrt(h * h + 1.0 + 0.25 * abs(dh))
            return [dt * d for d in (v, -3.0 * h * v - grad, dh, h, uu * y[4] + uz * y[5], zu * y[4] + zz * y[5],
                                     uu * y[6] + uz * y[7], zu * y[6] + zz * y[7])]

        events = [event(h, h == exits[-1]) for h in exits]
        sol = solve_ivp(rhs, (0, 300), [*y_outer, 1.0, 0.0, 0.0, 1.0], events=events,
                        method="DOP853", rtol=1e-10, atol=1e-13, max_step=0.05)
        require(sol.success and sol.status == 1, f"Regular transfer failed at k={k}, delta0={delta0}")

        def norm(y):
            return cuscuton_frame_norm((k * math.exp(-y[3]))**2, y[1], math.exp(3.0 * y[3]))

        gains = []
        for states in sol.y_events:
            T = norm(states[0])[:, None] * states[0][4:].reshape(2, 2).T / norm(sol.y[:, 0])
            require(abs(np.linalg.det(T) - 1) < 1e-5, f"Regular determinant drift at k={k}")
            gains.append(float(np.linalg.norm(T, 2)))
        y = sol.y_events[0][0]
        step = 1e-4
        curvature = (potential(y[0] + step)[1] - potential(y[0] - step)[1]) / (2 * step * H_in**2)
        return gains, float((k * math.exp(-y[3]))**2 / abs(curvature))

    full = [{"k_ta_over_H_in": k, **mode_stats(bg_outer, y_outer, k * math.exp(N_ta))}
            for k in (0.1, 1.0, 3.0, 10.0, 30.0, 100.0)]
    inner_modes = [{"k_over_He2": k, **mode_stats(bg_inner, y_inner, k)}
                   for k in (10.0, 200.0, 500.0, 1000.0, 3000.0)]
    gains = [gain_scan(k) for k in (30., 100., 300., 1000., 3000., 10000.)]
    # Separate causes: screening strength at fixed V, then waves shorter than the edge of V.
    origin = []
    for delta0 in (1.0, 0.3, 0.05, 0.0):
        for k in (100.0, 300.0, 1000.0):
            (at_turn, at_exit), _ = direct_gain(k, delta0, (0.0, -6.0))
            if delta0 == 1.0:
                converted = next(r["constant_psi_gain"] for r in gains if r["k_over_H_in_at_entry"] == k)
                require(abs(at_exit / converted - 1) < 1e-3, f"Two V4 formulations disagree at k={k}")
            origin.append({"delta0": delta0, "k_over_H_in_at_entry": k,
                           "gain_at_H0": at_turn, "gain_at_exit": at_exit})
    require(min(r["gain_at_exit"] for r in origin if r["delta0"] == 0.0) > 5,
            "GR control no longer shows the potential-driven growth")
    short = []
    for k in (3000.0, 10000.0, 30000.0):
        (at_turn,), ratio = direct_gain(k, 1.0, (0.0,))
        short.append({"k_over_H_in_at_entry": k, "K_over_abs_Vpp_at_H0": ratio, "gain_at_H0": at_turn})
    require(short[-1]["gain_at_H0"] < 1.3, "Short waves should cross the turnaround without amplification")
    return {
        "H_in_screening_transition": H_in,
        "He2_s3_entry": He2,
        "N_entry_to_turnaround": N_ta,
        "min_cs2_overall": min(r["min_cs2"] for r in full + inner_modes),
        "max_abs_zeta1_overall": max(r["max_abs_zeta1"] for r in full + inner_modes),
        "max_instantaneous_gain": max(r["instantaneous_gain"] for r in gains),
        "full_screening_transition_modes": full,
        "inner_s3_jeans_band_modes": inner_modes,
        "two_basis_transfer_modes": gains,
        "growth_origin_same_potential": origin,
        "short_wave_limit": short,
        "turnaround_jeans_note": (
            "Scalar diagnostic on a homogeneous fluid background, not coupled fluid perturbations. "
            "Singular values in instantaneous oscillator coordinates at H/H_in=-6 and -12; "
            "not asymptotic WKB amplification or a multi-cycle stability bound. No UV terms evolved. "
            "The constant-Psi gains use variables regular at H=0. Comparable growth at delta0=0 attributes it "
            "to the steep edge of V, not to c_s^2<0."
        ),
    }


def section4_thawing_de_and_geff_audit() -> dict:
    """Refit the density and equality for each slope; compare distinct background responses."""
    de_scan = []
    for c_de in [0.5, 0.8, 1.0, 1.2, 1.3, 1.4]:
        amplitude, branching, c2 = calibrate_hbb(c_de)
        w0, wa = c2["w0"], c2["wa"]
        require(w0 is not None and wa is not None, "Missing w0/wa")
        require(-1.0 < w0 < -0.85 and wa < 0.0, f"Unexpected (w0, wa) at c_de={c_de}: ({w0}, {wa})")
        de_scan.append(
            {
                "c_de": c_de,
                "V_DE_over_rho_c": amplitude,
                "f_mat": branching,
                "rho_phi_today": c2["rho_phi_today"],
                "z_eq_est": c2["z_eq_est"],
                "x_today": c2["x_today"],
                "x_s": c2["x_s"],
                "N_radiation": c2["N_radiation"],
                "N_matter": c2["N_matter"],
                "N_DE": c2["N_dark_energy"],
                "w0": w0,
                "wa": wa,
                "thawing_ratio_wa_over_1plusw0": wa / (1.0 + w0),
            }
        )

    base = next(r for r in de_scan if r["c_de"] == 1.3)
    x_s = base["x_s"]
    # BBN and CMB are illustrative density inputs, not measured events in this calculation.
    epochs = {}
    for name, x in [("BBN_1MeV", 4.2e-78), ("CMB_z1100", 4.6e-103),
                    ("Today_z0", base["x_today"]), ("Turnaround_x0", 0.0)]:
        static, differential = screened_gravity_ratios(x, 1.0, x_s)
        ratio = x / x_s
        avg = -math.expm1(-ratio) / ratio if ratio else 1.0
        epochs[name] = {
            "x": x,
            "IR_screening_2delta0_exp": 2.0 * math.exp(-ratio),
            "G_cosmo_over_G_N_static": static,
            "d_3H2_d_rho": differential,
            "static_deviation_from_1": (x + 2.0 * avg) / (1.0 + 2.0 * avg),
        }
    require(abs(epochs["Today_z0"]["G_cosmo_over_G_N_static"] - 1/1.002) < 1e-7,
            "Incorrect physical screening scale")
    require(abs(epochs["Turnaround_x0"]["G_cosmo_over_G_N_static"] - 1/3) < 1e-12,
            "Incorrect zero-density limit")

    ta_audit = _run_v4_turnaround_perturbation_audit()

    return {
        "thawing_w0_wa_scan": de_scan,
        "screening_and_Geff_epochs": epochs,
        "turnaround_perturbation_audit": ta_audit,
        "response_note": "Background 3H^2/rho and its differential counterpart are not a local Newton constant.",
    }


def main() -> None:
    t0 = time.time()
    s1 = section1_hot_big_bang_attractor()
    c5 = s1["benchmark_5cycle_runs"][-1]
    s2 = section2_two_sided_treh_eb_window(alpha_pk=s1["benchmark_alpha_pk"])
    combined = check_reheating_samples(s1, s2)
    require(3e-8 in combined["sampled_c_gam_r_passing"], "Benchmark failed joint reheating checks")
    s2["sampled_intersection"] = combined
    refit = refit_reheating_scan(s2)
    require(3e-8 in refit["sampled_c_gam_r_passing"], "Benchmark failed the refitted scan")
    s2["refitted_coupling_scan"] = refit
    s2["ln_a0_over_ab_thermal_estimate"] = compute_cmb_pivot_efolds(
        E_B_BENCH_GEV, c5["T_reh_GeV"])["ln_a0_over_ab"]
    s2["ln_a0_over_ab_cycle5"] = c5["N_today"]
    s3 = section3_twofield_band(T_reh_bench_GeV=c5["T_reh_GeV"])
    s4 = section4_thawing_de_and_geff_audit()
    elapsed = time.time() - t0

    payload = {
        "model_status": "standalone_hot_big_bang_lqc_cuscuton_v4_not_NVG",
        "elapsed_seconds": round(elapsed, 2),
        "section1_hot_big_bang_attractor": s1,
        "section2_two_sided_treh_eb_window": s2,
        "section3_twofield_band": s3,
        "section4_thawing_de_and_geff_audit": s4,
        "scope": {
            "calibrated_inputs": ["E_b", "V_DE", "f_mat", "x_s/x_today", "beta/c_ek"],
            "conditional_estimates": ["thermal pivot shift", "broken-power-law GW integral", "peak scaling"],
            "not_tested": ["joint two-field HBB evolution", "fluid perturbations", "multi-cycle transfer"],
        },
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print("=== 1. CALIBRATED IR-SCREENED HOT BIG BANG CYCLES ===")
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

    print("\n=== 2. CONDITIONAL T_reh / E_b ESTIMATE (BBN GW vs PEAK T_peak <= 0.2 M_*) ===")
    print(f"  Sampled couplings meeting all benchmark criteria: {combined['sampled_c_gam_r_passing']}")
    for r in s2["E_b_scan"]:
        print(
            f"  E_b={r['E_b_GeV']:.1e} GeV | M_*/H_b={r['M_star_over_H_b']:5.1f}x | "
            f"peak-limited=[{r['T_reh_min_BBN_GeV']:.2e}, {r['T_reh_max_peak_EFT_GeV']:.2e}] ({r['open_decades_T_reh_peak_limited']:.2f} dec) | valid={r['valid_semiclassical_eft']}"
        )

    print("  Refitted density and equality at each coupling:")
    for r in refit["rows"]:
        print(f"    c_gam={r['c_gam_r']:.1e}: T_reh={r['T_reh_GeV']:.2e}, T_pk={r['T_peak_GeV']:.2e} GeV, "
              f"DE={r['N_DE']:.2f}, w0={r['w0']:.4f}, wa={r['wa']:.4f} | passes={r['passes']}")

    print("\n=== 3. COVARIANT 2-FIELD (c_ek, A_turn) BAND & DELTA-N CROSS-CHECK ===")
    print(f"  Benchmark thermal estimate dN_pivot(k=0.01 -> k_CMB) = {s3['benchmark_dN_pivot']:.2f}")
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
    print(f"  V4 turnaround audit: min_cs2={ta['min_cs2_overall']:.2f}, max|zeta_1|={ta['max_abs_zeta1_overall']:.2f}, max instantaneous gain={ta['max_instantaneous_gain']:.1f}x")
    for r in ta["growth_origin_same_potential"]:
        print(f"    delta0={r['delta0']:.2f}, k={r['k_over_H_in_at_entry']:6.0f}: regular gain at H=0 {r['gain_at_H0']:.3f}, at exit {r['gain_at_exit']:.3f}")
    for r in ta["short_wave_limit"]:
        print(f"    K/|V''|={r['K_over_abs_Vpp_at_H0']:.3f}: gain at H=0 {r['gain_at_H0']:.3f}")
    print(f"\nALL V4 CHECKS PASSED in {elapsed:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
