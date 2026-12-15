#!/usr/bin/env python3
"""V7: one-loop size, a source of the primordial spectrum, and collapsed structure on the V4 background.

1. Scalar one-loop terms (dimensional regularization) along the V4 trajectory.
2. An added light field chi with kinetic factor exp(2b(phi)): vacuum spectrum
   through contraction and bounce, transfer by modulated reheating, and the reset
   needed before the next cycle.
3. Linear matter spectrum, spherical collapse and halo abundance on V4.
4. Low-multipole CMB temperature with the dark-energy perturbation made by modulated reheating.

Scope: section 2 EXTENDS V4. The shape of b, the modulation of the couplings and the
damping of chi are assumptions; amplitude and tilt are calibrated. Graviton and
cuscuton loops, gas physics and N-body evolution are not computed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import spherical_jn

import research_lqc_cuscuton_v4_hot_big_bang as v4
import research_lqc_cuscuton_v6_full_cycle as v6
from cuscuton_common import require, resolve_out_json


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_v7_origin_structure.json")
HBAR = (v4.E_B_BENCH_GEV / v6.M_PL_GEV)**4
GEV_IN_INV_MPC = 1.563738e38
A_S, N_S, K_PIVOT = 2.1e-9, 0.965, 0.05  # Planck 2018 values, Mpc^-1; calibration targets
OMEGA_B_H2 = 0.0224
PERIOD, WELL = 40.0, 550.0               # V4 potential: V_trough=-V_ek exp(-2 WELL sin^2)
B_FLOOR = 130.0
RESET = (24.0, 31.0)
MATTER_POWER = 0.75  # c_m ~ c_r^(3/4) keeps matter and radiation adiabatic
# Planck 2018 R3.01 TT, D_l in muK^2 for l=2..10 (COM_PowerSpect_CMB-TT-full).
PLANCK_LOW_TT = (225.895, 936.92, 692.238, 1501.705, 557.611, 1152.643, 615.846, 697.821, 803.658)


# ---------------------------------------------------------------------------
# V4 background with optional rescaled reheating couplings
# ---------------------------------------------------------------------------
class Background(v6.FullCycle):
    def __init__(self, ref: dict, log_r: float = 0.0, log_m: float = 0.0):
        super().__init__(1.0, ref["x_s"])
        self.ref, self.fr, self.fm = ref, math.exp(log_r), math.exp(log_m)

    def background(self, y, branch, sign=1.0):
        b = super().background(y, branch, sign)
        b["Fr"] *= self.fr
        b["Fm"] *= self.fm
        return b

    def flow(self, y, branch, sign=1.0):
        """Rates of (phi, v, rho_r, rho_m, H, N) in cosmic time; log densities off the bounce."""
        b = self.background(y, branch, sign)
        v, H = b["v"], b["H"]
        rd, md = -4 * H * b["rr"] + b["Fr"] * v, -3 * H * b["rm"] + b["Fm"] * v
        vd = -3 * H * v - b["Vp"] - b["Fr"] - b["Fm"]
        wd = (v * vd + rd + md) / (2 * b["W2"])
        if branch != "bounce":
            rd, md = rd / b["rr"], md / b["rm"]
        return b, [v, vd, rd, md, b["Hdot"] if branch != "density" else 0.0, H], wd

    def run(self, y, branch, stop, direction, sign=1.0, extra=None, extra_atol=(), max_step=0.1, H_in=1.0):
        """Integrate to stop(y, b)=0. extra(y, b, W, W'/W) gives rates of appended variables in cosmic time."""
        def rhs(_t, s):
            b, d, wd = self.flow(s, branch, sign)
            W = math.sqrt(b["W2"])
            tail = extra(s, b, W, wd) if extra else []
            return np.array([*d, *tail]) / math.sqrt(b["H"]**2 + b["W2"])

        def event(_t, s):
            return stop(s, self.background(s, branch, sign))

        event.terminal, event.direction = True, direction
        atol = {"bounce": [1e-12, 1e-12, 1e-26 if sign > 0 else 1e-140, 1e-50 if sign > 0 else 1e-140, 1e-12, 1e-10],
                "density": [1e-11, 1e-71, 1e-10, 1e-10, 1, 1e-10],
                "hubble": [1e-11, 1e-11 * H_in, 1e-10, 1e-10, 1e-11 * H_in, 1e-10]}[branch]
        sol = solve_ivp(rhs, (0, 5000), y, method="DOP853", events=event, rtol=1e-9,
                        atol=[*atol, *extra_atol], max_step=max_step)
        require(sol.status == 1, f"{branch} branch did not finish: {sol.message}")
        return sol.y_events[0][0].copy(), sol.y.T

    def leave_bounce(self):
        V, _ = v6.POTENTIAL(self.ref["phi"])
        y = np.array([self.ref["phi"], math.sqrt(2 * (1 + 2 * self.x_s - V)), 0, 0, 0, 0])
        y, points = self.run(y, "bounce", lambda _s, b: b["rho"] - 0.9, -1)
        y[2:4] = np.log(y[2:4])
        return y, points

    def efolds_at_density(self, rho: float) -> float:
        y, _ = self.leave_bounce()
        return float(self.run(y, "density", lambda _s, b: math.log(b["rho"] / rho), -1)[0][5])

    def full(self):
        """Trace of one cycle as (branch, sign, state)."""
        trace = []

        def add(points, branch, sign):
            trace.extend((branch, sign, p.copy()) for p in points)

        y, points = self.leave_bounce()
        add(points, "bounce", 1.0)
        y, points = self.run(y, "density", lambda _s, b: 1.0 if b["V"] >= 0 else b["rho"] + 0.1 * b["V"], -1)
        add(points, "density", 1.0)
        y[4] = H_in = self.background(y, "density")["H"]
        y, points = self.run(y, "hubble", lambda s, _b: s[4] / H_in + 1, -1, H_in=H_in)
        add(points, "hubble", 1.0)
        y, points = self.run(y, "density", lambda _s, b: b["rho"] - 0.9, 1, -1.0)
        add(points, "density", -1.0)
        y[4] = self.background(y, "density", -1.0)["H"]
        y[2:4] = np.exp(y[2:4])
        y, points = self.run(y, "bounce", lambda s, _b: s[4], 1, -1.0)
        add(points, "bounce", -1.0)
        return trace, y


# ---------------------------------------------------------------------------
# 1. One-loop scalar terms
# ---------------------------------------------------------------------------
def potential_derivatives(phi: float) -> tuple[float, float]:
    """V'' and V'''' from a five-point stencil of the analytic V'."""
    h = 2e-3
    d = [v6.POTENTIAL(phi + j * h)[1] for j in (-2, -1, 0, 1, 2)]
    return (d[0] - 8 * d[1] + 8 * d[3] - d[4]) / (12 * h), (-d[0] + 2 * d[1] - 2 * d[3] + d[4]) / (2 * h**3)


def section1_one_loop(trace: list, model: Background) -> dict:
    worst = {"Coleman_Weinberg_over_energy": 0.0, "quartic_loop_factor": 0.0, "curvature_loop_over_energy": 0.0,
             "chi_loop_over_energy": 0.0, "chi_rate_over_cutoff": 0.0}
    for branch, sign, y in trace:
        b = model.background(y, branch, sign)
        energy = b["W2"] + abs(b["V"])
        m2, quartic = potential_derivatives(y[0])
        loop = HBAR / (64 * math.pi**2)
        size = lambda mass2: loop * mass2**2 * (abs(math.log(HBAR * abs(mass2) + 1e-300)) + 1.5)  # noqa: E731
        _, bp, bpp = kinetic_factor(y[0], 0.0)
        _, flow, _ = model.flow(y, branch, sign)
        # exp(b) chi has mass^2 -(d^2/dt^2+3H d/dt)exp(b)/exp(b).
        chi_mass2 = bpp * b["v"]**2 + bp * flow[1] + (bp * b["v"])**2 + 3 * b["H"] * bp * b["v"]
        curvature2 = (abs(b["Hdot"]) + 2 * b["H"]**2)**2
        rows = {"Coleman_Weinberg_over_energy": size(m2) / energy, "quartic_loop_factor": HBAR * abs(quartic) / (16 * math.pi**2),
                "curvature_loop_over_energy": loop * curvature2 * abs(math.log(HBAR)) / energy,
                "chi_loop_over_energy": size(chi_mass2) / energy,
                "chi_rate_over_cutoff": math.sqrt(HBAR) * bp**2 * abs(b["v"])}
        for name, value in rows.items():
            worst[name] = max(worst[name], value)
    require(max(worst.values()) < 1e-2, f"A one-loop estimate is not small: {worst}")
    return {"effective_hbar": HBAR, "maximum_over_cycle": worst,
            "note": ("Dimensional regularization, logarithm normalized at M_Pl. Power divergences, i.e. the cosmological "
                     "constant problem, heavy fields, graviton and cuscuton loops are excluded. The curvature entry is a size estimate.")}


# ---------------------------------------------------------------------------
# 2. Light field chi: spectrum, transfer and reset
# ---------------------------------------------------------------------------
def kinetic_factor(phi: float, delta: float) -> tuple[float, float, float]:
    """b(phi) and two derivatives, periodic. exp(2b) follows |V_trough|^(1+delta) before the bounce."""
    f = phi % PERIOD
    if f <= RESET[0]:
        return 0.0, 0.0, 0.0
    w = math.pi / PERIOD
    q = (1 + delta) * WELL
    L, Lp, Lpp = q * math.sin(w * f)**2, q * w * math.sin(2 * w * f), 2 * q * w * w * math.cos(2 * w * f)
    n = 16
    r = (L / B_FLOOR)**n
    g = (1 + r)**(-1 / n)
    B, Bp = -L * g, -Lp * g / (1 + r)
    Bpp = -Lpp * g / (1 + r) + (n + 1) * Lp**2 * g * r / ((1 + r)**2 * max(L, 1e-300))
    if f >= RESET[1]:
        return B, Bp, Bpp
    T = RESET[1] - RESET[0]
    x = (f - RESET[0]) / T
    s, sp, spp = x**3 * (10 - 15 * x + 6 * x * x), 30 * x**2 * (1 - x)**2 / T, 60 * x * (1 - x) * (1 - 2 * x) / T**2
    return s * B, s * Bp + sp * B, s * Bpp + 2 * sp * Bp + spp * B


def chi_power(k: float, delta: float, trace: list, end: np.ndarray, model: Background, depth: float = 300.0) -> tuple:
    """Vacuum power of chi per ln k at the bounce and after it. k/a is measured at that bounce."""
    k = k * math.exp(end[5])
    for branch, sign, y in trace:
        b = model.background(y, branch, sign)
        beta, bp, _ = kinetic_factor(y[0], delta)
        if sign < 0 and k * math.exp(-y[5]) < depth * abs(bp * b["v"]):
            break
    W = math.sqrt(b["W2"])
    # Riccati variable w=chi_dot/(W chi) has no oscillations on the vacuum branch.
    start = [*y, -beta - y[5] - 0.5 * math.log(2 * k), (-b["H"] - bp * b["v"]) / W, -k * math.exp(-y[5]) / W]

    def extra(s, b, W, wd):
        w = complex(s[7], s[8])
        K = (k * math.exp(-s[5]))**2
        dw = -w * w * W - (3 * b["H"] + 2 * kinetic_factor(s[0], delta)[1] * b["v"] + wd) * w - K / W
        return [w.real * W, dw.real, dw.imag]

    tol = (1e-9, 1e-10, 1e-10)
    y, _ = model.run(np.array(start), "density", lambda _s, b: b["rho"] - 0.9, 1, -1.0, extra, tol)
    y[4] = model.background(y, "density", -1.0)["H"]
    y[2:4] = np.exp(y[2:4])
    y, _ = model.run(y, "bounce", lambda s, _b: s[4], 1, -1.0, extra, tol)
    at_bounce = y[6]
    y, _ = model.run(y, "bounce", lambda _s, b: b["rho"] - 0.9, -1, 1.0, extra, tol)
    norm = math.log(HBAR * k**3 / (2 * math.pi**2))
    return math.exp(norm + 2 * at_bounce), math.exp(norm + 2 * y[6])


def reset_gain(k: float, trace: list, model: Background, mass: float, delta: float) -> float:
    """ln of the chi amplitude at the turnaround for chi=1 at phi=24. mass=damping rate, on for 24<phi<33."""
    y = next(p for br, sg, p in trace if sg > 0 and br == "density" and p[0] > RESET[0]).copy()
    scale = max(mass, k * math.exp(-y[5]), model.background(y, "density")["H"])

    def extra(s, b, _W, _wd):
        # Polar variables chi=R cos(th), chi_dot=scale R sin(th).
        x = min(max((s[0] - RESET[0]) / 9.0, 0.0), 1.0)
        gate = min(1.0, 10 * x, 10 * (1 - x))
        K = (k * math.exp(-s[5]))**2 + (mass * gate)**2
        drag = 3 * b["H"] + 2 * kinetic_factor(s[0], delta)[1] * b["v"] + mass * gate
        c, n = math.cos(s[7]), math.sin(s[7])
        restoring = -K / scale * c - drag * n
        return [scale * c * n + restoring * n, restoring * c - scale * n * n]

    y, _ = model.run(np.array([*y, 0.0, 0.0]), "density",
                     lambda _s, b: 1.0 if b["V"] >= 0 else b["rho"] + 0.1 * b["V"], -1, 1.0, extra, (1e-7, 1e-8))
    return float(y[6] + math.log(abs(math.cos(y[7])) + abs(math.sin(y[7]))))


def efold_response(ref: dict, matter_power: float, rho: float, step: float = 0.1) -> tuple[float, float]:
    """First and second derivative of N at fixed density with respect to ln c_r, with c_m ~ c_r^matter_power."""
    lo, mid, hi = (Background(ref, s, matter_power * s).efolds_at_density(rho) for s in (-step, 0.0, step))
    return (hi - lo) / (2 * step), (hi - 2 * mid + lo) / step**2


def section2_spectrum(ref: dict, trace: list, end: np.ndarray, model: Background, scales: dict) -> dict:
    pivot = K_PIVOT / scales["k0_inv_Mpc"] * ref["k0"]

    def tilt(delta):
        a, b = (chi_power(pivot * math.exp(q), delta, trace, end, model)[1] for q in (-1.0, 1.0))
        return 1 + math.log(b / a) / 2

    untuned = tilt(0.0)
    delta = brentq(lambda d: tilt(d) - N_S, 0.0, 0.03, xtol=1e-6)
    grid = []
    for m in (1e-2, 1.0, 1e2, 1e4, 1e8):
        before, after = chi_power(m * ref["k0"], delta, trace, end, model)
        grid.append({"k_over_k0": m, "chi_power": after})
        require(abs(after / before - 1) < 1e-6, f"The bounce changed a long chi mode: {before}, {after}")
    p0, pivot_power = chi_power(pivot, 0.0, trace, end, model)[1], chi_power(pivot, delta, trace, end, model)[1]
    deep = chi_power(pivot, delta, trace, end, model, 1000.0)[1]
    require(abs(deep / pivot_power - 1) < 1e-3, f"Vacuum start dependence: {deep}, {pivot_power}")
    low, high = tilt_pair(pivot, delta, trace, end, model)

    response = {}
    rho_rad, rho_mat = 1e-70, 1e-102
    for name, power in (("adiabatic_c_m_as_c_r_to_3_4", 0.75), ("equal_scaling", 1.0)):
        rad, mat = efold_response(ref, power, rho_rad), efold_response(ref, power, rho_mat)
        response[name] = {"dN_dlnc_radiation": rad[0], "dN_dlnc_matter": mat[0],
                          "matter_entropy_over_zeta": 3 * (power / 3 - 0.25) / rad[0]}
        require(abs(rad[0] - 0.25) < 1e-3 and abs(rad[1]) < 1e-3, f"Modulated reheating: {rad}")
    require(abs(response["adiabatic_c_m_as_c_r_to_3_4"]["dN_dlnc_matter"] - 0.25) < 1e-3, f"{response}")

    today = efold_response(ref, MATTER_POWER, scales["rho_today"])[0]
    mass = 30 * scales["H0_unit"]
    reset = [{"k_over_k0": m, "ln_gain_without_damping": reset_gain(m * ref["k0"], trace, model, 0.0, delta),
              "ln_gain_with_damping": reset_gain(m * ref["k0"], trace, model, mass, delta)} for m in (0.01, 1.0, 30.0, 1e3, 1e4)]
    require(all(r["ln_gain_with_damping"] < -50 for r in reset), f"Old chi modes survive: {reset}")
    g = lambda power: 4 * math.sqrt(A_S / power)  # noqa: E731
    return {
        "kinetic_exponent_shift_delta": delta,
        "n_s_without_tuning": untuned,
        "n_s_calibrated": N_S,
        "running": high - low,
        "chi_power_at_pivot": pivot_power,
        "chi_power_at_pivot_without_tuning": p0,
        "modulation_g_for_A_s": g(pivot_power),
        "modulation_g_without_tilt_tuning": g(p0),
        "chi_spectrum": grid,
        "reheating_response": response,
        "dN_dlnc_at_today_density": today,
        "f_NL_local_linear_coupling": -10 / 3,
        "f_NL_local_exponential_coupling": 0.0,
        "reset_mass_and_damping_over_H0": 30.0,
        "reset": reset,
        "note": ("Assumed extension: exp(2b)~|V_trough|^(1+delta), c_r=c(1+g chi), matter coupling ~c_r^(3/4). "
                 "zeta=(g/4) chi in the radiation and matter eras; later the shifted freeze-out of phi perturbs dark energy. "
                 "f_NL=(10/3)(c c''/c'^2-1) follows from N=(ln c)/4. A_s and n_s are inputs."),
    }


def tilt_pair(pivot, delta, trace, end, model):
    """Local n_s one e-fold below and above the pivot; the difference divided by 2 is the running."""
    p = [math.log(chi_power(pivot * math.exp(q), delta, trace, end, model)[1]) for q in (-2.0, 0.0, 2.0)]
    return (p[1] - p[0]) / 4, (p[2] - p[1]) / 4


# ---------------------------------------------------------------------------
# 3. Matter spectrum and collapse
# ---------------------------------------------------------------------------
def physical_scales(ref: dict) -> dict:
    row = v4.simulate_hbb_cycles(n_cycles=2)["cycles"][1]
    x = row["x_today"]
    H_gev = math.sqrt(x / 3) * v4.E_B_BENCH_GEV**2 / v6.M_PL_GEV
    k0 = H_gev * GEV_IN_INV_MPC
    return {"rho_today": x, "H0_unit": math.sqrt(x / 3), "k0_inv_Mpc": k0, "H0_km_s_Mpc": k0 * 299792.458, "h": k0 * 2997.92458}


def matter_transfer(ref: dict, ratios: np.ndarray) -> np.ndarray:
    """Comoving matter contrast today for unit zeta, from the V6 linear system."""
    out = []
    for m in ratios:
        model = v6.FullCycle(m * ref["k0"], ref["x_s"], 1e-8)
        y, _ = model.cycle(model.start(ref["phi"]), stop_N=ref["N_today"])
        b = model.background(y, "density")
        W2 = b["W2"]
        Y = y[6:].reshape(8, -1)[:, 0]
        q = b["v"] * Y[0] + math.sqrt(W2) * (Y[4] + Y[6])
        out.append(abs(Y[5] * W2 / b["rm"] + 3 * b["H"] * q / b["P"]))
    return np.array(out)


class Collapse:
    """Top-hat in matter; radiation and the scalar stay smooth. x=N-N_today."""

    def __init__(self, trace: list, model: Background, N_today: float):
        rows = []
        for br, sg, y in trace:
            if br == "density" and sg > 0 and N_today - 9 < y[5] < N_today + 2:
                b = model.background(y, br)
                rho, P = b["rho"], b["P"]
                rows.append((y[5] - N_today, math.log(b["rm"] / rho), 1.5 * P / rho))
        x, om, eps = np.array(rows).T
        self.om, self.eps = CubicSpline(x, om), CubicSpline(x, eps)

    def linear(self, x0: float, x1) -> np.ndarray:
        """Growing solution normalized to 1 at x0."""
        sol = solve_ivp(lambda x, y: [y[1], -(2 - self.eps(x)) * y[1] + 1.5 * math.exp(self.om(x)) * y[0]],
                        (x0, 0.2), [1, 1], rtol=1e-9, atol=1e-12, dense_output=True)
        return sol.sol(x1)[0]

    def collapse_x(self, d0: float, x0: float) -> float:
        """ln(1+delta)=s; collapse when delta=1e7."""
        def rhs(x, y):
            d = math.exp(y[0])
            return [y[1], -(2 - self.eps(x)) * y[1] + y[1]**2 / 3 + 1.5 * math.exp(self.om(x)) * (d - 1)]

        def done(_x, y):
            return y[0] - math.log(1e7)

        done.terminal = True
        # Second-order growing mode, delta=d0+(17/21) d0^2.
        d = d0 + 17 * d0**2 / 21
        sol = solve_ivp(rhs, (x0, 1.5), [math.log1p(d), (d0 + 34 * d0**2 / 21) / (1 + d)], events=done, rtol=1e-9, atol=1e-11, max_step=0.05)
        return float(sol.t_events[0][0]) if sol.status == 1 else 1.5

    def threshold(self, x: float) -> float:
        x0 = x - 5.5
        d0 = math.exp(brentq(lambda q: self.collapse_x(math.exp(q), x0) - x, math.log(1e-3), math.log(0.2), xtol=1e-10))
        return float(d0 * self.linear(x0, x))


def eisenstein_hu(k, omega_m: float, h: float, omega_b_h2: float):
    """Smooth transfer function of astro-ph/9709112, eqs. 26-31; k in Mpc^-1."""
    wm, theta = omega_m * h * h, 2.7255 / 2.7
    fb = omega_b_h2 / wm
    s = 44.5 * math.log(9.83 / wm) / math.sqrt(1 + 10 * omega_b_h2**0.75)
    shape = 1 - 0.328 * math.log(431 * wm) * fb + 0.38 * math.log(22.3 * wm) * fb**2
    q = k * theta**2 / (wm * (shape + (1 - shape) / (1 + (0.43 * k * s)**4)))
    L0 = np.log(2 * math.e + 1.8 * q)
    return L0 / (L0 + (14.2 + 731 / (1 + 62.5 * q)) * q * q)


def top_hat(y):
    y = np.asarray(y)
    return np.where(y < 1e-2, 1 - y * y / 10, 3 * (np.sin(y) - y * np.cos(y)) / np.maximum(y, 1e-9)**3)


def section3_structure(ref: dict, trace: list, model: Background, scales: dict) -> dict:
    k0, h = scales["k0_inv_Mpc"], scales["h"]
    ratios = np.geomspace(1.0, 4000.0, 15)
    delta = matter_transfer(ref, ratios)
    log_k = np.log(ratios * k0)
    spline = CubicSpline(log_k, np.log(delta))
    # Beyond the grid the contrast follows the logarithmic growth A ln(k)+B.
    A = (delta[-1] - delta[-2]) / (log_k[-1] - log_k[-2])

    def contrast(lk):
        inside = np.exp(spline(np.minimum(lk, log_k[-1])))
        return np.where(lk > log_k[-1], delta[-1] + A * (lk - log_k[-1]), inside)

    lk = np.linspace(log_k[0], math.log(300.0), 3000)
    collapse = Collapse(trace, model, ref["N_today"])
    omega_m = math.exp(float(collapse.om(0.0)))
    k = np.exp(lk)
    cold = eisenstein_hu(k, omega_m, h, 0.0)
    # Late growth from deep matter domination fixes the normalization of the independent formula.
    growth_0 = float(collapse.linear(-5.0, 0.0)) * math.exp(-5.0)
    formula = 0.4 * (k / k0)**2 / omega_m * cold * growth_0
    band = (k > 0.005) & (k < 0.5)
    deviation = float(np.max(np.abs(contrast(lk[band]) / formula[band] - 1)))
    require(deviation < 0.08, f"Transfer differs from the standard zero-baryon formula: {deviation}")
    cold_spectrum = A_S * np.exp((N_S - 1) * (lk - math.log(K_PIVOT))) * contrast(lk)**2
    spectrum = cold_spectrum * (eisenstein_hu(k, omega_m, h, OMEGA_B_H2) / cold)**2

    def sigma(R, power=spectrum):
        return math.sqrt(trapezoid(power * top_hat(k * R)**2, lk))

    rho_m = 2.77536627e11 * h * h * omega_m  # M_sun/Mpc^3
    R_of = lambda M: (3 * M / (4 * math.pi * rho_m))**(1 / 3)  # noqa: E731

    def number(M_min, growth, dc):
        """Sheth-Tormen comoving number density above M_min, Mpc^-3."""
        lm = np.linspace(math.log(M_min), math.log(1e16), 121)
        ls = CubicSpline(lm, [math.log(sigma(R_of(math.exp(m)))) for m in lm])
        nu = dc / (growth * np.exp(ls(lm)))
        a, p, norm = 0.707, 0.3, 0.3222
        f = norm * math.sqrt(2 * a / math.pi) * nu * (1 + (a * nu * nu)**-p) * np.exp(-a * nu * nu / 2)
        return float(trapezoid(f * rho_m / np.exp(lm) * np.abs(ls(lm, 1)), lm))

    epochs = []
    for z in (0.0, 1.0, 3.0, 6.0, 10.0):
        x = -math.log1p(z)
        dc = collapse.threshold(x)
        growth = float(collapse.linear(-5.5, x) / collapse.linear(-5.5, 0.0))
        epochs.append({"z": z, "linear_collapse_threshold": dc, "growth_relative_to_today": growth,
                       "halos_above_1e12_per_Mpc3": number(1e12, growth, dc)})
    require(1.6 < epochs[0]["linear_collapse_threshold"] < 1.69 and abs(epochs[2]["linear_collapse_threshold"] - 1.686) < 0.01,
            f"Collapse threshold: {epochs}")
    # V6 growth between z=10 and today against the matter-only growth equation.
    late = matter_transfer({**ref, "N_today": ref["N_today"] - math.log(11)}, np.array([1000.0]))[0]
    ratio = late / float(np.exp(spline(math.log(1000 * k0)))) / epochs[-1]["growth_relative_to_today"]
    require(abs(ratio - 1) < 0.01, f"V6 growth differs from the growth equation: {ratio}")
    sigma8 = sigma(8 / h)
    peak = {}
    for nu in (1, 2, 3):
        need = epochs[2]["linear_collapse_threshold"] / (nu * sigma(R_of(1e12)))
        f = lambda z: float(collapse.linear(-5.5, -math.log1p(z)) / collapse.linear(-5.5, 0.0)) - need  # noqa: E731, B023
        peak[f"z_collapse_1e12_{nu}sigma"] = brentq(f, 0.0, 50.0) if f(0.0) > 0 else None
    return {
        "H0_km_s_Mpc": scales["H0_km_s_Mpc"], "omega_m": omega_m, "sigma8_without_baryons": sigma(8 / h, cold_spectrum),
        "sigma8_with_baryon_suppression": sigma8, "transfer_difference_from_zero_baryon_formula": deviation,
        "comoving_contrast_per_zeta": [{"k_inv_Mpc": float(q * k0), "delta_m": float(d)} for q, d in zip(ratios[::2], delta[::2])],
        "nonlinear_scale_inv_Mpc": float(np.exp(lk[np.argmax(spectrum > 1)])),
        "sigma_at_1e12_Msun": sigma(R_of(1e12)), **peak, "epochs": epochs,
        "note": ("V6 matter is cold. Baryon suppression is the external smooth Eisenstein-Hu fit with omega_b h^2=0.0224; "
                 "no acoustic peaks, massive neutrinos or gas cooling. "
                 "Sheth-Tormen is an external fit to LCDM N-body runs. These are halos, not galaxies."),
    }


# ---------------------------------------------------------------------------
# 4. Low multipoles of the CMB temperature
# ---------------------------------------------------------------------------
class ModulatedCycle(v6.FullCycle):
    """V6 system with mode 2 sourced by d ln c_r=1 instead of scalar data at the bounce."""

    def start(self, phi):
        y = super().start(phi)
        y[6:].reshape(8, -1)[:, 1] = 0
        return y

    def rhs(self, branch, sign):
        base = super().rhs(branch, sign)

        def f(t, y):
            out = base(t, y)
            b = self.background(y, branch, sign)
            W2 = b["W2"]
            rate = 1 / math.sqrt(b["H"]**2 + W2)
            Y = out[6:].reshape(8, -1)
            Y[1, 1] -= (b["Fr"] + MATTER_POWER * b["Fm"]) / math.sqrt(W2) * rate
            Y[3, 1] += b["Fr"] * b["v"] / W2 * rate
            Y[5, 1] += MATTER_POWER * b["Fm"] * b["v"] / W2 * rate
            return out
        return f

    def observe(self, y, branch, sign):
        """Add the Newtonian-gauge photon monopole delta_r/4 and 3*dipole."""
        out = super().observe(y, branch, sign)
        if out["rr"] > 0:
            W = math.sqrt(out["W2"])
            Y = y[6:].reshape(8, -1)
            s = Y[7] / W
            out["monopole"] = Y[3] * out["W2"] / (4 * out["rr"]) - out["H"] * s
            out["dipole"] = math.sqrt(out["K"]) * (3 * Y[4] * W / (4 * out["rr"]) + s)
        return out


def low_multipoles(ref: dict, scales: dict) -> dict:
    """Instant recombination at z=1090, then free streaming in the V6 potentials."""
    grid = ref["N_today"] - math.log(1091) * np.linspace(1, 0, 121)
    ratios = np.geomspace(0.003, 60.0, 60)
    sw, dipole, potential, hubble, late = [], [], [], None, []
    for m in ratios:
        model = ModulatedCycle(m * ref["k0"], ref["x_s"], 1e-8)
        samples = {"radiation": 30.0, **{str(i): N for i, N in enumerate(grid)}}
        model.cycle(model.start(ref["phi"]), stop_N=ref["N_today"] + 0.01, samples=samples)
        rows = [samples[str(i)] for i in range(len(grid))]
        zeta = samples["radiation"]["zeta"]
        require(max(max(r["ham"], r["mom"]) for r in rows) < 1e-6, "Constraint violation with modulation")
        require(abs(zeta[1] - 0.25) < 1e-6, f"Modulated zeta: {zeta}")
        late.append(rows[-1]["zeta"] / zeta)
        sw.append((rows[0]["monopole"] + rows[0]["Phi"]) / zeta)
        dipole.append(rows[0]["dipole"] / zeta)
        potential.append([r["Phi"] / zeta for r in rows])
        hubble = np.array([r["H"] for r in rows])
    speed = CubicSpline(grid, ref["k0"] / (np.exp(grid) * hubble))
    lk = np.linspace(math.log(ratios[0]), math.log(ratios[-1]), 4000)
    k = np.exp(lk)
    on_k = lambda table: CubicSpline(np.log(ratios), np.array(table))(lk)  # noqa: E731
    fine = np.linspace(grid[0], grid[-1], 481)
    distance = np.array([speed.integrate(N, grid[-1]) for N in fine])  # k0*(eta_0-eta)
    slope = CubicSpline(grid, on_k(potential), axis=1)(fine, 1)
    sw, dipole = on_k(sw), on_k(dipole)
    primordial = A_S * (k * scales["k0_inv_Mpc"] / K_PIVOT)**(N_S - 1)
    rows, shift, spread = [], 0.0, 0.0
    f_sky = 0.86
    for ell, observed in enumerate(PLANCK_LOW_TT, 2):
        x = k * distance[0]
        theta = sw * spherical_jn(ell, x)[:, None] + dipole * spherical_jn(ell, x, True)[:, None]
        theta = theta + 2 * trapezoid(slope * spherical_jn(ell, np.outer(k, distance))[:, :, None], fine, axis=1)
        C = 4 * math.pi * trapezoid(primordial[:, None] * theta**2, lk, axis=0)
        plain, modulated = (float(c * ell * (ell + 1) / (2 * math.pi) * 2.7255e6**2) for c in C)
        rows.append({"ell": ell, "D_adiabatic_muK2": plain, "D_modulated_muK2": modulated,
                     "D_Planck_muK2": observed, "ratio": modulated / plain})
        weight = f_sky * (2 * ell + 1)
        shift += weight * (observed * (1 / modulated - 1 / plain) + math.log(modulated / plain))
        spread += weight * (plain / modulated - 1 + math.log(modulated / plain))
    return {
        "zeta_today_over_zeta_radiation_superhorizon": [float(q) for q in late[0]],
        "multipoles": rows,
        "delta_chi2_modulated_minus_adiabatic": shift,
        "expected_delta_chi2_if_adiabatic_is_true": spread,
        "note": ("Instant recombination, perfect-fluid radiation, no reionization or polarization. Chi-square uses a "
                 "Gaussian full-sky likelihood with f_sky=0.86, not the Planck likelihood. Same A_s and n_s in both columns."),
    }


def section4_low_multipoles(ref: dict, scales: dict) -> dict:
    """V4 benchmark, checked against the standard-cosmology quadrupole."""
    out = low_multipoles(ref, scales)
    rows = out["multipoles"]
    require(abs(rows[0]["D_adiabatic_muK2"] / 1016.73 - 1) < 0.05, f"Adiabatic quadrupole: {rows[0]}")
    require(abs(rows[-1]["ratio"] - 1) < 0.01, f"Modulation leaks to small scales: {rows[-1]}")
    return out


def main() -> None:
    ref = v6.reference_cycle()
    scales = physical_scales(ref)
    model = Background(ref)
    trace, end = model.full()
    s1 = section1_one_loop(trace, model)
    print(json.dumps(s1, indent=1))
    s2 = section2_spectrum(ref, trace, end, model, scales)
    print(json.dumps(s2, indent=1))
    s3 = section3_structure(ref, trace, model, scales)
    print(json.dumps(s3, indent=1))
    s4 = section4_low_multipoles(ref, scales)
    print(json.dumps(s4, indent=1))
    payload = {
        "model_status": "standalone_lqc_cuscuton_v7_assumed_chi_extension_not_NVG",
        "section1_one_loop": s1,
        "section2_spectrum": s2,
        "section3_structure": s3,
        "section4_low_multipoles": s4,
        "open_theoretical_questions": [
            "Graviton and cuscuton loops, heavy fields and the cosmological constant.",
            "Microscopic origin of exp(2b), the modulated couplings and the damping of chi.",
            "Baryons, neutrinos, N-body evolution and galaxy formation.",
        ],
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved JSON -> {out_json}")


if __name__ == "__main__":
    main()
