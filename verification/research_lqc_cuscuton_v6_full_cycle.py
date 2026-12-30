#!/usr/bin/env python3
"""V6: perturbations through complete V4 cycles with reheating, and a quantum estimate.

1. Symbolic checks of the linear system with scalar -> radiation, matter exchange.
2. Transfer through expansion, turnaround and bounce over consecutive V4 cycles.
3. Quantum fluctuations in the regular variables: exact commutator, vacuum
   amplitudes at the turnaround and the physical scale of modes at the bounces.

Scope: linear perfect fluids; transfer functions, not a primordial spectrum.
The quantum part is a tree-level estimate, not a loop calculation or a UV completion.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import research_lqc_cuscuton_v4_hot_big_bang as v4
from cuscuton_common import (
    cuscuton_frame_rates,
    cuscuton_frame_to_comoving,
    invert_screened_rho_to_x,
    require,
    resolve_out_json,
    smooth_hubble_gate,
)
from research_lqc_cuscuton_v5_turnaround import expanding_start


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_v6_full_cycle.json")
C_GAM_R, H_SW, DELTA0 = 3e-8, 0.01, 1.0
M_PL_GEV = 2.435e18
POTENTIAL = v4.make_periodic_hbb_potential()


def exchange_rates(H, K, v, Vp, Vpp, rho_r, rho_m, Fr, Fm, state) -> tuple:
    """Rates of (u, pi, z, drho_r, q_r, drho_m, q_m, s) and the lapse perturbation.

    Uniform-expansion slices. pi is the perturbed normal derivative of phi and
    s=3 q_total/(2K) is the shear potential. F_i=Gamma_i phidot, Gamma_i=c_i phidot^2 S(H),
    with energy flow along grad phi. The pressure uses the energy constraint with an
    enthalpy weight, so that roundoff in the dominant component does not grow.
    """
    u, pi, z, dr, qr, dm, qm, s = state
    er, em, F = 4 * rho_r / 3, rho_m, Fr + Fm
    P = v * v + er + em
    w = (v * v + er / 3) / P
    dp = 2 * w * K * z + (1 - w) * v * pi - (1 + w) * Vp * u + dr / 3 - w * (dr + dm)
    alpha = -(2 * K * z + 3 * dp) / (2 * K + 3 * P)
    return (
        pi + v * alpha,
        -(K + Vpp) * u - 3 * H * pi - (3 * H * v + Vp + F) * alpha - 3 * F * pi / v,
        H * alpha - K * s / 3,
        -4 * H * dr - 3 * H * er * alpha - K * qr + 4 * Fr * pi + Fr * v * alpha,
        -3 * H * qr + dr / 3 + er * alpha + Fr * u,
        -3 * H * dm - 3 * H * em * alpha - K * qm + 4 * Fm * pi + Fm * v * alpha,
        -3 * H * qm + em * alpha + Fm * u,
        -H * s - alpha - z,
    ), alpha


def section1_symbolic_system() -> dict:
    H, K, v, Vp, Vpp, rr, rm, Fr, Fm = sp.symbols("H K v Vp Vpp rr rm Fr Fm", positive=True)
    u, z, dr, qr, dm, qm = sp.symbols("u z dr qr dm qm")
    pi = (2 * K * z - Vp * u - dr - dm) / v
    s = 3 * (v * u + qr + qm) / (2 * K)
    rates, alpha = exchange_rates(H, K, v, Vp, Vpp, rr, rm, Fr, Fm, (u, pi, z, dr, qr, dm, qm, s))
    v_dot = -3 * H * v - Vp - Fr - Fm
    energy = (v_dot * pi + v * rates[1] + Vpp * v * u + Vp * rates[0] + rates[3] + rates[5]
              - 2 * K * rates[2] + 4 * H * K * z)
    momentum = v_dot * u + v * rates[0] + rates[4] + rates[6] - 2 * K * (rates[7] - 2 * H * s) / 3
    require(sp.simplify(sp.together(energy)) == 0, "Energy constraint is not preserved by the exchange")
    require(sp.simplify(sp.together(momentum)) == 0, "Momentum constraint is not preserved by the exchange")

    # Symplectic form for h_ij=a^3 exp(2z), theta=theta(t): only p_phi=sqrt(h)*pi contributes,
    # because the trace part is proportional to theta*(z1 z2-z2 z1).
    u1, u2, z1, z2, Hd, a3 = sp.symbols("u1 u2 z1 z2 Hd a3")
    momentum_phi = lambda a, b: (2 * K * b - Vp * a) / v + 3 * v * b  # noqa: E731
    det = u1 * z2 - u2 * z1
    form = u1 * momentum_phi(u2, z2) - u2 * momentum_phi(u1, z1)
    require(sp.simplify(form - 2 * (K + sp.Rational(3, 2) * v**2) / v * det) == 0, "Symplectic form")
    (a, b), (c, d) = cuscuton_frame_to_comoving(H, Hd, K, v, a3)
    require(sp.simplify(2 * (a * d - b * c) - 2 * a3 * (K + sp.Rational(3, 2) * v**2) / v) == 0,
            "Comoving canonical form")
    return {"energy_constraint_residual": 0, "momentum_constraint_residual": 0,
            "commutator": "[u,z]=i hbar v/(2 a^3 (K+3Y)); no 1/H, Hdot or delta0"}


class FullCycle:
    """Background and perturbations of the V4 benchmark, bounce to bounce."""

    def __init__(self, k: float, x_s: float, rtol: float = 1e-9, *, params: dict | None = None):
        self.k2, self.x_s, self.rtol = k * k, x_s, rtol
        # A refit must not overwrite module globals used by the benchmark.
        self.potential = POTENTIAL if params is None else v4.make_periodic_hbb_potential(V_DE=params["V_DE"])
        self.c_r = C_GAM_R if params is None else params["c_gam_r"]
        self.f_mat = v4.F_MAT_BENCH if params is None else params["f_mat"]

    def background(self, y, branch: str, sign: float = 1.0) -> dict:
        phi, v = y[0], y[1]
        rr, rm = (max(y[2], 0.0), max(y[3], 0.0)) if branch == "bounce" else (math.exp(y[2]), math.exp(y[3]))
        V, Vp = self.potential(phi)
        rho = v * v / 2 + V + rr + rm
        x = invert_screened_rho_to_x(rho, DELTA0, self.x_s)
        screen = math.exp(-x / self.x_s) if x < 700 * self.x_s else 0.0
        P = v * v + 4 * rr / 3 + rm
        H = sign * math.sqrt(max(x * (1 - x), 0.0) / 3) if branch == "density" else y[4]
        gate = v**3 * smooth_hubble_gate(H, H_SW)
        return {"v": v, "V": V, "Vp": Vp, "rr": rr, "rm": rm, "rho": rho, "H": H, "P": P,
                "Hdot": -0.5 * P * (1 - 2 * x) / (1 + 2 * DELTA0 * screen),
                "Fr": self.c_r * gate, "Fm": self.f_mat * self.c_r * gate,
                "K": self.k2 * math.exp(-2 * y[5]), "W2": v * v / 2 + rr + rm, "N": y[5]}

    def rhs(self, branch: str, sign: float):
        def f(_t, y):
            b = self.background(y, branch, sign)
            v, H, rr, rm, Fr, Fm = (b[n] for n in ("v", "H", "rr", "rm", "Fr", "Fm"))
            step = 1e-5
            Vpp = (self.potential(y[0] + step)[1] - self.potential(y[0] - step)[1]) / (2 * step)
            vd = -3 * H * v - b["Vp"] - Fr - Fm
            rd, md = -4 * H * rr + Fr * v, -3 * H * rm + Fm * v
            W2 = b["W2"]
            W = math.sqrt(W2)
            growth = (v * vd + rd + md) / (2 * W2)
            scale = np.array([1, W, 1, W2, W, W2, W, 1 / W])
            power = np.array([0, 1, 0, 2, 1, 2, 1, -1])
            Y = y[6:].reshape(8, -1)
            rates, _ = exchange_rates(H, b["K"], v, b["Vp"], Vpp, rr, rm, Fr, Fm, Y * scale[:, None])
            dY = np.array(rates) / scale[:, None] - growth * power[:, None] * Y
            if branch != "bounce":
                rd, md = rd / rr, md / rm
            d = [v, vd, rd, md, b["Hdot"] if branch != "density" else 0.0, H]
            return np.concatenate([d, dY.ravel()]) / math.sqrt(H * H + W2)
        return f

    def observe(self, y, branch: str, sign: float) -> dict:
        b = self.background(y, branch, sign)
        W = math.sqrt(b["W2"])
        scale = np.array([1, W, 1, W * W, W, W * W, W, 1 / W])
        u, pi, z, dr, qr, dm, qm, s = y[6:].reshape(8, -1) * scale[:, None]
        K, H, P, v = b["K"], b["H"], b["P"], b["v"]
        energy = [v * pi, b["Vp"] * u, dr, dm, -2 * K * z]
        flux = [v * u, qr, qm, -2 * K * s / 3]
        # Errors are measured against their effect on the curvature or the largest cancelling term.
        ham = np.abs(sum(energy)) / (P * np.abs(z) + sum(map(np.abs, energy)) + 1e-300)
        mom = np.abs(sum(flux)) * abs(H) / (P * np.abs(z) + abs(H) * sum(map(np.abs, flux)) + 1e-300)
        entropy = 3 * dr / (4 * b["rr"]) - dm / b["rm"] if b["rr"] > 0 and b["rm"] > 0 else None
        alpha = exchange_rates(H, K, v, b["Vp"], 0.0, b["rr"], b["rm"], b["Fr"], b["Fm"],
                               (u, pi, z, dr, qr, dm, qm, s))[1]  # the lapse does not use V''
        return {**b, "zeta": z - 2 * H * K * s / (3 * P), "Phi": -(z + H * s), "entropy": entropy, "alpha": alpha,
                "ham": float(ham.max()), "mom": float(mom.max()), "shear": K * s / math.sqrt(P)}

    def bounce_background(self, phi: float, rho_r0: float = 0.0) -> np.ndarray:
        """Start at fixed total density, transferring rho_r0 out of the kinetic energy."""
        V, _ = self.potential(phi)
        available = 1 + 2 * DELTA0 * self.x_s - V
        if not 0 <= rho_r0 < available:
            raise ValueError("Invalid bounce radiation density")
        return np.array([phi, math.sqrt(2 * (available - rho_r0)), rho_r0, 0, 0, 0])

    def start(self, phi: float, rho_r0: float = 0.0) -> np.ndarray:
        """(z,u)=(1,0),(0,1); initial radiation has zero density and flux perturbations.

        One perfect radiation fluid, not a separate free-streaming hierarchy.
        """
        initial = self.bounce_background(phi, rho_r0)
        _, Vp = self.potential(phi)
        v = initial[1]
        W = math.sqrt(v * v / 2 + rho_r0) if rho_r0 else v / math.sqrt(2)
        Y = np.zeros((8, 2))
        Y[2, 0] = Y[0, 1] = 1
        Y[1] = (2 * self.k2 * Y[2] - Vp * Y[0]) / (v * W)
        Y[7] = 3 * v * Y[0] / (2 * self.k2) * W
        return np.concatenate([initial, Y.ravel()])

    def cycle(self, y, stop_N: float | None = None, samples: dict | None = None) -> tuple[np.ndarray, list[dict]]:
        """Evolve to the next bounce. samples maps names to e-folds in the expansion; values become observations."""
        trace: list[dict] = []
        N0 = float(y[5])
        pert = np.repeat([1e-75, 1e-75, 1e-12, 1e-75, 1e-75, 1e-90, 1e-90, 1e-12], (len(y) - 6) // 8)

        def run(y0, branch, value, direction, atol, sign=1.0):
            def event(_t, state):
                return value(state, self.background(state, branch, sign))

            event.terminal, event.direction = True, direction
            sol = solve_ivp(self.rhs(branch, sign), (0, 5000), y0, method="DOP853", events=event, rtol=self.rtol,
                            atol=np.concatenate([atol, pert]), max_step=0.5 if branch == "density" else 0.05, dense_output=bool(samples))
            require(sol.status == 1, f"{branch} branch did not finish: {sol.message}")
            trace.extend(self.observe(p, branch, sign) for p in sol.y.T)
            if samples and branch == "density" and sign > 0:
                for name, N in samples.items():
                    t = brentq(lambda q: sol.sol(q)[5] - N0 - N, sol.t[0], sol.t[-1], xtol=1e-13)  # noqa: B023
                    samples[name] = self.observe(sol.sol(t), branch, sign)
            return sol.y_events[0][0].copy()

        density_atol = [1e-11, 1e-71, 1e-10, 1e-10, 1, 1e-10]
        y = run(y, "bounce", lambda _y, b: b["rho"] - 0.9, -1, [1e-12, 1e-12, 1e-26, 1e-50, 1e-12, 1e-10])
        y[2:4] = np.log(y[2:4])
        if stop_N is not None:
            return run(y, "density", lambda p, _b: p[5] - stop_N, 1, density_atol), trace
        y = run(y, "density", lambda _y, b: 1.0 if b["V"] >= 0 else b["rho"] + 0.1 * b["V"], -1, density_atol)
        y[4] = H_in = self.background(y, "density")["H"]
        y = run(y, "hubble", lambda p, _b: p[4] / H_in + 1, -1, [1e-11, 1e-11 * H_in, 1e-10, 1e-10, 1e-11 * H_in, 1e-10])
        y = run(y, "density", lambda _y, b: b["rho"] - 0.9, 1, density_atol, -1.0)
        y[4] = self.background(y, "density", -1.0)["H"]
        y[2:4] = np.exp(y[2:4])
        y = run(y, "bounce", lambda p, _b: p[4], 1, [1e-12, 1e-12, 1e-140, 1e-140, 1e-12, 1e-10])
        return y, trace


def reference_cycle() -> dict:
    """Settled V4 cycle; k0 is the mode with k=aH at its 'today', a=1 at the preceding bounce."""
    row = v4.simulate_hbb_cycles(n_cycles=2)["cycles"][1]
    H0 = math.sqrt(row["x_today"] * (1 - row["x_today"]) / 3)
    return {"x_s": row["x_s"], "phi": row["phi_bounce_mod_P"], "N_today": row["N_today"], "dN": row["dN_total"],
            "k0": H0 * math.exp(row["N_today"])}


def radiation_transfer_error(ref: dict) -> float:
    """Largest deviation of Phi from 3 (sin x-x cos x)/x^3, x=k/(sqrt(3) a H), in radiation domination."""
    model = FullCycle(1e6 * ref["k0"], ref["x_s"])
    _, trace = model.cycle(model.start(ref["phi"]), stop_N=51.0)
    errors = []
    for r in trace:
        x = math.sqrt(r["K"] / 3) / r["H"] if r["H"] > 0 else 0.0
        if r["N"] > 35 and 0.1 < x < 10 and r["rm"] < 0.01 * r["rr"]:
            errors.append(abs(-1.5 * r["Phi"][0] - 3 * (math.sin(x) - x * math.cos(x)) / x**3))
    require(len(errors) > 10, "Radiation-era comparison has too few points")
    return float(max(errors))


def section2_full_cycles(ref: dict) -> dict:
    rows, last = [], None
    for m in (1e-3, 0.1, 1.0, 10.0, 100.0, 1000.0):
        model = FullCycle(m * ref["k0"], ref["x_s"])
        y = model.start(ref["phi"])
        zeta, later_shift = [], 0.0
        for cyc in range(3 if m in (1e-3, 1.0, 100.0) else 1):
            N0 = y[5]
            samples = None if cyc else {"radiation": 30.0, "matter": 59.0, "today": ref["N_today"]}
            y, trace = model.cycle(y, samples=samples)
            require(abs(y[5] - N0 - ref["dN"]) < 1e-5, f"Background differs from V4: {y[5] - N0}")
            worst = [max(r[n] for r in trace) for n in ("ham", "mom")]
            require(max(worst) < 1e-6, f"Constraint violation: {worst}")
            end = trace[-1]["zeta"]
            if cyc:
                later_shift = max(later_shift, float(np.max(np.abs(end / zeta[-1] - 1))))
            else:
                rad, mat, today = (samples[n] for n in ("radiation", "matter", "today"))
                turn = next(r for r in trace if r["H"] < 0)
                # Contraction: the zero-shear (Newtonian) slicing is shifted by s from the uniform-expansion one,
                # so Phi=-(z+H s) grows with |H| while the metric perturbations of the uniform slices stay small.
                late = trace[trace.index(turn):]
                gauge = {f"contraction_max_abs_{n}": float(max(abs(r[n][0]) for r in late))
                         for n in ("Phi", "zeta", "alpha", "shear")}
                require(max(gauge[f"contraction_max_abs_{n}"] for n in ("zeta", "alpha", "shear")) < 1.0 + 1e-6,
                        f"Uniform-expansion perturbations grew in contraction: {gauge}")
                last = {
                    "k_over_k0": m,
                    "zeta_today": float(today["zeta"][0]),
                    "zeta_turnaround": float(turn["zeta"][0]),
                    "zeta_next_bounce": float(end[0]),
                    "Phi_over_zeta_radiation": float(rad["Phi"][0] / rad["zeta"][0]),
                    "Phi_over_zeta_matter": float(mat["Phi"][0] / mat["zeta"][0]),
                    "second_mode_over_first_radiation": float(rad["zeta"][1] / rad["zeta"][0]),
                    "second_mode_over_first_next_bounce": float(end[1] / end[0]),
                    "second_mode_entropy_over_zeta": float(rad["entropy"][1] / rad["zeta"][1]),
                    "hamiltonian_error": worst[0],
                    "momentum_error": worst[1],
                    **gauge,
                }
                require(abs(rad["entropy"][0] / rad["zeta"][0]) < 1e-12, "Reheating produced entropy in the growing mode")
                require(abs(end[0]) <= 1 + 1e-6, f"zeta grew: {end}")
            zeta.append(end)
        require(later_shift < 1e-6, f"zeta moved in later cycles: {later_shift}")
        last["cycles_integrated"] = len(zeta)
        rows.append(last)
    coarse, fine = [], []
    for rtol, out in ((1e-8, coarse), (1e-10, fine)):
        model = FullCycle(100 * ref["k0"], ref["x_s"], rtol)
        out.append(model.cycle(model.start(ref["phi"]))[1][-1]["zeta"][0])
    require(abs(coarse[0] / fine[0] - 1) < 1e-5, f"Tolerance dependence: {coarse}, {fine}")
    rad_error = radiation_transfer_error(ref)
    require(rad_error < 0.02, f"Radiation transfer: {rad_error}")
    return {
        "k0_over_bounce_unit": ref["k0"],
        "dN_total": ref["dN"],
        "modes": rows,
        "radiation_transfer_max_difference": rad_error,
        "note": ("Unit initial zeta at the bounce; linear transfer, no primordial amplitude. Radiation is a perfect fluid "
                 "without recombination or free streaming; matter is pressureless; large k would become nonlinear. "
                 "The second mode (unit delta phi at the bounce) "
                 "also displaces the frozen scalar, so its zeta shifts when dark energy dominates. "
                 "In contraction the Newtonian potential Phi=-(z+H s) reaches ~1e57: the zero-shear slices are shifted "
                 "by the time s from the uniform-expansion slices and H grows by ~60 orders. On the uniform-expansion "
                 "slices zeta, the lapse alpha and the shear K s/sqrt(P) stay below one; Phi is a poor variable there."),
    }


def vacuum_at_turnaround(delta0: float, k: float, hbar: float, w: float = 0.01) -> dict:
    """Vacuum started at H=1, V=-1, Y(H=0)=1; rms per ln k at H=0 relative to the short-wave formulas."""
    start = expanding_start(delta0, w, 0.0)

    def rhs(_t, y):
        K = (k * math.exp(-y[3]))**2
        uu, uz, zu, zz = cuscuton_frame_rates(y[2], K, y[1], 0.0)
        Hd = -0.5 * y[1]**2 / (1 + 2 * delta0 * math.exp(-3 * y[2]**2 / w))
        return [y[1], -3 * y[2] * y[1], Hd, y[2], *(uu * y[4:6] + uz * y[6:8]), *(zu * y[4:6] + zz * y[6:8])]

    def turn(_t, y):
        return y[2]

    turn.terminal = True
    v, u0 = start[1], 1 / math.sqrt(2 * k)
    g = 2 * (k * k + 1.5 * v * v) / v
    # u z*-u* z=i/g. u=u0, z=-i/(2 u0 g): minimum-uncertainty short-wave data with the exact commutator.
    sol = solve_ivp(rhs, (0, 20), [*start, u0, 0, 0, -1 / (2 * u0 * g)], events=turn, method="DOP853",
                    rtol=1e-11, atol=1e-14, max_step=0.2 / k)
    require(sol.status == 1, "Vacuum mode did not reach the turnaround")
    _, v, _, N, ur, ui, zr, zi = sol.y_events[0][0]
    kap = k * math.exp(-N)
    norm = 4 * math.exp(3 * N) * (kap**2 + 1.5 * v * v) / v * (ui * zr - ur * zi)
    require(abs(norm - 1) < 1e-8, f"Commutator norm {norm}")
    power = math.sqrt(hbar * k**3 / (2 * math.pi**2))
    u, z = power * math.hypot(ur, ui), power * math.hypot(zr, zi)
    alpha = 4 * kap**2 * z / (kap**2 + 1.5 * v * v)
    return {"delta0": delta0, "k_over_a_sqrtY": kap / (v / math.sqrt(2)),
            "z_over_shortwave": z / (math.sqrt(hbar) * v / (4 * math.pi)),
            "lapse_over_shortwave": alpha / (math.sqrt(hbar) * v / math.pi),
            "shift_over_shortwave": 1.5 * v * u / kap / (3 * math.sqrt(hbar) * v / (4 * math.pi))}


def section3_quantum_estimate(ref: dict) -> dict:
    hbar = (v4.E_B_BENCH_GEV / M_PL_GEV)**4  # length unit M_Pl/E_b^2
    modes = [vacuum_at_turnaround(d, k, hbar) for d in (1.0, 0.3, 0.05, 0.0) for k in (10.0, 100.0)]
    for r in modes:
        ratios = [r[n] for n in ("z_over_shortwave", "lapse_over_shortwave", "shift_over_shortwave")]
        require(all(0.7 < q < 1.3 for q in ratios), f"Vacuum differs from the short-wave estimate: {r}")
    planck = 1 / math.sqrt(hbar)
    tensor_scale = math.pi / math.sqrt(2)
    previous = ref["k0"] * math.exp(ref["dN"])
    H_max = 1 / math.sqrt(12)
    return {
        "effective_hbar": hbar,
        "vacuum_at_turnaround": modes,
        "bounce_largest_scalar_metric_rms": math.sqrt(hbar) * math.sqrt(2) / math.pi,
        "bounce_tensor_rms_at_Hmax": math.sqrt(2 * hbar) * H_max / math.pi,
        "tensor_rms_unity_at_k_over_MPl": tensor_scale,
        "k0_at_last_bounce_over_MPl": ref["k0"] / planck,
        "k0_at_previous_bounce_over_MPl": previous / planck,
        "k0_at_previous_bounce_over_Hmax": previous / H_max,
        "k_over_k0_planckian_at_previous_bounce": planck / previous,
        "note": ("Tree-level vacuum size on uniform-expansion slices. Scalar metric fluctuations per ln k tend to constants "
                 "~sqrt(hbar) phidot, independent of delta0; tensor fluctuations reach unity near the reduced Planck scale. "
                 "Loops and operators generated for the cuscuton are not computed."),
    }


def main() -> None:
    s1 = section1_symbolic_system()
    ref = reference_cycle()
    s2 = section2_full_cycles(ref)
    s3 = section3_quantum_estimate(ref)
    payload = {
        "model_status": "standalone_lqc_cuscuton_v6_full_cycle_not_NVG",
        "section1_symbolic_system": s1,
        "section2_full_cycles": s2,
        "section3_quantum_estimate": s3,
        "open_theoretical_questions": [
            "Loop corrections and the radiative stability of the cuscuton structure.",
            "Origin of observable modes that were Planckian at the previous bounce.",
            "A primordial spectrum within the single-scalar model (V7 adds a second field).",
            "Recombination and free streaming (V7 treats spherical collapse).",
        ],
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("=== COMPLETE V4 CYCLE: zeta for unit zeta at the bounce ===")
    for m in s2["modes"]:
        print("  " + ", ".join(f"{k}={v:.6g}" for k, v in m.items()))
    print(f"  radiation transfer difference {s2['radiation_transfer_max_difference']:.2e}")
    print("=== QUANTUM ESTIMATE ===")
    print(json.dumps(s3, indent=1))
    print(f"Saved JSON -> {out_json}")


if __name__ == "__main__":
    main()
