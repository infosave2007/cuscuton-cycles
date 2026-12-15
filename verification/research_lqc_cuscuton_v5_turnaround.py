#!/usr/bin/env python3
"""V5: the turnaround with fluids, the physical curvature and nonlinear inhomogeneity.

1. Symbolic checks of a regular linear system for one scalar plus radiation and
   matter on constant-Psi (uniform-expansion) slices.
2. Transfer of the comoving curvature zeta through the V4 turnaround, with the
   V4 fluids, boosted fluids and the cuscuton modification switched off.
3. Fully nonlinear plane-symmetric evolution of metric and scalar through H=0,
   monitoring both constraints, including the steep edge of the V4 potential.

Scope: classical equations. No quantum loops, general 3D geometry or perturbed
reheating. Nonlinear runs contain the scalar only and start from chosen data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from cuscuton_common import (
    cuscuton_frame_norm,
    cuscuton_frame_rates,
    invert_screened_rho_to_x,
    require,
    resolve_out_json,
)


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_v5_turnaround.json")


def fluid_rates(H, K, v, Vp, rho_r, rho_m, state) -> tuple:
    """Time derivatives of (u, z, drho_r, q_r, drho_m, q_m) and the lapse perturbation.

    delta Psi=0, delta theta=0. q_i=(rho+p)_i V_i. Accepts floats, arrays or SymPy symbols.
    """
    u, z, dr, qr, dm, qm = state
    Y = v * v / 2
    er, em = 4 * rho_r / 3, rho_m
    alpha = (-4 * K * z + 3 * Vp * u + dr + 3 * dm / 2) / (K + 3 * Y + 3 * (er + em) / 2)
    u_dot = (2 * K * z + 2 * Y * alpha - Vp * u - dr - dm) / v
    return (
        u_dot,
        H * alpha - (v * u + qr + qm) / 2,
        -4 * H * dr - 3 * H * er * alpha - K * qr,
        -3 * H * qr + dr / 3 + er * alpha,
        -3 * H * dm - 3 * H * em * alpha - K * qm,
        -3 * H * qm + em * alpha,
    ), alpha


def section1_symbolic_fluid_system() -> dict:
    H, K, v, Vp, u, z, dr, qr, dm, qm, rr, rm = sp.symbols("H K v Vp u z dr qr dm qm rr rm")
    state = (u, z, dr, qr, dm, qm)
    rates, alpha = fluid_rates(H, K, v, Vp, rr, rm, state)
    Y = v**2 / 2
    # Scalar stress tensor from its definition must obey its own energy conservation.
    drho = v * rates[0] - 2 * Y * alpha + Vp * u
    dp = v * rates[0] - 2 * Y * alpha - Vp * u
    require(sp.simplify(drho + dr + dm - 2 * K * z) == 0, "Hamiltonian constraint failed")
    drho_dot = 2 * K * rates[1] - 4 * H * K * z - rates[2] - rates[4]
    residual = drho_dot + 3 * H * (drho + dp) + 6 * H * Y * alpha + K * v * u
    require(sp.simplify(sp.together(residual)) == 0, "Scalar energy conservation failed")
    # Trace-free Einstein equation, beta=3q/(2K).
    q = v * u + qr + qm
    q_dot = (-3 * H * v - Vp) * u + v * rates[0] + rates[3] + rates[5]
    require(sp.simplify(sp.together(alpha + z + 3 * (q_dot + 3 * H * q) / (2 * K))) == 0, "Trace-free equation failed")
    # Without fluids this is the V1b two-variable system.
    single = [r.subs({dr: 0, qr: 0, dm: 0, qm: 0, rr: 0, rm: 0}) for r in rates[:2]]
    uu, uz, zu, zz = cuscuton_frame_rates(H, K, v, Vp)
    require(sp.simplify(single[0] - uu * u - uz * z) == 0 and sp.simplify(single[1] - zu * u - zz * z) == 0,
            "Single-scalar limit failed")
    # K=0: one constant curvature and no other perturbation is an exact solution.
    long_wave = [r.subs({u: 0, dr: 0, qr: 0, dm: 0, qm: 0}).subs(K, 0) for r in rates]
    require(all(sp.simplify(r) == 0 for r in long_wave), "Long-wave curvature is not conserved")
    return {
        "lapse_perturbation": str(sp.factor(alpha)),
        "scalar_energy_residual": 0,
        "trace_free_residual": 0,
        "single_scalar_limit_matches_V1b": True,
        "constant_curvature_solution_at_K0": True,
        "regular_at_H0": "Every denominator is v or K+3Y+3(rho_r*4/3+rho_m)/2",
    }


def v4_turnaround_entry() -> dict:
    """V4 cycle 2 at x=10 x_s in units of its Hubble rate there."""
    import research_lqc_cuscuton_v4_hot_big_bang as v4

    run = v4.simulate_hbb_cycles(n_cycles=2, capture_turnaround=True)
    require(run["closed"], "Could not recover the V4 turnaround")
    x_s, (phi, vel, ur, um, _), _ = run["turnaround_entry"]
    potential = v4.make_periodic_hbb_potential()
    rho = 0.5 * vel**2 + potential(phi)[0] + math.exp(ur) + math.exp(um)
    x = invert_screened_rho_to_x(rho, 1.0, x_s)
    h2 = x * (1.0 - x) / 3.0

    def scaled(ph):
        V, grad = potential(ph)
        return V / h2, grad / h2

    return {"phi": float(phi), "v": float(vel / math.sqrt(h2)), "w": float(x_s / h2),
            "rho_r": math.exp(ur) / h2, "rho_m": math.exp(um) / h2, "potential": scaled}


def v4_transfer(entry: dict, k: float, delta0: float = 1.0, boost: float = 1.0) -> dict:
    """Six-variable transfer from H=1 to H=-12 (entry units)."""
    def rhs(_tau, y):
        phi, v, h, n = y[:4]
        grad = entry["potential"](phi)[1]
        rr, rm = boost * entry["rho_r"] * math.exp(-4 * n), boost * entry["rho_m"] * math.exp(-3 * n)
        dh = -(0.5 * v * v + 2 * rr / 3 + rm / 2) / (1 + 2 * delta0 * math.exp(-3 * h * h / entry["w"]))
        dt = 1.0 / math.sqrt(h * h + 1 + abs(dh) / 4)
        rates, _ = fluid_rates(h, (k * math.exp(-n))**2, v, grad, rr, rm, y[4:].reshape(6, 6))
        return np.concatenate([[v * dt, (-3 * h * v - grad) * dt, dh * dt, h * dt], dt * np.asarray(rates).ravel()])

    events = []
    for target in (0.0, -6.0, -12.0):
        def event(_tau, y, target=target):
            return y[2] - target
        event.terminal = target == -12.0
        events.append(event)
    y0 = np.concatenate([[entry["phi"], entry["v"], 1.0, 0.0], np.eye(6).ravel()])
    sol = solve_ivp(rhs, (0, 300), y0, events=events, method="DOP853", rtol=1e-10, atol=1e-14, max_step=0.05,
                    dense_output=True)
    require(sol.success and sol.status == 1, f"Fluid transfer failed at k={k}")
    # Canonical scalar data with random phase at entry; zeta=z-H u/v.
    norm = cuscuton_frame_norm(k * k, entry["v"], 1.0)
    start = np.linalg.norm(np.array([-1 / entry["v"], 1.0]) / norm)

    def ratio(y):
        T = y[4:].reshape(6, 6)
        row = T[1] - y[2] / y[1] * T[0]
        return row, float(np.linalg.norm(row[:2] / norm) / start)

    ratios, rows = [], []
    for states in sol.y_events:
        row, value = ratio(states[0])
        rows.append(row)
        ratios.append(value)
    # The whole path, not only the three events: the maximum comes before H=0.
    path = [(ratio(y)[1], y[2]) for y in sol.sol(np.linspace(0.0, sol.t[-1], 4001)).T]
    peak = max(path)
    fluids = boost * np.array([entry["rho_r"], 4 * entry["rho_r"] / 3, entry["rho_m"], entry["rho_m"]])
    return {"ratios": ratios, "path_max": max(peak[0], *ratios), "H_at_path_max": float(peak[1]),
            "fluid": float(np.max(np.abs(np.array(rows)[:, 2:]) * fluids)),
            "long_wave_shift": float(abs(rows[-1][1] - 1.0))}


def section2_v4_physical_curvature(entry: dict) -> dict:
    modes = []
    for k in (0.1, 0.5, 0.7, 0.9, 1.0, 2.0, 10.0, 30.0, 100.0, 300.0, 1000.0):
        row = v4_transfer(entry, k)
        no_cuscuton = v4_transfer(entry, k, delta0=0.0)
        require(row["path_max"] < 1.6, f"zeta amplified at k={k}: {row}")
        modes.append({
            "k_over_H_in": k,
            "zeta_rms_ratio_H0_exit6_exit12": row["ratios"],
            "zeta_rms_ratio_max_along_path": row["path_max"],
            "H_over_H_in_at_path_max": row["H_at_path_max"],
            "zeta_rms_ratio_exit12_without_cuscuton": no_cuscuton["ratios"][-1],
            "max_zeta_from_unit_fluid_contrast": row["fluid"],
        })
    boosted = []
    Y = 0.5 * entry["v"]**2
    for k in (1.0, 30.0, 300.0):
        row = v4_transfer(entry, k, boost=1e7)
        boosted.append({"k_over_H_in": k, "zeta_rms_ratio_exit12": row["ratios"][-1],
                        "max_zeta_from_unit_fluid_contrast": row["fluid"]})
    long_wave = {str(k): v4_transfer(entry, k)["long_wave_shift"] for k in (0.01, 0.02, 0.04)}
    values = list(long_wave.values())
    order = math.log2(values[1] / values[0])
    require(abs(order - 2) < 0.1 and abs(math.log2(values[2] / values[1]) - 2) < 0.1, "Long-wave shift is not O(k^2)")
    return {
        "matter_over_kinetic_at_entry": entry["rho_m"] / Y,
        "radiation_over_kinetic_at_entry": entry["rho_r"] / Y,
        "modes": modes,
        "boost_1e7_matter_over_kinetic": 1e7 * entry["rho_m"] / Y,
        "boost_1e7_modes": boosted,
        "long_wave_zeta_shift": long_wave,
        "long_wave_shift_order_in_k": order,
        "max_zeta_rms_ratio_at_events": max(max(m["zeta_rms_ratio_H0_exit6_exit12"]) for m in modes),
        "max_zeta_rms_ratio": max(m["zeta_rms_ratio_max_along_path"] for m in modes),
        "note": ("Ratio of rms comoving curvature to its entry value for canonical scalar data of random phase. "
                 "The constant-Psi gains up to 29.8 in V4 measure the growth of the canonical factor, not of zeta."),
    }


class PlaneSymmetricTurnaround:
    """ds^2=-N^2dt^2+A^2dx^2+B^2(dy^2+dz^2), expansion theta(t)=3H(t), periodic x.

    Evolves ln A, ln B, K^y_y, phi and Pi=phidot/N. The lapse solves
    (D^2-M^2)N=3Hdot-3s/2, M^2=K_ijK^ij+(rho+S)/2-U. Derivatives are spectral.
    """

    def __init__(self, k: float, delta0: float, w: float, potential, n: int):
        self.n, self.k, self.delta0, self.w = n, k, delta0, w
        self.x = np.arange(n) * 2 * math.pi / (k * n)
        self.potential = np.vectorize(potential, otypes=[float, float])
        self.scalar_potential = potential
        modes = np.fft.fftfreq(n, 1 / n)
        ik = 1j * k * modes
        ik[n // 2] = 0
        identity = np.fft.fft(np.eye(n), axis=0)
        self.D = np.real(np.fft.ifft(ik[:, None] * identity, axis=0))
        self.dealias = np.real(np.fft.ifft((np.abs(modes) < n / 3)[:, None] * identity, axis=0)).T

    def background(self, y) -> list[float]:
        phi, v, H, _ = y
        return [v, -3 * H * v - self.scalar_potential(phi)[1],
                -0.5 * v * v / (1 + 2 * self.delta0 * math.exp(-3 * H * H / self.w)), H]

    def cuscuton_energy(self, H: float) -> float:
        return 2 * self.delta0 * self.w * math.expm1(-3 * H * H / self.w)

    def curvature(self, lnA, lnB):
        inverse = np.exp(-lnA)
        l1 = inverse * (self.D @ lnB)
        l2 = inverse * (self.D @ l1)
        return inverse, l1, -(l2 + 2 * l1**2), -4 * l2 - 6 * l1**2

    def evaluate(self, y):
        """Right-hand side, lapse, M^2 and relative constraint errors."""
        n = self.n
        bg, H = self.background(y[:4]), y[2]
        theta, U, s = 3 * H, self.cuscuton_energy(H), y[1]**2 + 2 * bg[2]
        lnA, lnB, ky, phi, Pi = y[4:].reshape(5, n)
        inverse, l1, Ryy, R = self.curvature(lnA, lnB)
        V, grad = self.potential(phi)
        px = inverse * (self.D @ phi)
        rho = 0.5 * (Pi**2 + px**2) + V
        Syy = 0.5 * (Pi**2 - px**2) - V
        S = 0.5 * (Pi**2 + px**2) - V + 2 * Syy
        kx = theta - 2 * ky
        E2 = kx**2 + 2 * ky**2
        mass = E2 + 0.5 * (rho + S) - U
        G = inverse[:, None] * self.D
        N = np.linalg.solve(G @ G + (2 * l1)[:, None] * G - np.diag(mass), np.full(n, 3 * bg[2] - 1.5 * s))
        flux = N * px
        rates = np.stack([
            N * kx, N * ky,
            l1 * (G @ N) - N * (Ryy + theta * ky - Syy + 0.5 * (S - rho) - U) + 0.5 * s,
            N * Pi,
            G @ flux + 2 * l1 * flux - N * (theta * Pi + grad),
        ]) @ self.dealias
        scale = np.max(theta**2 + Pi**2 + np.abs(V))
        ham = np.max(np.abs(R + theta**2 - E2 - 2 * (rho + U))) / scale
        mom = np.max(np.abs(G @ kx + 2 * (theta - 3 * ky) * l1 - Pi * px)) / scale
        return np.concatenate([bg, rates.ravel()]), N, mass, float(ham), float(mom), rho, ky - H, Pi

    def run(self, start, amplitude: float, H_exit: float) -> dict:
        """Uniform phi, zero shear and a conformally flat metric solve both constraints exactly."""
        phi0, _, H, _ = start
        omega = amplitude * np.cos(self.k * self.x)
        R = self.curvature(omega, omega)[3]
        Pi2 = 2 * (0.5 * R + 3 * H * H - self.cuscuton_energy(H) - self.scalar_potential(phi0)[0])
        require(float(np.min(Pi2)) > 0, "Initial data violate the Hamiltonian constraint with real Pi")
        ones = np.ones(self.n)
        y0 = np.concatenate([start, omega, omega, H * ones, phi0 * ones, np.sqrt(Pi2)])

        def at_turn(_t, y):
            return y[2]

        def at_exit(_t, y):
            return y[2] + H_exit

        at_exit.terminal = True
        sol = solve_ivp(lambda _t, y: self.evaluate(y)[0], (0, 20), y0, events=(at_turn, at_exit), method="DOP853",
                        rtol=1e-9, atol=1e-11, max_step=min(0.02, math.sqrt(self.w) / 5))
        require(sol.success and sol.status == 1 and len(sol.y_events[0]) == 1, "Nonlinear turnaround failed")
        history = [self.evaluate(y) for y in sol.y.T]
        turn, end = self.evaluate(sol.y_events[0][0]), history[-1]
        kinetic = 0.5 * end[7]**2
        Y_turn = 0.5 * sol.y_events[0][0][1]**2
        self.final = sol.y[:, -1]
        result = {
            "hamiltonian_error": max(h[3] for h in history),
            "momentum_error": max(h[4] for h in history),
            "min_lapse": float(min(np.min(h[1]) for h in history)),
            "min_elliptic_mass2": float(min(np.min(h[2]) for h in history)),
            "density_spread_over_Y_at_H0": float(np.ptp(turn[5]) / Y_turn),
            "kinetic_contrast_start": float(np.ptp(Pi2) / np.mean(Pi2)),
            "kinetic_contrast_exit": float(np.ptp(kinetic) / np.mean(kinetic)),
            "max_shear_over_H_exit": float(np.max(np.abs(end[6])) / H_exit),
        }
        require(result["min_lapse"] > 0 and result["min_elliptic_mass2"] > 0, f"Slicing broke down: {result}")
        require(result["hamiltonian_error"] < 1e-6 and result["momentum_error"] < 1e-6, f"Constraint drift: {result}")
        return result


def linear_potential(slope: float):
    def potential(phi):
        return -1 + slope * phi, slope
    return potential


def expanding_start(delta0: float, w: float, slope: float, H: float = 1.0) -> np.ndarray:
    """Background state at H, integrated back from Y=1 at H=0."""
    def rhs(_t, y):
        return [-y[1], 3 * y[2] * y[1] + slope,
                0.5 * y[1]**2 / (1 + 2 * delta0 * math.exp(-3 * y[2]**2 / w)), -y[2]]

    def reached(_t, y):
        return y[2] - H

    reached.terminal = True
    sol = solve_ivp(rhs, (0, 20), [0, math.sqrt(2), 0, 0], events=reached, method="DOP853",
                    rtol=1e-12, atol=1e-14, max_step=min(0.02, math.sqrt(w) / 10))
    require(sol.status == 1, "No expanding branch")
    start = sol.y[:, -1].copy()
    start[3] = 0
    return start


def compare_with_linear(k: float, amplitude: float, delta0: float = 0.3, w: float = 1e-2, slope: float = 0.5) -> float:
    """Relative difference of the first phi harmonic from the linear (u,z) prediction."""
    start = expanding_start(delta0, w, slope)
    model = PlaneSymmetricTurnaround(k, delta0, w, linear_potential(slope), 64)
    model.run(start, amplitude, 1.0)

    def rhs(_t, y):
        uu, uz, zu, zz = cuscuton_frame_rates(y[2], (k * math.exp(-y[3]))**2, y[1], slope)
        return [*model.background(y[:4]), uu * y[4] + uz * y[5], zu * y[4] + zz * y[5]]

    def reached(_t, y):
        return y[2] + 1

    reached.terminal = True
    linear = solve_ivp(rhs, (0, 20), [*start, 0, amplitude], events=reached, method="DOP853",
                       rtol=1e-11, atol=1e-14, max_step=0.02).y[4, -1]
    phi = model.final[4:].reshape(5, -1)[3]
    return abs(float(2 * np.mean(phi * np.cos(k * model.x)) / linear - 1))


def section3_nonlinear_turnaround(entry: dict) -> dict:
    screening = []
    for delta0 in (1.0, 0.3, 0.05, 0.0):
        for k, amplitude in ((1.0, 0.3), (4.0, 0.05)):
            model = PlaneSymmetricTurnaround(k, delta0, 1e-2, linear_potential(0.0), 64)
            row = model.run(expanding_start(delta0, 1e-2, 0.0), amplitude, 1.0)
            screening.append({"delta0": delta0, "k": k, "curvature_amplitude": amplitude, **row})
    fine = PlaneSymmetricTurnaround(4.0, 1.0, 1e-2, linear_potential(0.0), 128).run(
        expanding_start(1.0, 1e-2, 0.0), 0.05, 1.0)
    coarse = next(r for r in screening if r["delta0"] == 1.0 and r["k"] == 4.0)
    require(abs(fine["kinetic_contrast_exit"] / coarse["kinetic_contrast_exit"] - 1) < 1e-4, "Grid not converged")

    linear = []
    for k in (1.0, 4.0):
        small, large = compare_with_linear(k, 1e-3), compare_with_linear(k, 1e-2)
        require(small < 1e-4 and 80 < large / small < 120, f"Deviation is not second order: {small}, {large}")
        linear.append({"k": k, "relative_difference_amplitude_1e-2": large, "order_in_amplitude": math.log10(large / small)})

    edge = []
    for k, amplitude in ((1.0, 0.05), (3.0, 0.016), (10.0, 0.001)):
        model = PlaneSymmetricTurnaround(k, 1.0, entry["w"], entry["potential"], 48)
        row = model.run([entry["phi"], entry["v"], 1.0, 0.0], amplitude, 6.0)
        require(row["kinetic_contrast_exit"] < row["kinetic_contrast_start"], f"Edge amplified contrast: {row}")
        edge.append({"k_over_H_in": k, "curvature_amplitude": amplitude, **row})
    return {
        "screening_scan": screening,
        "linear_limit": linear,
        "v4_potential_edge": edge,
        "scope": ("Plane symmetry, one scalar, no fluids. Uniform theta makes every point turn around together. "
                  "Classical evolution only; not a quantum strong-coupling calculation."),
    }


def main() -> None:
    s1 = section1_symbolic_fluid_system()
    entry = v4_turnaround_entry()
    s2 = section2_v4_physical_curvature(entry)
    s3 = section3_nonlinear_turnaround(entry)
    payload = {
        "model_status": "standalone_lqc_cuscuton_v5_turnaround_not_NVG",
        "section1_symbolic_fluid_system": s1,
        "section2_v4_physical_curvature": s2,
        "section3_nonlinear_turnaround": s3,
        "open_theoretical_questions": [
            "Quantum loop corrections at the turnaround (V6 gives a tree-level estimate).",
            "Nonlinear fluids over complete V4 cycles (V6 treats linear modes and reheating).",
            "Nonlinear evolution without plane symmetry.",
        ],
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print("=== V4 TURNAROUND WITH FLUIDS: rms zeta / entry value ===")
    for m in s2["modes"]:
        print(f"  k/H_in={m['k_over_H_in']:6g}: " + ", ".join(f"{r:.4f}" for r in m["zeta_rms_ratio_H0_exit6_exit12"])
              + f" | path max {m['zeta_rms_ratio_max_along_path']:.4f} at H/H_in={m['H_over_H_in_at_path_max']:.2f}"
              + f" | no cuscuton {m['zeta_rms_ratio_exit12_without_cuscuton']:.4f} | fluid {m['max_zeta_from_unit_fluid_contrast']:.1e}")
    for m in s2["boost_1e7_modes"]:
        print(f"  fluids x1e7, k={m['k_over_H_in']:g}: {m['zeta_rms_ratio_exit12']:.4f}, fluid {m['max_zeta_from_unit_fluid_contrast']:.1e}")
    print(f"  long waves: {s2['long_wave_zeta_shift']}")
    print("=== NONLINEAR PLANE-SYMMETRIC TURNAROUND ===")
    for r in s3["screening_scan"] + s3["v4_potential_edge"]:
        label = f"delta0={r['delta0']:.2f} k={r['k']:g}" if "delta0" in r else f"V4 edge k={r['k_over_H_in']:g}"
        print(f"  {label}, amp={r['curvature_amplitude']}: ham={r['hamiltonian_error']:.1e}, mom={r['momentum_error']:.1e}, "
              f"drho/Y(H=0)={r['density_spread_over_Y_at_H0']:.4f}, contrast {r['kinetic_contrast_start']:.4f}->{r['kinetic_contrast_exit']:.5f}, "
              f"minN={r['min_lapse']:.3f}, minM2={r['min_elliptic_mass2']:.3f}")
    print(f"  linear limit: {s3['linear_limit']}")
    print(f"Saved JSON -> {out_json}")


if __name__ == "__main__":
    main()
